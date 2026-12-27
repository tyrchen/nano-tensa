// C = A x B in half precision, five times: each version keeps the Tensor Cores waiting a little less.
//   naive        one thread per cell, straight from the card's memory
//   tiled        a block copies a tile of A and B into shared memory and every thread uses all of it
//   tensor       the same tiles, multiplied by the Tensor Cores: move, wait, compute, wait
//   two_level    while one tile is being multiplied, the next is already on its way
//   three_level  cp.async moves tiles without touching the registers, and inside a tile the next
//                fragments are fetched from shared memory during the multiplication (SM 80 and later)
#include "common.h"
#include "tensor_core.h"

typedef __half half;

// ---------- 1. naive ----------

__global__ void naive(const half* a, const half* b, half* c, int n, int line) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;
    float sum = 0;
    for (int k = 0; k < n - SLIP; k++) sum += __half2float(a[row * line + k]) * __half2float(b[k * line + col]);
    c[row * line + col] = __float2half(sum);
}

// ---------- 2. tiled ----------

constexpr int T = 32; // a block has T x T threads, one per cell

__global__ void tiled(const half* a, const half* b, half* c, int n, int line) {
    __shared__ float A[T][T], B[T][T];
    int y = threadIdx.y, x = threadIdx.x, row = blockIdx.y * T + y, col = blockIdx.x * T + x;
    float sum = 0;
    for (int k = 0; k < n - SLIP * T; k += T) {
        A[y][x] = __half2float(a[row * line + k + x]);
        B[y][x] = __half2float(b[(k + y) * line + col]);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T; i++) sum += A[y][i] * B[i][x];
        __syncthreads();
    }
    c[row * line + col] = __float2half(sum);
}

// ---------- what the three Tensor Core versions share ----------

// A block computes ROWS x COLS cells and takes DEPTH columns of A and rows of B at a time. Every warp
// computes WARP_ROWS x WARP_COLS of the cells. `near` has room for STAGES tiles.
//
// SPARE is the number of unused halves after every row in shared memory. That memory is 32 banks wide, 128
// bytes, and a bank serves one address at a time. Without spare room the 8 rows of a small matrix all begin
// in the same bank and have to queue; with 8 halves, each row begins 16 bytes further along and all are
// served at once.
template <int R, int C, int D, int WR, int WC, int S, int SPARE = 8> struct Shape {
    static constexpr int ROWS = R, COLS = C, DEPTH = D, WARP_ROWS = WR, WARP_COLS = WC, STAGES = S;
    static constexpr int THREADS = R / WR * (C / WC) * 32;
    static constexpr int LINE_A = D + SPARE, LINE_B = C + SPARE;
    static constexpr int TILE = R * LINE_A + D * LINE_B;     // halves of shared memory for a tile of A and one of B
    static constexpr int MOVES = (R * D + D * C) / 8;        // of 16 bytes, to fill it
    static constexpr int EACH = MOVES / THREADS;             // for one thread
    using Unpadded = Shape<R, C, D, WR, WC, S, 0>;
};
extern __shared__ half near[];

// The fragments of one warp, for K columns of A and K rows of B.
template <class S> struct Held {
    unsigned a[S::WARP_ROWS / 16 * K / 4], b[S::WARP_COLS / 8 * K / 8];
};

// Shared memory -> registers. ldmatrix takes 256 numbers at once: 16 x 16, or 32 x 8 when K is 8.
template <class S> __device__ __forceinline__ void fetch(Held<S>& held, const half* tile, int k) {
    int warp = threadIdx.x / 32, row = threadIdx.x % 8, part = threadIdx.x % 32 / 8, half_k = part % (K / 8) * 8;
    int across = part / (K / 8) * 8; // the parts first fill K, then go on to other rows of A or columns of B
    const half* A = tile + warp / (S::COLS / S::WARP_COLS) * S::WARP_ROWS * S::LINE_A + k;
    const half* B = tile + S::ROWS * S::LINE_A + k * S::LINE_B + warp % (S::COLS / S::WARP_COLS) * S::WARP_COLS;
#pragma unroll
    for (int i = 0; i < S::WARP_ROWS; i += 256 / K) {
        if (K == 16) ldmatrix<false>(&held.a[i / 16 * K / 4], A + (i + part % 2 * 8 + row) * S::LINE_A + part / 2 * 8);
        else ldmatrix<false>(&held.a[i / 16 * K / 4], A + (i + across + row) * S::LINE_A);
    }
#pragma unroll
    for (int j = 0; j < S::WARP_COLS; j += 256 / K)
        ldmatrix<true>(&held.b[j / 8 * K / 8], B + (half_k + row) * S::LINE_B + j + across);
}

template <class S> using Sums = float[S::WARP_ROWS / 16][S::WARP_COLS / 8][4];

template <class S> __device__ __forceinline__ void multiply(Sums<S>& c, const Held<S>& held) {
#pragma unroll
    for (int i = 0; i < S::WARP_ROWS / 16; i++)
#pragma unroll
        for (int j = 0; j < S::WARP_COLS / 8; j++) mma(c[i][j], &held.a[i * K / 4], &held.b[j * K / 8]);
}

template <class S> __device__ __forceinline__ void multiply_tile(Sums<S>& c, const half* tile) {
#pragma unroll
    for (int k = 0; k < S::DEPTH; k += K) {
        Held<S> held;
        fetch<S>(held, tile, k);
        multiply<S>(c, held);
    }
}

// Where the i-th 16 bytes of tile number t lie in the card's memory.
template <class S> __device__ __forceinline__ const uint4* far(const half* a, const half* b, int t, int i, int line) {
    int in_a = S::ROWS * S::DEPTH / 8, k = t * S::DEPTH;
    if (i < in_a) return (const uint4*)(a + (blockIdx.y * S::ROWS + i / (S::DEPTH / 8)) * line + k + i % (S::DEPTH / 8) * 8);
    i -= in_a;
    return (const uint4*)(b + (k + i / (S::COLS / 8)) * line + blockIdx.x * S::COLS + i % (S::COLS / 8) * 8);
}
// And where they go in shared memory.
template <class S> __device__ __forceinline__ uint4* place(int stage, int i) {
    int in_a = S::ROWS * S::DEPTH / 8;
    half* tile = near + stage * S::TILE;
    if (i < in_a) return (uint4*)(tile + i / (S::DEPTH / 8) * S::LINE_A + i % (S::DEPTH / 8) * 8);
    i -= in_a;
    return (uint4*)(tile + S::ROWS * S::LINE_A + i / (S::COLS / 8) * S::LINE_B + i % (S::COLS / 8) * 8);
}

template <class S> __device__ __forceinline__ void write_out(const Sums<S>& c, half* out, int line) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, across = S::COLS / S::WARP_COLS;
    out += (blockIdx.y * S::ROWS + warp / across * S::WARP_ROWS + lane / 4) * line;
    out += blockIdx.x * S::COLS + warp % across * S::WARP_COLS + lane % 4 * 2;
#pragma unroll
    for (int i = 0; i < S::WARP_ROWS / 16; i++)
#pragma unroll
        for (int j = 0; j < S::WARP_COLS / 8; j++) {
            *(__half2*)(out + i * 16 * line + j * 8) = __floats2half2_rn(c[i][j][0], c[i][j][1]);
            *(__half2*)(out + (i * 16 + 8) * line + j * 8) = __floats2half2_rn(c[i][j][2], c[i][j][3]);
        }
}

// ---------- 3. tensor ----------

template <class S> __global__ void tensor(const half* a, const half* b, half* c, int n, int line) {
    Sums<S> sums = {};
    int tiles = (n + S::DEPTH - 1) / S::DEPTH - SLIP;
    for (int t = 0; t < tiles; t++) {
        for (int i = threadIdx.x; i < S::MOVES; i += S::THREADS) *place<S>(0, i) = *far<S>(a, b, t, i, line);
        __syncthreads();
        multiply_tile<S>(sums, near);
        __syncthreads();
    }
    write_out<S>(sums, c, line);
}

// ---------- 4. two_level ----------

// MOVE and COMPUTE switch off one half of the work. That is how the two probes are made.
template <class S, bool MOVE, bool COMPUTE> __global__ void two_level(const half* a, const half* b, half* c, int n, int line) {
    Sums<S> sums = {};
    uint4 coming[S::EACH];
    int tiles = (n + S::DEPTH - 1) / S::DEPTH - SLIP;
    for (int i = threadIdx.x; i < S::MOVES; i += S::THREADS) *place<S>(0, i) = *far<S>(a, b, 0, i, line);
    for (int t = 0; t < tiles; t++) {
        __syncthreads();
        bool more = MOVE && t + 1 < tiles;
#pragma unroll
        for (int e = 0; e < S::EACH; e++) // the loads set off; nobody waits for them yet
            if (more) coming[e] = *far<S>(a, b, t + 1, threadIdx.x + e * S::THREADS, line);
        if (COMPUTE) multiply_tile<S>(sums, near + (MOVE ? t % 2 : 0) * S::TILE);
#pragma unroll
        for (int e = 0; e < S::EACH; e++)
            if (more) *place<S>((t + 1) % 2, threadIdx.x + e * S::THREADS) = coming[e];
    }
    write_out<S>(sums, c, line);
}

// ---------- 5. three_level ----------

#if SM >= 80
template <class S> __device__ __forceinline__ void set_off(const half* a, const half* b, int t, int line) {
#pragma unroll
    for (int e = 0; e < S::EACH; e++) {
        int i = threadIdx.x + e * S::THREADS;
        unsigned to = __cvta_generic_to_shared(place<S>(t % S::STAGES, i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to), "l"(far<S>(a, b, t, i, line)));
    }
}

template <class S, bool MOVE, bool COMPUTE> __global__ void three_level(const half* a, const half* b, half* c, int n, int line) {
    Sums<S> sums = {};
    int tiles = (n + S::DEPTH - 1) / S::DEPTH - SLIP;
    for (int t = 0; t < S::STAGES - 1; t++) {
        if (t < tiles) set_off<S>(a, b, t, line);
        asm volatile("cp.async.commit_group;");
    }
    for (int t = 0; t < tiles; t++) {
        asm volatile("cp.async.wait_group %0;" :: "n"(S::STAGES - 2)); // my part of tile t is here
        __syncthreads();                                               // everybody's is, and t - 1 is used up
        int next = t + S::STAGES - 1;
        if (MOVE && next < tiles) set_off<S>(a, b, next, line);
        asm volatile("cp.async.commit_group;");
        if (!COMPUTE) continue;
        const half* tile = near + (MOVE ? t % S::STAGES : 0) * S::TILE;
        Held<S> held[2];
        fetch<S>(held[0], tile, 0);
#pragma unroll
        for (int k = 0; k < S::DEPTH; k += K) {
            if (k + K < S::DEPTH) fetch<S>(held[(k / K + 1) % 2], tile, k + K);
            multiply<S>(sums, held[k / K % 2]);
        }
    }
    write_out<S>(sums, c, line);
}
#endif

// ---------- running and checking ----------

constexpr int PAD = 256; // the matrices are stored with zeros up to a multiple of this

struct Problem {
    int n, line;
    half *a, *b, *c;
};

__global__ void fill(half* x, int n, int line, unsigned long long seed) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    x[(size_t)row * line + col] = __float2half(row < n && col < n ? dense(seed + (unsigned long long)row * n + col) : 0);
}
constexpr unsigned long long SEED_B = 1ull << 40;

Problem problem(int n) {
    int line = (n + PAD - 1) / PAD * PAD;
    size_t all = (size_t)line * line;
    Problem p = {n, line, on_gpu<half>(all), on_gpu<half>(all), on_gpu<half>(all)};
    dim3 blocks(line / 16, line / 16), threads(16, 16);
    fill<<<blocks, threads>>>(p.a, n, line, 0);
    fill<<<blocks, threads>>>(p.b, n, line, SEED_B);
    OK(cudaDeviceSynchronize());
    return p;
}
void release(Problem p) { OK(cudaFree(p.a)); OK(cudaFree(p.b)); OK(cudaFree(p.c)); }

// The plain loop on the CPU, for `some` cells spread over the matrix (or for all of them).
bool agrees(Problem p, size_t some = 0) {
    auto c = from_gpu(p.c, (size_t)p.line * p.line);
    size_t all = (size_t)p.n * p.n, count = some ? some : all;
    for (size_t s = 0; s < count; s++) {
        size_t at = some ? mix(s + 77) % all : s;
        unsigned long long row = at / p.n, col = at % p.n;
        double sum = 0, size = 0;
        for (unsigned long long k = 0; k < (unsigned long long)p.n; k++) {
            double x = (double)dense(row * p.n + k) * dense(SEED_B + k * p.n + col);
            sum += x, size += std::abs(x);
        }
        double got = __half2float(c[row * p.line + col]);
        if (!(std::abs(got - sum) <= 1e-3 * std::abs(sum) + 1e-5 * size)) return false;
    }
    return true;
}

struct Version {
    std::string name, shape;
    std::function<void(Problem)> run;
};

Version one_per_cell(const char* name, void (*kernel)(const half*, const half*, half*, int, int), int side) {
    return {name, "", [=](Problem p) {
        int blocks = (p.n + side - 1) / side;
        kernel<<<dim3(blocks, blocks), dim3(side, side)>>>(p.a, p.b, p.c, p.n, p.line);
    }};
}

template <class S> Version blocks_of(const char* name, void (*kernel)(const half*, const half*, half*, int, int), int stages) {
    char shape[100];
    snprintf(shape, sizeof shape, "block %dx%dx%d, warp %dx%d, %d threads, %d stages, %zu bytes shared", S::ROWS, S::COLS,
             S::DEPTH, S::WARP_ROWS, S::WARP_COLS, S::THREADS, stages, stages * S::TILE * sizeof(half));
    OK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, stages * S::TILE * sizeof(half)));
    return {name, shape, [=](Problem p) {
        dim3 blocks((p.n + S::COLS - 1) / S::COLS, (p.n + S::ROWS - 1) / S::ROWS);
        kernel<<<blocks, S::THREADS, stages * S::TILE * sizeof(half)>>>(p.a, p.b, p.c, p.n, p.line);
    }};
}

template <class S> std::vector<Version> family() {
    return {
        blocks_of<S>("tensor", tensor<S>, 1),
        blocks_of<S>("two_level", two_level<S, true, true>, 2),
#if SM >= 80
        blocks_of<S>("three_level", three_level<S, true, true>, S::STAGES),
        blocks_of<typename S::Unpadded>("three_level, rows unpadded", three_level<typename S::Unpadded, true, true>, S::STAGES),
        blocks_of<S>("only_compute", three_level<S, false, true>, S::STAGES),
        blocks_of<typename S::Unpadded>("only_compute, rows unpadded", three_level<typename S::Unpadded, false, true>, S::STAGES),
        blocks_of<S>("only_move", three_level<S, true, false>, S::STAGES),
#else
        blocks_of<typename S::Unpadded>("two_level, rows unpadded", two_level<typename S::Unpadded, true, true>, 2),
        blocks_of<S>("only_compute", two_level<S, false, true>, 2),
        blocks_of<typename S::Unpadded>("only_compute, rows unpadded", two_level<typename S::Unpadded, false, true>, 2),
        blocks_of<S>("only_move", two_level<S, true, false>, 2),
#endif
    };
}

std::vector<std::vector<Version>> families() {
    return {
        family<Shape<128, 128, 32, 64, 32, 3>>(),
        family<Shape<128, 128, 32, 64, 64, 3>>(),
        family<Shape<128, 256, 32, 64, 64, 3>>(),
#if SM >= 80
        family<Shape<128, 128, 32, 64, 32, 4>>(),
        family<Shape<128, 128, 32, 64, 64, 4>>(),
        family<Shape<256, 128, 32, 64, 64, 3>>(),
#else
        family<Shape<128, 128, 16, 64, 64, 3>>(),
        family<Shape<128, 256, 16, 64, 64, 3>>(),
#endif
    };
}

bool probe(const Version& v) { return v.name.rfind("only", 0) == 0; }

void add(Report& report, const char* what, const Version& v, Problem p, size_t sampled) {
    auto ms = measure([&] { v.run(p); });
    double n = p.n;
    report.add(Row().text("what", what).text("version", v.name).text("shape", v.shape).num("n", n)
                   .put("timed_result_checked", probe(v) ? "null" : agrees(p, sampled) ? "true" : "false")
                   .speed(ms, 2 * n * n * n, "gflops"));
}

int main(int argc, char** argv) {
    auto all = families();
    std::vector<Version> plain = {one_per_cell("naive", naive, 16), one_per_cell("tiled", tiled, T)};
    if (!(argc > 2 && has(argc, argv, "measure"))) {
        Checks checks;
        for (int n : {32, 96, 320}) {
            Problem p = problem(n);
            auto check = [&](const Version& v) {
                if (probe(v)) return;
                OK(cudaMemset(p.c, 0x7f, (size_t)p.line * p.line * sizeof(half))); // not a number
                v.run(p);
                OK(cudaGetLastError());
                checks.see(v.name + " " + v.shape + " n=" + std::to_string(n), agrees(p));
            };
            for (auto& v : plain) check(v);
            for (auto& f : all) for (auto& v : f) check(v);
            release(p);
        }
        return checks.result();
    }
    Report report;
    bool quick = has(argc, argv, "quick");
    // Which shape suits this card? The pipelined version of each, at one size.
    Problem p = problem(quick ? 1024 : 4096);
    size_t best = 0;
    double least = 1e30;
    for (size_t f = 0; f < all.size(); f++) {
        for (size_t i = 1; i < all[f].size(); i++) add(report, "shapes", all[f][i], p, 64);
        size_t main_version = SM >= 80 ? 2 : 1;
        double ms = median(measure([&] { all[f][main_version].run(p); }));
        if (ms < least) least = ms, best = f;
    }
    release(p);
    for (int n : {64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
        if (quick && n > 1024) break;
        Problem p = problem(n);
        for (auto& v : plain) if (n <= 4096) add(report, "steps", v, p, 64);
        for (auto& v : all[best]) add(report, "steps", v, p, 64);
        release(p);
    }
    report.write(argv[2]);
}
