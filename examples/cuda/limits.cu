// The two limits of the card: how fast it computes when nothing has to be moved, and how fast it moves
// when nothing has to be computed.
#include "common.h"
#include "tensor_core.h"

// ---------- compute: multiply-adds on registers, no memory ----------

template <typename T> __device__ T number(float x);
template <> __device__ float number<float>(float x) { return x; }
template <> __device__ __half2 number<__half2>(float x) { return __float2half2_rn(x); }
__device__ float add_mul(float x, float m) { return fmaf(x, m, m); }
__device__ __half2 add_mul(__half2 x, __half2 m) { return __hfma2(x, m, m); }
__device__ float total(float x) { return x; }
__device__ float total(__half2 x) { return __low2float(x) + __high2float(x); }

// CHAINS sums that do not wait for each other. T is one float, or two halves side by side.
template <typename T, int CHAINS> __global__ void chains(float* out, int rounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    T x[CHAINS], m = number<T>(0.999f);
#pragma unroll
    for (int j = 0; j < CHAINS; j++) x[j] = number<T>(i % 64 + j);
    for (int r = 0; r < rounds - SLIP; r++) {
#pragma unroll
        for (int j = 0; j < CHAINS; j++) x[j] = add_mul(x[j], m);
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < CHAINS; j++) sum += total(x[j]);
    out[i] = sum;
}

// The same idea for the Tensor Cores: every warp adds the product of a 16 x K and a K x 8 matrix to
// CHAINS results, again and again. Nothing leaves the registers until the end.
template <int CHAINS> __global__ void products(float4* out, int rounds, bool whole) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    unsigned a[K / 4], b[K / 8];
    float c[CHAINS][4] = {};
    for (int i = 0; i < K / 4; i++) a[i] = pair(whole, warp + lane * 8 + 2 * i);
    for (int i = 0; i < K / 8; i++) b[i] = pair(whole, lane * 8 + 2 * i + 1000);
    for (int r = 0; r < rounds - SLIP; r++) {
#pragma unroll
        for (int j = 0; j < CHAINS; j++) mma(c[j], a, b);
    }
    float4 sum = {};
#pragma unroll
    for (int j = 0; j < CHAINS; j++) sum.x += c[j][0], sum.y += c[j][1], sum.z += c[j][2], sum.w += c[j][3];
    out[warp * 32 + lane] = sum;
}

// ---------- moving: every warp walks along the memory, 4 KB a step ----------

struct Walk {
    unsigned size;  // length of the memory, in float4
    unsigned steps; // steps of one warp
    unsigned apart; // steps between the starting places of two neighbouring warps
};

// The 32 threads of a warp read side by side. At the end of the memory the walk goes on from its
// beginning, so small memory is walked many times.
__host__ __device__ unsigned start(Walk p, unsigned i) {
    return (unsigned long long)(i / 32) * p.apart % (p.size / 256) * 256 + i % 32;
}
__host__ __device__ unsigned next(Walk p, unsigned at) { return at + 256 < p.size ? at + 256 : at + 256 - p.size; }

__device__ void operator+=(float4& a, float4 b) { a.x += b.x, a.y += b.y, a.z += b.z, a.w += b.w; }

__global__ void read(const float4* x, float4* out, Walk p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 sum = {};
    for (unsigned s = SLIP, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
#pragma unroll
        for (int j = 0; j < 8; j++) sum += x[at + j * 32];
    }
    out[i] = sum;
}

__global__ void write(float4* y, Walk p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned s = SLIP, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = (at + j * 32) % 1024;
            y[at + j * 32] = {v, v, v, v};
        }
    }
}

__global__ void copy(const float4* x, float4* y, Walk p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned s = SLIP, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
#pragma unroll
        for (int j = 0; j < 8; j++) y[at + j * 32] = x[at + j * 32];
    }
}

// Shared memory: every block takes its own copy of 16 KB and then walks along that.
constexpr int NEAR = 1024;
__global__ void read_shared(const float4* x, float4* out, Walk p) {
    __shared__ float4 near[NEAR];
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int n = threadIdx.x; n < NEAR; n += blockDim.x) near[n] = x[n];
    __syncthreads();
    float4 sum = {};
    for (unsigned s = SLIP, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
#pragma unroll
        for (int j = 0; j < 8; j++) sum += near[at + j * 32];
    }
    out[i] = sum;
}

// The same memory, read by ldmatrix, the instruction that feeds the Tensor Cores: 32 rows of 16 bytes at a
// time, `apart` bytes from one row to the next. This is where the banks of shared memory show.
constexpr int LOADS = 8;
__global__ void read_fragments(unsigned* out, int rounds, int apart) {
    __shared__ __half near[4096 * 2];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int n = threadIdx.x; n < 8192; n += blockDim.x) near[n] = __float2half(n % 1000);
    __syncthreads();
    unsigned r[4], sum = 0;
    for (int s = SLIP; s < rounds; s++) {
#pragma unroll
        for (int j = 0; j < LOADS; j++) {
            ldmatrix<false>(r, near + i % 32 * (apart / 2) + j * 8);
            sum += r[0] + r[1] + r[2] + r[3];
        }
    }
    out[i] = sum;
}

__global__ void fill(float* x, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
        x[i] = mix(i) % 8;
}

// ---------- checks: the same loops on the CPU ----------

constexpr int BLOCK = 256;
int processors() {
    int n;
    OK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0));
    return n;
}

template <typename T, int CHAINS> void check_chains(Checks& checks, const char* name, int wide, float slack) {
    const int rounds = 20;
    float* out = on_gpu<float>(BLOCK);
    chains<T, CHAINS><<<1, BLOCK>>>(out, rounds);
    auto got = from_gpu(out, BLOCK);
    bool right = true;
    for (int i = 0; i < BLOCK; i++) {
        float sum = 0;
        for (int j = 0; j < CHAINS; j++) {
            float x = i % 64 + j, m = wide == 2 ? __half2float(__float2half_rn(0.999f)) : 0.999f;
            for (int r = 0; r < rounds; r++) x = fmaf(x, m, m);
            sum += x * wide;
        }
        right &= std::abs(got[i] - sum) <= slack * std::abs(sum);
    }
    checks.see(std::string("chains ") + name + " x" + std::to_string(CHAINS), right);
    OK(cudaFree(out));
}

// Small whole numbers, so every sum is exact. The layout of the fragments is the one in the PTX manual.
template <int CHAINS> void check_products(Checks& checks) {
    const int rounds = 50, warps = 8;
    float4* out = on_gpu<float4>(warps * 32);
    products<CHAINS><<<warps * 32 / BLOCK, BLOCK>>>(out, rounds, true);
    auto got = from_gpu(out, warps * 32);
    bool right = true;
    for (int warp = 0; warp < warps; warp++) {
        float a[16][K], b[K][8];
        for (int lane = 0; lane < 32; lane++) {
            for (int i = 0; i < K / 2; i++)
                a[lane / 4 + (i / 2 % 2) * 8][lane % 4 * 2 + i % 2 + i / 4 * 8] = whole_number(warp + lane * 8 + i);
            for (int i = 0; i < K / 4; i++)
                b[lane % 4 * 2 + i % 2 + i / 2 * 8][lane / 4] = whole_number(lane * 8 + i + 1000);
        }
        for (int lane = 0; lane < 32; lane++) for (int i = 0; i < 4; i++) {
            float sum = 0;
            for (int k = 0; k < K; k++) sum += a[lane / 4 + i / 2 * 8][k] * b[k][lane % 4 * 2 + i % 2];
            right &= (&got[warp * 32 + lane].x)[i] == sum * rounds * CHAINS;
        }
    }
    checks.see("products x" + std::to_string(CHAINS), right);
    OK(cudaFree(out));
}

// Thread `lane` gets two halves from row lane / 4 of each of the four 8 x 8 matrices.
void check_fragments(Checks& checks) {
    const int rounds = 3, apart = 80;
    unsigned* out = on_gpu<unsigned>(BLOCK);
    read_fragments<<<1, BLOCK>>>(out, rounds, apart);
    auto got = from_gpu(out, BLOCK);
    bool right = true;
    for (int i = 0; i < BLOCK; i++) {
        int lane = i % 32;
        unsigned sum = 0;
        for (int j = 0; j < LOADS; j++) for (int matrix = 0; matrix < 4; matrix++) {
            int at = (matrix * 8 + lane / 4) * (apart / 2) + j * 8 + lane % 4 * 2;
            __half two[2] = {__float2half_rn(at % 1000), __float2half_rn((at + 1) % 1000)};
            unsigned both;
            memcpy(&both, two, 4);
            sum += both * rounds;
        }
        right &= got[i] == sum;
    }
    checks.see("read_fragments", right);
    OK(cudaFree(out));
}

void check_moving(Checks& checks) {
    const unsigned size = 1024, threads = 512; // 16 KB
    Walk p = {size, 7, 3};
    float* x = on_gpu<float>(size * 4);
    fill<<<4, BLOCK>>>(x, size * 4);
    auto data = from_gpu((float4*)x, size);
    std::vector<float4> sums(threads, float4{});
    for (unsigned i = 0; i < threads; i++) {
        for (unsigned s = 0, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
            for (int j = 0; j < 8; j++) {
                float4 v = data[at + j * 32];
                sums[i].x += v.x, sums[i].y += v.y, sums[i].z += v.z, sums[i].w += v.w;
            }
        }
    }
    auto same = [](const std::vector<float4>& a, const std::vector<float4>& b) {
        return !memcmp(a.data(), b.data(), a.size() * sizeof(float4));
    };
    float4 *out = on_gpu<float4>(threads), *y = on_gpu<float4>(size);
    read<<<threads / BLOCK, BLOCK>>>((float4*)x, out, p);
    checks.see("read", same(from_gpu(out, threads), sums));
    read_shared<<<threads / BLOCK, BLOCK>>>((float4*)x, out, p);
    checks.see("read_shared", same(from_gpu(out, threads), sums));
    // One warp that takes every step once: a step left out leaves -1 behind.
    p = {size, size / 256, 0};
    std::vector<float4> blank(size, float4{-1, -1, -1, -1});
    for (int kind = 0; kind < 2; kind++) {
        OK(cudaMemcpy(y, blank.data(), size * sizeof(float4), cudaMemcpyHostToDevice));
        kind ? copy<<<1, 32>>>((float4*)x, y, p) : write<<<1, 32>>>(y, p);
        std::vector<float4> want(size);
        for (unsigned n = 0; n < size; n++) {
            float place = n % 1024;
            want[n] = kind ? data[n] : float4{place, place, place, place};
        }
        checks.see(kind ? "copy" : "write", same(from_gpu(y, size), want));
    }
    OK(cudaFree(x)); OK(cudaFree(out)); OK(cudaFree(y));
}

// ---------- measuring ----------

template <typename T, int CHAINS> void time_chains(Report& report, const char* type, int wide) {
    int blocks = processors() * 64, rounds = 16384 / CHAINS;
    float* out = on_gpu<float>(blocks * BLOCK);
    auto run = [&](int rounds) { return measure([&] { chains<T, CHAINS><<<blocks, BLOCK>>>(out, rounds); }); };
    double operations = 2.0 * wide * CHAINS * rounds * blocks * BLOCK;
    auto ms = run(rounds);
    report.add(Row().text("what", "chains").text("type", type).num("chains", CHAINS)
                   .num("twice_the_work_takes", median(run(rounds * 2)) / median(ms))
                   .speed(ms, operations, "gflops"));
    OK(cudaFree(out));
}

template <int CHAINS> void time_products(Report& report) {
    int blocks = processors() * 64, rounds = 16384 / CHAINS;
    float4* out = on_gpu<float4>(blocks * BLOCK);
    for (bool whole : {false, true}) {
        auto run = [&](int rounds) { return measure([&] { products<CHAINS><<<blocks, BLOCK>>>(out, rounds, whole); }); };
        double operations = 2.0 * 16 * 8 * K * CHAINS * rounds * blocks * (BLOCK / 32);
        auto ms = run(rounds);
        report.add(Row().text("what", "products").text("type", "fp16, added up in fp32").num("chains", CHAINS)
                       .text("numbers", whole ? "0, 1 and 2" : "dense").num("k_per_instruction", K)
                       .num("twice_the_work_takes", median(run(rounds * 2)) / median(ms))
                       .speed(ms, operations, "gflops"));
    }
    OK(cudaFree(out));
}

void time_moving(Report& report) {
    const size_t most = 2ull << 30;
    float *x = on_gpu<float>(most / 4), *y = on_gpu<float>(most / 4);
    fill<<<processors() * 64, BLOCK>>>(x, most / 4);
    int blocks = processors() * 64;
    unsigned warps = blocks * (BLOCK / 32);
    float4* out = on_gpu<float4>(blocks * BLOCK);
    // About 8 GB in all. Every warp starts where its neighbour will stop, so nothing is read a second
    // time before the whole memory has been read once.
    auto walk = [&](size_t bytes) {
        unsigned steps = unsigned((8ull << 30) / 4096 / warps);
        return Walk{unsigned(bytes / 16), steps, steps};
    };
    auto moved = [&](Walk p) { return double(p.steps) * warps * 4096; };
    for (size_t kb : {4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384, 24576,
                      32768, 40960, 49152, 65536, 131072, 262144, 524288, 1048576, 2097152}) {
        Walk p = walk(kb * 1024);
        auto ms = measure([&] { read<<<blocks, BLOCK>>>((float4*)x, out, p); });
        report.add(Row().text("what", "read").num("kilobytes", kb).num("moved_bytes", moved(p)).speed(ms, moved(p), "gb_per_s"));
    }
    Walk near = walk(16 << 10);
    auto ms = measure([&] { read_shared<<<blocks, BLOCK>>>((float4*)x, out, near); });
    report.add(Row().text("what", "read_shared").num("kilobytes", 16).num("moved_bytes", moved(near)).speed(ms, moved(near), "gb_per_s"));
    for (int apart : {16, 32, 64, 80, 128, 144}) {
        const int rounds = 2048;
        double bytes = 512.0 * LOADS * rounds * warps;
        ms = measure([&] { read_fragments<<<blocks, BLOCK>>>((unsigned*)out, rounds, apart); });
        report.add(Row().text("what", "read_fragments").num("bytes_from_row_to_row", apart).num("moved_bytes", bytes).speed(ms, bytes, "gb_per_s"));
    }
    Walk p = walk(most);
    ms = measure([&] { write<<<blocks, BLOCK>>>((float4*)y, p); });
    report.add(Row().text("what", "write").num("kilobytes", most >> 10).num("moved_bytes", moved(p)).speed(ms, moved(p), "gb_per_s"));
    ms = measure([&] { copy<<<blocks, BLOCK>>>((float4*)x, (float4*)y, p); });
    report.add(Row().text("what", "copy, reads and writes counted").num("kilobytes", most >> 10)
                   .num("moved_bytes", 2 * moved(p)).speed(ms, 2 * moved(p), "gb_per_s"));
    OK(cudaFree(x)); OK(cudaFree(y)); OK(cudaFree(out));
}

int main(int argc, char** argv) {
    if (argc > 2 && has(argc, argv, "measure")) {
        Report report;
        time_chains<float, 1>(report, "fp32", 1);
        time_chains<float, 2>(report, "fp32", 1);
        time_chains<float, 4>(report, "fp32", 1);
        time_chains<float, 8>(report, "fp32", 1);
        time_chains<float, 16>(report, "fp32", 1);
        time_chains<__half2, 4>(report, "fp16", 2);
        time_chains<__half2, 8>(report, "fp16", 2);
        time_products<1>(report);
        time_products<4>(report);
        time_products<8>(report);
        time_products<16>(report);
        time_moving(report);
        report.write(argv[2]);
        return 0;
    }
    Checks checks;
    check_chains<float, 1>(checks, "fp32", 1, 0);
    check_chains<float, 8>(checks, "fp32", 1, 0);
    check_chains<__half2, 8>(checks, "fp16", 2, 0.01f);
    check_products<1>(checks);
    check_products<8>(checks);
    check_moving(checks);
    check_fragments(checks);
    return checks.result();
}
