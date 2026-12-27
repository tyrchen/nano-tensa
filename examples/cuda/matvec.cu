// y = W x with weights that no cache can hold, stored in three ways: 32, 16 and 4 bits. Then the same
// weights, moved once, for 1 to 64 people at a time.
#include "common.h"

typedef __half half;

// Every weight format is moved 16 bytes at a time. EACH is the number of weights in them.
struct Full {
    static constexpr int EACH = 4;
    static constexpr const char* NAME = "fp32";
    __host__ __device__ static void open(uint4 raw, half, float* w) { memcpy(w, &raw, 16); }
};
struct Half {
    static constexpr int EACH = 8;
    static constexpr const char* NAME = "fp16";
    __host__ __device__ static void open(uint4 raw, half, float* w) {
        half h[8];
        memcpy(h, &raw, 16);
#pragma unroll
        for (int i = 0; i < 8; i++) w[i] = __half2float(h[i]);
    }
};
// 32 weights are 32 codes from 0 to 15 and one scale in half precision: 4.5 bits per weight.
struct Four {
    static constexpr int EACH = 32;
    static constexpr const char* NAME = "4 bit";
    __host__ __device__ static void open(uint4 raw, half scale, float* w) {
        const unsigned* codes = (const unsigned*)&raw;
        float s = __half2float(scale);
#pragma unroll
        for (int i = 0; i < 32; i++) w[i] = (int(codes[i / 8] >> (i % 8 * 4) & 15) - 8) * s;
    }
};

__device__ float warp_sum(float x) {
    for (int step = 16; step; step /= 2) x += __shfl_xor_sync(~0u, x, step);
    return x;
}

// Which column does the j-th weight of the i-th 16 bytes of a row belong to? In PLAIN order they follow one
// another. But then the threads of a warp need numbers of x that lie far apart, in up to 32 different cache
// lines at once. In the other order, the first 4 weights of all 32 threads take 128 neighbouring columns,
// the next 4 the 128 after that, and x too is read side by side.
template <class F, bool PLAIN> __host__ __device__ __forceinline__ int column(int i, int j) {
    return PLAIN ? i * F::EACH + j : i / 32 * 32 * F::EACH + j / 4 * 128 + i % 32 * 4 + j % 4;
}

// One warp per row. Its 32 threads read the row side by side, 512 bytes at a time, and open the
// weights right in their registers. PEOPLE vectors x lie one after another.
template <class F, int PEOPLE, bool PLAIN>
__global__ void matvec(const uint4* weights, const half* scales, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    size_t first = (size_t)row * (cols / F::EACH);
    float sum[PEOPLE] = {};
    for (int i = lane; i < cols / F::EACH - SLIP; i += 32) {
        float w[F::EACH];
        F::open(weights[first + i], F::EACH == 32 ? scales[first + i] : half(), w);
#pragma unroll
        for (int p = 0; p < PEOPLE; p++) {
#pragma unroll
            for (int j = 0; j < F::EACH; j += 4) {
                float4 v = *(const float4*)(x + p * cols + column<F, PLAIN>(i, j));
                sum[p] += w[j] * v.x + w[j + 1] * v.y + w[j + 2] * v.z + w[j + 3] * v.w;
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PEOPLE; p++) {
        float all = warp_sum(sum[p]);
        if (lane == 0) y[(size_t)p * rows + row] = all;
    }
}

// ---------- weights that can be worked out again ----------

// The 16 bytes with number i, the same on both sides.
template <class F> __host__ __device__ uint4 raw(unsigned long long i) {
    uint4 r = {mix(i * 4), mix(i * 4 + 1), mix(i * 4 + 2), mix(i * 4 + 3)};
    float full[4];
    half halves[8];
    if (F::EACH == 4) for (int j = 0; j < 4; j++) full[j] = dense(i * 4 + j);
    if (F::EACH == 8) for (int j = 0; j < 8; j++) halves[j] = __float2half(dense(i * 8 + j));
    if (F::EACH == 4) memcpy(&r, full, 16);
    if (F::EACH == 8) memcpy(&r, halves, 16);
    return r;
}
__host__ __device__ inline half scale(unsigned long long i) { return __float2half(0.05f + mix(i + 5) % 1000 / 10000.0f); }

template <class F> __global__ void fill(uint4* weights, half* scales, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        weights[i] = raw<F>(i);
        if (F::EACH == 32) scales[i] = scale(i);
    }
}

constexpr int COLS = 4096, MOST = 64;

template <class F> struct Matrix {
    int rows;
    uint4* weights;
    half* scales;
    float *x, *y;
    std::vector<float> vectors;
    size_t moves() const { return (size_t)rows * (COLS / F::EACH); }
    size_t bytes() const { return moves() * (F::EACH == 32 ? 18 : 16); }

    explicit Matrix(int rows) : rows(rows), vectors(COLS * MOST) {
        weights = on_gpu<uint4>(moves());
        scales = on_gpu<half>(F::EACH == 32 ? moves() : 1);
        for (size_t i = 0; i < vectors.size(); i++) vectors[i] = dense((1ull << 50) + i);
        x = on_gpu(vectors);
        y = on_gpu<float>((size_t)rows * MOST);
        fill<F><<<4096, 256>>>(weights, scales, moves());
        OK(cudaDeviceSynchronize());
    }
    ~Matrix() { cudaFree(weights); cudaFree(scales); cudaFree(x); cudaFree(y); }

    template <int PEOPLE, bool PLAIN> void run() { matvec<F, PEOPLE, PLAIN><<<rows / 8, 256>>>(weights, scales, x, y, rows, COLS); }

    // The plain loop on the CPU, for `some` rows spread over the matrix (or all) and every person.
    template <bool PLAIN> bool agrees(int people, int some) {
        auto got = from_gpu(y, (size_t)rows * people);
        for (int s = 0; s < some; s++) {
            int row = some == rows ? s : mix(s + 9) % rows;
            for (int p = 0; p < people; p++) {
                double sum = 0, size = 0;
                for (int i = 0; i < COLS / F::EACH; i++) {
                    float w[F::EACH];
                    unsigned long long at = (unsigned long long)row * (COLS / F::EACH) + i;
                    F::open(raw<F>(at), scale(at), w);
                    for (int j = 0; j < F::EACH; j++) {
                        double t = (double)w[j] * vectors[(size_t)p * COLS + column<F, PLAIN>(i, j)];
                        sum += t, size += std::abs(t);
                    }
                }
                if (!(std::abs(got[(size_t)p * rows + row] - sum) <= 1e-5 * size)) return false;
            }
        }
        return true;
    }
};

template <class F, int PEOPLE, bool PLAIN = false> void check(Checks& checks) {
    Matrix<F> m(64);
    m.template run<PEOPLE, PLAIN>();
    checks.see(std::string("matvec ") + F::NAME + (PLAIN ? " in plain order" : "") + " for " + std::to_string(PEOPLE),
               m.template agrees<PLAIN>(PEOPLE, 64));
}

template <class F, int PEOPLE, bool PLAIN = false> void time(Report& report, Matrix<F>& m) {
    auto ms = measure([&] { m.template run<PEOPLE, PLAIN>(); });
    double t = median(ms) / 1e3, bytes = m.bytes(), weights = (double)m.rows * COLS;
    report.add(Row().text("what", "matvec").text("weights", F::NAME).text("order", PLAIN ? "plain" : "as read").num("people", PEOPLE).num("rows", m.rows).num("cols", COLS)
                   .num("weight_bytes", bytes).num("bits_per_weight", bytes * 8 / weights)
                   .num("billion_weights_per_s", weights / t / 1e9).num("gflops", 2 * weights * PEOPLE / t / 1e9)
                   .num("vectors_per_s", PEOPLE / t)
                   .put("timed_result_checked", m.template agrees<PLAIN>(PEOPLE, 16) ? "true" : "false")
                   .speed(ms, bytes, "gb_per_s"));
}

template <class F> void time_all(Report& report, size_t bytes) {
    Matrix<F> m(int(bytes / 16 / (COLS / F::EACH)));
    if (F::EACH > 4) time<F, 1, true>(report, m); // for 4 weights the two orders are the same
    if (F::EACH > 4) time<F, 16, true>(report, m);
    time<F, 1>(report, m);
    time<F, 2>(report, m);
    time<F, 4>(report, m);
    time<F, 8>(report, m);
    time<F, 16>(report, m);
    time<F, 32>(report, m);
    time<F, 64>(report, m);
}

int main(int argc, char** argv) {
    if (argc > 2 && has(argc, argv, "measure")) {
        Report report;
        size_t bytes = has(argc, argv, "quick") ? 64ull << 20 : 2ull << 30; // of codes; the scales come on top
        time_all<Full>(report, bytes);
        time_all<Half>(report, bytes);
        time_all<Four>(report, bytes);
        report.write(argv[2]);
        return 0;
    }
    Checks checks;
    check<Full, 1>(checks); check<Full, 64>(checks);
    check<Half, 1>(checks); check<Half, 64>(checks); check<Half, 1, true>(checks);
    check<Four, 1>(checks); check<Four, 64>(checks); check<Four, 1, true>(checks);
    return checks.result();
}
