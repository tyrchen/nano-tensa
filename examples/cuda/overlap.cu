// The pipeline in product.h should move one tile while it multiplies another. On a T4 it takes about as long as
// doing one after the other. Why? Three suspects, and a variant of the kernel for each:
//   the power limit   the card lowers its clock when both run at once. So count clock ticks as well as
//                     milliseconds, and the energy of one product. Multiply zeros too, which needs less power
//   the warps         a warp that waits for its loads cannot multiply. So give the moving to other warps (apart)
//   the memory path   global loads and ldmatrix stand in each other's way. Then the multiplication itself takes
//                     more ticks while loads are under way (phases)
// The first one can also be taken away altogether: run.py --only overlap --clock 585 holds the card at a clock so
// low that it never meets its power limit.
#include <dlfcn.h>
#include <nvml.h>

#include <chrono>

#include "problem.h"

static_assert(MOVES % 512 == 0, "the movers take 4 x 128 pieces a round");
struct Mark { unsigned long long from, to, processor; };

constexpr int MOVERS = 128;

__device__ __forceinline__ void mark(Mark* marks, unsigned long long from) {
    __syncthreads();
    if (threadIdx.x) return;
    unsigned processor;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(processor));
    marks[blockIdx.y * gridDim.x + blockIdx.x] = {from, (unsigned long long)clock64(), processor};
}

// The same work as pipeline(), except that a half of it can be left out. Every block writes down when it began
// and ended, in ticks of its processor.
template <bool MOVE, bool COMPUTE> __global__ void together(Product p, Mark* marks) {
    unsigned long long from = clock64();
    Sums sums = {};
    uint4 coming[EACH];
    int tiles = (p.inner + DEPTH - 1) / DEPTH;
    for (int i = threadIdx.x; i < MOVES; i += THREADS) *place(0, i) = *far(p, 0, i);
    for (int t = 0; t < tiles; t++) {
        __syncthreads();
        bool more = MOVE && t + 1 < tiles;
#pragma unroll
        for (int e = 0; e < EACH; e++)
            if (more) coming[e] = *far(p, t + 1, threadIdx.x + e * THREADS);
        if (COMPUTE) multiply_tile(sums, near + (MOVE ? t % 2 : 0) * TILE);
#pragma unroll
        for (int e = 0; e < EACH; e++)
            if (more) *place((t + 1) % 2, threadIdx.x + e * THREADS) = coming[e];
    }
    write_out(sums, p);
    mark(marks, from);
}

// Again the same work, but MOVERS more threads do all the moving, and the first eight warps only multiply.
// (Told how many threads there will be, the compiler keeps to the registers that so many can have.)
template <bool MOVE, bool COMPUTE> __global__ __launch_bounds__(THREADS + MOVERS) void apart(Product p, Mark* marks) {
    unsigned long long from = clock64();
    int tiles = (p.inner + DEPTH - 1) / DEPTH, me = threadIdx.x - THREADS;
    if (me < 0) {
        Sums sums = {};
        __syncthreads();
        for (int t = 0; t < tiles; t++) {
            if (COMPUTE) multiply_tile(sums, near + (MOVE ? t % 2 : 0) * TILE);
            __syncthreads();
        }
        write_out(sums, p);
    } else {
        for (int t = 0; t <= tiles; t++) { // tile t comes while the others multiply tile t - 1
            if (t < (MOVE ? tiles : 1))
                for (int i = me; i < MOVES; i += 4 * MOVERS) {
                    uint4 coming[4];
#pragma unroll
                    for (int e = 0; e < 4; e++) coming[e] = *far(p, t, i + e * MOVERS);
#pragma unroll
                    for (int e = 0; e < 4; e++) *place(t % 2, i + e * MOVERS) = coming[e];
                }
            __syncthreads();
        }
    }
    mark(marks, from);
}

// A load that the compiler must leave where it stands: between two looks at the clock.
__device__ __forceinline__ uint4 set_off(const uint4* from) {
    uint4 x;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(from));
    return x;
}

// How many ticks a warp spends on each part of a round. AHEAD false: wait for the loads before multiplying.
constexpr int PARTS = 4;
template <bool MOVE, bool COMPUTE, bool AHEAD> __global__ void phases(Product p, unsigned long long* spent) {
    Sums sums = {};
    uint4 coming[EACH];
    unsigned long long ticks[PARTS] = {};
    int tiles = (p.inner + DEPTH - 1) / DEPTH;
    for (int i = threadIdx.x; i < MOVES; i += THREADS) *place(0, i) = *far(p, 0, i);
    long long last = clock64(), now;
    for (int t = 0; t < tiles; t++) {
        __syncthreads();
        now = clock64(), ticks[0] += now - last, last = now;
        bool more = MOVE && t + 1 < tiles;
#pragma unroll
        for (int e = 0; e < EACH; e++)
            if (more) coming[e] = set_off(far(p, t + 1, threadIdx.x + e * THREADS));
        if (!AHEAD && more) {
            unsigned long long any = 0;
#pragma unroll
            for (int e = 0; e < EACH; e++) any ^= (unsigned long long)coming[e].x << 32 | coming[e].w;
            // Look at what arrived, so that it has to be here. The numbers never add up to this one.
            asm volatile("{ .reg .pred q; setp.eq.u64 q, %0, 0x123456789abcdef1; @q trap; }" :: "l"(any));
        }
        now = clock64(), ticks[1] += now - last, last = now;
        if (COMPUTE) multiply_tile(sums, near + (MOVE ? t % 2 : 0) * TILE);
        now = clock64(), ticks[2] += now - last, last = now;
#pragma unroll
        for (int e = 0; e < EACH; e++)
            if (more) *place((t + 1) % 2, threadIdx.x + e * THREADS) = coming[e];
        now = clock64(), ticks[3] += now - last, last = now;
    }
    write_out(sums, p);
    if (threadIdx.x % 32 == 0)
        for (int i = 0; i < PARTS; i++) spent[((blockIdx.y * gridDim.x + blockIdx.x) * 8 + threadIdx.x / 32) * PARTS + i] = ticks[i];
}

// ---------- the card's own energy counter ----------

struct Energy { double joules, watts, capped; };

// Repeat the work for two seconds and count; then for one more, and ask. `capped` is how often the driver said that it holds the clock down because of
// the power limit. The library comes with the driver.
Energy energy(const std::function<void()>& work) {
    static void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    static nvmlDevice_t device;
    static auto joules = library ? (decltype(&nvmlDeviceGetTotalEnergyConsumption))dlsym(library, "nvmlDeviceGetTotalEnergyConsumption") : nullptr;
    static auto reasons = library ? (decltype(&nvmlDeviceGetCurrentClocksThrottleReasons))dlsym(library, "nvmlDeviceGetCurrentClocksThrottleReasons") : nullptr;
    static bool ready = joules && reasons && ((decltype(&nvmlInit_v2))dlsym(library, "nvmlInit_v2"))() == NVML_SUCCESS &&
        ((decltype(&nvmlDeviceGetHandleByIndex_v2))dlsym(library, "nvmlDeviceGetHandleByIndex_v2"))(0, &device) == NVML_SUCCESS;
    unsigned long long before, after, why;
    if (!ready || joules(device, &before) != NVML_SUCCESS) return {NAN, NAN, NAN};
    auto begin = std::chrono::steady_clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };
    int times = 0, capped = 0, asked = 0;
    while (seconds() < 2) gpu_ms(work, 10), times += 10;
    double spent = seconds();
    joules(device, &after);
    double all = (after - before) / 1000.0; // it counts in millijoules
    // A question to the driver takes longer than a product, so it must not be asked while the energy is counted.
    for (; seconds() < spent + 1; asked++) {
        gpu_ms(work, 20);
        std::atomic<bool> done{false};
        std::thread busy([&] { while (!done) gpu_ms(work, 5); });
        reasons(device, &why), capped += (why & nvmlClocksThrottleReasonSwPowerCap) != 0;
        done = true;
        busy.join();
    }
    return {all / times, all / spent, double(capped) / asked};
}

struct Variant { std::string name; std::function<void(Product)> run; bool checked, parts; int registers; };

template <class Kernel> int registers(Kernel kernel) {
    OK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * TILE * sizeof(half)));
    cudaFuncAttributes about;
    OK(cudaFuncGetAttributes(&about, kernel));
    printf("%d registers per thread, at most %d threads in a block\n", about.numRegs, about.maxThreadsPerBlock);
    return about.numRegs;
}

Mark* marks;
unsigned long long* spent;
constexpr int MOST_BLOCKS = 2048;

template <bool MOVE, bool COMPUTE, bool APART> Variant whole(const char* name) {
    auto kernel = APART ? apart<MOVE, COMPUTE> : together<MOVE, COMPUTE>;
    return {name, [=](Product p) {
        dim3 blocks((p.cols + COLS - 1) / COLS, (p.rows + ROWS - 1) / ROWS);
        kernel<<<blocks, THREADS + (APART ? MOVERS : 0), 2 * TILE * sizeof(half)>>>(p, marks);
    }, MOVE && COMPUTE, false, registers(kernel)};
}
template <bool MOVE, bool COMPUTE, bool AHEAD> Variant in_parts(const char* name) {
    auto kernel = phases<MOVE, COMPUTE, AHEAD>;
    return {name, [=](Product p) {
        dim3 blocks((p.cols + COLS - 1) / COLS, (p.rows + ROWS - 1) / ROWS);
        kernel<<<blocks, THREADS, 2 * TILE * sizeof(half)>>>(p, spent);
    }, MOVE && COMPUTE, true, registers(kernel)};
}

int main(int argc, char** argv) {
    marks = on_gpu<Mark>(MOST_BLOCKS), spent = on_gpu<unsigned long long>(MOST_BLOCKS * 8 * PARTS);
    std::vector<Variant> variants = {
        whole<true, true, false>("together"), whole<false, true, false>("only_compute"), whole<true, false, false>("only_move"),
        whole<true, true, true>("apart"), whole<false, true, true>("apart, only_compute"), whole<true, false, true>("apart, only_move"),
        in_parts<true, true, true>("parts"), in_parts<false, true, true>("parts, only_compute"),
        in_parts<true, false, true>("parts, only_move"), in_parts<true, true, false>("parts, wait before computing"),
    };
    if (!(argc > 2 && has(argc, argv, "measure"))) {
        Checks checks;
        for (int inner : {32, 333}) {
            Product p = problem(260, 520, inner);
            for (auto& v : variants) {
                if (!v.checked) continue;
                OK(cudaMemset(p.c, 0x7f, (size_t)up(p.rows) * p.line_b * sizeof(half)));
                v.run(planted(p));
                OK(cudaGetLastError());
                checks.see(v.name + " inner=" + std::to_string(inner), agrees(p));
            }
            release(p);
        }
        return checks.result();
    }
    Report report;
    int n = has(argc, argv, "quick") ? 1024 : 4096, blocks = n / COLS * (n / ROWS);
    for (int round = 0; round < 2; round++) for (bool zeros : {false, true}) {
        Product p = problem(n, n, n, zeros);
        for (auto& v : variants) {
            auto ms = measure([&] { v.run(p); });
            Row row;
            row.num("round", round).text("variant", v.name).text("numbers", zeros ? "zeros" : "dense").num("n", n).num("registers_per_thread", v.registers);
            row.put("timed_result_checked", !v.checked || zeros ? "null" : agrees(p, 64) ? "true" : "false").speed(ms, 2.0 * n * n * n, "gflops");
            if (v.parts) { // ticks per warp and round, the mean over all warps
                auto ticks = from_gpu(spent, blocks * 8 * PARTS);
                const char* names[PARTS] = {"ticks_waiting_for_the_block", "ticks_setting_off", "ticks_multiplying", "ticks_putting_away"};
                for (int i = 0; i < PARTS; i++) {
                    double sum = 0;
                    for (int w = 0; w < blocks * 8; w++) sum += ticks[w * PARTS + i];
                    row.num(names[i], sum / (blocks * 8) / (n / DEPTH));
                }
            } else { // the busiest processor, from its first block to its last; the last of the timed runs
                auto all = from_gpu(marks, blocks);
                std::vector<unsigned long long> from(4096, ~0ull), to(4096);
                for (auto& m : all) from[m.processor] = std::min(from[m.processor], m.from), to[m.processor] = std::max(to[m.processor], m.to);
                double most = 0;
                for (int i = 0; i < 4096; i++) if (to[i]) most = std::max(most, double(to[i] - from[i]));
                row.num("ticks", most).num("mhz", most / ms.back() / 1e3);
            }
            Energy e = energy([&] { v.run(p); });
            report.add(row.num("joules_per_product", e.joules).num("watts", e.watts).num("held_down_by_the_power_limit", e.capped));
        }
        release(p);
    }
    report.write(argv[2]);
}
