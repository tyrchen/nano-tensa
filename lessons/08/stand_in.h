// A stand-in for an NVIDIA card, for people who have none: just enough CUDA to run product.h on the CPU.
//
// It runs one block at a time and one thread at a time. A thread goes on until it has to wait: at __syncthreads
// for its block, at ldmatrix and mma for the other 31 of its warp. A warp gets as far as it can before the next
// one starts, so a thread that should have waited and did not finds memory that nobody has filled yet.
//
// It can show: numbers in the wrong place, a barrier that is missing, threads that wait for ever, writing outside
// of shared memory, whether the next tile sets off before the multiplication, and how many rows begin in the same
// bank. It cannot show how fast anything is, nor every mistake that needs threads to run truly at the same time.
// The banks are counted by the published rule (32 banks, 4 bytes each); no time is measured.
#pragma once
#define _XOPEN_SOURCE 700 // for ucontext.h on macOS
#define _DARWIN_C_SOURCE
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static // one block at a time, so what is static belongs to the block

struct dim3 {
    int x, y, z;
    dim3(int x = 1, int y = 1, int z = 1) : x(x), y(y), z(z) {}
};
inline dim3 threadIdx, blockIdx, blockDim;

// ---------- half precision ----------

struct __half { uint16_t bits; };
struct alignas(4) __half2 { __half x, y; };

inline float __half2float(__half h) {
    int e = h.bits >> 10 & 31, m = h.bits & 1023;
    float x = e == 31 ? NAN : e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return h.bits >> 15 ? -x : x;
}
inline __half __float2half(float x) { // numbers too small for 11 digits become 0; the tests use whole ones
    uint16_t sign = std::signbit(x) ? 0x8000 : 0;
    if (!(std::abs(x) < 65520)) return {uint16_t(sign | (x == x ? 0x7c00 : 0x7fff))};
    if (std::abs(x) < std::ldexp(1, -14)) return {sign};
    int e = std::ilogb(x), m = int(std::nearbyint(std::ldexp(std::abs(x), 10 - e)));
    return {uint16_t(sign | (((e + 15) << 10) + m - 1024))};
}
inline __half2 __floats2half2_rn(float x, float y) { return {__float2half(x), __float2half(y)}; }

// ---------- the card ----------

namespace card {
constexpr __half NOTHING = {0x7fff};  // not a number: what lies in memory before anybody writes
constexpr int MOST = 32 * 1024;       // numbers in the 64 KB of shared memory
constexpr int BEHIND = 4096;          // room behind it, to notice who writes too far

[[noreturn]] inline void stop(const std::string& why) {
    printf("%s(块 %d,%d 的线程 %d)\n", why.c_str(), blockIdx.x, blockIdx.y, threadIdx.x);
    fflush(stdout);
    _Exit(1);
}

enum State { READY, AT_BARRIER, WITH_WARP, DONE };
typedef void (*Together)(void* parts[32]);
struct Thread {
    ucontext_t place;
    std::vector<char> stack;
    State state;
    Together what; // the instruction that needs the whole warp, and my part of it
    void* part;
};
inline std::vector<Thread> threads;
inline ucontext_t scheduler;
inline std::function<void()> body;
inline int me;
inline bool backwards = false; // the last warp first, and the last thread first

// What the tests ask afterwards.
struct Load { int thread, small_products; const char* from; }; // products my warp had done when I set off
inline std::vector<Load> loads;
inline std::vector<int> small_products; // done by each warp of the running block
inline int queue;                       // the most rows of one 8 x 8 matrix that began in the same bank
} // namespace card

alignas(16) inline __half near[card::MOST + card::BEHIND];

namespace card {
inline bool is_near(const void* p) { return p >= near && p < near + MOST + BEHIND; }

inline void wait(State state) {
    threads[me].state = state;
    swapcontext(&threads[me].place, &scheduler);
}
inline void together(Together what, void* part) {
    threads[me].what = what, threads[me].part = part;
    wait(WITH_WARP);
}
inline void enter() {
    body();
    wait(DONE);
}

// Run a warp until all its threads wait for the block or are done.
inline void run_warp(int first) {
    for (;;) {
        for (int i = 0; i < 32; i++) {
            me = first + (backwards ? 31 - i : i);
            if (threads[me].state != READY) continue;
            threadIdx = {me % blockDim.x, me / blockDim.x};
            swapcontext(&scheduler, &threads[me].place);
        }
        void* parts[32];
        int with = 0;
        for (int i = 0; i < 32; i++) {
            Thread& t = threads[first + i];
            with += t.state == WITH_WARP && t.what == threads[first].what;
            parts[i] = t.part;
        }
        if (with == 0) return;
        if (with < 32) stop("一组 32 个线程没有一起执行同一条 ldmatrix 或 mma,会永远等下去");
        me = first;
        threads[first].what(parts);
        for (int i = 0; i < 32; i++) threads[first + i].state = READY;
    }
}

inline void run_block(size_t shared) {
    std::fill(near, near + MOST + BEHIND, NOTHING);
    int count = blockDim.x * blockDim.y, warps = count / 32;
    small_products.assign(warps, 0);
    threads.resize(std::max(threads.size(), size_t(count)));
    for (int i = 0; i < count; i++) {
        Thread& t = threads[i];
        t.stack.resize(64 * 1024);
        t.state = READY;
        getcontext(&t.place);
        t.place.uc_stack.ss_sp = t.stack.data(), t.place.uc_stack.ss_size = t.stack.size(), t.place.uc_link = nullptr;
        makecontext(&t.place, enter, 0);
    }
    for (;;) {
        for (int w = 0; w < warps; w++) run_warp((backwards ? warps - 1 - w : w) * 32);
        int waiting = 0;
        for (int i = 0; i < count; i++) waiting += threads[i].state == AT_BARRIER;
        if (waiting == 0) break;
        if (waiting < count) stop("有的线程在 __syncthreads 等,有的已经结束,会永远等下去");
        for (int i = 0; i < count; i++) threads[i].state = READY;
    }
    for (int i = shared / 2; i < MOST + BEHIND; i++)
        if (near[i].bits != NOTHING.bits) stop("写到这一块共享内存的外面去了");
}
} // namespace card

inline void __syncthreads() { card::wait(card::AT_BARRIER); }

template <class P> void launch(dim3 blocks, dim3 threads, size_t shared, void (*kernel)(P), P p) {
    if (shared > card::MOST * 2) card::stop("要的共享内存超过 64 KB,显卡会拒绝");
    blockDim = threads;
    card::body = [=] { kernel(p); };
    for (int y = 0; y < blocks.y; y++) for (int x = 0; x < blocks.x; x++) {
        blockIdx = {x, y};
        card::run_block(shared);
    }
}

// 16 bytes. Whoever copies them out of the card's memory leaves a note.
struct alignas(16) uint4 {
    unsigned x, y, z, w;
    uint4() {}
    uint4(const uint4& from) { *this = from; }
    uint4& operator=(const uint4& from) {
        if ((uintptr_t)this % 16 || (uintptr_t)&from % 16) card::stop("一次搬 16 字节,地址要是 16 的倍数");
        char* mine = card::threads[card::me].stack.data();
        const char* p = (const char*)&from;
        if (!card::is_near(p) && !(p >= mine && p < mine + card::threads[card::me].stack.size()))
            card::loads.push_back({card::me, card::small_products[card::me / 32], p});
        x = from.x, y = from.y, z = from.z, w = from.w;
        return *this;
    }
};

// ---------- the two instructions of a whole warp ----------
// Who holds what: https://docs.nvidia.com/cuda/parallel-thread-execution/ 9.7.16.5.7 (mma.m16n8k8) and
// 9.7.16.5.15 (ldmatrix).

inline float number(unsigned pair, int i) { return __half2float({uint16_t(pair >> 16 * i)}); }

// c += a x b, where c is 16 x 8, a is 16 x 8 and b is 8 x 8.
inline void mma(float c[4], const unsigned a[2], const unsigned b[1]) {
    struct Part { float* c; const unsigned *a, *b; } mine = {c, a, b};
    card::together([](void* parts[32]) {
        float A[16][8], B[8][8];
        for (int lane = 0; lane < 32; lane++) {
            Part& p = *(Part*)parts[lane];
            for (int i = 0; i < 4; i++) A[lane / 4 + i / 2 * 8][lane % 4 * 2 + i % 2] = number(p.a[i / 2], i % 2);
            for (int i = 0; i < 2; i++) B[lane % 4 * 2 + i][lane / 4] = number(p.b[0], i);
        }
        for (int lane = 0; lane < 32; lane++) for (int i = 0; i < 4; i++) for (int k = 0; k < 8; k++)
            ((Part*)parts[lane])->c[i] += A[lane / 4 + i / 2 * 8][k] * B[k][lane % 4 * 2 + i % 2];
        card::small_products[card::me / 32]++;
    }, &mine);
}

// Four 8 x 8 matrices. Every thread names the start of one row; `flip` hands them out by column.
template <bool flip> void ldmatrix(unsigned r[4], const __half* row) {
    struct Part { unsigned* r; const __half* row; } mine = {r, row};
    if (!card::is_near(row)) card::stop("ldmatrix 只能从共享内存里取");
    if ((uintptr_t)row % 16) card::stop("ldmatrix 的地址要是 16 的倍数");
    card::together([](void* parts[32]) {
        const __half* rows[32];
        for (int lane = 0; lane < 32; lane++) rows[lane] = ((Part*)parts[lane])->row;
        for (int m = 0; m < 4; m++) {
            int begin[32] = {};
            for (int i = 0; i < 8; i++) card::queue = std::max(card::queue, ++begin[(rows[m * 8 + i] - near) / 2 % 32]);
            for (int lane = 0; lane < 32; lane++) {
                int i = lane / 4, j = lane % 4 * 2;
                __half first = flip ? rows[m * 8 + j][i] : rows[m * 8 + i][j];
                __half second = flip ? rows[m * 8 + j + 1][i] : rows[m * 8 + i][j + 1];
                ((Part*)parts[lane])->r[m] = first.bits | unsigned(second.bits) << 16;
            }
        }
    }, &mine);
}
