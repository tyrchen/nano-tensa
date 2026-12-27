// One row times a matrix that lies on its side: B is cols x inner, so every cell of the result needs one
// whole row of B, and every number of B is used once. Again each kernel changes one idea.
#include <metal_stdlib>
using namespace metal;

struct Job { uint cols, inner; };
typedef device const packed_float4* Four;
float total(float4 x) { return x.x + x.y + x.z + x.w; }

// ---------- 1. one thread per cell, one number at a time ----------

kernel void one_number(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                       device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                       uint cell [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint k = 0; k < p.inner; k++) sum += a[k] * b[cell * p.inner + k];
    c[cell] = sum;
}

// ---------- 2. four numbers at a time ----------

kernel void four_numbers(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                         device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                         uint cell [[thread_position_in_grid]]) {
    device const float* B = b + cell * p.inner;
    float4 sums = 0;
    for (uint i = 0; i < p.inner / 4; i++) sums += float4(((Four)a)[i]) * float4(((Four)B)[i]);
    float sum = total(sums);
    for (uint k = p.inner / 4 * 4; k < p.inner; k++) sum += a[k] * B[k];
    c[cell] = sum;
}

// ---------- 3. ROWS rows to a thread: each number of a is fetched once for all of them ----------

kernel void several_rows(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                         device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                         uint at [[thread_position_in_grid]]) {
    device const float* B = b + at * ROWS * p.inner;
    float4 sums[ROWS] = {};
    for (uint i = 0; i < p.inner / 4; i++) {
        float4 x = ((Four)a)[i];
        for (uint r = 0; r < ROWS; r++) sums[r] += x * float4(((Four)(B + r * p.inner))[i]);
    }
    for (uint r = 0; r < ROWS && at * ROWS + r < p.cols; r++) {
        float sum = total(sums[r]);
        for (uint k = p.inner / 4 * 4; k < p.inner; k++) sum += a[k] * B[r * p.inner + k];
        c[at * ROWS + r] = sum;
    }
}

// ---------- 4. the other way round: THREADS threads to a row, side by side ----------

// ROWS rows to a SIMD group, one after the other in memory, all of them walked at the same time.
// THREADS below 32 cuts the SIMD group into teams, and every team has rows of its own.
kernel void shared_row(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                       device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint team = lane / THREADS, me = lane % THREADS;
    uint cell = (group * (32 / THREADS) + team) * ROWS;
    device const float* B = b + cell * p.inner;
    float sum[ROWS];
#if WIDTH == 4
    float4 sums[ROWS] = {};
    for (uint i = me; i < p.inner / 4; i += THREADS) {
        float4 x = ((Four)a)[i];
        for (uint r = 0; r < ROWS; r++) sums[r] += x * float4(((Four)(B + r * p.inner))[i]);
    }
    for (uint r = 0; r < ROWS; r++) sum[r] = total(sums[r]);
    uint rest = p.inner / 4 * 4;
#else
    for (uint r = 0; r < ROWS; r++) sum[r] = 0;
    uint rest = 0;
#endif
    for (uint k = rest + me; k < p.inner; k += THREADS) {
        for (uint r = 0; r < ROWS; r++) sum[r] += a[k] * B[r * p.inner + k];
    }
    for (uint r = 0; r < ROWS; r++) {
#if THREADS == 32
        sum[r] = simd_sum(sum[r]);
#else
        // Everybody adds the sum of the neighbour 1, 2, 4 ... places away: at the end the team has its total.
        for (uint far = 1; far < THREADS; far *= 2) sum[r] += simd_shuffle_xor(sum[r], far);
#endif
        if (me == 0 && cell + r < p.cols) c[cell + r] = sum[r];
    }
}

// ---------- the ruler: fetch B in the same way, and multiply nothing ----------

kernel void only_fetch(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                       device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                       uint cell [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    device const float* B = b + cell * p.inner;
    float4 sums = 0;
    for (uint i = lane; i < p.inner / 4; i += 32) sums += float4(((Four)B)[i]);
    float sum = simd_sum(total(sums));
    if (lane == 0) c[cell] = sum;
}
