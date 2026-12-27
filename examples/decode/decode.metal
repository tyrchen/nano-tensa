// One row times a matrix of 4-bit weights that lies on its side: open the weights while they are read. Each
// kernel changes one idea. 32 neighbours in a row of B share a scale. A step from -8 to 7 is stored as 0 to 15,
// two to a byte. First all steps of the matrix, row by row, then all scales, 16 bits each (the upper half of a
// 32-bit float).
#include <metal_stdlib>
using namespace metal;

struct Job { uint cols, inner; };
typedef device const uchar* Bytes;
typedef device const ushort* Scales;
float widen(ushort half_of_it) { return as_type<float>(uint(half_of_it) << 16); }
float total(float4 x) { return x.x + x.y + x.z + x.w; }

#define ARGUMENTS device const float* a [[buffer(0)]], Bytes b [[buffer(1)]], \
                  device float* c [[buffer(2)]], constant Job& p [[buffer(3)]]
// The steps and the scales that belong to one row.
#define ROW(cell) Bytes B = b + (cell) * (p.inner / 2); \
                  Scales S = (Scales)(b + p.cols * p.inner / 2) + (cell) * (p.inner / 32)

// ---------- 1. one thread per cell, one weight at a time ----------

kernel void one_weight(ARGUMENTS, uint cell [[thread_position_in_grid]]) {
    ROW(cell);
    float sum = 0;
    for (uint k = 0; k < p.inner; k++) {
        int step = (B[k / 2] >> (k % 2 * 4) & 15) - 8;
        sum += a[k] * step * widen(S[k / 32]);
    }
    c[cell] = sum;
}

// ---------- 2. episode 7: 32 threads share a row. Everyone takes a byte, that is two weights ----------

kernel void shared_byte(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    ROW(cell);
    float sum = 0;
    for (uint i = lane; i < p.inner / 2; i += 32) {
        uint two = B[i];
        sum += (a[2 * i] * (int(two & 15) - 8) + a[2 * i + 1] * (int(two >> 4) - 8)) * widen(S[i / 16]);
    }
    sum = simd_sum(sum);
    if (lane == 0) c[cell] = sum;
}

// ---------- 3. everyone takes a whole group: 16 bytes, 32 weights, one scale ----------

kernel void whole_group(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    ROW(cell);
    float sum = 0;
    for (uint g = lane; g < p.inner / 32; g += 32) {
        uint4 group = ((device const uint4*)B)[g];
        float part = 0;
        for (uint k = 0; k < 32; k++) part += a[g * 32 + k] * (int(group[k / 8] >> (k % 8 * 4) & 15) - 8);
        sum += part * widen(S[g]);
    }
    sum = simd_sum(sum);
    if (lane == 0) c[cell] = sum;
}

// ---------- 4. open four weights with one operation: mask four bytes at once ----------

// Byte k of a group holds weight k and weight k + 16, so that four neighbours come out together.
kernel void four_at_once(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    ROW(cell);
    float sum = 0;
    for (uint g = lane; g < p.inner / 32; g += 32) {
        uint4 group = ((device const uint4*)B)[g];
        device const float4* x = (device const float4*)a + g * 8;
        float4 part = 0;
        for (uint j = 0; j < 4; j++) {
            part += x[j] * (float4(as_type<uchar4>(group[j] & 0x0F0F0F0F)) - 8);
            part += x[j + 4] * (float4(as_type<uchar4>(group[j] >> 4 & 0x0F0F0F0F)) - 8);
        }
        sum += total(part) * widen(S[g]);
    }
    sum = simd_sum(sum);
    if (lane == 0) c[cell] = sum;
}

// ---------- 5. the weights lie in the order in which the threads need x ----------

// In a round the 32 threads need 1,024 numbers of x. Above, each of them has 32 neighbours to itself. Here the
// first four weights of all threads belong to 128 neighbours, the next four to the 128 after them, and so on.
kernel void in_step(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    ROW(cell);
    float sum = 0;
    for (uint g = lane; g < p.inner / 32; g += 32) {
        uint4 group = ((device const uint4*)B)[g];
        device const float4* x = (device const float4*)a + (g - lane) * 8 + lane;
        float4 part = 0;
        for (uint j = 0; j < 4; j++) {
            part += x[j * 32] * (float4(as_type<uchar4>(group[j] & 0x0F0F0F0F)) - 8);
            part += x[(j + 4) * 32] * (float4(as_type<uchar4>(group[j] >> 4 & 0x0F0F0F0F)) - 8);
        }
        sum += total(part) * widen(S[g]);
    }
    sum = simd_sum(sum);
    if (lane == 0) c[cell] = sum;
}

// ---------- 6. all other choices in one kernel, set from outside ----------

// OPEN: 0 mask, 1 a table with 16 entries, 2 a table that has the scale in it already, 3 shift every weight alone
// REAL: the type of the products. WORDS: 32-bit words a thread takes at once; 4 are one group. ROWS: rows of B a
// SIMD group walks at the same time. THREADS: how many share a row. IN_STEP: the order of 5 instead of 4.
#ifndef OPEN
#define OPEN 0
#define REAL float
#define WORDS 4
#define ROWS 1
#define THREADS 32
#define IN_STEP 0
#endif
typedef vec<REAL, 4> Real4;

constant REAL STEPS[16] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};

Real4 open_four(uint word, uint high, thread const REAL* scaled) {
#if OPEN == 0
    return Real4(as_type<uchar4>(word >> high & 0x0F0F0F0F)) - 8;
#else
    Real4 w;
    for (uint i = 0; i < 4; i++) {
        uint code = word >> (high + 8 * i) & 15;
#if OPEN == 1
        w[i] = STEPS[code];
#elif OPEN == 2
        w[i] = scaled[code];
#else
        w[i] = REAL(int(code) - 8);
#endif
    }
    return w;
#endif
}

kernel void any(ARGUMENTS, uint at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint team = lane / THREADS, me = lane % THREADS;
    uint first = (at * (32 / THREADS) + team) * ROWS;
    float sum[ROWS] = {};
    // i counts pieces of WORDS words; a group has four words.
    for (uint i = me; i < p.inner / 8 / WORDS; i += THREADS) {
        for (uint r = 0; r < ROWS; r++) {
            ROW(first + r);
            device const uint* piece = (device const uint*)B + i * WORDS;
            for (uint from = 0; from < WORDS; from += 4) {
                uint word = i * WORDS + from, g = word / 4;
                float scale = widen(S[g]);
                REAL scaled[16];
#if OPEN == 2
                for (int k = 0; k < 16; k++) scaled[k] = (k - 8) * scale;
#endif
                Real4 part = 0;
                for (uint j = 0; j < min(4, WORDS); j++) {
                    uint n = word % 4 + j; // the word of the group
#if IN_STEP
                    device const float4* x = (device const float4*)a + (g - me) * 8 + me + n * 32;
                    uint far = 128;
#else
                    device const float4* x = (device const float4*)a + g * 8 + n;
                    uint far = 4;
#endif
                    part += Real4(x[0]) * open_four(piece[from + j], 0, scaled);
                    part += Real4(x[far]) * open_four(piece[from + j], 4, scaled);
                }
#if OPEN == 2
                sum[r] += total(float4(part));
#else
                sum[r] += total(float4(part)) * scale;
#endif
            }
        }
    }
    for (uint r = 0; r < ROWS; r++) {
#if THREADS == 32
        sum[r] = simd_sum(sum[r]);
#else
        for (uint far = 1; far < THREADS; far *= 2) sum[r] += simd_shuffle_xor(sum[r], far);
#endif
        if (me == 0 && first + r < p.cols) c[first + r] = sum[r];
    }
}

// ---------- 7. whole numbers: x is rounded to 8 bits as well ----------

// x comes as bytes from -127 to 127, with a scale of its own for every 32 neighbours behind them (32-bit floats).
kernel void whole_numbers(device const char* a [[buffer(0)]], Bytes b [[buffer(1)]],
                          device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                          uint cell [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    ROW(cell);
    device const float* scale_of_x = (device const float*)(a + p.inner);
    float sum = 0;
    for (uint g = lane; g < p.inner / 32; g += 32) {
        uint4 group = ((device const uint4*)B)[g];
        device const char4* x = (device const char4*)a + g * 8;
        int4 part = 0;
        for (uint j = 0; j < 4; j++) {
            part += int4(x[j]) * (int4(as_type<uchar4>(group[j] & 0x0F0F0F0F)) - 8);
            part += int4(x[j + 4]) * (int4(as_type<uchar4>(group[j] >> 4 & 0x0F0F0F0F)) - 8);
        }
        sum += (part.x + part.y + part.z + part.w) * scale_of_x[g] * widen(S[g]);
    }
    sum = simd_sum(sum);
    if (lane == 0) c[cell] = sum;
}

// ---------- the rulers ----------

// Fetch the steps and the scales as 4 does, and neither open nor multiply anything.
kernel void only_fetch(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    ROW(cell);
    uint4 mix = 0;
    uint scales = 0;
    for (uint g = lane; g < p.inner / 32; g += 32) {
        mix ^= ((device const uint4*)B)[g];
        scales += S[g];
    }
    uint one = simd_sum((mix.x ^ mix.y ^ mix.z ^ mix.w) + scales);
    if (lane == 0) c[cell] = one;
}

// The kernel of 4, but every row is the first row again: the numbers are always at hand, the work is the same.
kernel void at_hand(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    ROW(cell % 64);
    float sum = 0;
    for (uint g = lane; g < p.inner / 32; g += 32) {
        uint4 group = ((device const uint4*)B)[g];
        device const float4* x = (device const float4*)a + g * 8;
        float4 part = 0;
        for (uint j = 0; j < 4; j++) {
            part += x[j] * (float4(as_type<uchar4>(group[j] & 0x0F0F0F0F)) - 8);
            part += x[j + 4] * (float4(as_type<uchar4>(group[j] >> 4 & 0x0F0F0F0F)) - 8);
        }
        sum += total(part) * widen(S[g]);
    }
    sum = simd_sum(sum);
    if (lane == 0) c[cell] = sum;
}

// ---------- the same walk with wider weights, to compare ----------

kernel void full_32(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    device const packed_float4* B = (device const packed_float4*)(b + cell * p.inner * 4);
    float4 sums = 0;
    for (uint i = lane; i < p.inner / 4; i += 32) sums += ((device const float4*)a)[i] * float4(B[i]);
    float sum = simd_sum(total(sums));
    if (lane == 0) c[cell] = sum;
}

kernel void half_16(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    device const ushort4* B = (device const ushort4*)(b + cell * p.inner * 2);
    float4 sums = 0;
    // Eight weights are 16 bytes: a thread takes them together.
    for (uint i = lane; i < p.inner / 8; i += 32) {
        sums += ((device const float4*)a)[2 * i] * as_type<float4>(uint4(B[2 * i]) << 16);
        sums += ((device const float4*)a)[2 * i + 1] * as_type<float4>(uint4(B[2 * i + 1]) << 16);
    }
    float sum = simd_sum(total(sums));
    if (lane == 0) c[cell] = sum;
}

// 8 bits: a byte from -128 to 127, a scale for 32 neighbours, the scales behind the bytes.
kernel void byte_8(ARGUMENTS, uint cell [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    device const char4* B = (device const char4*)(b + cell * p.inner);
    Scales S = (Scales)(b + p.cols * p.inner) + cell * (p.inner / 32);
    float sum = 0;
    for (uint i = lane; i < p.inner / 16; i += 32) {
        float4 part = 0;
        for (uint j = 0; j < 4; j++) part += ((device const float4*)a)[4 * i + j] * float4(B[4 * i + j]);
        sum += total(part) * widen(S[i / 2]);
    }
    sum = simd_sum(sum);
    if (lane == 0) c[cell] = sum;
}
