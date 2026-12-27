// One new token looks back: a question against everything in the cache. One idea at a time. The first rung is the
// engine as it was, three commands with a table of scores in between; its kernels are in src/kernels.metal.
//
// Set by the program: REAL, the numbers in the cache; HEADS, how many questions share one walk through the keys;
// AT_ONCE, how many positions a SIMD group compares before it adds up; FETCH, 1 to move everything and compute nothing;
// NEAR, 1 to compute everything from the first few positions, which are always at hand.
#include <metal_stdlib>
using namespace metal;

constant uint WIDTH = 128;                       // the length of a question, a key and a value
typedef vec<REAL, 4> real4;

struct Row {
    uint seen;        // positions in the cache, the new one included
    uint next, stack; // numbers from one position to the next, and from one stack of keys to the next
    uint teams;       // threadgroups that share the positions of one question
    float scale;
};

// Rung 2. One thread walks along a row, and never writes a score: it keeps the largest one so far and the sum. When
// a larger one turns up, everything added until then shrinks.
kernel void one_thread(device const float* q [[buffer(0)]], device const REAL* k [[buffer(1)]],
                       device const REAL* v [[buffer(2)]], device float* y [[buffer(3)]],
                       constant Row& p [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    device const packed_float4* Q = (device const packed_float4*)(q + row * WIDTH);
    k += row / 2 * p.stack; v += row / 2 * p.stack; // two questions for every stack of keys
    float top = -FLT_MAX, sum = 0;
    float4 mixed[WIDTH / 4] = {};
    for (uint j = 0; j < p.seen; j++) {
        device const real4* K = (device const real4*)(k + j * p.next);
        device const real4* V = (device const real4*)(v + j * p.next);
        float score = 0;
        for (uint i = 0; i < WIDTH / 4; i++) score += dot(float4(Q[i]), float4(K[i]));
        score *= p.scale;
        float higher = max(top, score), shrink = exp(top - higher), share = exp(score - higher);
        sum = sum * shrink + share;
        for (uint i = 0; i < WIDTH / 4; i++) mixed[i] = mixed[i] * shrink + share * float4(V[i]);
        top = higher;
    }
    for (uint i = 0; i < WIDTH / 4; i++) ((device packed_float4*)(y + row * WIDTH))[i] = mixed[i] / sum;
}

// What a walk over some of the positions leaves behind.
struct Walk { float top, sum; };

// Rungs 3 to 6. The 32 threads of a SIMD group walk side by side, and each looks after four of the 128 numbers. Many
// SIMD groups share the positions; at the end their pieces are brought to the same largest score and added up.
kernel void many_threads(device const float* q [[buffer(0)]], device const REAL* k [[buffer(1)]],
                         device const REAL* v [[buffer(2)]], device float* y [[buffer(3)]],
                         device Walk* walks_out [[buffer(4)]], constant Row& p [[buffer(5)]],
                         threadgroup float4* pieces [[threadgroup(0)]], threadgroup Walk* walks [[threadgroup(1)]],
                         uint at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint group [[simdgroup_index_in_threadgroup]],
                         uint groups [[simdgroups_per_threadgroup]]) {
    uint team = at % p.teams, row = at / p.teams * HEADS;
    k += row / 2 * p.stack; v += row / 2 * p.stack;
    float4 question[HEADS], mixed[HEADS];
    float top[HEADS], sum[HEADS];
    for (uint h = 0; h < HEADS; h++) {
        question[h] = float4(((device const packed_float4*)(q + (row + h) * WIDTH))[lane]) * p.scale;
        mixed[h] = 0; top[h] = -FLT_MAX; sum[h] = 0;
    }
    uint walkers = p.teams * groups, me = team * groups + group;
    for (uint first = me * AT_ONCE; first < p.seen; first += walkers * AT_ONCE) {
        float4 key[AT_ONCE], value[AT_ONCE];
        for (uint i = 0; i < AT_ONCE; i++) {
            uint j = min(NEAR ? (first + i) % 32 : first + i, p.seen - 1);
            key[i] = float4(((device const real4*)(k + j * p.next))[lane]);
            value[i] = float4(((device const real4*)(v + j * p.next))[lane]);
        }
        for (uint h = 0; h < HEADS; h++) {
#if FETCH
            for (uint i = 0; i < AT_ONCE; i++) mixed[h] += key[i] + value[i];
            sum[h] = 1; top[h] = 0;
#else
            vec<float, (AT_ONCE > 1 ? AT_ONCE : 2)> score = 0;
            for (uint i = 0; i < AT_ONCE; i++) score[i] = dot(question[h], key[i]);
            score = simd_sum(score);
            float higher = top[h];
            for (uint i = 0; i < AT_ONCE; i++) if (first + i < p.seen) higher = max(higher, score[i]);
            float shrink = exp(top[h] - higher);
            sum[h] *= shrink; mixed[h] *= shrink; top[h] = higher;
            for (uint i = 0; i < AT_ONCE; i++) {
                float share = first + i < p.seen ? exp(score[i] - higher) : 0;
                sum[h] += share; mixed[h] += share * value[i];
            }
#endif
        }
    }
    for (uint h = 0; h < HEADS; h++) {
        pieces[(group * HEADS + h) * 32 + lane] = mixed[h];
        if (lane == 0) walks[group * HEADS + h] = {top[h], sum[h]};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group > 0) return;
    for (uint h = 0; h < HEADS; h++) {
        float highest = -FLT_MAX, all = 0;
        float4 total = 0;
        for (uint g = 0; g < groups; g++) highest = max(highest, walks[g * HEADS + h].top);
        for (uint g = 0; g < groups; g++) {
            Walk walk = walks[g * HEADS + h];
            float shrink = exp(walk.top - highest);
            all += walk.sum * shrink;
            total += pieces[(g * HEADS + h) * 32 + lane] * shrink;
        }
        if (p.teams == 1) {
            ((device packed_float4*)(y + (row + h) * WIDTH))[lane] = total / all;
        } else { // another command puts the teams together
            ((device packed_float4*)(y + ((row + h) * p.teams + team) * WIDTH))[lane] = total;
            if (lane == 0) walks_out[(row + h) * p.teams + team] = {highest, all};
        }
    }
}

// The teams of a question, put together in the same way.
kernel void join(device const float* parts [[buffer(0)]], device const Walk* walks [[buffer(1)]],
                 device float* y [[buffer(2)]], constant uint& teams [[buffer(3)]],
                 uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float highest = -FLT_MAX, all = 0;
    float4 total = 0;
    for (uint t = 0; t < teams; t++) highest = max(highest, walks[row * teams + t].top);
    for (uint t = 0; t < teams; t++) {
        Walk walk = walks[row * teams + t];
        float shrink = exp(walk.top - highest);
        all += walk.sum * shrink;
        total += float4(((device const packed_float4*)(parts + (row * teams + t) * WIDTH))[lane]) * shrink;
    }
    ((device packed_float4*)(y + row * WIDTH))[lane] = total / all;
}
