// The rulers for the two limits. REAL, CHAINS, BUSY, TIMES and FROM are set by the program, which
// compiles one version of a kernel for every value it wants to try.
#include <metal_stdlib>
using namespace metal;

#ifndef REAL
#define REAL float
#endif
#ifndef CHAINS
#define CHAINS 8
#endif
#ifndef BUSY
#define BUSY 8
#endif
#ifndef TIMES
#define TIMES 1
#endif
#ifndef FROM
#define FROM 0
#endif
typedef vec<REAL, 4> REAL4;

// ---------- compute: multiply-adds on registers, no memory ----------

// The same loop as `ceiling` in src/kernels.metal, for any number type and any number of chains.
kernel void chains(device float4* out, constant uint& rounds, uint i [[thread_position_in_grid]]) {
    REAL4 x[CHAINS], m = REAL(0.999f + 1e-9f * i);
    for (uint j = 0; j < CHAINS; j++) x[j] = REAL4(i % 64 + j);
    for (uint r = 0; r < rounds; r++) {
        for (uint j = 0; j < CHAINS; j++) x[j] = fma(x[j], m, m);
    }
    float4 sum = 0;
    for (uint j = 0; j < CHAINS; j++) sum += float4(x[j]);
    out[i] = sum;
}

// ---------- moving: every SIMD group walks along the memory, 4 KB a step ----------

struct Walk {
    uint size;  // length of the memory, in float4
    uint steps; // steps of one SIMD group
    uint apart; // steps between the starting places of two neighbouring groups
    float seed;
};

// The 32 threads of a SIMD group read side by side. At the end of the memory the walk goes on from
// its beginning, so small memory is walked many times.
uint start(constant Walk& p, uint i) { return i / 32 * p.apart % (p.size / 256) * 256 + i % 32; }
uint next(constant Walk& p, uint at) { return at + 256 < p.size ? at + 256 : at + 256 - p.size; }

kernel void read(device const float4* x, device float4* out, constant Walk& p,
                 uint i [[thread_position_in_grid]]) {
    float4 sum = 0;
    for (uint s = 0, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
        for (uint j = 0; j < 8; j++) sum += x[at + j * 32];
    }
    out[i] = sum;
}

kernel void write(device float4* y, constant Walk& p, uint i [[thread_position_in_grid]]) {
    for (uint s = 0, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
        for (uint j = 0; j < 8; j++) y[at + j * 32] = p.seed + float((at + j * 32) % 1024);
    }
}

kernel void copy(device const float4* x, device float4* y, constant Walk& p,
                 uint i [[thread_position_in_grid]]) {
    for (uint s = 0, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
        for (uint j = 0; j < 8; j++) y[at + j * 32] = x[at + j * 32];
    }
}

// ---------- both: TIMES multiply-adds for every number that is read ----------

// Two numbers at a time: this shape came closest to the ceiling. With all eight at once, or four, the
// compiled kernel is slower, although the work is the same. With BUSY below 8 only some of the numbers
// are multiplied; the others are just added.
kernel void both(device const float4* x, device float4* out, constant Walk& p,
                 uint i [[thread_position_in_grid]]) {
    float4 y[8], v[8];
    for (uint j = 0; j < 8; j++) y[j] = 0;
    for (uint s = 0, at = start(p, i); s < p.steps; s++, at = next(p, at)) {
        for (uint j = 0; j < 8; j++) v[j] = x[at + j * 32];
        for (uint g = 0; g < 8; g += 2) {
            for (uint k = 0; k < TIMES; k++) {
                for (uint j = g; j < g + 2; j++) y[j] = j < BUSY ? fma(y[j], v[j], v[j]) : y[j] + v[j];
            }
        }
    }
    float4 sum = 0;
    for (uint j = 0; j < 8; j++) sum += y[j];
    out[i] = sum;
}

// ---------- the same small block, read from three places ----------

// FROM 0: copied into threadgroup memory first. 1: every threadgroup reads its own block of
// device memory. 2: all threadgroups read the same block of device memory.
kernel void block(device const float4* x, device float4* out, constant Walk& p,
                  threadgroup float4* near [[threadgroup(0)]],
                  uint i [[thread_position_in_grid]],
                  uint group [[threadgroup_position_in_grid]],
                  uint me [[thread_index_in_threadgroup]],
                  uint threads [[threads_per_threadgroup]]) {
    device const float4* mine = x + (FROM == 2 ? 0 : group * p.size);
    if (FROM == 0) {
        for (uint n = me; n < p.size; n += threads) near[n] = mine[n];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 sum = 0;
    uint at = (me / 32 * 256 + me % 32) % p.size;
    for (uint s = 0; s < p.steps; s++, at = next(p, at)) {
        for (uint j = 0; j < 8; j++) sum += FROM == 0 ? near[at + j * 32] : mine[at + j * 32];
    }
    out[i] = sum;
}

// ---------- who am I ----------

kernel void whoami(device uint4* out, uint i [[thread_position_in_grid]],
                   uint simd [[threads_per_simdgroup]], uint threads [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint group [[threadgroup_position_in_grid]]) {
    out[i] = uint4(simd, threads, lane, group);
}
