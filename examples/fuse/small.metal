// One row, several ways. GROUPS SIMD groups share it; PARTS says which steps the kernel does.
#include <metal_stdlib>
using namespace metal;

// add, norm, weigh. With one SIMD group this is what the compiler of src/fuse.rs writes.
kernel void norm_groups(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                        device const float* w [[buffer(2)]], device float* x [[buffer(3)]],
                        device float* y [[buffer(4)]], constant uint& cols [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]], uint at [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],
                        threadgroup float* parts [[threadgroup(0)]]) {
    float sum = 0;
    for (uint c = at; c < cols; c += 32 * GROUPS) {
        float v = a[row * cols + c] + b[row * cols + c];
        sum += v * v;
    }
    sum = simd_sum(sum);
#if GROUPS > 1
    if (lane == 0) parts[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (uint g = 0; g < GROUPS; g++) sum += parts[g];
#endif
    for (uint c = at; c < cols; c += 32 * GROUPS) {
        uint i = row * cols + c;
        float v = a[i] + b[i];
        x[i] = v;
        y[i] = v * rsqrt(sum / cols + 1e-6f) * w[c];
    }
}

// norm and weigh, for rows of 128.
kernel void norm_weigh(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                       device float* y [[buffer(2)]], constant uint& cols [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]], uint at [[thread_index_in_threadgroup]],
                       uint group [[simdgroup_index_in_threadgroup]], threadgroup float* parts [[threadgroup(0)]]) {
    float sum = 0;
    for (uint c = at; c < cols; c += 32 * GROUPS) sum += x[row * cols + c] * x[row * cols + c];
    parts[group] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (uint g = 0; g < GROUPS; g++) sum += parts[g];
    for (uint c = at; c < cols; c += 32 * GROUPS) {
        y[row * cols + c] = x[row * cols + c] * rsqrt(sum / cols + 1e-6f) * w[c];
    }
}

kernel void gate_weigh(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                       device float* y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = up[i] * (gate[i] / (1 + exp(-gate[i])));
}

// The gate of the feed-forward step in one kernel: two products with 4-bit weights, silu, multiply.
float widen4(ushort upper) { return as_type<float>(uint(upper) << 16); }
float one_row(device const float* a, device const uchar* b, uint cell, uint cols, uint inner, uint lane) {
    device const uint4* steps = (device const uint4*)(b + cell * inner / 2);
    device const ushort* scales = (device const ushort*)(b + cols * inner / 2) + cell * inner / 32;
    float sum = 0;
    for (uint g = lane; g < inner / 32; g += 32) {
        uint4 group = steps[g];
        float part = 0;
        for (uint k = 0; k < 32; k++) part += a[g * 32 + k] * (int(group[k / 8] >> (k % 8 * 4) & 15) - 8);
        sum += part * widen4(scales[g]);
    }
    return simd_sum(sum);
}
[[max_total_threads_per_threadgroup(32)]]
kernel void gate_four(device const float* a [[buffer(0)]], device const uchar* gate [[buffer(1)]],
                      device const uchar* up [[buffer(2)]], device float* y [[buffer(3)]],
                      constant uint2& p [[buffer(4)]], uint cell [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    float g = one_row(a, gate, cell, p.x, p.y, lane), u = one_row(a, up, cell, p.x, p.y, lane);
    if (lane == 0) y[cell] = u * (g / (1 + exp(-g)));
}
