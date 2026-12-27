// Mixed precision: the numbers a product reads may be 16 bits wide; every sum, the loss and the weights that the
// optimizer keeps stay 32 bits wide. Apple lists the pairs of types a product on the matrix units may take
// (MPPTensorOpsMatMul2d.h in the SDK); every pair used here is on that list. Needs Metal 4, as blocks.metal.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ---------- from 32 bits to 16 ----------

// Round to the nearest 16-bit number. `scale` makes small gradients larger first, see mixed.rs.
template <typename N>
kernel void narrow(device const float* x [[buffer(0)]], device N* y [[buffer(1)]], constant float& scale [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    y[i] = N(x[i] * scale);
}
template [[host_name("narrow_bf16")]] kernel decltype(narrow<bfloat>) narrow<bfloat>;
template [[host_name("narrow_fp16")]] kernel decltype(narrow<half>) narrow<half>;

// And back to 32 bits, to look at a copy.
template <typename N>
kernel void widen(device const N* x [[buffer(0)]], device float* y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    y[i] = float(x[i]);
}
template [[host_name("widen_bf16")]] kernel decltype(widen<bfloat>) widen<bfloat>;
template [[host_name("widen_fp16")]] kernel decltype(widen<half>) widen<half>;

// Make every gradient so many times larger, in place: the loss is scaled before anything goes back.
kernel void scale(device float* x [[buffer(0)]], constant float& by [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    x[i] *= by;
}

// ---------- C = A x B, both 16 bits, the sum 32 ----------

struct MatMul { // as in kernels.metal
    uint rows, cols, inner;
    uint a_row, a_col, a_size;
    uint b_row, b_col, b_size;
};

constant int ROWS = 16, COLS = 32; // as in blocks.metal
typedef dextents<int, 2> Size;

// blocks.metal with 16-bit inputs. The destination is float, so the matrix unit adds up in 32 bits.
template <typename N, bool FLIP_A, bool FLIP_B>
[[max_total_threads_per_threadgroup(32)]]
kernel void product(device N* a [[buffer(0)]], device N* b [[buffer(1)]], device float* c [[buffer(2)]],
                    constant MatMul& p [[buffer(3)]], uint3 at [[thread_position_in_grid]]) {
    tensor<device N, Size, tensor_inline> A(a + at.z * p.a_size, FLIP_A ? Size(p.rows, p.inner) : Size(p.inner, p.rows));
    tensor<device N, Size, tensor_inline> B(b + at.z * p.b_size, FLIP_B ? Size(p.inner, p.cols) : Size(p.cols, p.inner));
    tensor<device float, Size, tensor_inline> C(c + at.z * p.rows * p.cols, Size(p.cols, p.rows));
    constexpr auto shape = matmul2d_descriptor(ROWS, COLS, static_cast<int>(dynamic_extent), FLIP_A, FLIP_B);
    matmul2d<shape, execution_simdgroup> product;
    int col = at.x / 32 * COLS, row = at.y * ROWS;
    auto left = FLIP_A ? A.slice(row, 0) : A.slice(0, row);
    auto top = FLIP_B ? B.slice(0, col) : B.slice(col, 0);
    auto cells = C.slice(col, row);
    product.run(left, top, cells);
}

#define PRODUCT(NAME, N, FLIP_A, FLIP_B) \
    template [[host_name(NAME)]] kernel decltype(product<N, FLIP_A, FLIP_B>) product<N, FLIP_A, FLIP_B>;
PRODUCT("product_bf16", bfloat, false, false)
PRODUCT("product_bf16_a", bfloat, true, false)
PRODUCT("product_bf16_b", bfloat, false, true)
PRODUCT("product_bf16_ab", bfloat, true, true)
PRODUCT("product_fp16", half, false, false)
PRODUCT("product_fp16_a", half, true, false)
PRODUCT("product_fp16_b", half, false, true)
PRODUCT("product_fp16_ab", half, true, true)

// ---------- the optimizer ----------

// The squared length of all gradients, needed before any weight may change. Every threadgroup adds up CHUNK numbers
// of one gradient and writes its sum to its own place in `parts`; `first` is the first place of this gradient.
constant uint CHUNK = 65536, THREADS = 256;

kernel void squares(device const float* grad [[buffer(0)]], device float* parts [[buffer(1)]],
                    constant uint2& p [[buffer(2)]], threadgroup float* sums [[threadgroup(0)]],
                    uint group [[threadgroup_position_in_grid]], uint at [[thread_index_in_threadgroup]],
                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint count = p.x, first = p.y, end = min((group + 1) * CHUNK, count);
    float sum = 0;
    for (uint i = group * CHUNK + at; i < end; i += THREADS) sum += grad[i] * grad[i];
    sum = simd_sum(sum);
    if (lane == 0) sums[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at == 0) {
        float all = 0;
        for (uint s = 0; s < THREADS / 32; s++) all += sums[s];
        parts[first + group] = all;
    }
}

// All parts in one sum: one threadgroup of 1024 threads.
kernel void total(device const float* parts [[buffer(0)]], device float* sum [[buffer(1)]],
                  constant uint& count [[buffer(2)]], threadgroup float* sums [[threadgroup(0)]],
                  uint at [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    float all = 0;
    for (uint i = at; i < count; i += 1024) all += parts[i];
    all = simd_sum(all);
    if (lane == 0) sums[simd] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at == 0) {
        float s = 0;
        for (uint k = 0; k < 32; k++) s += sums[k];
        sum[0] = s;
    }
}

struct Adam {
    float rate, decay, beta1, beta2, fix1, fix2;
    float grad_scale; // 1 / the number of tokens the loss was added up over
    float unscale;    // 1 / the scale of the loss
    float longest;    // the longest all gradients together may be; 0: no limit
};

// AdamW in one pass over a weight: take the scale back, cut the length, update the two averages and the weight, and
// write the 16-bit copy that the next step's products read. The weight itself stays 32 bits wide: a step is often
// smaller than the gap between two 16-bit numbers. M is the width of the averages.
template <typename M, typename C, bool COPY>
kernel void adam(device const float* grad [[buffer(0)]], device const float* sum [[buffer(1)]],
                 device float* w [[buffer(2)]], device M* mean [[buffer(3)]], device M* square [[buffer(4)]],
                 device C* copy [[buffer(5)]], constant Adam& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    float g = grad[i] * p.grad_scale;
    float length = sqrt(sum[0]) * p.grad_scale * p.unscale;
    if (!isfinite(length)) return; // a 16-bit number ran over somewhere: this step does not count
    float clip = p.longest > 0 && length > p.longest ? p.longest / length : 1.0f;
    g *= p.unscale * clip;
    float m = p.beta1 * float(mean[i]) + (1 - p.beta1) * g;
    float s = p.beta2 * float(square[i]) + (1 - p.beta2) * g * g;
    mean[i] = M(m);
    square[i] = M(s);
    float x = w[i] - p.rate * ((m * p.fix1) / (sqrt(s * p.fix2) + 1e-8f) + p.decay * w[i]);
    w[i] = x;
    if (COPY) copy[i] = C(x);
}

#define ADAM(NAME, M, C, COPY) template [[host_name(NAME)]] kernel decltype(adam<M, C, COPY>) adam<M, C, COPY>;
ADAM("adam_f32", float, float, false)
ADAM("adam_f32_bf16", float, bfloat, true)
ADAM("adam_f32_fp16", float, half, true)
ADAM("adam_bf16", bfloat, float, false)
ADAM("adam_bf16_bf16", bfloat, bfloat, true)

// Gradients of several pieces of text, gathered before one step: total += grad.
kernel void gather(device const float* grad [[buffer(0)]], device float* total [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    total[i] += grad[i];
}
