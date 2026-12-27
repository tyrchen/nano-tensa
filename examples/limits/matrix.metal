// The ruler for the matrix units of the GPU cores. They can only be reached through Metal 4's tensor
// operations: the program states the shape of a product and the hardware does it. Both matrices and the
// result stay in registers. IN, OUT, ROWS, COLS and INNER are set by the program.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// One SIMD group adds the same product to its result again and again. The numbers are small whole
// numbers, so every sum is exact and the program can check all of them.
kernel void products(device OUT* out, constant uint& rounds, uint i [[thread_position_in_grid]]) {
    constexpr auto shape = matmul2d_descriptor(ROWS, COLS, INNER, false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> product;
    auto a = product.get_left_input_cooperative_tensor<IN, IN, OUT>();
    auto b = product.get_right_input_cooperative_tensor<IN, IN, OUT>();
    auto c = product.get_destination_cooperative_tensor<decltype(a), decltype(b), OUT>();
    uint group = i / 32;
    for (ushort n = 0; n < a.get_capacity(); n++) {
        if (!a.is_valid_element(n)) continue;
        auto at = a.get_multidimensional_index(n); // column first
        a[n] = IN((at[0] + 2 * at[1] + group) % 3);
    }
    for (ushort n = 0; n < b.get_capacity(); n++) {
        if (!b.is_valid_element(n)) continue;
        auto at = b.get_multidimensional_index(n);
        b[n] = IN((2 * at[0] + at[1]) % 3);
    }
    for (ushort n = 0; n < c.get_capacity(); n++) c[n] = 0;
    for (uint r = 0; r < rounds; r++) product.run(a, b, c);
    for (ushort n = 0; n < c.get_capacity(); n++) {
        if (!c.is_valid_element(n)) continue;
        auto at = c.get_multidimensional_index(n);
        out[(group * ROWS + at[1]) * COLS + at[0]] = c[n];
    }
}
