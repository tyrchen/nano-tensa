// 5. The matrix units, reached through Metal 4's tensor operations. The same as src/blocks.metal, but for
// other blocks (ROWS x COLS cells to a SIMD group) and other numbers (REAL). The sums are always FP32.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Job { uint rows, cols, inner, row, col, k, end, near; }; // as in ladder.metal
typedef dextents<int, 2> Size; // columns first
template <typename X> using Matrix = tensor<device X, Size, tensor_inline>;

kernel void units(device REAL* a [[buffer(0)]], device REAL* b [[buffer(1)]],
                  device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                  uint2 at [[threadgroup_position_in_grid]]) {
    int row = at.y * ROWS, col = at.x * COLS;
    Matrix<REAL> A(a, Size(p.inner, p.rows)), B(b, Size(p.cols, p.inner));
    Matrix<float> C(c, Size(p.cols, p.rows));
    constexpr auto shape = matmul2d_descriptor(ROWS, COLS, static_cast<int>(dynamic_extent));
    matmul2d<shape, execution_simdgroup> product;
    auto left = A.slice(0, row), top = B.slice(col, 0);
    auto cells = C.slice(col, row);
    product.run(left, top, cells);
}
