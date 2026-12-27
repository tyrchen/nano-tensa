// C = A x B on the matrix units of the GPU. They are reached through Metal 4's tensor operations: the
// program states the shape of a product, and the hardware does it. A Mac without Metal 4 cannot compile
// this file; the engine then goes on without it.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MatMul { // as in kernels.metal
    uint rows, cols, inner;
    uint a_row, a_col, a_size;
    uint b_row, b_col, b_size;
};

constant int ROWS = 16, COLS = 32; // the cells of one SIMD group

// A matrix in memory. Sizes and places are written column first.
typedef dextents<int, 2> Size;
typedef tensor<device float, Size, tensor_inline> Matrix;

// One SIMD group per block of 16 x 32 cells. A block that sticks out over the edge of C is cut off there.
// Blocks with neighbouring numbers are computed at about the same time, so they should share what they fetch:
// blocks above each other need the same columns of B, blocks side by side the same rows of A. The numbers
// therefore run along the short side of C first, and the larger matrix is fetched once, not again and again.
template <bool FLIP_A, bool FLIP_B>
kernel void blocks(device float* a [[buffer(0)]],
                   device float* b [[buffer(1)]],
                   device float* c [[buffer(2)]],
                   constant MatMul& p [[buffer(3)]],
                   uint block [[threadgroup_position_in_grid]]) {
    uint across = (p.cols + COLS - 1) / COLS, down = (p.rows + ROWS - 1) / ROWS;
    uint batch = block / (across * down);
    bool down_first = p.rows < p.cols;
    uint x = down_first ? block / down % across : block % across;
    uint y = down_first ? block % down : block / across % down;
    Matrix A(a + batch * p.a_size, FLIP_A ? Size(p.rows, p.inner) : Size(p.inner, p.rows));
    Matrix B(b + batch * p.b_size, FLIP_B ? Size(p.inner, p.cols) : Size(p.cols, p.inner));
    Matrix C(c + batch * p.rows * p.cols, Size(p.cols, p.rows));
    constexpr auto shape =
        matmul2d_descriptor(ROWS, COLS, static_cast<int>(dynamic_extent), FLIP_A, FLIP_B);
    matmul2d<shape, execution_simdgroup> product;
    int col = x * COLS, row = y * ROWS;
    auto left = FLIP_A ? A.slice(row, 0) : A.slice(0, row);
    auto top = FLIP_B ? B.slice(0, col) : B.slice(col, 0);
    auto cells = C.slice(col, row);
    product.run(left, top, cells);
}

typedef decltype(blocks<false, false>) Blocks;
template [[host_name("matmul_blocks")]] kernel Blocks blocks<false, false>;
template [[host_name("matmul_blocks_a")]] kernel Blocks blocks<true, false>;
template [[host_name("matmul_blocks_b")]] kernel Blocks blocks<false, true>;
template [[host_name("matmul_blocks_ab")]] kernel Blocks blocks<true, true>;
