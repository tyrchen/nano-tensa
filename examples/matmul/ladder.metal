// C = A x B on the ordinary shader cores: four kernels, and each changes one idea of the one before.
// A is rows x inner, B is inner x cols, both stored row by row. The program sets R, C, S and T.
#include <metal_stdlib>
using namespace metal;

struct Job {
    uint rows, cols, inner; // the sizes of the matrices
    uint row, col, k;       // where this command begins
    uint end;               // and the k it stops at
    uint near;              // all ones; or 31, then a kernel reads the same 32 places again and again
};
typedef device const packed_float4* Four;

// ---------- 1. three plain loops: one thread per cell ----------

kernel void loops(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                  device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                  uint2 cell [[thread_position_in_grid]]) {
    uint row = p.row + cell.y, col = p.col + cell.x;
    float sum = p.k > 0 ? c[row * p.cols + col] : 0;
    for (uint k = p.k; k < p.end; k++) {
        sum += a[row * p.inner + (k & p.near)] * b[(k & p.near) * p.cols + col];
    }
    c[row * p.cols + col] = sum;
}

// ---------- 2. four cells next to each other: B is read along its rows ----------

kernel void four_cells(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                       device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                       uint2 at [[thread_position_in_grid]]) {
    uint row = at.y, col = at.x * 4;
    float4 sum = 0;
    for (uint k = 0; k < p.end; k++) {
        sum += a[row * p.inner + (k & p.near)] * float4(*(Four)(b + (k & p.near) * p.cols + col));
    }
    *(device packed_float4*)(c + row * p.cols + col) = sum;
}

// ---------- 3. a tile of R x 4C cells in registers: what is fetched is used for a whole row or column ----------

kernel void tile(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                 device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                 uint2 at [[thread_position_in_grid]]) {
    device const float* A = a + at.y * R * p.inner;
    device const float* B = b + at.x * 4 * C;
    float4 sum[R][C] = {};
    for (uint k = 0; k < p.end; k += 4) {
        float4 left[R]; // four columns of A
        for (uint r = 0; r < R; r++) left[r] = *(Four)(A + r * p.inner + (k & p.near));
        for (uint i = 0; i < 4; i++) {
            float4 top[C]; // one row of B
            for (uint j = 0; j < C; j++) top[j] = *(Four)(B + ((k + i) & p.near) * p.cols + j * 4);
            for (uint r = 0; r < R; r++) {
                for (uint j = 0; j < C; j++) sum[r][j] += left[r][i] * top[j];
            }
        }
    }
    device float* out = c + at.y * R * p.cols + at.x * 4 * C;
    for (uint r = 0; r < R; r++) {
        for (uint j = 0; j < C; j++) *(device packed_float4*)(out + r * p.cols + j * 4) = sum[r][j];
    }
}

// ---------- 4. 32 threads hold one large tile together: 8S x 8T cells, two numbers of each 8 x 8 a thread ----------

kernel void group(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                  device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                  uint2 at [[threadgroup_position_in_grid]]) {
    device const float* A = a + at.y * 8 * S * p.inner;
    device const float* B = b + at.x * 8 * T;
    simdgroup_float8x8 sum[S][T], left[S], top[T];
    for (uint i = 0; i < S; i++) {
        for (uint j = 0; j < T; j++) sum[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.end; k += 8) {
        for (uint i = 0; i < S; i++) simdgroup_load(left[i], A + i * 8 * p.inner + (k & p.near), p.inner);
        for (uint j = 0; j < T; j++) simdgroup_load(top[j], B + (k & p.near) * p.cols + j * 8, p.cols);
        for (uint i = 0; i < S; i++) {
            for (uint j = 0; j < T; j++) simdgroup_multiply_accumulate(sum[i][j], left[i], top[j], sum[i][j]);
        }
    }
    device float* out = c + at.y * 8 * S * p.cols + at.x * 8 * T;
    for (uint i = 0; i < S; i++) {
        for (uint j = 0; j < T; j++) simdgroup_store(sum[i][j], out + i * 8 * p.cols + j * 8, p.cols);
    }
}

// ---------- who stands next to whom? the plain loops once more ----------

// ON_ITS_SIDE: B is stored column by column, so one thread reads it number after number.
// ALONG_ROWS: the 32 neighbours of a SIMD group take 32 cells below each other, not side by side.
#ifdef ON_ITS_SIDE
kernel void neighbours(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                       device float* c [[buffer(2)]], constant Job& p [[buffer(3)]],
                       uint2 cell [[thread_position_in_grid]]) {
    uint row = ALONG_ROWS ? cell.x : cell.y, col = ALONG_ROWS ? cell.y : cell.x;
    float sum = 0;
    for (uint k = 0; k < p.end; k++) {
        sum += a[row * p.inner + k] * (ON_ITS_SIDE ? b[col * p.inner + k] : b[k * p.cols + col]);
    }
    c[row * p.cols + col] = sum;
}
#endif
