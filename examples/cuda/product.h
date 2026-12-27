// C = A x B in half precision on an NVIDIA card: four kernels, and the rule that picks one by the shape.
// Lesson 8 takes this file apart. nvcc compiles it for the card. Without a card, any C++ compiler can: then
// lessons/08/stand_in.h plays the card, one thread after the other.
#pragma once
#ifdef __CUDACC__
#include "common.h"
#include "tensor_core.h"
static_assert(K == 8, "compile with -DSM=75: the small products here are 16 x 8 x 8 on every card");
extern __shared__ __half near[]; // the shared memory of a block; its size is given when the kernel starts
#else
#include "stand_in.h"
#endif

typedef __half half;

// A has rows x inner numbers, B inner x cols, C rows x cols. In memory every side is rounded up to a multiple
// of 256 and filled with zeros, so nobody has to look out for the edge.
struct Product {
    const half *a, *b;
    half* c;
    int rows, cols, inner;
    int line_a, line_b; // numbers from one row to the next; C has the lines of B
};

// ---------- plain: one thread per cell, straight from the card's memory ----------

__global__ void plain(Product p) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    for (int k = 0; k < p.inner; k++) sum += __half2float(p.a[row * p.line_a + k]) * __half2float(p.b[k * p.line_b + col]);
    p.c[row * p.line_b + col] = __float2half(sum);
}

// ---------- tiled: a block fetches a tile of A and B once, and all its threads use it ----------

constexpr int T = 32; // a block has T x T threads, one per cell

__global__ void tiled(Product p) {
    __shared__ float A[T][T], B[T][T];
    int y = threadIdx.y, x = threadIdx.x, row = blockIdx.y * T + y, col = blockIdx.x * T + x;
    float sum = 0;
    for (int k = 0; k < p.inner; k += T) {
        A[y][x] = __half2float(p.a[row * p.line_a + k + x]);
        B[y][x] = __half2float(p.b[(k + y) * p.line_b + col]);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T; i++) sum += A[y][i] * B[i][x];
        __syncthreads();
    }
    p.c[row * p.line_b + col] = __float2half(sum);
}

// ---------- what the two Tensor Core kernels share ----------

// A block computes ROWS x COLS cells of C. It takes DEPTH columns of A and DEPTH rows of B at a time: a tile.
// Each of its 8 warps computes WARP x WARP of the cells; there are 2 warps above each other and 4 side by side.
constexpr int ROWS = 128, COLS = 256, DEPTH = 32, WARP = 64, THREADS = 256;

// Numbers from one row to the next in shared memory.
#ifdef TIGHT // each row right behind the one before; only to measure what that costs
constexpr int LINE_A = DEPTH, LINE_B = COLS;
#else
constexpr int LINE_A = DEPTH + 8, LINE_B = COLS + 8;
#endif
constexpr int TILE = ROWS * LINE_A + DEPTH * LINE_B; // numbers in shared memory for one tile of A and one of B

// To fetch a tile is to move this many times 16 bytes, 8 numbers: first those of A, then those of B.
constexpr int OF_A = ROWS * DEPTH / 8, MOVES = OF_A + DEPTH * COLS / 8, EACH = MOVES / THREADS;

// Where the i-th 16 bytes of tile t lie in the card's memory.
__device__ __forceinline__ const uint4* far(const Product& p, int t, int i) {
    int k = t * DEPTH;
    if (i < OF_A) return (const uint4*)(p.a + (blockIdx.y * ROWS + i / (DEPTH / 8)) * p.line_a + k + i % (DEPTH / 8) * 8);
    i -= OF_A;
    return (const uint4*)(p.b + (k + i / (COLS / 8)) * p.line_b + blockIdx.x * COLS + i % (COLS / 8) * 8);
}

// And where they go in shared memory. There is room for two tiles: buffer 0 and buffer 1.
__device__ __forceinline__ uint4* place(int buffer, int i) {
    half* tile = near + buffer * TILE;
    if (i < OF_A) return (uint4*)(tile + i / (DEPTH / 8) * LINE_A + i % (DEPTH / 8) * 8);
    i -= OF_A;
    return (uint4*)(tile + ROWS * LINE_A + i / (COLS / 8) * LINE_B + i % (COLS / 8) * 8);
}

// The WARP x WARP cells of a warp: 4 x 8 small matrices of 16 x 8. A thread holds 4 numbers of each.
typedef float Sums[WARP / 16][WARP / 8][4];

// Multiply the tile that lies at `tile` and add the result to the sums.
__device__ __forceinline__ void multiply_tile(Sums& c, const half* tile) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const half* A = tile + warp / 4 * WARP * LINE_A;        // the 64 rows of A that this warp needs
    const half* B = tile + ROWS * LINE_A + warp % 4 * WARP; // and its 64 columns of B
#pragma unroll
    for (int k = 0; k < DEPTH; k += 8) {
        unsigned a[WARP / 8], b[WARP / 8]; // my part of 8 small matrices of A, and of 8 of B
#pragma unroll
        for (int i = 0; i < 2; i++) {
            ldmatrix<false>(&a[i * 4], A + (i * 32 + lane) * LINE_A + k);
            ldmatrix<true>(&b[i * 4], B + (k + lane % 8) * LINE_B + i * 32 + lane / 8 * 8);
        }
#pragma unroll
        for (int i = 0; i < WARP / 16; i++)
#pragma unroll
            for (int j = 0; j < WARP / 8; j++) mma(c[i][j], &a[i * 2], &b[j]);
    }
}

__device__ __forceinline__ void write_out(const Sums& c, const Product& p) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    half* out = p.c + (blockIdx.y * ROWS + warp / 4 * WARP + lane / 4) * p.line_b;
    out += blockIdx.x * COLS + warp % 4 * WARP + lane % 4 * 2;
#pragma unroll
    for (int i = 0; i < WARP / 16; i++)
#pragma unroll
        for (int j = 0; j < WARP / 8; j++) {
            *(__half2*)(out + i * 16 * p.line_b + j * 8) = __floats2half2_rn(c[i][j][0], c[i][j][1]);
            *(__half2*)(out + (i * 16 + 8) * p.line_b + j * 8) = __floats2half2_rn(c[i][j][2], c[i][j][3]);
        }
}

// ---------- tensor: fetch a tile, wait, multiply it, wait ----------

__global__ void tensor(Product p) {
    Sums sums = {};
    int tiles = (p.inner + DEPTH - 1) / DEPTH;
    for (int t = 0; t < tiles; t++) {
        for (int i = threadIdx.x; i < MOVES; i += THREADS) *place(0, i) = *far(p, t, i);
        __syncthreads();
        multiply_tile(sums, near);
        __syncthreads();
    }
    write_out(sums, p);
}

// ---------- pipeline: while one tile is being multiplied, the next one is on its way ----------

__global__ void pipeline(Product p) {
    Sums sums = {};
    uint4 coming[EACH]; // my part of the next tile, on its way from the card's memory to shared memory
    int tiles = (p.inner + DEPTH - 1) / DEPTH;
    for (int i = threadIdx.x; i < MOVES; i += THREADS) *place(0, i) = *far(p, 0, i);
    for (int t = 0; t < tiles; t++) {
        __syncthreads();
        bool more = t + 1 < tiles;
#pragma unroll
        for (int e = 0; e < EACH; e++)
            if (more) coming[e] = *far(p, t + 1, threadIdx.x + e * THREADS);
        multiply_tile(sums, near + t % 2 * TILE);
#pragma unroll
        for (int e = 0; e < EACH; e++)
            if (more) *place((t + 1) % 2, threadIdx.x + e * THREADS) = coming[e];
    }
    write_out(sums, p);
}

// ---------- which one? ----------

enum Way { PLAIN, TILED, TENSOR, PIPELINE };

// A Tensor Core block covers 128 x 256 cells. A small C is so few blocks that most processors of the card get none.
inline Way choose(int rows, int cols, int inner) {
    if (rows * cols < 256 * 256) return TILED;
    return PIPELINE;
}

#ifdef __CUDACC__
inline void launch(dim3 blocks, dim3 threads, size_t shared, void (*kernel)(Product), Product p) {
    if (shared) OK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    kernel<<<blocks, threads, shared>>>(p);
}
#endif

// Enough blocks to cover C. The last ones stick out, into the zeros behind the edge.
inline void multiply(Way way, Product p) {
    auto cover = [&](int rows, int cols) { return dim3((p.cols + cols - 1) / cols, (p.rows + rows - 1) / rows); };
    if (way == PLAIN) launch(cover(16, 16), dim3(16, 16), 0, plain, p);
    if (way == TILED) launch(cover(T, T), dim3(T, T), 0, tiled, p);
    if (way == TENSOR) launch(cover(ROWS, COLS), THREADS, TILE * sizeof(half), tensor, p);
    if (way == PIPELINE) launch(cover(ROWS, COLS), THREADS, 2 * TILE * sizeof(half), pipeline, p);
}
