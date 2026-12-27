// Matrices full of numbers for the kernels in product.h, and the plain loop on the CPU that checks them.
#pragma once
#include <product.h> // in < >, so that the lesson can put its own file in place of this folder's

constexpr unsigned long long SEED_B = 1ull << 40;

__global__ void fill_matrix(half* x, int rows, int cols, int line, unsigned long long seed, bool zeros) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    bool inside = row < rows && col < cols && !zeros;
    x[(size_t)row * line + col] = __float2half(inside ? dense(seed + (unsigned long long)row * cols + col) : 0);
}

// In the planted build the kernels get B eight numbers too far to the right.
inline Product planted(Product p) { p.b += SLIP * 8; return p; }

inline int up(int n) { return (n + 255) / 256 * 256; }

inline Product problem(int rows, int cols, int inner, bool zeros = false) {
    size_t ma = (size_t)up(rows) * up(inner), mb = (size_t)up(inner) * up(cols), mc = (size_t)up(rows) * up(cols);
    half *a = on_gpu<half>(ma), *b = on_gpu<half>(mb + 256);
    dim3 threads(16, 16);
    fill_matrix<<<dim3(up(inner) / 16, up(rows) / 16), threads>>>(a, rows, inner, up(inner), 0, zeros);
    fill_matrix<<<dim3(up(cols) / 16, up(inner) / 16), threads>>>(b, inner, cols, up(cols), SEED_B, zeros);
    OK(cudaMemset(b + mb, 0, 256 * sizeof(half)));
    Product p = {a, b, on_gpu<half>(mc), rows, cols, inner, up(inner), up(cols)};
    OK(cudaMemset(p.c, 0x7f, mc * sizeof(half))); // not a number
    OK(cudaDeviceSynchronize());
    return p;
}

inline void release(Product p) { OK(cudaFree((void*)p.a)); OK(cudaFree((void*)p.b)); OK(cudaFree(p.c)); }

// `some` cells spread over C, or all of them.
inline bool agrees(Product p, size_t some = 0) {
    auto c = from_gpu(p.c, (size_t)up(p.rows) * p.line_b);
    size_t all = (size_t)p.rows * p.cols, count = some ? some : all;
    for (size_t s = 0; s < count; s++) {
        size_t at = some ? mix(s + 77) % all : s;
        unsigned long long row = at / p.cols, col = at % p.cols;
        double sum = 0, size = 0;
        for (unsigned long long k = 0; k < (unsigned long long)p.inner; k++) {
            double x = (double)dense(row * p.inner + k) * dense(SEED_B + k * p.cols + col);
            sum += x, size += std::abs(x);
        }
        double got = __half2float(c[row * p.line_b + col]);
        if (!(std::abs(got - sum) <= 1e-3 * std::abs(sum) + 1e-5 * size)) return false;
    }
    return true;
}
