// The two instructions that feed the Tensor Cores. Nobody can call them from C++, so they are written
// in PTX, NVIDIA's assembly language. Both are done by a whole warp together: 32 threads, each holding
// a small fragment of every matrix. Who holds what is laid down in the PTX manual, 9.7.16.5:
// https://docs.nvidia.com/cuda/parallel-thread-execution/
#pragma once
#include <cuda_fp16.h>

// SM is the generation of the card, set by run.py: 75 is Turing (T4), 80 is A100, 89 is L4.
// One instruction multiplies a 16 x K matrix by a K x 8 matrix. K = 16 needs SM 80.
constexpr int K = SM >= 80 ? 16 : 8;

// c += a x b, where c is 16 x 8. A register holds two halves, or one float of c.
__device__ __forceinline__ void mma(float c[4], const unsigned a[K / 4], const unsigned b[K / 8]) {
#if SM >= 80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
#endif
}

// Four 8 x 8 matrices of halves from shared memory into the registers of a warp. Every thread names the
// start of one row; `flip` hands the matrices out by column, which is how mma wants B.
template <bool flip> __device__ __forceinline__ void ldmatrix(unsigned r[4], const __half* row) {
    unsigned at = __cvta_generic_to_shared(row);
    if (flip)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

// Two halves for the ruler in limits.cu: small whole numbers for the check, all digits for the clock.
__host__ __device__ inline int whole_number(unsigned i) { return mix(i) % 3; }
__device__ inline unsigned pair(bool whole, unsigned i) {
    __half2 two = whole ? __halves2half2(__float2half_rn(whole_number(i)), __float2half_rn(whole_number(i + 1)))
                        : __halves2half2(__float2half_rn(dense(i)), __float2half_rn(dense(i + 1)));
    return *(unsigned*)&two;
}
