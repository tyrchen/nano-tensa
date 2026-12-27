// The engine's own product for one row times a matrix of weights, changed in one place at a time. These
// are put behind src/kernels.metal, so MatMul is the engine's. Only for matrices that lie on their side:
// then both A and B are read number after number.

// Change 1: do not multiply, only read the weights and add them up.
kernel void only_read(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                      device float* c [[buffer(2)]], constant MatMul& p [[buffer(3)]],
                      uint3 cell [[thread_position_in_grid]]) {
    device const float* B = b + cell.x * p.b_col;
    float sum = 0;
    for (uint k = 0; k < p.inner; k++) sum += B[k * p.b_row];
    c[cell.x] = sum;
}

// Change 2: the steps are 1, and the compiler knows it.
kernel void known_steps(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                        device float* c [[buffer(2)]], constant MatMul& p [[buffer(3)]],
                        uint3 cell [[thread_position_in_grid]]) {
    device const float* B = b + cell.x * p.b_col;
    float sum = 0;
    for (uint k = 0; k < p.inner; k++) sum += a[k] * B[k];
    c[cell.x] = sum;
}

// Change 3: take four numbers at a time.
kernel void four_at_once(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                         device float* c [[buffer(2)]], constant MatMul& p [[buffer(3)]],
                         uint3 cell [[thread_position_in_grid]]) {
    device const packed_float4* A = (device const packed_float4*)a;
    device const packed_float4* B = (device const packed_float4*)(b + cell.x * p.b_col);
    float4 sum = 0;
    for (uint k = 0; k < p.inner / 4; k++) sum += float4(A[k]) * float4(B[k]);
    c[cell.x] = sum.x + sum.y + sum.z + sum.w;
}
