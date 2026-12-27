
kernel void rotate(device const float* x, device const float* turns, device float* y,
                   constant Rotate& p, uint i [[thread_position_in_grid]]) {
    // >>> 第 3 处(下):一个线程管一个数 x[i]。它和半行以外的那个数配成一对,一起转
    // <<<
}
