
kernel void adamw(device float* w, device const float* grad, device float* mean,
                  device float* square, constant AdamW& p, uint i [[thread_position_in_grid]]) {
    // >>> 第 3 处:AdamW 的一步。一个线程只管一个权重 w[i]
    // <<<
}
