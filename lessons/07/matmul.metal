
// The same product, but each thread computes 4 x 4 cells. The 32 numbers it loads
// in every round are each used for four cells instead of one.
kernel void matmul_tiled(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant MatMul& p [[buffer(3)]],
                         uint3 tile [[thread_position_in_grid]]) {
    bool flip_a = p.a_col != 1, flip_b = p.b_col != 1;
    uint line_a = max(p.a_row, p.a_col), line_b = max(p.b_row, p.b_col);
    // >>> 第 1 处(上):这一块在 A 里从哪一行开始,在 B 里从哪一列开始(指针 A 和 B)
    // <<<
    float4x4 sum = float4x4(0);
    // >>> 第 1 处(下):每次取 A 的四列、B 的四行,乘完加进 sum
    // <<<
    device float* C = c + (tile.z * p.rows + tile.y * 4) * p.cols + tile.x * 4;
    for (uint i = 0; i < 4; i++) ((device packed_float4*)(C + i * p.cols))[0] = sum[i];
}

// One row times a matrix that lies on its side. A SIMD group of 32 threads works on one cell: side by side
// they fetch a row of B, four numbers each, and add up what they have at the end.
kernel void matmul_one_row(device const float* a [[buffer(0)]],
                           device const float* b [[buffer(1)]],
                           device float* c [[buffer(2)]],
                           constant MatMul& p [[buffer(3)]],
                           uint cell [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // >>> 第 2 处:32 个线程一起取 B 的这一行,每次四个数;剩下的零头也要乘;最后合起来,写一次
    // <<<
}
