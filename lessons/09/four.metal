
// ---------- weights in 4 bits ----------

// 32 neighbours in a row of B share a scale, see four.rs. First come the steps of all weights, two to a byte, then
// all scales, 16 bits each: the upper half of a 32-bit float.
constant uint GROUP = 32;

float widen(ushort upper) { return as_type<float>(uint(upper) << 16); }

// One row times a matrix that lies on its side. As in matmul_one_row, 32 threads work on one row of B side by side,
// but each fetches a whole group: 16 bytes, 32 weights, one scale.
[[max_total_threads_per_threadgroup(32)]]
kernel void matmul_four(device const float* a [[buffer(0)]],
                        device const uchar* b [[buffer(1)]],
                        device float* c [[buffer(2)]],
                        constant MatMul& p [[buffer(3)]],
                        uint cell [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    device const uint4* steps = (device const uint4*)(b + cell * p.inner / 2);
    device const ushort* scales = (device const ushort*)(b + p.cols * p.inner / 2) + cell * p.inner / GROUP;
    // >>> 第 4 处:32 个线程一起取这一行,每次一组;解开,乘,加,每组乘一次比例;最后合起来,写一次
    // <<<
}

// Many rows use every weight many times. Then it is better to open the matrix once, for the matrix units.
kernel void open_four(device const uchar* b [[buffer(0)]], device float* y [[buffer(1)]],
                      constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device const ushort* scales = (device const ushort*)(b + count / 2);
    y[i] = (int(b[i / 2] >> (i % 2 * 4) & 15) - 8) * widen(scales[i / GROUP]);
}

// Look up one row of the table for every id, as embed does.
kernel void embed_four(device const uchar* table [[buffer(0)]], device const uint* ids [[buffer(1)]],
                       device float* y [[buffer(2)]], constant uint2& p [[buffer(3)]],
                       uint2 at [[thread_position_in_grid]]) {
    uint cols = p.x, rows = p.y, i = ids[at.y] * cols + at.x;
    device const ushort* scales = (device const ushort*)(table + rows * cols / 2);
    y[at.y * cols + at.x] = (int(table[i / 2] >> (i % 2 * 4) & 15) - 8) * widen(scales[i / GROUP]);
}
