// Nothing but multiply-adds on registers: 8 chains of 4 numbers, 2 operations each.
kernel void ceiling(device float* out, constant uint& rounds, uint i [[thread_position_in_grid]]) {
    // >>> 第 3 处:8 组数,每组 4 个,反复做 x = x * m + m,做 rounds 遍;最后把 32 个数的和写进 out[i]
    // <<<
}

// Nothing but reading. 32 threads walk side by side along a stretch of memory that is theirs alone,
// 4 KB a step: each thread takes 8 times 4 numbers. The sum is written down, or the compiler would
// see that nobody needs the numbers and leave the reading out.
kernel void read_through(device const float4* x, device float4* out, constant uint& steps,
                         uint i [[thread_position_in_grid]]) {
    // >>> 第 4 处(下):每 32 个线程一组,从自己那一段的开头读起,走 steps 步;最后把读到的数的和写进 out[i]
    // <<<
}
