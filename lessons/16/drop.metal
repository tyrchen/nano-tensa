// ---------- drop: some numbers become 0 while the model learns ----------
//
// Both the kernels written by hand and those of fuse.rs begin with this text.

#include <metal_stdlib>
using namespace metal;

// Stir the bits of a number until nobody can see where it came from.
uint stir(uint x) {
    x = (x ^ x >> 16) * 0x7feb352d;
    x = (x ^ x >> 15) * 0x846ca68b;
    return x ^ x >> 16;
}

// Number i throws a die. `dice` holds the seed of this throw and the share of the numbers that stay. The same seed
// and the same place throw the same again: the way back has to drop what the way forward has dropped. Whoever stays
// speaks louder, so that a sum over many of them is as large as before.
float keep_or_drop(float x, device const float* dice, uint i) {
    float y = x;
    // >>> 第 1 处:号码和种子搅在一起,掷出 0 到 1 之间的一个数;比 dice[1] 小就留下,放大到 1 / dice[1] 倍,不然是 0
    // <<<
    return y;
}
