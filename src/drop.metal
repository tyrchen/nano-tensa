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
    uint thrown = stir(i ^ stir(as_type<uint>(dice[0])));
    float share = float(thrown >> 8) * 0x1p-24f; // from 0 up to, but not including, 1
    y = share < dice[1] ? x / dice[1] : 0;
    return y;
}
