// ---------- attention without the table of scores ----------
//
// Every question is compared with all keys it may see, and the values are mixed in proportion. The scores of a row
// need the largest one before they become shares, so the first nine episodes wrote them all down. Here nothing is
// written down: take the largest score so far for the largest of all, and when a larger one turns up, shrink
// everything that was added until then.

struct Attend {
    uint heads, chars, start;   // heads that share keys; rows of a head; the place of its first row in the text
    uint seen, stride, width;   // keys to look at; numbers from one stack of keys to the next; numbers in a key
    float scale;
};

// What is left of a row of scores: the largest one, and the sum of exp(score - largest). The way back needs no more.
struct Kept { float top, sum; };

// A few rows, as in writing. A threadgroup answers one question: its SIMD groups share the keys, one takes the first
// key, the next one the second, and so on. The 32 threads of a SIMD group walk side by side, four numbers each.
kernel void attend_row(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                       device const float* v [[buffer(2)]], device float* y [[buffer(3)]],
                       device Kept* kept [[buffer(4)]], constant Attend& p [[buffer(5)]],
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]],
                       threadgroup float4* pieces [[threadgroup(0)]], threadgroup Kept* parts [[threadgroup(1)]]) {
    uint stack = row / p.chars / p.heads;
    // A short key leaves some threads without work: they ask with 0, and repeat what the first thread reads.
    bool busy = lane < p.width / 4;
    uint place = busy ? lane : 0;
    float4 question = busy ? float4(((device const float4*)(q + row * p.width))[place]) * p.scale : 0;
    device const float4* K = (device const float4*)(k + stack * p.stride) + place;
    device const float4* V = (device const float4*)(v + stack * p.stride) + place;
    uint visible = min(p.start + row % p.chars + 1, p.seen);

    float top = -FLT_MAX, sum = 0;
    float4 mixed = 0;
    for (uint j = group; j < visible; j += groups) {
        float4 key = K[j * (p.width / 4)], value = V[j * (p.width / 4)];
        float score = simd_sum(dot(question, key));
        float higher = max(top, score), shrink = exp(top - higher), share = exp(score - higher);
        sum = sum * shrink + share;
        mixed = mixed * shrink + share * value;
        top = higher;
    }

    // Every SIMD group has its own largest score. Bring the pieces to the same one, then add them up.
    pieces[group * 32 + lane] = mixed;
    if (lane == 0) parts[group] = {top, sum};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group > 0) return;
    top = -FLT_MAX; sum = 0; mixed = 0;
    for (uint g = 0; g < groups; g++) top = max(top, parts[g].top);
    for (uint g = 0; g < groups; g++) {
        float shrink = exp(parts[g].top - top);
        sum += parts[g].sum * shrink;
        mixed += pieces[g * 32 + lane] * shrink;
    }
    if (busy) ((device float4*)(y + row * p.width))[lane] = mixed / sum;
    if (lane == 0) kept[row] = {top, sum};
}

struct PutRows { uint from_stride, to_stride, first, cols; };

// Copy rows into a cache that has room for them, from row number `first` on, matrix by matrix.
kernel void put_rows(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                     constant PutRows& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
    y[at.z * p.to_stride + (p.first + at.y) * p.cols + at.x] = x[at.z * p.from_stride + at.y * p.cols + at.x];
}
