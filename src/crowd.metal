
// ---------- many people in one pass ----------
//
// The rows of a pass belong to different people, and every person has a cache of their own. All caches lie in one large
// matrix of keys and one of values, cut into blocks of 64 tokens. A person has a list of blocks: token number j of
// their text is in block list[j / 64], at place j % 64. Whoever follows the wrong list reads somebody else's text.

constant uint BLOCK = 64; // as in serve.rs

struct PutSlots { uint rows, width, stride; };

// Put every row of the pass into the cache, at the slot that belongs to it, for each stack of keys.
kernel void put_slots(device const float* x [[buffer(0)]], device const uint* slots [[buffer(1)]],
                      device float* y [[buffer(2)]], constant PutSlots& p [[buffer(3)]],
                      uint3 at [[thread_position_in_grid]]) {
    y[at.z * p.stride + slots[at.y] * p.width + at.x] = x[(at.z * p.rows + at.y) * p.width + at.x];
}

struct Crowd {
    uint heads, rows, asked;    // heads that share keys; rows of the pass; the first so many are answered here
    uint stride, width;         // numbers from one stack of keys to the next; numbers in a key
    float scale;
};

// attend_row for many people. The only difference: where a key is, the list of the person has to say.
kernel void attend_crowd(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                         device const float* v [[buffer(2)]], device const uint* places [[buffer(3)]],
                         device const uint* first [[buffer(4)]], device const uint* blocks [[buffer(5)]],
                         device float* y [[buffer(6)]], constant Crowd& p [[buffer(7)]],
                         uint at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint group [[simdgroup_index_in_threadgroup]],
                         uint groups [[simdgroups_per_threadgroup]],
                         threadgroup float4* pieces [[threadgroup(0)]], threadgroup Kept* parts [[threadgroup(1)]]) {
    uint head = at / p.asked, row = at % p.asked, stack = head / p.heads, fours = p.width / 4;
    bool busy = lane < fours;
    uint number = busy ? lane : 0;
    device const float4* Q = (device const float4*)(q + (head * p.rows + row) * p.width);
    device const float4* K = (device const float4*)(k + stack * p.stride) + number;
    device const float4* V = (device const float4*)(v + stack * p.stride) + number;
    device const uint* list = blocks + first[row]; // the blocks of the person this row belongs to
    float4 question = busy ? Q[number] * p.scale : 0;

    float top = -FLT_MAX, sum = 0;
    float4 mixed = 0;
    for (uint j = group; j <= places[row]; j += groups) {
        uint slot = list[j / BLOCK] * BLOCK + j % BLOCK;
        float4 key = K[slot * fours], value = V[slot * fours];
        float score = simd_sum(dot(question, key));
        float higher = max(top, score), shrink = exp(top - higher), share = exp(score - higher);
        sum = sum * shrink + share;
        mixed = mixed * shrink + share * value;
        top = higher;
    }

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
    if (busy) ((device float4*)(y + (head * p.rows + row) * p.width))[lane] = mixed / sum;
}

// matmul_four for a few rows. 32 weights are opened once and used for all of them.
[[max_total_threads_per_threadgroup(32)]]
kernel void matmul_four_rows(device const float* a [[buffer(0)]], device const uchar* b [[buffer(1)]],
                             device float* c [[buffer(2)]], constant uint3& p [[buffer(3)]],
                             uint cell [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint rows = p.x, cols = p.y, inner = p.z;
    device const uint4* steps = (device const uint4*)(b + cell * inner / 2);
    device const ushort* scales = (device const ushort*)(b + cols * inner / 2) + cell * inner / GROUP;
    float sums[16] = {0};
    for (uint g = lane; g < inner / GROUP; g += 32) {
        uint4 group = steps[g];
        float4 weights[8];
        for (uint i = 0; i < 8; i++) {
            weights[i] = float4(int4(uint4(group[i / 2]) >> (uint4(0, 4, 8, 12) + i % 2 * 16) & 15) - 8);
        }
        float scale = widen(scales[g]);
        for (uint row = 0; row < rows; row++) {
            device const packed_float4* A = (device const packed_float4*)(a + row * inner + g * GROUP);
            float part = 0;
            for (uint i = 0; i < 8; i++) part += dot(float4(A[i]), weights[i]);
            sums[row] += part * scale;
        }
    }
    for (uint row = 0; row < rows; row++) {
        float sum = simd_sum(sums[row]);
        if (lane == 0) c[row * cols + cell] = sum;
    }
}
