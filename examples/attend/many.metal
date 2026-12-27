// Many rows, as in training: whole blocks of questions against whole blocks of keys, on the matrix units. This is the
// first way we wrote it: a block of scores goes through threadgroup memory. In src/attention_blocks.metal it stays in
// registers. Everything else is the same.
//
// Set by the program: ROWS x BLOCK, the scores a SIMD group works on at a time, and WIDTH, the numbers in a key.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Attend { uint heads, chars, start, seen, stride, width; float scale; }; // as in src/attention.metal
struct Walk { float top, sum; };

typedef dextents<int, 2> Size; // columns first
typedef tensor<device float, Size, tensor_inline> Matrix;
typedef tensor<threadgroup float, extents<int, BLOCK, ROWS>, tensor_inline> Tile;

constexpr constant auto COMPARE = matmul2d_descriptor(ROWS, BLOCK, static_cast<int>(dynamic_extent), false, true);
constexpr constant auto MIX = matmul2d_descriptor(ROWS, WIDTH, BLOCK, false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);

// Grid: a SIMD group for every ROWS rows of a head, and every head.
kernel void attend(device float* q [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                    device float* y [[buffer(3)]], device Walk* walks [[buffer(4)]], constant Attend& p [[buffer(5)]],
                    threadgroup float* scores [[threadgroup(0)]], threadgroup float* shares [[threadgroup(1)]],
                    uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint head = at.y, stack = head / p.heads, first = at.x * ROWS;
    uint rows = min(uint(ROWS), p.chars - first);
    device float* mine = q + (head * p.chars + first) * p.width;
    Matrix Q(mine, Size(p.width, rows));
    Matrix K(k + stack * p.stride, Size(p.width, p.seen)), V(v + stack * p.stride, Size(p.width, p.seen));
    Matrix Y(y + (head * p.chars + first) * p.width, Size(p.width, rows));
    Tile S(scores, extents<int, BLOCK, ROWS>()), P(shares, extents<int, BLOCK, ROWS>());
    matmul2d<COMPARE, execution_simdgroup> compare;
    matmul2d<MIX, execution_simdgroup> mix;
    auto mixed = mix.get_destination_cooperative_tensor<Tile, Matrix, float>();
    for (ushort i = 0; i < mixed.get_capacity(); i++) mixed[i] = 0;
    float top[ROWS], sum[ROWS];
    for (uint r = 0; r < ROWS; r++) { top[r] = -FLT_MAX; sum[r] = 0; }
    uint last = min(p.start + first + ROWS, p.seen);
    for (uint t = 0; t < last; t += BLOCK) {
        auto keys = K.slice(0, t);
        compare.run(Q, keys, S);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float shrink[ROWS];
        for (uint r = 0; r < ROWS; r++) {
            float higher = -FLT_MAX;
            for (uint c = lane; c < BLOCK; c += 32) {
                bool visible = t + c <= p.start + first + r && t + c < p.seen;
                if (visible) higher = max(higher, scores[r * BLOCK + c] * p.scale);
            }
            higher = max(top[r], simd_max(higher));
            float added = 0;
            for (uint c = lane; c < BLOCK; c += 32) {
                bool visible = t + c <= p.start + first + r && t + c < p.seen;
                float share = visible ? exp(scores[r * BLOCK + c] * p.scale - higher) : 0;
                shares[r * BLOCK + c] = share;
                added += share;
            }
            shrink[r] = exp(top[r] - higher);
            sum[r] = sum[r] * shrink[r] + simd_sum(added);
            top[r] = higher;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < mixed.get_capacity(); i++) {
            if (mixed.is_valid_element(i)) mixed[i] *= shrink[mixed.get_multidimensional_index(i)[1]];
        }
        auto values = V.slice(0, t);
        mix.run(P, values, mixed);
    }
    for (ushort i = 0; i < mixed.get_capacity(); i++) {
        if (mixed.is_valid_element(i)) mixed[i] /= sum[mixed.get_multidimensional_index(i)[1]];
    }
    mixed.store(Y);
    if (lane < rows) walks[head * p.chars + first + lane] = {top[lane], sum[lane]};
}

// ---------- the way back ----------
//
// share = exp(score - top) / sum, both kept from the way forward. The gradient of a score is
// share * (dy . v - dy . y), and that is all q and k need to know; v only needs the share.

// Every question collects from the keys it has looked at. `middles` receives dy . y of every row, for the other pass.
kernel void attend_back_q(device float* q [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                      device float* dy [[buffer(3)]], device const float* y [[buffer(4)]],
                      device const Walk* walks [[buffer(5)]], device float* dq [[buffer(6)]],
                      device float* middles [[buffer(7)]], constant Attend& p [[buffer(8)]],
                      threadgroup float* scores [[threadgroup(0)]], threadgroup float* pulls [[threadgroup(1)]],
                      uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint head = at.y, stack = head / p.heads, first = at.x * ROWS, row = head * p.chars + first;
    uint rows = min(uint(ROWS), p.chars - first);
    Matrix Q(q + row * p.width, Size(p.width, rows)), G(dy + row * p.width, Size(p.width, rows));
    Matrix K(k + stack * p.chars * p.width, Size(p.width, p.chars)), V(v + stack * p.chars * p.width, Size(p.width, p.chars));
    Matrix out(dq + row * p.width, Size(p.width, rows));
    Tile S(scores, extents<int, BLOCK, ROWS>()), D(pulls, extents<int, BLOCK, ROWS>());
    matmul2d<COMPARE, execution_simdgroup> compare;
    matmul2d<MIX, execution_simdgroup> mix;
    auto mixed = mix.get_destination_cooperative_tensor<Tile, Matrix, float>();
    for (ushort i = 0; i < mixed.get_capacity(); i++) mixed[i] = 0;
    float top[ROWS], inverse[ROWS], middle[ROWS];
    for (uint r = 0; r < rows; r++) {
        Walk walk = walks[row + r];
        top[r] = walk.top; inverse[r] = 1 / walk.sum;
        float part = 0;
        for (uint d = lane; d < p.width; d += 32) part += dy[(row + r) * p.width + d] * y[(row + r) * p.width + d];
        middle[r] = simd_sum(part);
        if (lane == 0) middles[row + r] = middle[r];
    }
    for (uint t = 0; t < min(first + ROWS, p.chars); t += BLOCK) {
        auto keys = K.slice(0, t), values = V.slice(0, t);
        compare.run(Q, keys, S);
        compare.run(G, values, D);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < ROWS * BLOCK; i += 32) {
            uint r = i / BLOCK, c = i % BLOCK;
            bool visible = r < rows && t + c <= first + r;
            float share = visible ? exp(scores[i] * p.scale - top[r]) * inverse[r] : 0;
            pulls[i] = visible ? share * (pulls[i] - middle[r]) * p.scale : 0;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        mix.run(D, keys, mixed);
    }
    mixed.store(out);
}

// Every key and value collects from the questions that have looked at it, of all heads that share it.
kernel void attend_back_kv(device float* q [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                         device float* dy [[buffer(3)]], device const float* middles [[buffer(4)]],
                         device const Walk* walks [[buffer(5)]], device float* dk [[buffer(6)]],
                         device float* dv [[buffer(7)]], constant Attend& p [[buffer(8)]],
                         threadgroup float* scores [[threadgroup(0)]], threadgroup float* pulls [[threadgroup(1)]],
                         uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint stack = at.y, first = at.x * ROWS, column = stack * p.chars + first;
    uint columns = min(uint(ROWS), p.chars - first);
    Matrix K(k + column * p.width, Size(p.width, columns)), V(v + column * p.width, Size(p.width, columns));
    Matrix out_k(dk + column * p.width, Size(p.width, columns)), out_v(dv + column * p.width, Size(p.width, columns));
    Tile S(scores, extents<int, BLOCK, ROWS>()), D(pulls, extents<int, BLOCK, ROWS>());
    matmul2d<COMPARE, execution_simdgroup> compare;
    matmul2d<MIX, execution_simdgroup> mix;
    auto mixed_k = mix.get_destination_cooperative_tensor<Tile, Matrix, float>();
    auto mixed_v = mix.get_destination_cooperative_tensor<Tile, Matrix, float>();
    for (ushort i = 0; i < mixed_k.get_capacity(); i++) mixed_k[i] = 0;
    for (ushort i = 0; i < mixed_v.get_capacity(); i++) mixed_v[i] = 0;
    for (uint head = stack * p.heads; head < (stack + 1) * p.heads; head++) {
        uint begin = head * p.chars;
        Matrix Q(q + begin * p.width, Size(p.width, p.chars)), G(dy + begin * p.width, Size(p.width, p.chars));
        for (uint t = first / BLOCK * BLOCK; t < p.chars; t += BLOCK) {
            auto questions = Q.slice(0, t), gradients = G.slice(0, t);
            compare.run(K, questions, S);
            compare.run(V, gradients, D);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < ROWS * BLOCK; i += 32) {
                uint c = i / BLOCK, r = t + i % BLOCK;
                bool visible = r < p.chars && c < columns && first + c <= r;
                Walk walk = walks[begin + min(r, p.chars - 1)];
                float share = visible ? exp(scores[i] * p.scale - walk.top) / walk.sum : 0;
                pulls[i] = visible ? share * (pulls[i] - middles[begin + r]) * p.scale : 0;
                scores[i] = share;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            mix.run(D, questions, mixed_k);
            mix.run(S, gradients, mixed_v);
        }
    }
    mixed_k.store(out_k);
    mixed_v.store(out_v);
}

// The engine asks this before it uses the matrix units. Threadgroup memory always fits.
kernel void attend_fits(device float* yes [[buffer(0)]]) { yes[0] = 1; }
