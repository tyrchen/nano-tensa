// Attention for many rows, as in training, on the matrix units. A SIMD group compares 16 questions with 64 keys at
// a time. That block of scores stays in its registers: it becomes shares, mixes the values, and is forgotten. The
// table of all scores never exists. Going back, every block is worked out once more. Needs Metal 4, as blocks.metal.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Attend { // as in attention.metal
    uint heads, chars, start;
    uint seen, stride, width;
    float scale;
};
struct Kept { float top, sum; };

constant int ROWS = 16, COLS = 64, WIDTH = 128; // a shorter key is cut off at the edge

typedef dextents<int, 2> Size; // columns first
typedef tensor<device float, Size, tensor_inline> Matrix;

// Scores = 16 rows x 64 rows on their side. Mixed += 16 x 64 shares x 64 rows.
constexpr constant auto COMPARE = matmul2d_descriptor(ROWS, COLS, static_cast<int>(dynamic_extent), false, true);
constexpr constant auto MIX = matmul2d_descriptor(ROWS, WIDTH, COLS, false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
typedef matmul2d<COMPARE, execution_simdgroup> Compare;
typedef matmul2d<MIX, execution_simdgroup> Mix;

// Numbers in registers, spread over the 32 threads in an order only the chip knows. Element i of a thread belongs
// to column get_multidimensional_index(i)[0] and row [1].
typedef decltype(Compare().get_destination_cooperative_tensor<Matrix, Matrix, float>()) Block;
typedef decltype(Compare().get_row_reduction_destination_cooperative_tensor<Matrix, Matrix, float>()) PerRow;
typedef decltype(Mix().get_left_input_cooperative_tensor<float, float, float>(Block())) Left;
typedef decltype(Mix().get_destination_cooperative_tensor<Left, Matrix, float>()) Rows;

Matrix rows_of(device float* x, uint first, uint count, uint width) {
    return Matrix(x + first * width, Size(width, count));
}

void clear(thread Rows& x) {
    for (ushort i = 0; i < x.get_capacity(); i++) x[i] = 0;
}

// y += block x rows
void mix(thread Block& block, thread Matrix& rows, uint from, thread Rows& y) {
    auto left = Mix().get_left_input_cooperative_tensor<float, float, float>(block);
    auto right = rows.slice(0, from);
    Mix().run(left, right, y);
}

// Can one product take the result of another out of the registers? Apple leaves that open, so ask once.
kernel void attend_fits(device float* yes [[buffer(0)]]) {
    Block block;
    yes[0] = Mix().is_compatible_as_left_input<float, float, float>(block);
}

// Grid: the blocks of 16 rows in a head, and the heads.
[[max_total_threads_per_threadgroup(32)]]
kernel void attend(device float* q [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                   device float* y [[buffer(3)]], device Kept* kept [[buffer(4)]], constant Attend& p [[buffer(5)]],
                   threadgroup float* shrinks [[threadgroup(0)]], uint2 at [[threadgroup_position_in_grid]]) {
    uint first = at.x * ROWS, row = at.y * p.chars + first, rows = min(uint(ROWS), p.chars - first);
    uint stack = at.y / p.heads;
    Matrix Q = rows_of(q, row, rows, p.width), Y = rows_of(y, row, rows, p.width);
    Matrix K = rows_of(k + stack * p.stride, 0, p.seen, p.width), V = rows_of(v + stack * p.stride, 0, p.seen, p.width);
    Block scores;
    PerRow top, sum, higher, added;
    Rows mixed;
    clear(mixed);
    for (ushort i = 0; i < top.get_capacity(); i++) { top[i] = -FLT_MAX; sum[i] = 0; }

    for (uint from = 0; from < min(p.start + first + ROWS, p.seen); from += COLS) {
        auto keys = K.slice(0, from);
        Compare().run(Q, keys, scores);
        for (ushort i = 0; i < scores.get_capacity(); i++) {
            auto cell = scores.get_multidimensional_index(i);
            uint j = from + cell[0];
            bool visible = scores.is_valid_element(i) && j < p.seen && j <= p.start + first + cell[1];
            scores[i] = visible ? scores[i] * p.scale : -FLT_MAX;
        }
        // The largest so far, then the shares, then everything older shrinks: as in attend_row, 16 rows at once.
        reduce_rows(scores, higher, reduction_operation::max, -FLT_MAX);
        for (ushort i = 0; i < top.get_capacity(); i++) higher[i] = max(higher[i], top[i]);
        for (auto score = scores.begin(); score != scores.end(); score++) {
            *score = exp(*score - *higher.map_iterator(score));
        }
        reduce_rows(scores, added, reduction_operation::sum, 0.0f);
        for (ushort i = 0; i < top.get_capacity(); i++) {
            float shrink = exp(top[i] - higher[i]);
            sum[i] = sum[i] * shrink + added[i];
            top[i] = higher[i];
            if (top.is_valid_element(i)) shrinks[top.get_multidimensional_index(i)[0]] = shrink;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < mixed.get_capacity(); i++) {
            if (mixed.is_valid_element(i)) mixed[i] *= shrinks[mixed.get_multidimensional_index(i)[1]];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        mix(scores, V, from, mixed);
    }

    for (ushort i = 0; i < top.get_capacity(); i++) {
        if (!top.is_valid_element(i)) continue;
        uint r = top.get_multidimensional_index(i)[0];
        shrinks[r] = 1 / sum[i];
        if (r < rows) kept[row + r] = {top[i], sum[i]};
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < mixed.get_capacity(); i++) {
        if (mixed.is_valid_element(i)) mixed[i] *= shrinks[mixed.get_multidimensional_index(i)[1]];
    }
    mixed.store(Y);
}

// ---------- the way back ----------
//
// A share comes back from its score and the two numbers that were kept: exp(score - top) / sum. The gradient of a
// score is share x (dy . value - dy . y). A question collects the keys in proportion to it, a key the questions; a
// value collects dy in proportion to the shares.

// Every question. `dots` receives dy . y of every row, for the keys and values.
[[max_total_threads_per_threadgroup(32)]]
kernel void attend_back_q(device float* q [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                          device float* dy [[buffer(3)]], device const float* y [[buffer(4)]],
                          device const Kept* kept [[buffer(5)]], device float* dq [[buffer(6)]],
                          device float* dots [[buffer(7)]], constant Attend& p [[buffer(8)]],
                          uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint first = at.x * ROWS, row = at.y * p.chars + first, rows = min(uint(ROWS), p.chars - first);
    uint stack = at.y / p.heads;
    Matrix Q = rows_of(q, row, rows, p.width), dY = rows_of(dy, row, rows, p.width);
    Matrix K = rows_of(k + stack * p.stride, 0, p.seen, p.width), V = rows_of(v + stack * p.stride, 0, p.seen, p.width);
    Block scores, pulls;
    Rows mixed;
    clear(mixed);
    float dot_y[ROWS];
    for (uint r = 0; r < rows; r++) {
        float part = 0;
        for (uint i = (row + r) * p.width + lane; i < (row + r + 1) * p.width; i += 32) part += dy[i] * y[i];
        dot_y[r] = simd_sum(part);
        if (lane == 0) dots[row + r] = dot_y[r];
    }
    for (uint from = 0; from < min(first + ROWS, p.seen); from += COLS) {
        auto keys = K.slice(0, from), values = V.slice(0, from);
        Compare().run(Q, keys, scores);
        Compare().run(dY, values, pulls);
        for (ushort i = 0; i < scores.get_capacity(); i++) {
            auto cell = scores.get_multidimensional_index(i);
            uint j = from + cell[0], r = cell[1];
            bool visible = scores.is_valid_element(i) && r < rows && j <= first + r;
            Kept row_kept = kept[row + min(r, rows - 1)];
            float share = visible ? exp(scores[i] * p.scale - row_kept.top) / row_kept.sum : 0;
            pulls[i] = visible ? share * (pulls[i] - dot_y[r]) * p.scale : 0;
        }
        mix(pulls, K, from, mixed);
    }
    Matrix out = rows_of(dq, row, rows, p.width);
    mixed.store(out);
}

// Every key and value, from the questions that may look at it: the later ones, in all heads that share it. The blocks
// lie on their side now: 16 keys against 64 questions.
[[max_total_threads_per_threadgroup(32)]]
kernel void attend_back_kv(device float* q [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                           device float* dy [[buffer(3)]], device const float* dots [[buffer(4)]],
                           device const Kept* kept [[buffer(5)]], device float* dk [[buffer(6)]],
                           device float* dv [[buffer(7)]], constant Attend& p [[buffer(8)]],
                           uint2 at [[threadgroup_position_in_grid]]) {
    uint first = at.x * ROWS, col = at.y * p.chars + first, cols = min(uint(ROWS), p.chars - first);
    Matrix K = rows_of(k, col, cols, p.width), V = rows_of(v, col, cols, p.width);
    Block scores, pulls;
    Rows mixed_k, mixed_v;
    clear(mixed_k);
    clear(mixed_v);
    for (uint head = at.y * p.heads; head < (at.y + 1) * p.heads; head++) {
        uint begin = head * p.chars;
        Matrix Q = rows_of(q, begin, p.chars, p.width), dY = rows_of(dy, begin, p.chars, p.width);
        for (uint from = first / COLS * COLS; from < p.chars; from += COLS) {
            auto questions = Q.slice(0, from), gradients = dY.slice(0, from);
            Compare().run(K, questions, scores);
            Compare().run(V, gradients, pulls);
            for (ushort i = 0; i < scores.get_capacity(); i++) {
                auto cell = scores.get_multidimensional_index(i);
                uint r = from + cell[0], j = first + cell[1], row = begin + min(r, p.chars - 1);
                bool visible = scores.is_valid_element(i) && r < p.chars && j < p.chars && j <= r;
                float share = visible ? exp(scores[i] * p.scale - kept[row].top) / kept[row].sum : 0;
                pulls[i] = visible ? share * (pulls[i] - dots[row]) * p.scale : 0;
                scores[i] = share;
            }
            mix(pulls, Q, from, mixed_k);
            mix(scores, dY, from, mixed_v);
        }
    }
    Matrix out_k = rows_of(dk, col, cols, p.width), out_v = rows_of(dv, col, cols, p.width);
    mixed_k.store(out_k);
    mixed_v.store(out_v);
}
