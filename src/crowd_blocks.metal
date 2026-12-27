
// ---------- one person's stretch of text, on the matrix units ----------
//
// As `attend` in attention_blocks.metal, but the keys lie in blocks of the cache. A block has 64 tokens, just as many as
// the matrix units compare at a time, so every round of the loop looks the next one up.

struct Stretch {
    uint heads, rows, first, count; // heads that share keys; rows of the pass; the rows of this person in it
    uint start, list;               // the place of the first row in the text; where the list of blocks begins
    uint stride, width;
    float scale;
};

// Grid: the blocks of 16 rows, and the heads.
[[max_total_threads_per_threadgroup(32)]]
kernel void attend_stretch(device float* q [[buffer(0)]], device float* k [[buffer(1)]], device float* v [[buffer(2)]],
                           device const uint* blocks [[buffer(3)]], device float* y [[buffer(4)]],
                           constant Stretch& p [[buffer(5)]], threadgroup float* shrinks [[threadgroup(0)]],
                           uint2 at [[threadgroup_position_in_grid]]) {
    uint first = at.x * ROWS, row = at.y * p.rows + p.first + first, rows = min(uint(ROWS), p.count - first);
    uint stack = at.y / p.heads, seen = p.start + first + rows; // the last row sees so many
    Matrix Q = rows_of(q, row, rows, p.width), Y = rows_of(y, row, rows, p.width);
    Block scores;
    PerRow top, sum, higher, added;
    Rows mixed;
    clear(mixed);
    for (ushort i = 0; i < top.get_capacity(); i++) { top[i] = -FLT_MAX; sum[i] = 0; }

    for (uint from = 0; from < seen; from += COLS) {
        uint slot = blocks[p.list + from / COLS] * COLS, cols = min(uint(COLS), seen - from);
        Matrix K = rows_of(k + stack * p.stride, slot, cols, p.width);
        Matrix V = rows_of(v + stack * p.stride, slot, cols, p.width);
        Compare().run(Q, K, scores);
        for (ushort i = 0; i < scores.get_capacity(); i++) {
            auto cell = scores.get_multidimensional_index(i);
            uint j = from + cell[0];
            bool visible = scores.is_valid_element(i) && j < seen && j <= p.start + first + cell[1];
            scores[i] = visible ? scores[i] * p.scale : -FLT_MAX;
        }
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
        mix(scores, V, 0, mixed);
    }

    for (ushort i = 0; i < top.get_capacity(); i++) {
        if (top.is_valid_element(i)) shrinks[top.get_multidimensional_index(i)[0]] = 1 / sum[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < mixed.get_capacity(); i++) {
        if (mixed.is_valid_element(i)) mixed[i] *= shrinks[mixed.get_multidimensional_index(i)[1]];
    }
    mixed.store(Y);
}

// ---------- weights in 4 bits for many rows ----------
//
// Every thread opens 32 weights of one row of B, 16 bytes and a scale, into memory that its SIMD group shares. The
// matrix units multiply that block of 32 x 32 with 16 rows of A. No opened weight ever goes back to main memory.

constant int SIDE = 32;
typedef tensor<threadgroup float, extents<int, SIDE, SIDE>, tensor_inline> Opened;
constexpr constant auto TIMES = matmul2d_descriptor(ROWS, SIDE, SIDE, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
typedef matmul2d<TIMES, execution_simdgroup> Times;

[[max_total_threads_per_threadgroup(32)]]
kernel void matmul_four_blocks(device float* a [[buffer(0)]], device const uchar* b [[buffer(1)]],
                               device float* c [[buffer(2)]], constant uint3& p [[buffer(3)]],
                               threadgroup float* opened [[threadgroup(0)]],
                               uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = at.y * ROWS, cell = at.x * SIDE + lane, rows = min(uint(ROWS), p.x - row), cols = p.y, inner = p.z;
    Matrix A = rows_of(a, row, rows, inner), C = rows_of(c, row, rows, cols);
    device const uint4* steps = (device const uint4*)(b + cell * inner / 2);
    device const ushort* scales = (device const ushort*)(b + cols * inner / 2) + cell * inner / SIDE;
    Opened B(opened, extents<int, SIDE, SIDE>());
    auto sums = Times().get_destination_cooperative_tensor<Matrix, Opened, float>();
    for (ushort i = 0; i < sums.get_capacity(); i++) sums[i] = 0;
    for (uint g = 0; g < inner / SIDE; g++) {
        uint4 group = steps[g];
        float scale = as_type<float>(uint(scales[g]) << 16);
        for (uint i = 0; i < 8; i++) {
            float4 four = float4(int4(uint4(group[i / 2]) >> (uint4(0, 4, 8, 12) + i % 2 * 16) & 15) - 8);
            ((threadgroup float4*)(opened + lane * SIDE))[i] = four * scale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto left = A.slice(g * SIDE, 0);
        Times().run(left, B, sums);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto cells = C.slice(at.x * SIDE, 0);
    sums.store(cells);
}
