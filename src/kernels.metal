// Every computation the engine does on the GPU. The GPU runs one small function
// ("kernel") on a grid of threads; each thread finds its place in the grid and
// works out its own share of the answer.
#include <metal_stdlib>
using namespace metal;

// ---------- C = A x B ----------

struct MatMul {
    uint rows, cols, inner;    // C is rows x cols; inner is the length of the sum
    uint a_row, a_col, a_size; // distance in A to the next row, column and matrix
    uint b_row, b_col, b_size; // the same for B; swapping row and col transposes it
};

// One thread per cell of C: a row of A times a column of B, added up.
kernel void matmul(device const float* a [[buffer(0)]],
                   device const float* b [[buffer(1)]],
                   device float* c [[buffer(2)]],
                   constant MatMul& p [[buffer(3)]],
                   uint3 cell [[thread_position_in_grid]]) {
    uint col = cell.x, row = cell.y, batch = cell.z;
    device const float* A = a + batch * p.a_size + row * p.a_row;
    device const float* B = b + batch * p.b_size + col * p.b_col;
    float sum = 0;
    for (uint k = 0; k < p.inner; k++) {
        sum += A[k * p.a_col] * B[k * p.b_row];
    }
    c[(batch * p.rows + row) * p.cols + col] = sum;
}

// Four rows of four numbers. If the matrix is flipped, its rows lie in memory as columns.
float4x4 load_4x4(device const float* x, uint line, bool flip) {
    float4x4 m;
    for (uint i = 0; i < 4; i++) m[i] = float4(((device const packed_float4*)(x + i * line))[0]);
    return flip ? transpose(m) : m;
}

// The same product, but each thread computes 4 x 4 cells. The 32 numbers it loads
// in every round are each used for four cells instead of one.
kernel void matmul_tiled(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant MatMul& p [[buffer(3)]],
                         uint3 tile [[thread_position_in_grid]]) {
    bool flip_a = p.a_col != 1, flip_b = p.b_col != 1;
    uint line_a = max(p.a_row, p.a_col), line_b = max(p.b_row, p.b_col);
    device const float* A = a + tile.z * p.a_size + tile.y * 4 * p.a_row;
    device const float* B = b + tile.z * p.b_size + tile.x * 4 * p.b_col;
    float4x4 sum = float4x4(0);
    for (uint k = 0; k < p.inner; k += 4) {
        float4x4 left = load_4x4(A + k * p.a_col, line_a, flip_a);
        float4x4 top = load_4x4(B + k * p.b_row, line_b, flip_b);
        sum += top * left; // Metal counts columns first, so left x top is written this way round
    }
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
    device const float* B = b + cell * p.b_col;
    uint fours = p.inner / 4;
    float4 sums = 0;
    for (uint i = lane; i < fours; i += 32) {
        sums += float4(((device const packed_float4*)a)[i]) * float4(((device const packed_float4*)B)[i]);
    }
    float sum = sums.x + sums.y + sums.z + sums.w;
    uint k = fours * 4 + lane; // up to three numbers are left over
    if (k < p.inner) sum += a[k] * B[k];
    sum = simd_sum(sum);
    if (lane == 0) c[cell] = sum;
}

// ---------- one thread per number ----------

kernel void add(device const float* a, device const float* b, device float* y,
                uint i [[thread_position_in_grid]]) {
    y[i] = a[i] + b[i];
}

kernel void relu(device const float* x, device float* y,
                 uint i [[thread_position_in_grid]]) {
    y[i] = max(x[i], 0.0f);
}

kernel void relu_back(device const float* x, device const float* dy, device float* dx,
                      uint i [[thread_position_in_grid]]) {
    dx[i] = x[i] > 0 ? dy[i] : 0;
}

// A smooth relu: far below 0 it gives almost nothing, far above 0 it changes nothing.
kernel void silu(device const float* x, device float* y,
                 uint i [[thread_position_in_grid]]) {
    y[i] = x[i] / (1 + exp(-x[i]));
}

kernel void silu_back(device const float* x, device const float* dy, device float* dx,
                      uint i [[thread_position_in_grid]]) {
    float open = 1 / (1 + exp(-x[i]));
    dx[i] = dy[i] * (open + x[i] * open * (1 - open));
}

// The way back is the same kernel: what was dropped had no part in the result.
kernel void drop(device const float* x, device const float* dice, device float* y,
                 uint i [[thread_position_in_grid]]) {
    y[i] = keep_or_drop(x[i], dice, i);
}

// Number by number. b may be a single row, which is then used again for every row of a.
kernel void multiply(device const float* a, device const float* b, device float* y,
                     constant uint& b_size, uint i [[thread_position_in_grid]]) {
    y[i] = a[i] * b[i % b_size];
}

// The way back to b: a number that was used in many rows collects from all of them.
kernel void multiply_back(device const float* a, device const float* dy, device float* db,
                          constant uint2& p, uint i [[thread_position_in_grid]]) {
    uint b_size = p.x, rows = p.y;
    float sum = 0;
    for (uint row = 0; row < rows; row++) sum += a[row * b_size + i] * dy[row * b_size + i];
    db[i] = sum;
}

struct Rotate { uint chars, width; float way; };

// Read a row as points on a plane: number j is x and number j + width / 2 is y. Turn every
// point around the origin; `turns` holds the cosines and sines for each place in the text.
// `way` is 1 to turn, -1 to turn back.
kernel void rotate(device const float* x, device const float* turns, device float* y,
                   constant Rotate& p, uint i [[thread_position_in_grid]]) {
    uint col = i % p.width, half_width = p.width / 2, j = col % half_width;
    turns += i / p.width % p.chars * p.width;
    x += i - col;
    float cosine = turns[j], sine = turns[j + half_width] * p.way;
    y[i] = col < half_width ? x[j] * cosine - x[j + half_width] * sine
                            : x[j] * sine + x[j + half_width] * cosine;
}

// The same for models that write a point as two neighbours: number 2j is x and number 2j + 1 is y.
kernel void rotate_neighbours(device const float* x, device const float* turns, device float* y,
                              constant Rotate& p, uint i [[thread_position_in_grid]]) {
    uint col = i % p.width, j = col / 2;
    turns += i / p.width % p.chars * p.width;
    x += i - col % 2;
    float cosine = turns[j], sine = turns[j + p.width / 2] * p.way;
    y[i] = col % 2 == 0 ? x[0] * cosine - x[1] * sine : x[0] * sine + x[1] * cosine;
}

// Swap the two middle axes: [batch, m, n, width] becomes [batch, n, m, width].
// This is how one wide row is cut into heads, and how the heads are put back.
kernel void swap_axes(device const float* x, device float* y, constant uint3& p,
                      uint i [[thread_position_in_grid]]) {
    uint m = p.x, n = p.y, width = p.z;
    uint w = i % width, a = i / width % n, b = i / width / n % m, batch = i / width / n / m;
    y[((batch * n + a) * m + b) * width + w] = x[i];
}

// Put the rows of b under the rows of a, matrix by matrix. The KV cache grows with it.
kernel void stack_rows(device const float* a, device const float* b, device float* y,
                       constant uint3& p, uint3 at [[thread_position_in_grid]]) {
    uint a_rows = p.x, b_rows = p.y, cols = p.z, row = at.y;
    y[(at.z * (a_rows + b_rows) + row) * cols + at.x] =
        row < a_rows ? a[(at.z * a_rows + row) * cols + at.x]
                     : b[(at.z * b_rows + row - a_rows) * cols + at.x];
}

// ---------- one thread per row ----------

struct Norm { uint cols; float floor; };

// Scale a row to length sqrt(cols), so its numbers are about 1 in size.
kernel void rmsnorm(device const float* x, device float* y, constant Norm& p,
                    uint row [[thread_position_in_grid]]) {
    uint cols = p.cols;
    x += row * cols; y += row * cols;
    float sum = 0;
    for (uint j = 0; j < cols; j++) sum += x[j] * x[j];
    float scale = rsqrt(sum / cols + p.floor);
    for (uint j = 0; j < cols; j++) y[j] = x[j] * scale;
}

kernel void rmsnorm_back(device const float* x, device const float* dy, device float* dx,
                         constant Norm& p, uint row [[thread_position_in_grid]]) {
    uint cols = p.cols;
    x += row * cols; dy += row * cols; dx += row * cols;
    float sum = 0, dot = 0;
    for (uint j = 0; j < cols; j++) { sum += x[j] * x[j]; dot += x[j] * dy[j]; }
    float scale = rsqrt(sum / cols + p.floor);
    for (uint j = 0; j < cols; j++) dx[j] = scale * (dy[j] - x[j] * dot * scale * scale / cols);
}

struct Softmax { uint chars, cols, start; float scale; };

// Turn a row of scores into shares that add up to 1. A character may look at itself
// and at what came before it; everything after it gets a share of 0.
kernel void softmax(device const float* x, device float* y, constant Softmax& p,
                    uint i [[thread_position_in_grid]]) {
    x += i * p.cols; y += i * p.cols;
    uint visible = min(p.start + i % p.chars + 1, p.cols);
    float top = -INFINITY, sum = 0;
    for (uint j = 0; j < visible; j++) top = max(top, x[j] * p.scale);
    for (uint j = 0; j < visible; j++) sum += exp(x[j] * p.scale - top);
    for (uint j = 0; j < p.cols; j++) y[j] = j < visible ? exp(x[j] * p.scale - top) / sum : 0;
}

kernel void softmax_back(device const float* y, device const float* dy, device float* dx,
                         constant Softmax& p, uint i [[thread_position_in_grid]]) {
    y += i * p.cols; dy += i * p.cols; dx += i * p.cols;
    float dot = 0;
    for (uint j = 0; j < p.cols; j++) dot += y[j] * dy[j];
    for (uint j = 0; j < p.cols; j++) dx[j] = p.scale * y[j] * (dy[j] - dot);
}

// How surprised was the model by the right answer? loss = -log(its probability).
// The gradient falls out of the same numbers: probability minus 1 for the right one.
kernel void cross_entropy(device const float* x, device const uint* targets,
                          device float* loss, device float* dx, constant uint& cols,
                          uint row [[thread_position_in_grid]]) {
    x += row * cols; dx += row * cols;
    uint target = targets[row];
    bool counted = target < cols; // padding after the end of a poem is not counted
    float top = -INFINITY, sum = 0;
    for (uint j = 0; j < cols; j++) top = max(top, x[j]);
    for (uint j = 0; j < cols; j++) sum += exp(x[j] - top);
    loss[row] = counted ? log(sum) + top - x[target] : 0;
    for (uint j = 0; j < cols; j++) dx[j] = counted ? exp(x[j] - top) / sum - (j == target) : 0;
}

// Look up one row of the table for every id.
kernel void embed(device const float* table, device const uint* ids, device float* y,
                  constant uint& cols, uint2 at [[thread_position_in_grid]]) {
    y[at.y * cols + at.x] = table[ids[at.y] * cols + at.x];
}

// Each number in the table collects the gradients of all the places that used its row.
kernel void embed_back(device const uint* ids, device const float* dy, device float* dtable,
                       constant uint2& p, uint2 at [[thread_position_in_grid]]) {
    uint count = p.x, cols = p.y;
    float sum = 0;
    for (uint i = 0; i < count; i++) {
        if (ids[i] == at.y) sum += dy[i * cols + at.x];
    }
    dtable[at.y * cols + at.x] = sum;
}

// ---------- AdamW: one thread per weight ----------

struct AdamW { float rate, decay, beta1, beta2, fix1, fix2, grad_scale; };

kernel void adamw(device float* w, device const float* grad, device float* mean,
                  device float* square, constant AdamW& p, uint i [[thread_position_in_grid]]) {
    float g = grad[i] * p.grad_scale;
    mean[i] = p.beta1 * mean[i] + (1 - p.beta1) * g;
    square[i] = p.beta2 * square[i] + (1 - p.beta2) * g * g;
    float step = (mean[i] * p.fix1) / (sqrt(square[i] * p.fix2) + 1e-8f);
    w[i] -= p.rate * (step + p.decay * w[i]);
}

// ---------- bench only ----------

// Nothing but multiply-adds on registers: 8 chains of 4 numbers, 2 operations each.
kernel void ceiling(device float* out, constant uint& rounds, uint i [[thread_position_in_grid]]) {
    float4 x[8], m = 0.999f + 1e-9f * i;
    for (uint j = 0; j < 8; j++) x[j] = float4(i + j);
    for (uint r = 0; r < rounds; r++) {
        for (uint j = 0; j < 8; j++) x[j] = fma(x[j], m, m);
    }
    float4 sum = 0;
    for (uint j = 0; j < 8; j++) sum += x[j];
    out[i] = sum.x + sum.y + sum.z + sum.w;
}

// Nothing but reading. 32 threads walk side by side along a stretch of memory that is theirs alone,
// 4 KB a step: each thread takes 8 times 4 numbers. The sum is written down, or the compiler would
// see that nobody needs the numbers and leave the reading out.
kernel void read_through(device const float4* x, device float4* out, constant uint& steps,
                         uint i [[thread_position_in_grid]]) {
    uint start = i / 32 * steps * 256 + i % 32;
    float4 sum = 0;
    for (uint s = 0; s < steps; s++) {
        for (uint j = 0; j < 8; j++) sum += x[start + s * 256 + j * 32];
    }
    out[i] = sum;
}
