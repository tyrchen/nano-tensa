// ---------- several steps in one kernel, written by hand ----------
//
// The compiler in fuse.rs lets every thread look only at its own place, and lets a kernel add up a row only once.
// What needs more than that is here.

// A question or a key in one go: bring the row to the same length, scale each column by a weight, turn it by the
// angles of its place. To turn number j a thread needs its partner, half a row away.
kernel void norm_turn(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                      device const float* turns [[buffer(2)]], device float* y [[buffer(3)]],
                      constant uint2& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint chars = p.x, width = p.y, half_width = width / 2;
    x += row * width; y += row * width; turns += row % chars * width;
    float sum = 0;
    for (uint c = lane; c < width; c += 32) sum += x[c] * x[c];
    float scale = rsqrt(simd_sum(sum) / width + 1e-6f);
    for (uint c = lane; c < width; c += 32) {
        uint j = c % half_width, k = j + half_width;
        float a = x[j] * w[j] * scale, b = x[k] * w[k] * scale;
        y[c] = c < half_width ? a * turns[j] - b * turns[k] : a * turns[k] + b * turns[j];
    }
}

// multiply_back with 32 threads for a column: each adds up every 32nd row.
kernel void multiply_columns(device const float* a [[buffer(0)]], device const float* dy [[buffer(1)]],
                             device float* db [[buffer(2)]], constant uint2& p [[buffer(3)]],
                             uint col [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint cols = p.x, rows = p.y;
    float sum = 0;
    for (uint row = lane; row < rows; row += 32) sum += a[row * cols + col] * dy[row * cols + col];
    sum = simd_sum(sum);
    if (lane == 0) db[col] = sum;
}

// embed_back writes a gradient for the whole table, and nearly all of it is 0. If the table has a gradient already,
// only the rows that were used need to change. The first place that used a row adds up for all the others.
kernel void embed_add(device const uint* ids [[buffer(0)]], device const float* dy [[buffer(1)]],
                      device float* dtable [[buffer(2)]], constant uint2& p [[buffer(3)]],
                      uint2 at [[thread_position_in_grid]]) {
    uint count = p.x, cols = p.y, id = ids[at.y];
    for (uint i = 0; i < at.y; i++) {
        if (ids[i] == id) return;
    }
    float sum = 0;
    for (uint i = at.y; i < count; i++) {
        if (ids[i] == id) sum += dy[i * cols + at.x];
    }
    dtable[id * cols + at.x] += sum;
}

// cross_entropy with 32 threads for a row. It needs the largest score before it can add up, and the sum before it
// can write: three walks, where the compiler knows two.
kernel void cross_entropy_row(device const float* x [[buffer(0)]], device const uint* targets [[buffer(1)]],
                              device float* loss [[buffer(2)]], device float* dx [[buffer(3)]],
                              constant uint& cols [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    x += row * cols; dx += row * cols;
    uint target = targets[row];
    bool counted = target < cols;
    float top = -FLT_MAX, sum = 0;
    for (uint j = lane; j < cols; j += 32) top = max(top, x[j]);
    top = simd_max(top);
    for (uint j = lane; j < cols; j += 32) sum += exp(x[j] - top);
    sum = simd_sum(sum);
    if (lane == 0) loss[row] = counted ? log(sum) + top - x[target] : 0;
    for (uint j = lane; j < cols; j += 32) dx[j] = counted ? exp(x[j] - top) / sum - (j == target) : 0;
}
