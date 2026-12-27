// The softmax of the engine lets one thread do a whole row. With 32 threads to a row the table gets a fair chance. Put
// behind src/kernels.metal, so Softmax is the engine's.
kernel void softmax_wide(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                         constant Softmax& p [[buffer(2)]], uint i [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    x += i * p.cols; y += i * p.cols;
    uint visible = min(p.start + i % p.chars + 1, p.cols);
    float top = -FLT_MAX, sum = 0;
    for (uint j = lane; j < visible; j += 32) top = max(top, x[j] * p.scale);
    top = simd_max(top);
    for (uint j = lane; j < visible; j += 32) sum += exp(x[j] * p.scale - top);
    sum = simd_sum(sum);
    for (uint j = lane; j < p.cols; j += 32) y[j] = j < visible ? exp(x[j] * p.scale - top) / sum : 0;
}

kernel void softmax_back_wide(device const float* y [[buffer(0)]], device const float* dy [[buffer(1)]],
                              device float* dx [[buffer(2)]], constant Softmax& p [[buffer(3)]],
                              uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    y += i * p.cols; dy += i * p.cols; dx += i * p.cols;
    float dot = 0;
    for (uint j = lane; j < p.cols; j += 32) dot += y[j] * dy[j];
    dot = simd_sum(dot);
    for (uint j = lane; j < p.cols; j += 32) dx[j] = p.scale * y[j] * (dy[j] - dot);
}
