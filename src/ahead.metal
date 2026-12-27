
// ---------- the likeliest token ----------

// Which of the scores is the largest? The CPU would have to wait for them and look at each. 16 SIMD groups walk along
// the row together, and at the end the first thread asks every group for its best one. Of two that are equal the
// first one wins.
kernel void likeliest(device const float* x [[buffer(0)]], device uint* y [[buffer(1)]],
                      constant uint2& p [[buffer(2)]], uint at [[thread_index_in_threadgroup]],
                      uint threads [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]],
                      threadgroup float* tops [[threadgroup(0)]], threadgroup uint* ids [[threadgroup(1)]]) {
    uint cols = p.x;
    x += p.y * cols; // the last row
    float top = -INFINITY;
    uint id = UINT_MAX;
    for (uint j = at; j < cols; j += threads) {
        if (x[j] > top) { top = x[j]; id = j; }
    }
    float highest = simd_max(top);
    id = simd_min(top == highest ? id : UINT_MAX);
    if (lane == 0) { tops[group] = highest; ids[group] = id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at > 0) return;
    for (uint g = 1; g < groups; g++) {
        if (tops[g] > highest || (tops[g] == highest && ids[g] < id)) { highest = tops[g]; id = ids[g]; }
    }
    y[0] = id;
}
