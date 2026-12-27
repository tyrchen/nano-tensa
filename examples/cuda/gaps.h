// When did every kernel start and end? CUPTI, the library under NVIDIA's profilers, writes it down by the
// GPU's clock, in nanoseconds. https://docs.nvidia.com/cupti/
#pragma once
#include <cupti.h>

#include "common.h"

#define CUPTI(call)                                                                               \
    do {                                                                                          \
        CUptiResult result = (call);                                                              \
        if (result != CUPTI_SUCCESS) {                                                            \
            const char* text = "";                                                                \
            cuptiGetResultString(result, &text);                                                  \
            fprintf(stderr, "%s:%d: CUPTI: %s\n", __FILE__, __LINE__, text);                      \
            exit(3);                                                                              \
        }                                                                                         \
    } while (0)

struct Span { unsigned long long start, end; };
inline std::vector<Span> spans;

inline void CUPTIAPI give_buffer(uint8_t** buffer, size_t* size, size_t* most) {
    *size = 8 << 20, *most = 0;
    *buffer = (uint8_t*)aligned_alloc(8, *size);
}
inline void CUPTIAPI take_buffer(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    CUpti_Activity* record = nullptr;
    while (valid && cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
        // RECORD is the newest kernel record that this version of CUPTI knows; run.py looks it up.
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) spans.push_back({((RECORD*)record)->start, ((RECORD*)record)->end});
    }
    free(buffer);
}

// The kernels that `work` starts, in the order they ran.
inline std::vector<Span> watch(const std::function<void()>& work) {
    static bool ready = false;
    if (!ready) CUPTI(cuptiActivityRegisterCallbacks(give_buffer, take_buffer));
    ready = true;
    spans.clear();
    CUPTI(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    work();
    OK(cudaDeviceSynchronize());
    CUPTI(cuptiActivityFlushAll(1));
    CUPTI(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    std::sort(spans.begin(), spans.end(), [](Span a, Span b) { return a.start < b.start; });
    return spans;
}
