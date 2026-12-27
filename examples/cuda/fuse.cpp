// A chain of small steps, y = f(x) for hundreds of millions of numbers. Run one kernel per step, and every
// result in between goes out to memory and comes back. Or write one kernel for the whole chain, here and
// now, and let NVIDIA's runtime compiler (NVRTC) build it: the results in between stay in registers.
#include <cuda.h>
#include <nvrtc.h>

#include <chrono>

#include "common.h"

#define CU(call)                                                                                  \
    do {                                                                                          \
        CUresult error = (call);                                                                  \
        if (error != CUDA_SUCCESS) { fprintf(stderr, "%s:%d: CUDA error %d\n", __FILE__, __LINE__, error); exit(3); } \
    } while (0)

// A step is a line of C. The same text goes to the GPU's compiler and, through the macro, to the CPU's.
struct Step {
    const char* text;
    float (*on_cpu)(float);
};
#define STEP(line) {#line, [](float y) -> float { return line; }}
const std::vector<Step> STEPS = {
    STEP(y * 1.5f + 0.25f),        STEP(y > 0 ? y : 0.1f * y),    STEP(y * y - 0.5f),         STEP(y / (1 + fabsf(y))),
    STEP(y * -0.75f + 0.5f),       STEP(fmaxf(y, -0.4f)),         STEP(y * (1 - 0.3f * y)),   STEP(y / (1.5f + fabsf(y))),
    STEP(y * 1.25f - 0.125f),      STEP(y > 0 ? 0.9f * y : y),    STEP(0.6f - y * y),         STEP(y / (2 + fabsf(y))),
    STEP(y * -1.5f + 0.375f),      STEP(fminf(y, 0.45f)),         STEP(y * (1 + 0.2f * y)),   STEP(y / (1.25f + fabsf(y))),
};

// ---------- the little compiler ----------

// The source of one kernel that does steps first .. last - 1.
std::string source(int first, int last) {
    std::string code = "extern \"C\" __global__ void kernel(const float* x, float* out, unsigned long long n) {\n"
                       "    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
                       "    if (i >= n) return;\n"
                       "    float y = x[i];\n";
    for (int s = first; s < last - SLIP; s++) code += "    y = " + std::string(STEPS[s].text) + ";\n";
    return code + "    out[i] = y;\n}\n";
}

struct Built {
    CUmodule module;
    CUfunction kernel;
    double compile_ms, load_ms;
};

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// NVRTC and the driver may remember a source they have seen. A comment with a new number keeps every
// build an honest first one.
Built build(std::string code) {
    static int number = 0;
    code = "// " + std::to_string(number++) + " " + std::to_string(now_ms()) + "\n" + code;
    nvrtcProgram program;
    auto check = [&](nvrtcResult result) {
        if (result == NVRTC_SUCCESS) return;
        size_t size = 1;
        nvrtcGetProgramLogSize(program, &size);
        std::string log(size, ' ');
        nvrtcGetProgramLog(program, &log[0]);
        fprintf(stderr, "%s\n%s\n%s\n", nvrtcGetErrorString(result), log.c_str(), code.c_str());
        exit(3);
    };
    std::string arch = "-arch=sm_" + std::to_string(SM);
    const char* options[] = {arch.c_str()};
    Built b;
    double start = now_ms();
    check(nvrtcCreateProgram(&program, code.c_str(), "fused.cu", 0, nullptr, nullptr));
    check(nvrtcCompileProgram(program, 1, options));
    size_t size;
    check(nvrtcGetCUBINSize(program, &size));
    std::vector<char> binary(size);
    check(nvrtcGetCUBIN(program, binary.data()));
    b.compile_ms = now_ms() - start;
    start = now_ms();
    CU(cuModuleLoadData(&b.module, binary.data()));
    CU(cuModuleGetFunction(&b.kernel, b.module, "kernel"));
    b.load_ms = now_ms() - start;
    check(nvrtcDestroyProgram(&program));
    return b;
}

void launch(const Built& b, const float* x, float* out, unsigned long long n) {
    void* arguments[] = {&x, &out, &n};
    CU(cuLaunchKernel(b.kernel, unsigned((n + 255) / 256), 1, 1, 256, 1, 1, 0, 0, arguments, nullptr));
}

// ---------- running ----------

struct Chain {
    std::vector<Built> parts;
    double compile_ms = 0, load_ms = 0;
    Chain(int steps, bool fused) {
        for (int s = 0; s < steps; s += fused ? steps : 1) {
            parts.push_back(build(source(s, fused ? steps : s + 1)));
            compile_ms += parts.back().compile_ms, load_ms += parts.back().load_ms;
        }
    }
    ~Chain() { for (auto& b : parts) cuModuleUnload(b.module); }
    // Two buffers take turns. The result is where the last step wrote it.
    float* run(const float* x, float* a, float* b, size_t n) const {
        for (auto& part : parts) {
            launch(part, x, a, n);
            x = a;
            std::swap(a, b);
        }
        return b;
    }
};

float first(size_t i) { return dense(i); }

bool agrees(const float* result, int steps, size_t n, size_t some) {
    auto got = from_gpu(result, n);
    for (size_t s = 0; s < some; s++) {
        size_t i = some == n ? s : mix(s + 3) % n;
        float y = first(i);
        for (int t = 0; t < steps; t++) y = STEPS[t].on_cpu(y);
        if (!(std::abs(got[i] - y) <= 1e-5f)) return false;
    }
    return true;
}

struct Buffers {
    size_t n;
    float *x, *a, *b;
    explicit Buffers(size_t n) : n(n) {
        std::vector<float> numbers(n);
        for (size_t i = 0; i < n; i++) numbers[i] = first(i);
        x = on_gpu(numbers), a = on_gpu<float>(n), b = on_gpu<float>(n);
    }
    ~Buffers() { cudaFree(x); cudaFree(a); cudaFree(b); }
};

int main(int argc, char** argv) {
    OK(cudaSetDevice(0));
    OK(cudaFree(nullptr)); // the driver calls below use the context that this creates
    const int lengths[] = {1, 2, 4, 8, 16};
    if (!(argc > 2 && has(argc, argv, "measure"))) {
        Checks checks;
        Buffers m(10000);
        for (int steps : lengths) for (bool fused : {false, true}) {
            Chain chain(steps, fused);
            checks.see(std::string(fused ? "fused " : "step by step ") + std::to_string(steps), agrees(chain.run(m.x, m.a, m.b, m.n), steps, m.n, m.n));
        }
        return checks.result();
    }
    Report report;
    report.add(Row().text("what", "generated source for 4 steps").text("source", source(0, 4)));
    build(source(0, 1)); // the compiler itself has to be loaded once
    for (size_t n : {size_t(1) << 20, size_t(1) << 24, size_t(1) << 28}) {
        if (has(argc, argv, "quick") && n > (1 << 24)) break;
        Buffers m(n);
        for (int steps : lengths) {
            double medians[2];
            for (bool fused : {false, true}) {
                Chain chain(steps, fused);
                std::vector<double> compiles;
                for (int i = 0; i < RUNS; i++) compiles.push_back(Chain(steps, fused).compile_ms);
                float* result = nullptr;
                auto ms = measure([&] { result = chain.run(m.x, m.a, m.b, n); });
                medians[fused] = median(ms);
                double bytes = 8.0 * n * chain.parts.size();
                Row row;
                row.text("what", "chain").text("way", fused ? "fused" : "step by step").num("steps", steps).num("numbers", n)
                    .num("moved_bytes", bytes).num("median_compile_ms", median(compiles)).num("load_ms", chain.load_ms);
                if (fused) row.num("runs_until_compiling_pays", median(compiles) / (medians[0] - medians[1]));
                row.put("timed_result_checked", agrees(result, steps, n, 1000) ? "true" : "false");
                report.add(row.list("compile_ms", compiles).speed(ms, bytes, "gb_per_s"));
            }
        }
    }
    report.write(argv[2]);
}
