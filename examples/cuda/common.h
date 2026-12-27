// What every experiment here shares: numbers that the CPU and the GPU can both work out, a clock that
// runs on the GPU, and just enough JSON to write the results down.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#define OK(call)                                                                                  \
    do {                                                                                          \
        cudaError_t error = (call);                                                               \
        if (error != cudaSuccess) {                                                               \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error));        \
            exit(3);                                                                              \
        }                                                                                         \
    } while (0)

// Every program is built twice. In the second build SLIP is 1, and each kernel makes one small mistake
// with it. The check has to notice every one of them; if it does not, the check is worthless.
#ifdef PLANT
constexpr int SLIP = 1;
#else
constexpr int SLIP = 0;
#endif

// ---------- numbers without a file ----------

// The i-th random number of a list, worked out from i alone (the finisher of splitmix64).
__host__ __device__ inline unsigned mix(unsigned long long i) {
    i = (i + 1) * 0x9e3779b97f4a7c15ull;
    i = (i ^ (i >> 30)) * 0xbf58476d1ce4e5b9ull;
    i = (i ^ (i >> 27)) * 0x94d049bb133111ebull;
    return unsigned(i >> 32);
}

// Between -1 and 1, with all the digits a half can hold.
__host__ __device__ inline float dense(unsigned long long i) { return int(mix(i) >> 20) / 2048.0f - 1; }

// ---------- memory ----------

template <typename T> T* on_gpu(size_t count) {
    T* p;
    OK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

template <typename T> T* on_gpu(const std::vector<T>& x) {
    T* p = on_gpu<T>(x.size());
    OK(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <typename T> std::vector<T> from_gpu(const T* p, size_t count) {
    std::vector<T> x(count);
    OK(cudaMemcpy(x.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return x;
}

// ---------- time ----------

constexpr int WARM_UP = 5, RUNS = 15;
constexpr double WARM_UP_MS = 300; // at least this long too, so that the card has left its resting clock

// Milliseconds between two marks that the GPU itself makes in its queue, before and after the work.
// Short work is queued `repeat` times. The queue is held back until all of it is there, so the time
// does not contain the CPU's effort of filling it.
inline double gpu_ms(const std::function<void()>& work, int repeat = 1) {
    static cudaEvent_t before, after;
    static bool ready = false;
    if (!ready) { OK(cudaEventCreate(&before)); OK(cudaEventCreate(&after)); ready = true; }
    std::atomic<bool> open{repeat == 1};
    auto wait = [](void* flag) {
        while (!*(std::atomic<bool>*)flag) std::this_thread::yield();
    };
    if (repeat > 1) OK(cudaLaunchHostFunc(0, wait, &open));
    OK(cudaEventRecord(before));
    for (int i = 0; i < repeat; i++) work();
    OK(cudaEventRecord(after));
    open = true;
    OK(cudaEventSynchronize(after));
    OK(cudaGetLastError());
    float ms;
    OK(cudaEventElapsedTime(&ms, before, after));
    return ms / repeat;
}

inline std::vector<double> measure(const std::function<void()>& work, int runs = RUNS) {
    double once = 1e30, spent = 0;
    for (int i = 0; i < WARM_UP || (spent < WARM_UP_MS && i < 2000); i++) {
        double ms = gpu_ms(work);
        once = std::min(once, ms), spent += ms;
    }
    int repeat = std::min(100, std::max(1, int(std::ceil(2 / std::max(once, 0.001))))); // at least 2 ms
    std::vector<double> ms;
    for (int i = 0; i < runs; i++) ms.push_back(gpu_ms(work, repeat));
    return ms;
}

inline double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}

// ---------- results ----------

struct Row {
    std::string s;
    Row& put(const char* key, const std::string& json) {
        s += (s.empty() ? "" : ",") + ("\"" + std::string(key) + "\":") + json;
        return *this;
    }
    static std::string number(double x) {
        char text[40];
        snprintf(text, sizeof text, "%.7g", x);
        return std::isfinite(x) ? text : "null";
    }
    Row& text(const char* key, const std::string& x) {
        std::string quoted = "\"";
        for (char c : x) quoted += c == '\n' ? "\\n" : c == '"' || c == '\\' ? std::string("\\") + c : std::string(1, c);
        return put(key, quoted + "\"");
    }
    Row& num(const char* key, double x) { return put(key, number(x)); }
    Row& list(const char* key, const std::vector<double>& xs) {
        std::string all;
        for (double x : xs) all += (all.empty() ? "" : ",") + number(x);
        return put(key, "[" + all + "]");
    }
    // Every time in the order it was measured, their median, and how much was done per second.
    Row& speed(const std::vector<double>& ms, double work, const char* unit) {
        return num("median_ms", median(ms)).num(unit, work / median(ms) / 1e6).list("ms", ms);
    }
};

struct Report {
    std::vector<std::string> rows;
    void add(const Row& row) {
        rows.push_back("{" + row.s + "}");
        printf("%.200s\n", rows.back().c_str());
        fflush(stdout);
    }
    void write(const char* path) {
        FILE* f = fopen(path, "w");
        if (!f) { perror(path); exit(3); }
        fprintf(f, "[");
        for (size_t i = 0; i < rows.size(); i++) fprintf(f, "%s\n%s", i ? "," : "", rows[i].c_str());
        fprintf(f, "\n]\n");
        fclose(f);
    }
};

// One line per check. A program ends with 0 if everything was right and with 1 if something was not.
struct Checks {
    int wrong = 0, all = 0;
    void see(const std::string& what, bool right) {
        all++;
        wrong += !right;
        printf("%s %s\n", right ? "right" : "WRONG", what.c_str());
        fflush(stdout);
    }
    // In the planted build, every single check must fail.
    int result() const {
        printf("%d of %d checks found a difference\n", wrong, all);
        return wrong == 0 ? 0 : wrong == all ? 1 : 2;
    }
};

inline bool has(int argc, char** argv, const char* word) {
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], word)) return true;
    return false;
}
