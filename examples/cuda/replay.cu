// The same list of kernels, handed to the GPU in three ways:
//   wait    start one, wait until it is done, start the next
//   queue   start them all, wait once at the end
//   graph   record the list once as a CUDA Graph, then replay it with a single call
// How long is the GPU idle between two kernels?
#include <chrono>

#include "common.h"
#include "gaps.h"

constexpr int STEPS = 200, COUNT = 1 << 16;

// Every step needs the result of the one before, and the order matters. `rounds` makes a step longer.
__global__ void step(float* x, int number, int rounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float y = x[i];
    for (int r = 0; r < rounds; r++) y = fmaf(y, 0.5f, float((number + SLIP) % 7 + r % 3));
    x[i] = y;
}

void start(float* x, int number, int rounds, cudaStream_t stream) {
    step<<<COUNT / 256, 256, 0, stream>>>(x, number, rounds);
}

struct Runner {
    float* x = on_gpu<float>(COUNT);
    int rounds;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t replay;
    double record_ms;

    explicit Runner(int rounds) : rounds(rounds) {
        OK(cudaStreamCreate(&stream));
        auto begin = std::chrono::steady_clock::now();
        OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int s = 0; s < STEPS; s++) start(x, s, rounds, stream); // written down, not run
        OK(cudaStreamEndCapture(stream, &graph));
        OK(cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0));
        record_ms = since(begin);
    }
    ~Runner() { cudaGraphExecDestroy(replay); cudaGraphDestroy(graph); cudaStreamDestroy(stream); cudaFree(x); }

    static double since(std::chrono::steady_clock::time_point begin) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    }
    void reset() { OK(cudaMemsetAsync(x, 0, COUNT * sizeof(float), stream)); OK(cudaStreamSynchronize(stream)); }

    // Hands over the list and does not wait for its end, except in the first way, which has to.
    void hand_over(const std::string& way) {
        if (way == "graph") { OK(cudaGraphLaunch(replay, stream)); return; }
        for (int s = 0; s < STEPS; s++) {
            start(x, s, rounds, stream);
            if (way == "wait") OK(cudaStreamSynchronize(stream));
        }
    }
};

const char* WAYS[] = {"wait", "queue", "graph"};

bool agrees(Runner& r) {
    float y = 0;
    for (int s = 0; s < STEPS; s++) for (int k = 0; k < r.rounds; k++) y = fmaf(y, 0.5f, float(s % 7 + k % 3));
    for (float got : from_gpu(r.x, COUNT)) if (got != y) return false;
    return true;
}

int main(int argc, char** argv) {
    if (!(argc > 2 && has(argc, argv, "measure"))) {
        Checks checks;
        for (int rounds : {1, 50}) for (const char* way : WAYS) {
            Runner r(rounds);
            r.reset();
            r.hand_over(way);
            OK(cudaStreamSynchronize(r.stream));
            checks.see(std::string(way) + " rounds=" + std::to_string(rounds), agrees(r));
        }
        return checks.result();
    }
    Report report;
    for (int rounds : {1, 1000, 10000, 100000}) {
        Runner r(rounds);
        for (const char* way : WAYS) {
            // Without the profiler: the whole list by the CPU's clock, and how long the CPU was busy with it.
            std::vector<double> whole, handing;
            for (int i = 0; i < WARM_UP + RUNS; i++) {
                r.reset();
                auto begin = std::chrono::steady_clock::now();
                r.hand_over(way);
                double handed = Runner::since(begin);
                OK(cudaStreamSynchronize(r.stream));
                if (i >= WARM_UP) whole.push_back(Runner::since(begin)), handing.push_back(handed);
            }
            bool right = agrees(r);
            // With it: every kernel's start and end by the GPU's clock.
            std::vector<double> kernel_us, gap_us, last_run, idle_share;
            for (int i = 0; i < WARM_UP + RUNS; i++) {
                r.reset();
                auto seen = watch([&] { r.hand_over(way); });
                if (i < WARM_UP) continue;
                if (seen.size() != STEPS) { fprintf(stderr, "%zu kernels seen, not %d\n", seen.size(), STEPS); exit(3); }
                last_run.clear();
                double busy = 0;
                for (int s = 0; s < STEPS; s++) {
                    kernel_us.push_back((seen[s].end - seen[s].start) / 1e3);
                    busy += kernel_us.back();
                    if (s) last_run.push_back((double(seen[s].start) - double(seen[s - 1].end)) / 1e3);
                }
                gap_us.insert(gap_us.end(), last_run.begin(), last_run.end());
                idle_share.push_back(1 - busy / ((seen.back().end - seen.front().start) / 1e3));
            }
            Row row;
            row.text("what", "replay").text("way", way).num("kernels", STEPS).num("rounds", rounds)
                .num("median_kernel_us", median(kernel_us)).num("median_gap_us", median(gap_us))
                .num("median_idle_share", median(idle_share)).num("median_whole_ms", median(whole))
                .num("median_handing_over_ms", median(handing));
            if (!strcmp(way, "graph")) row.num("recording_once_ms", r.record_ms);
            report.add(row.put("timed_result_checked", right ? "true" : "false").list("idle_share", idle_share)
                           .list("whole_ms", whole).list("handing_over_ms", handing).list("gaps_us_of_the_last_run", last_run));
        }
    }
    report.write(argv[2]);
}
