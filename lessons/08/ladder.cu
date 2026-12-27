// Your own ladder: how fast each kernel of product.h is on this card, and which share of the card's own limit that
// is. The limits are measured here too, a minute earlier, on the same card.
//   ladder check            the kernels against the plain loop on the CPU
//   ladder measure out.json
#include "problem.h"
#define main limits_main // the two rulers of lesson 6, for NVIDIA cards
#include "limits.cu"
#undef main

struct Rung { Way way; const char* name; double limit; };

int check() {
    Checks checks;
    for (auto [rows, cols, inner] : {std::tuple(20, 30, 40), std::tuple(100, 300, 70), std::tuple(260, 200, 333)}) {
        Product p = problem(rows, cols, inner);
        for (auto [way, name] : {std::pair(PLAIN, "plain"), std::pair(TILED, "tiled"), std::pair(TENSOR, "tensor"),
                                 std::pair(PIPELINE, "pipeline"), std::pair(choose(rows, cols, inner), "choose")}) {
            OK(cudaMemset(p.c, 0x7f, (size_t)up(rows) * p.line_b * sizeof(half)));
            multiply(way, p);
            OK(cudaGetLastError());
            checks.see(std::string(name) + " " + std::to_string(rows) + "x" + std::to_string(cols) + "x" + std::to_string(inner), agrees(p));
        }
        release(p);
    }
    return checks.result();
}

int main(int argc, char** argv) {
    if (!(argc > 2 && has(argc, argv, "measure"))) return check();
    const std::vector<int> sizes = {64, 256, 1024, 2048, 4096};
    Report report;
    auto rungs = [&](const std::vector<Rung>& all) {
        for (auto& r : all) {
            printf("%s\n   ", r.name);
            for (int n : sizes) {
                Product p = problem(n, n, n);
                auto ms = measure([&] { multiply(r.way, p); });
                double gflops = 2.0 * n * n * n / median(ms) / 1e6;
                printf("%9.0f", gflops);
                if (n == sizes.back() && r.limit) printf("   是上限的 %.1f%%", gflops / r.limit * 100);
                fflush(stdout);
                report.rows.push_back("{" + Row().text("name", r.name).num("n", n).put("timed_result_checked", agrees(p, 64) ? "true" : "false")
                                                .speed(ms, 2.0 * n * n * n, "gflops").s + "}");
                release(p);
            }
            printf("\n");
        }
    };
#ifdef TIGHT
    rungs({{PIPELINE, "两级流水,可是行尾不留空", 0}});
#else
    int blocks = processors() * 64, rounds = 4096;
    float4* out = on_gpu<float4>(blocks * BLOCK);
    auto limit = [&](const char* name, double work, const char* unit, const std::function<void()>& run) {
        auto ms = measure(run);
        printf("  %s %.0f\n", name, work / median(ms) / 1e6);
        report.rows.push_back("{" + Row().text("name", name).speed(ms, work, unit).s + "}");
        return work / median(ms) / 1e6;
    };
    printf("这块卡的上限,现在量的:\n");
    double special = limit("Tensor Core,只算不搬,GFLOPS:", 2.0 * 16 * 8 * K * 4 * rounds * blocks * (BLOCK / 32), "gflops",
                           [&] { products<4><<<blocks, BLOCK>>>(out, rounds, false); });
    double common = limit("普通计算单元,只算不搬,GFLOPS:", 2.0 * 2 * 4 * rounds * blocks * BLOCK, "gflops",
                          [&] { chains<float, 2><<<blocks, BLOCK>>>((float*)out, 4 * rounds); });
    const size_t bytes = 2ull << 30;
    float4* x = on_gpu<float4>(bytes / 16);
    fill<<<blocks, BLOCK>>>((float*)x, bytes / 4);
    unsigned warps = blocks * (BLOCK / 32), steps = unsigned((8ull << 30) / 4096 / warps);
    Walk walk = {unsigned(bytes / 16), steps, steps};
    limit("读显存,只搬不算,GB/s:", double(steps) * warps * 4096, "gb_per_s", [&] { read<<<blocks, BLOCK>>>(x, out, walk); });
    OK(cudaFree(x)); OK(cudaFree(out));

    printf("\n你的梯子,方阵,每秒多少十亿次(GFLOPS):\n   ");
    for (int n : sizes) printf("%9d", n);
    printf("\n");
    rungs({{PLAIN, "一个线程算一格", common}, {TILED, "搬进共享内存,大家一起用", common},
           {TENSOR, "交给 Tensor Core", special}, {PIPELINE, "两级流水", special}});
#endif
    report.write(argv[2]);
}
