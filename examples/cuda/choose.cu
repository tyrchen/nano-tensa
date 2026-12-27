// Which kernel of product.h is the fastest for which shape? This is where the rule in choose() comes from.
#include "problem.h"

const char* NAMES[] = {"plain", "tiled", "tensor", "pipeline"};

int main(int argc, char** argv) {
    if (!(argc > 2 && has(argc, argv, "measure"))) {
        Checks checks;
        for (auto [rows, cols, inner] : {std::tuple(20, 30, 40), std::tuple(100, 300, 70), std::tuple(260, 200, 333)}) {
            Product p = problem(rows, cols, inner);
            for (Way way : {PLAIN, TILED, TENSOR, PIPELINE}) {
                OK(cudaMemset(p.c, 0x7f, (size_t)up(rows) * p.line_b * sizeof(half)));
                multiply(way, planted(p));
                OK(cudaGetLastError());
                checks.see(std::string(NAMES[way]) + " " + std::to_string(rows) + "x" + std::to_string(cols) + "x" + std::to_string(inner), agrees(p));
            }
            release(p);
        }
        return checks.result();
    }
    Report report;
    std::vector<std::vector<int>> shapes;
    for (int n : {32, 64, 96, 128, 160, 192, 256, 384, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192}) shapes.push_back({n, n, n});
    for (int inner : {1024, 8192})
        for (auto [rows, cols] : {std::pair(1, 1024), std::pair(16, 1024), std::pair(64, 1024), std::pair(1024, 16), std::pair(1024, 64), std::pair(64, 64),
                                  std::pair(128, 128), std::pair(128, 256), std::pair(256, 256), std::pair(512, 512), std::pair(1024, 1024), std::pair(4096, 4096)})
            shapes.push_back({rows, cols, inner});
    shapes.push_back({8192, 8192, 1024}), shapes.push_back({8192, 8192, 4096}), shapes.push_back({1024, 1024, 16384});
    for (auto& s : shapes) {
        double work = 2.0 * s[0] * s[1] * s[2];
        if (has(argc, argv, "quick") && work > 3e9) continue;
        Product p = problem(s[0], s[1], s[2]);
        for (Way way : {TILED, TENSOR, PIPELINE}) {
            if (way == TILED && work > 2e10) continue;
            auto ms = measure([&] { multiply(way, p); });
            report.add(Row().text("version", NAMES[way]).num("rows", s[0]).num("cols", s[1]).num("inner", s[2])
                           .put("timed_result_checked", agrees(p, 64) ? "true" : "false").speed(ms, work, "gflops"));
        }
        release(p);
    }
    report.write(argv[2]);
}
