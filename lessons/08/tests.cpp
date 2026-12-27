// The tests of lesson 8. They run on the CPU, on the stand-in for a card in stand_in.h.
// All numbers are small whole ones, so every sum is exact and must be right to the last digit.
#include <product.h> // in < >, so that run.py decides whose file it is: yours or the answer

#include <cstring>
#include <map>

using card::stop;
typedef std::function<int(int, int)> Numbers;

unsigned state = 7;
int random_number(int, int) { return int((state = state * 1664525u + 1013904223u) >> 16) % 9 - 4; }

// A matrix in the memory of the card, with something that is not a number in front of it and behind it.
struct Matrix {
    static constexpr int GUARD = 4096;
    int rows, cols, line, below;
    std::vector<uint4> memory;
    Matrix(int rows, int cols, const Numbers& x) : rows(rows), cols(cols), line((cols + 255) / 256 * 256), below((rows + 255) / 256 * 256) {
        memory.resize((size_t(line) * below + 2 * GUARD) / 8);
        std::fill((half*)memory.data(), (half*)(memory.data() + memory.size()), card::NOTHING);
        for (int i = 0; i < below; i++) for (int j = 0; j < line; j++)
            at(i, j) = __float2half(i < rows && j < cols ? x(i, j) : 0);
    }
    half* data() { return (half*)memory.data() + GUARD; }
    half& at(int i, int j) { return data()[size_t(i) * line + j]; }
};

// Run a kernel twice, in both orders, and compare every cell with the plain loop.
void check(const std::string& blank, int rows, int cols, int inner, const std::function<void(Product)>& run,
           const Numbers& of_a = random_number, const Numbers& of_b = random_number) {
    Matrix a(rows, inner, of_a), b(inner, cols, of_b);
    for (bool backwards : {false, true}) {
        Matrix c(rows, cols, [](int, int) { return 0; });
        std::fill(c.data(), c.data() + size_t(c.line) * c.below, card::NOTHING);
        card::backwards = backwards, card::queue = 0, card::loads.clear();
        run({a.data(), b.data(), c.data(), rows, cols, inner, a.line, b.line});
        for (int i = 0; i < rows; i++) for (int j = 0; j < cols; j++) {
            float sum = 0, got = __half2float(c.at(i, j));
            for (int k = 0; k < inner; k++) sum += __half2float(a.at(i, k)) * __half2float(b.at(k, j));
            if (got == sum) continue;
            printf("%s:%d 行 %d 列,每格加 %d 个乘积。第 %d 行第 %d 列应该是 %g,算出来是 %g\n", blank.c_str(), rows, cols,
                   inner, i, j, sum, got);
            exit(1);
        }
        for (int g = 0; g < Matrix::GUARD; g++)
            if (c.data()[-1 - g].bits != card::NOTHING.bits || c.data()[size_t(c.line) * c.below + g].bits != card::NOTHING.bits)
                stop(blank + ":写到 C 的外面去了");
    }
}
std::function<void(Product)> with(Way way) { return [=](Product p) { multiply(way, p); }; }

void need(bool right, const std::string& why) {
    if (right) return;
    printf("%s\n", why.c_str());
    exit(1);
}

// ---------- 1: a tile in shared memory ----------

// film/derivation-08.md does this one with a pencil: B only moves the columns of A by one place.
void blank_1_one_tile_by_hand() {
    check("第 1 处", 32, 32, 32, with(TILED), [](int i, int k) { return i * 32 + k; }, [](int k, int j) { return j == (k + 1) % 32; });
}

void blank_1_many_tiles() {
    check("第 1 处", 64, 96, 64, with(TILED));
    check("第 1 处", 40, 70, 50, with(TILED));
}

// ---------- 2: the way from row to row in shared memory ----------

void blank_2_eight_rows_eight_places() {
    for (auto [line, width, name] : {std::tuple(LINE_A, DEPTH, "LINE_A"), std::tuple(LINE_B, COLS, "LINE_B")}) {
        need(line >= width, std::string("第 2 处:") + name + " 放不下一行");
        need(line % 8 == 0, std::string("第 2 处:") + name + " 要是 8 的倍数,ldmatrix 的地址才是 16 的倍数");
        int begin[32] = {}, most = 0;
        for (int row = 0; row < 8; row++) most = std::max(most, ++begin[row * line / 2 % 32]);
        need(most == 1, std::string("第 2 处:用 ") + name + ",有 " + std::to_string(most) + " 行从同一组开始,只能排队");
    }
    need(2 * TILE * sizeof(half) <= 64 * 1024, "第 2 处:两块放不进 64 KB 共享内存");
}

void blank_2_every_number_has_a_place() {
    for (int buffer : {0, 1}) for (int i = 0; i < MOVES; i++) {
        int in_b = i - OF_A;
        int right = buffer * TILE + (i < OF_A ? i / 4 * LINE_A + i % 4 * 8 : ROWS * LINE_A + in_b / 32 * LINE_B + in_b % 32 * 8);
        long got = (half*)place(buffer, i) - near;
        need(got == right, "第 2 处:缓冲 " + std::to_string(buffer) + " 的第 " + std::to_string(i) + " 份应该放在第 " +
                               std::to_string(right) + " 个数,你放在第 " + std::to_string(got) + " 个");
    }
}

// ---------- 3: the Tensor Cores ----------

// The tile is put in its place without far and place, so this blank can be tested before the second half of blank 2.
void only_multiply(Product p) {
    if (threadIdx.x == 0) {
        for (int i = 0; i < ROWS; i++) for (int k = 0; k < DEPTH; k++) near[i * LINE_A + k] = p.a[i * p.line_a + k];
        for (int k = 0; k < DEPTH; k++) for (int j = 0; j < COLS; j++) near[ROWS * LINE_A + k * LINE_B + j] = p.b[k * p.line_b + j];
    }
    __syncthreads();
    Sums sums = {};
    multiply_tile(sums, near);
    write_out(sums, p);
}
void one_block(Product p) { launch(dim3(1), dim3(THREADS), TILE * sizeof(half), only_multiply, p); }

void blank_3_rows_of_b_come_back() {
    check("第 3 处", ROWS, COLS, DEPTH, one_block, [](int i, int k) { return i % DEPTH == k; }, [](int k, int j) { return k * 64 + j % 64; });
}

void blank_3_one_tile() { check("第 3 处", ROWS, COLS, DEPTH, one_block); }

void blank_3_the_whole_kernel() {
    check("第 3 处", 128, 256, 96, with(TENSOR));
    check("第 3 处", 150, 270, 40, with(TENSOR));
}

void blank_3_nobody_queues() {
    check("第 3 处", ROWS, COLS, DEPTH, one_block);
    need(card::queue == 1, "第 3 处:ldmatrix 取一个 8 x 8,有 " + std::to_string(card::queue) + " 行从同一组开始,只能排队");
}

// ---------- 4: two buffers ----------

void blank_4_right_numbers() {
    for (int inner : {32, 64, 96, 150}) check("第 4 处", 128, 256, inner, with(PIPELINE));
    check("第 4 处", 200, 300, 70, with(PIPELINE));
}

void blank_4_the_next_tile_leaves_first() {
    const int tiles = 4, products = DEPTH / 8 * (WARP / 16) * (WARP / 8); // small products of a warp for one tile
    const char* a = nullptr;
    check("第 4 处", ROWS, COLS, tiles * DEPTH, [&](Product p) { a = (const char*)p.a; multiply(PIPELINE, p); });
    int seen = 0;
    for (auto load : card::loads) {
        long at = (load.from - a) / long(sizeof(half));
        if (at < 0 || at >= ROWS * 256) continue; // a piece of B
        int tile = at % 256 / DEPTH, multiplied = load.small_products / products;
        seen++;
        need(multiplied == std::max(0, tile - 1), "第 4 处:第 " + std::to_string(tile) + " 块出发的时候,已经乘完了 " +
             std::to_string(multiplied) + " 块。应该在乘前一块之前就出发");
    }
    need(seen == tiles * OF_A, "第 4 处:A 应该搬 " + std::to_string(tiles * OF_A) + " 份,搬了 " + std::to_string(seen) + " 份");
}

// ---------- 5: which one ----------

void blank_5_the_choice() {
    const char* names[] = {"PLAIN", "TILED", "TENSOR", "PIPELINE"};
    for (auto [rows, cols, inner, way] : {
             std::tuple(64, 64, 64, TILED), std::tuple(192, 192, 192, TILED), std::tuple(128, 128, 8192, TILED),
             std::tuple(256, 256, 256, PIPELINE), std::tuple(1024, 64, 1024, PIPELINE), std::tuple(4096, 4096, 4096, PIPELINE),
         }) {
        Way got = choose(rows, cols, inner);
        need(got == way, "第 5 处:" + std::to_string(rows) + " 行 " + std::to_string(cols) + " 列,每格加 " + std::to_string(inner) +
                             " 个乘积,应该选 " + names[way] + ",你选了 " + names[got]);
    }
}

void blank_5_all_together() {
    for (auto [rows, cols, inner] : {std::tuple(20, 30, 40), std::tuple(100, 300, 70), std::tuple(260, 200, 33)})
        check("第 5 处", rows, cols, inner, [=](Product p) { multiply(choose(p.rows, p.cols, p.inner), p); });
}

#define TEST(name) {#name, name}
int main(int argc, char** argv) {
    std::vector<std::pair<std::string, void (*)()>> tests = {
        TEST(blank_1_one_tile_by_hand), TEST(blank_1_many_tiles),
        TEST(blank_2_eight_rows_eight_places), TEST(blank_2_every_number_has_a_place),
        TEST(blank_3_rows_of_b_come_back), TEST(blank_3_one_tile), TEST(blank_3_the_whole_kernel), TEST(blank_3_nobody_queues),
        TEST(blank_4_right_numbers), TEST(blank_4_the_next_tile_leaves_first),
        TEST(blank_5_the_choice), TEST(blank_5_all_together),
    };
    for (auto& [name, run] : tests) {
        if (argc < 2) printf("%s\n", name.c_str());
        else if (name == argv[1]) { run(); return 0; }
    }
    return argc < 2 ? 0 : 2;
}
