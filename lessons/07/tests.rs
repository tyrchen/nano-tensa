//! One or more tests per blank. A later blank does not need the earlier ones, except the last two tests.
//! No test needs a model file, and none depends on how fast this machine is or what else it is doing.
//! All numbers are small whole ones, so every sum is exact and must be right to the last digit.

use crate::data::Rng;
use crate::gpu::Gpu;
use crate::model::{CONFIG, Model};
use crate::product::{Shape, Way, choose};
use crate::tape::Tape;
use crate::{BLOCKS, ENGINE, my_gpu};

/// Lies in C before the kernel starts, and behind it.
const UNTOUCHED: f32 = -12345.0;

/// Run one kernel by its name and compare every cell with whole numbers. Sizes: batch, rows, cols, inner.
fn check(place: &str, kernel: &str, sizes: [usize; 4], flip: [bool; 2], grid: [usize; 3]) {
    let [batch, rows, cols, inner] = sizes;
    let mut rng = Rng(7);
    let mut whole =
        |count: usize| -> Vec<f32> { (0..count).map(|_| (rng.next_u64() % 9) as f32 - 4.0).collect() };
    let (a, b) = (whole(batch * rows * inner), whole(batch * inner * cols));
    check_numbers(place, kernel, sizes, flip, grid, &a, &b);
}

fn check_numbers(
    place: &str,
    kernel: &str,
    [batch, rows, cols, inner]: [usize; 4],
    [flip_a, flip_b]: [bool; 2],
    grid: [usize; 3],
    a: &[f32],
    b: &[f32],
) {
    let gpu = my_gpu();
    let [ta, tb] = [a, b].map(|x| gpu.tensor(x, [1, 1, x.len()]));
    let c = gpu.tensor(&vec![UNTOUCHED; batch * rows * cols + 64], [1, 1, batch * rows * cols + 64]);
    let [a_row, a_col] = if flip_a { [1, rows] } else { [inner, 1] };
    let [b_row, b_col] = if flip_b { [1, inner] } else { [cols, 1] };
    let params =
        [rows, cols, inner, a_row, a_col, rows * inner, b_row, b_col, inner * cols].map(|n| n as u32);
    gpu.run(kernel, &[&ta, &tb, &c], &params, grid);
    let got = gpu.read(&c);
    for n in 0..batch {
        for row in 0..rows {
            for col in 0..cols {
                let product = |k: usize| {
                    a[n * rows * inner + row * a_row + k * a_col]
                        * b[n * inner * cols + k * b_row + col * b_col]
                };
                let (right, got) = ((0..inner).map(product).sum::<f32>(), got[(n * rows + row) * cols + col]);
                assert_eq!(
                    got, right,
                    "{place}:{rows} 行 {cols} 列,每格加 {inner} 个数,第 {n} 个矩阵的第 {row} 行第 {col} 列不对"
                );
            }
        }
    }
    let behind = &got[batch * rows * cols..];
    assert!(behind.iter().all(|&x| x == UNTOUCHED), "{place}:写到 C 的后面去了");
}

const FLIPS: [[bool; 2]; 4] = [[false, false], [false, true], [true, false], [true, true]];

// ---------- 1: a tile of 4 x 4 cells ----------

/// film/derivation-07.md does this one with a pencil. A is 1 to 16; B only moves its columns by one place.
#[test]
fn blank_1_a_tile_by_hand() {
    let a: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    let mut b = vec![0.0; 16];
    [1, 6, 11, 12].map(|at| b[at] = 1.0);
    check_numbers("第 1 处", "matmul_tiled", [1, 4, 4, 4], [false, false], [1, 1, 1], &a, &b);
}

#[test]
fn blank_1_many_tiles() {
    for flip in FLIPS {
        for [batch, rows, cols, inner] in [[1, 8, 4, 4], [1, 4, 12, 4], [1, 4, 4, 20], [2, 12, 8, 16]] {
            check("第 1 处", "matmul_tiled", [batch, rows, cols, inner], flip, [cols / 4, rows / 4, batch]);
        }
    }
}

// ---------- 2: one row ----------

fn one_row(cols: usize, inner: usize) {
    check("第 2 处", "matmul_one_row", [1, 1, cols, inner], [false, true], [32 * cols, 1, 1]);
}

#[test]
fn blank_2_a_full_round() {
    one_row(1, 128); // 32 threads, one group of four each
    one_row(40, 128);
    one_row(70, 1024);
}

#[test]
fn blank_2_every_length() {
    for inner in [1, 2, 3, 4, 5, 63, 127, 129, 130, 131, 1027] {
        one_row(5, inner);
    }
}

// ---------- 3: the matrix units ----------

/// False if this Mac has no Metal 4. If it has, but your file does not compile, the test fails.
fn units() -> bool {
    let gpu = my_gpu();
    if let Some(why) = &gpu.no_units {
        assert!(Gpu::with_sources(ENGINE, BLOCKS).no_units.is_some(), "第 3 处:blocks.metal 编译不过\n{why}");
        println!("这台 Mac 没有 Metal 4,第 3 处没有测");
        return false;
    }
    true
}

fn blocks([batch, rows, cols, inner]: [usize; 4], flip: [bool; 2]) {
    let name = [["matmul_blocks", "matmul_blocks_b"], ["matmul_blocks_a", "matmul_blocks_ab"]];
    let name = name[usize::from(flip[0])][usize::from(flip[1])];
    // Counted here once more, so that this blank can be tested before blank 4 is written.
    let grid = [32 * cols.div_ceil(32), rows.div_ceil(16), batch];
    check("第 3 处", name, [batch, rows, cols, inner], flip, grid);
}

#[test]
fn blank_3_whole_blocks() {
    if units() {
        blocks([1, 16, 32, 8], [false, false]);
        blocks([1, 48, 64, 24], [false, false]);
        blocks([3, 32, 64, 5], [false, false]);
    }
}

#[test]
fn blank_3_the_edges() {
    if units() {
        for [rows, cols] in [[1, 1], [15, 31], [17, 33], [40, 70]] {
            blocks([2, rows, cols, 21], [false, false]);
        }
    }
}

#[test]
fn blank_3_matrices_on_their_side() {
    if units() {
        for flip in FLIPS {
            blocks([2, 40, 70, 9], flip);
        }
    }
}

// ---------- 4: how many blocks ----------

#[test]
fn blank_4_blocks_cover_every_cell() {
    let count =
        |[batch, rows, cols]: [usize; 3]| Shape { batch, rows, cols, inner: 7, flip_b: true }.blocks();
    for (sizes, right) in [
        ([1, 16, 32], [32, 1, 1]),
        ([1, 48, 64], [64, 3, 1]),
        ([1, 1, 1], [32, 1, 1]),
        ([1, 17, 32], [32, 2, 1]),
        ([1, 16, 33], [64, 1, 1]),
        ([1, 40, 70], [96, 3, 1]),
        ([5, 40, 70], [96, 3, 5]),
        ([1, 128, 151_936], [151_936, 8, 1]),
    ] {
        let [batch, rows, cols] = sizes;
        assert_eq!(count(sizes), right, "第 4 处:{batch} 个矩阵,每个 {rows} 行 {cols} 列,一块 16 × 32 格");
    }
}

// ---------- 5: which kernel ----------

fn best(units: bool, [batch, rows, cols, inner]: [usize; 4], flip_b: bool) -> (&'static str, [usize; 3]) {
    choose(Way::Best, units, Shape { batch, rows, cols, inner, flip_b })
}

#[test]
fn blank_5_one_row() {
    let right = ("matmul_one_row", [32 * 3072, 1, 1]);
    assert_eq!(best(true, [1, 1, 3072, 1024], true), right, "第 5 处:写一个 token,权重侧躺着");
    assert_eq!(best(false, [1, 1, 3072, 1024], true), right, "第 5 处:这个内核用不着矩阵单元");
    let upright = best(true, [1, 1, 1024, 256], false).0;
    assert_eq!(upright, "matmul_blocks", "第 5 处:权重竖着放,就不能一行一行地取");
}

#[test]
fn blank_5_many_rows() {
    let right = ("matmul_blocks", [96, 3, 1]);
    assert_eq!(best(true, [1, 40, 70, 9], true), right, "第 5 处:行很多,用矩阵单元,40 行 70 列是 3 × 3 块");
    let tiled = ("matmul_tiled", [256, 32, 1]);
    assert_eq!(best(false, [1, 128, 1024, 1024], true), tiled, "第 5 处:没有矩阵单元,就用 4 × 4 的块");
    assert_eq!(best(false, [1, 127, 1024, 1024], true).0, "matmul", "第 5 处:127 行切不成 4 行一块");
}

#[test]
fn blank_5_many_small_products() {
    let right = ("matmul", [1025, 1, 16]);
    assert_eq!(best(true, [16, 1, 1025, 128], true), right, "第 5 处:16 个头,每个只有一行,先不动");
    assert_eq!(best(true, [16, 64, 64, 128], true).0, "matmul_blocks", "第 5 处:训练时每个头有很多行");
}

/// The whole small model, with random weights: 21 characters at once, then one alone. The fast kernels may
/// round differently, but only a little.
#[test]
fn blank_5_the_model_says_the_same() {
    let gpu = my_gpu();
    let model = Model::new(&gpu, CONFIG, 1);
    let scores = |way: Way, characters: usize| -> Vec<f32> {
        gpu.way.set(way);
        let ids: Vec<u32> = (0..characters as u32).map(|i| i * 37 % 4096).collect();
        let mut tape = Tape::new(&gpu);
        let out = model.forward(&mut tape, &gpu.ids(&ids), 1, None);
        gpu.read(&tape.value(out))
    };
    for characters in [21, 1] {
        let (right, got) = (scores(Way::Plain, characters), scores(Way::Best, characters));
        let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
        let off = right.iter().zip(&got).fold(0.0f32, |most, (x, y)| most.max((x - y).abs()));
        assert!(
            off <= 1e-4 * largest,
            "第 5 处:整个模型跑 {characters} 个字,分数差了 {off}(最大的分数 {largest})"
        );
    }
}
