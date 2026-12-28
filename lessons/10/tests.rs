//! One or more tests per blank, and none needs an earlier blank, except the last test: that one needs all of them.
//! No test needs a model file, and none depends on how fast this machine is or what else it is doing.

use crate::attention::{Attention, FEW, Place, SHORT, Way, append, backward, choose, forward};
use crate::data::Rng;
use crate::gpu::{Gpu, Tensor};
use crate::model::{Config, Habits, Model, Parts};
use crate::tape::Tape;
use crate::{ENGINE, gpu_with, my_gpu};

/// q, k, v and the gradient that comes back, for a few heads that ask the same keys.
struct Case {
    /// Heads, rows of a head, characters before them, numbers in a key.
    sizes: [usize; 4],
    inputs: [Vec<f32>; 4],
}

/// The definition in 64 bits, with the table: the mixed values, the largest score and the sum of every row, and the
/// gradients of q, k and v.
struct Right {
    y: Vec<f64>,
    kept: Vec<f64>,
    gradients: [Vec<f64>; 3],
}

impl Case {
    fn random(sizes: [usize; 4]) -> Case {
        let [heads, chars, start, width] = sizes;
        let mut rng = Rng(10);
        let inputs = [heads * chars, start + chars, start + chars, heads * chars]
            .map(|rows| (0..rows * width).map(|_| rng.normal()).collect());
        Case { sizes, inputs }
    }

    /// One question, and keys that give exactly these scores. Value number j says 1 at place j % 8, and j everywhere
    /// else, so that it can be told who was forgotten.
    fn with_scores(scores: &[f32]) -> Case {
        let width = 8;
        let k = scores.iter().flat_map(|s| [s / (width as f32).sqrt(); 8]).collect();
        let v = (0..scores.len() * width)
            .map(|i| if i / width % width == i % width { 1.0 } else { (i / width) as f32 });
        Case {
            sizes: [1, 1, scores.len() - 1, width],
            inputs: [vec![1.0; width], k, v.collect(), vec![1.0; width]],
        }
    }

    fn place(&self) -> Place {
        Place { start: self.sizes[2], chars: self.sizes[1] }
    }

    fn on(&self, gpu: &Gpu) -> [Tensor; 4] {
        let width = self.sizes[3];
        self.inputs.each_ref().map(|x| gpu.tensor(x, [1, x.len() / width, width]))
    }

    fn right(&self) -> Right {
        let [heads, chars, start, width] = self.sizes;
        let [q, k, v, dy] = self.inputs.each_ref().map(|x| x.iter().map(|&x| x as f64).collect::<Vec<f64>>());
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let add =
            |to: &mut [f64], times: f64, x: &[f64]| to.iter_mut().zip(x).for_each(|(y, x)| *y += times * x);
        let scale = (width as f64).powf(-0.5);
        let (mut y, mut kept) = (vec![0.0; q.len()], vec![]);
        let mut gradients = [&q, &k, &v].map(|x| vec![0.0; x.len()]);
        for row in 0..heads * chars {
            let mine = row * width..(row + 1) * width;
            let key = |j: usize| j * width..(j + 1) * width;
            let scores: Vec<f64> =
                (0..start + row % chars + 1).map(|j| dot(&q[mine.clone()], &k[key(j)]) * scale).collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
            kept.extend([top, sum]);
            let shares: Vec<f64> = scores.iter().map(|s| (s - top).exp() / sum).collect();
            shares.iter().enumerate().for_each(|(j, share)| add(&mut y[mine.clone()], *share, &v[key(j)]));
            let middle = dot(&dy[mine.clone()], &y[mine.clone()]);
            for (j, share) in shares.iter().enumerate() {
                let pull = share * (dot(&dy[mine.clone()], &v[key(j)]) - middle) * scale;
                add(&mut gradients[0][mine.clone()], pull, &k[key(j)]);
                add(&mut gradients[1][key(j)], pull, &q[mine.clone()]);
                add(&mut gradients[2][key(j)], *share, &dy[mine.clone()]);
            }
        }
        Right { y, kept, gradients }
    }
}

fn close(what: &str, got: &[f32], right: &[f64]) {
    assert_eq!(got.len(), right.len());
    let largest = right.iter().fold(1.0f64, |most, x| most.max(x.abs()));
    for (i, (got, right)) in got.iter().zip(right).enumerate() {
        assert!(
            (*got as f64 - right).abs() <= 2e-5 * largest,
            "{what}:第 {i} 个数是 {got},应该是 {right:.6}"
        );
    }
}

/// One row at a time, with attend_row.
fn check_rows(what: &str, case: &Case) {
    let gpu = my_gpu();
    let [q, k, v, _] = case.on(&gpu);
    let ([y, kept], right) = (forward(&gpu, Way::Row, [&q, &k, &v], case.place()), case.right());
    close(what, &gpu.read(&y), &right.y);
    close(&format!("{what},留给倒着算的两个数"), &gpu.read(&kept), &right.kept);
}

// ---------- 1: the running softmax ----------

/// A SIMD group looks at every 16th key. The others here score so low that they count for nothing, so the pieces of
/// the other groups do not matter yet.
fn alone(scores: &[f32]) -> Vec<f32> {
    let mut all = vec![-1000.0; (scores.len() - 1) * 16 + 1];
    scores.iter().enumerate().for_each(|(i, score)| all[i * 16] = *score);
    all
}

/// The first one is in film/derivation-10.md: ln 1, ln 2, ln 5.
#[test]
fn blank_1_a_larger_score_turns_up() {
    for scores in [&[0.0, 0.6931472, 1.609438][..], &[-3.0, 0.5, 0.25, 4.0, 4.0, 6.0]] {
        check_rows("第 1 处(上)", &Case::with_scores(&alone(scores)));
    }
}

#[test]
fn blank_1_the_largest_comes_first() {
    for scores in [&[2.0, 1.0, 0.0][..], &[1.0], &[200.0, 199.0, 198.0, 199.5]] {
        check_rows("第 1 处(上)", &Case::with_scores(&alone(scores)));
    }
}

#[test]
fn blank_1_the_groups_together() {
    let rising: Vec<f32> = (0..40).map(|i| i as f32 * 0.3).collect();
    let falling: Vec<f32> = rising.iter().rev().copied().collect();
    let one_high: Vec<f32> = (0..40).map(|i| if i == 21 { 30.0 } else { 0.0 }).collect();
    for scores in [rising, falling, one_high, vec![1.0; 40]] {
        check_rows("第 1 处(下)", &Case::with_scores(&scores));
    }
    check_rows("第 1 处(下)", &Case::random([2, 1, 99, 128]));
}

// ---------- 2: the cache ----------

const COLS: usize = 8;
const STACKS: usize = 3;

fn number(stack: usize, row: usize, col: usize) -> f32 {
    (stack * 10_000 + row * 10 + col) as f32
}

fn rows(gpu: &Gpu, from: usize, count: usize) -> Tensor {
    let at = |i: usize| number(i / COLS / count, from + i / COLS % count, i % COLS);
    gpu.tensor(&(0..STACKS * count * COLS).map(at).collect::<Vec<f32>>(), [STACKS, count, COLS])
}

/// Every row of the cache, read the way attention reads it.
fn check_cache(gpu: &Gpu, cache: &Tensor, count: usize) {
    assert_eq!(cache.shape, [STACKS, count, COLS], "第 2 处:接好以后应该有 {count} 行");
    let eye: Vec<f32> = (0..STACKS * COLS * COLS).map(|i| f32::from(i / COLS % COLS == i % COLS)).collect();
    let seen = gpu.read(&gpu.matmul(&gpu.tensor(&eye, [STACKS, COLS, COLS]), false, cache, true));
    for (i, &got) in seen.iter().enumerate() {
        let (stack, col, row) = (i / count / COLS, i / count % COLS, i % count);
        assert_eq!(got, number(stack, row, col), "第 2 处:第 {stack} 份的第 {row} 行,共 {count} 行");
    }
}

#[test]
fn blank_2_the_old_rows_stay_where_they_are() {
    let gpu = my_gpu();
    let mut cache = append(&gpu, &rows(&gpu, 0, 5), &rows(&gpu, 5, 1));
    check_cache(&gpu, &cache, 6);
    let room = cache.stride();
    assert!(room > 6 * COLS, "第 2 处:搬了家,却没有给后面的字留地方");
    let mut old = cache.clone();
    for count in 6..room / COLS {
        cache = append(&gpu, &cache, &rows(&gpu, count, 1));
        assert_eq!(cache.stride(), room, "第 2 处:第 {count} 行还有地方,不该搬家");
    }
    check_cache(&gpu, &cache, room / COLS);
    // The same memory: whoever still holds the first cache finds the new rows behind it.
    old.shape[1] = room / COLS;
    check_cache(&gpu, &old, room / COLS);
}

#[test]
fn blank_2_moving_when_it_is_full() {
    let gpu = my_gpu();
    let mut cache = rows(&gpu, 0, 5);
    for piece in [251, 1, 300, 2] {
        let count = cache.shape[1];
        cache = append(&gpu, &cache, &rows(&gpu, count, piece));
        check_cache(&gpu, &cache, count + piece);
    }
}

// ---------- 3: the mask ----------

/// False if this Mac has no Metal 4. If it has, but your file does not compile, the test fails.
fn units(gpu: &Gpu, place: &str) -> bool {
    if let Some(why) = &gpu.no_units {
        assert!(gpu_with(ENGINE).no_units.is_some(), "{place}:attention_blocks.metal 编译不过\n{why}");
        println!("这台 Mac 没有能用的矩阵单元,{place}没有测");
    }
    gpu.no_units.is_none()
}

fn check_blocks(sizes: [usize; 4]) {
    let gpu = my_gpu();
    if !units(&gpu, "第 3 处") {
        return;
    }
    let case = Case::random(sizes);
    let [q, k, v, _] = case.on(&gpu);
    let ([y, kept], right) = (forward(&gpu, Way::Blocks, [&q, &k, &v], case.place()), case.right());
    let [heads, chars, start, _] = sizes;
    let what = format!("第 3 处:{heads} 个头,前面 {start} 个字,这次 {chars} 个");
    close(&what, &gpu.read(&y), &right.y);
    close(&format!("{what},留给倒着算的两个数"), &gpu.read(&kept), &right.kept);
}

#[test]
fn blank_3_nobody_sees_the_future() {
    for sizes in [[1, 3, 0, 8], [1, 16, 0, 128], [2, 70, 0, 128]] {
        check_blocks(sizes);
    }
}

#[test]
fn blank_3_after_a_cache() {
    for sizes in [[1, 5, 9, 8], [2, 20, 70, 128]] {
        check_blocks(sizes);
    }
}

// ---------- 4: the way back ----------

/// What the way forward leaves behind is taken from the definition, so this blank does not need the third.
fn check_back(case: &Case, which: &[usize]) {
    let gpu = my_gpu();
    if !units(&gpu, "第 4 处") {
        return;
    }
    let ([q, k, v, dy], right) = (case.on(&gpu), case.right());
    let narrow = |x: &[f64]| x.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    let y = gpu.tensor(&narrow(&right.y), q.shape);
    let kept = gpu.tensor(&narrow(&right.kept), [1, q.shape[1], 2]);
    let got = backward(&gpu, [&q, &k, &v], [&y, &kept], &dy, case.place());
    for &i in which {
        let name = ["第 4 处(上):q 的梯度", "第 4 处(下):k 的梯度", "第 4 处(下):v 的梯度"][i];
        close(
            &format!("{name},{} 个头,{} 个字", case.sizes[0], case.sizes[1]),
            &gpu.read(&got[i]),
            &right.gradients[i],
        );
    }
}

/// film/derivation-10.md does this one with a pencil: two characters, one number each, the other three are 0.
#[test]
fn blank_4_two_characters_by_hand() {
    let one = |x: f32| [x, 0.0, 0.0, 0.0];
    let two = |a: f32, b: f32| [one(a), one(b)].concat();
    let case = Case {
        sizes: [1, 2, 0, 4],
        inputs: [two(2.0, 2.0), two(0.0, 3f32.ln()), two(4.0, 8.0), two(1.0, 1.0)],
    };
    let by_hand = [[0.0, 0.375 * 3f64.ln()], [-0.75, 0.75], [1.25, 0.75]];
    for (gradient, by_hand) in case.right().gradients.iter().zip(by_hand) {
        assert!((gradient[0] - by_hand[0]).abs() < 1e-6 && (gradient[4] - by_hand[1]).abs() < 1e-6);
    }
    check_back(&case, &[0, 1, 2]);
}

#[test]
fn blank_4_back_to_the_questions() {
    for sizes in [[1, 16, 0, 128], [2, 70, 0, 128]] {
        check_back(&Case::random(sizes), &[0]);
    }
}

#[test]
fn blank_4_back_to_keys_and_values() {
    for sizes in [[1, 16, 0, 128], [2, 70, 0, 128], [3, 17, 0, 12]] {
        check_back(&Case::random(sizes), &[1, 2]);
    }
}

// ---------- 5: which way ----------

#[test]
fn blank_5_the_shape_decides() {
    let best = |units, shape| choose(Attention::Best, units, shape);
    for (units, shape, right, why) in [
        (true, [1, 1025, 128], Way::Row, "写一个字"),
        (false, [1, 1025, 128], Way::Row, "写一个字不需要矩阵单元"),
        (true, [1, 1, 128], Way::Row, "写第一个字"),
        (true, [FEW, 90, 64], Way::Row, "只有几行"),
        (true, [FEW + 1, 90, 64], Way::Blocks, "读一段话,前面已经有缓存"),
        (true, [SHORT, SHORT, 128], Way::Table, "文章很短"),
        (true, [SHORT + 1, SHORT + 1, 128], Way::Blocks, "文章不短了"),
        (false, [2048, 2048, 128], Way::Table, "没有矩阵单元"),
        (true, [1, 9, 256], Way::Table, "一个 key 有 256 个数,内核只会 128 个"),
        (true, [1, 9, 30], Way::Table, "30 个数不能四个四个地拿"),
    ] {
        assert_eq!(best(units, shape), right, "第 5 处:{why},[行数, key 数, 宽度] 是 {shape:?}");
    }
    assert_eq!(choose(Attention::Table, true, [1, 1025, 128]), Way::Table, "第 5 处:点名要写表");
    assert_eq!(choose(Attention::Stream, true, [64, 64, 64]), Way::Blocks, "第 5 处:点名不写表,再短也不写");
}

/// A small model with random weights, once with the table and once without: the same scores, the same gradients, and
/// character by character the same again.
#[test]
fn a_whole_model_says_the_same() {
    let gpu = my_gpu();
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 50, context: 64, dim: 32, heads: 4, layers: 2, parts };
    let model = Model::new(&gpu, config, 1);
    let ids: Vec<u32> = (0..40).map(|i| i * 7 % 50).collect();
    let train = |how: Attention| {
        gpu.attention.set(how);
        let mut tape = Tape::new(&gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&ids), 1, None);
        let seed = gpu.tensor(&(0..40 * 50).map(|i| (i % 7) as f32 - 3.0).collect::<Vec<f32>>(), [1, 40, 50]);
        tape.backward(scores, seed);
        let mut all = vec![gpu.read(&tape.value(scores))];
        all.extend(
            tape.nodes
                .iter()
                .filter(|node| node.name == "weight")
                .map(|node| gpu.read(node.grad.as_ref().unwrap())),
        );
        all
    };
    let (table, stream) = (train(Attention::Table), train(Attention::Stream));
    let compare = |what: &str, got: &[f32], right: &[f32]| {
        let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
        let far = got.iter().zip(right).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(far <= 1e-3 * largest, "{what},写表和不写表差了 {far},最大的数是 {largest}");
    };
    compare("第 3 处:分数", &stream[0], &table[0]);
    for (i, (got, right)) in stream.iter().zip(&table).enumerate().skip(1) {
        compare(&format!("第 4 处:第 {i} 份权重的梯度"), got, right);
    }
    let mut cache = vec![None; config.layers];
    for (i, id) in ids.iter().enumerate() {
        let mut tape = Tape::new(&gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&[*id]), 1, Some(&mut cache));
        let right = &table[0][i * config.vocab..(i + 1) * config.vocab];
        compare(&format!("第 1、2 处:一个字一个字地写,第 {i} 个"), &gpu.read(&tape.value(scores)), right);
    }
}
