//! One or more tests per blank. The tests of blank 2 need blank 3 as well; the last ones need all five.
//! No test needs a model file, and none depends on how fast this machine is or what else it is doing.

use crate::data::Rng;
use crate::gpu::{Gpu, Narrow, Tensor};
use crate::mixed::{Joined, Recipe, Trainer, widen};
use crate::model::{Config, Habits, Model, Parts};
use crate::my_gpu;

fn random(rng: &mut Rng, count: usize, size: f32) -> Vec<f32> {
    (0..count).map(|_| size * rng.normal()).collect()
}

fn far(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// The nearest BF16 number; this GPU makes numbers below 2^-126 0 on the way.
fn bf16(x: f32) -> f32 {
    if x.abs() < f32::MIN_POSITIVE {
        return 0f32.copysign(x);
    }
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000)
}

/// A model whose weights are the given rows of numbers, and nothing else: the optimizer only looks at the weights.
fn weights(gpu: &Gpu, rows: &[Vec<f32>]) -> Model {
    let parts = Parts::Open { key_heads: 1, head_width: 4, wide: 4, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 4, context: 4, dim: 4, heads: 1, layers: 0, parts };
    let mut model = Model::new(gpu, config, 1);
    model.weights = rows.iter().map(|row| gpu.tensor(row, [1, 1, row.len()])).collect();
    model
}

/// Steps on one weight, one for each gradient, given as the tape hands it over: times the scale. The weight and its
/// copy afterwards.
fn steps(gpu: &Gpu, recipe: Recipe, start: &[f32], grads: &[Vec<f32>], rate: f32) -> [Vec<f32>; 2] {
    let model = weights(gpu, &[start.to_vec()]);
    let mut joined = Joined::new(gpu, &model, recipe);
    for grad in grads {
        let scaled: Vec<f32> = grad.iter().map(|g| g * recipe.scale).collect();
        joined.step(gpu, &model, &[gpu.tensor(&scaled, model.weights[0].shape)], rate, 1);
    }
    let copy = joined.copies(&model).first().map(|(_, copy)| gpu.read(&widen(gpu, copy)));
    [gpu.read(&model.weights[0]), copy.unwrap_or_default()]
}

// ---------- 1: the length of all gradients ----------

fn squared_length(gpu: &Gpu, grads: &[Vec<f32>]) -> f32 {
    let model = weights(gpu, grads);
    let mut joined = Joined::new(gpu, &model, Recipe { longest: Some(1.0), ..Recipe::FP32 });
    let tensors: Vec<Tensor> = model.weights.iter().map(|w| gpu.tensor(&gpu.read(w), w.shape)).collect();
    joined.step(gpu, &model, &tensors, 0.0, 1);
    joined.squared_length(gpu)
}

#[test]
fn blank_1_every_number_counts() {
    let gpu = my_gpu();
    let mut rng = Rng(1);
    // Shorter than a SIMD group, one CHUNK, one more than that, several.
    let grads: Vec<Vec<f32>> =
        [5, 31, 65536, 65537, 200_000].iter().map(|&n| random(&mut rng, n, 1.0)).collect();
    let right: f64 = grads.iter().flatten().map(|&x| x as f64 * x as f64).sum();
    let got = squared_length(&gpu, &grads) as f64;
    assert!((got - right).abs() < 1e-5 * right, "第 1 处:长度的平方应该是 {right:.1},不是 {got:.1}");
}

#[test]
fn blank_1_large_sums() {
    let gpu = my_gpu();
    // Every thread adds 256 squares of 16: 65,536, more than the largest FP16 number, 65,504.
    let got = squared_length(&gpu, &[vec![16.0; 70_000]]);
    assert_eq!(got, 17_920_000.0, "第 1 处:七万个 16 的平方和是 17920000,和要用 32 位加");
}

// ---------- 2: take the scale back, cut, or skip ----------

#[test]
fn blank_2_the_scale_goes_before_the_cut() {
    let gpu = my_gpu();
    let start = [0.5, -0.25, 1.0, 2.0];
    // Of lengths 0.2, 3, 0.5 and 8: some longer than the cut at 1, some shorter.
    let grads: Vec<Vec<f32>> =
        [0.2f32, 3.0, 0.5, 8.0].iter().map(|l| vec![0.6 * l, -0.8 * l, 0.0, 0.0]).collect();
    let cut = |recipe: Recipe| Recipe { longest: Some(1.0), ..recipe };
    let [right, _] = steps(&gpu, cut(Recipe::FP32), &start, &grads, 0.1);
    let [uncut, _] = steps(&gpu, Recipe::FP32, &start, &grads, 0.1);
    let [got, _] = steps(&gpu, cut(Recipe::fp16(1024.0)), &start, &grads, 0.1);
    assert!(far(&right, &uncut) > 1e-3, "第 2 处:截到 1 以后,权重应该走得不一样");
    assert!(far(&got, &right) < 1e-6, "第 2 处:放大 1024 倍的梯度,先除掉 1024 再看长不长");
}

#[test]
fn blank_2_a_step_that_ran_over_is_skipped() {
    let gpu = my_gpu();
    let start = [0.5f32, -0.25, 1.0, 2.0];
    let [got, _] = steps(&gpu, Recipe::fp16(1e10), &start, &[vec![1e30, 1.0, 0.0, 0.0]], 0.1);
    assert_eq!(got, start, "第 2 处:梯度溢出成无穷大,这一步一个权重也不能动");
    let [moved, _] = steps(&gpu, Recipe::fp16(1024.0), &start, &[vec![0.3, -0.4, 0.0, 0.0]], 0.1);
    assert_ne!(moved, start, "第 2 处:平常的一步要照样走");
}

// ---------- 3: the update ----------

/// AdamW on the CPU: betas 0.9 and 0.99, decay 0.1, as train.rs.
fn adamw(start: &[f32], grads: &[Vec<f32>], rate: f32) -> Vec<f32> {
    let (mut w, mut m, mut s) = (start.to_vec(), vec![0.0f32; start.len()], vec![0.0f32; start.len()]);
    for (t, grad) in grads.iter().enumerate() {
        let (fix1, fix2) =
            (1.0 / (1.0 - 0.9f32.powi(t as i32 + 1)), 1.0 / (1.0 - 0.99f32.powi(t as i32 + 1)));
        for i in 0..w.len() {
            m[i] = 0.9 * m[i] + 0.1 * grad[i];
            s[i] = 0.99 * s[i] + 0.01 * grad[i] * grad[i];
            w[i] -= rate * ((m[i] * fix1) / ((s[i] * fix2).sqrt() + 1e-8) + 0.1 * w[i]);
        }
    }
    w
}

#[test]
fn blank_3_as_adamw() {
    let gpu = my_gpu();
    let mut rng = Rng(3);
    let start = random(&mut rng, 1000, 1.0);
    let grads: Vec<Vec<f32>> = (0..3).map(|_| random(&mut rng, 1000, 0.1)).collect();
    let [got, _] = steps(&gpu, Recipe::FP32, &start, &grads, 1e-2);
    let right = adamw(&start, &grads, 1e-2);
    assert!(far(&got, &right) < 1e-5, "第 3 处:三步以后和 AdamW 差了 {}", far(&got, &right));
}

#[test]
fn blank_3_weights_stay_32_bits() {
    let gpu = my_gpu();
    // A step of 1e-4 is less than half the gap between BF16 numbers near 1.
    let (start, grads) = ([1.0f32, 0.75, -1.5, 2.0], vec![vec![1.0f32, 1.0, -1.0, 1.0]; 100]);
    let [right, _] = steps(&gpu, Recipe::FP32, &start, &grads, 1e-4);
    let [got, _] = steps(&gpu, Recipe::BF16, &start, &grads, 1e-4);
    assert!((start[0] - right[0]).abs() > 0.005, "第 3 处:一百步,每步 1e-4,权重应该走动");
    assert!(far(&got, &right) < 1e-6, "第 3 处:权重要按 32 位存,只有副本是 16 位");
}

#[test]
fn blank_3_the_copy_is_the_new_weight_rounded() {
    let gpu = my_gpu();
    let mut rng = Rng(4);
    let start = random(&mut rng, 1000, 1.0);
    let grads: Vec<Vec<f32>> = (0..2).map(|_| random(&mut rng, 1000, 1.0)).collect();
    let [w, copy] = steps(&gpu, Recipe::BF16, &start, &grads, 0.05);
    assert!(far(&w, &start) > 0.05, "第 3 处:两步,学习率 0.05,权重应该走动");
    let stale = w.iter().zip(&copy).filter(|(w, c)| bf16(**w).to_bits() != c.to_bits()).count();
    assert_eq!(stale, 0, "第 3 处:副本应该是更新以后的权重,舍入到最近的 BF16");
}

// ---------- 4: the scaled gradient ----------

fn small(gpu: &Gpu, vocab: usize, layers: usize) -> Model {
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    Model::new(gpu, Config { vocab, context: 64, dim: 32, heads: 4, layers, parts }, 1)
}

fn text(gpu: &Gpu, vocab: usize, count: usize) -> [Tensor; 2] {
    let mut rng = Rng(5);
    let mut ids = || (0..count).map(|_| (rng.next_u64() % vocab as u64) as u32).collect::<Vec<u32>>();
    [gpu.ids(&ids()), gpu.ids(&ids())]
}

/// The gradients with a recipe, divided by its scale.
fn gradients(gpu: &Gpu, model: &Model, recipe: Recipe, [tokens, targets]: &[Tensor; 2]) -> Vec<Vec<f32>> {
    let trainer = Trainer::new(gpu, model, recipe);
    let (grads, _) = trainer.gradients(tokens, targets, 1);
    grads.iter().map(|g| gpu.read(g).iter().map(|x| x / recipe.scale).collect()).collect()
}

#[test]
fn blank_4_scaled_gradients() {
    let gpu = my_gpu();
    let model = small(&gpu, 50, 2);
    let lesson = text(&gpu, 50, 24);
    let right = gradients(&gpu, &model, Recipe::FP32, &lesson);
    let got = gradients(&gpu, &model, Recipe::fp16(1024.0), &lesson);
    for (r, g) in right.iter().zip(&got) {
        let difference: f32 = r.iter().zip(g).map(|(r, g)| (r - g) * (r - g)).sum();
        let length: f32 = r.iter().map(|r| r * r).sum();
        assert!(difference.sqrt() <= 0.01 * length.sqrt(), "第 4 处:梯度要先放大 1024 倍再往回走");
    }
}

#[test]
fn blank_4_no_gradient_vanishes() {
    let gpu = my_gpu();
    // The vocabulary of Qwen3: most probabilities, and their gradients, are far below what FP16 can hold.
    let model = small(&gpu, 151_936, 1);
    let lesson = text(&gpu, 151_936, 16);
    let right = gradients(&gpu, &model, Recipe::FP32, &lesson);
    let got = gradients(&gpu, &model, Recipe::fp16(1024.0), &lesson);
    let pairs = right.iter().flatten().zip(got.iter().flatten());
    let alive: Vec<(&f32, &f32)> = pairs.filter(|(r, _)| **r != 0.0).collect();
    let gone = alive.iter().filter(|(_, g)| **g == 0.0).count();
    assert!(gone * 1000 <= alive.len(), "第 4 处:{} 个梯度里 {gone} 个变成了 0", alive.len());
}

// ---------- 5: gathered gradients ----------

/// Three steps on two texts of 16 tokens: in one batch, or as two pieces. The weights afterwards.
fn trained(gpu: &Gpu, gathered: bool) -> Vec<f32> {
    let model = small(gpu, 50, 2);
    let mut trainer = Trainer::new(gpu, &model, Recipe::BF16);
    trainer.records = false;
    let both = text(gpu, 50, 32);
    let half = |t: &Tensor, n: usize| gpu.ids(&gpu.look::<u32>(t)[n * 16..(n + 1) * 16]);
    let pieces: Vec<[Tensor; 2]> = (0..2).map(|n| [half(&both[0], n), half(&both[1], n)]).collect();
    for _ in 0..3 {
        let losses = if gathered {
            trainer.step(&pieces, 1, 1e-3, 32)
        } else {
            trainer.step(&[both.clone()], 2, 1e-3, 32)
        };
        assert_eq!(losses.len(), if gathered { 2 } else { 1 }, "第 5 处:每一段返回自己的损失");
    }
    model.weights.iter().flat_map(|w| gpu.read(w)).collect()
}

#[test]
fn blank_5_gathered_is_one_batch() {
    let gpu = my_gpu();
    let apart = far(&trained(&gpu, true), &trained(&gpu, false));
    assert!(apart < 1e-5, "第 5 处:分两段攒起来的梯度,应该和一批里的一样(差了 {apart})");
}

// ---------- all five ----------

#[test]
fn all_recorded_and_played() {
    let gpu = my_gpu();
    let lesson = text(&gpu, 50, 32);
    let run = |records: bool| {
        let model = small(&gpu, 50, 2);
        let mut trainer = Trainer::new(&gpu, &model, Recipe { longest: Some(1.0), ..Recipe::fp16(1024.0) });
        trainer.records = records;
        let losses: Vec<f32> =
            (0..3).flat_map(|_| gpu.read(&trainer.step(&[lesson.clone()], 2, 1e-2, 32)[0])).collect();
        (losses, model.weights.iter().flat_map(|w| gpu.read(w)).collect::<Vec<f32>>())
    };
    let (walked, played) = (run(false), run(true));
    assert_eq!(walked.0, played.0, "五处都写好以后,录下来再放,损失应该一模一样");
    assert_eq!(walked.1, played.1, "五处都写好以后,录下来再放,权重应该一模一样");
}
