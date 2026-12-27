//! One group of tests per blank. A later blank needs the earlier ones, so go in order.

use crate::data::Rng;
use crate::gpu::{Gpu, Tensor};
use crate::model::{CONFIG, Model};
use crate::my_gpu;
use crate::tape::{Tape, Var};
use crate::train::{AdamW, train};
use std::fs;

fn close(what: &str, got: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(got.len(), expected.len(), "{what}:个数不对");
    for (i, (x, y)) in got.iter().zip(expected).enumerate() {
        assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "{what}:第 {i} 个数是 {x},应该是 {y}");
    }
}

fn grad(tape: &Tape, x: Var) -> Vec<f32> {
    let grad = tape.nodes[x].grad.as_ref().expect("这个值没有收到梯度");
    assert_eq!(grad.shape, tape.nodes[x].value.shape, "梯度的形状应该和值一样");
    tape.gpu.read(grad)
}

// ---------- 1: the tape ----------

#[test]
fn blank_1_a_value_used_three_times_gets_three_gradients() {
    let gpu = my_gpu();
    let mut tape = Tape::new(&gpu);
    let x = tape.input("x", &gpu.tensor(&[1.0, 2.0], [1, 1, 2]));
    let once = tape.input("once", &gpu.tensor(&[5.0, 6.0], [1, 1, 2]));
    let y = tape.add(x, x);
    let y = tape.add(y, x);
    let y = tape.add(y, once);
    tape.backward(y, gpu.tensor(&[10.0, -1.0], [1, 1, 2]));
    close("只用一次的值", &grad(&tape, once), &[10.0, -1.0], 0.0);
    close("用了三次的值", &grad(&tape, x), &[30.0, -3.0], 0.0);
}

// ---------- 2: the way back through a matrix product ----------

/// The numbers of film/derivation-02.md, small enough for a pencil.
#[test]
fn blank_2_matches_the_pencil() {
    let gpu = my_gpu();
    let a = gpu.tensor(&[1., 2., 0., 3., 1., 2.], [1, 2, 3]);
    let b = gpu.tensor(&[3., 1., 0., 2., 1., -1.], [1, 3, 2]);
    let b_lying = gpu.tensor(&[3., 0., 1., 1., 2., -1.], [1, 2, 3]);
    let (da, db) = ([1., -4., 3., 10., 2., 2.], [10., 1., 5., -3., 6., 2.]);
    let db_lying = [10., 5., 6., 1., -3., 2.];
    for (name, b, flip, db) in [("A x B", b, false, db), ("A x Bᵀ", b_lying, true, db_lying)] {
        let mut tape = Tape::new(&gpu);
        let (x, y) = (tape.input("A", &a), tape.input("B", &b));
        let c = tape.matmul(x, y, flip);
        assert_eq!(gpu.read(&tape.value(c)), [3., 5., 11., 3.]);
        tape.backward(c, gpu.tensor(&[1., -2., 3., 1.], [1, 2, 2]));
        close(&format!("{name} 的 dA"), &grad(&tape, x), &da, 0.0);
        close(&format!("{name} 的 dB"), &grad(&tape, y), &db, 0.0);
    }
}

/// Without knowing any formula: nudge every number and watch the output.
#[test]
fn blank_2_matches_nudging() {
    let gpu = my_gpu();
    let mut rng = Rng(7);
    let mut random = |n: usize| (0..n).map(|_| rng.normal()).collect::<Vec<f32>>();
    for (flip, b_shape) in [(false, [2, 4, 5]), (true, [2, 5, 4])] {
        let shapes = [[2, 3, 4], b_shape];
        let inputs = [random(24), random(40)];
        let dc = random(30);
        let run = |inputs: &[Vec<f32>; 2]| {
            let mut tape = Tape::new(&gpu);
            let [x, y] = [0, 1].map(|i| tape.input("x", &gpu.tensor(&inputs[i], shapes[i])));
            let c = tape.matmul(x, y, flip);
            (tape, c)
        };
        let score = |inputs: &[Vec<f32>; 2]| -> f32 {
            let (tape, c) = run(inputs);
            gpu.read(&tape.value(c)).iter().zip(&dc).map(|(c, d)| c * d).sum()
        };
        let (mut tape, c) = run(&inputs);
        tape.backward(c, gpu.tensor(&dc, [2, 3, 5]));
        for which in [0, 1] {
            let measured: Vec<f32> = (0..inputs[which].len())
                .map(|i| {
                    let [up, down] = [0.5, -0.5].map(|nudge| {
                        let mut nudged = inputs.clone();
                        nudged[which][i] += nudge;
                        score(&nudged)
                    });
                    up - down
                })
                .collect();
            close(if which == 0 { "dA" } else { "dB" }, &grad(&tape, which), &measured, 1e-4);
        }
    }
}

// ---------- 3: AdamW ----------

/// Three updates against the textbook formula, worked out here in double precision.
/// The number of characters differs from step to step, as it does in real batches.
#[test]
fn blank_3_three_steps_match_the_formula() {
    let gpu = my_gpu();
    let start = [0.5f32, -0.25, 1.0, 0.0];
    let model = Model { config: CONFIG, weights: vec![gpu.tensor(&start, [1, 1, 4])] };
    let mut optimizer = AdamW::new(&gpu, &model);
    let (rate, decay, beta1, beta2) = (0.01f64, 0.1, 0.9, 0.99);
    let mut w = start.map(f64::from);
    let (mut mean, mut square) = ([0.0f64; 4], [0.0f64; 4]);
    let steps = [([2.0f32, -4.0, 0.0, 8.0], 2usize), ([3.0, 9.0, -6.0, 3.0], 30), ([-1.0, 5.0, 2.0, 7.0], 1)];
    for (t, (grads, counted)) in steps.into_iter().enumerate() {
        let mut tape = Tape::new(&gpu);
        let x = tape.input("weight", &model.weights[0]);
        tape.nodes[x].grad = Some(gpu.tensor(&grads, [1, 1, 4]));
        optimizer.step(&tape, &model, rate as f32, counted);
        for i in 0..4 {
            let g = grads[i] as f64 / counted as f64;
            mean[i] = beta1 * mean[i] + (1.0 - beta1) * g;
            square[i] = beta2 * square[i] + (1.0 - beta2) * g * g;
            let (m, s) =
                (mean[i] / (1.0 - beta1.powi(t as i32 + 1)), square[i] / (1.0 - beta2.powi(t as i32 + 1)));
            w[i] -= rate * (m / (s.sqrt() + 1e-8) + decay * w[i]);
        }
        let got = gpu.read(&model.weights[0]);
        assert!(got != start, "第 3 处还没写:更新以后,权重一个数都没有动");
        close(&format!("第 {} 步以后的权重", t + 1), &got, &w.map(|x| x as f32), 1e-5);
    }
}

// ---------- 1 to 3 together: a network that is not a Transformer ----------

/// 2 inputs, 16 numbers in the middle, 2 answers: are the two inputs different? No straight
/// line can separate the four cases, so both layers have to learn.
#[test]
fn blanks_1_to_3_train_a_small_network() {
    let gpu = my_gpu();
    let mut rng = Rng(1);
    let mut random = |shape: [usize; 3]| {
        let data: Vec<f32> = (0..shape.iter().product()).map(|_| 0.5 * rng.normal()).collect();
        gpu.tensor(&data, shape)
    };
    let weights = vec![random([1, 3, 16]), random([1, 16, 2])];
    let model = Model { config: CONFIG, weights };
    let mut optimizer = AdamW::new(&gpu, &model);
    // The third input is always 1, so that every line can move away from the origin.
    let x = gpu.tensor(&[0., 0., 1., 0., 1., 1., 1., 0., 1., 1., 1., 1.], [1, 4, 3]);
    let answers = gpu.ids(&[0, 1, 1, 0]);
    let mut losses = vec![];
    for _ in 0..300 {
        let mut tape = Tape::new(&gpu);
        let first = tape.input("weight", &model.weights[0]);
        let second = tape.input("weight", &model.weights[1]);
        let x = tape.input("x", &x);
        let h = tape.matmul(x, first, false);
        let h = tape.relu(h);
        let scores = tape.matmul(h, second, false);
        let loss = tape.cross_entropy(scores, &answers);
        losses.push(gpu.read(&tape.value(loss)).iter().sum::<f32>() / 4.0);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        optimizer.step(&tape, &model, 0.03, 4);
    }
    println!("small network: loss {} -> {}", losses[0], losses[299]);
    assert!(losses[299] < 0.05, "300 步以后损失还有 {}", losses[299]);
}

// ---------- 4: the loop ----------

/// The first 30 steps of a real training on Tang poems. expected.jsonl is the log of the
/// engine itself; the same seed must give the same losses.
#[test]
fn blank_4_the_first_30_steps_match_the_engine() {
    let folder = std::env::temp_dir().join(format!("lesson-02-{}", std::process::id()));
    train(&my_gpu(), 30, folder.to_str().unwrap()).unwrap();
    let mine = losses(&fs::read_to_string(folder.join("log.jsonl")).unwrap());
    fs::remove_dir_all(&folder).unwrap();
    let engine = losses(include_str!("expected.jsonl"));
    assert_eq!(mine.len(), engine.len());
    for ((step, kind, mine), (_, _, engine)) in mine.iter().zip(&engine) {
        assert!((mine - engine).abs() < 0.02, "第 {step} 步的 {kind} 是 {mine},引擎的是 {engine}");
    }
}

fn losses(log: &str) -> Vec<(String, String, f64)> {
    let row = |line: &str| {
        let words: Vec<&str> = line.split(['{', '}', ',', ':', '"']).filter(|w| !w.is_empty()).collect();
        (words[1].to_string(), words[4].to_string(), words[5].parse().unwrap())
    };
    log.lines().map(row).collect()
}
