//! One or more tests per blank, and none needs another blank, except the last ones: those need all of them.
//! No test needs a model file, and none depends on how fast this machine is or what else it is doing.

use crate::data::{PADDING, Rng};
use crate::four::squeeze;
use crate::gpu::{Gpu, Tensor};
use crate::json::Json;
use crate::model::{Config, Habits, Model, Parts};
use crate::small::{self, Pair};
use crate::tape::{Tape, Var};
use crate::tune::{Example, Plan, Tuner, add_up, batch, cut, evaluate, gather, leaks, teach};
use crate::{count, lively, nonsense};
use std::rc::Rc;

fn close(what: &str, ours: &[f32], right: &[f32], tolerance: f32) {
    assert_eq!(ours.len(), right.len(), "{what}:个数不对");
    for (i, (x, y)) in ours.iter().zip(right).enumerate() {
        assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "{what}:第 {i} 个数是 {x},应该是 {y}");
    }
}

fn random(rng: &mut Rng, count: usize) -> Vec<f32> {
    (0..count).map(|_| rng.normal()).collect()
}

/// rows x cols from rows x inner and inner x cols, straight from the definition.
fn product(a: &[f32], b: &[f32], [rows, inner, cols]: [usize; 3]) -> Vec<f32> {
    let cell = |i: usize| {
        (0..inner).map(|k| a[i / cols * inner + k] as f64 * b[k * cols + i % cols] as f64).sum::<f64>()
    };
    (0..rows * cols).map(|i| cell(i) as f32).collect()
}

fn flipped(x: &[f32], cols: usize) -> Vec<f32> {
    (0..cols).flat_map(|c| x.iter().skip(c).step_by(cols).copied()).collect()
}

fn bits(gpu: &Gpu, tensors: &[Tensor]) -> Vec<Vec<u8>> {
    tensors.iter().map(|x| gpu.bytes(x)).collect()
}

// ---------- 1: two thin matrices beside a big one ----------

#[test]
fn blank_1_matches_the_pencil() {
    let gpu = Gpu::new();
    let mut weight = gpu.tensor(&[1.0, 2.0, 0.0, 1.0], [1, 2, 2]);
    let [a, b] = [gpu.tensor(&[1.0, 1.0], [1, 1, 2]), gpu.tensor(&[0.5, -1.0], [1, 2, 1])];
    weight.beside = Some(Rc::new(Pair::new(&gpu, a, b, 2.0)));
    let mut tape = Tape::tuning(&gpu);
    let (x, w) = (tape.input("x", &gpu.tensor(&[3.0, 1.0], [1, 1, 2])), tape.input("weight", &weight));
    let y = tape.matmul(x, w, true);
    // Without the small part it is 5, 1. The small part adds 2 x 4 x (0.5, -1).
    close("第 1 处:x × Wᵀ + 比例 × (x × Aᵀ) × Bᵀ", &gpu.read(&tape.value(y)), &[9.0, -7.0], 1e-6);
}

#[test]
fn blank_1_matches_the_definition() {
    let (gpu, mut rng) = (Gpu::new(), Rng(1));
    let [rows, inner, out, rank, scale] = [3, 8, 12, 4, 3];
    let [x, w, a, b] = [rows * inner, out * inner, rank * inner, out * rank].map(|n| random(&mut rng, n));
    let mut weight = gpu.tensor(&w, [1, out, inner]);
    let pair = [gpu.tensor(&a, [1, rank, inner]), gpu.tensor(&b, [1, out, rank])];
    let [ta, tb] = pair;
    weight.beside = Some(Rc::new(Pair::new(&gpu, ta, tb, scale as f32)));
    let mut tape = Tape::tuning(&gpu);
    let (vx, vw) = (tape.input("x", &gpu.tensor(&x, [1, rows, inner])), tape.input("weight", &weight));
    let y = tape.matmul(vx, vw, true);
    let plain = product(&x, &flipped(&w, inner), [rows, inner, out]);
    let few = product(&x, &flipped(&a, inner), [rows, inner, rank]);
    let wide = product(&few, &flipped(&b, rank), [rows, rank, out]);
    let right: Vec<f32> = plain.iter().zip(&wide).map(|(y, d)| y + scale as f32 * d).collect();
    close("第 1 处:3 行 8 列乘 12 × 8 的权重", &gpu.read(&tape.value(y)), &right, 1e-4);
}

#[test]
fn blank_1_a_new_small_part_says_nothing() {
    let (gpu, mut rng) = (Gpu::new(), Rng(2));
    let mut weight = gpu.tensor(&random(&mut rng, 12 * 8), [1, 12, 8]);
    let x = gpu.tensor(&random(&mut rng, 3 * 8), [1, 3, 8]);
    let score = |weight: &Tensor| {
        let mut tape = Tape::tuning(&gpu);
        let (x, w) = (tape.input("x", &x), tape.input("weight", weight));
        let y = tape.matmul(x, w, true);
        gpu.read(&tape.value(y))
    };
    let before = score(&weight);
    let pair = Pair::start(&gpu, weight.shape, 4, 2.0, &mut Rng(3));
    assert!(gpu.read(&pair.a).iter().any(|&x| x != 0.0), "A 要从随机数开始");
    weight.beside = Some(Rc::new(pair));
    assert_eq!(score(&weight), before, "第 1 处:B 是 0,挂上去以后结果一点都不能变");
}

// ---------- 2: only the gradients that somebody wants ----------

/// One product on a tape with frozen weights. Which of the two learns? Returns the gradients, and how many commands
/// the way back has sent.
fn back(gpu: &Gpu, learns: [bool; 2], flip_b: bool) -> ([Option<Vec<f32>>; 2], usize) {
    let mut tape = Tape::tuning(gpu);
    // A = (1 2), and B = (3 0 / 1 4), as in section 4 of film/derivation-14.md.
    let values = [gpu.tensor(&[1.0, 2.0], [1, 1, 2]), gpu.tensor(&[3.0, 0.0, 1.0, 4.0], [1, 2, 2])];
    let mut put = |n: usize| -> Var {
        if learns[n] { tape.learn("thin", &values[n]) } else { tape.input("weight", &values[n]) }
    };
    let (a, b) = (put(0), put(1));
    let c = tape.matmul(a, b, flip_b);
    let seed = gpu.tensor(&[1.0, -1.0], [1, 1, 2]);
    gpu.wait();
    let commands = count(gpu, || tape.backward(c, seed));
    ([a, b].map(|x| tape.nodes[x].grad.as_ref().map(|grad| gpu.read(grad))), commands)
}

#[test]
fn blank_2_matches_the_pencil() {
    let gpu = Gpu::new();
    let ([da, db], _) = back(&gpu, [true, true], true);
    close("第 2 处:C = A × Bᵀ,dA", &da.expect("第 2 处:A 要梯度"), &[2.0, -4.0], 1e-6);
    close("第 2 处:C = A × Bᵀ,dB", &db.expect("第 2 处:B 要梯度"), &[1.0, 2.0, -1.0, -2.0], 1e-6);
    let ([da, db], _) = back(&gpu, [true, true], false);
    close("第 2 处:C = A × B,dA", &da.expect("第 2 处:A 要梯度"), &[3.0, -3.0], 1e-6);
    close("第 2 处:C = A × B,dB", &db.expect("第 2 处:B 要梯度"), &[1.0, -1.0, 2.0, -2.0], 1e-6);
}

#[test]
fn blank_2_nothing_is_computed_for_nobody() {
    let gpu = Gpu::new();
    let ([da, db], commands) = back(&gpu, [true, false], true);
    assert!(da.is_some() && db.is_none());
    assert_eq!(commands, 1, "第 2 处:权重不学,倒着算就只该有一条命令");
    let ([da, db], commands) = back(&gpu, [false, true], true);
    assert!(da.is_none() && db.is_some());
    assert_eq!(commands, 1, "第 2 处:输入不要梯度,倒着算也只该有一条命令");
}

#[test]
fn blank_2_the_way_back_passes_weights_in_four_bits() {
    let gpu = Gpu::new();
    let numbers: Vec<f32> = (0..64).map(|i| (i % 15) as f32 - 7.0).collect();
    let four = gpu.four(&squeeze(&numbers, 32), [1, 2, 32]);
    let grads = [four.clone(), gpu.opened(&four)].map(|weight| {
        let mut tape = Tape::tuning(&gpu);
        let x = tape.learn("x", &gpu.tensor(&[0.5; 32], [1, 1, 32]));
        let w = tape.input("weight", &weight);
        let y = tape.matmul(x, w, true);
        tape.backward(y, gpu.tensor(&[1.0, 2.0], [1, 1, 2]));
        gpu.read(tape.nodes[x].grad.as_ref().expect("第 2 处:x 要梯度"))
    });
    close("第 2 处:4 比特的权重不动,梯度也要能穿过去", &grads[0], &grads[1], 1e-6);
}

// ---------- 3: only the answer, and no leaks ----------

#[test]
fn blank_3_only_the_answer_counts() {
    let texts =
        [Example { tokens: vec![5, 6, 7, 8, 9], asked: 3 }, Example { tokens: vec![1, 2, 3], asked: 2 }];
    let (inputs, targets) = batch(&texts.iter().collect::<Vec<_>>());
    assert_eq!(inputs, [5, 6, 7, 8, 1, 2, 0, 0], "第 3 处(上):每个位置读的 token");
    let p = PADDING;
    assert_eq!(
        targets,
        [p, p, 8, 9, p, 3, p, p],
        "第 3 处(上):7 是问题的最后一个,它后面的 8 才是答案的第一个"
    );
}

#[test]
fn blank_3_a_question_that_was_taught_is_a_leak() {
    let text = |tokens: &[u32]| Example { tokens: tokens.to_vec(), asked: 2 };
    let taught = [text(&[1, 2, 7]), text(&[3, 4, 8])];
    assert_eq!(leaks(&taught, &[text(&[5, 6, 7])]), 0, "第 3 处(下):答案一样不算漏题");
    let asked = [text(&[1, 2, 9]), text(&[5, 6, 7]), text(&[3, 4, 8])];
    assert_eq!(leaks(&taught, &asked), 2, "第 3 处(下):问题一样就算,哪怕答案不同");
}

// ---------- 4: several portions, and a limit ----------

#[test]
fn blank_4_portions_add_up() {
    let gpu = Gpu::new();
    let new = |x: f32| vec![gpu.tensor(&[x, 2.0 * x], [1, 1, 2]), gpu.tensor(&[-x], [1, 1, 1])];
    let mut sums = vec![];
    [1.0, 10.0, 100.0].into_iter().for_each(|x| add_up(&gpu, &mut sums, new(x)));
    let sums: Vec<Vec<f32>> = sums.iter().map(|x| gpu.read(x)).collect();
    assert_eq!(sums, [vec![111.0, 222.0], vec![-111.0]], "第 4 处(上):三批加起来");
}

#[test]
fn blank_4_too_long_is_cut() {
    let gpu = Gpu::new();
    let tensor = |x: &[f32]| gpu.tensor(x, [1, 1, x.len()]);
    // The sums over 2 places: 3, 0 and 4 make a length of 5, and an average of 2.5.
    let (length, scale) = cut(&gpu, &[tensor(&[3.0, 0.0]), tensor(&[4.0])], 2);
    assert!((length - 2.5).abs() < 1e-6, "第 4 处(下):平均梯度的长度是 {length},应该是 2.5");
    assert!((scale - 0.2).abs() < 1e-6, "第 4 处(下):要乘以 {scale},应该是 0.2,这样长度正好是 1");
    let (length, scale) = cut(&gpu, &[tensor(&[0.3, 0.0]), tensor(&[0.4])], 2);
    assert!((length - 0.25).abs() < 1e-6, "第 4 处(下):平均梯度的长度是 {length},应该是 0.25");
    assert!((scale - 0.5).abs() < 1e-6, "第 4 处(下):短的不要动,只求平均:{scale},应该是 0.5");
}

// ---------- 5: folding ----------

#[test]
fn blank_5_matches_the_pencil() {
    let gpu = Gpu::new();
    let weight = gpu.tensor(&[1.0, 2.0, 0.0, 1.0], [1, 2, 2]);
    let [a, b] = [gpu.tensor(&[1.0, 1.0], [1, 1, 2]), gpu.tensor(&[0.5, -1.0], [1, 2, 1])];
    let folded = small::fold(&gpu, &weight, &Pair::new(&gpu, a, b, 2.0));
    close("第 5 处:W + 比例 × B × A", &gpu.read(&folded), &[2.0, 3.0, -2.0, -1.0], 1e-6);
    assert_eq!(gpu.read(&weight), [1.0, 2.0, 0.0, 1.0], "第 5 处:原来的权重不能动,下次还要折别的本事进去");
}

#[test]
fn blank_5_matches_the_definition() {
    let (gpu, mut rng) = (Gpu::new(), Rng(4));
    let [out, inner, rank] = [12, 8, 4];
    let [w, a, b] = [out * inner, rank * inner, out * rank].map(|n| random(&mut rng, n));
    let pair = Pair::new(&gpu, gpu.tensor(&a, [1, rank, inner]), gpu.tensor(&b, [1, out, rank]), 3.0);
    let folded = small::fold(&gpu, &gpu.tensor(&w, [1, out, inner]), &pair);
    let change = product(&b, &a, [out, rank, inner]);
    let right: Vec<f32> = w.iter().zip(&change).map(|(w, d)| w + 3.0 * d).collect();
    close("第 5 处:12 × 8 的权重", &gpu.read(&folded), &right, 1e-4);
}

// ---------- all of them ----------

fn numbers(json: &Json) -> Vec<f32> {
    json.list().iter().map(|x| x.number().unwrap() as f32).collect()
}

/// A tiny Qwen3 that reference.py built with transformers. Its loss and its gradients come from torch, in 64 bits.
#[test]
fn all_match_torch() {
    let json = Json::parse(include_str!("reference.json")).unwrap();
    let size = |name: &str| json["sizes"][name].number().unwrap() as usize;
    let parts = Parts::Open {
        key_heads: size("num_key_value_heads"),
        head_width: size("head_dim"),
        wide: size("intermediate_size"),
        slowest: json["slowest"].number().unwrap(),
        habits: Habits::QWEN3,
    };
    let config = Config {
        vocab: size("vocab_size"),
        context: size("max_position_embeddings"),
        dim: size("hidden_size"),
        heads: size("num_attention_heads"),
        layers: size("num_hidden_layers"),
        parts,
    };
    let one = |text: &Json| Example {
        tokens: numbers(&text["tokens"]).iter().map(|&x| x as u32).collect(),
        asked: text["asked"].number().unwrap() as usize,
    };
    let texts: Vec<Example> = json["texts"].list().iter().map(one).collect();
    let gpu = Gpu::new();
    let (rank, scale) = (json["rank"].number().unwrap() as usize, json["scale"].number().unwrap() as f32);
    let (mut weights, mut theirs) = (vec![], vec![]);
    for (name, shape) in config.layout() {
        let mut weight = gpu.tensor(&numbers(&json["weights"][&name[..]]), shape);
        let names = ["lora_A", "lora_B"].map(|x| name.replace("weight", &format!("{x}.weight")));
        if json["thin"][&names[0][..]] != Json::Null {
            let [a, b] = [0, 1].map(|n| numbers(&json["thin"][&names[n][..]]));
            let [a, b] = [gpu.tensor(&a, [1, rank, shape[2]]), gpu.tensor(&b, [1, shape[1], rank])];
            weight.beside = Some(Rc::new(Pair::new(&gpu, a, b, scale)));
            theirs.extend(names.map(|name| (name.clone(), numbers(&json["grads"][&name[..]]))));
        }
        weights.push(weight);
    }
    let model = Model { config, weights };
    let found = gather(&gpu, &model, &texts.iter().collect::<Vec<_>>(), 1);
    assert_eq!(found.counted, 6, "两个答案一共 6 个 token");
    close("损失", &[found.loss as f32], &[json["loss"].number().unwrap() as f32], 1e-5);
    for (ours, (name, theirs)) in found.grads.iter().zip(&theirs) {
        close(name, &gpu.read(ours), theirs, 1e-4);
    }
}

#[test]
fn all_learn_and_the_weights_stay_bit_for_bit() {
    let gpu = Gpu::new();
    let mut model = lively(&gpu);
    small::attach(&gpu, &mut model, &small::PLACES, 4, 2.0, 5);
    let lessons = nonsense(4, 1);
    let (weights, start) = (bits(&gpu, &model.weights), evaluate(&gpu, &model, &lessons, 4));
    let plan = Plan { steps: 60, batch: 4, portion: 2, rate: 0.02, climb: 5, every: 20, seed: 1, keep: 1.0 };
    teach(&gpu, &model, &mut Tuner::new(&gpu, &model), &lessons, &plan, 60, |_| ());
    let end = evaluate(&gpu, &model, &lessons, 4);
    assert!(end < 0.8 * start, "60 步以后损失还有 {end},开始是 {start}");
    assert!(weights == bits(&gpu, &model.weights), "原来的权重动了");
    let folded = small::fold_all(&gpu, &model);
    let after = evaluate(&gpu, &folded, &lessons, 4);
    assert!((after - end).abs() < 1e-3, "折进去以后损失是 {after},折以前是 {end}");
}
