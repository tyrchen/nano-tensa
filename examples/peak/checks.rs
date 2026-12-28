//! Checks that need no model file and no clock. tests/mixed.rs runs them on the engine; the example runs them again on
//! engines with one mistake planted (plant.rs), to see which check notices it.

use nano_tensa::data::Rng;
use nano_tensa::gpu::{Gpu, Narrow, Tensor};
use nano_tensa::mixed::{Joined, Recipe, Trainer};
use nano_tensa::model::{Config, Habits, Model, Parts};
use nano_tensa::train::AdamW;

/// What a check is told: the scale of the loss for FP16.
#[derive(Clone, Copy)]
pub struct Setup {
    pub scale: f32,
}

/// The scale the engine uses for FP16, see film/derivation-13.md: the gradient of a score is at most 1 in size, and
/// 1,024 times that still fits below 65,504 with room for gradients 63 times larger.
pub const SCALE: f32 = 1024.0;

pub type Check = (&'static str, fn(&Gpu, Setup) -> Result<String, String>);

pub const CHECKS: [Check; 11] = [
    ("rounding", rounding),
    ("sums_stay_32_bits", sums_stay_32_bits),
    ("products_within_rounding", products_within_rounding),
    ("length_of_all_gradients", length_of_all_gradients),
    ("small_gradients_survive", small_gradients_survive),
    ("wide_scores_reported", wide_scores),
    ("scale_taken_back_before_cutting", scale_taken_back_before_cutting),
    ("weights_stay_32_bits", weights_stay_32_bits),
    ("overflow_skips_the_step", overflow_skips_the_step),
    ("joined_is_adamw", joined_is_adamw),
    ("gathered_and_played_the_same", gathered_and_played_the_same),
];

/// Unit roundoff: half the gap between two neighbours, relative. A number with p binary digits: 2^-p.
pub fn unit(kind: Option<Narrow>) -> f64 {
    match kind {
        Some(Narrow::Bf16) => 2f64.powi(-8),
        Some(Narrow::Fp16) => 2f64.powi(-11),
        None => 2f64.powi(-24),
    }
}

/// How far a gradient may be from FP32: the length of the difference against the length of the gradient. A product of
/// two rounded inputs is off by some 0.82 u, relative to its size (derivation-13, section 2); on the way to a gradient
/// a number goes through at most all 7 products of every layer and the scores, there and back, and the errors add up
/// as a random walk. Twice that is allowed.
pub fn allowed_gradient(kind: Narrow, layers: usize) -> f64 {
    2.0 * 0.82 * unit(Some(kind)) * ((2 * (7 * layers + 1)) as f64).sqrt()
}

/// How far a loss may be: the scores are off by some 0.82 u √(7 layers + 1) of their size, and the loss moves by about
/// that times the loss, or times ln(1/loss) when the right token is already almost certain. Twice that is allowed.
pub fn allowed_loss(kind: Narrow, layers: usize, loss: f64) -> f64 {
    2.0 * 0.82 * unit(Some(kind)) * ((7 * layers + 1) as f64).sqrt() * loss * (1.0 / loss).ln().max(1.0)
}

/// The nearest BF16 number, ties to the even one: the upper half of the bits, rounded. This GPU turns numbers below
/// 2^-126, the smallest ordinary FP32 number, into 0 on the way (the check `rounding` found that out).
pub fn bf16(x: f32) -> f32 {
    if x.abs() < f32::MIN_POSITIVE {
        return 0f32.copysign(x);
    }
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000)
}

/// The nearest FP16 number, ties to the even one. Below 2^-14 the gap is 2^-24; at 65,520 and above, infinity.
pub fn fp16(x: f32) -> f32 {
    let x = x as f64;
    if x == 0.0 {
        return 0.0;
    }
    let exponent = x.abs().log2().floor().max(-14.0);
    let gap = 2f64.powf(exponent - 10.0);
    let y = (x / gap).round_ties_even() * gap;
    if y.abs() > 65504.0 { f32::INFINITY.copysign(y as f32) } else { y as f32 }
}

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

fn random(rng: &mut Rng, count: usize, size: f32) -> Vec<f32> {
    (0..count).map(|_| size * rng.normal()).collect()
}

// ---------- 1: rounding ----------

fn rounding(gpu: &Gpu, _: Setup) -> Result<String, String> {
    let mut rng = Rng(1);
    let mut numbers = random(&mut rng, 4096, 1.0);
    // Ties, the smallest and largest, and what lies beyond them.
    numbers.extend([
        1.0 + 2f32.powi(-8),
        1.0 + 3.0 * 2f32.powi(-8),
        1.0 + 2f32.powi(-11),
        1.0 + 3.0 * 2f32.powi(-11),
    ]);
    numbers.extend([1e-8, 3e-8, 6e-8, 1e-5, 6.1e-5, 65504.0, 65519.0, 65520.0, 1e5, 1e-40, 3e38]);
    numbers.extend(random(&mut rng, 1024, 1e-6));
    let x = gpu.tensor(&numbers, [1, 1, numbers.len()]);
    let mut wrong = vec![];
    for (kind, rule) in [(Narrow::Bf16, bf16 as fn(f32) -> f32), (Narrow::Fp16, fp16)] {
        let got = gpu.read(&nano_tensa::mixed::widen(gpu, &gpu.narrow_copy(&x, kind, 1.0)));
        for (x, y) in numbers.iter().zip(&got) {
            if y.to_bits() != rule(*x).to_bits() {
                wrong.push(format!("{kind:?}: {x:e} became {y:e}, not {:e}", rule(*x)));
            }
        }
    }
    if wrong.is_empty() {
        Ok(format!("{} numbers, both widths, all to the nearest", numbers.len()))
    } else {
        Err(format!("{} wrong, such as {}", wrong.len(), wrong[0]))
    }
}

// ---------- 2 and 3: products ----------

/// C = A x B on the GPU, every product in 16 bits, and the exact answer from the numbers the GPU has read: the sum of
/// |a b| too. A lies as [rows, inner] or flipped, B as [inner, cols] or flipped.
fn product(
    gpu: &Gpu,
    kind: Narrow,
    [a, b]: [&[f32]; 2],
    [rows, inner, cols]: [usize; 3],
    [fa, fb]: [bool; 2],
) -> [Vec<f64>; 3] {
    let ta = gpu.tensor(a, if fa { [1, inner, rows] } else { [1, rows, inner] });
    let tb = gpu.tensor(b, if fb { [1, cols, inner] } else { [1, inner, cols] });
    gpu.narrow.set(Some(kind));
    let c = gpu.read(&gpu.matmul(&ta, fa, &tb, fb));
    gpu.narrow.set(None);
    let at = |i: usize, k: usize| a[if fa { k * rows + i } else { i * inner + k }] as f64;
    let bt = |k: usize, j: usize| b[if fb { j * inner + k } else { k * cols + j }] as f64;
    let (mut exact, mut size) = (vec![0.0; rows * cols], vec![0.0; rows * cols]);
    for i in 0..rows {
        for j in 0..cols {
            for k in 0..inner {
                exact[i * cols + j] += at(i, k) * bt(k, j);
                size[i * cols + j] += (at(i, k) * bt(k, j)).abs();
            }
        }
    }
    [c.iter().map(|&x| x as f64).collect(), exact, size]
}

const SHAPES: [[usize; 3]; 2] = [[48, 1024, 40], [16, 4096, 32]];
const FLIPS: [[bool; 2]; 4] = [[false, false], [true, false], [false, true], [true, true]];

/// Inputs that are 16-bit numbers already: only the sum can be wrong. FP32 adds K numbers with an error of at most
/// about K x 2^-24 x the sum of |a b|.
fn sums_stay_32_bits(gpu: &Gpu, _: Setup) -> Result<String, String> {
    let mut rng = Rng(2);
    let mut worst: f64 = 0.0;
    for kind in [Narrow::Bf16, Narrow::Fp16] {
        let round = if kind == Narrow::Bf16 { bf16 as fn(f32) -> f32 } else { fp16 };
        for (shape, flips) in SHAPES.iter().flat_map(|s| FLIPS.iter().map(move |f| (*s, *f))) {
            let [rows, inner, cols] = shape;
            // All positive: a 16-bit sum would stop growing long before the end.
            let a: Vec<f32> =
                (0..rows * inner).map(|_| round(0.5 + below(&mut rng, 1000) as f32 / 1000.0)).collect();
            let b: Vec<f32> =
                (0..inner * cols).map(|_| round(below(&mut rng, 1000) as f32 / 1000.0)).collect();
            let [got, exact, size] = product(gpu, kind, [&a, &b], shape, flips);
            let allowed = 1.01 * inner as f64 * unit(None);
            for i in 0..got.len() {
                let error = (got[i] - exact[i]).abs() / size[i];
                worst = worst.max(error / allowed);
                if error > allowed {
                    return Err(format!(
                        "{kind:?} {shape:?} {flips:?}: off by {error:.2e} of the sum, more than {allowed:.2e}"
                    ));
                }
            }
        }
    }
    Ok(format!("16 products: the largest error was {worst:.3} of what FP32 sums may lose"))
}

/// Any inputs: each is rounded once, so a product may be off by twice the unit roundoff of 16 bits, and the sum adds
/// what FP32 loses.
fn products_within_rounding(gpu: &Gpu, _: Setup) -> Result<String, String> {
    let mut rng = Rng(3);
    let mut report = vec![];
    for kind in [Narrow::Bf16, Narrow::Fp16] {
        let (mut worst, mut squares, mut count): (f64, f64, f64) = (0.0, 0.0, 0.0);
        for (shape, flips) in SHAPES.iter().flat_map(|s| FLIPS.iter().map(move |f| (*s, *f))) {
            let [rows, inner, cols] = shape;
            let (a, b) = (random(&mut rng, rows * inner, 1.0), random(&mut rng, inner * cols, 0.02));
            let [got, exact, size] = product(gpu, kind, [&a, &b], shape, flips);
            let u = unit(Some(kind));
            let allowed = 2.0 * u + u * u + 1.01 * inner as f64 * unit(None);
            for i in 0..got.len() {
                let error = (got[i] - exact[i]).abs() / size[i];
                worst = worst.max(error);
                squares += error * error;
                count += 1.0;
                if error > allowed {
                    return Err(format!(
                        "{kind:?} {shape:?} {flips:?}: off by {error:.2e} of the sum of |a b|, more than {allowed:.2e}"
                    ));
                }
            }
        }
        report.push(format!(
            "{kind:?}: at most {worst:.2e}, typically {:.2e} of the sum of |a b|",
            (squares / count).sqrt()
        ));
    }
    Ok(report.join("; "))
}

// ---------- 4: the length of all gradients ----------

fn length_of_all_gradients(gpu: &Gpu, _: Setup) -> Result<String, String> {
    // Weights of several sizes, one longer than a threadgroup takes, one shorter than a SIMD group.
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 70_000, context: 64, dim: 32, heads: 4, layers: 1, parts };
    let model = Model::new(gpu, config, 1);
    let mut rng = Rng(4);
    let grads: Vec<Tensor> =
        model.weights.iter().map(|w| gpu.tensor(&random(&mut rng, w.len(), 3.0), w.shape)).collect();
    let right: f64 = grads.iter().flat_map(|g| gpu.read(g)).map(|x| x as f64 * x as f64).sum();
    let recipe = Recipe { longest: Some(1.0), ..Recipe::FP32 };
    let mut joined = Joined::new(gpu, &model, recipe);
    joined.step(gpu, &model, &grads, 0.0, 1);
    let got = joined.squared_length(gpu) as f64;
    let error = (got - right).abs() / right;
    if error > 1e-4 {
        return Err(format!("the squared length is {got:e}, not {right:e}"));
    }
    Ok(format!("{} numbers in {} gradients: off by {error:.1e}", config.parameters(), grads.len()))
}

// ---------- 5: small gradients ----------

/// A small Qwen3 with the vocabulary of the real one, and scores spread as widely as those of a trained model: most of
/// its 151,936 probabilities are far below what FP16 can hold, and so are their gradients.
fn wide_vocabulary(gpu: &Gpu) -> Model {
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 151_936, context: 64, dim: 32, heads: 4, layers: 2, parts };
    let mut model = loud(gpu, Model::new(gpu, config, 1));
    // The last norm: scores ten times as far apart.
    let last = model.weights.pop().unwrap();
    model
        .weights
        .push(gpu.tensor(&gpu.read(&last).iter().map(|x| 10.0 * x).collect::<Vec<f32>>(), last.shape));
    model
}

/// Random weights ten times larger, as in examples/replay/safe.rs: a wrong number then changes the scores.
pub fn loud(gpu: &Gpu, mut model: Model) -> Model {
    for weight in &mut model.weights {
        let louder = |x: &f32| if weight.shape[1] == 1 { 1.0 + 10.0 * x } else { 10.0 * x };
        *weight = gpu.tensor(&gpu.read(weight).iter().map(louder).collect::<Vec<f32>>(), weight.shape);
    }
    model
}

/// Tokens and targets of `batch` texts of `chars` tokens.
pub fn lesson(gpu: &Gpu, vocab: usize, chars: usize, batch: usize, seed: u64) -> [Tensor; 2] {
    let mut rng = Rng(seed);
    let mut ids = || (0..chars * batch).map(|_| below(&mut rng, vocab) as u32).collect::<Vec<u32>>();
    [gpu.ids(&ids()), gpu.ids(&ids())]
}

/// The gradients of every weight with a recipe, divided by its scale.
pub fn gradients(
    gpu: &Gpu,
    model: &Model,
    recipe: Recipe,
    [tokens, targets]: &[Tensor; 2],
    batch: usize,
) -> Vec<Vec<f32>> {
    let trainer = Trainer::new(gpu, model, recipe);
    let (grads, _) = trainer.gradients(tokens, targets, batch);
    grads.iter().map(|g| gpu.read(g).iter().map(|x| x / recipe.scale).collect()).collect()
}

/// Of the numbers that are not 0 in FP32: how many are 0 here, how many are no number or infinite, how many there are.
/// And the furthest weight: the length of the difference against the length of the gradient.
pub fn lost(right: &[Vec<f32>], got: &[Vec<f32>]) -> ([usize; 3], f64) {
    let pairs = right.iter().flatten().zip(got.iter().flatten());
    let alive: Vec<(f32, f32)> = pairs.filter(|(r, _)| **r != 0.0).map(|(r, g)| (*r, *g)).collect();
    let zero = alive.iter().filter(|(_, g)| *g == 0.0).count();
    let broken = alive.iter().filter(|(_, g)| !g.is_finite()).count();
    let length = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>().sqrt();
    let far = right.iter().zip(got).map(|(r, g)| {
        let difference = length(&mut r.iter().zip(g).map(|(r, g)| *r as f64 - *g as f64));
        difference / length(&mut r.iter().map(|&r| r as f64)).max(f64::MIN_POSITIVE)
    });
    ([zero, broken, alive.len()], far.fold(0.0, f64::max))
}

/// The targets the model itself finds likeliest: then it is almost sure of every one, as a trained model is, and the
/// gradient of every score is small.
fn its_own_guesses(gpu: &Gpu, model: &Model, tokens: &Tensor) -> Tensor {
    let mut tape = nano_tensa::tape::Tape::new(gpu);
    let scores = model.forward(&mut tape, tokens, 1, None);
    let scores = gpu.read(&tape.finish(scores));
    let vocab = model.config.vocab;
    let best = |row: &[f32]| (0..vocab).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as u32;
    gpu.ids(&scores.chunks(vocab).map(best).collect::<Vec<u32>>())
}

/// The mechanism by itself. Every row of scores gives the same probabilities: the right token takes almost all, the
/// others lie evenly on a log scale from 1e-10 to 1e-5. The gradient of the scores, scaled by `loss`, goes into the
/// product that gives the gradient of the table, as in the way back. In FP16 without a scale, a probability below
/// 3e-8 becomes 0 there, and so does the whole row of the table; scaled by 1,024, the limit is 2.9e-11.
fn small_gradients_survive(gpu: &Gpu, setup: Setup) -> Result<String, String> {
    let (rows, vocab, width) = (64, 4096, 32);
    let [low, high] = [1e-10f64.ln(), 1e-5f64.ln()];
    let p: Vec<f64> = (0..vocab)
        .map(|j| if j == 0 { 0.0 } else { (low + (high - low) * j as f64 / vocab as f64).exp() })
        .collect();
    let rest: f64 = p.iter().sum();
    let logs: Vec<f32> =
        (0..vocab).map(|j| if j == 0 { (1.0 - rest).ln() as f32 } else { p[j].ln() as f32 }).collect();
    let scores = gpu.tensor(&logs.repeat(rows), [1, rows, vocab]);
    let targets = gpu.ids(&vec![0; rows]);
    let mut rng = Rng(9);
    let h = random(&mut rng, rows * width, 1.0);
    let given = gpu.tensor(&h, [1, rows, width]);
    let column: Vec<f64> = (0..width).map(|k| (0..rows).map(|t| h[t * width + k] as f64).sum()).collect();
    let mut report = vec![];
    for (kind, scale) in [(Narrow::Bf16, 1.0), (Narrow::Fp16, setup.scale)] {
        let [_, dx] = nano_tensa::mixed::loss(gpu, &scores, &targets, scale);
        gpu.narrow.set(Some(kind));
        let got = gpu.read(&gpu.matmul(&dx, true, &given, false));
        gpu.narrow.set(None);
        gpu.forget_narrowed();
        // Rows of the table that are not 0 in exact numbers, and how many of them came out 0.
        let gone = (1..vocab).filter(|&j| got[j * width..(j + 1) * width].iter().all(|&x| x == 0.0)).count();
        let worst = (1..vocab)
            .flat_map(|j| (0..width).map(move |k| (j, k)))
            .filter(|&(j, _)| got[j * width..(j + 1) * width].iter().any(|&x| x != 0.0))
            .map(|(j, k)| ((got[j * width + k] as f64 / scale as f64) / (p[j] * column[k]) - 1.0).abs())
            .fold(0.0, f64::max);
        report.push(format!(
            "{kind:?} x {scale}: {gone} of {} rows became 0, the others off by at most {worst:.1e}",
            vocab - 1
        ));
        if gone > (vocab - 1) / 1000 {
            return Err(report.join("; "));
        }
    }
    Ok(report.join("; "))
}

/// Reported, not judged: a small model whose scores are as far apart as those of a trained model, all of it in each
/// recipe. It guesses its own targets (sure and right: every gradient small), or random ones (sure and wrong).
fn wide_scores(gpu: &Gpu, setup: Setup) -> Result<String, String> {
    let model = wide_vocabulary(gpu);
    let [tokens, random] = lesson(gpu, model.config.vocab, 40, 1, 5);
    let guesses = its_own_guesses(gpu, &model, &tokens);
    let mut report = vec![];
    for (targets, which) in [(guesses, "its own guesses"), (random, "random targets")] {
        let text = [tokens.clone(), targets];
        let right = gradients(gpu, &model, Recipe::FP32, &text, 1);
        for recipe in [Recipe::BF16, Recipe::fp16(setup.scale)] {
            let got = gradients(gpu, &model, recipe, &text, 1);
            let ([zero, broken, alive], far) = lost(&right, &got);
            let kind = recipe.copies.unwrap();
            let allowed = allowed_gradient(kind, model.config.layers);
            report.push(format!(
                "{which}, {kind:?} x {}: of {alive}, {zero} became 0, {broken} ran over; furthest weight {far:.1e} (estimate {allowed:.1e})",
                recipe.scale
            ));
        }
    }
    Ok(report.join("; "))
}

// ---------- 6 to 9: the optimizer ----------

/// One weight of a few numbers, and nothing else.
fn one_weight(gpu: &Gpu, numbers: &[f32]) -> Model {
    let parts = Parts::Open { key_heads: 1, head_width: 4, wide: 4, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 4, context: 4, dim: 4, heads: 1, layers: 0, parts };
    let mut model = Model::new(gpu, config, 1);
    model.weights.truncate(1);
    model.weights[0] = gpu.tensor(numbers, [1, 1, numbers.len()]);
    model
}

/// Steps of a recipe on one weight, one for each gradient. A gradient is given as the tape would hand it over:
/// multiplied by the scale. Returns the weight and its copy.
fn steps(gpu: &Gpu, recipe: Recipe, start: &[f32], grads: &[Vec<f32>], rate: f32) -> [Vec<f32>; 2] {
    let model = one_weight(gpu, start);
    let mut joined = Joined::new(gpu, &model, recipe);
    for grad in grads {
        let scaled: Vec<f32> = grad.iter().map(|g| g * recipe.scale).collect();
        joined.step(gpu, &model, &[gpu.tensor(&scaled, model.weights[0].shape)], rate, 1);
    }
    let copy = joined.copies(&model).first().map(|(_, copy)| gpu.read(&nano_tensa::mixed::widen(gpu, copy)));
    [gpu.read(&model.weights[0]), copy.unwrap_or_default()]
}

fn far(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// AdamW does not care how long a gradient is, only how long it is compared with the ones before. So the gradients
/// here are of different lengths, some longer than the cut and some shorter.
fn scale_taken_back_before_cutting(gpu: &Gpu, setup: Setup) -> Result<String, String> {
    let start = [0.5, -0.25, 1.0, 2.0];
    let grads: Vec<Vec<f32>> = [0.2f32, 3.0, 0.5, 8.0]
        .iter()
        .map(|length| [0.6, -0.8, 0.0, 0.0].map(|x| x * length).to_vec())
        .collect();
    let cut = |recipe: Recipe| Recipe { longest: Some(1.0), ..recipe };
    let [right, _] = steps(gpu, cut(Recipe::FP32), &start, &grads, 0.1);
    let [uncut, _] = steps(gpu, Recipe::FP32, &start, &grads, 0.1);
    let [got, _] = steps(gpu, cut(Recipe::fp16(setup.scale)), &start, &grads, 0.1);
    let (apart, matters) = (far(&got, &right), far(&right, &uncut));
    let said = format!(
        "scaled by {}: {apart:.1e} from FP32; cutting at 1 moves the weights by {matters:.1e}",
        setup.scale
    );
    if apart > 1e-6 || matters < 1e-3 { Err(said) } else { Ok(said) }
}

fn weights_stay_32_bits(gpu: &Gpu, _: Setup) -> Result<String, String> {
    // A step of 1e-4 is less than half the gap between BF16 numbers near 1 (2^-8 = 0.0039): a 16-bit weight never moves.
    let start = [1.0f32, 0.75, -1.5, 2.0];
    let grad = [1.0f32, 1.0, -1.0, 1.0];
    let grads = vec![grad.to_vec(); 100];
    let [right, _] = steps(gpu, Recipe::FP32, &start, &grads, 1e-4);
    let [got, copy] = steps(gpu, Recipe::BF16, &start, &grads, 1e-4);
    let far = far(&got, &right);
    let moved = (start[0] - right[0]).abs();
    let stale = copy.iter().zip(&got).filter(|(c, w)| c.to_bits() != bf16(**w).to_bits()).count();
    // Large steps too: then the weight before the step rounds to another number than the weight after it.
    let mut rng = Rng(8);
    let (start, grads) = (random(&mut rng, 1000, 1.0), vec![random(&mut rng, 1000, 1.0); 2]);
    let [w, copy] = steps(gpu, Recipe::BF16, &start, &grads, 0.05);
    let stale = stale + copy.iter().zip(&w).filter(|(c, w)| c.to_bits() != bf16(**w).to_bits()).count();
    if far > 1e-6 || stale > 0 {
        return Err(format!(
            "after 100 steps the weight is {far:e} from FP32, {stale} copies are not the weight rounded"
        ));
    }
    Ok(format!(
        "100 steps of 1e-4: the weight moved {moved:.4}, as in FP32; after small and large steps its copy is the weight rounded"
    ))
}

fn overflow_skips_the_step(gpu: &Gpu, _: Setup) -> Result<String, String> {
    let start = [0.5f32, -0.25, 1.0, 2.0];
    let grad = [1e30f32, 1.0, 0.0, 0.0];
    let [got, _] = steps(gpu, Recipe::fp16(1e10), &start, &[grad.to_vec()], 0.1);
    if got != start {
        return Err(format!("a gradient that ran over still moved the weight: {got:?}"));
    }
    let [moved, _] = steps(gpu, Recipe::fp16(1024.0), &start, &[vec![0.3, -0.4, 0.0, 0.0]], 0.1);
    if moved == start {
        return Err("an ordinary step was skipped too".into());
    }
    Ok("a step whose gradients ran over changes nothing; the next ordinary one does".into())
}

/// Without copies, scale or cut the joined pass is AdamW.
fn joined_is_adamw(gpu: &Gpu, _: Setup) -> Result<String, String> {
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 50, context: 64, dim: 32, heads: 4, layers: 2, parts };
    let [ours, theirs] = [0, 1].map(|_| loud(gpu, Model::new(gpu, config, 1)));
    let mut rng = Rng(6);
    let grads: Vec<Tensor> =
        ours.weights.iter().map(|w| gpu.tensor(&random(&mut rng, w.len(), 1.0), w.shape)).collect();
    let mut joined = Joined::new(gpu, &ours, Recipe::FP32);
    let mut adamw = AdamW::new(gpu, &theirs);
    let mut tape = nano_tensa::tape::Tape::new(gpu);
    for (weight, grad) in theirs.weights.iter().zip(&grads) {
        let i = tape.input("weight", weight);
        tape.nodes[i].grad = Some(grad.clone());
    }
    for _ in 0..3 {
        joined.step(gpu, &ours, &grads, 1e-3, 7);
        adamw.step(&tape, &theirs, 1e-3, 7);
    }
    let apart = ours.weights.iter().zip(&theirs.weights).map(|(a, b)| far(&gpu.read(a), &gpu.read(b)));
    let apart = apart.fold(0.0, f32::max);
    if apart > 1e-7 {
        return Err(format!("three steps apart by {apart:e}"));
    }
    Ok(format!("three steps of {} weights: apart by {apart:e}", ours.weights.len()))
}

/// Two pieces gathered give the gradient of both in one batch; a recorded step played again gives the same as walking
/// through the model.
fn gathered_and_played_the_same(gpu: &Gpu, _: Setup) -> Result<String, String> {
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 50, context: 64, dim: 32, heads: 4, layers: 2, parts };
    let both = lesson(gpu, 50, 16, 2, 7);
    let half = |t: &Tensor, n: usize| gpu.ids(&gpu.look::<u32>(t)[n * 16..(n + 1) * 16]);
    let pieces: Vec<[Tensor; 2]> = (0..2).map(|n| [half(&both[0], n), half(&both[1], n)]).collect();
    let mut losses = vec![];
    let mut weights = vec![];
    for (records, gathered) in [(false, false), (false, true), (true, true)] {
        let model = loud(gpu, Model::new(gpu, config, 1));
        let mut trainer = Trainer::new(gpu, &model, Recipe::BF16);
        trainer.records = records;
        let mut all = vec![];
        for _ in 0..3 {
            let lost = if gathered {
                trainer.step(&pieces, 1, 1e-3, 32)
            } else {
                trainer.step(std::slice::from_ref(&both), 2, 1e-3, 32)
            };
            all.extend(lost.iter().flat_map(|loss| gpu.read(loss)));
        }
        losses.push(all);
        weights.push(model.weights.iter().flat_map(|w| gpu.read(w)).collect::<Vec<f32>>());
    }
    let [gather, play] = [far(&weights[0], &weights[1]), far(&weights[1], &weights[2])];
    let loss = far(&losses[1], &losses[2]);
    if gather > 1e-5 || play > 0.0 || loss > 0.0 {
        return Err(format!("gathered: weights {gather:e} apart; played: weights {play:e}, losses {loss:e}"));
    }
    Ok(format!("three steps: gathered weights {gather:.1e} from one batch; played, the same to the last bit"))
}
