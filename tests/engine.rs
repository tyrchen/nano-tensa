//! Checks to pass before training for real.

use nano_tensa::data::{END, PADDING, Rng, Vocab, batch, load_poems};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{Config, Model};
use nano_tensa::tape::{Tape, Var};
use nano_tensa::train::{AdamW, evaluate, forward_loss, total};
use nano_tensa::write::{sample, write_poem};
use std::collections::HashSet;

const SMALL: Config = Config { vocab: 96, context: 16, dim: 32, heads: 4, layers: 2 };

fn numbers(rng: &mut Rng, count: usize) -> Vec<f32> {
    (0..count).map(|_| rng.normal()).collect()
}

fn close(a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "at {i}: {x} and {y}");
    }
}

/// Nudge every input number up and down, watch the output, and compare the slope with
/// what the way back claims. The output is reduced to one number by fixed random weights.
fn check_gradient(shapes: &[[usize; 3]], op: impl Fn(&mut Tape, &[Var]) -> Var) {
    let gpu = Gpu::new();
    let mut rng = Rng(7);
    // Stay away from 0, where relu has a corner that no slope describes.
    let away = |x: f32| if x.abs() < 0.05 { 0.05f32.copysign(x) } else { x };
    let inputs: Vec<Vec<f32>> = shapes
        .iter()
        .map(|s| numbers(&mut rng, s.iter().product()).into_iter().map(away).collect())
        .collect();
    let run = |inputs: &[Vec<f32>]| {
        let mut tape = Tape::new(&gpu);
        let vars: Vec<Var> = inputs
            .iter()
            .zip(shapes)
            .map(|(data, &shape)| tape.input("x", &gpu.tensor(data, shape)))
            .collect();
        let out = op(&mut tape, &vars);
        (tape, out)
    };
    let (mut tape, out) = run(&inputs);
    let shape = tape.value(out).shape;
    let is_loss = tape.nodes[out].name == "cross_entropy";
    let weights = if is_loss { vec![1.0; shape[1]] } else { numbers(&mut rng, shape.iter().product()) };
    tape.backward(out, gpu.tensor(&weights, shape));

    let score = |inputs: &[Vec<f32>]| -> f64 {
        let (tape, out) = run(inputs);
        gpu.read(&tape.value(out)).iter().zip(&weights).map(|(&y, &w)| y as f64 * w as f64).sum()
    };
    let step = 0.01;
    for (which, input) in inputs.iter().enumerate() {
        let claimed = gpu.read(tape.nodes[which].grad.as_ref().unwrap());
        let measured: Vec<f32> = (0..input.len())
            .map(|i| {
                let [up, down] = [step, -step].map(|nudge| {
                    let mut nudged = inputs.clone();
                    nudged[which][i] += nudge;
                    score(&nudged)
                });
                ((up - down) / (2.0 * step as f64)) as f32
            })
            .collect();
        close(&claimed, &measured, 5e-3);
    }
}

#[test]
fn gradient_of_matmul() {
    check_gradient(&[[2, 3, 4], [2, 4, 5]], |t, x| t.matmul(x[0], x[1], false));
    check_gradient(&[[2, 3, 4], [2, 5, 4]], |t, x| t.matmul(x[0], x[1], true));
}

#[test]
fn gradient_of_add() {
    check_gradient(&[[1, 3, 4], [1, 3, 4]], |t, x| t.add(x[0], x[1]));
    // Used twice: the two gradients must be added up.
    check_gradient(&[[1, 3, 4]], |t, x| t.add(x[0], x[0]));
}

#[test]
fn gradient_of_relu() {
    check_gradient(&[[1, 5, 6]], |t, x| t.relu(x[0]));
}

#[test]
fn gradient_of_rmsnorm() {
    check_gradient(&[[2, 3, 8]], |t, x| t.rmsnorm(x[0]));
}

#[test]
fn gradient_of_softmax() {
    check_gradient(&[[2, 6, 6]], |t, x| t.softmax(x[0], 0.5, 0));
}

#[test]
fn gradient_of_embed() {
    check_gradient(&[[1, 5, 4]], |t, x| {
        let ids = t.gpu.ids(&[3, 0, 3, 1]);
        t.embed(x[0], &ids)
    });
}

#[test]
fn gradient_of_heads() {
    check_gradient(&[[1, 6, 8]], |t, x| t.split_heads(x[0], 2, 4));
    check_gradient(&[[8, 3, 2]], |t, x| t.merge_heads(x[0], 4));
}

#[test]
fn gradient_of_cross_entropy() {
    check_gradient(&[[1, 4, 7]], |t, x| {
        let targets = t.gpu.ids(&[2, 6, PADDING, 0]);
        t.cross_entropy(x[0], &targets)
    });
}

/// The whole model at once: nudge weights in every tensor.
#[test]
fn gradient_of_the_model() {
    let gpu = Gpu::new();
    let mut model = Model::new(&gpu, SMALL, 3);
    // Larger weights than at the start of training, so that the slopes are easy to measure.
    for weight in &mut model.weights {
        let data: Vec<f32> = gpu.read(weight).iter().map(|x| x * 10.0).collect();
        *weight = gpu.tensor(&data, weight.shape);
    }
    let poems = [vec![5, 9, 5, 80, 33, 2, 1], vec![7; 16]];
    let poems: Vec<&Vec<u32>> = poems.iter().collect();
    let mut tape = Tape::new(&gpu);
    let (loss, _) = forward_loss(&mut tape, &model, &poems);
    let seed = tape.value(loss);
    tape.backward(loss, seed);
    let grads: Vec<Vec<f32>> =
        (0..model.weights.len()).map(|i| gpu.read(tape.nodes[i].grad.as_ref().unwrap())).collect();
    for (i, grad) in grads.iter().enumerate() {
        // The weight with the steepest slope: the clearest signal above rounding.
        let at = (0..grad.len()).max_by(|&a, &b| grad[a].abs().total_cmp(&grad[b].abs())).unwrap();
        let original = model.weights[i].clone();
        let mut loss_at = |nudge: f32| {
            let mut data = gpu.read(&original);
            data[at] += nudge;
            model.weights[i] = gpu.tensor(&data, original.shape);
            let mut tape = Tape::new(&gpu);
            let (loss, _) = forward_loss(&mut tape, &model, &poems);
            total(&gpu, &tape.value(loss))
        };
        let measured = ((loss_at(0.002) - loss_at(-0.002)) / 0.004) as f32;
        model.weights[i] = original;
        assert!(
            (measured - grad[at]).abs() < 0.03 * grad[at].abs(),
            "tensor {i}: {measured} and {}",
            grad[at]
        );
    }
}

/// Both kernels, in all four transpositions, against three plain loops on the CPU.
#[test]
fn matmul_matches_the_cpu() {
    let gpu = Gpu::new();
    let mut rng = Rng(11);
    for (batch, rows, cols, inner) in [(1, 1, 1, 1), (3, 5, 7, 9), (2, 32, 64, 40), (1, 96, 32, 8)] {
        let (a, b) = (numbers(&mut rng, batch * rows * inner), numbers(&mut rng, batch * inner * cols));
        let mut expected = vec![0.0; batch * rows * cols];
        for n in 0..batch {
            for i in 0..rows {
                for j in 0..cols {
                    for k in 0..inner {
                        expected[(n * rows + i) * cols + j] +=
                            a[(n * rows + i) * inner + k] * b[(n * inner + k) * cols + j];
                    }
                }
            }
        }
        let flip = |data: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            let cell = |n, i, j| data[(n * rows + j) * cols + i];
            (0..batch * rows * cols).map(|x| cell(x / rows / cols, x / rows % cols, x % rows)).collect()
        };
        for (flip_a, flip_b, tiled) in (0..8).map(|i| (i & 1 > 0, i & 2 > 0, i & 4 > 0)) {
            gpu.tiled.set(tiled);
            let x = if flip_a {
                gpu.tensor(&flip(&a, rows, inner), [batch, inner, rows])
            } else {
                gpu.tensor(&a, [batch, rows, inner])
            };
            let y = if flip_b {
                gpu.tensor(&flip(&b, inner, cols), [batch, cols, inner])
            } else {
                gpu.tensor(&b, [batch, inner, cols])
            };
            close(&gpu.read(&gpu.matmul(&x, flip_a, &y, flip_b)), &expected, 1e-4);
        }
    }
}

fn scores(gpu: &Gpu, model: &Model, tokens: &[u32]) -> Vec<f32> {
    let mut tape = Tape::new(gpu);
    let out = model.forward(&mut tape, &gpu.ids(tokens), 1, None);
    gpu.read(&tape.value(out))
}

/// Changing a character must not change any score before it, and must change its own.
#[test]
fn no_peeking_at_the_future() {
    let gpu = Gpu::new();
    let model = Model::new(&gpu, SMALL, 5);
    let tokens: Vec<u32> = (0..16).map(|i| i * 5 + 1).collect();
    let before = scores(&gpu, &model, &tokens);
    for at in 0..16 {
        let mut changed = tokens.clone();
        changed[at] = 90;
        let after = scores(&gpu, &model, &changed);
        let edge = at * SMALL.vocab;
        assert_eq!(before[..edge], after[..edge]);
        assert_ne!(before[edge..edge + SMALL.vocab], after[edge..edge + SMALL.vocab]);
    }
}

/// Teach one small batch by heart. Returns the model and its poems.
fn overfit(gpu: &Gpu) -> (Model, Vec<Vec<u32>>, f64) {
    let mut rng = Rng(2);
    // Different first characters, so that every later character can be known for sure.
    let poems: Vec<Vec<u32>> = (0..8)
        .map(|i| {
            (0..10 + i % 3).map(|j| if j == 0 { i + 1 } else { 1 + (rng.next_u64() % 95) as u32 }).collect()
        })
        .collect();
    let model = Model::new(gpu, SMALL, 1);
    let mut optimizer = AdamW::new(gpu, &model);
    // The first character is a free choice among eight: leave it out of the loss.
    let (inputs, mut targets) = batch(&poems.iter().collect::<Vec<_>>(), SMALL.context);
    targets.iter_mut().step_by(SMALL.context).for_each(|t| *t = PADDING);
    let counted = targets.iter().filter(|&&t| t != PADDING).count();
    let mut average = f64::MAX;
    for _ in 0..400 {
        let mut tape = Tape::new(gpu);
        let (inputs, targets) = (gpu.ids(&inputs), gpu.ids(&targets));
        let scores = model.forward(&mut tape, &inputs, poems.len(), None);
        let loss = tape.cross_entropy(scores, &targets);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        optimizer.step(&tape, &model, 3e-3, counted);
        average = total(gpu, &tape.value(loss)) / counted as f64;
    }
    (model, poems, average)
}

#[test]
fn one_small_batch_can_be_learned_by_heart() {
    let gpu = Gpu::new();
    let (model, poems, loss) = overfit(&gpu);
    println!("loss after 400 steps on one batch: {loss:.5}");
    assert!(loss < 0.01, "{loss}");
    // Given the first character, it recites the rest and knows where to stop.
    for poem in &poems {
        assert_eq!(&write_poem(&gpu, &model, &poem[..1], 0.1, &mut Rng(1), |_| ()), poem);
    }
}

/// Writing with the cache must give the same scores and the same text as reading
/// everything again for every character.
#[test]
fn cache_changes_nothing() {
    let gpu = Gpu::new();
    let (model, _, _) = overfit(&gpu);
    let tokens = [END, 3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46];
    let full = scores(&gpu, &model, &tokens);
    let mut cache = vec![None; SMALL.layers];
    let mut pieces = vec![];
    for piece in [&tokens[..5], &tokens[5..6], &tokens[6..9], &tokens[9..10], &tokens[10..]] {
        let mut tape = Tape::new(&gpu);
        let out = model.forward(&mut tape, &gpu.ids(piece), 1, Some(&mut cache));
        pieces.extend(gpu.read(&tape.value(out)));
    }
    close(&pieces, &full, 1e-4);

    for seed in 0..20 {
        let cached = write_poem(&gpu, &model, &[4], 1.5, &mut Rng(seed), |_| ());
        let (mut plain, mut rng) = (vec![4], Rng(seed));
        while plain.len() < SMALL.context {
            let all = scores(&gpu, &model, &[&[END], &plain[..]].concat());
            match sample(&all[all.len() - SMALL.vocab..], 1.5, &mut rng) {
                END => break,
                next => plain.push(next),
            }
        }
        assert_eq!(cached, plain);
    }
}

/// At temperature 0 the likeliest character is taken, whatever the luck.
#[test]
fn temperature_zero_takes_the_likeliest() {
    for seed in 0..50 {
        assert_eq!(sample(&[0.5, -1.0, 2.0, 1.9], 0.0, &mut Rng(seed)), 2);
    }
}

#[test]
fn batches_line_up() {
    let (inputs, targets) = batch(&[&vec![7, 8], &vec![1, 2, 3, 4]], 4);
    assert_eq!(inputs, [END, 7, 8, END, END, 1, 2, 3]);
    assert_eq!(targets, [7, 8, END, PADDING, 1, 2, 3, 4]);
}

#[test]
fn held_out_poems_share_no_line_with_training() {
    let vocab = Vocab::load();
    let (train, val) = (load_poems("data/train.txt", &vocab), load_poems("data/val.txt", &vocab));
    let comma = vocab.encode("，").unwrap()[0];
    let stop = vocab.encode("。").unwrap()[0];
    let lines = |poems: &[Vec<u32>]| -> HashSet<Vec<u32>> {
        poems
            .iter()
            .flat_map(|p| p.split(|&c| c == comma || c == stop))
            .filter(|l| !l.is_empty())
            .map(<[u32]>::to_vec)
            .collect()
    };
    assert!(val.len() > 1000 && train.len() > 10 * val.len());
    assert!(lines(&train).is_disjoint(&lines(&val)));
}

#[test]
fn a_saved_model_comes_back_the_same() {
    let gpu = Gpu::new();
    let model = Model::new(&gpu, SMALL, 9);
    let path = std::env::temp_dir().join(format!("nano-tensa-{}.bin", std::process::id()));
    let path = path.to_str().unwrap();
    model.save(&gpu, path).unwrap();
    let loaded = Model::load(&gpu, path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(loaded.config, SMALL);
    let poems = [vec![1, 2, 3]];
    assert_eq!(evaluate(&gpu, &model, &poems), evaluate(&gpu, &loaded, &poems));
    let read = |weights: &[Tensor]| weights.iter().flat_map(|w| gpu.read(w)).collect::<Vec<f32>>();
    assert_eq!(read(&model.weights), read(&loaded.weights));
}
