//! Episode 16: the parts joined, a new kernel, and a model of another family. No test needs a model file.

use nano_tensa::chat::{Turn, ends, page};
use nano_tensa::crowd::{self, Memory, Passes};
use nano_tensa::data::Rng;
use nano_tensa::dice::Dice;
use nano_tensa::four;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::json::Json;
use nano_tensa::model::{Config, Habits, Model, Parts};
use nano_tensa::replay::Change;
use nano_tensa::serve::Piece;
use nano_tensa::small;
use nano_tensa::tape::{Tape, Var};
use nano_tensa::together;
use nano_tensa::train::total;
use nano_tensa::tune::{Example, Plan, Tuner, gather, teach};
use nano_tensa::weights::Weights;
use nano_tensa::words::Words;

const FUSES: [Fuse; 4] = [Fuse::Off, Fuse::Alone, Fuse::Chains, Fuse::Best];
const TINY: Config = Config {
    vocab: 96,
    context: 512,
    dim: 32,
    heads: 4,
    layers: 2,
    parts: Parts::Open { key_heads: 2, head_width: 16, wide: 64, slowest: 10_000.0, habits: Habits::QWEN3 },
};
const OTHER: Config = Config {
    parts: Parts::Open { key_heads: 2, head_width: 16, wide: 64, slowest: 10_000.0, habits: Habits::ERNIE },
    ..TINY
};

fn numbers(count: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..count).map(|_| rng.normal()).collect()
}

fn close(what: &str, a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "{what}, at {i}: {x} and {y}");
    }
}

/// Larger weights than at the start of training: a model that has something to say.
fn lively(gpu: &Gpu, config: Config, times: f32) -> Model {
    let mut model = Model::new(gpu, config, 3);
    for weight in &mut model.weights {
        // What BF16 cannot hold is cut off, as in the files of open models.
        let numbers: Vec<f32> = gpu.read(weight).iter().map(|x| four::bf16(x * times)).collect();
        *weight = gpu.tensor(&numbers, weight.shape);
    }
    model
}

// ---------- a new kernel: drop ----------

/// The slow, plain version: the definition, number by number.
fn dropped(x: &[f32], Dice { keep, seed }: Dice) -> Vec<f32> {
    let stir = |x: u32| {
        let x = (x ^ x >> 16).wrapping_mul(0x7feb352d);
        let x = (x ^ x >> 15).wrapping_mul(0x846ca68b);
        x ^ x >> 16
    };
    let stays = |i: usize| ((stir(i as u32 ^ stir(seed)) >> 8) as f64 / 2f64.powi(24)) < keep as f64;
    x.iter().enumerate().map(|(i, &x)| if stays(i) { (x as f64 / keep as f64) as f32 } else { 0.0 }).collect()
}

fn on_tape<T>(gpu: &Gpu, dice: Dice, work: impl FnOnce(&mut Tape) -> T) -> T {
    let mut tape = Tape::new(gpu);
    tape.dice = Some(dice);
    work(&mut tape)
}

#[test]
fn drop_is_what_the_definition_says() {
    let shape = [2, 37, 64];
    let x = numbers(2 * 37 * 64, 1);
    for fuse in FUSES {
        let gpu = Gpu::new();
        gpu.fuse.set(fuse);
        for (keep, seed) in [(0.9, 0), (0.5, 7), (1.0, 3), (0.1, u32::MAX - 1)] {
            let dice = Dice { keep, seed };
            on_tape(&gpu, dice, |tape| {
                let a = tape.input("x", &gpu.tensor(&x, shape));
                let once = tape.drop(a);
                let twice = tape.drop(a);
                let [once, twice] = [once, twice].map(|y| gpu.read(&tape.value(y)));
                close(&format!("{fuse:?}"), &once, &dropped(&x, dice), 1e-6);
                let next = Dice { seed: seed.wrapping_add(1), keep };
                close("the second throw takes the next seed", &twice, &dropped(&x, next), 1e-6);
            });
        }
    }
}

#[test]
fn drop_keeps_the_share_and_the_sum() {
    let (gpu, count) = (Gpu::new(), 1 << 20);
    let ones = gpu.tensor(&vec![1.0; count], [1, 1 << 10, 1 << 10]);
    for (keep, seed) in [(0.95, 1), (0.95, 2), (0.5, 3), (0.1, 4096)] {
        let y = on_tape(&gpu, Dice { keep, seed }, |tape| {
            let a = tape.input("x", &ones);
            let y = tape.drop(a);
            gpu.read(&tape.value(y))
        });
        let stayed = y.iter().filter(|&&y| y != 0.0).count() as f64 / count as f64;
        let mean = y.iter().map(|&y| y as f64).sum::<f64>() / count as f64;
        // Five times the spread that so many honest dice have.
        let spread = 5.0 * (keep as f64 * (1.0 - keep as f64) / count as f64).sqrt();
        assert!((stayed - keep as f64).abs() < spread, "{stayed} stayed, not {keep}");
        assert!((mean - 1.0).abs() < spread / keep as f64, "the mean went from 1 to {mean}");
    }
}

/// Between a norm and a product, on the way there and on the way back: against slopes that were measured.
#[test]
fn gradient_of_drop() {
    let shapes = [[1, 5, 16], [1, 1, 16], [1, 7, 16]];
    let inputs = shapes.map(|[_, rows, cols]| numbers(rows * cols, rows as u64));
    let weights = numbers(5 * 7, 9);
    for fuse in FUSES {
        let gpu = Gpu::new();
        gpu.fuse.set(fuse);
        let run = |inputs: &[Vec<f32>; 3]| {
            on_tape(&gpu, Dice { keep: 0.6, seed: 5 }, |tape| {
                let vars: Vec<Var> =
                    (0..3).map(|n| tape.input("x", &gpu.tensor(&inputs[n], shapes[n]))).collect();
                let even = tape.rmsnorm(vars[0]);
                let even = tape.multiply(even, vars[1]);
                let some = tape.drop(even);
                let y = tape.matmul(some, vars[2], true);
                tape.backward(y, gpu.tensor(&weights, [1, 5, 7]));
                let grads: Vec<Vec<f32>> =
                    vars.iter().map(|&x| gpu.read(tape.nodes[x].grad.as_ref().unwrap())).collect();
                let y = gpu.read(&tape.value(y));
                (y.iter().zip(&weights).map(|(&y, &w)| y as f64 * w as f64).sum::<f64>(), grads)
            })
        };
        let (_, grads) = run(&inputs);
        for (which, input) in inputs.iter().enumerate() {
            let slope = |i: usize| {
                let [up, down] = [0.01, -0.01].map(|nudge| {
                    let mut nudged = inputs.clone();
                    nudged[which][i] += nudge;
                    run(&nudged).0
                });
                ((up - down) / 0.02) as f32
            };
            let slopes: Vec<f32> = (0..input.len()).map(slope).collect();
            close(&format!("{fuse:?}, input {which}"), &grads[which], &slopes, 5e-3);
        }
    }
}

#[test]
fn drop_joins_the_steps_before_it() {
    let gpu = Gpu::new();
    on_tape(&gpu, Dice { keep: 0.5, seed: 1 }, |tape| {
        let x = tape.input("x", &gpu.tensor(&numbers(320, 1), [1, 10, 32]));
        let w = tape.input("w", &gpu.tensor(&numbers(32, 2), [1, 1, 32]));
        let even = tape.rmsnorm(x);
        let even = tape.multiply(even, w);
        let y = tape.drop(even);
        let y = tape.value(y);
        gpu.read(&y);
    });
    let names: Vec<String> = gpu.shelf().iter().map(|(shape, _)| shape.name()).collect();
    assert_eq!(names, ["rmsnorm+multiply+drop"]);
}

/// A recording keeps everything as it was, the dice too, unless somebody hands it new ones.
#[test]
fn a_recording_throws_new_dice() {
    let gpu = Gpu::new();
    let x = numbers(256, 1);
    let there = gpu.tensor(&x, [1, 4, 64]);
    let throw = |seed: u32| {
        on_tape(&gpu, Dice { keep: 0.5, seed }, |tape| {
            let a = tape.input("x", &there);
            let y = tape.drop(a);
            tape.value(y)
        })
    };
    let (y, recording) = gpu.record(|| throw(1));
    let first = gpu.read(&y);
    let dice = gpu.ids(&[2, 0.5f32.to_bits()]);
    let change = Change { tensors: &[(&recording.uploads[0], &dice)], ..Change::default() };
    gpu.play(&recording, &change).unwrap();
    let second = gpu.read(&y);
    assert_ne!(first, second);
    close("played with seed 2", &second, &dropped(&x, Dice { keep: 0.5, seed: 2 }), 1e-6);
}

#[test]
fn nothing_is_dropped_unless_somebody_asks() {
    let gpu = Gpu::new();
    let mut tape = Tape::new(&gpu);
    let x = tape.input("x", &gpu.tensor(&[1.0, 2.0], [1, 1, 2]));
    assert_eq!(tape.drop(x), x);
}

// ---------- the parts joined ----------

/// A pass for people who each read a few tokens, with their blocks scattered.
fn pass(texts: &[Vec<u32>], read: &mut [usize], counts: &[usize]) -> Vec<Piece> {
    let (mut pass, mut scores) = (vec![], 0);
    for (i, &count) in counts.iter().enumerate().filter(|(_, count)| **count > 0) {
        let tokens = texts[i][read[i]..read[i] + count].to_vec();
        let blocks =
            (0..(read[i] + count).div_ceil(64)).map(|b| (7 * (b * texts.len() + i) + 3) % 19).collect();
        let (id, start, wanted) = (i as u64, read[i], count.min(1));
        pass.push(Piece { id, tokens, start, blocks, guesses: 0, wanted, scores });
        scores += wanted;
        read[i] += count;
    }
    pass
}

#[test]
fn a_played_pass_is_the_same_bit_for_bit() {
    let gpu = Gpu::new();
    let texts: Vec<Vec<u32>> =
        (0..3).map(|n| (0..200).map(|i| (i * i * (n + 3) + n) % 96).collect()).collect();
    for config in [TINY, OTHER] {
        let plain = lively(&gpu, config, 12.0);
        let mut weights = vec![];
        for weight in &plain.weights {
            weights.push(match weight.shape {
                [_, 1, _] => weight.clone(),
                shape => gpu.four(&four::squeeze(&gpu.read(weight), shape[2]), shape),
            });
        }
        for model in [plain, Model { config, weights }] {
            let [plain, played] = [0, 1].map(|_| Memory::new(&gpu, &config, 19));
            let (mut passes, mut read) = (Passes::default(), [0; 3]);
            // Alike and not alike, people who come and go, a long stretch, and a new block in the middle.
            let counts =
                [[60, 3, 9], [1, 1, 1], [1, 1, 1], [1, 2, 1], [1, 1, 1], [1, 0, 1], [0, 1, 1], [2, 1, 1]];
            for counts in counts.iter().chain(&[[1, 1, 1]; 12]) {
                let pass = pass(&texts, &mut read, counts);
                let right = gpu.read(&crowd::forward(&gpu, &model, &plain, &pass).unwrap());
                let got = gpu.read(&passes.forward(&gpu, &model, &played, &pass).unwrap());
                let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                assert!(bits(&right) == bits(&got), "{counts:?}");
            }
            // [1, 1, 1], [1, 2, 1] with [2, 1, 1], and two people: three shapes. The stretch is never recorded.
            assert_eq!((passes.recorded, passes.played), (3, 16));
        }
    }
}

/// A crowd that is served by a model with a small part beside it.
#[test]
fn a_crowd_hears_the_small_part() {
    let gpu = Gpu::new();
    let mut model = lively(&gpu, TINY, 12.0);
    small::attach(&gpu, &mut model, &small::PLACES, 4, 2.0, 5);
    let with_b = |weight: &mut Tensor| {
        if let Some(pair) = weight.beside.take() {
            let b = gpu.tensor(&numbers(pair.b.len(), 8), pair.b.shape);
            weight.beside = Some(small::Pair::new(&gpu, pair.a.clone(), b, pair.scale).into());
        }
    };
    model.weights.iter_mut().for_each(with_b);
    let mut pressed = Model { config: TINY, weights: model.weights.clone() };
    for weight in pressed.weights.iter_mut().filter(|weight| weight.shape[1] > 1) {
        let beside = weight.beside.take();
        *weight = gpu.four(&four::squeeze(&gpu.read(weight), weight.shape[2]), weight.shape);
        weight.beside = beside;
    }
    let texts: Vec<Vec<u32>> = (0..3).map(|n| (0..40).map(|i| (i * 5 + n * n) % 96).collect()).collect();
    for model in [model, pressed] {
        let (memory, mut read) = (Memory::new(&gpu, &TINY, 19), [0; 3]);
        for counts in [[5, 2, 7], [1, 1, 1], [1, 6, 1]] {
            let pass = pass(&texts, &mut read, &counts);
            let got = gpu.read(&crowd::forward(&gpu, &model, &memory, &pass).unwrap());
            for (i, got) in got.chunks(TINY.vocab).enumerate() {
                let mut tape = Tape::new(&gpu);
                let scores = model.forward(&mut tape, &gpu.ids(&texts[i][..read[i]]), 1, None);
                let alone = gpu.read(&tape.finish(scores));
                close(&format!("person {i}"), got, &alone[alone.len() - TINY.vocab..], 2e-4);
            }
        }
    }
}

fn examples(count: usize) -> Vec<Example> {
    let mut rng = Rng(1);
    let one = |n: usize| {
        let tokens = (0..8 + n % 5).map(|_| 1 + (rng.next_u64() % 95) as u32).collect();
        Example { tokens, asked: 3 + n % 3 }
    };
    (0..count).map(one).collect()
}

const PLAN: Plan =
    Plan { steps: 60, batch: 4, portion: 2, rate: 0.02, climb: 5, every: 60, seed: 1, keep: 1.0 };

/// 16 bits for the frozen weights lose nothing, 16 bits for the rows a little: the gradients stay near those of 32.
#[test]
fn teaching_with_16_bits() {
    let gpu = Gpu::new();
    let (mut model, all) = (lively(&gpu, TINY, 50.0), examples(4));
    small::attach(&gpu, &mut model, &small::PLACES, 4, 2.0, 5);
    let before: Vec<Vec<f32>> = model.weights.iter().map(|w| gpu.read(w)).collect();
    let some: Vec<&Example> = all.iter().collect();
    let [wide, half] = [false, true].map(|half| {
        if half {
            together::narrow(&gpu, &mut model);
        }
        let found = gather(&gpu, &model, &some, 4);
        (found.loss, found.grads.iter().map(|grad| gpu.read(grad)).collect::<Vec<_>>())
    });
    assert!((wide.0 - half.0).abs() < 0.01 * wide.0, "{} and {}", wide.0, half.0);
    let length = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>().sqrt();
    let both = || wide.1.iter().flatten().zip(half.1.iter().flatten()).map(|(&a, &b)| (a as f64, b as f64));
    let share = length(&mut both().map(|(a, b)| a - b)) / length(&mut both().map(|(a, _)| a));
    assert!(share > 0.0 && share < 0.02, "the gradients differ by {share}");

    let mut tuner = Tuner::new(&gpu, &model);
    let mut losses = vec![];
    teach(&gpu, &model, &mut tuner, &all, &PLAN, 60, |line| losses.push(line.loss));
    assert!(losses[59] < 0.5 * losses[0], "from {} to {}", losses[0], losses[59]);
    together::widen(&gpu);
    for (weight, before) in model.weights.iter().zip(before) {
        let now = if weight.narrow.is_some() { gpu.read(&gpu.widened(weight)) } else { gpu.read(weight) };
        assert!(now == before, "a frozen weight has moved");
    }
}

/// 4-bit weights are opened just before they are needed. If all of them were opened at the start, teaching beside them
/// would take more memory than teaching beside FP32.
#[test]
fn weights_are_opened_late() {
    let gpu = Gpu::new();
    let config = Config { layers: 8, ..TINY };
    let mut model = lively(&gpu, config, 12.0);
    let mut opened = 0;
    for weight in model.weights.iter_mut().filter(|weight| weight.shape[1] > 1) {
        opened += weight.bytes();
        *weight = gpu.four(&four::squeeze(&gpu.read(weight), weight.shape[2]), weight.shape);
    }
    let tokens: Vec<u32> = (0..8).collect();
    let (_, recording) = gpu.record(|| {
        let mut tape = Tape::new(&gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&tokens), 1, None);
        tape.finish(scores)
    });
    assert!(recording.bytes < opened / 2, "{} bytes, and all weights are {opened}", recording.bytes);
}

/// While some of its input is dropped the small part still learns, and the seeds go on from step to step.
#[test]
fn teaching_with_dice() {
    let gpu = Gpu::new();
    let all = examples(4);
    let run = |keep: f32| {
        let mut model = lively(&gpu, TINY, 50.0);
        small::attach(&gpu, &mut model, &small::PLACES, 4, 2.0, 5);
        let mut losses = vec![];
        teach(&gpu, &model, &mut Tuner::new(&gpu, &model), &all, &Plan { keep, ..PLAN }, 60, |line| {
            losses.push(line.loss)
        });
        losses
    };
    let [all_of_it, most] = [1.0, 0.9].map(run);
    assert_ne!(all_of_it[1..], most[1..]);
    assert!(most[59] < 0.6 * most[0], "from {} to {}", most[0], most[59]);
}

/// From memory to memory: the same bytes as through two files.
#[test]
fn pressed_in_memory_as_through_files() {
    let gpu = Gpu::new();
    let wide = numbers(37 * 64, 2);
    assert_eq!(together::squeeze(&wide, 64), four::squeeze(&wide, 64));
    let few = numbers(3 * 32, 3);
    assert_eq!(together::squeeze(&few, 32), four::squeeze(&few, 32));

    let folder = std::env::temp_dir().join(format!("nano-tensa-together-{}", std::process::id()));
    let place = |name: &str| folder.join(name).to_str().unwrap().to_string();
    let [from, whole, pressed] = ["from", "whole", "pressed"].map(place);
    std::fs::create_dir_all(&from).unwrap();
    let config = r#"{"model_type":"qwen3","tie_word_embeddings":true,"rms_norm_eps":1e-06,"hidden_act":"silu",
        "vocab_size":96,"max_position_embeddings":512,"hidden_size":32,"num_attention_heads":4,"num_hidden_layers":2,
        "num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"rope_theta":10000.0}"#;
    std::fs::write(format!("{from}/config.json"), config).unwrap();
    std::fs::write(format!("{from}/tokenizer.json"), "{}").unwrap();
    assert_eq!(Config::open(&format!("{from}/config.json")).unwrap(), TINY);

    let mut model = lively(&gpu, TINY, 12.0);
    small::attach(&gpu, &mut model, &small::PLACES, 4, 2.0, 5);
    teach(&gpu, &model, &mut Tuner::new(&gpu, &model), &examples(4), &PLAN, 3, |_| ());
    small::save_model(&gpu, &small::fold_all(&gpu, &model), &from, &whole, false).unwrap();
    four::convert(&whole, &pressed).unwrap();
    let file = Weights::open(&format!("{pressed}/model.safetensors")).unwrap();

    together::narrow(&gpu, &mut model); // folding a 16-bit weight must give the same
    together::widen(&gpu);
    let model = together::press(&gpu, model);
    for ((name, _), weight) in TINY.layout().iter().zip(&model.weights) {
        assert!(weight.beside.is_none() && weight.narrow.is_none());
        if weight.four {
            let bytes = [file.bytes(name).unwrap(), file.bytes(&format!("{name}.scales")).unwrap()].concat();
            assert!(gpu.bytes(weight) == bytes, "{name}");
        } else {
            assert_eq!(gpu.read(weight), file.read(name).unwrap(), "{name}");
        }
    }
    // What is pressed already stays the very same memory.
    let again = together::press(&gpu, Model { config: TINY, weights: model.weights.clone() });
    assert!(again.weights.iter().zip(&model.weights).all(|(a, b)| a.is(b)));
    std::fs::remove_dir_all(folder).unwrap();
}

// ---------- a model of another family ----------

fn reference() -> Json {
    Json::parse(include_str!("../lessons/16/reference.json")).unwrap()
}

fn list(json: &Json) -> Vec<f32> {
    json.list().iter().map(|x| x.number().unwrap() as f32).collect()
}

fn ids(json: &Json) -> Vec<u32> {
    json.list().iter().map(|x| x.number().unwrap() as u32).collect()
}

/// The settings as a file, as the family writes them.
fn settings(name: &str, change: impl Fn(String) -> String) -> Result<Config, String> {
    let json = reference();
    let one = |(name, value): (&String, &Json)| match value {
        Json::Number(n) => format!("{name:?}:{n}"),
        Json::Bool(b) => format!("{name:?}:{b}"),
        Json::Text(text) => format!("{name:?}:{text:?}"),
        _ => format!("{name:?}:null"),
    };
    let text = json["config"].object().unwrap().iter().map(one).collect::<Vec<_>>().join(",");
    let path = std::env::temp_dir().join(format!("nano-tensa-{}-{name}.json", std::process::id()));
    std::fs::write(&path, change(format!("{{{text}}}"))).unwrap();
    let config = Config::open(path.to_str().unwrap()).map_err(|e| e.to_string());
    std::fs::remove_file(path).unwrap();
    config
}

/// The tiny model of lessons/16/reference.py: number i of all its weights is a fixed fraction.
fn tiny_ernie(gpu: &Gpu, config: Config) -> Model {
    let json = reference();
    let layout = config.layout();
    let mut weights = vec![None; layout.len()];
    let mut at = 0u64;
    for name in json["order"].list() {
        let name = name.text().unwrap();
        let place = layout.iter().position(|(ours, _)| ours == name).expect(name);
        let shape = layout[place].1;
        let one = |i: u64| {
            let x = (i * 2654435761 % (1 << 32)) as f64 / 2f64.powi(32) - 0.5;
            let scale = if name.contains("embed") { 0.05 } else { 0.4 };
            (if name.contains("norm") { 1.0 + x } else { x * scale }) as f32
        };
        let count = shape.iter().product::<usize>() as u64;
        weights[place] = Some(gpu.tensor(&(at..at + count).map(one).collect::<Vec<f32>>(), shape));
        at += count;
    }
    Model {
        config,
        weights: weights.into_iter().map(|w| w.expect("a weight that the file does not have")).collect(),
    }
}

#[test]
fn the_other_family_matches_transformers() {
    let json = reference();
    let config = settings("match", |text| text).unwrap();
    let Parts::Open { habits, .. } = config.parts else { panic!() };
    assert_eq!(habits, Habits { floor: 1e-3, ..Habits::ERNIE });
    let tokens = ids(&json["ids"]);
    for fuse in FUSES {
        let gpu = Gpu::new();
        gpu.fuse.set(fuse);
        let model = tiny_ernie(&gpu, config);
        let mut tape = Tape::new(&gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&tokens), 1, None);
        let last = gpu.read(&tape.value(scores)).split_off(19 * config.vocab);
        close(&format!("{fuse:?}, scores"), &last, &list(&json["last_scores"]), 2e-5);
        let mut targets = tokens[1..].to_vec();
        targets.push(nano_tensa::data::PADDING);
        let loss = tape.cross_entropy(scores, &gpu.ids(&targets));
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        let loss = total(&gpu, &tape.value(loss));
        assert!((loss - json["loss"].number().unwrap()).abs() < 1e-3, "{fuse:?}: loss {loss}");
        for (i, (name, _)) in config.layout().iter().enumerate() {
            let ours = gpu.read(tape.nodes[i].grad.as_ref().unwrap());
            close(&format!("{fuse:?}, {name}"), &ours[..8], &list(&json["gradient_starts"][&name[..]]), 2e-4);
        }
    }
}

#[test]
fn a_model_with_unknown_habits_is_refused() {
    assert!(settings("fine", |text| text).is_ok());
    for (n, (right, wrong)) in [
        ("\"ernie4_5\"", "\"gemma3\""),
        ("\"use_bias\":false", "\"use_bias\":true"),
        ("\"silu\"", "\"gelu\""),
        ("\"tie_word_embeddings\":true", "\"tie_word_embeddings\":false"),
        ("\"rope_scaling\":null", "\"rope_scaling\":8"),
    ]
    .into_iter()
    .enumerate()
    {
        let read = settings(&format!("odd-{n}"), |text| {
            assert!(text.contains(right));
            text.replace(right, wrong)
        });
        assert!(read.is_err(), "{wrong} was accepted");
    }
}

/// Neighbours are turned, forward and back, whatever the length of the text.
#[test]
fn neighbours_turn_by_the_definition() {
    let (stack, chars, width) = (3, 5, 8);
    let x = numbers(stack * chars * width, 4);
    let gpu = Gpu::new();
    let turns = nano_tensa::model::angles(&gpu, 11, chars, width, 50.0);
    let mut right = vec![];
    for (row, points) in x.chunks(width).enumerate() {
        for (j, point) in points.chunks(2).enumerate() {
            let angle = (11 + row % chars) as f64 / 50f64.powf(2.0 * j as f64 / width as f64);
            let (sin, cos) = angle.sin_cos();
            let [a, b] = [point[0] as f64, point[1] as f64];
            right.extend([(a * cos - b * sin) as f32, (a * sin + b * cos) as f32]);
        }
    }
    let mut tape = Tape::new(&gpu);
    let a = tape.input("x", &gpu.tensor(&x, [stack, chars, width]));
    let y = tape.turn(a, &turns, true);
    close("turned", &gpu.read(&tape.value(y)), &right, 1e-5);
    // A turn changes no length, so turning the result back is the gradient of half its square: x itself.
    tape.backward(y, tape.value(y));
    close("turned back", &gpu.read(tape.nodes[a].grad.as_ref().unwrap()), &x, 1e-5);
}

#[test]
fn a_tokenizer_that_starts_from_characters() {
    let words = Words::open("lessons/16/tiny_tokenizer.json").unwrap();
    let json = reference();
    for case in json["texts"].list() {
        let text = case["text"].text().unwrap();
        let ids = ids(&case["ids"]);
        assert_eq!(words.encode(text), ids, "{text:?}");
        assert_eq!(String::from_utf8(words.decode(&ids)).unwrap(), text.replace('▁', " "));
    }
    for case in json["pages"].list() {
        let who = |turn: &Json| {
            ["system", "user", "assistant"]
                .into_iter()
                .find(|who| turn.list()[0].text() == Some(who))
                .unwrap()
        };
        let turns: Vec<Turn> = case["turns"]
            .list()
            .iter()
            .map(|turn| (who(turn), turn.list()[1].text().unwrap().to_string()))
            .collect();
        assert_eq!(page(&words, &turns, false), ids(&case["ids"]), "{turns:?}");
    }
    assert_eq!(ends(&words)[0], words.mark("</s>"));
}
