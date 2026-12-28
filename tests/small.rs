//! The small part beside frozen weights: against the pencil, against torch, against nudging, and against the engine
//! when it computes everything. No test needs a model file.

use nano_tensa::attention::Attention;
use nano_tensa::data::{PADDING, Rng};
use nano_tensa::four::squeeze;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::json::Json;
use nano_tensa::model::{Config, Habits, Model, Parts};
use nano_tensa::small::{self, Pair};
use nano_tensa::tape::Tape;
use nano_tensa::train::total;
use nano_tensa::tune::{Example, Plan, Tuner, batch, evaluate, gather, teach};
use std::rc::Rc;

const TINY: Config = Config {
    vocab: 96,
    context: 64,
    dim: 32,
    heads: 4,
    layers: 2,
    parts: Parts::Open { key_heads: 2, head_width: 12, wide: 64, slowest: 10_000.0, habits: Habits::QWEN3 },
};

fn close(a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "at {i}: {x} and {y}");
    }
}

fn numbers(json: &Json) -> Vec<f32> {
    json.list().iter().map(|x| x.number().unwrap() as f32).collect()
}

/// Texts of different length, the first few tokens of each are the question.
fn examples(count: usize, seed: u64) -> Vec<Example> {
    let mut rng = Rng(seed);
    let one = |n: usize| {
        let tokens = (0..8 + n % 5).map(|_| 1 + (rng.next_u64() % 95) as u32).collect();
        Example { tokens, asked: 3 + n % 3 }
    };
    (0..count).map(one).collect()
}

/// Larger weights than at the start of training: a model that has something to say.
fn lively(gpu: &Gpu, config: Config, times: f32) -> Model {
    let mut model = Model::new(gpu, config, 3);
    for weight in &mut model.weights {
        *weight = gpu.tensor(&gpu.read(weight).iter().map(|x| x * times).collect::<Vec<f32>>(), weight.shape);
    }
    model
}

fn tiny(gpu: &Gpu) -> Model {
    let mut model = lively(gpu, TINY, 8.0);
    small::attach(gpu, &mut model, &small::PLACES, 4, 2.0, 5);
    model
}

fn bits(gpu: &Gpu, tensors: &[Tensor]) -> Vec<Vec<u32>> {
    tensors.iter().map(|x| gpu.read(x).iter().map(|x| x.to_bits()).collect()).collect()
}

/// film/derivation-14.md, section 3.
#[test]
fn the_pencil_example() {
    let gpu = Gpu::new();
    let mut weight = gpu.tensor(&[1.0, 2.0, 0.0, 1.0], [1, 2, 2]);
    let [a, b] = [gpu.tensor(&[1.0, 1.0], [1, 1, 2]), gpu.tensor(&[0.5, -1.0], [1, 2, 1])];
    weight.beside = Some(Rc::new(Pair::new(&gpu, a, b, 2.0)));
    let mut tape = Tape::tuning(&gpu);
    let (x, w) = (tape.input("x", &gpu.tensor(&[3.0, 1.0], [1, 1, 2])), tape.input("weight", &weight));
    let y = tape.matmul(x, w, true);
    assert_eq!(gpu.read(&tape.value(y)), [9.0, -7.0]);
    tape.backward(y, gpu.tensor(&[1.0, 2.0], [1, 1, 2]));
    let grads: Vec<_> =
        tape.learned.iter().map(|&n| gpu.read(tape.nodes[n].grad.as_ref().unwrap())).collect();
    assert_eq!(grads, [vec![-9.0, -3.0], vec![8.0, 16.0]]);
    assert!(tape.nodes[w].grad.is_none() && tape.nodes[x].grad.is_none(), "nobody asked for these");
    let folded = small::fold(&gpu, &weight, weight.beside.as_ref().unwrap());
    assert_eq!(gpu.read(&folded), [2.0, 3.0, -2.0, -1.0]);
}

/// The tiny model of lessons/14/reference.py: loss and gradients by torch in 64 bits.
#[test]
fn loss_and_gradients_match_torch() {
    let json = Json::parse(include_str!("../lessons/14/reference.json")).unwrap();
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
    let texts = json["texts"].list().iter().map(|text| Example {
        tokens: numbers(&text["tokens"]).iter().map(|&x| x as u32).collect(),
        asked: text["asked"].number().unwrap() as usize,
    });
    let texts: Vec<Example> = texts.collect();
    let texts: Vec<&Example> = texts.iter().collect();
    let gpu = Gpu::new();
    for attention in [Attention::Best, Attention::Table, Attention::Stream] {
        for fuse in [Fuse::Off, Fuse::Best] {
            gpu.attention.set(attention);
            gpu.fuse.set(fuse);
            let layout = config.layout().into_iter();
            let mut weights: Vec<Tensor> = layout
                .map(|(name, shape)| gpu.tensor(&numbers(&json["weights"][&name[..]]), shape))
                .collect();
            let (rank, scale) =
                (json["rank"].number().unwrap() as usize, json["scale"].number().unwrap() as f32);
            let mut theirs = vec![];
            for (weight, (name, [_, out, inner])) in weights.iter_mut().zip(config.layout()) {
                let names = ["lora_A", "lora_B"].map(|x| name.replace("weight", &format!("{x}.weight")));
                if json["thin"][&names[0][..]] != Json::Null {
                    let [a, b] = [0, 1].map(|n| numbers(&json["thin"][&names[n][..]]));
                    let [a, b] = [gpu.tensor(&a, [1, rank, inner]), gpu.tensor(&b, [1, out, rank])];
                    weight.beside = Some(Rc::new(Pair::new(&gpu, a, b, scale)));
                    theirs.extend(names.map(|name| numbers(&json["grads"][&name[..]])));
                }
            }
            let mut model = Model { config, weights };
            for portion in [1, 2] {
                let found = gather(&gpu, &model, &texts, portion);
                close(&[found.loss as f32], &[json["loss"].number().unwrap() as f32], 1e-5);
                assert_eq!((found.counted, found.grads.len()), (6, 8));
                for (ours, theirs) in found.grads.iter().zip(&theirs) {
                    close(&gpu.read(ours), theirs, 1e-4);
                }
            }
            small::detach(&mut model);
            let mut tape = Tape::new(&gpu);
            let (loss, _) = nano_tensa::tune::forward_loss(&mut tape, &model, &texts);
            close(
                &[total(&gpu, &tape.finish(loss)) as f32],
                &[json["loss_without"].number().unwrap() as f32],
                1e-5,
            );
        }
    }
}

/// Nudge some numbers of A and B, and watch the loss.
#[test]
fn gradients_match_nudging() {
    let gpu = Gpu::new();
    let (mut model, all) = (tiny(&gpu), examples(4, 1));
    let all: Vec<&Example> = all.iter().collect();
    let mut rng = Rng(9);
    // B not at zero: then every gradient is worth looking at.
    for weight in &mut model.weights {
        weight.beside = weight.beside.take().map(|pair| {
            let mut random = |x: &Tensor| {
                gpu.tensor(&(0..x.len()).map(|_| 0.3 * rng.normal()).collect::<Vec<f32>>(), x.shape)
            };
            Rc::new(Pair::new(&gpu, random(&pair.a), random(&pair.b), pair.scale))
        });
    }
    let found = gather(&gpu, &model, &all, 4);
    let loss = |model: &Model| gather(&gpu, model, &all, 4).loss;
    let mut checked = 0;
    for (at, (weight, nth)) in (0..model.weights.len())
        .flat_map(|w| [(w, 0), (w, 1)])
        .filter(|(w, _)| model.weights[*w].beside.is_some())
        .enumerate()
    {
        let claimed = gpu.read(&found.grads[at]);
        let pair = model.weights[weight].beside.clone().unwrap();
        // The number with the largest gradient, and one at random.
        let largest =
            (0..claimed.len()).max_by(|&i, &j| claimed[i].abs().total_cmp(&claimed[j].abs())).unwrap();
        for i in [largest, at * 7 % claimed.len()] {
            let step = 0.01;
            let [up, down] = [step, -step].map(|nudge| {
                let mut thin = [gpu.read(&pair.a), gpu.read(&pair.b)];
                thin[nth][i] += nudge;
                let [a, b] = [gpu.tensor(&thin[0], pair.a.shape), gpu.tensor(&thin[1], pair.b.shape)];
                let mut weights = model.weights.clone();
                weights[weight].beside = Some(Rc::new(Pair::new(&gpu, a, b, pair.scale)));
                loss(&Model { config: model.config, weights })
            });
            let measured = ((up - down) / (2.0 * step as f64)) as f32;
            assert!(
                (measured - claimed[i]).abs() <= 0.02 * claimed[largest].abs() + 2e-3,
                "matrix {at}, number {i}: nudging says {measured}, the way back {}",
                claimed[i]
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 16);
}

/// What is left out on the way back must not have been needed.
#[test]
fn leaving_out_changes_nothing() {
    let gpu = Gpu::new();
    let (model, all) = (tiny(&gpu), examples(4, 1));
    // One step, so that B is no longer zero.
    let mut tuner = Tuner::new(&gpu, &model);
    let all: Vec<&Example> = all.iter().collect();
    tuner.step(&gpu, &model, &gather(&gpu, &model, &all, 4), 0.01);
    for fuse in [Fuse::Off, Fuse::Best] {
        gpu.fuse.set(fuse);
        let less = gather(&gpu, &model, &all, 4);
        let mut tape = Tape::new(&gpu); // everything gets a gradient
        let (loss, _) = nano_tensa::tune::forward_loss(&mut tape, &model, &all);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        let more: Vec<Tensor> = tape.learned.iter().map(|&n| tape.nodes[n].grad.clone().unwrap()).collect();
        assert!((0..model.weights.len()).all(|n| tape.nodes[n].grad.is_some()));
        if fuse == Fuse::Off {
            assert!(bits(&gpu, &less.grads) == bits(&gpu, &more), "the same kernels must give the same bits");
        }
        // Fused, other steps end up in one kernel, and the last bits are rounded elsewhere.
        less.grads.iter().zip(&more).for_each(|(x, y)| close(&gpu.read(x), &gpu.read(y), 1e-5));
    }
}

#[test]
fn a_new_small_part_changes_nothing() {
    let gpu = Gpu::new();
    let (mut model, all) = (tiny(&gpu), examples(4, 1));
    let with = evaluate(&gpu, &model, &all, 4);
    let found = gather(&gpu, &model, &all.iter().collect::<Vec<_>>(), 4);
    for (n, grad) in found.grads.iter().enumerate() {
        let moves = gpu.read(grad).iter().any(|&x| x != 0.0);
        assert_eq!(moves, n % 2 == 1, "at first only B has a gradient, because B is zero");
    }
    small::detach(&mut model);
    assert_eq!(with, evaluate(&gpu, &model, &all, 4));
}

#[test]
fn the_question_is_not_learned() {
    let texts =
        [Example { tokens: vec![5, 6, 7, 8, 9], asked: 3 }, Example { tokens: vec![1, 2, 3], asked: 2 }];
    let (inputs, targets) = batch(&texts.iter().collect::<Vec<_>>());
    assert_eq!(inputs, [5, 6, 7, 8, 1, 2, 0, 0]);
    let p = PADDING;
    assert_eq!(targets, [p, p, 8, 9, p, 3, p, p]);
}

#[test]
fn a_portion_at_a_time_is_the_same_as_all_at_once() {
    let gpu = Gpu::new();
    let (model, all) = (tiny(&gpu), examples(8, 2));
    let mut tuner = Tuner::new(&gpu, &model);
    let all: Vec<&Example> = all.iter().collect();
    tuner.step(&gpu, &model, &gather(&gpu, &model, &all, 8), 0.01);
    let [whole, parts] = [8, 3].map(|portion| gather(&gpu, &model, &all, portion));
    assert_eq!(whole.counted, parts.counted);
    close(&[whole.loss as f32], &[parts.loss as f32], 1e-5);
    whole.grads.iter().zip(&parts.grads).for_each(|(x, y)| close(&gpu.read(x), &gpu.read(y), 1e-4));
}

const PLAN: Plan =
    Plan { steps: 60, batch: 4, portion: 2, rate: 0.02, climb: 5, every: 20, seed: 1, keep: 1.0 };

#[test]
fn it_learns_and_the_weights_stay_bit_for_bit() {
    let gpu = Gpu::new();
    let (mut model, all) = (lively(&gpu, TINY, 50.0), examples(4, 1));
    small::attach(&gpu, &mut model, &small::PLACES, 4, 2.0, 5);
    let before = bits(&gpu, &model.weights);
    let start = evaluate(&gpu, &model, &all, 4);
    teach(&gpu, &model, &mut Tuner::new(&gpu, &model), &all, &PLAN, 60, |_| ());
    let end = evaluate(&gpu, &model, &all, 4);
    println!("loss {start} -> {end}");
    assert!(end < 0.8 * start, "loss {start} -> {end}");
    assert!(before == bits(&gpu, &model.weights), "a frozen weight has moved");
}

#[test]
fn stopping_and_going_on_is_the_same_as_going_through() {
    let folder = std::env::temp_dir().join(format!("small-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("state").to_str().unwrap().to_string();
    let (gpu, all) = (Gpu::new(), examples(10, 1));
    let through = tiny(&gpu);
    teach(&gpu, &through, &mut Tuner::new(&gpu, &through), &all, &PLAN, 20, |_| ());
    let mut stopped = tiny(&gpu);
    let mut tuner = Tuner::new(&gpu, &stopped);
    teach(&gpu, &stopped, &mut tuner, &all, &PLAN, 7, |_| ());
    tuner.save(&gpu, &stopped, &path).unwrap();
    small::attach(&gpu, &mut stopped, &small::PLACES, 4, 1.0, 99); // forget everything
    let mut tuner = Tuner::load(&gpu, &mut stopped, &path).unwrap();
    assert_eq!(tuner.steps, 7);
    teach(&gpu, &stopped, &mut tuner, &all, &PLAN, 20, |_| ());
    std::fs::remove_dir_all(&folder).unwrap();
    assert!(bits(&gpu, &small::thin(&through)) == bits(&gpu, &small::thin(&stopped)));
}

#[test]
fn folded_is_the_same_model() {
    let gpu = Gpu::new();
    let (model, all) = (tiny(&gpu), examples(6, 1));
    teach(&gpu, &model, &mut Tuner::new(&gpu, &model), &all, &PLAN, 20, |_| ());
    let folded = small::fold_all(&gpu, &model);
    assert!(small::pairs(&folded).is_empty());
    let scores = |model: &Model| {
        let mut tape = Tape::new(&gpu);
        let (ids, _) = batch(&all.iter().collect::<Vec<_>>());
        let scores = model.forward(&mut tape, &gpu.ids(&ids), all.len(), None);
        gpu.read(&tape.finish(scores))
    };
    close(&scores(&model), &scores(&folded), 1e-4);
    let mut plain = Model { config: model.config, weights: model.weights.clone() };
    small::detach(&mut plain);
    let moved = scores(&plain).iter().zip(scores(&model)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(moved > 0.1, "the small part must have something to say: {moved}");
}

/// Beside weights in 4 bits everything is as beside the same weights opened to FP32.
#[test]
fn weights_in_four_bits_can_stay_frozen_too() {
    let gpu = Gpu::new();
    let config = Config {
        parts: Parts::Open {
            key_heads: 2,
            head_width: 16,
            wide: 64,
            slowest: 10_000.0,
            habits: Habits::QWEN3,
        },
        ..TINY
    };
    let mut four = lively(&gpu, config, 8.0);
    for weight in &mut four.weights {
        if weight.shape[1] > 1 {
            *weight = gpu.four(&squeeze(&gpu.read(weight), weight.shape[2]), weight.shape);
        }
    }
    let open = |weight: &Tensor| if weight.four { gpu.opened(weight) } else { weight.clone() };
    let mut opened = Model { config, weights: four.weights.iter().map(open).collect() };
    let all = examples(6, 1);
    for model in [&mut four, &mut opened] {
        small::attach(&gpu, model, &small::PLACES, 4, 2.0, 5);
        teach(&gpu, model, &mut Tuner::new(&gpu, model), &all, &PLAN, 20, |_| ());
    }
    let [a, b] = [&four, &opened].map(small::thin);
    a.iter().zip(&b).for_each(|(a, b)| close(&gpu.read(a), &gpu.read(b), 1e-3));
    let [a, b] = [&four, &opened].map(|model| small::fold_all(&gpu, model));
    a.weights.iter().zip(&b.weights).for_each(|(a, b)| close(&gpu.read(&open(a)), &gpu.read(&open(b)), 1e-3));
}

#[test]
fn a_file_that_does_not_fit_is_refused() {
    let path = std::env::temp_dir().join(format!("small-part-{}", std::process::id()));
    let path = path.to_str().unwrap();
    let gpu = Gpu::new();
    let mut model = tiny(&gpu);
    small::save(&gpu, &small::list(&gpu, &model), false, path).unwrap();
    let before = bits(&gpu, &small::thin(&model));
    small::attach(&gpu, &mut model, &small::PLACES, 4, 1.0, 99);
    small::load(&gpu, &mut model, path).unwrap();
    assert!(before == bits(&gpu, &small::thin(&model)));
    assert_eq!(small::pairs(&model)[0].1.scale, 2.0);
    let mut other = Model::new(&gpu, Config { dim: 64, ..TINY }, 3);
    assert!(small::load(&gpu, &mut other, path).is_err());
    std::fs::remove_file(path).unwrap();
}
