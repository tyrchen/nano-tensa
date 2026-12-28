//! Fusing must not change a single answer. The reference is the definition of every step in 64 bits, one number at a
//! time, and for whole models the engine without fusing.

#[path = "../examples/fuse/reference.rs"]
mod reference;

use nano_tensa::data::Rng;
use nano_tensa::fuse::{Fuse, source, step};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{Config, Habits, Model, Parts};
use nano_tensa::tape::Tape;
use reference::define;

const ALL: [Fuse; 4] = [Fuse::Off, Fuse::Alone, Fuse::Chains, Fuse::Best];

fn gpu(how: Fuse) -> Gpu {
    let gpu = Gpu::new();
    gpu.fuse.set(how);
    gpu
}

fn run(gpu: &Gpu, name: &str, inputs: &[&Tensor]) -> Tensor {
    let [batch, rows, cols] = inputs[0].shape;
    let y = gpu.empty(inputs[0].shape);
    let tensors = [inputs, &[&y]].concat();
    match name {
        "rmsnorm" | "rmsnorm_back" => {
            gpu.run(name, &tensors, &[cols as u32, 1e-6f32.to_bits()], [batch * rows, 1, 1])
        }
        "multiply" => gpu.run(name, &tensors, &[inputs[1].len() as u32], [y.len(), 1, 1]),
        _ => gpu.run(name, &tensors, &[], [y.len(), 1, 1]),
    }
    y
}

fn close(what: &str, got: &[f32], right: &[f64]) {
    assert_eq!(got.len(), right.len(), "{what}");
    let largest = right.iter().fold(1.0f64, |most, x| most.max(x.abs()));
    for (i, (got, right)) in got.iter().zip(right).enumerate() {
        assert!((*got as f64 - right).abs() <= 1e-4 * largest, "{what}: number {i} is {got}, not {right}");
    }
}

fn random(rng: &mut Rng, count: usize) -> Vec<f32> {
    (0..count).map(|_| rng.normal()).collect()
}

/// Programs that nobody would write: steps in any order, on values of two shapes, some of them forgotten halfway,
/// with a product in between now and then. Whatever is still held at the end must be right.
#[test]
fn random_programs_match_the_definition() {
    let names = ["add", "multiply", "relu", "relu_back", "silu", "silu_back", "rmsnorm", "rmsnorm_back"];
    let shapes = [[1, 6, 64], [2, 3, 32], [1, 1, 100], [1, 6, 32]];
    for how in ALL {
        let gpu = gpu(how);
        let mut rng = Rng(11);
        let mut most = 0;
        for program in 0..60 {
            let mut values: Vec<(Option<Tensor>, Vec<f64>, [usize; 3])> = vec![];
            for i in 0..6 {
                let shape = shapes[i % shapes.len()];
                let numbers = random(&mut rng, shape.iter().product());
                let tensor = gpu.tensor(&numbers, shape);
                values.push((Some(tensor), numbers.iter().map(|&x| x as f64).collect(), shape));
            }
            let mut told = String::new();
            for _ in 0..14 {
                let pick = |rng: &mut Rng,
                            values: &[(Option<Tensor>, Vec<f64>, [usize; 3])],
                            fits: &dyn Fn([usize; 3]) -> bool| {
                    let held: Vec<usize> =
                        (0..values.len()).filter(|&i| values[i].0.is_some() && fits(values[i].2)).collect();
                    held[(rng.uniform() * held.len() as f32) as usize % held.len()]
                };
                let a = pick(&mut rng, &values, &|_| true);
                let shape = values[a].2;
                let b = pick(&mut rng, &values, &|other| other == shape);
                let name = names[(rng.uniform() * 8.0) as usize % 8];
                let two = !["relu", "silu", "rmsnorm"].contains(&name);
                let (x, y) = (values[a].0.clone().unwrap(), values[b].0.clone().unwrap());
                let both = [&x, &y];
                let tensor = run(&gpu, name, if two { &both } else { &both[..1] });
                let right = define(name, &values[a].1, if two { &values[b].1 } else { &[] }, shape[2]);
                told += &format!("{}={name}({a},{b}) ", values.len());
                // Too large, or nothing but rounding left (a gradient along x, after the norm): a tolerance means nothing.
                let largest = right.iter().fold(0.0f64, |most, x| most.max(x.abs()));
                if !(0.05..1e3).contains(&largest) {
                    continue;
                }
                values.push((Some(tensor), right, shape));
                if rng.uniform() < 0.4 {
                    let forget = pick(&mut rng, &values, &|other| other == shape);
                    if values.iter().filter(|value| value.0.is_some() && value.2 == shape).count() > 1 {
                        values[forget].0 = None;
                        told += &format!("forget {forget} ");
                    }
                }
            }
            for (i, (tensor, right, _)) in values.iter().enumerate() {
                if let Some(tensor) = tensor {
                    close(
                        &format!("{how:?}, program {program}, value {i} of {told}"),
                        &gpu.read(tensor),
                        right,
                    );
                }
            }
            most = most.max(gpu.shelf().iter().map(|(shape, _)| shape.steps.len()).max().unwrap_or(0));
        }
        let longest = match how {
            Fuse::Off => 0..=0,
            Fuse::Alone => 1..=1,
            _ => 4..=14,
        };
        assert!(longest.contains(&most), "{how:?}: the longest kernel has {most} steps");
    }
}

/// add, norm, weigh: the start of every half of a layer. x is needed again, the norm is not.
#[test]
fn what_nobody_needs_is_not_written() {
    let gpu = gpu(Fuse::Chains);
    let numbers = random(&mut Rng(1), 3 * 128);
    let (a, b) = (gpu.tensor(&numbers, [1, 3, 128]), gpu.tensor(&numbers, [1, 3, 128]));
    let w = gpu.tensor(&numbers[..128], [1, 1, 128]);
    let x = run(&gpu, "add", &[&a, &b]);
    let h = {
        let even = run(&gpu, "rmsnorm", &[&x]);
        run(&gpu, "multiply", &[&even, &w])
    };
    gpu.wait();
    let [(shape, _)] = &gpu.shelf()[..] else { panic!("one kernel") };
    assert_eq!((shape.steps.len(), &shape.written[..], shape.cols), (3, &[0, 2][..], 128));
    let wide = |x: &[f32]| x.iter().map(|&x| x as f64).collect::<Vec<f64>>();
    let sum = define("add", &wide(&numbers), &wide(&numbers), 128);
    let right = define("multiply", &define("rmsnorm", &sum, &[], 128), &wide(&numbers[..128]), 128);
    close("x", &gpu.read(&x), &sum);
    close("h", &gpu.read(&h), &right);
}

/// The second time nothing is compiled, whatever the number of rows. Another width is another kernel.
#[test]
fn a_kernel_is_kept_by_its_shape() {
    let gpu = gpu(Fuse::Chains);
    for (shape, kernels) in [([1, 4, 64], 1), ([1, 9, 64], 1), ([1, 4, 96], 2), ([3, 2, 64], 2)] {
        let numbers = random(&mut Rng(2), shape.iter().product());
        let x = gpu.tensor(&numbers, shape);
        let y = run(&gpu, "silu", &[&run(&gpu, "rmsnorm", &[&x])]);
        let wide: Vec<f64> = numbers.iter().map(|&x| x as f64).collect();
        let right = define("silu", &define("rmsnorm", &wide, &[], shape[2]), &[], shape[2]);
        close(&format!("{shape:?}"), &gpu.read(&y), &right);
        assert_eq!(gpu.shelf().len(), kernels, "{shape:?}");
    }
}

/// The norm of a norm reads its row a second time.
#[test]
fn a_second_sum_is_another_kernel() {
    let gpu = gpu(Fuse::Chains);
    let x = gpu.tensor(&random(&mut Rng(3), 256), [1, 2, 128]);
    let y = run(&gpu, "rmsnorm", &[&run(&gpu, "relu", &[&run(&gpu, "rmsnorm", &[&x])])]);
    gpu.read(&y);
    let mut steps: Vec<usize> = gpu.shelf().iter().map(|(shape, _)| shape.steps.len()).collect();
    steps.sort();
    assert_eq!(steps, [1, 2]);
}

/// A step that writes over memory which others read keeps its place in the order.
#[test]
fn writing_over_something_waits_its_turn() {
    let gpu = gpu(Fuse::Best);
    let x = gpu.tensor(&[1.0, 2.0, 3.0, 4.0], [1, 1, 4]);
    let one = gpu.tensor(&[1.0; 4], [1, 1, 4]);
    let y = run(&gpu, "add", &[&x, &one]);
    gpu.run("add", &[&one, &one, &x], &[], [4, 1, 1]); // now x is 2, 2, 2, 2
    let z = run(&gpu, "add", &[&x, &one]);
    assert_eq!(gpu.read(&y), [2.0, 3.0, 4.0, 5.0]);
    assert_eq!(gpu.read(&z), [3.0; 4]);
}

/// A step whose result is one of its own inputs stays a command of its own, between its neighbours.
#[test]
fn a_step_in_place_is_not_fused() {
    for how in ALL {
        let gpu = gpu(how);
        let x = gpu.tensor(&[1.0, 2.0, 3.0, 4.0], [1, 1, 4]);
        let one = gpu.tensor(&[1.0; 4], [1, 1, 4]);
        let y = run(&gpu, "add", &[&x, &one]);
        gpu.run("add", &[&x, &y, &x], &[], [4, 1, 1]); // now x is 3, 5, 7, 9
        let z = run(&gpu, "add", &[&x, &one]);
        assert_eq!(gpu.read(&y), [2.0, 3.0, 4.0, 5.0], "{how:?}, before");
        assert_eq!(gpu.read(&x), [3.0, 5.0, 7.0, 9.0], "{how:?}, in place");
        assert_eq!(gpu.read(&z), [4.0, 6.0, 8.0, 10.0], "{how:?}, after");
    }
}

/// The names in fuse.rs are the names of the engine's kernels, and nothing else is fused.
#[test]
fn only_small_steps_are_steps() {
    for name in ["add", "multiply", "relu", "relu_back", "silu", "silu_back", "rmsnorm", "rmsnorm_back"] {
        assert!(step(name).is_some(), "{name}");
    }
    for name in ["matmul", "rotate", "swap_axes", "softmax", "adamw", "multiply_back", "attend_row"] {
        assert!(step(name).is_none(), "{name}");
    }
    assert_eq!(step("add"), Some(0));
    let shape = nano_tensa::fuse::Shape {
        steps: vec![(0, vec![nano_tensa::fuse::From::Memory(0), nano_tensa::fuse::From::Memory(1)])],
        written: vec![0],
        cols: 0,
        ..Default::default()
    };
    assert!(source(&shape).contains("float v0 = m0[i] + m1[i];"));
}

// ---------- whole models ----------

fn models() -> [Config; 2] {
    let small = Config { vocab: 50, context: 64, dim: 32, heads: 4, layers: 2, parts: Parts::Small };
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    [small, Config { parts, ..small }]
}

fn compare(what: &str, got: &[f32], right: &[f32], allowed: f32) {
    assert_eq!(got.len(), right.len());
    let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
    let far = got.iter().zip(right).map(|(x, y)| if x.is_finite() { (x - y).abs() } else { f32::INFINITY });
    let far = far.fold(0.0f32, f32::max);
    assert!(far <= allowed * largest, "{what}: {far} away, the largest number is {largest}");
}

#[test]
fn a_model_learns_the_same() {
    let gpu = Gpu::new();
    for config in models() {
        let model = Model::new(&gpu, config, 1);
        let ids: Vec<u32> = (0..40).map(|i| i * i % 50).collect(); // some come twice
        let targets: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 53).collect(); // and some do not count
        let train = |how: Fuse, forgetful: bool| {
            gpu.fuse.set(how);
            let mut tape = if forgetful { Tape::forgetful(&gpu) } else { Tape::new(&gpu) };
            let (tokens, targets) = (gpu.ids(&ids), gpu.ids(&targets));
            let scores = model.forward(&mut tape, &tokens, 2, None);
            let loss = tape.cross_entropy(scores, &targets);
            let seed = tape.value(loss);
            tape.backward(loss, seed);
            let grads: Vec<Tensor> =
                (0..model.weights.len()).map(|i| tape.nodes[i].grad.clone().unwrap()).collect();
            let mut all = vec![gpu.read(&tape.value(loss))];
            all.extend(grads.iter().map(|grad| gpu.read(grad)));
            all
        };
        let right = train(Fuse::Off, false);
        for how in ALL {
            for forgetful in [false, true] {
                for (i, (got, right)) in train(how, forgetful).iter().zip(&right).enumerate() {
                    compare(&format!("{:?}, {how:?}, {forgetful}, {i}", config.parts), got, right, 2e-5);
                }
            }
        }
    }
}

#[test]
fn a_model_writes_the_same() {
    let gpu = Gpu::new();
    for config in models() {
        let model = Model::new(&gpu, config, 1);
        let write = |how: Fuse| {
            gpu.fuse.set(how);
            let mut cache = vec![None; config.layers];
            let mut all = vec![];
            for piece in [&[3, 1, 4, 1, 5][..], &[9], &[2], &[6]] {
                let mut tape = Tape::new(&gpu);
                let scores = model.forward(&mut tape, &gpu.ids(piece), 1, Some(&mut cache));
                all.extend(gpu.read(&tape.finish(scores)));
            }
            all
        };
        let right = write(Fuse::Off);
        for how in ALL {
            compare(&format!("{:?}, {how:?}", config.parts), &write(how), &right, 1e-5);
        }
    }
}

/// Whoever wants to look at a value in the middle finds it, also after everything was fused.
#[test]
fn a_tape_that_forgets_nothing_shows_everything() {
    let gpu = Gpu::new();
    let config = models()[1];
    let model = Model::new(&gpu, config, 1);
    let look = |how: Fuse| {
        gpu.fuse.set(how);
        let mut tape = Tape::new(&gpu);
        let ids = gpu.ids(&[1, 2, 3, 4, 5, 6, 7]);
        let scores = model.forward(&mut tape, &ids, 1, None);
        (0..=scores).map(|i| gpu.read(&tape.value(i))).collect::<Vec<_>>()
    };
    for (i, (got, right)) in look(Fuse::Best).iter().zip(&look(Fuse::Off)).enumerate() {
        compare(&format!("value {i}"), got, right, 1e-5);
    }
}
