//! The parts of the engine, joined. A model learns with 16-bit products, is pressed into 4 bits where it lies, and
//! answers: one program, and no file in between.

use crate::crowd::block_bytes;
use crate::four::{self, GROUP};
use crate::gpu::{Gpu, Narrow, Tensor};
use crate::model::Model;
use crate::server;
use crate::small;
use crate::tune::{Example, Plan, Tuner, evaluate, leaks, read_examples, teach};
use crate::words::Words;
use std::error::Error;
use std::net::TcpListener;
use std::thread;
use std::time::Instant;

/// Make ready to teach a small part with 16-bit products. The matrices do not learn, so nobody needs them in 32 bits:
/// BF16 takes their place. The table of tokens is also looked up row by row, in 32 bits: it gets a copy.
pub fn narrow(gpu: &Gpu, model: &mut Model) {
    let half = |weight: &Tensor| gpu.narrow_copy(weight, Narrow::Bf16, 1.0);
    let (table, others) = model.weights.split_first_mut().unwrap();
    gpu.copies.replace(vec![(table.clone(), half(table))]);
    for weight in others.iter_mut().filter(|weight| weight.shape[1] > 1) {
        let beside = weight.beside.take();
        *weight = half(weight);
        weight.beside = beside;
    }
    gpu.narrow.set(Some(Narrow::Bf16));
    gpu.wait();
    gpu.tidy();
}

/// Products are 32 bits wide again.
pub fn widen(gpu: &Gpu) {
    gpu.narrow.set(None);
    gpu.copies.take();
    gpu.forget_narrowed();
}

/// Fold every small part into its weight, and press the matrices into 4 bits. What four.rs does from file to file,
/// from memory to memory. A matrix that is in 4 bits already and has learned nothing stays as it is.
pub fn press(gpu: &Gpu, model: Model) -> Model {
    let one = |weight: Tensor| {
        if weight.shape[1] == 1 || weight.four && weight.beside.is_none() {
            return weight;
        }
        let whole = match &weight.beside {
            Some(pair) => small::fold(gpu, &weight, pair),
            None if weight.narrow.is_some() => gpu.widened(&weight),
            None => weight.clone(),
        };
        let pressed = gpu.four(&squeeze(&gpu.read(&whole), weight.shape[2]), weight.shape);
        drop((weight, whole));
        gpu.tidy(); // or the old weights would wait in the pool until the last one is pressed
        pressed
    };
    Model { config: model.config, weights: model.weights.into_iter().map(one).collect() }
}

/// `four::squeeze` with a thread for every core. Every row is pressed by itself, so the bytes are the same.
pub fn squeeze(weights: &[f32], cols: usize) -> Vec<u8> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let share = (weights.len() / cols).div_ceil(threads) * cols;
    let parts: Vec<Vec<u8>> = thread::scope(|scope| {
        let start = |rows| scope.spawn(move || four::squeeze(rows, cols));
        let threads: Vec<_> = weights.chunks(share).map(start).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    // In every part the steps come first and then the scales: 16 bytes and 2 bytes for each group.
    let cut = |part: &Vec<u8>| part.len() / (GROUP / 2 + 2) * (GROUP / 2);
    let steps = parts.iter().flat_map(|part| &part[..cut(part)]);
    let scales = parts.iter().flat_map(|part| &part[cut(part)..]);
    steps.chain(scales).copied().collect()
}

/// Teach a model with 16-bit products. Returns it with its small part, and the loss on `held` before and after.
pub fn learn(
    gpu: &Gpu,
    mut model: Model,
    [lessons, held]: [&[Example]; 2],
    plan: &Plan,
) -> (Model, [f64; 2]) {
    narrow(gpu, &mut model);
    small::attach(gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, plan.seed);
    let before = evaluate(gpu, &model, held, plan.portion);
    let mut tuner = Tuner::new(gpu, &model);
    teach(gpu, &model, &mut tuner, lessons, plan, plan.steps, |line| {
        if line.step % plan.every == 0 {
            println!("第 {} 步  训练损失 {:.3}", line.step, line.loss);
        }
    });
    let after = evaluate(gpu, &model, held, plan.portion);
    widen(gpu);
    (model, [before, after])
}

/// `nano-tensa all`: teach, press, and answer everybody who asks.
pub fn all(folder: &str, files: [&str; 2], port: u16, plan: &Plan) -> Result<(), Box<dyn Error>> {
    let gpu = Gpu::new();
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let [lessons, held] = [read_examples(&words, files[0])?, read_examples(&words, files[1])?];
    if lessons.is_empty() || held.is_empty() || leaks(&lessons, &held) > 0 {
        return Err("both files need examples, and no question may be in both".into());
    }
    let (model, [before, after]) = learn(&gpu, Model::open(&gpu, folder)?, [&lessons, &held], plan);
    println!("没见过的例子,损失从 {before:.3} 到 {after:.3}");
    let clock = Instant::now();
    let model = press(&gpu, model);
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    println!(
        "压成 4 比特,{:.1} 秒。http://{}/v1/chat/completions 等着你问。Ctrl-C 结束。",
        clock.elapsed().as_secs_f64(),
        listener.local_addr()?
    );
    let cache = (4e9 as usize).max(block_bytes(&model.config));
    Ok(server::serve(&gpu, &words, &model, listener, cache)?)
}
