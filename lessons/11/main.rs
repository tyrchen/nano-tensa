//! Lesson 11: a small compiler that writes GPU code on the spot. Read TASK.md first.
//! This is the whole engine, but `fuse` is the file in this folder, with blanks. With `--features solution` it is the
//! engine's own.
//!
//! cargo test --release --example lesson-11                     the tests; they need no model
//! cargo run  --release --example lesson-11                     a kernel that you have written, and what it is worth
//! cargo run  --release --example lesson-11 -- <model folder>   talk with a model that runs on your kernels
#![allow(unused, clippy::diverging_sub_expression)]

#[path = "../../src/ahead.rs"]
mod ahead;
#[path = "../../src/attention.rs"]
mod attention;
#[path = "../../src/bench.rs"]
mod bench;
#[path = "../../src/chat.rs"]
mod chat;
#[path = "../../src/data.rs"]
mod data;
#[path = "../../src/dice.rs"]
mod dice;
#[path = "../../src/four.rs"]
mod four;
#[cfg_attr(feature = "solution", path = "../../src/fuse.rs")]
mod fuse;
#[path = "../../src/gpu.rs"]
mod gpu;
#[path = "../../src/json.rs"]
mod json;
#[path = "../../src/model.rs"]
mod model;
#[path = "../../src/product.rs"]
mod product;
#[path = "../../src/replay.rs"]
mod replay;
#[path = "../../src/small.rs"]
mod small;
#[path = "../../src/tape.rs"]
mod tape;
#[cfg(test)]
mod tests;
#[path = "../../src/timeline.rs"]
mod timeline;
#[path = "../../src/weights.rs"]
mod weights;
#[path = "../../src/words.rs"]
mod words;
#[path = "../../src/write.rs"]
mod write;

use fuse::Fuse;
use gpu::{Gpu, Tensor};
use tape::Tape;

/// So many small steps, one after the other: times w, plus b, times w, plus b.
fn chain(gpu: &Gpu, [x, w, b]: &[Tensor; 3], steps: usize) -> Tensor {
    let mut tape = Tape::new(gpu);
    let (mut y, w, b) = (tape.input("x", x), tape.input("w", w), tape.input("b", b));
    for step in 0..steps {
        y = if step % 2 == 0 { tape.multiply(y, w) } else { tape.add(y, b) };
    }
    tape.finish(y)
}

/// Milliseconds.
fn time(gpu: &Gpu, how: Fuse, inputs: &[Tensor; 3], steps: usize) -> f64 {
    gpu.fuse.set(how);
    let speeds = bench::measure(gpu, 1.0, || drop(chain_and_send(gpu, inputs, steps)));
    1e-6 / speeds[speeds.len() / 2]
}

/// The list must be sent while somebody still wants the result: nobody computes what nobody wants.
fn chain_and_send(gpu: &Gpu, inputs: &[Tensor; 3], steps: usize) -> Tensor {
    let y = chain(gpu, inputs, steps);
    gpu.send_list();
    y
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new();
    if let Some(folder) = std::env::args().nth(1) {
        let model = model::Model::open(&gpu, &folder)?;
        return chat::chat(&gpu, &words::Words::open(&format!("{folder}/tokenizer.json"))?, &model, 1);
    }
    println!("{}\n\n加、归一化、乘权重,你的编译器写出来是:\n", gpu.name());
    gpu.fuse.set(Fuse::Chains);
    let mut tape = Tape::new(&gpu);
    let [a, b, w] = [1.0, 2.0, 3.0].map(|x| tape.input("row", &gpu.tensor(&[x; 1024], [1, 1, 1024])));
    let sum = tape.add(a, b);
    let even = tape.rmsnorm(sum);
    let weighed = tape.multiply(even, w);
    let result = tape.finish(weighed);
    gpu.send_list();
    println!("{}", fuse::source(&gpu.shelf()[0].0));

    let count = 1 << 24;
    let shape = [1, count / 1024, 1024];
    let inputs = [0.5, 0.75, 0.25].map(|x| gpu.tensor(&vec![x; count], shape));
    println!(
        "{count} 个数,几步小计算。毫秒:\n  {:>4} {:>10} {:>10} {:>14}",
        "几步", "一步一写", "并成一道", "第一次编译"
    );
    for steps in [1, 2, 4, 8, 16] {
        let alone = time(&gpu, Fuse::Off, &inputs, steps);
        gpu.fuse.set(Fuse::Chains);
        let before = gpu.compiling.get();
        gpu.read(&chain(&gpu, &inputs, steps));
        let compiling = (gpu.compiling.get() - before) * 1e3;
        let fused = time(&gpu, Fuse::Chains, &inputs, steps);
        println!("  {steps:>6} {alone:>14.3} {fused:>14.3} {compiling:>18.1}");
    }
    Ok(())
}
