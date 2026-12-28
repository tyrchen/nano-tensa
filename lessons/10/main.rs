//! Lesson 10: attention without the table of scores. Read TASK.md first.
//! This is the whole engine, but `attention` is the file in this folder, with blanks, and so are the kernels in
//! attention.metal and attention_blocks.metal. With `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-10                     the tests; they need no model
//! cargo run  --release --example lesson-10                     your way against the table, on your chip
//! cargo run  --release --example lesson-10 -- <model folder>   talk with a model that looks back your way
#![allow(unused, clippy::diverging_sub_expression)]

#[path = "../../src/ahead.rs"]
mod ahead;
#[cfg_attr(feature = "solution", path = "../../src/attention.rs")]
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
#[path = "../../src/fuse.rs"]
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

use attention::Way;

/// The two files of the engine, and yours.
const ENGINE: [&str; 2] =
    [include_str!("../../src/attention.metal"), include_str!("../../src/attention_blocks.metal")];
const MINE: [&str; 2] = if cfg!(feature = "solution") {
    ENGINE
} else {
    [include_str!("attention.metal"), include_str!("attention_blocks.metal")]
};

fn gpu_with(attention: [&str; 2]) -> gpu::Gpu {
    let kernels = concat!(include_str!("../../src/kernels.metal"), include_str!("../../src/four.metal"));
    gpu::Gpu::with_attention(kernels, include_str!("../../src/blocks.metal"), attention)
}

/// The GPU with your kernels on it.
fn my_gpu() -> gpu::Gpu {
    gpu_with(MINE)
}

/// One layer of Qwen3-0.6B: stacks of keys, questions of a place for each, numbers in a key.
const LAYER: [usize; 3] = [8, 2, 128];

/// Milliseconds for one layer, forward, and back as well if it is a whole text.
fn time(gpu: &gpu::Gpu, way: Way, chars: usize, seen: usize) -> f64 {
    let [stacks, heads, width] = LAYER;
    let numbers: Vec<f32> =
        (0..stacks * heads * seen * width).map(|i| (i % 97) as f32 * 0.02 - 1.0).collect();
    let new = |rows: usize| gpu.tensor(&numbers[..stacks * rows * width], [stacks, rows, width]);
    let inputs = [new(heads * chars), new(seen), new(seen)];
    let times = 16;
    let speeds = bench::measure(gpu, 1.0, || {
        for _ in 0..times {
            let mut tape = tape::Tape::new(gpu);
            let [q, k, v] = inputs.each_ref().map(|x| tape.input("input", x));
            let start = seen - chars;
            let mixed = if way == Way::Table {
                let scores = tape.matmul(q, k, true);
                let shares = tape.softmax(scores, (width as f32).powf(-0.5), start, chars);
                tape.matmul(shares, v, false)
            } else {
                tape.attention(way, q, k, v, start, chars)
            };
            if chars == seen {
                tape.backward(mixed, inputs[0].clone());
            }
        }
    });
    1e-6 / speeds[speeds.len() / 2] / times as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = my_gpu();
    if let Some(folder) = std::env::args().nth(1) {
        gpu.attention.set(attention::Attention::Stream);
        let model = model::Model::open(&gpu, &folder)?;
        return chat::chat(&gpu, &words::Words::open(&format!("{folder}/tokenizer.json"))?, &model, 1);
    }
    println!("{},Qwen3-0.6B 的一层\n\n写一个字,往回看。毫秒:", gpu.name());
    println!("  {:>6} {:>8} {:>8}", "看几个", "写下表", "你的");
    for seen in [64, 256, 1024, 4096] {
        let [table, mine] = [Way::Table, Way::Row].map(|way| time(&gpu, way, 1, seen));
        println!("  {seen:>6} {table:>8.3} {mine:>8.3}");
    }
    if let Some(why) = &gpu.no_units {
        println!("\n这台 Mac 没用上矩阵单元,整段文章还是用表。要是系统够新,多半是编译不过:\n{why}");
        return Ok(());
    }
    println!("\n一整段文章,正着算加倒着算。毫秒:");
    println!(
        "  {:>6} {:>8} {:>8}   {:>12} {:>12}",
        "几个字", "写下表", "你的", "四张表的字节", "你留下的字节"
    );
    let [stacks, heads, _] = LAYER;
    for chars in [128, 512, 2048] {
        let [table, mine] = [Way::Table, Way::Blocks].map(|way| time(&gpu, way, chars, chars));
        let rows = stacks * heads * chars;
        println!("  {chars:>6} {table:>8.3} {mine:>8.3}   {:>12} {:>12}", 4 * rows * chars * 4, rows * 3 * 4);
    }
    Ok(())
}
