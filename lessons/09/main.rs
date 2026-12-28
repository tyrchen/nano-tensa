//! Lesson 9: weights in 4 bits. Read TASK.md first.
//! This is the whole engine, but `four` and `limits` are the files in this folder, with blanks, and so is
//! four.metal. With `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-09                     the tests; they need no model
//! cargo run  --release --example lesson-09                     how fast your kernel is, on your chip
//! cargo run  --release --example lesson-09 -- <model folder>   squeeze that model and talk with it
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
#[cfg_attr(feature = "solution", path = "../../src/four.rs")]
mod four;
#[path = "../../src/fuse.rs"]
mod fuse;
#[path = "../../src/gpu.rs"]
mod gpu;
#[path = "../../src/json.rs"]
mod json;
#[cfg_attr(feature = "solution", path = "../../src/limits.rs")]
mod limits;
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

const FOUR: &str = if cfg!(feature = "solution") {
    include_str!("../../src/four.metal")
} else {
    include_str!("four.metal")
};

/// The GPU with your kernel on it.
fn my_gpu() -> gpu::Gpu {
    let engine = include_str!("../../src/kernels.metal");
    gpu::Gpu::compiled(&[engine, FOUR].concat(), include_str!("../../src/blocks.metal"))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = my_gpu();
    if let Some(folder) = std::env::args().nth(1) {
        let mine = "out/lesson-09";
        println!("把 {folder} 压成 4 比特,放在 {mine}……");
        four::convert(&folder, mine)?;
        let sizes = [&folder[..], mine].map(|f| std::fs::metadata(format!("{f}/model.safetensors")));
        let [before, after] = sizes.map(|size| size.map_or(0, |size| size.len()));
        println!("权重文件从 {before} 字节变成 {after} 字节。");
        let model = model::Model::open(&gpu, mine)?;
        return chat::chat(&gpu, &words::Words::open(&format!("{mine}/tokenizer.json"))?, &model, 1);
    }
    // One row times a matrix far too large for any cache, as in writing one token.
    let limit = limits::Limits::measured(&gpu).bytes / 1e9;
    println!("{}:只搬不算,每秒 {limit:.1} GB\n", gpu.name());
    let (cols, inner) = (1 << 17, 1024);
    let numbers: Vec<f32> = (0..cols * inner).map(|i| (i % 97) as f32 * 0.01 - 0.4).collect();
    let row = gpu.tensor(&numbers[..inner], [1, 1, inner]);
    let shape = [1, cols, inner];
    let [fp32, four] = [gpu.tensor(&numbers, shape), gpu.four(&four::squeeze(&numbers, inner), shape)];
    for (name, weights) in [("FP32", &fp32), ("4 比特", &four)] {
        let speeds = bench::measure(&gpu, (4 * weights.bytes()) as f64, || {
            for _ in 0..4 {
                gpu.matmul(&row, false, weights, true);
            }
        });
        let speed = speeds[speeds.len() / 2];
        println!(
            "{name}:每秒搬 {speed:.1} GB,是上限的 {:.0}%;每秒用掉 {:.0} 亿个权重",
            speed / limit * 100.0,
            speed * 10.0 * (cols * inner) as f64 / weights.bytes() as f64
        );
    }
    Ok(())
}
