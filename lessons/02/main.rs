//! Lesson 2: the core of training. Read TASK.md first.
//! This is the whole engine, but `tape` and `train` are the files in this folder, with blanks,
//! and so is the kernel in adamw.metal. With `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-02          the tests, in the order of the blanks
//! cargo run  --release --example lesson-02          train on Tang poems with your own code
#![allow(unused, clippy::diverging_sub_expression)]

#[path = "../../src/attention.rs"]
mod attention;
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
#[path = "../kernels.rs"]
mod kernels;
#[path = "../../src/model.rs"]
mod model;
#[path = "../../src/product.rs"]
mod product;
#[path = "../../src/replay.rs"]
mod replay;
#[path = "../../src/small.rs"]
mod small;
#[cfg_attr(feature = "solution", path = "../../src/tape.rs")]
mod tape;
#[cfg(test)]
mod tests;
#[path = "../../src/timeline.rs"]
mod timeline;
#[cfg_attr(feature = "solution", path = "../../src/train.rs")]
mod train;
#[path = "../../src/weights.rs"]
mod weights;
#[path = "../../src/write.rs"]
mod write;

/// The GPU with your kernel on it.
fn my_gpu() -> gpu::Gpu {
    let engine = include_str!("../../src/kernels.metal");
    let mine = if cfg!(feature = "solution") { "" } else { include_str!("adamw.metal") };
    gpu::Gpu::with_kernels(&kernels::replace(engine, mine))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let steps = std::env::args().nth(1).unwrap_or("300".to_string()).parse()?;
    Ok(train::train(&my_gpu(), steps, "out/lesson-02")?)
}
