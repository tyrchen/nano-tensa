//! Lesson 6: how fast could it be? Read TASK.md first.
//! This is the whole engine, but `limits` is the file in this folder, with blanks, and so are the two
//! kernels in limits.metal. With `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-06                     the tests; they need no model
//! cargo run  --release --example lesson-06                     the two limits of your chip
//! cargo run  --release --example lesson-06 -- <model folder>   and the ceiling for the model in it
#![allow(unused, clippy::diverging_sub_expression)]

#[path = "../../src/attention.rs"]
mod attention;
#[path = "../../src/bench.rs"]
mod bench;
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
#[path = "../../src/write.rs"]
mod write;

/// The GPU with your two kernels on it.
fn my_gpu() -> gpu::Gpu {
    let engine = include_str!("../../src/kernels.metal");
    let mine = if cfg!(feature = "solution") { "" } else { include_str!("limits.metal") };
    gpu::Gpu::with_kernels(&kernels::replace(engine, mine))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let folder = std::env::args().nth(1);
    limits::limits(&my_gpu(), folder.as_deref())?;
    if folder.is_none() {
        println!("\n想看公开模型的上限,只要它的 config.json,不用下载权重。办法见 TASK.md 的最后一节。");
    }
    Ok(())
}
