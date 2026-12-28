//! Lesson 13: mixed precision. Read TASK.md first.
//! This is the whole engine, but `mixed` is the file in this folder, with blanks, and so is mixed.metal. With
//! `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-13      the tests; they need no model
//! cargo run  --release --example lesson-13      a small model trained in FP32, BF16 and FP16, side by side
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
#[cfg_attr(feature = "solution", path = "../../src/mixed.rs")]
mod mixed;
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
#[path = "../../src/train.rs"]
mod train;
#[path = "../../src/weights.rs"]
mod weights;
#[path = "../../src/write.rs"]
mod write;

use data::{PADDING, Rng, Vocab, batch, load_poems};
use gpu::Gpu;
use mixed::{Recipe, Trainer};
use model::{CONFIG, Model};

const MIXED: &str = if cfg!(feature = "solution") {
    include_str!("../../src/mixed.metal")
} else {
    include_str!("mixed.metal")
};

/// The GPU with your kernels on it.
fn my_gpu() -> Gpu {
    let mut gpu = Gpu::new();
    if gpu.no_units.is_none() {
        gpu.replace_kernels(MIXED).unwrap_or_else(|why| panic!("mixed.metal 编译不过:{why}"));
    }
    gpu
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = my_gpu();
    if let Some(why) = &gpu.no_units {
        return Err(format!("16 位的乘法要用矩阵单元:{why}").into());
    }
    let vocab = Vocab::load();
    let poems = load_poems("data/train.txt", &vocab);
    let held_out = load_poems("data/val.txt", &vocab);
    let recipes = [("FP32", Recipe::FP32), ("BF16", Recipe::BF16), ("FP16 x 1024", Recipe::fp16(1024.0))];
    println!("{}\n\n同一个小模型,同样的诗,训练 300 步。检验损失:\n", gpu.name());
    println!("  {:>6}  {:>10}  {:>10}  {:>12}", "步", recipes[0].0, recipes[1].0, recipes[2].0);
    let mut table = vec![];
    for (_, recipe) in recipes {
        let model = Model::new(&gpu, CONFIG, train::SEED);
        let mut trainer = Trainer::new(&gpu, &model, recipe);
        let (mut rng, mut order, mut column) = (Rng(train::SEED), vec![], vec![]);
        for step in 0..=300 {
            if step % 100 == 0 {
                column.push(train::evaluate(&gpu, &model, &held_out));
            }
            if order.len() < train::BATCH {
                order = poems.iter().collect();
                rng.shuffle(&mut order);
            }
            let chosen = order.split_off(order.len() - train::BATCH);
            let (inputs, targets) = batch(&chosen, CONFIG.context);
            let counted = targets.iter().filter(|&&t| t != PADDING).count();
            let pieces = [[gpu.ids(&inputs), gpu.ids(&targets)]];
            drop(trainer.step(&pieces, train::BATCH, 1e-3, counted));
        }
        table.push(column);
    }
    for (row, step) in (0..=300).step_by(100).enumerate() {
        println!("  {step:>6}  {:>10.4}  {:>10.4}  {:>12.4}", table[0][row], table[1][row], table[2][row]);
    }
    println!("\n三列应该几乎一样。差得多的话,先跑测试。");
    Ok(())
}
