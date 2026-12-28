//! Lesson 3: the Transformer and the loop that writes. Read TASK.md first.
//! This is the whole engine, but `model` and `write` are the files in this folder, with blanks.
//! With `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-03                   the tests, in the order of the blanks
//! cargo run  --release --example lesson-03                   write a poem with your own code
//! cargo run  --release --example lesson-03 -- 明月 0.8 7     opening, temperature, seed
//! cargo run  --release --example lesson-03 -- train 3000     train your own model from scratch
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
#[cfg_attr(feature = "solution", path = "../../src/model.rs")]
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
#[cfg_attr(feature = "solution", path = "../../src/write.rs")]
mod write;

use std::error::Error;
use std::io::Write;
use std::path::Path;

/// Where `-- train` puts its model; the engine's own is used until then.
const MINE: &str = "out/lesson-03";

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map(String::as_str);
    let gpu = gpu::Gpu::as_filmed();
    if arg(0) == Some("train") {
        return Ok(train::train(&gpu, arg(1).unwrap_or("300").parse()?, MINE)?);
    }
    let mine = format!("{MINE}/model.bin");
    let path = if Path::new(&mine).exists() { &mine } else { "out/model.bin" };
    let model = model::Model::load(&gpu, path).map_err(|e| {
        format!("{path}: {e}。先训练一个:cargo run --release --example lesson-03 -- train 3000")
    })?;
    let vocab = data::Vocab::load();
    let opening = arg(0).unwrap_or(train::OPENING);
    let temperature = arg(1).map_or(Ok(train::TEMPERATURE), str::parse)?;
    let seed = arg(2).map_or(Ok(train::SEED), str::parse)?;
    println!("模型:{path}  温度 {temperature}  种子 {seed}\n");
    print!("{opening}");
    let show = |id| {
        print!("{}", vocab.decode(&[id]).replace('。', "。\n"));
        std::io::stdout().flush().unwrap();
    };
    write::write_poem(&gpu, &model, &vocab.encode(opening)?, temperature, &mut data::Rng(seed), show);
    println!();
    Ok(())
}
