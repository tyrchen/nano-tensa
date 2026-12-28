//! Lesson 12: an executor that records once and plays again and again. Read TASK.md first.
//! This is the whole engine, but `replay` is the file in this folder, with blanks. With `--features solution` it is the
//! engine's own.
//!
//! cargo test --release --example lesson-12                     the tests; they need no model
//! cargo run  --release --example lesson-12                     your plan for one token, and what it is worth
//! cargo run  --release --example lesson-12 -- <model folder>   talk with a model that runs on your executor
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
#[path = "../../src/fuse.rs"]
mod fuse;
#[path = "../../src/gpu.rs"]
mod gpu;
#[path = "../../src/json.rs"]
mod json;
#[path = "../../src/learner.rs"]
mod learner;
#[path = "../../src/model.rs"]
mod model;
#[path = "../../src/product.rs"]
mod product;
#[cfg_attr(feature = "solution", path = "../../src/replay.rs")]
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
#[path = "../../src/words.rs"]
mod words;
#[path = "../../src/write.rs"]
mod write;

use ahead::Writer;
use gpu::Gpu;
use model::{Config, Habits, Model, Parts};
use replay::Line;
use timeline::now;

/// A Qwen3 with random weights: large enough for a plan, small enough to need no download.
const CONFIG: Config = Config {
    vocab: 4096,
    context: 4096,
    dim: 512,
    heads: 8,
    layers: 12,
    parts: Parts::Open { key_heads: 4, head_width: 64, wide: 1536, slowest: 1e6, habits: Habits::QWEN3 },
};

/// Milliseconds for a token, the middle one of five tries with 200 tokens each.
fn time(gpu: &Gpu, mut write: impl FnMut(usize)) -> f64 {
    let mut once = || {
        gpu.wait();
        let start = now();
        write(200);
        gpu.wait();
        (now() - start) * 1e3 / 200.0
    };
    let mut all = [0; 5].map(|_| once());
    all.sort_by(f64::total_cmp);
    all[2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new();
    if let Some(folder) = std::env::args().nth(1) {
        let model = Model::open(&gpu, &folder)?;
        return chat::chat(&gpu, &words::Words::open(&format!("{folder}/tokenizer.json"))?, &model, 1);
    }
    let model = Model::new(&gpu, CONFIG, 1);
    let mut writer = Writer::new(&gpu, &model, true);
    let mut id = writer.read(&gpu.ids(&[1, 2, 3]));
    (0..3).for_each(|_| id = writer.next(&id));
    let recording = writer.recording().expect("three tokens are enough for a recording");
    let sheet = &recording.sheet;
    let rounds = sheet.rounds.iter().max().unwrap() + 1;
    let inner: usize =
        sheet.bytes.iter().zip(&sheet.inner).filter(|(_, inner)| **inner).map(|(b, _)| b).sum();
    let follows: usize = recording.steps.iter().map(|step| step.follows.len()).sum();
    println!("{}\n\n一个 {} 层的小模型,权重是随机的。你给一个 token 排的计划:\n", gpu.name(), CONFIG.layers);
    println!("  {} 条命令,排成 {rounds} 轮", recording.steps.len());
    println!("  中间结果各占各的要 {inner} 字节,让出地方以后 {} 字节", recording.bytes);
    println!("  下一个 token 要改 {follows} 个数,缓存还放得下 {} 个 token\n", recording.room());

    let question = [1, 2, 3];
    gpu.line.set(Line::Stops);
    let choose = |scores: &[f32]| Some(write::pick(scores, 0.0, &mut data::Rng(0)));
    let stops = time(&gpu, |count| drop(write::write(&gpu, &model, &question, count, choose)));
    gpu.line.set(Line::Planned);
    let played = time(&gpu, |count| drop(ahead::write(&gpu, &model, &question, count, choose)));
    let ahead = time(&gpu, |count| drop(ahead::write_ahead(&gpu, &model, &question, count, |_| true)));
    println!("写一个 token,毫秒(别的程序也在用 GPU 的话,不准):\n");
    println!("  每次重新排,CPU 停下来等    {stops:>7.3}");
    println!("  放录音,CPU 挑下一个        {played:>7.3}");
    println!("  放录音,两个 token 在路上   {ahead:>7.3}");
    Ok(())
}
