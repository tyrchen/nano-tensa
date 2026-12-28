//! Lesson 16: the whole engine, a kernel more and a family of models more. Read TASK.md first.
//! Five files are those in this folder, with blanks. With `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-16                     the tests; they need no model
//! cargo run  --release --example lesson-16                     a tiny model is taught, pressed and asked, in one go
//! cargo run  --release --example lesson-16 -- <model folder>   talk with an open model of either family
#![allow(unused, clippy::diverging_sub_expression)]

#[path = "../../src/ahead.rs"]
mod ahead;
#[path = "../../src/attention.rs"]
mod attention;
#[path = "../../src/bench.rs"]
mod bench;
#[cfg_attr(feature = "solution", path = "../../src/chat.rs")]
mod chat;
#[cfg_attr(feature = "solution", path = "../../src/crowd.rs")]
mod crowd;
#[path = "../../src/data.rs"]
mod data;
#[cfg_attr(feature = "solution", path = "../../src/dice.rs")]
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
#[path = "../../src/limits.rs"]
mod limits;
#[path = "../../src/mixed.rs"]
mod mixed;
#[cfg_attr(feature = "solution", path = "../../src/model.rs")]
mod model;
#[path = "../../src/product.rs"]
mod product;
#[path = "../../src/replay.rs"]
mod replay;
#[path = "../../src/serve.rs"]
mod serve;
#[path = "../../src/server.rs"]
mod server;
#[path = "../../src/small.rs"]
mod small;
#[path = "../../src/tape.rs"]
mod tape;
#[cfg(test)]
mod tests;
#[path = "../../src/timeline.rs"]
mod timeline;
#[path = "../../src/together.rs"]
mod together;
#[path = "../../src/train.rs"]
mod train;
#[path = "../../src/tune.rs"]
mod tune;
#[path = "../../src/weights.rs"]
mod weights;
#[path = "../../src/words.rs"]
mod words;
#[path = "../../src/write.rs"]
mod write;

use crowd::Engine;
use data::Rng;
use gpu::Gpu;
use model::{Config, Habits, Model, Parts};
use serve::{Request, Settings};
use std::error::Error;
use tune::{Example, Plan};
use words::Words;

/// A model of the ERNIE family, small enough to need no download.
const TINY: Config = Config {
    vocab: 96,
    context: 256,
    dim: 64,
    heads: 4,
    layers: 2,
    parts: Parts::Open { key_heads: 2, head_width: 16, wide: 96, slowest: 10_000.0, habits: Habits::ERNIE },
};

/// Random weights, but large enough for a model that has something to say.
fn tiny(gpu: &Gpu) -> Model {
    let mut model = Model::new(gpu, TINY, 3);
    for weight in &mut model.weights {
        *weight = gpu.tensor(&gpu.read(weight).iter().map(|x| x * 30.0).collect::<Vec<_>>(), weight.shape);
    }
    model
}

/// Eight texts to learn by heart: a question of four tokens, and an answer of eight.
fn texts() -> Vec<Example> {
    let mut rng = Rng(16);
    let one = |_| Example { tokens: (0..12).map(|_| 1 + (rng.next_u64() % 95) as u32).collect(), asked: 4 };
    (0..8).map(one).collect()
}

const PLAN: Plan =
    Plan { steps: 600, batch: 8, portion: 4, rate: 0.01, climb: 10, every: 100, seed: 1, keep: 0.9 };

/// Ask all questions at once.
fn ask(engine: &mut Engine, texts: &[Example]) -> Vec<Vec<u32>> {
    for text in texts {
        let request = Request { text: text.tokens[..4].to_vec(), room: 8, temperature: 0.0, seed: 1 };
        engine.scheduler.join(request).unwrap();
    }
    let mut answers = vec![vec![]; texts.len()];
    while !engine.scheduler.is_empty() {
        for news in engine.step() {
            answers[news.id as usize - 1].extend(news.tokens);
        }
    }
    answers
}

/// How many answers are the ones that were taught?
fn right(answers: &[Vec<u32>], texts: &[Example]) -> usize {
    answers.iter().zip(texts).filter(|(answer, text)| answer[..] == text.tokens[4..]).count()
}

const SETTINGS: Settings =
    Settings { people: 8, rows: 64, guesses: 0, keep: false, together: false, ends: vec![] };

fn main() -> Result<(), Box<dyn Error>> {
    let gpu = Gpu::new();
    if let Some(folder) = std::env::args().nth(1) {
        let words = Words::open(&format!("{folder}/tokenizer.json"))?;
        return chat::chat(&gpu, &words, &Model::open(&gpu, &folder)?, 1);
    }
    let texts = texts();
    println!("一个很小的模型,八段文字。每段先给 4 个 token,要它接着说 8 个。");
    let count = |engine: &mut Engine| right(&ask(engine, &texts), &texts);
    let before = count(&mut Engine::new(&gpu, &tiny(&gpu), SETTINGS, 16));
    println!("教以前,对了 {before} 段");
    // It has seen these texts: this shows that the parts fit together, not that it has learned anything of use.
    let (model, [from, to]) = together::learn(&gpu, tiny(&gpu), [&texts, &texts], &PLAN);
    println!("教的时候每个数有一成的机会丢掉;损失从 {from:.3} 到 {to:.3}");
    println!("八个人一起问:对了 {} 段", count(&mut Engine::new(&gpu, &model, SETTINGS, 16)));
    // Pressing costs such a tiny model more than a large one, and now and then an answer.
    let model = together::press(&gpu, model);
    let mut engine = Engine::new(&gpu, &model, SETTINGS, 16);
    println!("在内存里压成 4 比特,再问一遍:对了 {} 段", count(&mut engine));
    let passes = engine.passes.as_ref().unwrap();
    println!("录了 {} 趟,放了 {} 趟。中间没有写过一个文件。", passes.recorded, passes.played);
    Ok(())
}
