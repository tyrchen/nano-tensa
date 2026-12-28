//! Lesson 14: teach an open model something new, without moving its weights. Read TASK.md first.
//! This is the whole engine, but `small` and `tune` are the files in this folder, with blanks. With
//! `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-14                     the tests; they need no model
//! cargo run  --release --example lesson-14                     a tiny model learns eight texts, and the commands counted
//! cargo run  --release --example lesson-14 -- <model folder>   teach a real model to hide words in a poem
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
#[path = "../../src/model.rs"]
mod model;
#[path = "../../src/product.rs"]
mod product;
#[path = "../../src/replay.rs"]
mod replay;
#[cfg_attr(feature = "solution", path = "../../src/small.rs")]
mod small;
#[path = "../../src/tape.rs"]
mod tape;
#[cfg(test)]
mod tests;
#[path = "../../src/timeline.rs"]
mod timeline;
#[path = "../../src/train.rs"]
mod train;
#[cfg_attr(feature = "solution", path = "../../src/tune.rs")]
mod tune;
#[path = "../../src/weights.rs"]
mod weights;
#[path = "../../src/words.rs"]
mod words;
#[path = "../../src/write.rs"]
mod write;

use data::Rng;
use gpu::Gpu;
use model::{Config, Habits, Model, Parts};
use tape::Tape;
use tune::{Example, Plan, Tuner, evaluate, forward_loss, gather, teach};

const TINY: Config = Config {
    vocab: 96,
    context: 64,
    dim: 32,
    heads: 4,
    layers: 2,
    parts: Parts::Open { key_heads: 2, head_width: 12, wide: 64, slowest: 10_000.0, habits: Habits::QWEN3 },
};

/// Texts of different length without any sense. The first few tokens of each are the question.
fn nonsense(count: usize, seed: u64) -> Vec<Example> {
    let mut rng = Rng(seed);
    let one = |n: usize| {
        let tokens = (0..8 + n % 5).map(|_| 1 + (rng.next_u64() % 95) as u32).collect();
        Example { tokens, asked: 3 + n % 3 }
    };
    (0..count).map(one).collect()
}

/// Random weights fifty times larger than at the start of training: a model that has something to say.
fn lively(gpu: &Gpu) -> Model {
    let mut model = Model::new(gpu, TINY, 3);
    for weight in &mut model.weights {
        *weight = gpu.tensor(&gpu.read(weight).iter().map(|x| x * 50.0).collect::<Vec<f32>>(), weight.shape);
    }
    model
}

fn count(gpu: &Gpu, work: impl FnOnce()) -> usize {
    gpu.wait();
    let before = gpu.sent.get();
    work();
    gpu.wait();
    gpu.sent.get() - before
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new();
    if let Some(folder) = std::env::args().nth(1) {
        return real(&gpu, &folder);
    }
    let mut model = lively(&gpu);
    small::attach(&gpu, &mut model, &small::PLACES, 4, small::SCALE, 5);
    let lessons = nonsense(8, 1);
    let all: Vec<&Example> = lessons.iter().collect();
    let numbers: usize = small::thin(&model).iter().map(|x| x.len()).sum();
    println!("{} 个权重不动,旁边挂上 {numbers} 个数来学。", TINY.parameters());
    let everything = count(&gpu, || {
        let mut tape = Tape::forgetful(&gpu);
        let (loss, _) = forward_loss(&mut tape, &model, &all);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        // Whoever holds the gradients wants them.
        gpu.wait();
    });
    let less = count(&gpu, || drop(gather(&gpu, &model, &all, 8)));
    println!("正着算再倒着算:全部都算 {everything} 条命令,只算有人要的 {less} 条。\n");
    let plan = Plan { steps: 300, batch: 8, portion: 4, rate: 0.02, climb: 10, ..Plan::default() };
    let mut tuner = Tuner::new(&gpu, &model);
    println!("第 {:>3} 步  损失 {:.3}", 0, evaluate(&gpu, &model, &lessons, 8));
    for until in [50, 100, 200, 300] {
        teach(&gpu, &model, &mut tuner, &lessons, &plan, until, |_| ());
        println!("第 {until:>3} 步  损失 {:.3}", evaluate(&gpu, &model, &lessons, 8));
    }
    let folded = small::fold_all(&gpu, &model);
    println!("折进权重以后,损失 {:.3}", evaluate(&gpu, &folded, &lessons, 8));
    Ok(())
}

/// Eight characters a viewer may like to see in a poem.
const HEADS: [&str; 2] = ["润物无声", "春风又绿"];

/// Teach a real model with the poems of data/train.txt, and let it write.
fn real(gpu: &Gpu, folder: &str) -> Result<(), Box<dyn std::error::Error>> {
    let words = words::Words::open(&format!("{folder}/tokenizer.json"))?;
    let ask = |heads: &str| {
        let spaced: Vec<String> = heads.chars().map(String::from).collect();
        format!("写一首藏头诗，四句，每句五个字，每句的第一个字依次是：{}。", spaced.join("、"))
    };
    let lesson = |poem: &str| {
        let heads: String = poem.split(['，', '。']).filter_map(|line| line.chars().next()).collect();
        Example::new(&words, &ask(&heads), poem)
    };
    let poems = |path: &str| -> std::io::Result<Vec<Example>> {
        let text = std::fs::read_to_string(path)?;
        Ok(text.lines().filter(|poem| poem.chars().count() == 24).map(lesson).collect()) // four lines of five
    };
    let (lessons, held) = (poems("data/train.txt")?, poems("data/val.txt")?);
    println!(
        "{} 首诗用来教,{} 首用来检验,漏题 {} 首",
        lessons.len(),
        held.len(),
        tune::leaks(&lessons, &held)
    );
    let mut model = Model::open(gpu, folder)?;
    let show = |model: &Model| {
        let ends = [words.mark("<|im_end|>"), words.mark("<|endoftext|>")];
        for heads in HEADS {
            let page = chat::page(&words, &[("user", ask(heads))], false);
            let answer = write::write(gpu, model, &page, 64, |scores| {
                Some(write::pick(scores, 0.0, &mut Rng(0))).filter(|next| !ends.contains(next))
            });
            println!("  {heads}:{}", String::from_utf8_lossy(&words.decode(&answer)).replace('\n', " "));
        }
    };
    println!("教以前:");
    show(&model);
    small::attach(gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
    let plan = Plan { steps: 300, ..Plan::default() };
    let mut tuner = Tuner::new(gpu, &model);
    for until in [100, 200, 300] {
        teach(gpu, &model, &mut tuner, &lessons, &plan, until, |_| ());
        println!("第 {until} 步  检验损失 {:.3}", evaluate(gpu, &model, &held, 8));
        show(&model);
    }
    std::fs::create_dir_all("out")?;
    small::save(gpu, &small::list(gpu, &model), false, "out/lesson-14.safetensors")?;
    println!("学到的都在 out/lesson-14.safetensors 里");
    Ok(())
}
