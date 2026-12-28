//! Lesson 15: many people at one engine. Read TASK.md first.
//! This is the whole engine, but `serve` is the file in this folder, with blanks. With `--features solution` it is the
//! engine's own.
//!
//! cargo test --release --example lesson-15                            the tests; they need no model and no GPU
//! cargo run  --release --example lesson-15                            40 people, four ways to serve them, counted
//! cargo run  --release --example lesson-15 -- <model folder> [port]   a server that runs on your scheduler
#![allow(unused, clippy::diverging_sub_expression)]

#[path = "../../src/ahead.rs"]
mod ahead;
#[path = "../../src/attention.rs"]
mod attention;
#[path = "../../src/bench.rs"]
mod bench;
#[path = "../../src/chat.rs"]
mod chat;
#[path = "../../src/crowd.rs"]
mod crowd;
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
#[path = "../../examples/serve/machine.rs"]
mod machine;
#[path = "../../src/model.rs"]
mod model;
#[path = "../../src/product.rs"]
mod product;
#[path = "../../src/replay.rs"]
mod replay;
#[cfg_attr(feature = "solution", path = "../../src/serve.rs")]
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
#[path = "../../src/weights.rs"]
mod weights;
#[path = "../../src/words.rs"]
mod words;
#[path = "../../src/write.rs"]
mod write;

use data::Rng;
use machine::Machine;
use serve::{Request, Scheduler, Settings};

/// 40 people. Half of them have the same first 200 tokens in their questions. The answers are of very different length.
fn people() -> Vec<Request> {
    let mut rng = Rng(15);
    let mut below = |n: usize| (rng.uniform() * n as f32) as usize % n;
    let mut one = |i: usize| {
        let mut text: Vec<u32> =
            if i.is_multiple_of(2) { (0..200).map(|j| j * j % 90).collect() } else { vec![] };
        text.extend((0..10 + below(60)).map(|_| below(90) as u32));
        Request { text, room: [10, 20, 40, 200][below(4)], temperature: 0.0, seed: 1 }
    };
    (0..40).map(&mut one).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(folder) = args.first() {
        let port = args.get(1).map_or(Ok(8015), |port| port.parse())?;
        return server::start(&gpu::Gpu::new(), folder, port, 4.0);
    }
    let plain = Settings { people: 1, rows: 256, guesses: 0, keep: false, together: false, ends: vec![] };
    let ways = [
        ("一个一个来", plain.clone()),
        ("8 个一批,等最长的", Settings { people: 8, together: true, ..plain.clone() }),
        ("8 个位置,随到随走", Settings { people: 8, ..plain.clone() }),
        ("再记住开头", Settings { people: 8, keep: true, ..plain }),
    ];
    println!("40 个人,在没有模型的小机器上数一数:\n  权重走几趟   读过几个 token");
    for (name, settings) in ways {
        let (mut scheduler, mut machine) = (Scheduler::new(settings, 100), Machine::new(100, 90));
        for request in people() {
            scheduler.join(request)?;
        }
        let (mut passes, mut tokens) = (0, 0);
        while !scheduler.is_empty() {
            let pass = scheduler.plan();
            passes += 1;
            tokens += pass.iter().map(|piece| piece.tokens.len()).sum::<usize>();
            let numbers = machine.compute(&pass);
            machine.learn(&mut scheduler, &pass, &numbers);
        }
        println!("  {passes:>10} {tokens:>15}   {name}");
    }
    Ok(())
}
