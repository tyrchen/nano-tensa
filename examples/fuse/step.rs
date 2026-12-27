//! One training step of Qwen3-0.6B on every level of src/fuse.rs: how long, how many commands, and how much memory.

use crate::bench::Bench;
use crate::replay::Replay;
use crate::spy::Spy;
use crate::token::{kinds, names};
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, total};
use nano_tensa::words::Words;
use std::error::Error;
use std::time::Instant;

/// Each row changes one thing.
const WAYS: [(&str, Fuse, bool); 5] = [
    ("as in episode 10", Fuse::Off, false),
    ("a tape that forgets", Fuse::Off, true),
    ("every step its own kernel, by the compiler", Fuse::Alone, true),
    ("fused", Fuse::Chains, true),
    ("fused, and kernels by hand", Fuse::Best, true),
];

fn one(gpu: &Gpu, model: &Model, optimizer: &mut AdamW, text: &[u32], forgets: bool) -> f64 {
    let chars = text.len() - 1;
    let mut tape = if forgets { Tape::forgetful(gpu) } else { Tape::new(gpu) };
    let (tokens, targets) = (gpu.ids(&text[..chars]), gpu.ids(&text[1..]));
    let scores = model.forward(&mut tape, &tokens, 1, None);
    let loss = tape.cross_entropy(scores, &targets);
    let seed = tape.value(loss);
    tape.backward(loss, seed);
    // A rate of 0: every step does the same work on the same model.
    optimizer.step(&tape, model, 0.0, chars);
    total(gpu, &tape.value(loss)) / chars as f64
}

/// Returns what goes into film/fuse-step.json.
pub fn step(bench: &Bench, folder: &str) -> Result<String, Box<dyn Error>> {
    let gpu = Gpu::new();
    let spy = Spy::new(&gpu);
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let model = Model::open(&gpu, folder)?;
    let text =
        words.encode(&std::fs::read_to_string("data/train.txt")?.chars().take(4000).collect::<String>());
    let mut optimizer = AdamW::new(&gpu, &model);
    gpu.wait();
    let replay = Replay::new(bench.chip);
    let mut rows = vec![];
    for chars in [128, 1024] {
        for (way, level, forgets) in WAYS {
            gpu.fuse.set(level);
            gpu.tidy();
            let text = &text[..=chars];
            let compiled = gpu.compiling.get();
            let loss = one(&gpu, &model, &mut optimizer, text, forgets);
            let compiled = (gpu.compiling.get() - compiled) * 1e3;
            let bytes = gpu.memory();
            let wall = bench.time_runs(&format!("{chars} {way} wall"), [1, 7], || {
                let clock = Instant::now();
                one(&gpu, &model, &mut optimizer, text, forgets);
                clock.elapsed().as_secs_f64() * 1e3
            });
            let on_the_gpu = bench.time_runs(&format!("{chars} {way} gpu"), [1, 7], || {
                gpu.seconds.set(0.0);
                one(&gpu, &model, &mut optimizer, text, forgets);
                gpu.seconds.get() * 1e3
            });
            let mut parts = String::new();
            let commands;
            if chars == 128 {
                let seen = spy.watch_and_hold(|| {
                    one(&gpu, &model, &mut optimizer, text, forgets);
                });
                commands = seen.len();
                let names = names(&gpu, &seen);
                parts = format!(
                    ",\n \"kinds\":[{}]",
                    kinds(bench, &replay, &format!("{chars} {way}"), &names, &seen, 1)
                );
            } else {
                commands = spy
                    .watch(|| {
                        one(&gpu, &model, &mut optimizer, text, forgets);
                    })
                    .len();
            }
            println!(
                "  {chars:>5} 个词元  {way:<44} {commands:>5} 条命令  墙上 {:>7.1} 毫秒,GPU {:>7.1} 毫秒,{:.2} GB",
                wall.ms,
                on_the_gpu.ms,
                bytes as f64 / 1e9
            );
            rows.push(format!(
                "{{\"tokens\":{chars},\"way\":{way:?},\"level\":\"{level:?}\",\"forgets\":{forgets},\"commands\":{commands},\"loss\":{loss:.6},\"gpu_bytes_after_a_step\":{bytes},\"compiling_ms_the_first_time\":{compiled:.2},\n \"wall\":{{{}}},\n \"gpu\":{{{}}}{parts}}}",
                wall.json, on_the_gpu.json
            ));
        }
    }
    Ok(rows.join(",\n"))
}
