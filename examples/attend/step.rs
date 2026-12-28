//! One whole training step of Qwen3-0.6B on one text, longer and longer: with the table of scores and without it.
//! How long it takes, and how much memory the program holds at the end of a step.

use crate::chip::Chip;
use nano_tensa::attention::Attention;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::replay::Line;
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, total};
use nano_tensa::words::Words;
use std::error::Error;
use std::time::Instant;

const LENGTHS: [usize; 9] = [128, 192, 256, 384, 512, 1024, 1536, 2048, 4096];
/// All tables of a step together may take this much, beside the model, its gradients and the optimizer. More than
/// that and a Mac with 64 GB starts to swap.
const MOST: usize = 20 << 30;
const ROUNDS: usize = 7;
/// See examples/limits: what `Chip::pace` says when this chip runs freely.
const USUAL_PACE: f64 = 6970.0;

/// The clock on the wall and the GPU's own, in milliseconds, and the loss.
fn step(gpu: &Gpu, model: &Model, optimizer: &mut AdamW, text: &[u32]) -> [f64; 3] {
    let chars = text.len() - 1;
    gpu.seconds.set(0.0);
    let clock = Instant::now();
    let mut tape = Tape::new(gpu);
    let scores = model.forward(&mut tape, &gpu.ids(&text[..chars]), 1, None);
    let loss = tape.cross_entropy(scores, &gpu.ids(&text[1..]));
    let seed = tape.value(loss);
    tape.backward(loss, seed);
    // A rate of 0: every step does the same work on the same model.
    optimizer.step(&tape, model, 0.0, chars);
    let loss = total(gpu, &tape.value(loss)) / chars as f64;
    [clock.elapsed().as_secs_f64() * 1e3, gpu.seconds.get() * 1e3, loss]
}

/// Returns what goes into film/attend-step.json.
pub fn steps(chip: &Chip, folder: &str) -> Result<String, Box<dyn Error>> {
    let gpu = Gpu::new();
    gpu.fuse.set(Fuse::Off); // as it was in episode 10
    gpu.line.set(Line::Stops);
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let model = Model::open(&gpu, folder)?;
    let poems = std::fs::read_to_string("data/train.txt")?;
    let mut text: Vec<u32> = vec![];
    for poem in poems.lines() {
        text.extend(words.encode(&format!("{poem}\n")));
        if text.len() > LENGTHS[LENGTHS.len() - 1] {
            break;
        }
    }
    let mut optimizer = AdamW::new(&gpu, &model);
    gpu.wait();
    gpu.tidy();
    let ready = gpu.memory();
    println!("  model and optimizer: {ready} bytes");
    let config = model.config;
    let mut rows = vec![];
    for chars in LENGTHS {
        // Scores and shares, and the gradients of both, for every layer and head.
        let tables = 4 * 4 * config.layers * config.heads * chars * chars;
        for (how, name) in [(Attention::Table, "table"), (Attention::Stream, "stream")] {
            let head = format!("\"tokens\":{chars},\"attention\":{name:?}");
            if how == Attention::Table && tables > MOST {
                println!("  {chars:>5} {name:<7} not run: {tables} bytes of tables");
                rows.push(format!(
                    "{{{head},\"table_bytes\":{tables},\"not_run\":\"the tables do not fit\"}}"
                ));
                continue;
            }
            gpu.attention.set(how);
            gpu.tidy();
            let mut run = || step(&gpu, &model, &mut optimizer, &text[..=chars]);
            run();
            let held = gpu.memory();
            let fit = || chip.pace() > 0.95 * USUAL_PACE;
            let middle = |rounds: &[[f64; 3]], which: usize| {
                let mut sorted: Vec<f64> = rounds.iter().map(|round| round[which]).collect();
                sorted.sort_by(f64::total_cmp);
                (sorted[ROUNDS / 2], sorted[0])
            };
            let steady = |rounds: &Vec<[f64; 3]>| middle(rounds, 0).0 < 1.05 * middle(rounds, 0).1;
            let (rounds, note) = chip.quiet.moment(fit, || (0..ROUNDS).map(|_| run()).collect(), steady);
            let (wall, on_gpu, loss) = (middle(&rounds, 0).0, middle(&rounds, 1).0, rounds[0][2]);
            println!(
                "  {chars:>5} {name:<7} {wall:>9.1} ms, GPU {on_gpu:>9.1}, {held:>12} bytes, loss {loss:.5}"
            );
            let list: Vec<String> = rounds.iter().map(|round| format!("{:.2}", round[0])).collect();
            let [before, during, after] = note.others;
            rows.push(format!(
                "{{{head},\"ms\":{wall:.2},\"gpu_ms\":{on_gpu:.2},\"loss\":{loss:.6},\"gpu_bytes_after_a_step\":{held},\"of_it_model_and_optimizer\":{ready},\"table_bytes\":{},\"rounds_ms\":[{}],\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{},\"provisional\":{},\"steady\":{}}}",
                if how == Attention::Table { tables } else { 0 },
                list.join(","),
                note.attempts,
                note.disturbed || !note.fit,
                note.steady
            ));
        }
    }
    Ok(rows.join(",\n"))
}
