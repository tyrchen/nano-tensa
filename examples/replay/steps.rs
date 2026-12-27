//! One training step after the other, on every rung: the time, the pauses of the GPU, and the memory.

use crate::bench::{Bench, Run};
use crate::kinds::{Kind, kinds};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::learner::Learner;
use nano_tensa::model::Model;
use nano_tensa::replay::{Line, Step};
use nano_tensa::tape::Tape;
use nano_tensa::timeline::now;
use nano_tensa::train::AdamW;
use nano_tensa::words::Words;
use std::error::Error;

#[derive(Clone, Copy, PartialEq)]
enum Way {
    /// Walk through the model for every step.
    Anew,
    /// Play a recording, and look at the loss before the next step.
    Played,
    /// Send the next step before looking.
    TwoAhead,
}

const ALL: usize = usize::MAX;
/// Each rung changes one thing.
const RUNGS: [(&str, Line, usize, Way); 7] = [
    ("as in episode 11", Line::Stops, ALL, Way::Anew),
    ("no stop for new numbers", Line::Early, ALL, Way::Anew),
    ("sent in pieces of 32", Line::Early, 32, Way::Anew),
    ("side by side", Line::SideBySide, 32, Way::Anew),
    ("rounds and planned memory", Line::Planned, 32, Way::Anew),
    ("played from a recording", Line::Planned, 32, Way::Played),
    ("two on their way", Line::Planned, 32, Way::TwoAhead),
];

const COUNT: usize = 2;
const RUNS: usize = 7;

const KINDS: [Kind; 6] = [
    ("products", "矩阵乘法,来回都算"),
    ("attention", "注意力,来回都算"),
    ("adamw", "更新权重"),
    ("loss", "损失和词表的梯度"),
    ("embed", "查表"),
    ("small", "其余的小计算"),
];

fn kind(step: &Step) -> &'static str {
    match step.name.as_str() {
        name if name.starts_with("matmul") => "products",
        name if name.starts_with("attend") => "attention",
        name if name.starts_with("cross_entropy") => "loss",
        "adamw" => "adamw",
        name if name.starts_with("embed") => "embed",
        _ => "small",
    }
}

/// Steps on one text with a rate of 0, so that every step does the same work on the same model. One step before the
/// clock starts, then `COUNT`. Returns the loss as well.
fn run(
    gpu: &Gpu,
    model: &Model,
    mut step: impl FnMut(&Tensor, &Tensor) -> Tensor,
    text: &[u32],
    ahead: bool,
) -> (Run, f64) {
    let chars = text.len() - 1;
    let mut start = 0.0;
    let mut loss = f64::NAN;
    let mut before: Option<(usize, Tensor)> = None;
    assert!(model.weights.iter().all(|weight| !weight.four));
    for n in 0..=COUNT {
        if n == 1 {
            gpu.timeline.start();
            start = now();
        }
        let (tokens, targets) = (gpu.ids(&text[..chars]), gpu.ids(&text[1..]));
        let losses = step(&tokens, &targets);
        gpu.send_list();
        let newest = (gpu.commit(), losses);
        let done = if ahead { before.replace(newest) } else { Some(newest) };
        if let Some((number, losses)) = done {
            gpu.finish(number);
            loss = gpu.look::<f32>(&losses).iter().map(|&x| x as f64).sum::<f64>() / chars as f64;
        }
    }
    let end = now();
    gpu.wait();
    (Run { start, end, count: COUNT, spans: gpu.timeline.stop() }, loss)
}

/// Returns what goes into film/replay-step.json.
pub fn steps(bench: &Bench, folder: &str) -> Result<String, Box<dyn Error>> {
    let gpu = Gpu::new();
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let model = Model::open(&gpu, folder)?;
    let text =
        words.encode(&std::fs::read_to_string("data/train.txt")?.chars().take(4000).collect::<String>());
    let (mut rows, mut parts) = (vec![], vec![]);
    for chars in [128, 1024] {
        let text = &text[..=chars];
        let mut right = None;
        for (name, line, piece, way) in RUNGS {
            gpu.line.set(line);
            gpu.piece.set(piece);
            gpu.wait();
            gpu.tidy();
            // Only one of the two holds the averages of the optimizer.
            let (mut optimizer, mut learner) = match way {
                Way::Anew => (Some(AdamW::new(&gpu, &model)), None),
                _ => (None, Some(Learner::new(&gpu, &model))),
            };
            let mut step = |tokens: &Tensor, targets: &Tensor| {
                if let Some(learner) = &mut learner {
                    return learner.step(tokens, targets, 1, 0.0, chars);
                }
                gpu.timeline.time("walk through the model", || {
                    let mut tape = Tape::forgetful(&gpu);
                    let scores = model.forward(&mut tape, tokens, 1, None);
                    let loss = tape.cross_entropy(scores, targets);
                    let seed = tape.value(loss);
                    tape.backward(loss, seed);
                    optimizer.as_mut().unwrap().step(&tape, &model, 0.0, chars);
                    tape.finish(loss)
                })
            };
            let mut loss = f64::NAN;
            // Before the clock: the kernels are made, and the memory is there.
            let _ = run(&gpu, &model, &mut step, text, false);
            let time = bench.runs(&format!("{chars} {name}"), RUNS, chars == 128, || {
                let (run, one) = run(&gpu, &model, &mut step, text, way == Way::TwoAhead);
                loss = one;
                run
            });
            // A time from an earlier start brings no loss with it.
            if loss.is_nan() {
                loss = run(&gpu, &model, &mut step, text, false).1;
            }
            let memory = gpu.memory();
            let right = *right.get_or_insert(loss);
            assert!((loss - right).abs() < 1e-4 * right, "{name}: {loss} instead of {right}");
            println!(
                "  {chars:>5} 个 token  {name:<26} {:>8.2} 毫秒,GPU {:>8.2},停着 {:>6.2},命令缓冲 {},{:.2} GB",
                time.ms,
                time.field("gpu_ms"),
                time.field("gpu_stands_still_ms"),
                time.field("command_buffers"),
                memory as f64 / 1e9
            );
            rows.push(format!(
                "{{\"tokens\":{chars},\"rung\":{name:?},\"loss\":{loss:.6},\"gpu_bytes\":{memory},{}}}",
                time.json
            ));
        }
    }
    // Which commands take the time now? This spoils the weights, so it comes last.
    for chars in [128, 1024] {
        gpu.wait();
        gpu.tidy();
        gpu.line.set(Line::Planned);
        let mut learner = Learner::new(&gpu, &model);
        let text = &text[..=chars];
        drop(learner.step(&gpu.ids(&text[..chars]), &gpu.ids(&text[1..]), 1, 0.0, chars));
        let all = kinds(bench, &gpu, &format!("{chars}"), learner.recording().unwrap(), &KINDS, 1, kind);
        let one = |alone: &crate::kinds::Alone| {
            let (name, title) = alone.kind;
            format!(
                "{{\"kind\":{name:?},\"title\":{title:?},\"commands\":{},{}}}",
                alone.commands, alone.time.json
            )
        };
        let all: Vec<String> = all.iter().map(one).collect();
        parts.push(format!("{{\"tokens\":{chars},\"kinds\":[\n  {}]}}", all.join(",\n  ")));
    }
    Ok(format!("\"rungs\":[\n{}\n],\n\"apart\":[\n{}\n]", rows.join(",\n"), parts.join(",\n")))
}
