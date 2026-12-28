//! With a clock: one training step after the other on every rung, at 128 and 1,024 tokens; then more tokens in a step;
//! then the strip, every piece of the last rung played by itself. Nothing here is run by the tests.

use crate::bench::{Bench, Run};
use crate::count::{Limits, PIECES, floor, piece, rungs, text};
use crate::kinds::{Kind, kinds};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::learner::Learner;
use nano_tensa::mixed::{Recipe, Trainer};
use nano_tensa::model::Model;
use nano_tensa::replay::{Line, Recording};
use nano_tensa::timeline::now;
use std::error::Error;

const COUNT: usize = 2;
const RUNS: usize = 7;

/// Long steps are run less often: seven of them in a row heat the chip until it slows down.
fn runs_of(tokens: usize) -> usize {
    if tokens < 1024 { RUNS } else { 3 }
}

/// A step of a rung: a learner of episode 12, or a trainer with a recipe.
enum Stepper<'a> {
    Learner(Learner<'a>),
    Trainer(Trainer<'a>),
}

impl Stepper<'_> {
    fn step(&mut self, pieces: &[[Tensor; 2]], batch: usize, counted: usize) -> Vec<Tensor> {
        match self {
            Stepper::Learner(learner) => {
                vec![learner.step(&pieces[0][0], &pieces[0][1], batch, 0.0, counted)]
            }
            Stepper::Trainer(trainer) => trainer.step(pieces, batch, 0.0, counted),
        }
    }

    fn recording(&self) -> &Recording {
        match self {
            Stepper::Learner(learner) => learner.recording().unwrap(),
            Stepper::Trainer(trainer) => trainer.recording().unwrap(),
        }
    }
}

/// Inputs and targets of pieces of `batch` texts each.
fn lessons(gpu: &Gpu, pieces: &[&[u32]], batch: usize) -> Vec<[Tensor; 2]> {
    let one = |piece: &&[u32]| {
        let chars = piece.len() / batch - 1;
        let rows = |shift: usize| -> Vec<u32> {
            (0..batch).flat_map(|b| piece[b * (chars + 1) + shift..][..chars].to_vec()).collect()
        };
        [gpu.ids(&rows(0)), gpu.ids(&rows(1))]
    };
    pieces.iter().map(one).collect()
}

/// Steps with a rate of 0: every step does the same work on the same weights. One before the clock, then `COUNT`,
/// the next always sent before the loss of the last is read. Returns the loss of a token too.
fn run(gpu: &Gpu, stepper: &mut Stepper, pieces: &[&[u32]], batch: usize, tokens: usize) -> (Run, f64) {
    let (mut start, mut loss, mut before) = (0.0, f64::NAN, None);
    for n in 0..=COUNT {
        if n == 1 {
            // The step before the clock has to be over, or the clock would count it too.
            gpu.wait();
            gpu.timeline.start();
            start = now();
        }
        let given = lessons(gpu, pieces, batch);
        let losses = stepper.step(&given, batch, tokens);
        gpu.send_list();
        if let Some((number, losses)) = before.replace((gpu.commit(), losses)) {
            gpu.finish(number);
            loss =
                losses.iter().flat_map(|l| gpu.look::<f32>(l)).map(|x| x as f64).sum::<f64>() / tokens as f64;
        }
    }
    let (number, _) = before.unwrap();
    gpu.finish(number);
    let end = now();
    gpu.wait();
    (Run { start, end, count: COUNT, spans: gpu.timeline.stop() }, loss)
}

fn ceiling_ms(recording: &Recording, limits: Limits) -> f64 {
    recording.steps.iter().map(|step| floor(step, limits)).sum()
}

/// Every rung; returns its rows, and leaves the last trainer for the strip.
pub fn ladder(bench: &Bench, folder: &str) -> Result<String, Box<dyn Error>> {
    let limits = Limits::load()?;
    let text = text(folder)?;
    let gpu = Gpu::new();
    let model = Model::open(&gpu, folder)?;
    let mut rows = vec![];
    let mut measure = |name: &str, recipe: Option<Recipe>, pieces: &[&[u32]], batch: usize| {
        let tokens: usize = pieces.iter().map(|piece| piece.len() - batch).sum();
        gpu.line.set(Line::Planned);
        gpu.wait();
        gpu.tidy();
        let mut stepper = match recipe {
            None => Stepper::Learner(Learner::new(&gpu, &model)),
            Some(recipe) => Stepper::Trainer(Trainer::new(&gpu, &model, recipe)),
        };
        let (_, mut loss) = run(&gpu, &mut stepper, pieces, batch, tokens);
        let ceiling = ceiling_ms(stepper.recording(), limits);
        let time = bench.runs(&format!("{tokens} {name}"), runs_of(tokens), tokens == 1024, || {
            let (run, one) = run(&gpu, &mut stepper, pieces, batch, tokens);
            loss = one;
            run
        });
        let memory = gpu.memory();
        println!(
            "  {tokens:>5} 个 token  {name:<34} {:>8.2} 毫秒,每秒 {:>7.0} 个,天花板的 {:>5.1} %,GPU 停着 {:>6.2},{:.2} GB",
            time.ms,
            tokens as f64 / time.ms * 1e3,
            ceiling / time.ms * 100.0,
            time.field("gpu_stands_still_ms"),
            memory as f64 / 1e9
        );
        rows.push(format!(
            "{{\"tokens\":{tokens},\"rung\":{name:?},\"loss\":{loss:.6},\"tokens_per_second\":{:.1},\"ceiling_ms\":{ceiling:.4},\"share_of_ceiling\":{:.4},\"gpu_bytes\":{memory},{}}}",
            tokens as f64 / time.ms * 1e3,
            ceiling / time.ms,
            time.json
        ));
    };
    for tokens in [128, 1024] {
        for (name, recipe) in rungs() {
            measure(name, recipe, &[&text[..=tokens]], 1);
        }
    }
    // More tokens in a step.
    let piece = 1024;
    let texts: Vec<&[u32]> = (0..2).map(|n| &text[n * (piece + 1)..(n + 1) * (piece + 1)]).collect();
    let two = texts[..2].concat();
    measure("two texts in one batch", Some(Recipe::BF16), &[&two], 2);
    measure("two texts, gathered", Some(Recipe::BF16), &texts[..2], 1);
    Ok(format!("\"rungs\":[\n{}\n]", rows.join(",\n")))
}

/// The strip of a step on the last rung: the ceiling of every piece, and what it takes when it runs by itself.
pub fn strip(bench: &Bench, folder: &str) -> Result<String, Box<dyn Error>> {
    let limits = Limits::load()?;
    let text = text(folder)?;
    let gpu = Gpu::new();
    let model = Model::open(&gpu, folder)?;
    let kinds_of: Vec<Kind> = PIECES.to_vec();
    let mut parts = vec![];
    for tokens in [128, 1024] {
        gpu.line.set(Line::Planned);
        gpu.wait();
        gpu.tidy();
        let mut stepper = Stepper::Trainer(Trainer::new(&gpu, &model, Recipe::BF16));
        let pieces: [&[u32]; 1] = [&text[..=tokens]];
        let whole = bench.runs(&format!("strip {tokens} whole"), runs_of(tokens), false, || {
            run(&gpu, &mut stepper, &pieces, 1, tokens).0
        });
        let recording = stepper.recording();
        let all = kinds(bench, &gpu, &format!("strip {tokens}"), recording, &kinds_of, 1, piece);
        let ceiling = |name: &str| -> f64 {
            recording.steps.iter().filter(|step| piece(step) == name).map(|step| floor(step, limits)).sum()
        };
        let least = ceiling_ms(recording, limits);
        let mut steps =
            vec![("ceiling".to_string(), "天花板:每一块的字节或乘法,按芯片的上限".to_string(), least)];
        let mut together = 0.0;
        for alone in &all {
            let ms = alone.time.field("gpu_ms");
            together += ms;
            steps.push((alone.kind.0.into(), alone.kind.1.into(), ms - ceiling(alone.kind.0)));
        }
        steps.push(("together".into(), "合在一起跑,和单独相加的差".into(), whole.field("gpu_ms") - together));
        steps.push(("still".into(), "GPU 停着".into(), whole.field("gpu_stands_still_ms")));
        let sum: f64 = steps.iter().map(|step| step.2).sum();
        let lines: Vec<String> = steps
            .iter()
            .map(|(name, title, ms)| {
                println!("  {ms:>9.3} 毫秒  {title}");
                format!("{{\"step\":{name:?},\"title\":{title:?},\"ms\":{ms:.4}}}")
            })
            .collect();
        println!("  {sum:>9.3} 毫秒  合计;实测 {:.3}", whole.ms);
        let alone: Vec<String> = all
            .iter()
            .map(|a| {
                format!(
                    "{{\"kind\":{:?},\"commands\":{},\"ceiling_ms\":{:.4},{}}}",
                    a.kind.0,
                    a.commands,
                    ceiling(a.kind.0),
                    a.time.json
                )
            })
            .collect();
        parts.push(format!(
            "{{\"tokens\":{tokens},\"wall_ms\":{:.4},\"tokens_per_second\":{:.1},\"share_of_ceiling\":{:.4},\"sum_ms\":{sum:.4},\n\"steps\":[\n{}\n],\n\"alone\":[\n{}\n]}}",
            whole.ms,
            tokens as f64 / whole.ms * 1e3,
            least / whole.ms,
            lines.join(",\n"),
            alone.join(",\n")
        ));
    }
    Ok(format!("\"recipe\":\"BF16\",\n\"apart\":[\n{}\n]", parts.join(",\n")))
}
