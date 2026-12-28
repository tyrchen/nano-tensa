//! The two numbers at the end of every episode: how many characters a second the engine writes, and how
//! long one training step takes. Always the same work, so that later episodes can be compared:
//!
//! - writing: the opening 春风, then 60 characters one by one with the KV cache, temperature 0.8, seed 1.
//!   The end mark is taken for a character like any other, so the length never changes.
//! - training: one whole step (read a batch, forward, backward, AdamW, loss) on the first 64 poems.
//!
//! The model is a new one with random weights: the speed does not depend on what the numbers are, and
//! nothing has to be trained first.
//!
//! With the folder of an open model, the same two numbers for that model:
//!
//! - writing: read a question (24 tokens for Qwen3-0.6B), then 60 tokens one by one, always the likeliest.
//! - training: one whole step on one text of 128 tokens.
//!
//!   cargo run --release --example pace -- 6 out/qwen3 save
//!   cargo run --release --example pace -- 9 out/qwen3 out/qwen3-four save    # write with 4 bits, train with FP32
//!   cargo run --release --example pace -- 3            # show the numbers for episode 3
//!   cargo run --release --example pace -- 3 save       # and append them to film/pace.json, if they count
//!   cargo run --release --example pace -- 3 save now   # do not wait for a quiet GPU; mark them provisional
//!
//! In episodes 14 and 15 the open model writes with a small part beside its weights, and the training step teaches only
//! that part (src/small.rs), with the same 128 tokens. Episode 16 teaches all weights again.
//!
//! A provisional row is replaced by the next one of the same episode and model. A row that counts is never replaced.

#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;

use chip::Chip;
use idle::Quiet;
use nano_tensa::ahead::{self, write_ahead};
use nano_tensa::chat::page;
use nano_tensa::data::{self, END, PADDING, Rng, Vocab, load_poems};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::learner::Learner;
use nano_tensa::mixed::{Recipe, Trainer};
use nano_tensa::model::{CONFIG, Model};
use nano_tensa::small;
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, BATCH, OPENING, SEED, TEMPERATURE, forward_loss, total};
use nano_tensa::tune::{Example, Tuner, gather};
use nano_tensa::words::Words;
use nano_tensa::write::{pick, sample, write};
use std::collections::VecDeque;
use std::process::Command;
use std::time::{Duration, Instant};

const CHARACTERS: usize = 60;
const STEPS: usize = 10;
/// The open model: one step a round, on one text of this many tokens.
const TOKENS: usize = 128;
const QUESTION: &str = "「床前明月光」的下一句是什么?";
const ROUNDS: usize = 9;
/// How long to wait for a quiet GPU, for one attempt and altogether.
const PATIENCE: Duration = Duration::from_secs(120);
/// See examples/limits: what `Chip::pace` says when this chip runs freely. Another chip has another number.
const USUAL_PACE: f64 = 6970.0;
const FILE: &str = "film/pace.json";

/// Seconds for 60 characters after the opening.
fn write_once(gpu: &Gpu, model: &Model, opening: &[u32]) -> f64 {
    let clock = Instant::now();
    let (mut cache, mut rng) = (vec![None; model.config.layers], Rng(SEED));
    let mut new = [&[END], opening].concat();
    for _ in 0..CHARACTERS {
        let mut tape = Tape::new(gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&new), 1, Some(&mut cache));
        let scores = gpu.read(&tape.finish(scores));
        new = vec![sample(&scores[scores.len() - model.config.vocab..], TEMPERATURE, &mut rng)];
    }
    clock.elapsed().as_secs_f64()
}

/// The same from a recording, as the engine writes since episode 12. The CPU still throws the dart.
fn write_played(gpu: &Gpu, model: &Model, opening: &[u32]) -> f64 {
    let clock = Instant::now();
    let mut rng = Rng(SEED);
    let opening = [&[END], opening].concat();
    let choose = |scores: &[f32]| Some(sample(scores, TEMPERATURE, &mut rng));
    assert_eq!(ahead::write(gpu, model, &opening, CHARACTERS, choose).len(), CHARACTERS);
    clock.elapsed().as_secs_f64()
}

/// Seconds for one training step from a recording, with the next one on its way before the loss of the last is read.
fn train_played(
    gpu: &Gpu,
    mut learner: impl FnMut(&Tensor, &Tensor, usize, f32, usize) -> Tensor,
    steps: usize,
    rate: f32,
    lesson: impl Fn() -> (Tensor, Tensor, usize, usize),
) -> f64 {
    let clock = Instant::now();
    let mut on_the_way = VecDeque::new();
    let look = |(number, loss): (usize, Tensor)| {
        gpu.finish(number);
        assert!(gpu.look::<f32>(&loss).iter().all(|x| x.is_finite()));
    };
    for _ in 0..steps {
        let (tokens, targets, batch, counted) = lesson();
        let loss = learner(&tokens, &targets, batch, rate, counted);
        on_the_way.push_back((gpu.commit(), loss));
        if on_the_way.len() > 1 {
            look(on_the_way.pop_front().unwrap());
        }
    }
    on_the_way.into_iter().for_each(look);
    clock.elapsed().as_secs_f64() / steps as f64
}

/// One recorded step, as the engine trains in this episode: since episode 13 with products in BF16 and the joined
/// update of src/mixed.rs.
fn learner<'a>(
    gpu: &'a Gpu,
    model: &'a Model,
    episode: u32,
) -> impl FnMut(&Tensor, &Tensor, usize, f32, usize) -> Tensor {
    let (mut learner, mut trainer) = match episode {
        13.. => (None, Some(Trainer::new(gpu, model, Recipe::BF16))),
        _ => (Some(Learner::new(gpu, model)), None),
    };
    move |tokens: &Tensor, targets: &Tensor, batch: usize, rate: f32, counted: usize| match &mut trainer {
        Some(trainer) => trainer.step(&[[tokens.clone(), targets.clone()]], batch, rate, counted).remove(0),
        None => learner.as_mut().unwrap().step(tokens, targets, batch, rate, counted),
    }
}

/// Seconds for one training step, from the average of ten.
fn train_once(gpu: &Gpu, model: &Model, optimizer: &mut AdamW, poems: &[&Vec<u32>]) -> f64 {
    let clock = Instant::now();
    for _ in 0..STEPS {
        let mut tape = Tape::forgetful(gpu);
        let (loss, counted) = forward_loss(&mut tape, model, poems);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        optimizer.step(&tape, model, 1e-3, counted);
        assert!(total(gpu, &tape.value(loss)).is_finite());
    }
    clock.elapsed().as_secs_f64() / STEPS as f64
}

/// Seconds to read the question and write 60 tokens, with the engine's own loop. Since episode 12 the GPU chooses the
/// likeliest token by itself and goes on.
fn write_open(gpu: &Gpu, model: &Model, question: &[u32], ahead: bool) -> f64 {
    let clock = Instant::now();
    let written = if ahead {
        write_ahead(gpu, model, question, CHARACTERS, |_| true)
    } else {
        write(gpu, model, question, CHARACTERS, |scores| Some(pick(scores, 0.0, &mut Rng(SEED))))
    };
    assert_eq!(written.len(), CHARACTERS);
    clock.elapsed().as_secs_f64()
}

/// Seconds for one training step on one text.
fn train_open(gpu: &Gpu, model: &Model, optimizer: &mut AdamW, text: &[u32]) -> f64 {
    let clock = Instant::now();
    let mut tape = Tape::forgetful(gpu);
    let (tokens, targets) = (gpu.ids(&text[..TOKENS]), gpu.ids(&text[1..=TOKENS]));
    let scores = model.forward(&mut tape, &tokens, 1, None);
    let loss = tape.cross_entropy(scores, &targets);
    let seed = tape.value(loss);
    tape.backward(loss, seed);
    optimizer.step(&tape, model, 1e-5, TOKENS);
    assert!(total(gpu, &tape.value(loss)).is_finite());
    clock.elapsed().as_secs_f64()
}

/// The same for a small part beside frozen weights.
fn train_small(gpu: &Gpu, model: &Model, tuner: &mut Tuner, text: &Example) -> f64 {
    let clock = Instant::now();
    let found = gather(gpu, model, &[text], 1);
    tuner.step(gpu, model, &found, 1e-5);
    gpu.wait();
    assert!(found.loss.is_finite() && found.counted == TOKENS);
    clock.elapsed().as_secs_f64()
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let episode: u32 = args.first().and_then(|a| a.parse().ok()).expect("which episode? for example: -- 3");
    let mut folders = args[1..].iter().filter(|a| !["save", "now"].contains(&a.as_str()));
    let (folder, squeezed) = (folders.next(), folders.next());
    let gpu = Gpu::new();
    let ahead = episode >= 12;
    let has = |word: &str| args.iter().any(|a| a == word);
    let patience = if has("now") { Duration::ZERO } else { PATIENCE };
    let chip = Chip::new(Quiet::new(patience, 2 * patience, &[]));

    // One round without a clock, then nine with; the middle one counts. All in one quiet moment.
    let measure = |work: &mut dyn FnMut() -> f64| {
        let fit = || chip.pace() > 0.95 * USUAL_PACE;
        let rounds = || (0..=ROUNDS).map(|_| work()).skip(1).collect::<Vec<f64>>();
        let middle = |rounds: &[f64]| {
            let mut sorted = rounds.to_vec();
            sorted.sort_by(f64::total_cmp);
            (sorted[ROUNDS / 2], sorted[0])
        };
        let steady = |rounds: &Vec<f64>| middle(rounds).0 < 1.05 * middle(rounds).1;
        let (rounds, note) = chip.quiet.moment(fit, rounds, steady);
        let good = !note.disturbed && note.fit && note.steady;
        let list: Vec<String> = rounds.iter().map(|s| format!("{:.3}", s * 1e3)).collect();
        let [before, during, after] = note.others;
        let json = format!(
            "\"rounds_ms\":[{}],\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{},\"full_pace\":{},\"steady\":{}",
            list.join(","),
            note.attempts,
            note.fit,
            note.steady
        );
        (middle(&rounds).0, good, json)
    };
    let (name, what_written, what_trained);
    let (writing, writing_good, writing_json, step, step_good, step_json);
    if let Some(folder) = folder {
        let words = Words::open(&format!("{folder}/tokenizer.json"))?;
        let mut model = Model::open(&gpu, squeezed.unwrap_or(folder))?;
        // The last episode teaches all weights again, so that its numbers can stand beside those of the first ones.
        let small_part = [14, 15].contains(&episode);
        if small_part {
            small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, SEED);
        }
        assert_eq!(model.four(), squeezed.is_some(), "the second folder is one made with `nano-tensa four`");
        let weight_bytes: usize = model.weights.iter().map(|w| w.bytes()).sum();
        let question = page(&words, &[("user", QUESTION.to_string())], false);
        let poems = std::fs::read_to_string("data/train.txt")?;
        let text = words.encode(&poems.lines().take(8).collect::<Vec<_>>().join("\n"));
        name = "Qwen/Qwen3-0.6B";
        what_written = format!(
            "\"question_tokens\":{},\"characters\":{CHARACTERS},\"weight_bytes\":{weight_bytes}",
            question.len()
        );
        let learning: usize = small::thin(&model).iter().map(|x| x.len()).sum();
        let learning = if small_part { learning } else { model.config.parameters() };
        what_trained = format!(
            "\"texts\":1,\"tokens_each\":{TOKENS},\"steps_per_round\":1,\"numbers_that_learn\":{learning}"
        );
        (writing, writing_good, writing_json) = measure(&mut || write_open(&gpu, &model, &question, ahead));
        // Training all weights needs FP32. Only one of the two models is in memory at a time.
        let model = if squeezed.is_some() && !small_part {
            drop(model);
            gpu.tidy();
            Model::open(&gpu, folder)?
        } else {
            model
        };
        (step, step_good, step_json) = if small_part {
            let text = Example { tokens: text[..=TOKENS].to_vec(), asked: 1 };
            let mut tuner = Tuner::new(&gpu, &model);
            measure(&mut || train_small(&gpu, &model, &mut tuner, &text))
        } else if ahead {
            let mut learner = learner(&gpu, &model, episode);
            let lesson = || (gpu.ids(&text[..TOKENS]), gpu.ids(&text[1..=TOKENS]), 1, TOKENS);
            measure(&mut || train_played(&gpu, &mut learner, 1, 1e-5, lesson))
        } else {
            let mut optimizer = AdamW::new(&gpu, &model);
            measure(&mut || train_open(&gpu, &model, &mut optimizer, &text))
        };
    } else {
        let vocab = Vocab::load();
        let poems = load_poems("data/train.txt", &vocab);
        let batch: Vec<&Vec<u32>> = poems[..BATCH].iter().collect();
        let opening = vocab.encode(OPENING)?;
        let model = Model::new(&gpu, CONFIG, SEED);
        name = "nano-tensa";
        what_written = format!("\"characters\":{CHARACTERS}");
        what_trained =
            format!("\"poems\":{BATCH},\"characters_each\":{},\"steps_per_round\":{STEPS}", CONFIG.context);
        (writing, writing_good, writing_json) = measure(&mut || {
            let write = if ahead { write_played } else { write_once };
            write(&gpu, &model, &opening)
        });
        if ahead {
            let mut learner = learner(&gpu, &model, episode);
            let lesson = || {
                let (tokens, targets) = data::batch(&batch, CONFIG.context);
                let counted = targets.iter().filter(|&&target| target != PADDING).count();
                (gpu.ids(&tokens), gpu.ids(&targets), BATCH, counted)
            };
            (step, step_good, step_json) =
                measure(&mut || train_played(&gpu, &mut learner, STEPS, 1e-3, lesson));
        } else {
            let mut optimizer = AdamW::new(&gpu, &model);
            (step, step_good, step_json) = measure(&mut || train_once(&gpu, &model, &mut optimizer, &batch));
        }
    }

    let speed = CHARACTERS as f64 / writing;
    let provisional = !(writing_good && step_good);
    println!(
        "第 {episode} 集  {name}  每秒写 {speed:.1} 个  训练一步 {:.1} 毫秒{}",
        step * 1e3,
        if provisional {
            "  (暂定:GPU 不空闲、不在正常速度,或几轮之间差得太多)"
        } else {
            ""
        }
    );
    let row = format!(
        "{{\"episode\":{episode},\"model\":\"{name}\",\"date\":{:?},\"commit\":{:?},\"machine\":{:?},\"macos\":{:?},\"power\":{:?},\"provisional\":{provisional},\n\"characters_per_second\":{speed:.1},\"training_step_ms\":{:.2},\n\"writing\":{{{what_written},{writing_json}}},\n\"training\":{{{what_trained},{step_json}}}}}",
        shell("date '+%Y-%m-%d %H:%M'"),
        shell("git describe --always --dirty"),
        gpu.name(),
        shell("sw_vers -productVersion"),
        shell("pmset -g batt | tr '\\n\\t' '  ' | sed 's/ (id=[0-9]*)//'"),
        step * 1e3,
    );
    println!("{row}");
    if has("save") && provisional && !has("now") {
        println!("not saved: provisional");
        std::process::exit(2);
    }
    if has("save") {
        // Every episode adds its row at the end; only its own provisional row makes room.
        let old = std::fs::read_to_string(FILE).unwrap_or_default();
        let old = old.trim().trim_start_matches('[').trim_end_matches(']').trim();
        let mut rows: Vec<&str> = old.split(",\n\n").filter(|row| !row.is_empty()).collect();
        let ours = format!("{{\"episode\":{episode},");
        // The oldest rows do not name their model: it was the small one.
        let same_model = |old: &str| {
            old.contains(&format!("\"model\":\"{name}\""))
                || (folder.is_none() && !old.contains("\"model\":"))
        };
        rows.retain(|old| {
            !(old.starts_with(&ours) && same_model(old) && old.contains("\"provisional\":true"))
        });
        rows.push(&row);
        std::fs::write(FILE, format!("[\n{}\n]\n", rows.join(",\n\n")))?;
        println!("-> {FILE}");
    }
    Ok(())
}
