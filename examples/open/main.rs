//! Is the open model right? Compare every layer and every chosen token with the answers of
//! another program, which `reference.py` in this folder wrote down.
//!
//! cargo run --release --example open -- <model folder> <answers folder>        writes film/open.json
//! cargo run --release --example open -- <model folder> <answers folder> step   the way back
//!
//! With `stream` at the end, attention never writes a table of scores, however short the text, and the results go
//! to film/open-10.json and film/open_step-10.json. With `fuse` instead, small steps are fused as well, and the results
//! go to film/open-11.json and film/open_step-11.json. Without it nothing is fused, as before episode 11.
//! With `replay` instead of `fuse`, commands also run side by side in planned memory, and all tokens but the first few are
//! played from a recording: film/open-12.json and film/open_step-12.json.
//! A model of another family is episode 16: film/open-16.json and film/open_step-16.json.

mod step;

use nano_tensa::ahead;
use nano_tensa::attention::Attention;
use nano_tensa::chat::{Turn, ends, page};
use nano_tensa::data::Rng;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::model::{Habits, Model, Parts};
use nano_tensa::replay::Line;
use nano_tensa::server::quoted;
use nano_tensa::tape::Tape;
use nano_tensa::weights::Weights;
use nano_tensa::words::Words;
use nano_tensa::write::{pick, write};
use std::error::Error;
use std::fs;
use std::time::Instant;

const LAST: usize = 8;

/// The largest difference, and the largest number it is a difference of. `max` alone would
/// skip a NaN and report that all is well.
fn furthest(ours: &[f32], theirs: &[f32]) -> (f32, f32) {
    assert_eq!(ours.len(), theirs.len());
    assert!(ours.iter().chain(theirs).all(|x| x.is_finite()), "not a number");
    let largest = |numbers: &mut dyn Iterator<Item = f32>| numbers.fold(0.0, f32::max);
    let difference = largest(&mut ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()));
    (difference, largest(&mut theirs.iter().map(|x| x.abs())))
}

/// Not a Qwen3 model?
fn is_other(model: &Model) -> bool {
    matches!(model.config.parts, Parts::Open { habits, .. } if habits != Habits::QWEN3)
}

fn best(scores: &[f32]) -> u32 {
    pick(scores, 0.0, &mut Rng(0))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let replay = args.pop_if(|word| word == "replay").is_some();
    let fuse = args.pop_if(|word| word == "fuse").is_some() || replay;
    let stream = args.pop_if(|word| word == "stream").is_some();
    let (folder, answers) = match &args[..] {
        [folder, answers] => (folder, answers),
        [folder, answers, word] if word == "step" => {
            return step::step(folder, answers, stream, fuse, replay);
        }
        _ => return Err("which model, and which answers?".into()),
    };
    let gpu = Gpu::new();
    gpu.fuse.set(if fuse { Fuse::Best } else { Fuse::Off });
    gpu.line.set(if replay { Line::Planned } else { Line::Stops });
    if stream {
        gpu.attention.set(Attention::Stream);
    }
    let clock = Instant::now();
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let words_seconds = clock.elapsed().as_secs_f64();
    let model = Model::open(&gpu, folder)?;
    println!(
        "tokenizer {words_seconds:.2} s, weights {:.2} s",
        clock.elapsed().as_secs_f64() - words_seconds
    );
    println!("{} parameters, {} bytes on the GPU", model.config.parameters(), gpu.memory());
    let vocab = model.config.vocab;
    let ends = ends(&words);
    let other = is_other(&model);

    let cases = Json::parse(&fs::read_to_string(format!("{answers}/cases.json"))?)?;
    let mut rows = vec![];
    for case in cases.list() {
        let name = case["name"].text().ok_or("no name")?;
        let ids = |field: &str| -> Vec<u32> {
            case[field].list().iter().filter_map(Json::number).map(|n| n as u32).collect()
        };
        let (expected, greedy) = (ids("ids"), ids("greedy"));

        // The tokens.
        let tokens = if case["turns"] == Json::Null {
            words.encode(case["text"].text().ok_or("no text")?)
        } else {
            let who = |turn: &Json| if turn.list()[0].text() == Some("user") { "user" } else { "assistant" };
            let what = |turn: &Json| turn.list()[1].text().unwrap_or("").to_string();
            let turns: Vec<Turn> = case["turns"].list().iter().map(|t| (who(t), what(t))).collect();
            page(&words, &turns, case["think"] == Json::Bool(true))
        };
        let same_tokens = tokens == expected;
        println!("\n{name}: {} tokens, same as the reference: {same_tokens}", tokens.len());

        // Every layer. The tape has kept all of it.
        let theirs = Weights::open(&format!("{answers}/{name}.safetensors"))?;
        let mut tape = Tape::new(&gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&expected), 1, None);
        let named = |wanted: &str| -> Vec<usize> {
            (0..tape.nodes.len()).filter(|&i| tape.nodes[i].name == wanted).collect()
        };
        let mut points = vec![("embed".to_string(), named("embed")[0])];
        points.extend(
            named("add").into_iter().skip(1).step_by(2).enumerate().map(|(i, at)| (format!("layer.{i}"), at)),
        );
        points.push(("norm".to_string(), *named("multiply").last().unwrap()));
        points.push(("logits".to_string(), scores));
        let mut layers = vec![];
        for (point, at) in points {
            let (mut ours, theirs) = (gpu.read(&tape.value(at)), theirs.read(&point)?);
            if point == "logits" {
                ours = ours.split_off(ours.len() - LAST.min(expected.len()) * vocab);
            }
            let (difference, size) = furthest(&ours, &theirs);
            println!("  {point:<9} largest difference {difference:<12.3e} largest number {size:.3e}");
            layers.push(format!(r#"["{point}",{difference:e},{size:e}]"#));
        }
        drop(tape);

        // The words, always taking the likeliest, with the cache.
        let clock = Instant::now();
        let mut cached = vec![];
        let mut done = false;
        let choose = |scores: &[f32]| {
            let next = best(scores);
            cached.extend_from_slice(scores);
            let stop = std::mem::replace(&mut done, ends.contains(&next));
            (!stop).then_some(next)
        };
        let write = if replay { ahead::write } else { write };
        let ours = write(&gpu, &model, &expected, greedy.len(), choose);
        let seconds = clock.elapsed().as_secs_f64();
        println!("  {} bytes on the GPU after writing", gpu.memory());
        let same = ours.iter().zip(&greedy).take_while(|(a, b)| a == b).count();
        println!("  greedy: {same} of {} tokens the same, {seconds:.2} s", greedy.len());

        // The same text once more without the cache, all places in one go.
        let mut tape = Tape::new(&gpu);
        let whole = [&expected[..], &ours[..ours.len() - 1]].concat();
        let scores = model.forward(&mut tape, &gpu.ids(&whole), 1, None);
        let plain = gpu.read(&tape.value(scores)).split_off((expected.len() - 1) * vocab);
        let (cache_difference, _) = furthest(&cached, &plain);
        let agree = plain.chunks(vocab).zip(&ours).filter(|(scores, next)| best(scores) == **next).count();
        println!(
            "  cache on and off: largest difference {cache_difference:.3e}, {agree} of {} choices the same",
            ours.len()
        );
        println!("  {}", String::from_utf8_lossy(&words.decode(&ours)).replace('\n', "\n  "));
        rows.push(format!(
            r#"{{"name":"{name}","tokens":{},"same_tokens":{same_tokens},"greedy":{},"greedy_same":{same},"seconds":{seconds:.2},"gpu_bytes_after":{},"cache_largest_difference":{cache_difference:e},"cache_same_choices":{agree},"answer":{},
"point_difference_size":[{}]}}"#,
            tokens.len(), greedy.len(), gpu.memory(), quoted(&String::from_utf8_lossy(&words.decode(&ours))), layers.join(",")
        ));
    }
    fs::write(
        match (fuse, stream) {
            _ if other => "film/open-16.json",
            _ if replay => "film/open-12.json",
            (true, _) => "film/open-11.json",
            (_, true) => "film/open-10.json",
            _ => "film/open.json",
        },
        format!("[\n{}\n]\n", rows.join(",\n")),
    )?;
    Ok(())
}
