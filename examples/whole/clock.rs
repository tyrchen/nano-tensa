//! Everything with a clock: the three joins and the new kernel. Every number is taken in a quiet moment at normal speed
//! and kept in out/serve, as in episode 15; starting again repeats only what is missing.

use crate::bench::Bench;
use crate::chip::Chip;
use crate::idle::Quiet;
use crate::learn::{plan, poems};
use crate::{Result, save};
use nano_tensa::crowd::{Memory, Passes, forward};
use nano_tensa::data::Rng;
use nano_tensa::dice::Dice;
use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::model::Model;
use nano_tensa::serve::Piece;
use nano_tensa::small;
use nano_tensa::tape::Tape;
use nano_tensa::tune::{Tuner, gather_some};
use nano_tensa::words::Words;
use nano_tensa::write::pick;
use nano_tensa::{four, together};
use std::cell::Cell;
use std::process::Command;
use std::time::{Duration, Instant};

/// Rounds to warm up, and rounds that count.
const USUAL: [usize; 2] = [3, 11];

fn since(clock: Instant) -> f64 {
    clock.elapsed().as_secs_f64() * 1e3
}

/// A pass in which everybody writes one token behind 64 others: worked out anew, and played.
fn passes(bench: &Bench, gpu: &Gpu, model: &Model) -> String {
    let (memory, mut rows) = (Memory::new(gpu, &model.config, 64), vec![]);
    println!("\n  几个人 | 怎么走 | 一趟(毫秒) GPU 排命令");
    for people in [1, 8, 16, 32] {
        let piece = |who: usize| Piece {
            id: who as u64,
            tokens: vec![(1000 + who * 77) as u32],
            start: 64,
            blocks: vec![2 * who, 2 * who + 1],
            guesses: 0,
            wanted: 1,
            scores: who,
        };
        let pass: Vec<Piece> = (0..people).map(piece).collect();
        for played in [false, true] {
            let mut recordings = Passes::default();
            let once = || {
                gpu.wait();
                gpu.seconds.set(0.0);
                let clock = Instant::now();
                let scores = match played {
                    true => recordings.forward(gpu, model, &memory, &pass),
                    false => forward(gpu, model, &memory, &pass),
                };
                gpu.commit();
                let queued = since(clock);
                let scores = gpu.read(&scores.unwrap());
                for row in scores.chunks(model.config.vocab) {
                    std::hint::black_box(pick(row, 0.0, &mut Rng(0)));
                }
                vec![since(clock), gpu.seconds.get() * 1e3, queued]
            };
            let way = if played { "played" } else { "anew" };
            let (numbers, json) = bench.measure(
                &format!("whole-pass-{people}-{way}"),
                USUAL,
                &["ms", "gpu_ms", "queue_ms"],
                once,
            );
            println!(
                "  {people:>3} | {way:<6} | {:>8.3} {:>8.3} {:>8.3}",
                numbers[0], numbers[1], numbers[2]
            );
            rows.push(format!("{{\"people\":{people},\"way\":{way:?},{json}}}"));
        }
    }
    rows.join(",\n")
}

/// One step of teaching the small part, eight poems; without dice and with them.
fn steps(bench: &Bench, gpu: &Gpu, model: &Model, words: &Words, name: &str) -> String {
    let [lessons, _] = poems(words);
    let (plan, mut tuner, mut rows) = (plan(1000), Tuner::new(gpu, model), vec![]);
    for (what, dice) in [("no dice", None), ("dice", Some(Dice { keep: 0.9, seed: 1 }))] {
        let once = || {
            let clock = Instant::now();
            let found = gather_some(gpu, model, &plan.chosen(0, &lessons), plan.portion, dice);
            tuner.step(gpu, model, &found, 0.0); // a rate of 0: every round does the same work
            gpu.wait();
            vec![since(clock), found.counted as f64]
        };
        let key = format!("whole-step-{}-{}", name.replace(' ', "-"), what.replace(' ', "-"));
        let (numbers, json) = bench.measure(&key, [2, 7], &["ms", "answer_tokens"], once);
        println!("  教一步,{name},{what}:{:.1} 毫秒", numbers[0]);
        rows.push(format!("{{\"weights\":{name:?},\"dice\":{},{json}}}", dice.is_some()));
    }
    rows.join(",\n")
}

/// The new kernel alone, on more numbers than any cache holds, against the speed of the memory.
fn kernel(bench: &Bench, gpu: &Gpu, speed: f64) -> String {
    let shape = [1, 1 << 14, 1 << 12];
    let x = gpu.tensor(&vec![1.0; shape.iter().product()], shape);
    let once = || {
        gpu.wait();
        gpu.seconds.set(0.0);
        let mut tape = Tape::new(gpu);
        tape.dice = Some(Dice { keep: 0.9, seed: 1 });
        let a = tape.input("x", &x);
        let y = tape.drop(a);
        let y = tape.value(y);
        gpu.wait();
        drop(y);
        vec![gpu.seconds.get() * 1e3]
    };
    let least = x.bytes() as f64 * 2.0 / speed / 1e6;
    let (numbers, json) = bench.measure("whole-drop", USUAL, &["gpu_ms"], once);
    println!(
        "  drop,{} 个数:{:.3} 毫秒,至少 {least:.3},上限的 {:.2}",
        x.len(),
        numbers[0],
        least / numbers[0]
    );
    format!(
        "{{\"numbers\":{},\"least_ms\":{least:.4},\"share_of_ceiling\":{:.4},{json}}}",
        x.len(),
        least / numbers[0]
    )
}

/// From a model with a small part beside it to a model that can serve: in memory, and through two folders.
fn ready(bench: &Bench, folder: &str) -> Result<String> {
    let home = "out/whole/clock";
    let [whole, pressed] = ["folded", "four"].map(|name| format!("{home}/{name}"));
    let mut rows = vec![];
    for way in ["in memory", "through files"] {
        let wrong = Cell::new(None);
        let once = || {
            let gpu = Gpu::new();
            let mut model = Model::open(&gpu, folder).unwrap();
            small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
            gpu.wait();
            let clock = Instant::now();
            let ready = if way == "in memory" {
                Ok(together::press(&gpu, model))
            } else {
                small::save_model(&gpu, &small::fold_all(&gpu, &model), folder, &whole, false)
                    .and_then(|()| {
                        drop(model);
                        gpu.tidy();
                        four::convert(&whole, &pressed)
                    })
                    .and_then(|()| Model::open(&gpu, &pressed))
            };
            let ready = ready.map_err(|e| wrong.set(Some(e.to_string())));
            gpu.wait();
            let ms = since(clock);
            drop(ready);
            vec![ms]
        };
        let (numbers, json) =
            bench.measure(&format!("whole-ready-{}", way.replace(' ', "-")), [1, 3], &["ms"], once);
        if let Some(why) = wrong.take() {
            return Err(why.into());
        }
        println!("  从最后一步到能回答,{way}:{:.0} 毫秒", numbers[0]);
        rows.push(format!("{{\"way\":{way:?},{json}}}"));
    }
    if std::fs::exists(home)? {
        std::fs::remove_dir_all(home)?;
    }
    Ok(rows.join(",\n"))
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

pub fn time(folder: &str, four: &str, trial: bool) -> Result<()> {
    let limits = Json::parse(&std::fs::read_to_string("film/count.json")?)?;
    let speed = limits["limits"]["gigabytes_per_second"].number().unwrap();
    // How long to wait for one quiet moment, and for all of them.
    let [patience, all] = if trial { [0, 0] } else { [20, 360] }.map(|m| Duration::from_secs(60 * m));
    let chip = Chip::new(Quiet::new(patience, all, &[]));
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let (mut crowd, mut teaching, mut provisional) = (vec![], vec![], false);
    let bench = |weights| Bench { chip: &chip, weights, trial, provisional: false.into() };
    let mut alone = String::new();
    for (weights, folder) in [("4 bits", four), ("FP32", folder)] {
        println!("\n{weights}");
        let (gpu, bench) = (Gpu::new(), bench(weights));
        assert!(gpu.no_units.is_none(), "{:?}", gpu.no_units);
        if weights == "4 bits" {
            alone = kernel(&bench, &gpu, speed);
            gpu.tidy();
        }
        let mut model = Model::open(&gpu, folder)?;
        crowd.push(format!("{{\"weights\":{weights:?},\"passes\":[\n{}\n]}}", passes(&bench, &gpu, &model)));
        gpu.wait();
        gpu.tidy();
        small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
        teaching.push(steps(&bench, &gpu, &model, &words, weights));
        if weights == "FP32" {
            together::narrow(&gpu, &mut model);
            teaching.push(steps(&bench, &gpu, &model, &words, "BF16"));
        }
        provisional |= bench.provisional.get();
    }
    println!();
    let last = bench("FP32");
    let ready = ready(&last, folder)?;
    provisional |= last.provisional.get();
    let [date, machine, macos, power] = [
        "date '+%Y-%m-%d %H:%M'",
        "sysctl -n machdep.cpu.brand_string",
        "sw_vers -productVersion",
        "pmset -g batt | head -1",
    ]
    .map(shell);
    let path = if trial { "out/trial-whole-time.json" } else { "film/whole-time.json" };
    save(
        path,
        &format!(
            "\"date\":{date:?},\"machine\":{machine:?},\"macos\":{macos:?},\"power\":{power:?},\"model\":\"Qwen/Qwen3-0.6B\",\"provisional\":{provisional},\n\"crowd\":[\n{}\n],\n\"teaching\":[\n{}\n],\n\"drop\":{alone},\n\"ready\":[\n{ready}\n]",
            crowd.join(",\n"),
            teaching.join(",\n")
        ),
    )
}
