//! Weights of 4 bits, opened while they are read, one idea at a time.
//!
//!   cargo run --release --example decode -- check          # is every kernel right? no clock
//!   cargo run --release --example decode                   # everything, waiting for a quiet GPU
//!   cargo run --release --example decode -- ladder         # only these blocks
//!   cargo run --release --example decode -- now            # do not wait; everything is provisional
//!
//! One row times a matrix, as in writing one token: every weight is used once. Episode 7 brought these products to
//! the limit of moving, film/limits.json. With an eighth of the bytes that limit is eight times as far away. Is it
//! still moving that decides?
//!
//! What is measured goes to out/matmul/decode_*, and film/decode.json is all of it together. Starting again
//! repeats only what has not had a good moment yet. After a change of a kernel, delete those files.

mod check;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
mod four;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
#[path = "../matmul/measure.rs"]
#[allow(dead_code)]
mod measure;
#[path = "../matmul/run.rs"]
#[allow(dead_code)]
mod run;

use chip::Chip;
use four::{Choice, Four, PLAIN, Rung, all_weights, measure as speed};
use idle::Quiet;
use measure::Clock;
use nano_tensa::json::Json;
use run::Lab;
use std::time::Duration;

/// From film/limits.json: reading 2 GB, the middle of 15 runs. GB/s.
pub struct Limits {
    pub read: f64,
}

/// The bytes that pass through one measurement: enough that no cache holds them.
const SIZE: usize = 1 << 30;

/// The shapes in Qwen3-0.6B, as [columns, inner], and what has them.
const SHAPES: [([usize; 2], &str); 6] = [
    ([1024, 1024], "k v"),
    ([2048, 1024], "q"),
    ([3072, 1024], "gate up"),
    ([1024, 2048], "out"),
    ([1024, 3072], "down"),
    ([151_936, 1024], "table"),
];

const STEPS: [Rung; 5] =
    [Rung::OneWeight, Rung::SharedByte, Rung::WholeGroup, Rung::FourAtOnce, Rung::InStep];

/// Every shape with every rung.
fn ladder(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let mut rows = vec![];
    for (shape @ [cols, inner], used_by) in SHAPES {
        let x = Four::random(clock.chip, 4, shape, SIZE);
        for rung in STEPS.into_iter().chain([Rung::OnlyFetch]) {
            let text = speed(clock, &lab, limits, &format!("{cols}x{inner}"), &x, rung);
            rows.push(format!("{{\"cols\":{cols},\"inner\":{inner},\"used_by\":{used_by:?},{text}}}"));
        }
    }
    rows.join(",\n")
}

/// The other choices, one changed at a time: the smallest matrix and the largest.
fn choices(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let mut all = vec![PLAIN];
    all.extend([1, 2, 3].map(|open| Choice { open, ..PLAIN }));
    all.push(Choice { half: true, ..PLAIN });
    all.push(Choice { half: true, in_step: true, ..PLAIN });
    all.extend([1, 2, 8].map(|words| Choice { words, ..PLAIN }));
    all.extend([2, 4, 8].map(|rows| Choice { rows, ..PLAIN }));
    all.extend([16, 8, 4].map(|threads| Choice { threads, ..PLAIN }));
    let mut rows = vec![];
    for shape @ [cols, inner] in [[1024, 1024], [3072, 1024], [151_936, 1024]] {
        let x = Four::random(clock.chip, 4, shape, SIZE);
        for rung in all.iter().map(|&choice| Rung::Any(choice)).chain([Rung::WholeNumbers]) {
            let text = speed(clock, &lab, limits, &format!("{cols}x{inner}"), &x, rung);
            rows.push(format!("{{\"cols\":{cols},\"inner\":{inner},{text}}}"));
        }
    }
    rows.join(",\n")
}

/// Moving or computing? The same work with the numbers always at hand, only the fetching, and both together, for
/// more and more rows. A small matrix is a short command, and commands take time to begin and end.
fn limit(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let mut rows = vec![];
    for cols in [256, 512, 1024, 2048, 4096, 8192, 32_768, 131_072] {
        let x = Four::random(clock.chip, 4, [cols, 1024], SIZE);
        for rung in [Rung::OneWeight, Rung::FourAtOnce, Rung::OnlyFetch, Rung::AtHand] {
            let text = speed(clock, &lab, limits, &format!("cells {cols}"), &x, rung);
            rows.push(format!("{{\"cols\":{cols},\"inner\":1024,{text}}}"));
        }
    }
    rows.join(",\n")
}

/// The same walk with 32, 16, 8 and 4 bits. The bytes stay the same, so there are more and more weights.
fn widths(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let mut rows = vec![];
    for shape @ [cols, inner] in [[1024, 1024], [3072, 1024], [151_936, 1024]] {
        for rung in [Rung::Full32, Rung::Half16, Rung::Byte8, Rung::FourAtOnce] {
            let x = Four::random(clock.chip, rung.bits(), shape, SIZE);
            let text = speed(clock, &lab, limits, &format!("{cols}x{inner}"), &x, rung);
            rows.push(format!("{{\"bits\":{},\"cols\":{cols},\"inner\":{inner},{text}}}", rung.bits()));
        }
    }
    rows.join(",\n")
}

/// All weights that one token of Qwen3-0.6B meets, in order, each command waiting for the one before.
fn one_token(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let mut rows = vec![];
    for bits in [32, 16, 8, 4] {
        let x = Four::with(clock.chip, bits, all_weights());
        let least = x.bytes() as f64 / limits.read / 1e6;
        let rungs: &[Rung] = match bits {
            32 => &[Rung::Full32],
            16 => &[Rung::Half16],
            8 => &[Rung::Byte8],
            _ => &[STEPS[0], STEPS[1], STEPS[2], STEPS[3], STEPS[4], Rung::OnlyFetch, Rung::AtHand],
        };
        for &rung in rungs {
            let text = speed(clock, &lab, limits, &format!("token {bits}"), &x, rung);
            rows.push(format!("{{\"bits\":{bits},\"least_ms\":{least:.4},{text}}}"));
        }
    }
    rows.join(",\n")
}

type Block = fn(&Clock, &Limits) -> String;

fn main() -> std::io::Result<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let (now, only_check) = (words.iter().any(|w| w == "now"), words.iter().any(|w| w == "check"));
    let wanted: Vec<&String> = words.iter().filter(|w| *w != "now").collect();
    let json = Json::parse(&std::fs::read_to_string("film/limits.json")?).unwrap();
    let limits = Limits { read: json["read"]["sizes"].list().last().unwrap()["median"].number().unwrap() };
    let patience = if now { [Duration::ZERO; 2] } else { [20, 40 * 60].map(Duration::from_secs) };
    let chip = Chip::new(Quiet::new(patience[0], patience[1], &[]));
    std::fs::create_dir_all("out/matmul")?;
    let checked = check::check(&chip);
    if only_check {
        return Ok(());
    }
    let blocks: [(&str, Block); 5] = [
        ("ladder", ladder),
        ("choices", choices),
        ("limit", limit),
        ("widths", widths),
        ("one_token", one_token),
    ];
    let path = |name: &str| format!("out/matmul/decode_{name}.json");
    for (name, work) in blocks {
        if wanted.is_empty() || wanted.iter().any(|w| *w == name) {
            println!("\n{name}");
            let clock = Clock::new(&chip, &format!("decode_{name}"));
            let rows = work(&clock, &limits);
            let head = format!(
                "\"date\":{:?},\"provisional\":{}",
                run::shell("date '+%Y-%m-%d %H:%M'"),
                clock.provisional()
            );
            std::fs::write(
                path(name),
                format!("\"{name}\":{{{head},\"unit\":\"GB/s\",\"rows\":[\n{rows}]}}"),
            )?;
        }
    }
    let parts: std::io::Result<Vec<String>> =
        blocks.iter().map(|(name, _)| std::fs::read_to_string(path(name))).collect();
    let Ok(parts) = parts else {
        println!("\nsome blocks are still missing: film/decode.json is not written");
        return Ok(());
    };
    let head = format!(
        "\"machine\":{:?},\"macos\":{:?},\"power\":{:?},\"warm_up_runs\":{},\"runs\":{},\"limit_gigabytes_per_second\":{}",
        run::name(&chip),
        run::shell("sw_vers -productVersion"),
        run::shell("pmset -g batt | head -1"),
        measure::WARM_UP,
        measure::RUNS,
        limits.read
    );
    std::fs::write("film/decode.json", format!("{{{head},\n{checked},\n{}\n}}\n", parts.join(",\n")))?;
    println!("\n-> film/decode.json");
    Ok(())
}
