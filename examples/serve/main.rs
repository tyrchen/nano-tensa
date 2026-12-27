//! Many people at once, one idea at a time. src/serve.rs is the scheduler, src/crowd.rs the pass.
//!
//!   cargo run --release --example serve -- paper <folder>          # ceilings and counts, no GPU: film/serve.json
//!   cargo run --release --example serve -- guesses <4-bit folder>  # how often a guess is right: film/serve-guesses.json
//!   cargo run --release --example serve -- check <folder> <4-bit folder>   # the same as alone? film/serve-check.json
//!   cargo run --release --example serve -- commands <folder> <4-bit folder>  # commands in a pass: film/serve-commands.json
//!   cargo run --release --example serve -- time <folder>           # everything with a clock: film/serve-time.json, and
//!                                                                  # film/serve-time-four.json for a 4-bit folder
//!   sh examples/serve/measure.sh <folder> <4-bit folder>           # all of it, and the numbers of the episode
//!
//! With the word `now`, `time` only shows that everything runs: little work, no waiting, and nothing goes into film/.
//! Every time is kept in out/serve once it was measured in a good moment, and starting again repeats only the others.
//! After a change of a kernel or of the engine, delete those files.

mod bench;
mod ceiling;
mod check;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
mod clock;
mod counts;
mod guesses;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
mod machine;
#[path = "../count/paper.rs"]
#[allow(dead_code)]
mod paper;
#[path = "../count/spy.rs"]
#[allow(dead_code)]
mod spy;
mod visitors;

use nano_tensa::crowd::block_bytes;
use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::model::{Config, Model};
use nano_tensa::words::Words;
use nano_tensa::{data, serve};
use std::error::Error;
use std::process::Command;
use std::time::Duration;

/// From film/count.json. GB/s and GFLOPS.
pub struct Limits {
    pub read: f64,
    pub compute: f64,
}

fn limits() -> Result<Limits, Box<dyn Error>> {
    let json = Json::parse(&std::fs::read_to_string("film/count.json")?)?;
    let limit = |key: &str| json["limits"][key].number().unwrap();
    Ok(Limits { read: limit("gigabytes_per_second"), compute: limit("gflops") })
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn time(folder: &str, trial: bool) -> Result<(), Box<dyn Error>> {
    // How long to wait for one quiet moment, and for all of them.
    let [patience, together] = if trial { [0, 0] } else { [20, 360] }.map(|m| Duration::from_secs(60 * m));
    let chip = chip::Chip::new(idle::Quiet::new(patience, together, &[]));
    let (gpu, words) = (Gpu::new(), Words::open(&format!("{folder}/tokenizer.json"))?);
    assert!(gpu.no_units.is_none(), "{:?}", gpu.no_units);
    let model = Model::open(&gpu, folder)?;
    let weights = if model.four() { "4 bits" } else { "FP32" };
    let bench = bench::Bench { chip: &chip, weights, trial, provisional: false.into() };
    let bed = clock::Bed { bench: &bench, gpu: &gpu, model: &model, words: &words };
    let mut parts = vec![format!("\"people\":[\n{}]", clock::people(&bed, &limits()?))];
    parts.push(format!("\"slices\":[\n{}]", clock::slices(&bed)));
    if model.four() {
        parts.push(format!("\"kernels\":[\n{}]", clock::kernels(&bed)));
    }
    parts.push(format!("\"arrivals\":[\n{}]", clock::arrivals(&bed, &visitors::visitors(&words))));
    parts.push(format!("\"beginnings\":[\n{}]", clock::beginnings(&bed)));
    parts.push(format!("\"guessing\":[\n{}]", clock::guessing(&bed)));
    let provisional = bench.provisional.get();
    let [date, machine, macos, power] = [
        "date '+%Y-%m-%d %H:%M'",
        "sysctl -n machdep.cpu.brand_string",
        "sw_vers -productVersion",
        "pmset -g batt | head -1",
    ]
    .map(shell);
    let name = if model.four() { "serve-time-four.json" } else { "serve-time.json" };
    let path = if trial { format!("out/trial-{name}") } else { format!("film/{name}") };
    std::fs::write(
        &path,
        format!(
            "{{\"date\":{date:?},\"machine\":{machine:?},\"macos\":{macos:?},\"power\":{power:?},\"model\":\"Qwen/Qwen3-0.6B\",\"weights\":{weights:?},\"provisional\":{provisional},\n{}}}\n",
            parts.join(",\n")
        ),
    )?;
    println!("\n-> {path}{}", if provisional { ", provisional: start again" } else { "" });
    Ok(())
}

/// What can be counted on the GPU without a clock.
fn commands(folders: &[&str]) -> Result<(), Box<dyn Error>> {
    let mut parts = vec![];
    for folder in folders {
        let chip = chip::Chip::new(idle::Quiet::new(Duration::ZERO, Duration::ZERO, &[]));
        let (gpu, words) = (Gpu::new(), Words::open(&format!("{folder}/tokenizer.json"))?);
        let model = Model::open(&gpu, folder)?;
        let weights = if model.four() { "4 bits" } else { "FP32" };
        println!("\n{weights}");
        let bench = bench::Bench { chip: &chip, weights, trial: true, provisional: false.into() };
        let bed = clock::Bed { bench: &bench, gpu: &gpu, model: &model, words: &words };
        parts.push(format!("{{\"weights\":{weights:?},\"passes\":[\n{}]}}", clock::commands(&bed)));
    }
    let json = format!("{{\"model\":\"Qwen/Qwen3-0.6B\",\"commands\":[\n{}]}}\n", parts.join(",\n"));
    std::fs::write("film/serve-commands.json", json)?;
    println!("\n-> film/serve-commands.json");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = words.iter().map(|word| word.as_str()).collect();
    match words[..] {
        ["paper", folder] => {
            let config = Config::open(&format!("{folder}/config.json"))?;
            let visitors = visitors::visitors(&Words::open(&format!("{folder}/tokenizer.json"))?);
            let limits = limits()?;
            let block = block_bytes(&config);
            println!("一块缓存 {} 个 token,{block} 字节", serve::BLOCK);
            let memory = ceiling::memory(block);
            let ceiling = ceiling::ladder(&limits, &config);
            let counts = counts::ladder(&visitors);
            std::fs::write(
                "film/serve.json",
                format!(
                    "{{\"model\":\"Qwen/Qwen3-0.6B\",\n\"limits\":{{\"gigabytes_per_second\":{},\"gflops\":{}}},\n\"block\":{{\"tokens\":{},\"bytes\":{block}}},\n\"memory\":[\n{memory}],\n\"ceiling\":[\n{ceiling}],\n\"visitors\":[\n{}],\n\"counts\":{{{counts}}}\n}}\n",
                    limits.read,
                    limits.compute,
                    serve::BLOCK,
                    visitors::json(&visitors)
                ),
            )?;
            println!("\n-> film/serve.json");
        }
        ["guesses", folder] => {
            let (gpu, words) = (Gpu::new(), Words::open(&format!("{folder}/tokenizer.json"))?);
            let model = Model::open(&gpu, folder)?;
            let rows = guesses::count(&gpu, &model, &words);
            let weights = if model.four() { "4 bits" } else { "FP32" };
            std::fs::write(
                "film/serve-guesses.json",
                format!("{{\"model\":\"Qwen/Qwen3-0.6B\",\"weights\":{weights:?},\"rows\":[\n{rows}]}}\n"),
            )?;
            println!("\n-> film/serve-guesses.json");
        }
        ["check", folder, four] => {
            let visitors = visitors::visitors(&Words::open(&format!("{folder}/tokenizer.json"))?);
            let (mut rows, mut planted) = (vec![], String::new());
            for (weights, folder) in [("FP32", folder), ("4 bits", four)] {
                let gpu = Gpu::new();
                let model = Model::open(&gpu, folder)?;
                rows.push(check::check(&gpu, &model, weights, &visitors));
                if model.four() {
                    planted = check::planted(&gpu, &model, &visitors);
                }
            }
            std::fs::write(
                "film/serve-check.json",
                format!(
                    "{{\"model\":\"Qwen/Qwen3-0.6B\",\"checked\":[\n{}],\n\"planted\":[\n{planted}]}}\n",
                    rows.join(",\n")
                ),
            )?;
            println!("\n-> film/serve-check.json");
        }
        ["commands", folder, four] => commands(&[folder, four])?,
        ["time", folder] => time(folder, false)?,
        ["time", folder, "now"] => time(folder, true)?,
        _ => return Err("see the first lines of examples/serve/main.rs".into()),
    }
    Ok(())
}
