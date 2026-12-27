//! Several small steps in one kernel, one idea at a time. src/fuse.rs is the compiler.
//!
//!   cargo run --release --example fuse -- check                             # is it right? no clock
//!   cargo run --release --example fuse                                      # chain, tiny, small: film/fuse.json
//!   cargo run --release --example fuse -- token <folder> <4-bit folder>     # one token: film/fuse-token.json
//!   cargo run --release --example fuse -- step <folder>                     # a training step: film/fuse-step.json
//!   sh examples/fuse/measure.sh <folder> <4-bit folder>                   # all of it, and the numbers of the episode
//!
//! With the word `now` it does not wait for a quiet GPU. Every time is kept in out/fuse once it was measured in a good
//! moment, and starting again repeats only the others.
//! After a change of a kernel, delete those files.

mod bench;
mod chain;
mod check;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
#[path = "../count/paper.rs"]
#[allow(dead_code)]
mod paper;
mod reference;
mod replay;
#[path = "../attend/send.rs"]
#[allow(dead_code)]
mod send;
mod small;
#[path = "../count/spy.rs"]
#[allow(dead_code)]
mod spy;
mod step;
mod token;

use bench::Bench;
use chip::Chip;
use idle::Quiet;
use nano_tensa::json::Json;
use std::error::Error;
use std::process::Command;
use std::time::Duration;

/// From film/count.json. GB/s and GFLOPS.
pub struct Limits {
    read: f64,
    compute: f64,
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn save(path: &str, provisional: bool, rest: &str) -> std::io::Result<()> {
    let [date, machine, macos, power] = [
        "date '+%Y-%m-%d %H:%M'",
        "sysctl -n machdep.cpu.brand_string",
        "sw_vers -productVersion",
        "pmset -g batt | head -1",
    ]
    .map(shell);
    let head = format!("\"date\":{date:?},\"machine\":{machine:?},\"macos\":{macos:?},\"power\":{power:?}");
    std::fs::write(path, format!("{{{head},\"provisional\":{provisional},\n{rest}\n}}\n"))?;
    println!("\n-> {path}{}", if provisional { ", provisional: start again" } else { "" });
    Ok(())
}

type Block = fn(&Bench, &Limits) -> String;

fn main() -> Result<(), Box<dyn Error>> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let now = words.iter().any(|word| word == "now");
    let words: Vec<&str> = words.iter().map(|word| word.as_str()).filter(|word| *word != "now").collect();
    let minutes = if now { [0, 0] } else { [20, 360] };
    let [patience, together] = minutes.map(|minutes| Duration::from_secs(60 * minutes));
    let chip = Chip::new(Quiet::new(patience, together, &[]));
    match words[..] {
        ["check"] => {
            check::check();
        }
        ["token", folder, four] => {
            let bench = Bench::new(&chip, "token");
            let rows = token::token(&bench, &[("FP32", folder), ("4 bits", four)])?;
            let head = "\"model\":\"Qwen/Qwen3-0.6B\"";
            save("film/fuse-token.json", bench.provisional.get(), &format!("{head},\"rows\":[\n{rows}]"))?;
        }
        ["step", folder] => {
            let bench = Bench::new(&chip, "step");
            let rows = step::step(&bench, folder)?;
            let head = "\"model\":\"Qwen/Qwen3-0.6B\",\"numbers\":\"FP32\"";
            save("film/fuse-step.json", bench.provisional.get(), &format!("{head},\"rows\":[\n{rows}]"))?;
        }
        [] => {
            let json = Json::parse(&std::fs::read_to_string("film/count.json")?).unwrap();
            let limit = |key: &str| json["limits"][key].number().unwrap();
            let limits = Limits { read: limit("gigabytes_per_second"), compute: limit("gflops") };
            let mut parts = vec![
                format!(
                    "\"limits\":{{\"gigabytes_per_second\":{},\"gflops\":{}}}",
                    limits.read, limits.compute
                ),
                check::check(),
            ];
            let mut provisional = false;
            let all: [(&'static str, Block); 3] =
                [("chain", chain::ladder), ("tiny", chain::tiny), ("small", small::small)];
            for (name, work) in all {
                println!("\n{name}");
                let bench = Bench::new(&chip, name);
                let rows = work(&bench, &limits);
                provisional |= bench.provisional.get();
                parts.push(format!("\"{name}\":[\n{rows}]"));
            }
            save("film/fuse.json", provisional, &parts.join(",\n"))?;
        }
        _ => return Err("see the first lines of examples/fuse/main.rs".into()),
    }
    Ok(())
}
