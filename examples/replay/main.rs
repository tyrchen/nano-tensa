//! The executor, one idea at a time. src/replay.rs plans, src/ahead.rs and src/learner.rs go ahead.
//!
//!   cargo run --release --example replay                                       # is it right? film/replay-check.json
//!   cargo run --release --example replay -- count <folder> <4-bit folder>      # no clock: film/replay-count.json
//!   cargo run --release --example replay -- answers <folder> <4-bit> <answers> # no clock: film/replay-answers.json
//!   cargo run --release --example replay -- token <folder> <4-bit folder>      # film/replay-token.json
//!   cargo run --release --example replay -- step <folder>                      # film/replay-step.json
//!   cargo run --release --example replay -- strip <folder>                     # film/gap-12.json or gap-12-four.json;
//!                                                                              # with 16 behind it gap-16.json
//!   sh examples/replay/measure.sh <folder> <4-bit folder>                      # everything with a clock
//!
//! With the word `now` at the end it does not wait for a quiet GPU, writes to out/ and not to film/, and everything is
//! provisional. Every time is kept in out/replay once it was measured in a good moment, and starting again repeats only
//! the others. After a change of the engine, delete those files.

mod answers;
mod bench;
mod check;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
mod count;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
mod kinds;
mod ladder;
#[path = "../count/model.rs"]
#[allow(dead_code)]
mod model;
#[path = "../count/paper.rs"]
#[allow(dead_code)]
mod paper;
mod safe;
mod steps;
mod strip;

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

/// `provisional` is None if there was no clock.
fn save(path: &str, provisional: Option<bool>, rest: &str) -> std::io::Result<()> {
    let [date, machine, macos, power] = [
        "date '+%Y-%m-%d %H:%M'",
        "sysctl -n machdep.cpu.brand_string",
        "sw_vers -productVersion",
        "pmset -g batt | head -1",
    ]
    .map(shell);
    let mut head = format!("\"date\":{date:?},\"machine\":{machine:?},\"macos\":{macos:?}");
    if let Some(provisional) = provisional {
        head += &format!(",\"power\":{power:?},\"provisional\":{provisional}");
    }
    std::fs::write(path, format!("{{{head},\n{rest}\n}}\n"))?;
    println!("\n-> {path}{}", if provisional == Some(true) { ", provisional: start again" } else { "" });
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let now = args.pop_if(|word| word == "now").is_some();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    // For one measurement, and for all of them.
    let patience = if now { [0, 0] } else { [120, 3 * 3600] }.map(Duration::from_secs);
    let place = |file: &str| format!("{}/{file}", if now { "out" } else { "film" });
    match args[..] {
        [] => return Ok(save("film/replay-check.json", None, &check::check())?),
        ["count", folder, four] => {
            return Ok(save("film/replay-count.json", None, &count::count(folder, four)?)?);
        }
        ["answers", folder, four, answers] => {
            return Ok(save("film/replay-answers.json", None, &answers::answers(folder, four, answers)?)?);
        }
        _ => {}
    }
    let chip = Chip::new(Quiet::new(patience[0], patience[1], &[]));
    let json = Json::parse(&std::fs::read_to_string("film/count.json")?)?;
    let limit = |key: &str| json["limits"][key].number().unwrap();
    let limits = Limits { read: limit("gigabytes_per_second"), compute: limit("gflops") };
    let (bench, file, rest);
    match args[..] {
        ["token", folder, four] => {
            bench = Bench::new(&chip, "token");
            file = "replay-token.json";
            rest = ladder::token(&bench, &[("FP32", folder), ("4 bit", four)])?;
        }
        ["step", folder] => {
            bench = Bench::new(&chip, "step");
            file = "replay-step.json";
            rest = steps::steps(&bench, folder)?;
        }
        // The same strip for the assembled engine of episode 16, in files of its own.
        ["strip", folder] | ["strip", folder, "16"] => {
            let last = args.len() == 3;
            bench = Bench::new(&chip, if last { "strip-16" } else { "strip" });
            let (all, four) = strip::strip(&bench, &limits, folder)?;
            file = match (last, four) {
                (false, false) => "gap-12.json",
                (false, true) => "gap-12-four.json",
                (true, false) => "gap-16.json",
                (true, true) => "gap-16-four.json",
            };
            rest = all;
        }
        _ => return Err("see the first lines of examples/replay/main.rs".into()),
    }
    Ok(save(&place(file), Some(bench.provisional.get()), &rest)?)
}
