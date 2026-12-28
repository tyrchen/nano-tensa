//! Teach Qwen3-0.6B a skill it does not have, one idea at a time. src/small.rs is the small part that learns, and
//! src/tune.rs teaches it.
//!
//!   cargo run --release --example tune -- data                                 # the three sets, as files in out/tune
//!   cargo run --release --example tune -- count <folder> <4-bit folder>        # why not all weights: film/tune-count.json
//!   cargo run --release --example tune -- look <folder>                        # which skill? film/tune-look.json
//!   cargo run --release --example tune -- check <folder> <4-bit folder>        # is it right? film/tune-check.json
//!   cargo run --release --example tune -- run <folder> <4-bit folder> <answers of episode 5> [minutes]
//!                                                                              # teach and judge: film/tune.json
//!   cargo run --release --example tune -- ask <folder> <small file> <four characters>  # one more poem
//!   cargo run --release --example tune -- time <folder> <4-bit folder> [now]   # how long a step takes: film/tune-time.json
//!   sh examples/tune/measure.sh <folder> <4-bit folder> <answers of episode 5> # the last two, and the numbers of the episode
//!
//! `run` keeps every answer and every hundred steps in out/tune and goes on where it was. When the minutes are over it
//! stops with code 3.

#[path = "../fuse/bench.rs"]
#[allow(dead_code)]
mod bench;
mod check;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
mod count;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
mod lab;
#[path = "../count/paper.rs"]
#[allow(dead_code)]
mod paper;
mod run;
mod skills;
#[path = "../count/spy.rs"]
#[allow(dead_code)]
mod spy;
mod time;

use skills::{Skill, Task, leaks};
use std::error::Error;
use std::process::Command;

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

pub fn save(path: &str, rest: &str) -> Result<(), Box<dyn Error>> {
    let [date, machine, macos, commit] = [
        "date '+%Y-%m-%d %H:%M'",
        "sysctl -n machdep.cpu.brand_string",
        "sw_vers -productVersion",
        "git describe --always --dirty",
    ]
    .map(shell);
    let head = format!("\"date\":{date:?},\"machine\":{machine:?},\"macos\":{macos:?},\"commit\":{commit:?}");
    std::fs::write(path, format!("{{{head},\n{rest}\n}}\n"))?;
    println!("\n-> {path}");
    Ok(())
}

/// Write the sets as files that `nano-tensa tune` can read, and look for leaks.
fn data() -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(lab::FOLDER)?;
    for skill in [Skill::Poem, Skill::Ledger] {
        let split = skill.split();
        for (name, tasks) in
            [("train", &split.train), ("held", &split.held), ("choose", &split.choose), ("last", &split.last)]
        {
            let line = |task: &Task| format!("{}\t{}\n", task.question, task.answer);
            let path = format!("{}/{}-{name}.tsv", lab::FOLDER, skill.name());
            std::fs::write(&path, tasks.iter().map(line).collect::<String>())?;
            println!("{path}: {} 个;和训练集重合:{:?}", tasks.len(), leaks(&split.train, tasks));
            println!("  {}", line(&tasks[0]).trim_end().replace('\t', "  →  "));
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match words[..] {
        ["data"] => data(),
        ["count", folder, four] => count::count(folder, four),
        ["look", folder] => run::look(folder),
        ["ask", folder, small, heads] => run::ask(folder, small, heads),
        ["check", folder, four] => check::check(folder, four),
        ["time", folder, four] => time::time(folder, four, false),
        ["time", folder, four, "now"] => time::time(folder, four, true),
        ["run", folder, four, answers] => run::run(folder, four, answers, None),
        ["run", folder, four, answers, minutes] => {
            let done = run::run(folder, four, answers, Some(minutes.parse()?));
            if done.as_ref().is_err_and(|e| e.is::<lab::TimeIsUp>()) {
                println!("{}", lab::TimeIsUp);
                std::process::exit(3);
            }
            done
        }
        _ => Err("see the first lines of examples/tune/main.rs".into()),
    }
}
