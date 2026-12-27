//! Episode 13: the training step, pushed as far as it goes. One idea at a time: the ceiling of a step, mixed precision,
//! the joined optimizer, more tokens in a step, and what is left. src/mixed.rs is the engine's part.
//!
//!   cargo run --release --example peak -- check                       # no model, no clock: film/peak-check.json
//!   cargo run --release --example peak -- nano                        # no clock: one more recipe on the small model,
//!                                                                     # film/peak-nano.json once all are there
//!   cargo run --release --example peak -- count <folder>              # no clock: film/peak-count.json
//!   cargo run --release --example peak -- answers <folder> <answers>  # no clock: film/peak-answers.json
//!   cargo run --release --example peak -- ladder <folder>             # film/peak-step.json
//!   cargo run --release --example peak -- strip <folder>              # film/gap-13.json
//!   sh examples/peak/measure.sh <folder>                              # everything with a clock
//!
//! Every time is kept in out/replay (as peak-*) once it was measured in a good moment, and starting again repeats only
//! the others. After a change of the engine, delete those files. With the word `now` at the end, ladder and strip do
//! not wait for a quiet GPU, write to out/ and not to film/, and everything is provisional.

mod answers;
#[path = "../replay/bench.rs"]
#[allow(dead_code)]
mod bench;
mod checks;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
mod count;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
#[path = "../replay/kinds.rs"]
mod kinds;
mod nano;
mod plant;
mod steps;

use std::error::Error;
use std::process::Command;

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// `provisional` is None if there was no clock.
pub fn save(path: &str, provisional: Option<bool>, rest: &str) -> std::io::Result<()> {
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

fn quote(text: &str) -> String {
    format!("{text:?}")
}

/// Every check on the engine, then on every spoiled engine.
fn check() -> Result<String, Box<dyn Error>> {
    let gpu = nano_tensa::gpu::Gpu::new();
    if let Some(why) = &gpu.no_units {
        return Err(format!("mixed precision needs the matrix units: {why}").into());
    }
    let mut rows = vec![];
    for (name, check) in checks::CHECKS {
        let said = check(&gpu, checks::Setup { scale: checks::SCALE });
        println!(
            "  {name:<34} {}",
            match &said {
                Ok(s) => format!("对  {s}"),
                Err(s) => format!("错  {s}"),
            }
        );
        let (right, text) = match said {
            Ok(s) => (true, s),
            Err(s) => (false, s),
        };
        rows.push(format!("{{\"check\":{name:?},\"passes\":{right},\"said\":{}}}", quote(&text)));
    }
    drop(gpu);
    let mut plants = vec![];
    for plant in &plant::PLANTS {
        let results = plant::run(plant);
        let failed: Vec<&str> = results.iter().filter(|(_, r)| r.is_err()).map(|(name, _)| *name).collect();
        let caught = failed.contains(&plant.caught_by);
        let said = results.iter().find(|(name, _)| *name == plant.caught_by).map(|(_, r)| match r {
            Ok(s) | Err(s) => s.clone(),
        });
        println!("  种下:{:<48} {} {failed:?}", plant.name, if caught { "抓住了" } else { "溜走了" });
        plants.push(format!(
            "{{\"mistake\":{:?},\"caught_by\":{:?},\"caught\":{caught},\"failed\":{failed:?},\"said\":{}}}",
            plant.name,
            plant.caught_by,
            quote(&said.unwrap_or_default())
        ));
    }
    Ok(format!("\"checks\":[\n{}\n],\n\"planted\":[\n{}\n]", rows.join(",\n"), plants.join(",\n")))
}

/// One more run of the small model, or all of them together once every run is there.
fn nano() -> Result<Option<String>, Box<dyn Error>> {
    std::fs::create_dir_all("out/peak")?;
    let place = |name: &str| format!("out/peak/nano {}.json", name.replace([',', ' '], "_"));
    for (name, recipe, seed) in nano::runs() {
        if std::fs::metadata(place(name)).is_ok() {
            continue;
        }
        println!("  {name}");
        let gpu = nano_tensa::gpu::Gpu::new();
        let (train, val) = nano::train(&gpu, recipe, seed);
        let fixed = |all: &[f64]| all.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",");
        let row = format!(
            "{{\"run\":{name:?},\"recipe\":{:?},\"order_seed\":{seed},\"train_loss_every_25\":[{}],\"val_loss_every_250\":[{}]}}",
            format!("{recipe:?}"),
            fixed(&train),
            fixed(&val)
        );
        std::fs::write(place(name), row)?;
        return Ok(None);
    }
    let rows: Vec<String> = nano::runs()
        .iter()
        .map(|(name, _, _)| std::fs::read_to_string(place(name)))
        .collect::<Result<_, _>>()?;
    Ok(Some(format!("\"steps\":{},\"runs\":[\n{}\n]", nano::STEPS, rows.join(",\n"))))
}

fn patience(seconds: u64) -> std::time::Duration {
    std::time::Duration::from_secs(seconds)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // With `now` at the end it does not wait for a quiet GPU, writes to out/ and not to film/, and is provisional.
    let now = args.pop_if(|word| word == "now").is_some();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let quiet = || {
        idle::Quiet::new(patience(if now { 0 } else { 120 }), patience(if now { 0 } else { 3 * 3600 }), &[])
    };
    let place = |file: &str| format!("{}/{file}", if now { "out" } else { "film" });
    match args[..] {
        ["check"] => save("film/peak-check.json", None, &check()?)?,
        ["nano"] => {
            if let Some(all) = nano()? {
                save("film/peak-nano.json", None, &all)?;
            }
        }
        ["answers", folder, reference] => {
            save("film/peak-answers.json", None, &answers::answers(folder, reference)?)?;
        }
        ["count", folder] => save("film/peak-count.json", None, &count::count(folder)?)?,
        ["ladder", folder] => {
            let chip = chip::Chip::new(quiet());
            let bench = bench::Bench::new(&chip, if now { "peak-step-now" } else { "peak-step" });
            let rest = steps::ladder(&bench, folder)?;
            save(&place("peak-step.json"), Some(bench.provisional.get() || now), &rest)?;
        }
        ["strip", folder] => {
            let chip = chip::Chip::new(quiet());
            let bench = bench::Bench::new(&chip, if now { "peak-strip-now" } else { "peak-strip" });
            let rest = steps::strip(&bench, folder)?;
            save(&place("gap-13.json"), Some(bench.provisional.get() || now), &rest)?;
        }
        _ => return Err("see the first lines of examples/peak/main.rs".into()),
    }
    Ok(())
}
