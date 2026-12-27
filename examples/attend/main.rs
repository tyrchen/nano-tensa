//! Attention without the table of scores, one idea at a time: for one new token, and for a whole text there and back.
//!
//!   cargo run --release --example attend -- check          # is every kernel right? no clock
//!   cargo run --release --example attend                   # everything, waiting for a quiet GPU
//!   cargo run --release --example attend -- row            # only these blocks: row, choices, text, blocks
//!   cargo run --release --example attend -- now            # do not wait; everything is provisional
//!   cargo run --release --example attend -- step <folder>  # whole training steps of Qwen3-0.6B: film/attend-step.json
//!
//! What is measured goes to out/matmul/attend_*, and film/attend.json is all of it together. Starting again
//! repeats only what has not had a good moment yet. After a change of a kernel, delete those files.

mod check;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
#[path = "../matmul/measure.rs"]
#[allow(dead_code)]
mod measure;
mod row;
mod send;
mod step;
mod text;

use chip::Chip;
use idle::Quiet;
use measure::Clock;
use nano_tensa::json::Json;
use row::{Cache, LAYERS, Many, PLAIN, Real};
use send::Lab;
use std::process::Command;
use std::time::Duration;
use text::Text;

/// From film/limits.json. GB/s and GFLOPS.
struct Limits {
    read: f64,
    compute: f64,
}

/// Commands are repeated until about this many bytes have passed, so that a short one is not lost in the start of
/// a command buffer.
const PASS: usize = 1 << 28;

fn time_row(clock: &Clock, lab: &Lab, limits: &Limits, cache: &Cache, rung: row::Rung, note: &str) -> String {
    let name = rung.name() + note;
    let (seen, bytes) = (cache.seen, cache.bytes());
    let times = PASS.div_ceil(bytes).min(16);
    let speed = || (bytes * times) as f64 / cache.run(lab, rung, times) / 1e9;
    let runs = clock.runs(&format!("{seen} {name}"), speed);
    let ms = bytes as f64 / runs.median() / 1e6;
    let least = [bytes as f64 / limits.read, 2.0 * cache.multiplications() as f64 / limits.compute];
    println!("  {seen:>5} seen  {:<52} {ms:>8.3} ms  {:>6.1} GB/s", name, runs.median());
    format!(
        "{{\"seen\":{seen},\"rung\":{:?},\"ms\":{ms:.4},\"moving_at_least_ms\":{:.4},\"computing_at_least_ms\":{:.4},\"bytes\":{bytes},{}}}",
        name,
        least[0] / 1e6,
        least[1] / 1e6,
        runs.json()
    )
}

/// One token against the cache of all 28 layers.
fn ladder(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let groups = |groups| row::Rung::Many(Many { groups, ..PLAIN });
    let mut rows = vec![];
    for seen in [65, 257, 1025, 2049, 4097, 8193] {
        let cache = Cache::new(clock.chip, seen, LAYERS, PLAIN, 1.0);
        for rung in [row::Rung::Table, row::Rung::OneThread]
            .into_iter()
            .chain([1, 2, 4, 8, 16, 32].map(groups))
            .chain([row::Rung::Engine])
        {
            rows.push(time_row(clock, &lab, limits, &cache, rung, ""));
        }
    }
    rows.join(",\n")
}

/// The other choices, one changed at a time. Whatever can use the same cache does. Where the system puts a cache
/// makes a difference too, so the plain one is measured again in fresh memory, three times.
fn choices(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let best = Many { groups: 16, ..PLAIN };
    let alike = vec![
        best,
        Many { groups: 1, teams: 16, ..best },
        Many { groups: 4, teams: 4, ..best },
        Many { together: true, ..best },
        Many { at_once: 4, ..best },
        Many { together: true, at_once: 4, ..best },
        Many { only_fetch: true, ..best },
        Many { at_hand: true, ..best },
    ];
    let side_by_side = Many { side_by_side: true, ..best };
    let kinds = [
        alike,
        vec![side_by_side, Many { together: true, at_once: 4, ..side_by_side }],
        vec![Many { real: Real::Fp16, ..best }],
        vec![Many { real: Real::Bf16, ..best }],
    ];
    let mut rows = vec![];
    for seen in [65, 1025, 4097] {
        for kind in &kinds {
            let cache = Cache::new(clock.chip, seen, LAYERS, kind[0], 1.0);
            for &how in kind {
                rows.push(time_row(clock, &lab, limits, &cache, row::Rung::Many(how), ""));
            }
        }
        let fresh = [1, 2, 3].map(|_| Cache::new(clock.chip, seen, LAYERS, best, 1.0));
        for (cache, note) in fresh.iter().zip([", fresh memory 1", ", fresh memory 2", ", fresh memory 3"]) {
            rows.push(time_row(clock, &lab, limits, cache, row::Rung::Many(best), note));
        }
    }
    rows.join(",\n")
}

/// More than this for the tables of one layer, and the Mac would start to swap.
const MOST: usize = 24 << 30;

fn time_text(clock: &Clock, limits: &Limits, chars: usize, rung: text::Rung) -> String {
    let gpu = rung.gpu(None);
    let head = format!("\"characters\":{chars},\"rung\":{:?}", rung.name());
    let text = Text::random(&gpu, chars, 1.0);
    let between = text.between(rung);
    if between > MOST {
        println!("  {chars:>5} characters  {:<40} {} GB of tables: not run", rung.name(), between >> 30);
        return format!("{{{head},\"between_bytes\":{between},\"not_run\":\"the tables do not fit\"}}");
    }
    let mut parts = vec![];
    for back in [false, true] {
        let (name, operations) = (if back { "backward" } else { "forward" }, text.operations(back) as f64);
        if back && rung == text::Rung::Row {
            continue;
        }
        let before = text.forward(&gpu, rung);
        gpu.wait();
        let times = (4e9 / operations).ceil().min(16.0) as usize;
        let runs = clock.runs(&format!("{chars} {} {name}", rung.name()), || {
            gpu.seconds.set(0.0);
            for _ in 0..times {
                if back {
                    text.backward(&gpu, rung, &before);
                } else {
                    text.forward(&gpu, rung);
                }
            }
            gpu.wait();
            operations * times as f64 / gpu.seconds.get() / 1e9
        });
        let ms = operations / runs.median() / 1e6;
        println!(
            "  {chars:>5} characters  {:<40} {name:<8} {ms:>9.3} ms  {:>7.0} GFLOPS",
            rung.name(),
            runs.median()
        );
        parts.push(format!(
            "\"{name}\":{{\"ms\":{ms:.4},\"computing_at_least_ms\":{:.4},{}}}",
            operations / limits.compute / 1e6,
            runs.json()
        ));
    }
    format!("{{{head},\"between_bytes\":{between},\n {}}}", parts.join(",\n "))
}

/// A text through one layer, there and back.
fn long_and_short(clock: &Clock, limits: &Limits) -> String {
    use text::Rung::{Registers, Row, Shared, Table, WideTable};
    let mut rows = vec![];
    for chars in [64, 128, 256, 384, 512, 1024, 2048, 4096, 8192, 16_384] {
        for rung in [Table, WideTable, Row, Shared([16, 64]), Registers([16, 64])] {
            rows.push(time_text(clock, limits, chars, rung));
        }
    }
    rows.join(",\n")
}

fn blocks(clock: &Clock, limits: &Limits) -> String {
    use text::Rung::{Registers, Shared};
    let mut rows = vec![];
    for chars in [128, 2048] {
        for size in [[16, 32], [16, 64], [16, 128], [32, 32], [32, 64]] {
            rows.push(time_text(clock, limits, chars, Registers(size)));
        }
        for size in [[16, 32], [16, 64], [32, 64]] {
            rows.push(time_text(clock, limits, chars, Shared(size)));
        }
    }
    rows.join(",\n")
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

type Block = fn(&Clock, &Limits) -> String;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let (now, only_check) = (words.iter().any(|w| w == "now"), words.iter().any(|w| w == "check"));
    let wanted: Vec<&String> = words.iter().filter(|w| *w != "now").collect();
    let json = Json::parse(&std::fs::read_to_string("film/count.json")?).unwrap();
    let limit = |key: &str| json["limits"][key].number().unwrap();
    let limits = Limits { read: limit("gigabytes_per_second"), compute: limit("gflops") };
    let patience = if now { [Duration::ZERO; 2] } else { [20, 40 * 60].map(Duration::from_secs) };
    let chip = Chip::new(Quiet::new(patience[0], patience[1], &[]));
    std::fs::create_dir_all("out/matmul")?;
    if let ["step", folder] = wanted.iter().map(|w| w.as_str()).collect::<Vec<&str>>()[..] {
        let rows = step::steps(&chip, folder)?;
        let json = format!(
            "{{\"date\":{:?},\"machine\":{:?},\"macos\":{:?},\"power\":{:?},\"model\":\"Qwen/Qwen3-0.6B\",\"numbers\":\"FP32\",\"rows\":[\n{rows}\n]}}\n",
            shell("date '+%Y-%m-%d %H:%M'"),
            shell("sysctl -n machdep.cpu.brand_string"),
            shell("sw_vers -productVersion"),
            shell("pmset -g batt | head -1"),
        );
        std::fs::write("film/attend-step.json", json)?;
        println!("\n-> film/attend-step.json");
        return Ok(());
    }
    let checked = check::check(&chip);
    if only_check {
        return Ok(());
    }
    let all: [(&str, Block); 4] =
        [("row", ladder), ("choices", choices), ("text", long_and_short), ("blocks", blocks)];
    let path = |name: &str| format!("out/matmul/attend_{name}.json");
    for (name, work) in all {
        if wanted.is_empty() || wanted.iter().any(|w| *w == name) {
            println!("\n{name}");
            let clock = Clock::new(&chip, &format!("attend_{name}"));
            let rows = work(&clock, &limits);
            let head = format!(
                "\"date\":{:?},\"provisional\":{}",
                shell("date '+%Y-%m-%d %H:%M'"),
                clock.provisional()
            );
            std::fs::write(path(name), format!("\"{name}\":{{{head},\"rows\":[\n{rows}]}}"))?;
        }
    }
    let parts: std::io::Result<Vec<String>> =
        all.iter().map(|(name, _)| std::fs::read_to_string(path(name))).collect();
    let Ok(parts) = parts else {
        println!("\nsome blocks are still missing: film/attend.json is not written");
        return Ok(());
    };
    let head = format!(
        "\"machine\":{:?},\"macos\":{:?},\"power\":{:?},\"warm_up_runs\":{},\"runs\":{},\"limits\":{{\"gigabytes_per_second\":{},\"gflops\":{}}},\"units\":\"row and choices: median and runs in GB/s of keys and values; text and blocks: in GFLOPS of the definition\"",
        shell("sysctl -n machdep.cpu.brand_string"),
        shell("sw_vers -productVersion"),
        shell("pmset -g batt | head -1"),
        measure::WARM_UP,
        measure::RUNS,
        limits.read,
        limits.compute
    );
    std::fs::write("film/attend.json", format!("{{{head},\n{checked},\n{}\n}}\n", parts.join(",\n")))?;
    println!("\n-> film/attend.json");
    Ok(())
}
