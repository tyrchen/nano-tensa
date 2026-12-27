//! The matrix product, one idea at a time, until it is close to what the chip can do.
//!
//!   cargo run --release --example matmul -- check            # is every kernel right? no clock
//!   cargo run --release --example matmul                     # everything, waiting for a quiet GPU
//!   cargo run --release --example matmul -- ladder one_row   # only these blocks
//!   cargo run --release --example matmul -- now              # do not wait; everything is provisional
//!
//! Two jobs, and a different limit stops each. Many rows: every number that is fetched can be used many
//! times, so computing decides. One row, as in writing one token: every weight is used once, so moving
//! decides. The limits come from film/limits.json. The shader cores and the matrix units are different
//! hardware with different limits: every speed is held against the limit of the hardware that made it.
//!
//! What is measured goes to out/matmul/, and film/matmul.json is all of it together. Starting the program
//! again repeats only what has not had a good moment yet. After a change of a kernel, delete out/matmul/.

mod check;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
mod many;
mod measure;
mod one;
mod run;

use chip::Chip;
use idle::Quiet;
use measure::Clock;
use nano_tensa::json::Json;
use std::time::Duration;

/// From film/limits.json, the middle of 15 runs each.
pub struct Limits {
    /// Ordinary shader cores, FP32, the fastest of all shapes tried. GFLOPS.
    pub cores: f64,
    /// The matrix units, for FP32, FP16 and BF16. GFLOPS.
    pub units: [f64; 3],
    /// Reading 2 GB. GB/s.
    pub read: f64,
}

impl Limits {
    fn load() -> Limits {
        let json = Json::parse(&std::fs::read_to_string("film/limits.json").unwrap()).unwrap();
        let best = |rows: &Json, keep: &dyn Fn(&Json) -> bool| {
            let speeds = rows.list().iter().filter(|row| keep(row)).filter_map(|row| row["median"].number());
            speeds.fold(0.0, f64::max)
        };
        let units =
            |name: &str| best(&json["matrix_units"]["shapes"], &|row| row["numbers"].text() == Some(name));
        Limits {
            cores: best(&json["shader_fp32"]["shapes"], &|_| true),
            units: [units("FP32"), units("FP16"), units("BF16")],
            read: json["read"]["sizes"].list().last().unwrap()["median"].number().unwrap(),
        }
    }
}

type Block<'a> = &'a dyn Fn(&Clock) -> String;

fn main() -> std::io::Result<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let (now, only_check) = (words.iter().any(|w| w == "now"), words.iter().any(|w| w == "check"));
    let wanted: Vec<&String> = words.iter().filter(|w| *w != "now").collect();
    let limits = Limits::load();
    let patience = if now { [Duration::ZERO; 2] } else { [20, 40 * 60].map(Duration::from_secs) };
    let chip = Chip::new(Quiet::new(patience[0], patience[1], &[]));
    std::fs::create_dir_all("out/matmul")?;
    let checked = check::check(&chip);
    if only_check {
        return Ok(());
    }
    let blocks: [(&str, Block); 12] = [
        ("ladder", &|clock| many::ladder(clock, &limits)),
        ("tiles", &|clock| many::tiles(clock, &limits)),
        ("neighbours", &|clock| many::neighbours(clock, &limits)),
        ("near", &|clock| many::near(clock, &limits)),
        ("blocks", &|clock| many::blocks(clock, &limits)),
        ("engine", &|clock| many::engine(clock, &limits)),
        ("order", &|clock| many::order(clock, &limits)),
        ("one_row", &|clock| one::ladder(clock, &limits)),
        ("sharing", &|clock| one::sharing(clock, &limits)),
        ("one_token", &|clock| one::token(clock, &limits)),
        ("few_rows", &many::few_rows),
        ("small_engine", &many::small_engine),
    ];
    let path = |name: &str| format!("out/matmul/{name}.json");
    for (name, work) in &blocks {
        if wanted.is_empty() || wanted.iter().any(|w| w == name) {
            println!("\n{name}");
            let clock = Clock::new(&chip, name);
            let rows = work(&clock);
            let head = format!(
                "\"date\":{:?},\"provisional\":{}",
                run::shell("date '+%Y-%m-%d %H:%M'"),
                clock.provisional()
            );
            std::fs::write(path(name), format!("\"{name}\":{{{head},\n{rows}}}"))?;
        }
    }
    let parts: std::io::Result<Vec<String>> =
        blocks.iter().map(|(name, _)| std::fs::read_to_string(path(name))).collect();
    let Ok(parts) = parts else {
        println!("\nsome blocks are still missing: film/matmul.json is not written");
        return Ok(());
    };
    let head = format!(
        "\"machine\":{:?},\"macos\":{:?},\"power\":{:?},\"warm_up_runs\":{},\"runs\":{},\n\"limits\":{{\"shader_cores_fp32_gflops\":{},\"matrix_units_fp32_gflops\":{},\"matrix_units_fp16_gflops\":{},\"matrix_units_bf16_gflops\":{},\"read_gigabytes_per_second\":{}}}",
        run::name(&chip),
        run::shell("sw_vers -productVersion"),
        run::shell("pmset -g batt | head -1"),
        measure::WARM_UP,
        measure::RUNS,
        limits.cores,
        limits.units[0],
        limits.units[1],
        limits.units[2],
        limits.read
    );
    std::fs::write("film/matmul.json", format!("{{{head},\n{checked},\n{}\n}}\n", parts.join(",\n")))?;
    println!("\n-> film/matmul.json");
    Ok(())
}
