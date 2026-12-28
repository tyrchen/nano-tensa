//! Rulers that measure wrong. Lesson 6 warns of them; here each one is really used, next to the right one:
//! a loop the compiler removes, a sum nobody writes down, all threads in the same place, a piece of
//! memory that fits into a cache. Every ruler is the engine's own with one change.
//!
//!   cargo run --release --example rulers         # wait for a quiet GPU
//!   cargo run --release --example rulers -- now  # do not wait; everything is provisional
//!
//! Writes film/rulers.json.

#[path = "limits/chip.rs"]
#[allow(dead_code)]
mod chip;
#[path = "limits/idle.rs"]
#[allow(dead_code)]
mod idle;

use chip::Chip;
use idle::Quiet;
use nano_tensa::bench::{ceiling, measure};
use nano_tensa::gpu::Gpu;
use nano_tensa::limits::{long, read_through};
use std::time::Duration;

const KERNELS: &str = include_str!("../src/kernels.metal");
/// See examples/limits: what `Chip::pace` says when this chip runs freely.
const USUAL_PACE: f64 = 6970.0;

/// Four passes over a piece of memory, in GB/s.
fn reading(gpu: &Gpu, bytes: usize) -> Vec<f64> {
    let x = gpu.tensor(&vec![1.0; bytes / 4], [1, 1, bytes / 4]);
    // Always 4 GB in all, however short the piece is.
    let times = 4 * long() / bytes;
    measure(gpu, (times * bytes) as f64, || {
        for _ in 0..times {
            read_through(gpu, &x, 1 << 17);
        }
    })
}

fn main() -> std::io::Result<()> {
    let now = std::env::args().any(|word| word == "now");
    let patience = Duration::from_secs(if now { 0 } else { 60 });
    let chip = Chip::new(Quiet::new(patience, 5 * patience, &[]));
    let computing = |gpu: &Gpu| ceiling(gpu).gflops;
    let memory = |gpu: &Gpu| reading(gpu, long());
    let short = |gpu: &Gpu| reading(gpu, 64 << 20);
    let shorter = |gpu: &Gpu| reading(gpu, 32 << 20);
    let shortest = |gpu: &Gpu| reading(gpu, 16 << 20);
    type Ruler<'a> = (&'a str, &'a str, &'a dyn Fn(&Gpu) -> Vec<f64>, &'a str, &'a str);
    let rulers: [Ruler; 8] = [
        ("computing, right", "GFLOPS", &computing, "", ""),
        (
            "only one chain of eight is written down",
            "GFLOPS",
            &computing,
            "for (uint j = 0; j < 8; j++) sum += x[j];\n    out[i] = sum.x",
            "sum = x[0];\n    out[i] = sum.x",
        ),
        ("reading 1 GB, right", "GB/s", &memory, "", ""),
        ("the sum is not written down", "GB/s", &memory, "    out[i] = sum;\n}", "    out[i] = 0;\n}"),
        (
            "all threads read the same stretch",
            "GB/s",
            &memory,
            "uint start = i / 32 * steps * 256 + i % 32;",
            "uint start = i % 32;",
        ),
        ("reading 64 MB again and again", "GB/s", &short, "", ""),
        ("reading 32 MB again and again", "GB/s", &shorter, "", ""),
        ("reading 16 MB again and again", "GB/s", &shortest, "", ""),
    ];
    let (mut rows, mut provisional) = (vec![], now);
    for (name, unit, ruler, right, wrong) in rulers {
        assert!(right.is_empty() || KERNELS.matches(right).count() == 1, "{name}: nothing to change");
        let source = if right.is_empty() { KERNELS.to_string() } else { KERNELS.replace(right, wrong) };
        let gpu = Gpu::with_kernels(&source);
        let fit = || chip.pace() > 0.95 * USUAL_PACE;
        let (speeds, note) = chip.quiet.moment(fit, || ruler(&gpu), |_| true);
        let bad = note.disturbed || !note.fit;
        provisional |= bad;
        let median = speeds[speeds.len() / 2];
        println!("{name:<42} {median:>10.0} {unit}{}", if bad { "  (暂定)" } else { "" });
        let [before, during, after] = note.others;
        let runs: Vec<String> = speeds.iter().map(|s| format!("{s:.1}")).collect();
        rows.push(format!(
            "{{\"ruler\":\"{name}\",\"unit\":\"{unit}\",\"median\":{median:.1},\"provisional\":{bad},\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"runs\":[{}]}}",
            runs.join(",")
        ));
    }
    std::fs::write(
        "film/rulers.json",
        format!("{{\"provisional\":{provisional},\n\"rulers\":[\n{}\n]}}\n", rows.join(",\n")),
    )
}
