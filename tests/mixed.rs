//! Mixed precision: see examples/peak/checks.rs. Nothing here needs a model file.

#[path = "../examples/peak/checks.rs"]
#[allow(dead_code)] // the example uses more of it
mod checks;

use checks::{CHECKS, SCALE, Setup};
use nano_tensa::gpu::Gpu;

#[test]
fn every_check_passes() {
    let gpu = Gpu::new();
    if let Some(why) = &gpu.no_units {
        eprintln!("skipped: {why}");
        return;
    }
    let mut failed = vec![];
    for (name, check) in CHECKS {
        match check(&gpu, Setup { scale: SCALE }) {
            Ok(said) => println!("{name}: {said}"),
            Err(why) => failed.push(format!("{name}: {why}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
