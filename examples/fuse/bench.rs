//! Milliseconds, measured in one quiet moment, and kept on disk until a better moment comes. Which try is kept depends
//! on the conditions alone, never on the times.

use crate::chip::Chip;
use crate::idle::Note;
use std::cell::Cell;

const WARM_UP: usize = 3;
const RUNS: usize = 11;
/// See examples/limits: what `Chip::pace` says when this chip runs freely.
const USUAL_PACE: f64 = 6970.0;
const FOLDER: &str = "out/fuse";

pub struct Bench<'a> {
    pub chip: &'a Chip,
    block: &'static str,
    pub provisional: Cell<bool>,
}

/// The middle one of the runs, and all that is known about them, as JSON.
pub struct Time {
    pub ms: f64,
    pub json: String,
}

impl Bench<'_> {
    pub fn new<'a>(chip: &'a Chip, block: &'static str) -> Bench<'a> {
        std::fs::create_dir_all(FOLDER).unwrap();
        Bench { chip, block, provisional: false.into() }
    }

    /// `once` does the work and returns milliseconds.
    pub fn time(&self, name: &str, once: impl FnMut() -> f64) -> Time {
        self.time_runs(name, [WARM_UP, RUNS], once)
    }

    pub fn time_runs(&self, name: &str, [warm_up, runs]: [usize; 2], mut once: impl FnMut() -> f64) -> Time {
        let path = format!("{FOLDER}/{}.{}.txt", self.block, name.replace([' ', '/'], "_"));
        if let Some((ms, json)) =
            std::fs::read_to_string(&path).ok().as_deref().and_then(|text| text.split_once('\n'))
        {
            return Time { ms: ms.parse().unwrap(), json: json.to_string() };
        }
        let fit = || self.chip.pace() > 0.95 * USUAL_PACE;
        let work = || {
            let mut all: Vec<f64> = (0..warm_up + runs).map(|_| once()).skip(warm_up).collect();
            all.sort_by(f64::total_cmp);
            all
        };
        let steady = |all: &Vec<f64>| all[runs / 2] < 1.03 * all[0];
        let (all, note) = self.chip.quiet.moment(fit, work, steady);
        let good = note.badness() == 0.0;
        let Note { others: [before, during, after], attempts, fit, steady, .. } = note;
        self.provisional.set(self.provisional.get() || !good);
        if !good {
            println!(
                "  not a good moment for {name}: others {before:.1} {during:.1} {after:.1} %, full pace {fit}"
            );
        }
        let list: Vec<String> = all.iter().map(|ms| format!("{ms:.5}")).collect();
        let (ms, list) = (all[runs / 2], list.join(","));
        let json = format!(
            "\"ms\":{ms:.5},\"runs_ms\":[{list}],\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{attempts},\"full_pace\":{fit},\"steady\":{steady},\"provisional\":{}",
            !good
        );
        if good {
            std::fs::write(path, format!("{ms}\n{json}")).unwrap();
        }
        Time { ms, json }
    }
}
