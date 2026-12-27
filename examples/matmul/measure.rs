//! Fifteen runs in one quiet moment, kept on disk until a better moment comes. Which try is kept depends on
//! the conditions alone, never on the speeds.

use crate::chip::Chip;
use crate::idle::Note;
use std::cell::Cell;

pub const WARM_UP: usize = 5;
pub const RUNS: usize = 15;
/// See examples/limits: what `Chip::pace` says when this chip runs freely.
const USUAL_PACE: f64 = 6970.0;

pub struct Clock<'a> {
    pub chip: &'a Chip,
    block: String,
    provisional: Cell<bool>,
}

/// Speeds, sorted from slow to fast.
pub struct Runs {
    speeds: Vec<f64>,
    note: Note,
}

impl Clock<'_> {
    pub fn new<'a>(chip: &'a Chip, block: &str) -> Clock<'a> {
        Clock { chip, block: block.into(), provisional: false.into() }
    }

    pub fn provisional(&self) -> bool {
        self.provisional.get()
    }

    /// `once` runs the work and returns a speed. `name` says what is measured, and nothing else may.
    pub fn runs(&self, name: &str, mut once: impl FnMut() -> f64) -> Runs {
        let name = name.replace([' ', '/'], "_");
        let path = format!("out/matmul/{}.{name}.txt", self.block);
        let old = std::fs::read_to_string(&path).ok().map(|text| Runs::read(&text));
        let runs = match old {
            Some(old) if old.note.badness() == 0.0 => old,
            _ => {
                let fit = || self.chip.pace() > 0.98 * USUAL_PACE;
                let work = || {
                    let mut speeds: Vec<f64> = (0..WARM_UP + RUNS).map(|_| once()).skip(WARM_UP).collect();
                    speeds.sort_by(f64::total_cmp);
                    speeds
                };
                let steady = |speeds: &Vec<f64>| speeds[RUNS / 2] > 0.97 * speeds[RUNS - 1];
                let (speeds, note) = self.chip.quiet.moment(fit, work, steady);
                let new = Runs { speeds, note };
                match old {
                    Some(old) if old.note.badness() <= new.note.badness() => old,
                    _ => {
                        std::fs::write(&path, new.write()).unwrap();
                        new
                    }
                }
            }
        };
        self.provisional.set(self.provisional.get() || runs.note.badness() > 0.0);
        runs
    }
}

impl Runs {
    pub fn median(&self) -> f64 {
        self.speeds[RUNS / 2]
    }

    pub fn json(&self) -> String {
        let runs: Vec<String> = self.speeds.iter().map(|speed| format!("{speed:.1}")).collect();
        let Note { others: [before, during, after], attempts, disturbed, fit, steady } = self.note;
        format!(
            "\"median\":{:.1},\"best\":{:.1},\"runs\":[{}],\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{attempts},\"disturbed\":{disturbed},\"full_pace\":{fit},\"steady\":{steady}",
            self.median(),
            self.speeds[RUNS - 1],
            runs.join(",")
        )
    }

    fn write(&self) -> String {
        let Note { others: [before, during, after], attempts, disturbed, fit, steady } = &self.note;
        let runs: Vec<String> = self.speeds.iter().map(f64::to_string).collect();
        format!("{before} {during} {after} {attempts} {disturbed} {fit} {steady}\n{}\n", runs.join(" "))
    }

    fn read(text: &str) -> Runs {
        let (first, second) = text.trim().split_once('\n').unwrap();
        let words: Vec<&str> = first.split(' ').collect();
        let number = |word: &str| word.parse::<f64>().unwrap();
        let note = Note {
            others: [0, 1, 2].map(|i| number(words[i])),
            attempts: words[3].parse().unwrap(),
            disturbed: words[4] == "true",
            fit: words[5] == "true",
            steady: words[6] == "true",
        };
        Runs { speeds: second.split(' ').map(number).collect(), note }
    }
}
