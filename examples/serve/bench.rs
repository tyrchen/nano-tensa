//! Numbers that were measured together in one quiet moment, and are kept on disk until a better moment comes. Which try
//! is kept depends on the conditions alone, never on the numbers.

use crate::chip::Chip;
use crate::idle::Note;
use std::cell::Cell;

/// See examples/limits: what `Chip::pace` says when this chip runs freely.
const USUAL_PACE: f64 = 6970.0;
const FOLDER: &str = "out/serve";

pub struct Bench<'a> {
    pub chip: &'a Chip,
    /// The first word of every name: 4 bits and FP32 are not mixed up.
    pub weights: &'static str,
    /// Only to see that everything runs: little work, no waiting, and nothing is kept.
    pub trial: bool,
    pub provisional: Cell<bool>,
}

impl Bench<'_> {
    /// `once` does the work and returns a number for every name. The first number is what counts: the run in the middle
    /// is the one whose first number is the middle one. Returns its numbers, and everything as JSON.
    pub fn measure(
        &self,
        name: &str,
        [warm_up, runs]: [usize; 2],
        names: &[&str],
        mut once: impl FnMut() -> Vec<f64>,
    ) -> (Vec<f64>, String) {
        let path = format!("{FOLDER}/{}.{name}.txt", self.weights.replace(' ', ""));
        if let Some((numbers, json)) =
            std::fs::read_to_string(&path).ok().as_deref().and_then(|text| text.split_once('\n'))
        {
            return (numbers.split(' ').map(|x| x.parse().unwrap()).collect(), json.to_string());
        }
        let [warm_up, runs] = if self.trial { [0, 1] } else { [warm_up, runs] };
        let fit = || self.chip.pace() > 0.95 * USUAL_PACE;
        let work = || {
            let mut all: Vec<Vec<f64>> = (0..warm_up + runs).map(|_| once()).skip(warm_up).collect();
            all.sort_by(|a, b| a[0].total_cmp(&b[0]));
            all
        };
        let steady = |all: &Vec<Vec<f64>>| all[runs / 2][0] < 1.03 * all[0][0];
        let (all, note) = self.chip.quiet.moment(fit, work, steady);
        // Half of the runs in this moment and half in another: somebody else came or went between two of them.
        let torn = all[runs / 2][0] > 1.2 * all[0][0];
        let good = note.badness() == 0.0 && !torn && !self.trial;
        let Note { others: [before, during, after], attempts, fit, steady, .. } = note;
        self.provisional.set(self.provisional.get() || !good);
        if !good && !self.trial {
            println!(
                "  not a good moment for {name}: others {before:.1} {during:.1} {after:.1} %, full pace {fit}"
            );
        }
        let middle = all[runs / 2].clone();
        let list: Vec<String> =
            names.iter().zip(&middle).map(|(name, x)| format!("\"{name}\":{x:.4}")).collect();
        let first: Vec<String> = all.iter().map(|numbers| format!("{:.4}", numbers[0])).collect();
        let json = format!(
            "{},\"runs\":[{}],\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{attempts},\"full_pace\":{fit},\"steady\":{steady},\"provisional\":{}",
            list.join(","),
            first.join(","),
            !good
        );
        if good {
            let numbers: Vec<String> = middle.iter().map(f64::to_string).collect();
            std::fs::create_dir_all(FOLDER).unwrap();
            std::fs::write(path, format!("{}\n{json}", numbers.join(" "))).unwrap();
        }
        (middle, json)
    }
}
