//! Milliseconds, and who worked and who waited in them. Measured in one quiet moment and kept on disk, so that starting
//! again repeats only what is missing. Which try is kept depends on the conditions alone, never on the times;
//! only a moment whose own runs differ by a fifth is thrown away.

use crate::chip::Chip;
use crate::idle::Note;
use nano_tensa::timeline::Span;
use std::cell::Cell;
use std::collections::BTreeMap;

/// See examples/limits: what `Chip::pace` says when this chip runs freely.
const USUAL_PACE: f64 = 6970.0;
const FOLDER: &str = "out/replay";

/// Some tokens or steps in a row. The clock ran from `start` to `end`.
#[derive(Clone, Default)]
pub struct Run {
    pub start: f64,
    pub end: f64,
    /// So many tokens or steps.
    pub count: usize,
    pub spans: Vec<Span>,
}

impl Run {
    pub fn ms(&self) -> f64 {
        (self.end - self.start) * 1e3 / self.count as f64
    }

    /// The GPU's own clock, from the start of the first command buffer to the end of the last, without the pauses.
    fn busy(&self) -> Vec<[f64; 2]> {
        let inside = |span: &Span| [span.start.max(self.start), span.end.min(self.end)];
        let mut buffers: Vec<[f64; 2]> =
            self.spans.iter().filter(|span| span.what == "GPU").map(inside).filter(|[a, b]| a < b).collect();
        buffers.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut busy: Vec<[f64; 2]> = vec![];
        for [start, end] in buffers {
            match busy.last_mut() {
                Some(last) if start <= last[1] => last[1] = last[1].max(end),
                _ => busy.push([start, end]),
            }
        }
        busy
    }

    /// What the CPU did, one thing at a time. If one thing was part of another, as writing the commands is part of
    /// walking through the model whenever the engine stops halfway, the inner one counts.
    fn cpu(&self) -> Vec<(&'static str, [f64; 2])> {
        let spans = || self.spans.iter().filter(|span| span.what != "GPU");
        let mut edges: Vec<f64> = spans().flat_map(|span| [span.start, span.end]).collect();
        edges.extend([self.start, self.end]);
        edges.retain(|at| (self.start..=self.end).contains(at));
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        let name = |[from, to]: [f64; 2]| {
            let there = spans().filter(|span| span.start <= from && to <= span.end);
            let inner = there.max_by(|a, b| a.start.total_cmp(&b.start).then(b.end.total_cmp(&a.end)));
            (inner.map_or("the rest", |span| span.what), [from, to])
        };
        edges.windows(2).map(|two| name([two[0], two[1]])).collect()
    }

    /// The pauses of the GPU, divided among the things the CPU did meanwhile. While the CPU did nothing but wait, the
    /// work was on its way to the GPU, or the news of its end on its way back.
    fn pauses(&self) -> BTreeMap<&'static str, f64> {
        let mut edges = vec![self.start];
        edges.extend(self.busy().iter().flatten());
        edges.push(self.end);
        let mut pauses = BTreeMap::<&str, f64>::new();
        for (what, [from, to]) in self.cpu() {
            let what = if what == "wait" { "on the way to the GPU and back" } else { what };
            for pause in edges.chunks(2) {
                let both = to.min(pause[1]) - from.max(pause[0]);
                *pauses.entry(what).or_default() += both.max(0.0);
            }
        }
        pauses
    }

    /// Per token or step: what the CPU did, what the GPU did, and what happened while the GPU stood still.
    fn json(&self) -> String {
        let each = 1e3 / self.count as f64;
        let list = |all: BTreeMap<&str, f64>| {
            let one = |(what, seconds): (&str, f64)| format!("{what:?}:{:.4}", seconds * each);
            all.into_iter().map(one).collect::<Vec<_>>().join(",")
        };
        let mut cpu = BTreeMap::<&str, f64>::new();
        for (what, [from, to]) in self.cpu() {
            *cpu.entry(what).or_default() += to - from;
        }
        let busy: f64 = self.busy().iter().map(|[start, end]| end - start).sum();
        let buffers = self.spans.iter().filter(|span| span.what == "GPU").count();
        format!(
            "\"gpu_ms\":{:.4},\"gpu_stands_still_ms\":{:.4},\"command_buffers\":{:.2},\"cpu_ms\":{{{}}},\"meanwhile_ms\":{{{}}}",
            busy * each,
            self.ms() - busy * each,
            buffers as f64 / self.count as f64,
            list(cpu),
            list(self.pauses())
        )
    }

    /// Every span, in milliseconds since the start: enough to draw the line.
    pub fn line(&self) -> String {
        let at = |time: f64| (time - self.start) * 1e3;
        let one = |span: &Span| format!("[{:?},{:.4},{:.4}]", span.what, at(span.start), at(span.end));
        self.spans.iter().map(one).collect::<Vec<_>>().join(",")
    }
}

pub struct Bench<'a> {
    chip: &'a Chip,
    block: String,
    pub provisional: Cell<bool>,
}

/// The middle one of the runs, and all that is known about them, as JSON.
pub struct Time {
    pub ms: f64,
    pub json: String,
}

impl Time {
    /// A number from the JSON.
    pub fn field(&self, name: &str) -> f64 {
        let (_, after) = self.json.split_once(&format!("\"{name}\":")).unwrap();
        after.split([',', '}']).next().unwrap().parse().unwrap()
    }
}

impl Bench<'_> {
    pub fn new<'a>(chip: &'a Chip, block: &str) -> Bench<'a> {
        std::fs::create_dir_all(FOLDER).unwrap();
        Bench { chip, block: block.to_string(), provisional: false.into() }
    }

    /// Do the work `runs` times. With `drawn` every span of the middle run is written down.
    pub fn runs(&self, name: &str, runs: usize, drawn: bool, mut once: impl FnMut() -> Run) -> Time {
        let path = format!("{FOLDER}/{}.{}.txt", self.block, name.replace([' ', '/', ',', ':'], "_"));
        if let Some((ms, json)) =
            std::fs::read_to_string(&path).ok().as_deref().and_then(|text| text.split_once('\n'))
        {
            return Time { ms: ms.parse().unwrap(), json: json.to_string() };
        }
        let fit = || self.chip.pace() > 0.95 * USUAL_PACE;
        let work = || {
            let mut all: Vec<Run> = (0..runs).map(|_| once()).collect();
            all.sort_by(|a, b| a.ms().total_cmp(&b.ms()));
            all
        };
        let steady = |all: &Vec<Run>| all[runs / 2].ms() < 1.03 * all[0].ms();
        let (all, note) = self.chip.quiet.moment(fit, work, steady);
        // Half of the runs in this moment and half in another: somebody else came or went between two of them.
        let torn = all[runs / 2].ms() > 1.2 * all[0].ms();
        let good = note.badness() == 0.0 && !torn;
        let Note { others: [before, during, after], attempts, fit, steady, .. } = note;
        self.provisional.set(self.provisional.get() || !good);
        if !good {
            println!(
                "  not a good moment for {name}: others {before:.1} {during:.1} {after:.1} %, full pace {fit}"
            );
        }
        let list: Vec<String> = all.iter().map(|run| format!("{:.5}", run.ms())).collect();
        let middle = &all[runs / 2];
        let (ms, list) = (middle.ms(), list.join(","));
        let line = if drawn { format!(",\n  \"line\":[{}]", middle.line()) } else { String::new() };
        let json = format!(
            "\"ms\":{ms:.5},{},\"runs_ms\":[{list}],\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{attempts},\"full_pace\":{fit},\"steady\":{steady},\"provisional\":{}{line}",
            middle.json(),
            !good
        );
        if good {
            std::fs::write(path, format!("{ms}\n{json}")).unwrap();
        }
        Time { ms, json }
    }
}
