//! Is the GPU ours alone? macOS keeps, for every program, a counter of the GPU time it has used.
//! Reading all of them before and after a measurement tells how much others used in between.
//! A program that starts and ends in between is not seen.

use std::collections::HashMap;
use std::process::Command;
use std::thread::sleep;
use std::time::{Duration, Instant};

/// Others may use this share of the GPU, in percent of the time, before a measurement counts as disturbed.
pub const ALLOWED: f64 = 10.0;
/// The runs of a quiet measurement agree. If they do not, it is made again, this many times at most.
const STEADY_ATTEMPTS: usize = 3;

struct Watch<'a> {
    ours: &'a [u32],
    clock: Instant,
    before: HashMap<String, u64>,
}

/// GPU nanoseconds so far, for every program ("pid 409, WindowServer").
fn used() -> HashMap<String, u64> {
    let out = Command::new("ioreg").args(["-r", "-w0", "-c", "AGXDeviceUserClient"]).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let (mut used, mut time) = (HashMap::new(), 0);
    for line in text.lines() {
        if line.contains("\"AppUsage\"") {
            let after = line.split("\"accumulatedGPUTime\"=").skip(1);
            time = after.map(|s| s.split(['}', ',']).next().unwrap().parse::<u64>().unwrap()).sum();
        } else if let Some((_, name)) = line.split_once("\"IOUserClientCreator\" = ") {
            *used.entry(name.trim_matches('"').to_string()).or_insert(0) += time;
            time = 0;
        }
    }
    used
}

/// GPU seconds that one program has used so far.
#[allow(dead_code)] // only examples/limits_check asks for it
pub fn seconds_of(pid: u32) -> f64 {
    let of_it = |(name, time): (String, u64)| name.starts_with(&format!("pid {pid},")).then_some(time);
    used().into_iter().filter_map(of_it).sum::<u64>() as f64 / 1e9
}

/// The part of the counters that belongs to others: not to this program, nor to its helpers.
fn of_others(ours: &[u32]) -> HashMap<String, u64> {
    let mut all = used();
    all.retain(|name, _| !ours.iter().any(|pid| name.starts_with(&format!("pid {pid},"))));
    all
}

impl Watch<'_> {
    fn start(ours: &[u32]) -> Watch<'_> {
        Watch { ours, before: of_others(ours), clock: Instant::now() }
    }

    /// The share of the time since the start that others kept the GPU busy, in percent.
    fn others(&self) -> f64 {
        let wall = self.clock.elapsed().as_nanos() as f64;
        let spent = |(name, now): (String, u64)| {
            now.saturating_sub(self.before.get(&name).copied().unwrap_or(0)) as f64
        };
        of_others(self.ours).into_iter().map(spent).sum::<f64>() / wall * 100.0
    }
}

/// How a measurement was disturbed: the share of the others, in percent, just before, during and after.
#[derive(Clone)]
pub struct Note {
    pub others: [f64; 3],
    pub attempts: usize,
    pub disturbed: bool,
    /// The chip ran at its usual pace, before and after.
    #[allow(dead_code)] // only examples/limits asks
    pub fit: bool,
    #[allow(dead_code)] // only examples/limits records it
    pub steady: bool,
}

impl Note {
    /// 0 for good conditions, otherwise more the worse they were.
    pub fn badness(&self) -> f64 {
        let most = self.others.iter().copied().fold(0.0, f64::max);
        if self.disturbed || !self.fit { most + if self.fit { 0.0 } else { 100.0 } } else { 0.0 }
    }
}

pub struct Quiet {
    deadline: Instant,
    patience: Duration,
    ours: Vec<u32>,
}

impl Quiet {
    /// Wait this long for one measurement at most, and this long for all of them. `helpers` are programs
    /// that work for us; their GPU time is not a disturbance.
    pub fn new(patience: Duration, together: Duration, helpers: &[u32]) -> Quiet {
        let ours = [helpers, &[std::process::id()]].concat();
        Quiet { deadline: Instant::now() + together, patience, ours }
    }

    /// Wait until the others are quiet and do the work; if they came back in the meantime, do it again.
    /// When patience runs out, keep the attempt made under the best conditions, whatever its result, and
    /// say so in the note. `fit` tells whether the chip is in good shape; it is asked before and after the
    /// work. `steady` tells whether the runs of a result agree with each other.
    pub fn moment<T>(
        &self,
        fit: impl Fn() -> bool,
        mut work: impl FnMut() -> T,
        steady: impl Fn(&T) -> bool,
    ) -> (T, Note) {
        let deadline = self.deadline.min(Instant::now() + self.patience);
        let mut kept: Option<(T, Note)> = None;
        let mut unsteady = 0;
        for attempts in 1.. {
            let mut before = look(&self.ours);
            while before > ALLOWED && Instant::now() < deadline {
                sleep(LOOK);
                before = look(&self.ours);
            }
            let watch = Watch::start(&self.ours);
            let was_fit = fit();
            let result = work();
            let fit = fit() && was_fit;
            let during = watch.others();
            let others = [before, during, look(&self.ours)];
            let most = others.iter().copied().fold(0.0, f64::max);
            let (disturbed, steady) = (most > ALLOWED, steady(&result));
            unsteady += usize::from(!disturbed && fit && !steady);
            let good = !disturbed && fit && (steady || unsteady == STEADY_ATTEMPTS);
            let note = Note { others, attempts, disturbed, fit, steady };
            if good || kept.as_ref().is_none_or(|(_, least)| note.badness() < least.badness()) {
                kept = Some((result, note));
            }
            if good || Instant::now() > deadline {
                break;
            }
            // A hot chip slows down, and trying again at once keeps it hot.
            if !fit {
                sleep(COOL);
            }
        }
        kept.unwrap()
    }
}

/// How long we do nothing to see what the others do.
const LOOK: Duration = Duration::from_millis(250);

/// How long the chip rests when it did not run at its usual pace.
const COOL: Duration = Duration::from_secs(25);

/// The share of others while we do nothing.
fn look(ours: &[u32]) -> f64 {
    let watch = Watch::start(ours);
    sleep(LOOK);
    watch.others()
}

/// How busy the processor is with everything, in percent. Its programs share the memory with the GPU.
#[allow(dead_code)] // only examples/limits asks for it
pub fn processor() -> f64 {
    let out = Command::new("top").args(["-l", "2", "-s", "1", "-n", "0"]).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let last = text.lines().rfind(|line| line.starts_with("CPU usage")).unwrap();
    let idle = last.split(", ").find_map(|part| part.strip_suffix("% idle ").or(part.strip_suffix("% idle")));
    100.0 - idle.unwrap().trim().parse::<f64>().unwrap()
}
