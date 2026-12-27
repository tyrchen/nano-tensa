//! Which commands take the time? One kind is taken out of a recording and played by itself.

use crate::bench::{Bench, Run, Time};
use nano_tensa::gpu::Gpu;
use nano_tensa::replay::{Change, Recording, Step};
use nano_tensa::timeline::now;

/// Its short name, and its title in the film.
pub type Kind = (&'static str, &'static str);

pub struct Alone {
    pub kind: Kind,
    pub commands: usize,
    pub time: Time,
}

/// The same work `times` times, in milliseconds each.
fn time(bench: &Bench, gpu: &Gpu, label: &str, steps: Vec<Step>, times: usize) -> Time {
    let some = Recording { steps, sheet: Default::default(), bytes: 0, uploads: vec![] };
    bench.runs(label, 7, false, || {
        gpu.wait();
        gpu.timeline.start();
        let start = now();
        (0..times).for_each(|_| gpu.play(&some, &Change::default()).unwrap());
        gpu.wait();
        Run { start, end: now(), count: times, spans: gpu.timeline.stop() }
    })
}

/// Every kind of `all` alone. Barriers stay where they were, so commands of a kind still run side by side.
pub fn kinds(
    bench: &Bench,
    gpu: &Gpu,
    label: &str,
    recording: &Recording,
    all: &[Kind],
    times: usize,
    kind: impl Fn(&Step) -> &'static str,
) -> Vec<Alone> {
    gpu.piece.set(usize::MAX);
    let one = |&(name, title): &Kind| {
        // A step waits if there was a barrier anywhere since the last one of its kind.
        let (mut steps, mut waits) = (vec![], false);
        for step in &recording.steps {
            waits |= step.waits;
            if kind(step) == name {
                steps.push(Step { waits: std::mem::take(&mut waits), ..step.clone() });
            }
        }
        let commands = steps.len();
        let time = time(bench, gpu, &format!("{label} {name} alone"), steps, times);
        println!("    {name:<10} {commands:>5} 条 {:>9.3} 毫秒", time.field("gpu_ms"));
        Alone { kind: (name, title), commands, time }
    };
    let there = |(name, _): &&Kind| recording.steps.iter().any(|step| kind(step) == *name);
    let all: Vec<Alone> = all.iter().filter(there).map(one).collect();
    assert_eq!(all.iter().map(|alone| alone.commands).sum::<usize>(), recording.steps.len());
    all
}
