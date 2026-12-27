//! Is a recording safe? This walks through it with names instead of numbers and trusts nothing that src/replay.rs has
//! worked out: it looks only at the bytes that every command reads and writes. tests/replay.rs uses it too.

use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{Config, Model};
use nano_tensa::replay::{Place, Recording};
use std::collections::HashMap;

/// A small model with random weights that are large enough. With those of Model::new a wrong angle changes the scores by
/// a millionth, and no test would see it.
pub fn loud(gpu: &Gpu, config: Config) -> Model {
    let mut model = Model::new(gpu, config, 1);
    for weight in &mut model.weights {
        let louder = |x: &f32| if weight.shape[1] == 1 { 1.0 + 10.0 * x } else { 10.0 * x };
        *weight = gpu.tensor(&gpu.read(weight).iter().map(louder).collect::<Vec<f32>>(), weight.shape);
    }
    model
}

/// Bytes from here to there in one block of memory.
#[derive(Clone, Copy, PartialEq)]
struct Range {
    block: usize,
    from: usize,
    to: usize,
}

impl Range {
    fn of(place: &Place) -> Range {
        Range { block: Tensor::id(&place.block), from: place.offset, to: place.offset + place.bytes }
    }

    fn overlaps(&self, other: &Range) -> bool {
        self.block == other.block && self.from < other.to && other.from < self.to
    }
}

/// The commands of the list in the order in which the recording has them.
pub fn order(recording: &Recording) -> Vec<usize> {
    let rounds = &recording.sheet.rounds;
    let mut order: Vec<usize> = (0..rounds.len()).collect();
    order.sort_by_key(|&i| rounds[i]);
    order
}

/// For every place of a step the number that its tensor has on the sheet.
#[allow(dead_code)] // the tests do not ask
pub fn numbers(recording: &Recording) -> Vec<Vec<usize>> {
    let one = |(step, i): (&nano_tensa::replay::Step, usize)| {
        let uses = &recording.sheet.uses[i];
        let (mut reads, mut writes) = (uses.reads.iter(), uses.writes.iter());
        let next = |&written: &bool| *if written { writes.next() } else { reads.next() }.unwrap();
        step.writes.iter().map(next).collect()
    };
    recording.steps.iter().zip(order(recording)).map(one).collect()
}

/// Everything that can go wrong, in words. Empty if the recording is safe.
pub fn complaints(recording: &Recording) -> Vec<String> {
    let sheet = &recording.sheet;
    // Whose result should a command find in a block? That of the last one before it on the list, or what was there
    // before the list began.
    let mut last = HashMap::<usize, usize>::new();
    let mut expected = vec![];
    for (i, uses) in sheet.uses.iter().enumerate() {
        let from = |blocks: &[usize]| blocks.iter().map(|x| last.get(x).copied()).collect::<Vec<_>>();
        expected.push((from(&uses.reads), from(&uses.writes)));
        last.extend(uses.writes.iter().map(|x| (*x, i)));
    }
    let mut complaints = vec![];
    // What lies in memory: a range, and the command that has written it.
    let mut memory: Vec<(Range, usize)> = vec![];
    // Ranges that were touched since the last barrier, by whom, and whether they were written.
    let mut touched: Vec<(Range, usize, bool)> = vec![];
    for (step, i) in recording.steps.iter().zip(order(recording)) {
        if step.waits {
            touched.clear();
        }
        let ranges: Vec<(Range, bool)> =
            step.places.iter().map(Range::of).zip(step.writes.iter().copied()).collect();
        for (range, writes) in &ranges {
            for (other, by, wrote) in &touched {
                if *by != i && (*writes || *wrote) && range.overlaps(other) {
                    complaints.push(format!("{} runs beside command {by} on the same memory", step.name));
                }
            }
        }
        touched.extend(ranges.iter().map(|&(range, writes)| (range, i, writes)));
        let (mut reads, mut writes) = (expected[i].0.iter(), expected[i].1.iter());
        for (range, written) in &ranges {
            let wanted = if *written { writes.next() } else { reads.next() }.unwrap();
            let there: Vec<&(Range, usize)> = memory.iter().filter(|(r, _)| r.overlaps(range)).collect();
            let right = match wanted {
                Some(by) => there.len() == 1 && there[0] == &(*range, *by),
                None => there.is_empty() || *written, // the first to write here does not care what was there
            };
            if !right {
                complaints.push(format!("{} does not find the result it needs", step.name));
            }
        }
        for (range, _) in ranges.iter().filter(|(_, writes)| *writes) {
            memory.retain(|(other, _)| !other.overlaps(range));
            memory.push((*range, i));
        }
    }
    complaints
}
