//! The executor: a list of commands becomes a recording, and a recording can be played again and again.
//!
//! Until episode 11 the GPU ran one command after the other, and for every token the CPU built the whole list anew.
//! Now `arrange` reads the list once: `rounds` finds out which commands need not wait for each other, `lives` from when
//! to when a result is needed, and `share` gives one place to results that never meet. What comes out is a recording.
//! For the next token only a few numbers and tensors are different: `follow` finds the numbers, `Recording::fits` says
//! when the recording is of no use any more. gpu.rs plays it.

use crate::gpu::{Command, Kernel, Tensor};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

/// How commands reach the GPU. All but the last way are kept to check it and to compare with it.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub enum Line {
    /// One after the other, and the CPU stops before it hands over new numbers: the first eleven episodes.
    Stops,
    /// Hand over the first commands while the CPU still writes the others, and never stop for new numbers.
    Early,
    /// Commands that do not need each other run side by side. A barrier holds back those that do.
    SideBySide,
    /// Sort the whole list into rounds, and plan where in memory every result lies.
    Planned,
}

/// The blocks of memory that a command reads and those that it writes, by number.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Uses {
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
}

/// Which of its tensors does a kernel write? Nearly always the last one.
fn is_written(kernel: &str, tensor: usize, count: usize) -> bool {
    match kernel {
        "adamw" => tensor != 1,
        "cross_entropy" | "cross_entropy_row" => tensor + 2 >= count,
        "attend" | "attend_row" | "attend_back_q" | "attend_back_kv" => tensor + 2 >= count,
        // mixed.rs: the gradient and the length of all are read, the weight, its averages and its copy written.
        name if name.starts_with("adam_") => tensor >= 2,
        // Each writes its own places in one row, so among themselves they only read. Whoever adds the row up counts
        // as writing all of it: it waits for every one of them.
        "squares" => false,
        "total" => true,
        _ => tensor + 1 == count,
    }
}

// ---------- 1: barriers ----------

/// The memory that was touched since the last barrier.
#[derive(Debug, Default)]
pub struct Touched {
    pub read: HashSet<usize>,
    pub written: HashSet<usize>,
}

impl Touched {
    /// Does this command need a barrier in front of it?
    pub fn holds_back(&self, next: &Uses) -> bool {
        // It reads what somebody is still writing, or it writes what somebody is still reading or writing.
        // Two that only read never disturb each other.
        next.reads.iter().any(|x| self.written.contains(x))
            || next.writes.iter().any(|x| self.written.contains(x) || self.read.contains(x))
    }

    /// Note a command. Returns whether it has to wait: after a barrier the memory counts as untouched.
    pub fn add(&mut self, next: &Uses) -> bool {
        let waits = self.holds_back(next);
        if waits {
            *self = Touched::default();
        }
        self.read.extend(&next.reads);
        self.written.extend(&next.writes);
        waits
    }
}

// ---------- 2: rounds ----------

/// The earliest round for every command: all commands of a round run side by side, then comes a barrier.
pub fn rounds(list: &[Uses]) -> Vec<usize> {
    // For every block: the first round after its last write, and the first one after any use.
    let (mut after_write, mut after_use) = (HashMap::<usize, usize>::new(), HashMap::<usize, usize>::new());
    let mut rounds = vec![];
    for uses in list {
        let first = |after: &HashMap<usize, usize>, x: &usize| after.get(x).copied().unwrap_or(0);
        // Whoever reads waits for the last write; whoever writes waits for everybody.
        let reads = uses.reads.iter().map(|x| first(&after_write, x));
        let writes = uses.writes.iter().map(|x| first(&after_use, x));
        let round = reads.chain(writes).max().unwrap_or(0);
        for x in uses.reads.iter().chain(&uses.writes) {
            let after = after_use.entry(*x).or_default();
            *after = (*after).max(round + 1);
        }
        after_write.extend(uses.writes.iter().map(|x| (*x, round + 1)));
        rounds.push(round);
    }
    rounds
}

/// A command that waits for nobody, such as opening 4-bit weights, would run in the very first round, and its result
/// would lie in memory until its turn comes. Let it run just before the first one who reads it.
fn late(list: &[Uses], inner: &[bool], mut rounds: Vec<usize>) -> Vec<usize> {
    let mut writers = vec![0; inner.len()];
    let mut read = vec![usize::MAX; inner.len()]; // the first round in which somebody reads a block
    for (uses, &round) in list.iter().zip(&rounds) {
        uses.writes.iter().for_each(|&x| writers[x] += 1);
        uses.reads.iter().for_each(|&x| read[x] = read[x].min(round));
    }
    for (uses, round) in list.iter().zip(&mut rounds) {
        let free = uses.reads.iter().all(|&x| writers[x] == 0);
        let ours = uses.writes.iter().all(|&x| inner[x] && writers[x] == 1);
        let first = uses.writes.iter().map(|&x| read[x]).min().unwrap_or(usize::MAX);
        if free && ours && first < usize::MAX {
            *round = first - 1;
        }
    }
    rounds
}

// ---------- 3: from when to when is a result needed? ----------

/// A result needs this many bytes from its first round to its last one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Life {
    pub bytes: usize,
    pub first: usize,
    pub last: usize,
}

impl Life {
    /// Is there a round in which both are needed?
    pub fn meets(&self, other: &Life) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

/// The life of every block, given its size and the round of every command.
pub fn lives(list: &[Uses], rounds: &[usize], bytes: &[usize]) -> Vec<Life> {
    let mut lives: Vec<Life> =
        bytes.iter().map(|&bytes| Life { bytes, first: usize::MAX, last: 0 }).collect();
    for (uses, &round) in list.iter().zip(rounds) {
        for &block in uses.reads.iter().chain(&uses.writes) {
            let life = &mut lives[block];
            (life.first, life.last) = (life.first.min(round), life.last.max(round));
        }
    }
    lives
}

// ---------- 4: one place for results that never meet ----------

/// Metal wants a tensor to begin at a multiple of 16 bytes; a few more do no harm.
const STEP: usize = 256;

/// A place for every life, in bytes from the start of one large block, and the size of that block. The largest come
/// first, and each takes the lowest gap that is wide enough for as long as it lives.
pub fn share(lives: &[Life]) -> (Vec<usize>, usize) {
    let size = |i: usize| lives[i].bytes.next_multiple_of(STEP);
    let mut order: Vec<usize> = (0..lives.len()).collect();
    order.sort_by_key(|&i| Reverse(size(i)));
    let (mut places, mut whole) = (vec![0; lives.len()], 0);
    let mut taken: Vec<(usize, usize)> = vec![]; // where a life lies, and which one it is; from low to high
    for i in order {
        let mut place = 0;
        for &(start, other) in taken.iter().filter(|(_, other)| lives[i].meets(&lives[*other])) {
            if place + size(i) <= start {
                break; // it fits in front of this one
            }
            place = place.max(start + size(other));
        }
        places[i] = place;
        whole = whole.max(place + size(i));
        taken.insert(taken.partition_point(|&(start, _)| start <= place), (place, i));
    }
    (places, whole)
}

// ---------- the recording ----------

/// A command whose kernel is made. `written`: a kernel from fuse.rs writes so many of its tensors, the last ones.
pub struct Ready {
    pub kernel: Kernel,
    pub command: Command,
    pub written: Option<usize>,
}

impl Ready {
    pub fn writes(&self) -> Vec<bool> {
        let count = self.command.tensors.len();
        let is_written = |i| match self.written {
            Some(last) => i + last >= count,
            None => is_written(&self.command.kernel, i, count),
        };
        (0..count).map(is_written).collect()
    }

    /// The same as numbers, if `number` gives every tensor one.
    pub fn uses(&self, mut number: impl FnMut(&Tensor) -> usize) -> Uses {
        let mut uses = Uses::default();
        for (tensor, writes) in self.command.tensors.iter().zip(self.writes()) {
            if writes { &mut uses.writes } else { &mut uses.reads }.push(number(tensor));
        }
        uses
    }
}

/// Where a tensor lies: in this block of memory, so many bytes from its start.
#[derive(Clone)]
pub struct Place {
    pub block: Tensor,
    pub offset: usize,
    pub bytes: usize,
}

/// One command of a recording.
#[derive(Clone)]
pub struct Step {
    pub name: String,
    pub kernel: Kernel,
    pub places: Vec<Place>,
    /// Which of the places are written.
    pub writes: Vec<bool>,
    pub numbers: Vec<u32>,
    pub grid: [usize; 3],
    pub group: [usize; 3],
    pub shared: Vec<usize>,
    /// A barrier comes first.
    pub waits: bool,
    /// Which of the numbers grow by one with every token.
    pub follows: Vec<usize>,
}

/// What the plan was made from, in the order of the list. Only the examples look at it.
#[derive(Clone, Default)]
pub struct Sheet {
    pub uses: Vec<Uses>,
    pub bytes: Vec<usize>,
    /// Blocks that nobody outside the list will ask for. Only these get a place in the shared block.
    pub inner: Vec<bool>,
    pub rounds: Vec<usize>,
}

pub struct Recording {
    pub steps: Vec<Step>,
    pub sheet: Sheet,
    /// The size of the block that the results in between share.
    pub bytes: usize,
    /// The tensors that the CPU filled while the list was made.
    pub uploads: Vec<Tensor>,
}

/// What is different this time.
#[derive(Clone, Copy, Default)]
pub struct Change<'a> {
    /// So many tokens after the recording was made.
    pub later: usize,
    /// Take the second tensor wherever the recording has the first one.
    pub tensors: &'a [(&'a Tensor, &'a Tensor)],
    /// All kernels of this name get these numbers.
    pub numbers: Option<(&'a str, &'a [u32])>,
}

/// Turn a list into a recording. `memory` gives a block of so many bytes.
pub fn arrange(list: Vec<Ready>, memory: impl FnOnce(usize) -> Tensor) -> Recording {
    // Give every block of memory a number.
    let (mut numbers, mut tensors, mut hands) = (HashMap::new(), Vec::<Tensor>::new(), vec![]);
    let mut number = |tensor: &Tensor| {
        let n = *numbers.entry(tensor.id()).or_insert(tensors.len());
        if n == tensors.len() {
            tensors.push(tensor.clone());
            hands.push(1); // ours, just now
        }
        hands[n] += 1;
        n
    };
    let uses: Vec<Uses> = list.iter().map(|ready| ready.uses(&mut number)).collect();
    // If nobody but this list holds a result, nobody will ask for it later.
    let inner: Vec<bool> = tensors
        .iter()
        .zip(&hands)
        .map(|(tensor, &hands)| tensor.is_new() && tensor.holders() == hands)
        .collect();
    let bytes: Vec<usize> = tensors.iter().map(Tensor::bytes).collect();
    let rounds = late(&uses, &inner, rounds(&uses));

    let lives = lives(&uses, &rounds, &bytes);
    let wanted: Vec<usize> = (0..tensors.len()).filter(|&n| inner[n]).collect();
    let (places, whole) = share(&wanted.iter().map(|&n| lives[n]).collect::<Vec<Life>>());
    let mut place: Vec<Place> =
        tensors.iter().map(|t| Place { block: t.clone(), offset: 0, bytes: t.bytes() }).collect();
    if whole > 0 {
        let block = memory(whole);
        for (&n, offset) in wanted.iter().zip(places) {
            place[n] = Place { block: block.clone(), offset, bytes: bytes[n] };
        }
    }

    let mut order: Vec<(usize, Ready)> = rounds.iter().copied().zip(list).collect();
    order.sort_by_key(|(round, _)| *round); // the order inside a round stays
    let mut before = 0;
    let step = |(round, ready): (usize, Ready)| {
        let waits = round != std::mem::replace(&mut before, round);
        let places = ready.command.tensors.iter().map(|t| place[numbers[&t.id()]].clone()).collect();
        let writes = ready.writes();
        let Command { kernel: name, params: numbers, grid, group, shared, .. } = ready.command;
        Step {
            name,
            kernel: ready.kernel,
            places,
            writes,
            numbers,
            grid,
            group,
            shared,
            waits,
            follows: vec![],
        }
    };
    let steps = order.into_iter().map(step).collect();
    let sheet = Sheet { uses, bytes, inner, rounds };
    Recording { steps, sheet, bytes: whole, uploads: vec![] }
}

// ---------- 5: play it again ----------

impl Step {
    /// The same work, whatever the numbers and wherever the memory.
    fn is_like(&self, other: &Step) -> bool {
        let sizes = |step: &Step| step.places.iter().map(|place| place.bytes).collect::<Vec<usize>>();
        self.name == other.name
            && (self.grid, self.group, &self.shared) == (other.grid, other.group, &other.shared)
            && sizes(self) == sizes(other)
    }
}

/// Lay the numbers of a command beside those of the same command one token earlier. Which have grown by one? If one
/// has changed in any other way, the two did not do the same work.
pub fn follow(old: &[u32], new: &[u32]) -> Option<Vec<usize>> {
    let mut follows = vec![];
    for (i, (old, new)) in old.iter().zip(new).enumerate() {
        match new.wrapping_sub(*old) {
            0 => {}
            1 => follows.push(i),
            _ => return None,
        }
    }
    (old.len() == new.len()).then_some(follows)
}

impl Recording {
    /// Compare with the recording of the token before. False if this one cannot be played for other tokens.
    pub fn learn(&mut self, before: &Recording) -> bool {
        let pairs = || before.steps.iter().zip(&self.steps);
        if before.steps.len() != self.steps.len() || !pairs().all(|(old, new)| old.is_like(new)) {
            return false;
        }
        let follows: Option<Vec<_>> = pairs().map(|(old, new)| follow(&old.numbers, &new.numbers)).collect();
        let Some(follows) = follows else { return false };
        self.steps.iter_mut().zip(follows).for_each(|(step, follows)| step.follows = follows);
        true
    }

    /// So many more tokens find room in the cache: `put_rows` knows how long it is, and where its row goes.
    pub fn room(&self) -> usize {
        let room = |step: &Step| {
            let [_, stride, first, cols] = step.numbers[..] else { panic!("put_rows has four numbers") };
            stride as usize / cols as usize - first as usize - step.grid[1]
        };
        self.steps.iter().filter(|step| step.name == "put_rows").map(room).min().unwrap_or(usize::MAX)
    }

    /// Can it be played with this change? If not, why.
    pub fn fits(&self, change: &Change) -> Result<(), String> {
        let uses = |tensor| self.steps.iter().flat_map(|step| &step.places).any(|p| p.block.is(tensor));
        if !change.tensors.iter().all(|(old, _)| uses(old)) {
            return Err("the recording does not use this tensor".into());
        }
        for (old, new) in change.tensors {
            if old.shape != new.shape || old.bytes() != new.bytes() {
                return Err(format!("recorded for {:?}, not for {:?}", old.shape, new.shape));
            }
        }
        if change.later > self.room() {
            return Err(format!("the cache has room for {} more, not for {}", self.room(), change.later));
        }
        Ok(())
    }
}

impl Step {
    /// The numbers of this command this time.
    pub fn numbers(&self, change: &Change) -> Vec<u32> {
        match change.numbers {
            Some((name, new)) if name == self.name => return new.to_vec(),
            _ => {}
        }
        let mut numbers = self.numbers.clone();
        self.follows.iter().for_each(|&i| numbers[i] += change.later as u32);
        numbers
    }
}
