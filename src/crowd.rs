//! One pass for many people. Every row of the pass is a token of somebody. The weights do not care whose it is, and
//! neither do the norms and the gates: rows are rows. Only two steps have to know. A key is turned by its place in the
//! text of its own person, and attention looks only at the cache of that person.

use crate::attention::{Attention, FEW};
use crate::gpu::{Gpu, Tensor};
use crate::model::{Config, Model, Parts, angles};
use crate::product::GROUP;
use crate::replay::{Change, Line, Recording};
use crate::serve::{BLOCK, News, Piece, Scheduler, Settings};
use crate::small;
use crate::tape::{Tape, Var};
use crate::write::pick;
use std::collections::HashMap;

/// `matmul_four_rows` holds so many sums. It is the better one for a matrix with up to so many rows of its own: that is
/// too little work to keep the matrix units busy.
const FOUR_ROWS: usize = 16;
const SMALL: usize = 4096;
/// SIMD groups that share the keys of one row, as in attention.rs.
const GROUPS: usize = 16;

/// All that the engine remembers of all texts: keys and values of every layer, [stacks of keys, slots, width].
pub struct Memory {
    layers: Vec<[Tensor; 2]>,
    /// The cosines and sines of every place that a text can reach.
    turns: Tensor,
}

/// Sizes of an open model that this file needs: heads with keys of their own, and the numbers in a key.
fn keys(config: &Config) -> [usize; 2] {
    let Parts::Open { key_heads, head_width, .. } = config.parts else {
        panic!("only open models are served")
    };
    [key_heads, head_width]
}

/// What a block of the cache takes, in all layers together.
pub fn block_bytes(config: &Config) -> usize {
    let [key_heads, width] = keys(config);
    2 * 4 * config.layers * key_heads * BLOCK * width
}

impl Memory {
    pub fn new(gpu: &Gpu, config: &Config, blocks: usize) -> Memory {
        let ([key_heads, width], slots) = (keys(config), blocks * BLOCK);
        let Parts::Open { slowest, .. } = config.parts else { unreachable!() };
        let new = |_| [gpu.empty([key_heads, slots, width]), gpu.empty([key_heads, slots, width])];
        let turns = angles(gpu, 0, slots.min(config.context), width, slowest);
        Memory { layers: (0..config.layers).map(new).collect(), turns }
    }
}

/// C = A x Bᵀ. Weights in 4 bits are never opened as a whole here: with a few rows, 32 threads share a row of B, as when
/// one person writes; with more, the matrix units get B in blocks. gpu.rs knows the best for all others.
fn times(tape: &mut Tape, a: Var, b: Var) -> Var {
    let (gpu, x, w) = (tape.gpu, tape.value(a), tape.value(b));
    let ([_, rows, inner], [_, cols, _]) = (x.shape, w.shape);
    if !w.four || rows == 1 || gpu.no_units.is_some() && rows > FOUR_ROWS {
        return tape.matmul(a, b, true);
    }
    let y = gpu.empty([1, rows, cols]);
    let sizes = [rows, cols, inner, 0].map(|n| n as u32);
    if gpu.no_units.is_some() || rows <= FEW || rows <= FOUR_ROWS && cols <= SMALL {
        gpu.run("matmul_four_rows", &[&x, &w, &y], &sizes, [GROUP * cols, 1, 1]);
    } else {
        let grid = [cols.div_ceil(32), rows.div_ceil(16)];
        gpu.run_groups("matmul_four_blocks", &[&x, &w, &y], &sizes, grid, GROUP, &[4 * 32 * 32]);
    }
    let y = tape.input("matmul", &y);
    match &w.beside {
        Some(pair) => small::beside(tape, a, y, pair),
        None => y,
    }
}

/// A pass as numbers for the GPU: for every row its token, its place in its text, where the list of its person begins,
/// its slot in the cache; then the lists of blocks, and the rows after which somebody wants scores.
#[derive(Default)]
struct Rows {
    uploads: [Vec<u32>; 6],
    /// The first so many rows belong to people with a few of them. One command serves them all.
    few: usize,
    /// A long stretch has a command of its own: its first row, its length, its place, its list.
    stretches: Vec<[usize; 4]>,
}

/// The lists of blocks are filled up to a multiple of this, so that a new block does not make another shape every time.
const LISTS: usize = 64;

/// Lay the pieces of a pass one below the other, those with a few rows first.
fn rows_of(pass: &[Piece], stream: bool) -> Rows {
    let long = |piece: &Piece| stream && piece.tokens.len() > FEW * 4;
    let (order, stretches): (Vec<&Piece>, Vec<&Piece>) = pass.iter().partition(|piece| !long(piece));
    let mut rows = Rows { few: order.iter().map(|piece| piece.tokens.len()).sum(), ..Rows::default() };
    let [tokens, places, first, slots, blocks, asked] = &mut rows.uploads;
    *asked = vec![0; pass.iter().map(|piece| piece.wanted).sum()];
    for piece in order.into_iter().chain(stretches) {
        let (row, count, list) = (tokens.len(), piece.tokens.len(), blocks.len());
        if long(piece) {
            rows.stretches.push([row, count, piece.start, list]);
        }
        for i in 0..piece.wanted {
            asked[piece.scores + i] = (row + count - piece.wanted + i) as u32;
        }
        for (place, &token) in (piece.start..).zip(&piece.tokens) {
            tokens.push(token);
            places.push(place as u32);
            first.push(list as u32);
            slots.push((piece.blocks[place / BLOCK] * BLOCK + place % BLOCK) as u32);
        }
        blocks.extend(piece.blocks.iter().map(|&block| block as u32));
    }
    blocks.resize(blocks.len().next_multiple_of(LISTS), 0);
    rows
}

/// The scores after every token that somebody asked about, a row for each, in the order of the pass.
pub fn forward(gpu: &Gpu, model: &Model, memory: &Memory, pass: &[Piece]) -> Option<Tensor> {
    if pass.is_empty() {
        return None;
    }
    compute(gpu, model, memory, &rows_of(pass, streams(gpu)))
}

fn streams(gpu: &Gpu) -> bool {
    gpu.attention.get() != Attention::Table && gpu.no_units.is_none()
}

fn compute(gpu: &Gpu, model: &Model, memory: &Memory, all: &Rows) -> Option<Tensor> {
    let (heads, [key_heads, width]) = (model.config.heads, keys(&model.config));
    let (rows, few) = (all.uploads[0].len(), all.few);
    let [tokens, places, first, slots, blocks, asked] =
        all.uploads.each_ref().map(|numbers| (!numbers.is_empty()).then(|| gpu.ids(numbers)));
    let [tokens, places, first, slots, blocks] = [tokens, places, first, slots, blocks].map(Option::unwrap);

    let Parts::Open { habits, .. } = model.config.parts else { unreachable!() };
    let mut tape = Tape::new(gpu);
    let tape = &mut tape;
    tape.floor = habits.floor;
    let mut weights = model.weights.iter();
    let mut next = |tape: &mut Tape| tape.input("weight", weights.next().expect("a weight for every step"));
    let table = next(tape);
    let mut x = tape.embed(table, &tokens);
    let turns = tape.input("turns", &memory.turns);
    let turns = tape.embed(turns, &places);
    let turns = tape.value(turns);
    let norm = |tape: &mut Tape, x: Var, weight: Var| {
        let even = tape.rmsnorm(x);
        tape.multiply(even, weight)
    };

    for [keys, values] in &memory.layers {
        let weight = next(tape);
        let h = norm(tape, x, weight);
        let [q, k, v] = [(heads, true), (key_heads, true), (key_heads, false)].map(|(heads, asks)| {
            let weight = next(tape);
            let all = times(tape, h, weight);
            let mut each = tape.split_heads(all, 1, heads);
            if asks {
                if habits.key_norms {
                    let weight = next(tape);
                    each = norm(tape, each, weight);
                }
                each = tape.turn(each, &turns, habits.neighbours);
            }
            tape.value(each)
        });
        for (new, all) in [(&k, keys), (&v, values)] {
            let params = [rows, width, all.stride(), 0].map(|n| n as u32);
            gpu.run("put_slots", &[new, &slots, all], &params, [width, rows, key_heads]);
        }

        let y = gpu.empty(q.shape);
        let scale = (width as f32).powf(-0.5).to_bits();
        let (shared, stride) = (heads / key_heads, keys.stride());
        if few > 0 {
            let mut params = [shared, rows, few, stride, width, 0].map(|n| n as u32);
            params[5] = scale;
            let (tensors, threads) = ([&q, keys, values, &places, &first, &blocks, &y], GROUPS * GROUP);
            let memory = [threads * 16, GROUPS * 8];
            gpu.run_groups("attend_crowd", &tensors, &params, [heads * few, 1], threads, &memory);
        }
        for &[first, count, start, list] in &all.stretches {
            let mut params = [shared, rows, first, count, start, list, stride, width, 0].map(|n| n as u32);
            params[8] = scale;
            let grid = [count.div_ceil(16), heads];
            gpu.run_groups(
                "attend_stretch",
                &[&q, keys, values, &blocks, &y],
                &params,
                grid,
                GROUP,
                &[16 * 4],
            );
        }

        let y = tape.input("attention", &y);
        let (mixed, weight) = (tape.merge_heads(y, heads), next(tape));
        let mixed = times(tape, mixed, weight);
        x = tape.add(x, mixed);

        let weight = next(tape);
        let h = norm(tape, x, weight);
        let weight = next(tape);
        let gate = times(tape, h, weight);
        let gate = tape.silu(gate);
        let weight = next(tape);
        let up = times(tape, h, weight);
        let h = tape.multiply(up, gate);
        let weight = next(tape);
        let h = times(tape, h, weight);
        x = tape.add(x, h);
    }

    // Only somebody who has read everything needs scores, and only after the last tokens. Everybody else is spared the
    // largest product of all.
    let x = tape.embed(x, &asked?);
    let weight = next(tape);
    let x = norm(tape, x, weight);
    let scores = times(tape, x, table);
    Some(tape.value(scores))
}

/// Passes that were recorded. When everybody writes, one pass is like the other: the same commands, only the uploads are
/// new. Two passes are alike if they have as many rows, lists as long, and as many scores.
#[derive(Default)]
pub struct Passes {
    shelf: HashMap<[usize; 3], (Recording, Option<Tensor>)>,
    pub recorded: usize,
    pub played: usize,
}

/// Every recording keeps the memory of its results. More than so many are not worth it: then we begin anew.
const SHELF: usize = 64;

impl Passes {
    /// The same as `forward`. A pass with a long stretch is computed in the ordinary way: its numbers are part of the
    /// commands, and it hardly ever comes again.
    pub fn forward(&mut self, gpu: &Gpu, model: &Model, memory: &Memory, pass: &[Piece]) -> Option<Tensor> {
        let rows = rows_of(pass, streams(gpu));
        if pass.is_empty() || !rows.stretches.is_empty() || gpu.line.get() < Line::Planned {
            return forward(gpu, model, memory, pass);
        }
        let shape = [0, 4, 5].map(|i| rows.uploads[i].len());
        if let Some((recording, scores)) = self.shelf.get(&shape) {
            // The recording still holds what was uploaded when it was made: where people stood then, and what they said.
            let uploads: Vec<Tensor> =
                rows.uploads.iter().filter(|x| !x.is_empty()).map(|x| gpu.ids(x)).collect();
            let tensors: Vec<(&Tensor, &Tensor)> = recording.uploads.iter().zip(&uploads).collect();
            let change = Change { tensors: &tensors, ..Change::default() };
            gpu.play(recording, &change).unwrap_or_else(|why| panic!("{why}"));
            self.played += 1;
            return scores.clone();
        }
        if self.shelf.len() == SHELF {
            self.shelf.clear();
        }
        let (scores, recording) = gpu.record(|| compute(gpu, model, memory, &rows));
        self.recorded += 1;
        self.shelf.insert(shape, (recording, scores.clone()));
        scores
    }

    /// Memory that the results of all recordings take.
    pub fn bytes(&self) -> usize {
        self.shelf.values().map(|(recording, _)| recording.bytes).sum()
    }
}

/// Every pass has another number of rows, and results of every size stay in the pool. When it has grown by so many
/// bytes, it is emptied.
const SPARE: usize = 1 << 30;

/// The engine that answers: a model, the memory of all texts, and the scheduler.
pub struct Engine<'a> {
    pub gpu: &'a Gpu,
    pub model: &'a Model,
    pub memory: Memory,
    pub scheduler: Scheduler,
    /// Play passes from recordings; None: work out every pass anew, as in episode 15.
    pub passes: Option<Passes>,
}

impl Engine<'_> {
    pub fn new<'a>(gpu: &'a Gpu, model: &'a Model, settings: Settings, blocks: usize) -> Engine<'a> {
        let (memory, scheduler) = (Memory::new(gpu, &model.config, blocks), Scheduler::new(settings, blocks));
        Engine { gpu, model, memory, scheduler, passes: Some(Passes::default()) }
    }

    /// Bytes that are always there: the weights and the cache.
    pub fn fixed(&self) -> usize {
        let weights: usize = self.model.weights.iter().map(Tensor::bytes).sum();
        weights + self.scheduler.blocks.users.len() * block_bytes(&self.model.config)
    }

    /// One pass over the weights, and what it has brought.
    pub fn step(&mut self) -> Vec<News> {
        let pass = self.scheduler.plan();
        self.compute(&pass)
    }

    pub fn compute(&mut self, pass: &[Piece]) -> Vec<News> {
        let vocab = self.model.config.vocab;
        let scores = match &mut self.passes {
            Some(passes) => passes.forward(self.gpu, self.model, &self.memory, pass),
            None => forward(self.gpu, self.model, &self.memory, pass),
        };
        let scores = scores.map(|scores| self.gpu.read(&scores)).unwrap_or_default();
        self.gpu.wait();
        if self.gpu.memory() > self.fixed() + self.passes.as_ref().map_or(0, Passes::bytes) + SPARE {
            self.gpu.tidy();
        }
        self.scheduler.learn(pass, |row, temperature, rng| {
            pick(&scores[row * vocab..(row + 1) * vocab], temperature, rng)
        })
    }
}
