//! One pass for many people. Every row of the pass is a token of somebody. The weights do not care whose it is, and
//! neither do the norms and the gates: rows are rows. Only two steps have to know. A key is turned by its place in the
//! text of its own person, and attention looks only at the cache of that person.

use crate::attention::{Attention, FEW};
use crate::gpu::{Gpu, Tensor};
use crate::model::{Config, Model, Parts, angles};
use crate::product::GROUP;
use crate::serve::{BLOCK, News, Piece, Scheduler, Settings};
use crate::tape::{Tape, Var};
use crate::write::pick;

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
    let Parts::Qwen3 { key_heads, head_width, .. } = config.parts else {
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
        let Parts::Qwen3 { slowest, .. } = config.parts else { unreachable!() };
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
    tape.input("matmul", &y)
}

/// The scores after every token that somebody asked about, a row for each, in the order of the pass.
pub fn forward(gpu: &Gpu, model: &Model, memory: &Memory, pass: &[Piece]) -> Option<Tensor> {
    if pass.is_empty() {
        return None;
    }
    let (heads, [key_heads, width]) = (model.config.heads, keys(&model.config));
    // People with a few rows come first: one command serves them all. A long stretch has a command of its own.
    let stream = gpu.attention.get() != Attention::Table && gpu.no_units.is_none();
    let long = |piece: &Piece| stream && piece.tokens.len() > FEW * 4;
    let (mut order, stretches): (Vec<&Piece>, Vec<&Piece>) = pass.iter().partition(|piece| !long(piece));
    let few: usize = order.iter().map(|piece| piece.tokens.len()).sum();
    order.extend(&stretches);

    // For every row: its token, its place in its text, where the list of its person begins, its slot in the cache.
    let [mut tokens, mut places, mut first, mut slots, mut blocks] = [const { Vec::<u32>::new() }; 5];
    let mut asked = vec![0; pass.iter().map(|piece| piece.wanted).sum()];
    let mut params = vec![];
    for piece in order {
        let (row, count, list) = (tokens.len(), piece.tokens.len(), blocks.len());
        params.push([row, count, piece.start, list]);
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
    let (rows, stretches) = (tokens.len(), params.split_off(params.len() - stretches.len()));
    let [tokens, places, first, slots, blocks] =
        [tokens, places, first, slots, blocks].map(|numbers| gpu.ids(&numbers));
    let asked = (!asked.is_empty()).then(|| gpu.ids(&asked));

    let mut tape = Tape::new(gpu);
    let tape = &mut tape;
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
                let weight = next(tape);
                each = norm(tape, each, weight);
                each = tape.rotate(each, &turns);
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
        for &[first, count, start, list] in &stretches {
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

/// Every pass has another number of rows, and results of every size stay in the pool. When it has grown by so many
/// bytes, it is emptied.
const SPARE: usize = 1 << 30;

/// The engine that answers: a model, the memory of all texts, and the scheduler.
pub struct Engine<'a> {
    pub gpu: &'a Gpu,
    pub model: &'a Model,
    pub memory: Memory,
    pub scheduler: Scheduler,
}

impl Engine<'_> {
    pub fn new<'a>(gpu: &'a Gpu, model: &'a Model, settings: Settings, blocks: usize) -> Engine<'a> {
        let (memory, scheduler) = (Memory::new(gpu, &model.config, blocks), Scheduler::new(settings, blocks));
        Engine { gpu, model, memory, scheduler }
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
        let scores = forward(self.gpu, self.model, &self.memory, pass);
        let scores = scores.map(|scores| self.gpu.read(&scores)).unwrap_or_default();
        self.gpu.wait();
        if self.gpu.memory() > self.fixed() + SPARE {
            self.gpu.tidy();
        }
        self.scheduler.learn(pass, |row, temperature, rng| {
            pick(&scores[row * vocab..(row + 1) * vocab], temperature, rng)
        })
    }
}
