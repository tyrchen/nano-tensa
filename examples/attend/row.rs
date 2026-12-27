//! One new token against the cache: the shape of Qwen3-0.6B while it writes. 8 stacks of keys and values, two
//! questions for each, 128 numbers, 28 layers with a cache of their own.

use crate::chip::{Chip, Kernel, Memory, numbers, numbers_mut};
use crate::send::{Command, Lab, send};
use nano_tensa::data::Rng;

pub const STACKS: usize = 8;
pub const ROWS: usize = 2 * STACKS;
pub const WIDTH: usize = 128;
pub const LAYERS: usize = 28;
const SOURCE: &str = include_str!("row.metal");
const TABLE: &str = include_str!("../../src/kernels.metal");
const ENGINE: &str =
    concat!("#include <metal_stdlib>\nusing namespace metal;\n", include_str!("../../src/attention.metal"));

/// How a number of the cache is stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Real {
    Fp32,
    Fp16,
    Bf16,
}

impl Real {
    pub fn bytes(self) -> usize {
        if self == Real::Fp32 { 4 } else { 2 }
    }
}

/// The rungs after the first two, and everything that can be changed about them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Many {
    /// SIMD groups in a threadgroup, and threadgroups that share a question.
    pub groups: usize,
    pub teams: usize,
    /// Two questions that ask the same keys go together.
    pub together: bool,
    pub at_once: usize,
    /// All heads of a position lie side by side, instead of all positions of a head.
    pub side_by_side: bool,
    pub real: Real,
    pub only_fetch: bool,
    /// The same first 32 positions again and again: nothing has to come from memory.
    pub at_hand: bool,
}

pub const PLAIN: Many = Many {
    groups: 1,
    teams: 1,
    together: false,
    at_once: 1,
    side_by_side: false,
    real: Real::Fp32,
    only_fetch: false,
    at_hand: false,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rung {
    /// The engine up to episode 9: compare, softmax, mix.
    Table,
    OneThread,
    Many(Many),
    /// `attend_row` of src/attention.metal, what the engine sends now.
    Engine,
}

impl Rung {
    pub fn many(self) -> Many {
        if let Rung::Many(many) = self { many } else { PLAIN }
    }

    pub fn name(self) -> String {
        match self {
            Rung::Table => "table".into(),
            Rung::OneThread => "one thread".into(),
            Rung::Engine => "the engine".into(),
            Rung::Many(m) => format!(
                "{} groups x {} teams, {} at once{}{}{}{}{}",
                m.groups,
                m.teams,
                m.at_once,
                if m.together { ", two questions together" } else { "" },
                if m.side_by_side { ", heads side by side" } else { "" },
                if m.real == Real::Fp32 { String::new() } else { format!(", {:?}", m.real) },
                if m.only_fetch { ", only fetch" } else { "" },
                if m.at_hand { ", always at hand" } else { "" }
            ),
        }
    }
}

/// The questions, and a cache for every layer.
pub struct Cache {
    pub seen: usize,
    q: Memory,
    layers: Vec<[Memory; 2]>,
    /// The first layer with all its digits, position after position of one stack after the other.
    exact: [Vec<f32>; 3],
    scratch: [Memory; 4],
    pub y: Memory,
    side_by_side: bool,
    real: Real,
}

const GUARD: usize = 64;
const UNTOUCHED: f32 = -12345.0;

impl Cache {
    pub fn new(chip: &Chip, seen: usize, layers: usize, how: Many, loud: f32) -> Cache {
        let mut rng = Rng(seen as u64);
        let mut random = |count: usize| -> Vec<f32> { (0..count).map(|_| rng.normal()).collect() };
        let q: Vec<f32> = random(ROWS * WIDTH).iter().map(|x| x * loud).collect();
        let round = |x: &f32| match how.real {
            Real::Fp32 => *x,
            Real::Bf16 => f32::from_bits(x.to_bits() & 0xFFFF_0000),
            Real::Fp16 => from_half(to_half(*x)),
        };
        let one = [0, 1].map(|_| random(STACKS * seen * WIDTH).iter().map(round).collect::<Vec<f32>>());
        let lay = |x: &Vec<f32>| {
            let mut memory = chip.memory(x.len() * how.real.bytes());
            for (i, &x) in x.iter().enumerate() {
                let (stack, place, d) = (i / WIDTH / seen, i / WIDTH % seen, i % WIDTH);
                let at = if how.side_by_side { (place * STACKS + stack) * WIDTH + d } else { i };
                match how.real {
                    Real::Fp32 => numbers_mut::<f32>(&mut memory)[at] = x,
                    Real::Bf16 => numbers_mut::<u16>(&mut memory)[at] = (x.to_bits() >> 16) as u16,
                    Real::Fp16 => numbers_mut::<u16>(&mut memory)[at] = to_half(x),
                }
            }
            memory
        };
        // Every layer holds the same numbers in memory of its own.
        let layers = (0..layers).map(|_| [lay(&one[0]), lay(&one[1])]).collect();
        let mut asked = chip.memory(q.len() * 4);
        numbers_mut::<f32>(&mut asked).copy_from_slice(&q);
        let mut y = chip.memory((ROWS * WIDTH + GUARD) * 4);
        numbers_mut::<f32>(&mut y).fill(UNTOUCHED);
        let table = ROWS * seen * 4;
        let parts = ROWS * 64 * WIDTH * 4;
        let scratch = [table, table, parts, ROWS * 64 * 8].map(|bytes| chip.memory(bytes));
        let [k, v] = one;
        Cache {
            seen,
            q: asked,
            layers,
            exact: [q, k, v],
            scratch,
            y,
            side_by_side: how.side_by_side,
            real: how.real,
        }
    }

    /// The bytes of all keys and values.
    pub fn bytes(&self) -> usize {
        self.layers.len() * 2 * STACKS * self.seen * WIDTH * self.real.bytes()
    }

    pub fn multiplications(&self) -> usize {
        self.layers.len() * 2 * ROWS * self.seen * WIDTH
    }

    /// Every layer once, each command waiting for the one before, `times` over. GPU seconds.
    pub fn run(&self, lab: &Lab, rung: Rung, times: usize) -> f64 {
        let scale = (WIDTH as f32).powf(-0.5);
        let how = rung.many();
        assert!(how.side_by_side == self.side_by_side && how.real == self.real);
        let seen = self.seen;
        let settings = [
            ("REAL", ["float", "half", "bfloat"][how.real as usize].to_string()),
            ("HEADS", (1 + how.together as usize).to_string()),
            ("AT_ONCE", how.at_once.to_string()),
            ("FETCH", (how.only_fetch as u32).to_string()),
            ("NEAR", (how.at_hand as u32).to_string()),
        ];
        let kernel = |name: &str| -> Kernel { lab.kernel(SOURCE, name, &settings) };
        let [next, stack] = if how.side_by_side { [STACKS * WIDTH, WIDTH] } else { [WIDTH, seen * WIDTH] };
        let params = [seen, next, stack, how.teams].map(|n| n as u32);
        let params = [&params[..], &[scale.to_bits()]].concat();
        let [scores, shares, parts, walks] = &self.scratch;
        let mut commands = vec![];
        for [k, v] in &self.layers {
            match rung {
                Rung::Table => {
                    let product = |inner: usize, cols: usize, steps: [usize; 2]| {
                        let sizes = [2, cols, inner, inner, 1, 2 * inner, steps[0], steps[1], inner * cols];
                        sizes.map(|n| n as u32).to_vec()
                    };
                    commands.push(Command {
                        kernel: lab.kernel(TABLE, "matmul", &[]),
                        memory: vec![&self.q, k, scores],
                        params: product(WIDTH, seen, [1, WIDTH]),
                        grid: [seen, 2, STACKS],
                        group: [32, 32, 1],
                        shared: [0; 2],
                    });
                    commands.push(Command {
                        kernel: lab.kernel(TABLE, "softmax", &[]),
                        memory: vec![scores, shares],
                        params: vec![1, seen as u32, seen as u32 - 1, scale.to_bits()],
                        grid: [ROWS, 1, 1],
                        group: [32, 1, 1],
                        shared: [0; 2],
                    });
                    commands.push(Command {
                        kernel: lab.kernel(TABLE, "matmul", &[]),
                        memory: vec![shares, v, &self.y],
                        params: product(seen, WIDTH, [WIDTH, 1]),
                        grid: [WIDTH, 2, STACKS],
                        group: [32, 32, 1],
                        shared: [0; 2],
                    });
                }
                Rung::OneThread => commands.push(Command {
                    kernel: kernel("one_thread"),
                    memory: vec![&self.q, k, v, &self.y],
                    params: params.clone(),
                    grid: [ROWS, 1, 1],
                    group: [32, 1, 1],
                    shared: [0; 2],
                }),
                Rung::Engine => commands.push(Command {
                    kernel: lab.kernel(ENGINE, "attend_row", &[]),
                    memory: vec![&self.q, k, v, &self.y, walks],
                    params: [&[2, 1, seen as u32 - 1][..], &[seen, seen * WIDTH, WIDTH].map(|n| n as u32)]
                        .concat()
                        .into_iter()
                        .chain([scale.to_bits()])
                        .collect(),
                    grid: [ROWS * 512, 1, 1],
                    group: [512, 1, 1],
                    shared: [512 * 16, 16 * 8],
                }),
                Rung::Many(how) => {
                    let (heads, threads) = (1 + how.together as usize, 32 * how.groups);
                    commands.push(Command {
                        kernel: kernel("many_threads"),
                        memory: vec![&self.q, k, v, if how.teams > 1 { parts } else { &self.y }, walks],
                        params: params.clone(),
                        grid: [ROWS / heads * how.teams * threads, 1, 1],
                        group: [threads, 1, 1],
                        shared: [heads * threads * 16, (heads * how.groups * 8).next_multiple_of(16)],
                    });
                    if how.teams > 1 {
                        commands.push(Command {
                            kernel: kernel("join"),
                            memory: vec![parts, walks, &self.y],
                            params: vec![how.teams as u32],
                            grid: [32 * ROWS, 1, 1],
                            group: [32, 1, 1],
                            shared: [0; 2],
                        });
                    }
                }
            }
        }
        let all: Vec<&Command> = (0..times).flat_map(|_| &commands).collect();
        send(&lab.queue, &all)
    }

    /// Against the definition in 64 bits. The error is a share of what was added up, sign aside.
    pub fn error(&self) -> f64 {
        let [q, k, v] = &self.exact;
        let y = numbers::<f32>(&self.y);
        if y[ROWS * WIDTH..].iter().any(|&x| x != UNTOUCHED) {
            return f64::INFINITY; // written beyond the end
        }
        let mut worst = 0.0f64;
        for row in 0..ROWS {
            let near = |x: &[f32], j: usize| -> Vec<f64> {
                x[(row / 2 * self.seen + j) * WIDTH..][..WIDTH].iter().map(|&x| x as f64).collect()
            };
            let q: Vec<f64> = q[row * WIDTH..][..WIDTH].iter().map(|&x| x as f64).collect();
            let score = |j| q.iter().zip(near(k, j)).map(|(q, k)| q * k).sum::<f64>() / (WIDTH as f64).sqrt();
            let scores: Vec<f64> = (0..self.seen).map(score).collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
            let (mut right, mut size) = (vec![0.0; WIDTH], vec![0.0; WIDTH]);
            for (j, score) in scores.iter().enumerate() {
                for (d, v) in near(v, j).into_iter().enumerate() {
                    right[d] += (score - top).exp() / sum * v;
                    size[d] += (score - top).exp() / sum * v.abs();
                }
            }
            for d in 0..WIDTH {
                let error = (y[row * WIDTH + d] as f64 - right[d]).abs() / size[d];
                worst = if error.is_nan() { f64::INFINITY } else { worst.max(error) };
            }
        }
        worst
    }
}

/// A number in 16 bits with 5 for the size, cut off, not rounded; only for numbers of ordinary size.
fn to_half(x: f32) -> u16 {
    let bits = x.to_bits();
    let (sign, size) = ((bits >> 16 & 0x8000) as u16, (bits >> 23 & 255) as i32 - 127 + 15);
    assert!(size < 31, "{x} is too large");
    if size <= 0 { sign } else { sign | (size as u16) << 10 | (bits >> 13 & 0x3FF) as u16 }
}

fn from_half(x: u16) -> f32 {
    let (sign, size) = ((x as u32 & 0x8000) << 16, x as u32 >> 10 & 31);
    if size == 0 {
        f32::from_bits(sign)
    } else {
        f32::from_bits(sign | (size + 112) << 23 | (x as u32 & 0x3FF) << 13)
    }
}
