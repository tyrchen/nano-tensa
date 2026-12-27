//! A whole text at once, forward and back: the shape of Qwen3-0.6B in training. One layer, 8 stacks of keys and
//! values, two questions of every place for each, 128 numbers. The commands go through the engine's own Gpu.

use nano_tensa::attention::{Place, Way, forward};
use nano_tensa::data::Rng;
use nano_tensa::gpu::{Gpu, Tensor};

pub const STACKS: usize = 8;
pub const HEADS: usize = 2;
pub const WIDTH: usize = 128;
const KERNELS: &str = concat!(
    include_str!("../../src/kernels.metal"),
    include_str!("../../src/four.metal"),
    include_str!("wide.metal")
);
const ROW: &str = include_str!("../../src/attention.metal");
const ENGINE: &str = include_str!("../../src/attention_blocks.metal");
const SHARED: &str = include_str!("many.metal");

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rung {
    /// The engine up to episode 9: two tables going forward and two more on the way back.
    Table,
    /// The same with 32 threads instead of one to every softmax.
    WideTable,
    /// The kernel for writing: a threadgroup for every question. Only forward.
    Row,
    /// Blocks of [rows, columns] scores, in the memory a threadgroup shares.
    Shared([usize; 2]),
    /// The same in registers. 16 x 64 is what the engine does.
    Registers([usize; 2]),
}

impl Rung {
    pub fn name(self) -> String {
        match self {
            Rung::Table => "table".into(),
            Rung::WideTable => "table, softmax with 32 threads".into(),
            Rung::Row => "one threadgroup per question".into(),
            Rung::Shared([rows, cols]) => format!("blocks {rows}x{cols} in threadgroup memory"),
            Rung::Registers([rows, cols]) => format!("blocks {rows}x{cols} in registers"),
        }
    }

    /// A GPU with the kernels of this rung. A planted mistake: the first text becomes the second one.
    pub fn gpu(self, spoil: Option<[&str; 2]>) -> Gpu {
        let blocks = match self {
            Rung::Shared([rows, cols]) => {
                format!("#define ROWS {rows}\n#define BLOCK {cols}\n#define WIDTH {WIDTH}\n{SHARED}")
            }
            Rung::Registers([rows, cols]) => {
                let sizes = "ROWS = 16, COLS = 64,";
                assert_eq!(ENGINE.matches(sizes).count(), 1);
                ENGINE.replace(sizes, &format!("ROWS = {rows}, COLS = {cols},"))
            }
            _ => ENGINE.into(),
        };
        let mut sources = [KERNELS.to_string(), ROW.into(), blocks];
        if let Some([right, wrong]) = spoil {
            let found = sources.iter().map(|source| source.matches(right).count()).sum::<usize>();
            assert_eq!(found, 1, "{right}");
            sources.iter_mut().for_each(|source| *source = source.replace(right, wrong));
        }
        let [kernels, row, blocks] = &sources;
        let gpu = Gpu::with_attention(kernels, include_str!("../../src/blocks.metal"), [row, blocks]);
        assert!(gpu.no_units.is_none(), "{}: {:?}", self.name(), gpu.no_units);
        gpu
    }
}

/// q, k, v and the gradient that comes back.
pub struct Text {
    pub chars: usize,
    /// About the largest number that went in.
    loud: f32,
    inputs: [Tensor; 4],
}

/// What the way back needs besides the inputs: the shares, or y and two numbers for every row.
pub struct Between {
    pub y: Tensor,
    kept: Tensor,
}

impl Text {
    pub fn random(gpu: &Gpu, chars: usize, loud: f32) -> Text {
        let mut rng = Rng(chars as u64);
        let mut random = |rows: usize, times: f32| {
            let data: Vec<f32> = (0..STACKS * rows * WIDTH).map(|_| rng.normal() * times).collect();
            gpu.tensor(&data, [STACKS, rows, WIDTH])
        };
        let inputs =
            [random(HEADS * chars, loud), random(chars, 1.0), random(chars, 1.0), random(HEADS * chars, 1.0)];
        Text { chars, loud, inputs }
    }

    /// The operations of the definition: two products going forward and four on the way back, and only the scores
    /// that may be seen.
    pub fn operations(&self, back: bool) -> usize {
        let cells = STACKS * HEADS * self.chars * (self.chars + 1) / 2;
        2 * cells * WIDTH * if back { 4 } else { 2 }
    }

    /// The bytes of the tables that lie in memory at the same time, or of what is kept instead.
    pub fn between(&self, rung: Rung) -> usize {
        let rows = STACKS * HEADS * self.chars;
        if matches!(rung, Rung::Table | Rung::WideTable) { 4 * rows * self.chars * 4 } else { rows * 3 * 4 }
    }

    fn scale(&self) -> u32 {
        (WIDTH as f32).powf(-0.5).to_bits()
    }

    fn params(&self) -> [u32; 7] {
        let chars = self.chars;
        let [a, b, c, d, e, f] = [HEADS, chars, 0, chars, chars * WIDTH, WIDTH].map(|n| n as u32);
        [a, b, c, d, e, f, self.scale()]
    }

    pub fn forward(&self, gpu: &Gpu, rung: Rung) -> Between {
        let [q, k, v, _] = &self.inputs;
        let (chars, rows) = (self.chars, STACKS * HEADS * self.chars);
        match rung {
            Rung::Table | Rung::WideTable => {
                let scores = gpu.matmul(q, false, k, true);
                let shares = gpu.empty(scores.shape);
                let params = [chars as u32, chars as u32, 0, self.scale()];
                if rung == Rung::Table {
                    gpu.run("softmax", &[&scores, &shares], &params, [rows, 1, 1]);
                } else {
                    gpu.run_groups("softmax_wide", &[&scores, &shares], &params, [rows, 1], 32, &[]);
                }
                Between { y: gpu.matmul(&shares, false, v, false), kept: shares }
            }
            Rung::Row => {
                let [y, kept] = forward(gpu, Way::Row, [q, k, v], Place { start: 0, chars });
                Between { y, kept }
            }
            Rung::Shared([high, wide]) | Rung::Registers([high, wide]) => {
                let (y, kept) = (gpu.empty(q.shape), gpu.empty([STACKS, HEADS * chars, 2]));
                let shared: &[usize] =
                    if let Rung::Shared(_) = rung { &[high * wide * 4; 2] } else { &[high * 4] };
                let grid = [chars.div_ceil(high), STACKS * HEADS];
                gpu.run_groups("attend", &[q, k, v, &y, &kept], &self.params(), grid, 32, shared);
                Between { y, kept }
            }
        }
    }

    pub fn backward(&self, gpu: &Gpu, rung: Rung, Between { y, kept }: &Between) -> [Tensor; 3] {
        let [q, k, v, dy] = &self.inputs;
        let chars = self.chars;
        match rung {
            Rung::Table | Rung::WideTable => {
                let dshares = gpu.matmul(dy, false, v, true);
                let dv = gpu.matmul(kept, true, dy, false);
                let dscores = gpu.empty(dshares.shape);
                let (tensors, rows) = ([kept, &dshares, &dscores], STACKS * HEADS * chars);
                let params = [chars as u32, chars as u32, 0, self.scale()];
                if rung == Rung::Table {
                    gpu.run("softmax_back", &tensors, &params, [rows, 1, 1]);
                } else {
                    gpu.run_groups("softmax_back_wide", &tensors, &params, [rows, 1], 32, &[]);
                }
                [gpu.matmul(&dscores, false, k, false), gpu.matmul(&dscores, true, q, false), dv]
            }
            Rung::Row => panic!("this kernel has no way back"),
            Rung::Shared([high, wide]) | Rung::Registers([high, wide]) => {
                let [dq, dk, dv] = [q, k, v].map(|x| gpu.empty(x.shape));
                let dots = gpu.empty([STACKS, HEADS * chars, 1]);
                let shared: &[usize] = if let Rung::Shared(_) = rung { &[high * wide * 4; 2] } else { &[] };
                let blocks = chars.div_ceil(high);
                let run = |name: &str, tensors: &[&Tensor], stacks: usize| {
                    gpu.run_groups(name, tensors, &self.params(), [blocks, stacks], 32, shared);
                };
                run("attend_back_q", &[q, k, v, dy, y, kept, &dq, &dots], STACKS * HEADS);
                run("attend_back_kv", &[q, k, v, dy, &dots, kept, &dk, &dv], STACKS);
                [dq, dk, dv]
            }
        }
    }

    /// The largest errors of y, dq, dk and dv against the definition in 64 bits, as shares of the largest number, or
    /// of the largest that went in where everything cancels out.
    pub fn errors(&self, gpu: &Gpu, rung: Rung) -> [f64; 4] {
        let between = self.forward(gpu, rung);
        let mut got = vec![between.y.clone()];
        if rung != Rung::Row {
            got.extend(self.backward(gpu, rung, &between));
        }
        let right = self.exact(gpu);
        let mut errors = [0.0; 4];
        for (i, (got, right)) in got.iter().zip(&right).enumerate() {
            let largest = right.iter().fold(self.loud as f64, |most, x| most.max(x.abs()));
            for (got, right) in gpu.read(got).iter().zip(right) {
                let error = (*got as f64 - right).abs() / largest;
                errors[i] = if error.is_nan() { f64::INFINITY } else { errors[i].max(error) };
            }
        }
        errors
    }

    fn exact(&self, gpu: &Gpu) -> [Vec<f64>; 4] {
        let wide = |x: &Tensor| gpu.read(x).into_iter().map(f64::from).collect::<Vec<f64>>();
        let [q, k, v, dy] = self.inputs.each_ref().map(wide);
        let [mut y, mut dq] = [0; 2].map(|_| vec![0.0; q.len()]);
        let [mut dk, mut dv] = [0; 2].map(|_| vec![0.0; k.len()]);
        let scale = (WIDTH as f64).powf(-0.5);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let add =
            |to: &mut [f64], times: f64, x: &[f64]| to.iter_mut().zip(x).for_each(|(y, x)| *y += times * x);
        for row in 0..STACKS * HEADS * self.chars {
            let mine = row * WIDTH..(row + 1) * WIDTH;
            let first = row / self.chars / HEADS * self.chars;
            let key = |j: usize| (first + j) * WIDTH..(first + j + 1) * WIDTH;
            let score = |j| dot(&q[mine.clone()], &k[key(j)]) * scale;
            let scores: Vec<f64> = (0..=row % self.chars).map(score).collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
            let shares: Vec<f64> = scores.iter().map(|s| (s - top).exp() / sum).collect();
            for (j, share) in shares.iter().enumerate() {
                add(&mut y[mine.clone()], *share, &v[key(j)]);
            }
            let middle = dot(&dy[mine.clone()], &y[mine.clone()]);
            for (j, share) in shares.iter().enumerate() {
                let pull = share * (dot(&dy[mine.clone()], &v[key(j)]) - middle) * scale;
                add(&mut dq[mine.clone()], pull, &k[key(j)]);
                add(&mut dk[key(j)], pull, &q[mine.clone()]);
                add(&mut dv[key(j)], *share, &dy[mine.clone()]);
            }
        }
        [y, dq, dk, dv]
    }
}
