//! Matrices of 4-bit weights in memory, one row times them, and the same on paper.

use crate::Limits;
use crate::chip::{Chip, Kernel, Memory, numbers, numbers_mut};
use crate::measure::Clock;
use crate::run::{Lab, Send, send};
use nano_tensa::data::Rng;

pub const SOURCE: &str = include_str!("decode.metal");
/// So many weights share a scale.
pub const GROUP: usize = 32;

/// In which order the 32 weights of a group, and the groups of a row, lie in memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Order {
    /// Weight 0 and 1 in the first byte, 2 and 3 in the next.
    Pairs,
    /// Weight k and weight k + 16 in byte k: a mask then finds neighbours side by side.
    Halves,
    /// Like Halves, but a group belongs to columns that lie apart, four here, four 128 further on: 32 threads
    /// read x side by side.
    InStep,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rung {
    OneWeight,
    SharedByte,
    WholeGroup,
    FourAtOnce,
    InStep,
    Any(Choice),
    WholeNumbers,
    OnlyFetch,
    /// Right only for the first 64 rows: the others are those again.
    AtHand,
    Full32,
    Half16,
    Byte8,
}

/// The settings of the kernel `any`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub open: usize,
    pub half: bool,
    pub words: usize,
    pub rows: usize,
    pub threads: usize,
    pub in_step: bool,
}

pub const PLAIN: Choice = Choice { open: 0, half: false, words: 4, rows: 1, threads: 32, in_step: false };

impl Rung {
    pub fn name(self) -> String {
        match self {
            Rung::OneWeight => "one_weight".into(),
            Rung::SharedByte => "shared_byte".into(),
            Rung::WholeGroup => "whole_group".into(),
            Rung::FourAtOnce => "four_at_once".into(),
            Rung::InStep => "in_step".into(),
            Rung::WholeNumbers => "whole_numbers".into(),
            Rung::OnlyFetch => "only_fetch".into(),
            Rung::AtHand => "at_hand".into(),
            Rung::Full32 => "full_32".into(),
            Rung::Half16 => "half_16".into(),
            Rung::Byte8 => "byte_8".into(),
            Rung::Any(c) => format!(
                "any_{}_{}_words_{}_rows_{}_threads_{}{}",
                ["mask", "table", "scaled_table", "shift"][c.open],
                if c.half { "half" } else { "float" },
                c.words,
                c.rows,
                c.threads,
                if c.in_step { "_in_step" } else { "" }
            ),
        }
    }

    fn kernel(self) -> &'static str {
        match self {
            Rung::OneWeight => "one_weight",
            Rung::SharedByte => "shared_byte",
            Rung::WholeGroup => "whole_group",
            Rung::FourAtOnce => "four_at_once",
            Rung::InStep => "in_step",
            Rung::Any(_) => "any",
            Rung::WholeNumbers => "whole_numbers",
            Rung::OnlyFetch => "only_fetch",
            Rung::AtHand => "at_hand",
            Rung::Full32 => "full_32",
            Rung::Half16 => "half_16",
            Rung::Byte8 => "byte_8",
        }
    }

    fn settings(self) -> Vec<(&'static str, String)> {
        let Rung::Any(c) = self else { return vec![] };
        vec![
            ("OPEN", c.open.to_string()),
            ("REAL", if c.half { "half" } else { "float" }.to_string()),
            ("WORDS", c.words.to_string()),
            ("ROWS", c.rows.to_string()),
            ("THREADS", c.threads.to_string()),
            ("IN_STEP", usize::from(c.in_step).to_string()),
        ]
    }

    fn threads(self, cols: usize) -> usize {
        match self {
            Rung::OneWeight => cols,
            Rung::Any(c) => 32 * cols.div_ceil(c.rows * 32 / c.threads),
            _ => 32 * cols,
        }
    }

    pub fn order(self) -> Order {
        match self {
            Rung::OneWeight | Rung::SharedByte | Rung::WholeGroup => Order::Pairs,
            Rung::InStep | Rung::Any(Choice { in_step: true, .. }) => Order::InStep,
            _ => Order::Halves,
        }
    }

    /// Bits of a weight without its share of the scale.
    pub fn bits(self) -> usize {
        match self {
            Rung::Full32 => 32,
            Rung::Half16 => 16,
            Rung::Byte8 => 8,
            _ => 4,
        }
    }
}

/// Bytes of a matrix, with its scales.
pub fn bytes(bits: usize, [cols, inner]: [usize; 2]) -> usize {
    cols * inner * bits / 8 + if bits < 16 { cols * inner / GROUP * 2 } else { 0 }
}

/// The same, up to where the next matrix may begin: a kernel that fetches 16 bytes at once needs a place that is
/// a multiple of 16, or it gets other numbers without any complaint.
fn room(bits: usize, shape: [usize; 2]) -> usize {
    bytes(bits, shape).next_multiple_of(256)
}

#[repr(C)]
struct Job {
    cols: u32,
    inner: u32,
}

/// Matrices one behind the other, all multiplied by the same row.
pub struct Four {
    /// Columns of the result and length of the sum.
    pub shapes: Vec<[usize; 2]>,
    bits: usize,
    x: Vec<f32>,
    a: Memory,
    /// The row again, in 8 bits, with a scale for 32 neighbours.
    a8: Memory,
    b: Memory,
    c: Memory,
}

const GUARD: usize = 256;
const UNTOUCHED: f32 = -12345.0;

impl Four {
    /// Matrices of one shape that take about `size` bytes together, at least one.
    pub fn random(chip: &Chip, bits: usize, shape: [usize; 2], size: usize) -> Four {
        Four::with(chip, bits, vec![shape; (size / bytes(bits, shape)).max(1)])
    }

    pub fn with(chip: &Chip, bits: usize, shapes: Vec<[usize; 2]>) -> Four {
        let mut rng = Rng(shapes.len() as u64 + 9);
        let total: usize = shapes.iter().map(|&shape| room(bits, shape)).sum();
        let most = |i: usize| shapes.iter().map(|shape| shape[i]).max().unwrap();
        // Kernels that take several rows at a time look at a few rows behind the last one.
        let mut b = chip.memory(total + 64 * most(1));
        // A block of random numbers, again and again. A prime length keeps rows from being equal.
        const BLOCK: usize = 1_000_003;
        let raw: Vec<u8> = match bits {
            32 => (0..BLOCK).flat_map(|_| rng.normal().to_le_bytes()).collect(),
            16 => (0..BLOCK).flat_map(|_| scale(rng.normal())).collect(),
            _ => (0..BLOCK).map(|_| (rng.next_u64() >> 17) as u8).collect(),
        };
        let mut memory = numbers_mut::<u8>(&mut b);
        for &shape in &shapes {
            let (now, rest) = memory.split_at_mut(room(bits, shape));
            memory = rest;
            let (steps, scales) = now[..bytes(bits, shape)].split_at_mut(shape[0] * shape[1] * bits / 8);
            steps.chunks_mut(raw.len()).for_each(|part| part.copy_from_slice(&raw[..part.len()]));
            for two in scales.as_chunks_mut::<2>().0 {
                *two = scale(0.01 + 0.01 * (rng.next_u64() % 1000) as f32 / 1000.0);
            }
        }
        let x: Vec<f32> = (0..most(1)).map(|_| rng.normal()).collect();
        let mut a = chip.memory(x.len() * 4);
        numbers_mut(&mut a).copy_from_slice(&x);
        let mut c = chip.memory((most(0) + GUARD) * 4);
        numbers_mut::<f32>(&mut c).fill(UNTOUCHED);
        // Behind the bytes of x come its scales, where the length of the matrix says: one length only.
        let mut a8 = chip.memory(x.len() + x.len() / GROUP * 4);
        let (small, scales) = numbers_mut::<u8>(&mut a8).split_at_mut(x.len());
        for (g, group) in x.chunks(GROUP).enumerate() {
            let scale = group.iter().fold(0.0f32, |most, x| most.max(x.abs())) / 127.0;
            group
                .iter()
                .enumerate()
                .for_each(|(k, x)| small[g * GROUP + k] = (x / scale).round() as i8 as u8);
            scales[4 * g..][..4].copy_from_slice(&scale.to_le_bytes());
        }
        Four { shapes, bits, x, a, a8, b, c }
    }

    pub fn bytes(&self) -> usize {
        self.shapes.iter().map(|&shape| bytes(self.bits, shape)).sum()
    }

    pub fn weights(&self) -> usize {
        self.shapes.iter().map(|[cols, inner]| cols * inner).sum()
    }

    /// Multiply the row by every matrix, one after the other. GPU seconds.
    pub fn run(&self, lab: &Lab, rung: Rung, times: usize) -> f64 {
        assert_eq!(rung.bits(), self.bits);
        let mut from = 0;
        let kernels: Vec<(Kernel, [usize; 2], usize)> = self
            .shapes
            .iter()
            .map(|&shape| {
                let start = from;
                from += room(self.bits, shape);
                (lab.kernel(SOURCE, rung.kernel(), &rung.settings()), shape, start)
            })
            .collect();
        let mut commands = vec![];
        for (kernel, [cols, inner], start) in &kernels {
            commands.push(Send {
                kernel,
                params: Job { cols: *cols as u32, inner: *inner as u32 },
                grid: [rung.threads(*cols), 1, 1],
                group: [32, 1, 1],
                b_from: *start,
            });
        }
        let a = if rung == Rung::WholeNumbers { &self.a8 } else { &self.a };
        send(&lab.queue, [a, &self.b, &self.c], &commands, times)
    }

    /// The weight for one cell and one number of x, from the bytes, with nothing taken from the kernels.
    fn weight(&self, from: usize, [cols, inner]: [usize; 2], order: Order, cell: usize, k: usize) -> f64 {
        let b = &numbers::<u8>(&self.b)[from..];
        let at = cell * inner + k;
        match self.bits {
            32 => return f32::from_le_bytes(b[4 * at..][..4].try_into().unwrap()) as f64,
            16 => return widen(&b[2 * at..]) as f64,
            8 => return b[at] as i8 as f64 * widen(&b[cols * inner + at / GROUP * 2..]) as f64,
            _ => (),
        }
        // Which group of the row, and which of its 32 weights?
        let (group, nth) = match order {
            Order::Pairs | Order::Halves => (k / 32, k % 32),
            Order::InStep => (k / 1024 * 32 + k % 128 / 4, k % 1024 / 128 * 4 + k % 4),
        };
        let (byte, high) =
            if order == Order::Pairs { (nth / 2, nth % 2 == 1) } else { (nth % 16, nth >= 16) };
        let two = b[cell * inner / 2 + group * 16 + byte];
        let step = if high { two >> 4 } else { two & 15 } as f64 - 8.0;
        step * widen(&b[cols * inner / 2 + (cell * inner / 32 + group) * 2..]) as f64
    }

    /// The largest error of the last matrix, whose result is what C holds, as a share of the sum of |a b|.
    /// Looks at every so many cells.
    pub fn error(&self, rung: Rung, every: usize) -> f64 {
        let shape @ [cols, inner] = *self.shapes.last().unwrap();
        let before = &self.shapes[..self.shapes.len() - 1];
        let from: usize = before.iter().map(|&shape| room(self.bits, shape)).sum();
        let c = numbers::<f32>(&self.c);
        if c[c.len() - GUARD..].iter().any(|&x| x != UNTOUCHED) {
            return f64::INFINITY;
        }
        let error = |cell: usize| {
            let row = if rung == Rung::AtHand { cell % 64 } else { cell };
            let product = |k: usize| self.x[k] as f64 * self.weight(from, shape, rung.order(), row, k);
            let (sum, size) = (0..inner).map(product).fold((0.0, 0.0), |(s, a), y| (s + y, a + y.abs()));
            let error = (c[cell] as f64 - sum).abs() / size;
            // `max` would skip a NaN and report that all is well.
            if error.is_nan() { f64::INFINITY } else { error }
        };
        (0..cols).step_by(every).map(error).fold(0.0, f64::max)
    }
}

/// The upper half of a 32-bit float.
fn scale(x: f32) -> [u8; 2] {
    ((x.to_bits() >> 16) as u16).to_le_bytes()
}

fn widen(b: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
}

/// The weights Qwen3-0.6B meets while it writes one token, in order.
pub fn all_weights() -> Vec<[usize; 2]> {
    let layer =
        [[2048, 1024], [1024, 1024], [1024, 1024], [1024, 2048], [3072, 1024], [3072, 1024], [1024, 3072]];
    (0..28).flat_map(|_| layer).chain([[151_936, 1024]]).collect()
}

/// The largest error a rung may have. Rounding x to 8 bits is an error of another size.
pub fn allowed(rung: Rung) -> f64 {
    match rung {
        Rung::WholeNumbers => 2e-3,
        Rung::Any(Choice { half: true, .. }) => 2e-4,
        _ => 1e-6,
    }
}

pub fn measure(clock: &Clock, lab: &Lab, limits: &Limits, what: &str, x: &Four, rung: Rung) -> String {
    x.run(lab, rung, 1);
    let cols = x.shapes.last().unwrap()[0];
    let error = if rung == Rung::OnlyFetch { 0.0 } else { x.error(rung, cols.div_ceil(100)) };
    assert!(error < allowed(rung), "{what} {}: error {error}", rung.name());
    let bytes = x.bytes() as f64;
    let runs = clock.runs(&format!("{what} {}", rung.name()), || bytes / x.run(lab, rung, 1) / 1e9);
    let speed = runs.median();
    let weights = speed * x.weights() as f64 / bytes;
    println!(
        "{what:<14} {:<48} {speed:>7.1} GB/s {:>5.1}%  {weights:>6.1} billion weights/s",
        rung.name(),
        speed / limits.read * 100.0
    );
    format!(
        "\"kernel\":{:?},\"matrices\":{},\"bytes\":{bytes},\"share_of_limit\":{:.4},\"billion_weights_per_second\":{weights:.1},\"ms\":{:.4},{}",
        rung.name(),
        x.shapes.len(),
        speed / limits.read,
        bytes / speed / 1e6,
        runs.json()
    )
}
