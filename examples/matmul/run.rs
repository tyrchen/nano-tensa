//! Send one product to the GPU, in pieces if the kernel can only do whole tiles.

use crate::chip::{Chip, Kernel, Memory, numbers, numbers_mut};
use nano_tensa::data::Rng;
use objc2_metal::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::process::Command;
use std::ptr::NonNull;

pub const LADDER: &str = include_str!("ladder.metal");
pub const UNITS: &str = include_str!("units.metal");
pub const ONE_ROW: &str = include_str!("one_row.metal");

pub fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

pub fn name(chip: &Chip) -> String {
    chip.device.name().to_string()
}

/// How a number is stored in A and B.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Real {
    Fp32,
    Fp16,
    Bf16,
}

impl Real {
    pub fn name(self) -> &'static str {
        ["FP32", "FP16", "BF16"][self as usize]
    }

    fn in_metal(self) -> &'static str {
        ["float", "half", "bfloat"][self as usize]
    }

    pub fn bytes(self) -> usize {
        if self == Real::Fp32 { 4 } else { 2 }
    }
}

/// The rungs. A tile is counted in cells: [rows, columns].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rung {
    Loops,
    FourCells,
    /// Held by one thread in its registers.
    Tile([usize; 2]),
    /// Held by the 32 threads of a SIMD group together, as 8 x 8 matrices.
    Group([usize; 2]),
    /// The matrix units.
    Units([usize; 2], Real),
}

impl Rung {
    pub fn name(self) -> String {
        match self {
            Rung::Loops => "loops".into(),
            Rung::FourCells => "four_cells".into(),
            Rung::Tile([r, c]) => format!("tile_{r}x{c}"),
            Rung::Group([r, c]) => format!("group_{r}x{c}"),
            Rung::Units([r, c], real) => format!("units_{r}x{c}_{}", real.name()),
        }
    }

    /// The cells that are computed together.
    pub fn cells(self) -> [usize; 2] {
        match self {
            Rung::Loops => [1, 1],
            Rung::FourCells => [1, 4],
            Rung::Tile(cells) | Rung::Group(cells) | Rung::Units(cells, _) => cells,
        }
    }

    /// Numbers a kernel fetches from memory for every multiplication: a column of A and a row of B serve
    /// all cells of the tile.
    pub fn fetched(self) -> f64 {
        let [r, c] = self.cells().map(|n| n as f64);
        (r + c) / (r * c)
    }

    pub fn real(self) -> Real {
        if let Rung::Units(_, real) = self { real } else { Real::Fp32 }
    }

    /// The source, the kernel, its settings.
    fn source(self) -> (&'static str, &'static str, Vec<(&'static str, String)>) {
        let (mut r, mut c, mut s, mut t) = (1, 1, 1, 1); // the file is compiled whole
        match self {
            Rung::Tile(cells) => [r, c] = [cells[0], cells[1] / 4],
            Rung::Group(cells) => [s, t] = cells.map(|n| n / 8),
            Rung::Units([rows, cols], real) => {
                let settings = vec![
                    ("ROWS", rows.to_string()),
                    ("COLS", cols.to_string()),
                    ("REAL", real.in_metal().to_string()),
                ];
                return (UNITS, "units", settings);
            }
            _ => (),
        }
        let name = match self {
            Rung::Loops => "loops",
            Rung::FourCells => "four_cells",
            Rung::Tile(_) => "tile",
            _ => "group",
        };
        let sizes = [("R", r), ("C", c), ("S", s), ("T", t)];
        (LADDER, name, sizes.map(|(key, n)| (key, n.to_string())).to_vec())
    }
}

/// As the shader sees it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Job {
    pub rows: u32,
    pub cols: u32,
    pub inner: u32,
    pub row: u32,
    pub col: u32,
    pub k: u32,
    pub end: u32,
    pub near: u32,
}

/// One command: all threads, and the threads of a threadgroup.
pub struct Send<'a, P> {
    pub kernel: &'a Kernel,
    pub params: P,
    pub grid: [usize; 3],
    pub group: [usize; 3],
    /// Where B begins in its memory, in bytes.
    pub b_from: usize,
}

/// Queue the commands `times` times over the same memory, one after the other, and wait. GPU seconds.
pub fn send<P>(queue: &Queue, memory: [&Memory; 3], commands: &[Send<P>], times: usize) -> f64 {
    let buffer = queue.0.commandBuffer().unwrap();
    let encoder = buffer.computeCommandEncoder().unwrap();
    for (i, memory) in memory.iter().enumerate() {
        unsafe { encoder.setBuffer_offset_atIndex(Some(memory), 0, i) };
    }
    let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
    for _ in 0..times {
        for command in commands {
            encoder.setComputePipelineState(command.kernel);
            let bytes = NonNull::from(&command.params).cast();
            unsafe {
                encoder.setBufferOffset_atIndex(command.b_from, 1);
                encoder.setBytes_length_atIndex(bytes, size_of::<P>(), 3);
            }
            encoder.dispatchThreads_threadsPerThreadgroup(size(command.grid), size(command.group));
        }
    }
    encoder.endEncoding();
    buffer.commit();
    buffer.waitUntilCompleted();
    assert!(buffer.error().is_none(), "GPU error: {:?}", buffer.error());
    buffer.GPUEndTime() - buffer.GPUStartTime()
}

pub struct Queue(pub objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn MTLCommandQueue>>);

impl Queue {
    pub fn new(chip: &Chip) -> Queue {
        Queue(chip.device.newCommandQueue().unwrap())
    }
}

/// Kernels are compiled once. A planted mistake is a change of the source: `right` becomes `wrong`.
pub struct Lab<'a> {
    pub chip: &'a Chip,
    pub queue: Queue,
    kernels: RefCell<HashMap<String, Kernel>>,
    pub spoil: Option<[&'static str; 2]>,
    /// Another planted mistake, in the program: the cells beyond the last whole tile are forgotten.
    pub forget_edges: bool,
}

impl Lab<'_> {
    pub fn new(chip: &Chip) -> Lab<'_> {
        Lab { chip, queue: Queue::new(chip), kernels: RefCell::default(), spoil: None, forget_edges: false }
    }

    pub fn kernel(&self, source: &str, name: &str, settings: &[(&str, String)]) -> Kernel {
        let key = format!("{name} {settings:?}");
        let compile = || {
            let settings: Vec<(&str, &str)> = settings.iter().map(|(key, value)| (*key, &**value)).collect();
            let mut source = source.to_string();
            if let Some([right, wrong]) = self.spoil
                && source.contains(right)
            {
                assert_eq!(source.matches(right).count(), 1, "{right}");
                source = source.replace(right, wrong);
            }
            self.chip.kernel(&source, name, &settings).unwrap_or_else(|e| panic!("{key}: {e}"))
        };
        self.kernels.borrow_mut().entry(key.clone()).or_insert_with(compile).clone()
    }

    /// What Metal allows in a threadgroup of this kernel.
    pub fn most_threads(&self, rung: Rung) -> usize {
        let (source, name, settings) = rung.source();
        self.kernel(source, name, &settings).maxTotalThreadsPerThreadgroup()
    }

    /// C = A x B with one rung. A kernel that can only do whole tiles gets the largest part it can do; the
    /// strips at the right and at the bottom, and the last few k, are left to the plain loops.
    pub fn product(&self, rung: Rung, x: &Product, near: bool, times: usize) -> f64 {
        let [rows, cols, inner] = x.sizes;
        let (source, name, settings) = rung.source();
        let main = self.kernel(source, name, &settings);
        let settings = Rung::Loops.source().2;
        let loops = self.kernel(LADDER, "loops", &settings);
        let near = if near { 31 } else { u32::MAX };
        let [r, c] = rung.cells();
        let [rows32, cols32, inner32] = x.sizes.map(|n| n as u32);
        let job =
            Job { rows: rows32, cols: cols32, inner: inner32, row: 0, col: 0, k: 0, end: inner32, near };
        let by_threads = [32, 32, 1];
        let mut commands = vec![];
        let mut plain = |from: [usize; 3], [height, width]: [usize; 2]| {
            if height * width > 0 && from[2] < inner && !self.forget_edges {
                let [row, col, k] = from.map(|n| n as u32);
                let params = Job { row, col, k, ..job };
                commands.push(Send {
                    kernel: &loops,
                    params,
                    grid: [width, height, 1],
                    group: by_threads,
                    b_from: 0,
                });
            }
        };
        match rung {
            Rung::Loops => plain([0, 0, 0], [rows, cols]),
            Rung::Units(..) => {
                // They look after the edges themselves.
                let grid = [cols.div_ceil(c) * 32, rows.div_ceil(r), 1];
                commands.push(Send { kernel: &main, params: job, grid, group: [32, 1, 1], b_from: 0 });
            }
            _ => {
                let step = [1, 4, 8]
                    [matches!(rung, Rung::Tile(_)) as usize + 2 * matches!(rung, Rung::Group(_)) as usize];
                let (down, across, end) = (rows / r, cols / c, inner / step * step);
                let (high, wide) = (down * r, across * c);
                plain([0, wide, 0], [high, cols - wide]);
                plain([high, 0, 0], [rows - high, cols]);
                if high * wide * end > 0 {
                    let params = Job { end: end as u32, ..job };
                    let (grid, group) = if matches!(rung, Rung::Group(_)) {
                        ([across * 32, down, 1], [32, 1, 1])
                    } else {
                        ([across, down, 1], by_threads)
                    };
                    commands.push(Send { kernel: &main, params, grid, group, b_from: 0 });
                    if end < inner && !self.forget_edges {
                        let params = Job { k: end as u32, ..job };
                        commands.push(Send {
                            kernel: &loops,
                            params,
                            grid: [wide, high, 1],
                            group: by_threads,
                            b_from: 0,
                        });
                    }
                } else {
                    plain([0, 0, 0], [high, wide]);
                }
            }
        }
        send(&self.queue, [&x.a, &x.b, &x.c], &commands, times)
    }
}

/// Numbers that must still be there after C has been written: they lie right behind it.
const GUARD: usize = 256;
const UNTOUCHED: f32 = -12345.0;

pub struct Product {
    pub sizes: [usize; 3],
    pub a: Memory,
    pub b: Memory,
    pub c: Memory,
    /// What the GPU reads, with all its digits.
    left: Vec<f32>,
    top: Vec<f32>,
}

impl Product {
    pub fn random(chip: &Chip, sizes: [usize; 3], real: Real) -> Product {
        let [rows, cols, inner] = sizes;
        let mut rng = Rng((rows * 7 + cols * 3 + inner) as u64);
        let mut random = |count: usize| -> (Vec<f32>, Memory) {
            let normal: Vec<f32> = (0..count).map(|_| rng.normal()).collect();
            store(chip, &normal, real)
        };
        let ((left, a), (top, b)) = (random(rows * inner), random(inner * cols));
        let mut c = chip.memory((rows * cols + GUARD) * 4);
        numbers_mut::<f32>(&mut c).fill(UNTOUCHED);
        Product { sizes, a, b, c, left, top }
    }

    /// Compare cells with sums in 64 bits, all of them or `some`. The error is given as a share of what was
    /// added up, sign aside: that is what rounding is proportional to.
    pub fn error(&self, some: Option<usize>) -> f64 {
        let [rows, cols, inner] = self.sizes;
        let c = numbers::<f32>(&self.c);
        if c[rows * cols..].iter().any(|&x| x != UNTOUCHED) {
            return f64::INFINITY; // written beyond the end
        }
        let mut rng = Rng(3);
        let count = some.unwrap_or(rows * cols);
        let mut worst = 0.0f64;
        for i in 0..count {
            let at = if some.is_some() { rng.next_u64() as usize % (rows * cols) } else { i };
            let (row, col) = (at / cols, at % cols);
            let (mut sum, mut size) = (0.0, 0.0);
            for k in 0..inner {
                let x = self.left[row * inner + k] as f64 * self.top[k * cols + col] as f64;
                sum += x;
                size += x.abs();
            }
            let error = (c[at] as f64 - sum).abs() / size;
            worst = if error.is_nan() { f64::INFINITY } else { worst.max(error) };
        }
        worst
    }
}

/// Put numbers into memory of the GPU. Returns what they have become after rounding.
fn store(chip: &Chip, x: &[f32], real: Real) -> (Vec<f32>, Memory) {
    let mut memory = chip.memory(x.len().max(1) * real.bytes());
    let kept = match real {
        Real::Fp32 => {
            numbers_mut::<f32>(&mut memory).copy_from_slice(x);
            x.to_vec()
        }
        Real::Bf16 => {
            let bits: Vec<u16> = x.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
            numbers_mut::<u16>(&mut memory).copy_from_slice(&bits);
            bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
        }
        Real::Fp16 => {
            let pairs: Vec<(u16, f32)> = x.iter().map(|&x| half(x)).collect();
            let bits: Vec<u16> = pairs.iter().map(|p| p.0).collect();
            numbers_mut::<u16>(&mut memory).copy_from_slice(&bits);
            pairs.iter().map(|p| p.1).collect()
        }
    };
    (kept, memory)
}

/// The FP16 number below x in size: 10 bits after the point, nothing smaller than 2^-14.
fn half(x: f32) -> (u16, f32) {
    let sign = if x < 0.0 { 0x8000 } else { 0 };
    if x.abs() < 2f32.powi(-14) {
        return (sign, 0.0);
    }
    let kept = f32::from_bits(x.to_bits() & !0x1fff);
    let exponent = ((x.to_bits() >> 23) & 0xff) as i32 - 127 + 15;
    (sign | (exponent as u16) << 10 | ((x.to_bits() >> 13) & 0x3ff) as u16, kept)
}
