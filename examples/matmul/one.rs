//! One row times a matrix on its side: the weights of Qwen3-0.6B while it writes one token.

use crate::Limits;
use crate::chip::{Chip, Kernel, Memory, numbers, numbers_mut};
use crate::measure::Clock;
use crate::run::{Lab, ONE_ROW, Send, send};
use nano_tensa::data::Rng;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OneRow {
    /// One thread per cell, one number at a time.
    Number,
    /// One thread per cell, four numbers at a time.
    Four,
    /// One thread computes this many cells.
    Several(usize),
    /// `threads` threads fetch a row together, `width` numbers at a time, `rows` rows at the same time.
    Shared { threads: usize, width: usize, rows: usize },
    /// Fetch as the winner does, but do not multiply.
    Fetch,
}

const WINNER: OneRow = OneRow::Shared { threads: 32, width: 4, rows: 1 };

pub fn rungs() -> Vec<OneRow> {
    let mut all =
        vec![OneRow::Number, OneRow::Four, OneRow::Several(2), OneRow::Several(4), OneRow::Several(8)];
    for width in [1, 4] {
        all.extend([1, 2, 4, 8, 16, 32].map(|threads| OneRow::Shared { threads, width, rows: 1 }));
    }
    all.extend([2, 4, 8].map(|rows| OneRow::Shared { threads: 32, width: 4, rows }));
    all
}

impl OneRow {
    pub fn name(self) -> String {
        match self {
            OneRow::Number => "one_number".into(),
            OneRow::Four => "four_numbers".into(),
            OneRow::Several(rows) => format!("rows_per_thread_{rows}"),
            OneRow::Shared { threads, width, rows } => format!("shared_{threads}_by_{width}_rows_{rows}"),
            OneRow::Fetch => "only_fetch".into(),
        }
    }

    /// Name of the kernel, its settings, and threads for so many cells.
    fn source(self, cols: usize) -> (&'static str, Vec<(&'static str, String)>, usize) {
        let (name, rows, threads, width, grid) = match self {
            OneRow::Number => ("one_number", 1, 32, 4, cols),
            OneRow::Four => ("four_numbers", 1, 32, 4, cols),
            OneRow::Several(rows) => ("several_rows", rows, 32, 4, cols.div_ceil(rows)),
            OneRow::Shared { threads, width, rows } => {
                ("shared_row", rows, threads, width, 32 * cols.div_ceil(rows * 32 / threads))
            }
            OneRow::Fetch => ("only_fetch", 1, 32, 4, 32 * cols),
        };
        let settings = [("ROWS", rows), ("THREADS", threads), ("WIDTH", width)];
        (name, settings.map(|(key, n)| (key, n.to_string())).to_vec(), grid)
    }
}

/// As the shader sees it.
#[repr(C)]
struct Job {
    cols: u32,
    inner: u32,
}

/// Many matrices of one shape or of several, one behind the other, all multiplied by the same row.
pub struct One {
    /// Columns and inner of each.
    pub shapes: Vec<[usize; 2]>,
    a: Memory,
    b: Memory,
    c: Memory,
}

const GUARD: usize = 256;
const UNTOUCHED: f32 = -12345.0;

impl One {
    /// Matrices of one shape, `rows` rows in total.
    pub fn random(chip: &Chip, cols: usize, inner: usize, rows: usize) -> One {
        One::with(chip, vec![[cols, inner]; (rows / cols).max(1)])
    }

    pub fn with(chip: &Chip, shapes: Vec<[usize; 2]>) -> One {
        let mut rng = Rng(shapes.len() as u64 + 5);
        let count: usize = shapes.iter().map(|[cols, inner]| cols * inner).sum();
        let most = |i: usize| shapes.iter().map(|shape| shape[i]).max().unwrap();
        // Kernels that take several rows at a time look at up to 32 rows behind the last one.
        let mut b = chip.memory((count + 32 * most(1)) * 4);
        let mut a = chip.memory(most(1) * 4);
        let mut c = chip.memory((most(0) + GUARD) * 4);
        numbers_mut::<f32>(&mut a).fill_with(|| rng.normal());
        // Two gigabytes of normal numbers would take a while: a block of them, again and again. A prime
        // length keeps rows from being equal.
        let block: Vec<f32> = (0..1_000_003).map(|_| rng.normal()).collect();
        for part in numbers_mut::<f32>(&mut b).chunks_mut(block.len()) {
            part.copy_from_slice(&block[..part.len()]);
        }
        numbers_mut::<f32>(&mut c).fill(UNTOUCHED);
        One { shapes, a, b, c }
    }

    pub fn bytes(&self) -> f64 {
        self.shapes.iter().map(|[cols, inner]| cols * inner * 4).sum::<usize>() as f64
    }

    /// Multiply the row by every matrix, one after the other. GPU seconds.
    pub fn run(&self, lab: &Lab, rung: OneRow, times: usize) -> f64 {
        let mut from = 0;
        let kernels: Vec<_> = self
            .shapes
            .iter()
            .map(|&[cols, inner]| {
                let (name, settings, grid) = rung.source(cols);
                let start = from;
                from += cols * inner * 4;
                (lab.kernel(ONE_ROW, name, &settings), cols, inner, grid, start)
            })
            .collect();
        fn command(
            (kernel, cols, inner, grid, start): &(Kernel, usize, usize, usize, usize),
        ) -> Send<'_, Job> {
            Send {
                kernel,
                params: Job { cols: *cols as u32, inner: *inner as u32 },
                grid: [*grid, 1, 1],
                group: [32, 1, 1],
                b_from: *start,
            }
        }
        let commands: Vec<Send<Job>> = kernels.iter().map(command).collect();
        send(&lab.queue, [&self.a, &self.b, &self.c], &commands, times)
    }

    /// The largest error of the last matrix, whose result is what C holds. See `Product::error`.
    /// Looks at every cell, or at every so many.
    pub fn error(&self, step: usize) -> f64 {
        let [cols, inner] = *self.shapes.last().unwrap();
        let from = self.bytes() as usize / 4 - cols * inner;
        let (a, b, c) = (numbers::<f32>(&self.a), numbers::<f32>(&self.b), numbers::<f32>(&self.c));
        if c[c.len() - GUARD..].iter().any(|&x| x != UNTOUCHED) {
            return f64::INFINITY;
        }
        let error = |cell: usize| {
            let row = &b[from + cell * inner..][..inner];
            let products = || a.iter().zip(row).map(|(&x, &y)| x as f64 * y as f64);
            let error =
                (c[cell] as f64 - products().sum::<f64>()).abs() / products().map(f64::abs).sum::<f64>();
            if error.is_nan() { f64::INFINITY } else { error }
        };
        (0..cols).step_by(step.max(1)).map(error).fold(0.0, f64::max)
    }
}

/// The shapes in Qwen3-0.6B, as [columns, inner], and what has them.
const SHAPES: [([usize; 2], &str); 6] = [
    ([1024, 1024], "k v"),
    ([2048, 1024], "q"),
    ([3072, 1024], "gate up"),
    ([1024, 2048], "out"),
    ([1024, 3072], "down"),
    ([151_936, 1024], "table"),
];

/// All weights of Qwen3-0.6B, in the order in which one token meets them.
fn all_weights() -> Vec<[usize; 2]> {
    let layer =
        [[2048, 1024], [1024, 1024], [1024, 1024], [1024, 2048], [3072, 1024], [3072, 1024], [1024, 3072]];
    let mut all: Vec<[usize; 2]> = (0..28).flat_map(|_| layer).collect();
    all.push([151_936, 1024]);
    all
}

/// The rows that pass through one measurement: enough that no cache holds them.
const NUMBERS: usize = 2 << 28;

fn measure(clock: &Clock, lab: &Lab, limits: &Limits, what: &str, x: &One, rung: OneRow) -> String {
    let runs = clock.runs(&format!("{what} {}", rung.name()), || x.bytes() / x.run(lab, rung, 1) / 1e9);
    if rung != OneRow::Fetch {
        x.run(lab, rung, 1); // the runs may have come from the disk
        let error = x.error(x.shapes.last().unwrap()[0].div_ceil(100));
        assert!(error < 1e-6, "{what} {}: {error}", rung.name());
    }
    let percent = runs.median() / limits.read * 100.0;
    println!("  {what:<14} {:<26} {:>7.1} GB/s {percent:>5.1}%", rung.name(), runs.median());
    format!("\"kernel\":{:?},\"percent_of_reading\":{percent:.1},{}", rung.name(), runs.json())
}

/// Every shape with every rung.
pub fn ladder(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let shared = |width, rows| OneRow::Shared { threads: 32, width, rows };
    let rungs =
        [OneRow::Number, OneRow::Four, OneRow::Several(4), shared(1, 1), WINNER, shared(4, 4), OneRow::Fetch];
    let mut rows = vec![];
    for ([cols, inner], used_by) in SHAPES {
        let x = One::random(clock.chip, cols, inner, NUMBERS / inner);
        for rung in rungs {
            let text = measure(clock, &lab, limits, &format!("{cols}x{inner}"), &x, rung);
            rows.push(format!("{{\"cols\":{cols},\"inner\":{inner},\"used_by\":{used_by:?},{text}}}"));
        }
    }
    format!("\"unit\":\"GB/s\",\"rows\":[\n{}]", rows.join(",\n"))
}

/// How many threads does it take? Three experiments.
pub fn sharing(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    // 1. The kernel stays the same, one thread per cell. Only the number of cells grows, and with it the
    //    number of threads that fetch at the same time.
    let mut cells = vec![];
    for cols in [256, 512, 1024, 2048, 4096, 8192, 16_384, 32_768, 131_072] {
        let x = One::random(clock.chip, cols, 1024, NUMBERS / 1024);
        for rung in [OneRow::Four, WINNER] {
            let text = measure(clock, &lab, limits, &format!("cells {cols}"), &x, rung);
            cells.push(format!("{{\"cols\":{cols},\"inner\":1024,{text}}}"));
        }
    }
    // 2. The matrix stays the same. More and more threads share a row, one or four numbers at a time.
    // 3. The threads stay, and walk several rows at the same time.
    let (mut threads, mut blocks) = (vec![], vec![]);
    let x = One::random(clock.chip, 1024, 1024, NUMBERS / 1024);
    for rung in rungs() {
        if let OneRow::Shared { threads: n, width, rows } = rung {
            let text = measure(clock, &lab, limits, "1024x1024", &x, rung);
            let text = format!(
                "{{\"threads_per_row\":{n},\"numbers_at_once\":{width},\"rows_at_once\":{rows},{text}}}"
            );
            if rows == 1 {
                threads.push(text.clone())
            }
            if n == 32 && width == 4 {
                blocks.push(text)
            }
        }
    }
    format!(
        "\"unit\":\"GB/s\",\"more_cells\":[\n{}],\n\"more_threads_per_row\":[\n{}],\n\"more_rows_at_once\":[\n{}]",
        cells.join(",\n"),
        threads.join(",\n"),
        blocks.join(",\n")
    )
}

/// All weights that one token of Qwen3-0.6B meets, in order, each command waiting for the one before.
pub fn token(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let x = One::with(clock.chip, all_weights());
    let least = x.bytes() / limits.read / 1e6;
    let mut rows = vec![];
    for rung in [OneRow::Number, OneRow::Four, WINNER, OneRow::Shared { threads: 32, width: 4, rows: 4 }] {
        let text = measure(clock, &lab, limits, "all weights", &x, rung);
        rows.push(format!("{{{text}}}"));
    }
    format!(
        "\"unit\":\"GB/s\",\"matrices\":{},\"bytes\":{},\"least_ms\":{least:.3},\"rows\":[\n{}]",
        x.shapes.len(),
        x.bytes(),
        rows.join(",\n")
    )
}
