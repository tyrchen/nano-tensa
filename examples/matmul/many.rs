//! Many rows: every number that is fetched serves many cells, so computing decides.

use crate::Limits;
use crate::chip::{numbers, numbers_mut};
use crate::measure::{Clock, Runs};
use crate::run::{Job, LADDER, Lab, Product, Real, Rung, Send, send};
use nano_tensa::data::Rng;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::product::Way;

/// Cells that one thread holds in its registers.
pub const TILES: [[usize; 2]; 10] =
    [[1, 4], [2, 4], [4, 4], [2, 8], [4, 8], [8, 4], [8, 8], [8, 16], [16, 8], [16, 16]];
/// Cells that the 32 threads of a SIMD group hold together.
pub const GROUPS: [[usize; 2]; 7] = [[8, 8], [16, 16], [16, 32], [32, 16], [24, 24], [32, 32], [32, 64]];
/// Cells that a SIMD group hands to the matrix units.
pub const UNITS: [[usize; 2]; 5] = [[16, 16], [16, 32], [32, 32], [32, 64], [64, 32]];

fn operations([rows, cols, inner]: [usize; 3]) -> f64 {
    2.0 * rows as f64 * cols as f64 * inner as f64
}

/// A small product is over too soon for the clock: then it is done several times.
fn times(sizes: [usize; 3]) -> usize {
    (4e9 / operations(sizes)).ceil().clamp(1.0, 500.0) as usize
}

/// The limit of the hardware that does the work.
fn limit(limits: &Limits, rung: Rung) -> (&'static str, f64) {
    match rung {
        Rung::Units(_, real) => ("matrix units", limits.units[real as usize]),
        _ => ("shader cores", limits.cores),
    }
}

fn describe(name: &str, limits: &Limits, rung: Rung, runs: &Runs) -> String {
    let (hardware, limit) = limit(limits, rung);
    let percent = runs.median() / limit * 100.0;
    println!(
        "  {name:<14} {:<20} {:>8.0} GFLOPS {percent:>5.1}% of the {hardware}",
        rung.name(),
        runs.median()
    );
    format!("\"hardware\":{hardware:?},\"percent_of_limit\":{percent:.1},{}", runs.json())
}

/// Time one rung on one size, and look at some cells to see that the work was done.
fn measure(clock: &Clock, lab: &Lab, limits: &Limits, rung: Rung, x: &Product) -> String {
    let [rows, cols, inner] = x.sizes;
    let name = format!("{rows}x{cols}x{inner}");
    let times = times(x.sizes);
    let once = || operations(x.sizes) * times as f64 / lab.product(rung, x, false, times) / 1e9;
    let runs = clock.runs(&format!("{name} {}", rung.name()), once);
    lab.product(rung, x, false, 1);
    let error = x.error(Some(200));
    assert!(error < 1e-6, "{name} {}: {error}", rung.name());
    let [r, c] = rung.cells();
    format!(
        "{{\"rows\":{rows},\"cols\":{cols},\"inner\":{inner},\"kernel\":{:?},\"cells\":[{r},{c}],\"numbers\":{:?},{}}}",
        rung.name(),
        rung.real().name(),
        describe(&name, limits, rung, &runs)
    )
}

fn table(rows: Vec<String>) -> String {
    format!("\"unit\":\"GFLOPS\",\"rows\":[\n{}]", rows.join(",\n"))
}

/// The rungs of the film, for square matrices from 64 to 4,096.
pub fn ladder(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let rungs = [
        Rung::Loops,
        Rung::FourCells,
        Rung::Tile([4, 4]),
        Rung::Group([16, 32]),
        Rung::Units([16, 32], Real::Fp32),
        Rung::Units([32, 64], Real::Fp16),
        Rung::Units([32, 64], Real::Bf16),
    ];
    let mut rows = vec![];
    for n in [64, 128, 256, 512, 1024, 2048, 4096] {
        for real in [Real::Fp32, Real::Fp16, Real::Bf16] {
            let x = Product::random(clock.chip, [n; 3], real);
            for rung in rungs.into_iter().filter(|rung| rung.real() == real) {
                rows.push(measure(clock, &lab, limits, rung, &x));
            }
        }
    }
    table(rows)
}

/// How large should a tile be? `most_threads` is what Metal allows in a threadgroup of this kernel. One might
/// expect less for a kernel that needs many registers, but it says 1,024 for all of them: it gives no warning.
pub fn tiles(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let mut rows = vec![];
    for n in [512, 2048] {
        let x = Product::random(clock.chip, [n; 3], Real::Fp32);
        for rung in TILES.map(Rung::Tile).into_iter().chain(GROUPS.map(Rung::Group)) {
            let row = measure(clock, &lab, limits, rung, &x);
            let end = format!(
                ",\"fetched_per_multiplication\":{:.4},\"most_threads\":{}}}",
                rung.fetched(),
                lab.most_threads(rung)
            );
            rows.push(row.strip_suffix('}').unwrap().to_string() + &end);
        }
    }
    table(rows)
}

/// The plain loops four times. B upright or on its side, and the 32 neighbours of a SIMD group next to each
/// other or below each other in C. All four do the same multiplications.
pub fn neighbours(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let n = 1024;
    let x = Product::random(clock.chip, [n; 3], Real::Fp32);
    let mut side = clock.chip.memory(n * n * 4);
    let upright = numbers::<f32>(&x.b);
    for (at, cell) in numbers_mut::<f32>(&mut side).iter_mut().enumerate() {
        *cell = upright[at % n * n + at / n];
    }
    let mut rows = vec![];
    for on_its_side in [false, true] {
        for along_rows in [false, true] {
            let mut settings = ["R", "C", "S", "T"].map(|key| (key, "1".to_string())).to_vec();
            settings
                .extend([("ON_ITS_SIDE", on_its_side.to_string()), ("ALONG_ROWS", along_rows.to_string())]);
            let kernel = lab.kernel(LADDER, "neighbours", &settings);
            let all = n as u32;
            let job =
                Job { rows: all, cols: all, inner: all, row: 0, col: 0, k: 0, end: all, near: u32::MAX };
            let b = if on_its_side { &side } else { &x.b };
            let once = || {
                let command =
                    Send { kernel: &kernel, params: job, grid: [n, n, 1], group: [32, 32, 1], b_from: 0 };
                operations([n; 3]) * 2.0 / send(&lab.queue, [&x.a, b, &x.c], &[command], 2) / 1e9
            };
            let name = format!("side {on_its_side} below {along_rows}");
            let runs = clock.runs(&name, once);
            once();
            let error = x.error(Some(200));
            assert!(error < 1e-6, "{name}: {error}");
            rows.push(format!(
                "{{\"size\":{n},\"b_on_its_side\":{on_its_side},\"neighbours_below_each_other\":{along_rows},{}}}",
                describe(&name, limits, Rung::Loops, &runs)
            ));
        }
    }
    table(rows)
}

/// The same kernels and the same number of multiplications, but k runs over the same 32 places again and
/// again: what is fetched is always near. The result is nonsense; only the time counts.
pub fn near(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let n = 2048;
    let x = Product::random(clock.chip, [n; 3], Real::Fp32);
    let rungs = [
        Rung::Loops,
        Rung::FourCells,
        Rung::Tile([2, 4]),
        Rung::Tile([4, 4]),
        Rung::Tile([4, 8]),
        Rung::Tile([8, 8]),
        Rung::Group([16, 16]),
        Rung::Group([16, 32]),
    ];
    let mut rows = vec![];
    for rung in rungs {
        for near in [false, true] {
            let once = || operations(x.sizes) / lab.product(rung, &x, near, 1) / 1e9;
            let runs = clock.runs(&format!("near {near} {}", rung.name()), once);
            rows.push(format!(
                "{{\"size\":{n},\"kernel\":{:?},\"always_near\":{near},{}}}",
                rung.name(),
                describe(&format!("near {near}"), limits, rung, &runs)
            ));
        }
    }
    table(rows)
}

/// How many cells should a SIMD group hand to the matrix units, and in which kind of number?
pub fn blocks(clock: &Clock, limits: &Limits) -> String {
    let lab = Lab::new(clock.chip);
    let mut rows = vec![];
    for n in [512, 2048] {
        for real in [Real::Fp32, Real::Fp16, Real::Bf16] {
            let x = Product::random(clock.chip, [n; 3], real);
            for cells in UNITS {
                rows.push(measure(clock, &lab, limits, Rung::Units(cells, real), &x));
            }
        }
    }
    table(rows)
}

// ---------- the engine itself ----------

/// A product as the engine asks for it: the shapes of A and B in memory, and which of them is flipped.
struct Asked {
    what: &'static str,
    a: [usize; 3],
    flip_a: bool,
    b: [usize; 3],
    flip_b: bool,
}

impl Asked {
    fn new(what: &'static str, a: [usize; 3], flip_a: bool, b: [usize; 3], flip_b: bool) -> Asked {
        Asked { what, a, flip_a, b, flip_b }
    }

    fn operations(&self) -> f64 {
        let cols = self.b[if self.flip_b { 1 } else { 2 }];
        2.0 * self.a.iter().product::<usize>() as f64 * cols as f64
    }

    /// Time it with the engine, for each way.
    fn measure(&self, clock: &Clock, gpu: &Gpu, ways: &[Way]) -> Vec<(Way, Runs)> {
        let mut rng = Rng(9);
        let block: Vec<f32> = (0..1_000_003).map(|_| rng.normal()).collect();
        let random = |shape: [usize; 3]| -> Tensor {
            let count = shape.iter().product();
            gpu.tensor(&block.iter().copied().cycle().take(count).collect::<Vec<f32>>(), shape)
        };
        let (a, b) = (random(self.a), random(self.b));
        let times = (4e9 / self.operations()).ceil().clamp(1.0, 500.0);
        let run = |&way: &Way| {
            gpu.way.set(way);
            let once = || {
                gpu.wait();
                gpu.seconds.set(0.0);
                for _ in 0..times as usize {
                    gpu.matmul(&a, self.flip_a, &b, self.flip_b);
                }
                gpu.wait();
                self.operations() * times / gpu.seconds.get() / 1e9
            };
            let runs = clock.runs(&format!("{} {way:?}", self.what), once);
            println!("  {:<44} {:<6} {:>8.1} GFLOPS", self.what, format!("{way:?}"), runs.median());
            (way, runs)
        };
        let all = ways.iter().map(run).collect();
        gpu.tidy();
        all
    }

    fn json(&self, all: Vec<(Way, Runs)>, limits: Option<&Limits>) -> Vec<String> {
        let row = |(way, runs): (Way, Runs)| {
            // For many rows, Best means the matrix units, the other two the shader cores.
            let share = limits.map_or(String::new(), |limits| {
                let (hardware, limit) = match way {
                    Way::Best => ("matrix units", limits.units[0]),
                    _ => ("shader cores", limits.cores),
                };
                format!(
                    "\"hardware\":{hardware:?},\"percent_of_limit\":{:.1},",
                    runs.median() / limit * 100.0
                )
            });
            format!(
                "{{\"what\":{:?},\"a\":{:?},\"flip_a\":{},\"b\":{:?},\"flip_b\":{},\"way\":\"{way:?}\",{share}{}}}",
                self.what,
                self.a,
                self.flip_a,
                self.b,
                self.flip_b,
                runs.json()
            )
        };
        all.into_iter().map(row).collect()
    }
}

/// One training step of Qwen3-0.6B on 128 tokens: every weight is used three times, once forward and twice
/// backward.
pub fn engine(clock: &Clock, limits: &Limits) -> String {
    let gpu = Gpu::new();
    assert!(gpu.no_units.is_none(), "this block needs the matrix units");
    let t = 128;
    let mut rows = vec![];
    for (names, [cols, inner]) in [
        (["k v: forward", "k v: back to the input", "k v: gradient"], [1024, 1024]),
        (["q: forward", "q: back to the input", "q: gradient"], [2048, 1024]),
        (["gate up: forward", "gate up: back to the input", "gate up: gradient"], [3072, 1024]),
        (["out: forward", "out: back to the input", "out: gradient"], [1024, 2048]),
        (["down: forward", "down: back to the input", "down: gradient"], [1024, 3072]),
        (["table: forward", "table: back to the input", "table: gradient"], [151_936, 1024]),
    ] {
        let (x, w, dc) = ([1, t, inner], [1, cols, inner], [1, t, cols]);
        for asked in [
            Asked::new(names[0], x, false, w, true),
            Asked::new(names[1], dc, false, w, false),
            Asked::new(names[2], dc, true, x, false),
        ] {
            rows.extend(asked.json(asked.measure(clock, &gpu, &[Way::Tiled, Way::Best]), Some(limits)));
        }
    }
    table(rows)
}

/// Who works next to whom? The engine's kernel for the matrix units three times. Every block does the same
/// work. In a line, the blocks are numbered row by row or column by column, and Metal starts them in this
/// order. In a plane, Metal gets to know what is beside and what is below, and chooses an order itself.
pub fn order(clock: &Clock, limits: &Limits) -> String {
    let (kernels, blocks) = (include_str!("../../src/kernels.metal"), include_str!("../../src/blocks.metal"));
    let plane = "uint3 at [[thread_position_in_grid]]) {\n";
    assert_eq!(blocks.matches(plane).count(), 1);
    let line = |place: &str| {
        let line = format!(
            "uint block [[threadgroup_position_in_grid]]) {{
    uint across = (p.cols + COLS - 1) / COLS, down = (p.rows + ROWS - 1) / ROWS;
    uint3 at = uint3({place}, 0);\n"
        );
        blocks.replace(plane, &line)
    };
    let mut rows = vec![];
    for (arranged, source, in_a_line) in [
        ("in a line, row by row", line("block % across * 32, block / across"), true),
        ("in a line, column by column", line("block / down * 32, block % down"), true),
        ("in a plane", blocks.to_string(), false),
    ] {
        let gpu = Gpu::with_sources(kernels, &source);
        assert!(gpu.no_units.is_none(), "{:?}", gpu.no_units);
        for (what, kernel, [r, c, inner], [flip_a, flip_b]) in [
            ("square", "matmul_blocks", [2048, 2048, 2048], [false, false]),
            ("table: forward", "matmul_blocks_b", [128, 151_936, 1024], [false, true]),
            ("table: gradient", "matmul_blocks_a", [151_936, 1024, 128], [true, false]),
            ("gate up: forward", "matmul_blocks_b", [128, 3072, 1024], [false, true]),
        ] {
            let numbers = |count: usize| gpu.tensor(&vec![0.5; count], [1, 1, count]);
            let (a, b, out) = (numbers(r * inner), numbers(inner * c), gpu.empty([1, r, c]));
            let [a_row, a_col] = if flip_a { [1, r] } else { [inner, 1] };
            let [b_row, b_col] = if flip_b { [1, inner] } else { [c, 1] };
            let params = [r, c, inner, a_row, a_col, r * inner, b_row, b_col, inner * c].map(|n| n as u32);
            let (across, down) = (c.div_ceil(32), r.div_ceil(16));
            let grid = if in_a_line { [32 * across * down, 1, 1] } else { [32 * across, down, 1] };
            let once = || {
                gpu.wait();
                gpu.seconds.set(0.0);
                gpu.run(kernel, &[&a, &b, &out], &params, grid);
                gpu.wait();
                operations([r, c, inner]) / gpu.seconds.get() / 1e9
            };
            let name = format!("{what} {arranged}");
            let runs = clock.runs(&name, once);
            once();
            let right = 0.25 * inner as f32;
            assert!(gpu.read(&out).iter().all(|&x| x == right), "{name}: a cell is wrong");
            rows.push(format!(
                "{{\"what\":{what:?},\"arranged\":{arranged:?},\"rows\":{r},\"cols\":{c},\"inner\":{inner},{}}}",
                describe(&name, limits, Rung::Units([16, 32], Real::Fp32), &runs)
            ));
        }
    }
    table(rows)
}

/// Few rows: where does which kernel win? This is what `choose` in src/product.rs is built on. No percentages:
/// between one row and many, neither limit alone is the right one.
pub fn few_rows(clock: &Clock) -> String {
    let gpu = Gpu::new();
    let mut all = vec![];
    for flip_b in [true, false] {
        for rows in [1, 2, 3, 4, 8, 16, 32] {
            let (cols, inner) = (1024, 1024);
            let name = format!("{rows} rows, B {}", if flip_b { "on its side" } else { "upright" });
            // The name is used until the program ends.
            let asked = Asked::new(name.leak(), [1, rows, inner], false, [1, 1024, 1024], flip_b);
            all.extend(asked.json(asked.measure(clock, &gpu, &[Way::Plain, Way::Tiled, Way::Best]), None));
            if rows == 1 && flip_b {
                // The matrix units on one row: the choice that was not made.
                let (a, b, c) =
                    (gpu.empty([1, 1, inner]), gpu.empty([1, cols, inner]), gpu.empty([1, 1, cols]));
                let runs = clock.runs("one row on the matrix units", || {
                    gpu.wait();
                    gpu.seconds.set(0.0);
                    for _ in 0..500 {
                        let params =
                            [1, cols, inner, inner, 1, inner, 1, inner, inner * cols].map(|n| n as u32);
                        gpu.run("matmul_blocks_b", &[&a, &b, &c], &params, [32 * cols.div_ceil(32), 1, 1]);
                    }
                    gpu.wait();
                    operations([1, cols, inner]) * 500.0 / gpu.seconds.get() / 1e9
                });
                println!("  one row on the matrix units: {:.1} GFLOPS", runs.median());
                all.push(format!("{{\"what\":\"1 rows, B on its side\",\"way\":\"Units\",{}}}", runs.json()));
            }
        }
    }
    table(all)
}

/// The weights of the small engine: a training step (64 poems of 64 characters), and one character.
pub fn small_engine(clock: &Clock) -> String {
    let gpu = Gpu::new();
    let mut rows = vec![];
    let (up, down, table_) = ([1, 256, 1024], [1, 1024, 256], [1, 4096, 256]);
    for (what, a, b, flip_b) in [
        ("training: q k v out", [1, 4096, 256], [1, 256, 256], false),
        ("training: up", [1, 4096, 256], up, false),
        ("training: down", [1, 4096, 1024], down, false),
        ("training: table", [1, 4096, 256], table_, true),
        ("writing: q k v out", [1, 1, 256], [1, 256, 256], false),
        ("writing: up", [1, 1, 256], up, false),
        ("writing: down", [1, 1, 1024], down, false),
        ("writing: table", [1, 1, 256], table_, true),
    ] {
        let asked = Asked::new(what, a, false, b, flip_b);
        rows.extend(asked.json(asked.measure(clock, &gpu, &[Way::Tiled, Way::Best]), None));
    }
    table(rows)
}
