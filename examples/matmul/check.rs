//! Is every kernel right? Each is compared with sums in 64 bits, also for sizes that no tile divides, and
//! then the check itself is tested: mistakes are planted, and every one of them must be caught.

use crate::chip::Chip;
use crate::one::{self, One, OneRow};
use crate::run::{Lab, Product, Real, Rung};

/// The largest error allowed, as a share of what was added up. One FP32 rounding is 6e-8.
const ALLOWED: f64 = 1e-6;

/// Rows, columns, inner. No tile divides them all, some are smaller than any tile, some fit exactly.
const SIZES: [[usize; 3]; 9] = [
    [1, 1, 1],
    [3, 5, 7],
    [4, 4, 4],
    [16, 32, 8],
    [17, 33, 21],
    [15, 31, 130],
    [64, 64, 64],
    [48, 65, 40],
    [130, 100, 67],
];
/// Columns, inner.
const ONE_ROW_SIZES: [[usize; 2]; 7] =
    [[1, 1], [3, 3], [33, 131], [40, 256], [64, 1024], [259, 1027], [1024, 128]];

pub fn rungs() -> Vec<Rung> {
    let mut all = vec![Rung::Loops, Rung::FourCells];
    all.extend(crate::many::TILES.map(Rung::Tile));
    all.extend(crate::many::GROUPS.map(Rung::Group));
    for real in [Real::Fp32, Real::Fp16, Real::Bf16] {
        all.extend(crate::many::UNITS.map(|cells| Rung::Units(cells, real)));
    }
    all
}

/// The largest error over all sizes.
fn many_rows(lab: &Lab, rung: Rung) -> f64 {
    let error = |sizes| {
        let x = Product::random(lab.chip, sizes, rung.real());
        lab.product(rung, &x, false, 1);
        x.error(None)
    };
    SIZES.into_iter().map(error).fold(0.0, f64::max)
}

fn one_row(lab: &Lab, rung: OneRow) -> f64 {
    let error = |[cols, inner]: [usize; 2]| {
        let x = One::random(lab.chip, cols, inner, cols);
        x.run(lab, rung, 1);
        x.error(0)
    };
    ONE_ROW_SIZES.into_iter().map(error).fold(0.0, f64::max)
}

enum Where {
    Many(Rung),
    One(OneRow),
}
use Where::{Many, One as Row};

/// What is wrong, the place in the kernel, what it becomes, and the kernel that must then fail.
fn mistakes() -> Vec<(&'static str, [&'static str; 2], Where)> {
    let units = Rung::Units([16, 32], Real::Fp32);
    let shared = OneRow::Shared { threads: 32, width: 4, rows: 1 };
    vec![
        (
            "loops: B is read as if it lay on its side",
            ["b[(k & p.near) * p.cols + col]", "b[col * p.inner + (k & p.near)]"],
            Many(Rung::Loops),
        ),
        (
            "tile: the next row of A begins at the wrong place",
            ["A + r * p.inner + (k & p.near)", "A + r * p.cols + (k & p.near)"],
            Many(Rung::Tile([4, 4])),
        ),
        (
            "tile: the same row of B four times",
            ["((k + i) & p.near) * p.cols", "(k & p.near) * p.cols"],
            Many(Rung::Tile([4, 4])),
        ),
        (
            "tile: the sum is replaced, not continued",
            ["sum[r][j] += left[r][i] * top[j]", "sum[r][j] = left[r][i] * top[j]"],
            Many(Rung::Tile([4, 4])),
        ),
        (
            "group: A and B change places",
            ["sum[i][j], left[i], top[j], sum[i][j]", "sum[i][j], top[j], left[i], sum[i][j]"],
            Many(Rung::Group([16, 32])),
        ),
        (
            "group: B begins at a tile of 8, not at 8T",
            ["b + at.x * 8 * T", "b + at.x * 8"],
            Many(Rung::Group([16, 32])),
        ),
        (
            "units: rows and columns of the place change places",
            ["C.slice(col, row)", "C.slice(row, col)"],
            Many(units),
        ),
        (
            "units: the size of A is given rows first",
            ["A(a, Size(p.inner, p.rows))", "A(a, Size(p.rows, p.inner))"],
            Many(units),
        ),
        (
            "one row: only every second group of four",
            [
                "for (uint i = me; i < p.inner / 4; i += THREADS)",
                "for (uint i = me; i < p.inner / 4; i += 2 * THREADS)",
            ],
            Row(shared),
        ),
        (
            "one row: the last numbers are forgotten",
            ["uint rest = p.inner / 4 * 4;", "uint rest = p.inner;"],
            Row(shared),
        ),
        ("one row: nobody adds up the threads", ["sum[r] = simd_sum(sum[r]);", ""], Row(shared)),
    ]
}

/// Returns what goes into film/matmul.json.
pub fn check(chip: &Chip) -> String {
    let mut lab = Lab::new(chip);
    let mut rows = vec![];
    for rung in rungs() {
        let error = many_rows(&lab, rung);
        println!("  {:<18} largest error {error:.1e}", rung.name());
        assert!(error < ALLOWED, "{} is wrong", rung.name());
        rows.push(format!("{{\"kernel\":{:?},\"largest_error\":{error:.2e}}}", rung.name()));
    }
    for rung in one::rungs() {
        let error = one_row(&lab, rung);
        println!("  {:<18} largest error {error:.1e}", rung.name());
        assert!(error < ALLOWED, "{} is wrong", rung.name());
        rows.push(format!("{{\"kernel\":{:?},\"largest_error\":{error:.2e}}}", rung.name()));
    }
    let mut planted = vec![];
    let mut caught = |what: &str, error: f64| {
        println!("  planted: {what}: error {error:.1e}");
        assert!(error >= ALLOWED, "not caught: {what}");
        let error = if error.is_finite() { format!("{error:.2e}") } else { "null".into() };
        planted.push(format!("{{\"mistake\":{what:?},\"largest_error\":{error}}}"));
    };
    for (what, [right, wrong], place) in mistakes() {
        let mut lab = Lab::new(chip);
        lab.spoil = Some([right, wrong]);
        caught(
            what,
            match place {
                Many(rung) => many_rows(&lab, rung),
                Row(rung) => one_row(&lab, rung),
            },
        );
    }
    lab.forget_edges = true;
    caught("the cells beyond the last whole tile are forgotten", many_rows(&lab, Rung::Tile([4, 4])));
    format!(
        "\"checked\":{{\"error\":\"largest |cell - exact| as a share of the sum of |a b|\",\"allowed\":{ALLOWED:e},\"sizes\":{SIZES:?},\"one_row_sizes\":{ONE_ROW_SIZES:?},\n\"kernels\":[\n{}],\n\"planted\":[\n{}]}}",
        rows.join(",\n"),
        planted.join(",\n")
    )
}
