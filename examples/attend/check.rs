//! Is every kernel right? Held against 64-bit sums, and then against itself with mistakes planted in it.

use crate::chip::Chip;
use crate::row::{self, Cache, Many, Real};
use crate::send::Lab;
use crate::text::{self, Text};

const ALLOWED: f64 = 1e-4;
/// Numbers of 16 bits are rounded in the cache, and the definition is given the same rounded ones.
const LOUD: [f32; 2] = [1.0, 20.0];
const SEEN: [usize; 5] = [1, 5, 65, 200, 1025];
const CHARS: [usize; 4] = [1, 17, 64, 150];

fn many(groups: usize, teams: usize, together: bool, at_once: usize) -> row::Rung {
    row::Rung::Many(Many { groups, teams, together, at_once, ..row::PLAIN })
}

pub fn rows() -> Vec<row::Rung> {
    let mut rungs = vec![row::Rung::Table, row::Rung::OneThread];
    rungs.extend([1, 2, 4, 8, 16, 32].map(|groups| many(groups, 1, false, 1)));
    rungs.push(row::Rung::Engine);
    rungs.extend([many(1, 16, false, 1), many(4, 4, false, 1), many(16, 1, true, 1)]);
    rungs.extend([many(16, 1, false, 4), many(16, 1, true, 4)]);
    let best = Many { groups: 16, ..row::PLAIN };
    rungs.push(row::Rung::Many(Many { side_by_side: true, ..best }));
    rungs.push(row::Rung::Many(Many { side_by_side: true, together: true, at_once: 4, ..best }));
    rungs.push(row::Rung::Many(Many { real: Real::Fp16, ..best }));
    rungs.push(row::Rung::Many(Many { real: Real::Bf16, ..best }));
    rungs
}

pub fn texts() -> Vec<text::Rung> {
    use text::Rung::{Registers, Row, Shared, Table, WideTable};
    let shared = [[16, 32], [16, 64], [32, 64]].map(Shared);
    let registers = [[16, 32], [16, 64], [16, 128], [32, 32], [32, 64]].map(Registers);
    [&[Table, WideTable, Row][..], &shared, &registers].concat()
}

fn error_of_row(lab: &Lab, rung: row::Rung) -> f64 {
    let mut worst = 0.0f64;
    for seen in SEEN {
        for loud in LOUD {
            // Two layers, so that the second one has to find its own cache.
            let cache = Cache::new(lab.chip, seen, 2, rung.many(), loud);
            cache.run(lab, rung, 1);
            worst = worst.max(cache.error());
        }
    }
    worst
}

fn error_of_text(rung: text::Rung, spoil: Option<[&str; 2]>) -> [f64; 4] {
    let gpu = rung.gpu(spoil);
    let mut worst = [0.0f64; 4];
    for chars in CHARS {
        for loud in LOUD {
            let errors = Text::random(&gpu, chars, loud).errors(&gpu, rung);
            (0..4).for_each(|i| worst[i] = worst[i].max(errors[i]));
        }
    }
    worst
}

/// What is wrong, the place in the kernel, and what it becomes.
type Mistake = (&'static str, &'static str, &'static str);

const IN_A_ROW: [Mistake; 8] = [
    (
        "what was added before a larger score does not shrink",
        "mixed = mixed * shrink + share * value;",
        "mixed = mixed + share * value;",
    ),
    (
        "the sum does not shrink",
        "sum = sum * shrink + share;\n        mixed",
        "sum = sum + share;\n        mixed",
    ),
    (
        "the largest score is forgotten",
        "        top = higher;\n    }\n\n    // Every",
        "    }\n\n    // Every",
    ),
    ("the scores are not scaled", "[place]) * p.scale : 0;", "[place]) : 0;"),
    (
        "the last key is not looked at",
        "p.start + row % p.chars + 1, p.seen)",
        "p.start + row % p.chars, p.seen)",
    ),
    ("the second stack asks the keys of the first", "(k + stack * p.stride) + place", "(k) + place"),
    (
        "the pieces are added without the same largest score",
        "mixed += pieces[g * 32 + lane] * shrink;",
        "mixed += pieces[g * 32 + lane];",
    ),
    ("nobody adds up the threads of a score", "simd_sum(dot(question, key))", "dot(question, key)"),
];

const IN_A_TEXT: [Mistake; 10] = [
    (
        "a question sees one key too many",
        "j < p.seen && j <= p.start + first + cell[1];",
        "j < p.seen && j <= p.start + first + cell[1] + 1;",
    ),
    (
        "what was mixed before a larger score does not shrink",
        "if (mixed.is_valid_element(i)) mixed[i] *= shrinks[mixed.get_multidimensional_index(i)[1]];\n        }\n        simdgroup_barrier(mem_flags::mem_threadgroup);\n        mix",
        "        }\n        simdgroup_barrier(mem_flags::mem_threadgroup);\n        mix",
    ),
    (
        "every block starts the largest score anew",
        "higher[i] = max(higher[i], top[i]);",
        "higher[i] = higher[i];",
    ),
    (
        "the way back forgets the sum",
        "exp(scores[i] * p.scale - row_kept.top) / row_kept.sum : 0;",
        "exp(scores[i] * p.scale - row_kept.top) : 0;",
    ),
    ("the way back forgets dy . y", "share * (pulls[i] - dot_y[r]) * p.scale", "share * pulls[i] * p.scale"),
    (
        "the gradient of a score is not scaled",
        "share * (pulls[i] - dots[row]) * p.scale",
        "share * (pulls[i] - dots[row])",
    ),
    (
        "a key hears from questions that never saw it",
        "r < p.chars && j < p.chars && j <= r;",
        "r < p.chars && j < p.chars;",
    ),
    (
        "a key hears from the first head only",
        "head < (at.y + 1) * p.heads; head++",
        "head < at.y * p.heads + 1; head++",
    ),
    (
        "the blocks of a column start one too late",
        "uint from = first / COLS * COLS;",
        "uint from = (first / COLS + 1) * COLS;",
    ),
    (
        "a value collects the pulls, not the shares",
        "mix(scores, dY, from, mixed_v);",
        "mix(pulls, dY, from, mixed_v);",
    ),
];

fn number(error: f64) -> String {
    if error.is_finite() { format!("{error:.2e}") } else { "null".into() }
}

/// Returns what goes into film/attend.json.
pub fn check(chip: &Chip) -> String {
    let (mut kernels, mut planted) = (vec![], vec![]);
    let lab = Lab::new(chip);
    for rung in rows() {
        let error = error_of_row(&lab, rung);
        println!("  one row: {:<48} largest error {error:.1e}", rung.name());
        assert!(error < ALLOWED, "{} is wrong", rung.name());
        kernels.push(format!("{{\"one_row\":{:?},\"largest_error\":{error:.2e}}}", rung.name()));
    }
    for rung in texts() {
        let errors = error_of_text(rung, None);
        println!(
            "  a text:  {:<48} y dq dk dv {}",
            rung.name(),
            errors.map(|e| format!("{e:.1e}")).join(" ")
        );
        assert!(errors.iter().all(|&error| error < ALLOWED), "{} is wrong", rung.name());
        let list = errors.map(|error| format!("{error:.2e}")).join(",");
        kernels.push(format!("{{\"text\":{:?},\"largest_errors\":[{list}]}}", rung.name()));
    }
    for (what, right, wrong) in IN_A_ROW {
        let mut lab = Lab::new(chip);
        lab.spoil = Some([right, wrong]);
        let error = error_of_row(&lab, row::Rung::Engine);
        println!("  planted, one row: {what}: error {error:.1e}");
        assert!(error >= ALLOWED, "not caught: {what}");
        planted.push(format!("{{\"one_row\":{what:?},\"largest_error\":{}}}", number(error)));
    }
    for (what, right, wrong) in IN_A_TEXT {
        let errors = error_of_text(text::Rung::Registers([16, 64]), Some([right, wrong]));
        println!("  planted, a text:  {what}: {}", errors.map(|e| format!("{e:.1e}")).join(" "));
        assert!(errors.iter().any(|&error| error >= ALLOWED), "not caught: {what}");
        planted.push(format!("{{\"text\":{what:?},\"largest_errors\":[{}]}}", errors.map(number).join(",")));
    }
    format!(
        "\"checked\":{{\"error\":\"against 64 bits; one row: as a share of what is added up, a text: of the largest number of y, dq, dk, dv\",\"allowed\":{ALLOWED:e},\"seen\":{SEEN:?},\"characters\":{CHARS:?},\"scores_times\":{LOUD:?},\n\"kernels\":[\n{}],\n\"planted\":[\n{}]}}",
        kernels.join(",\n"),
        planted.join(",\n")
    )
}
