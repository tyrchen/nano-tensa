//! Is every kernel right? Held against 64-bit sums, and then against itself with mistakes planted in it.

use crate::chip::Chip;
use crate::four::{Choice, Four, Order, PLAIN, Rung, allowed};
use crate::run::Lab;

/// Columns and inner. A round of 32 threads is 1,024 numbers: less, exactly one, several, and one and a bit.
const SIZES: [[usize; 2]; 8] =
    [[1, 32], [3, 64], [70, 1024], [40, 96], [5, 3072], [33, 2048], [130, 1056], [1, 1024]];

fn largest(lab: &Lab, rung: Rung) -> f64 {
    let mut most: f64 = 0.0;
    for shape @ [_, inner] in SIZES {
        // The order of the threads is only defined for whole rounds, and nobody takes half a piece.
        let piece = if let Rung::Any(choice) = rung { 8 * choice.words } else { 32 };
        if rung.order() == Order::InStep && inner % 1024 != 0 || inner % piece != 0 {
            continue;
        }
        // Two matrices, so that the second one does not begin at 0.
        let x = Four::with(lab.chip, rung.bits(), vec![shape; 2]);
        x.run(lab, rung, 1);
        most = most.max(x.error(rung, 1));
    }
    most
}

fn all() -> Vec<Rung> {
    let mut all = vec![
        Rung::OneWeight,
        Rung::SharedByte,
        Rung::WholeGroup,
        Rung::FourAtOnce,
        Rung::InStep,
        Rung::WholeNumbers,
        Rung::AtHand,
        Rung::Full32,
        Rung::Half16,
        Rung::Byte8,
    ];
    let choices = (0..4).map(|open| Choice { open, ..PLAIN });
    let choices = choices.chain([1, 2, 8].map(|words| Choice { words, ..PLAIN }));
    let choices = choices.chain([2, 4, 8].map(|rows| Choice { rows, ..PLAIN }));
    let choices = choices.chain([16, 8, 4].map(|threads| Choice { threads, ..PLAIN }));
    let choices = choices.chain([false, true].map(|in_step| Choice { half: true, in_step, ..PLAIN }));
    all.extend(choices.map(Rung::Any));
    all
}

/// What is wrong, the kernel that must fail, the place in it, and what it becomes.
type Mistake = (&'static str, Rung, &'static str, &'static str);

fn mistakes() -> Vec<Mistake> {
    let any = Rung::Any(PLAIN);
    vec![
        (
            "the two halves of a byte change places",
            Rung::OneWeight,
            ">> (k % 2 * 4) & 15",
            ">> (4 - k % 2 * 4) & 15",
        ),
        ("the steps are read from 0 to 15", Rung::OneWeight, "& 15) - 8;", "& 15);"),
        ("the scale of a neighbour group", Rung::OneWeight, "S[k / 32]", "S[k / 32 ^ 1]"),
        ("all rows take the scales of the first", Rung::OneWeight, " + (cell) * (p.inner / 32)", ""),
        (
            "the scales are looked for behind twice as many bytes",
            Rung::OneWeight,
            "p.cols * p.inner / 2)",
            "p.cols * p.inner)",
        ),
        ("a scale for every byte, not for 16", Rung::SharedByte, "widen(S[i / 16])", "widen(S[i / 32])"),
        (
            "every thread opens the first group",
            Rung::WholeGroup,
            "((device const uint4*)B)[g];\n        float part",
            "((device const uint4*)B)[lane];\n        float part",
        ),
        (
            "nobody shifts the upper halves down",
            any,
            "open_four(piece[from + j], 4, scaled)",
            "open_four(piece[from + j], 0, scaled)",
        ),
        ("the upper halves belong to the same four numbers", any, "uint far = 4;", "uint far = 0;"),
        ("the mask lets a fifth bit through", any, "word >> high & 0x0F0F0F0F", "word >> high & 0x1F1F1F1F"),
        ("nobody adds up the threads", any, "sum[r] = simd_sum(sum[r]);", ""),
        (
            "weights in step, x is read as if they were neighbours",
            Rung::InStep,
            "a + (g - lane) * 8 + lane",
            "a + g * 8",
        ),
        ("the second round begins at the first again", Rung::InStep, "a + (g - lane) * 8 + lane", "a + lane"),
    ]
}

/// Returns what goes into film/decode.json.
pub fn check(chip: &Chip) -> String {
    let mut lab = Lab::new(chip);
    let mut rows = vec![];
    for rung in all() {
        let error = largest(&lab, rung);
        println!("  {:<48} largest error {error:.1e}", rung.name());
        assert!(error < allowed(rung), "{} is wrong", rung.name());
        rows.push(format!(
            "{{\"kernel\":{:?},\"largest_error\":{error:.2e},\"allowed\":{:e}}}",
            rung.name(),
            allowed(rung)
        ));
    }
    let mut planted = vec![];
    for (what, rung, right, wrong) in mistakes() {
        lab = Lab::new(chip);
        lab.spoil = Some([right, wrong]);
        let error = largest(&lab, rung);
        println!("  planted: {what}: error {error:.1e}");
        assert!(error >= allowed(rung), "not caught: {what}");
        let error = if error.is_finite() { format!("{error:.2e}") } else { "null".into() };
        planted
            .push(format!("{{\"mistake\":{what:?},\"kernel\":{:?},\"largest_error\":{error}}}", rung.name()));
    }
    format!(
        "\"checked\":{{\"error\":\"largest |cell - exact| as a share of the sum of |a b|\",\"sizes\":{SIZES:?},\n\"kernels\":[\n{}],\n\"planted\":[\n{}]}}",
        rows.join(",\n"),
        planted.join(",\n")
    )
}
