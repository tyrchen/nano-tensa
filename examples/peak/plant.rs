//! Mistakes planted in the engine, one at a time. Each is a change to mixed.metal, or a scale left out. Which check
//! notices it? Every check of checks.rs runs on every spoiled engine.

use crate::checks::{CHECKS, SCALE, Setup};
use nano_tensa::gpu::Gpu;

const SOURCE: &str = include_str!("../../src/mixed.metal");

/// Its name, the text that becomes another, the scale of the loss, and the check that should notice.
pub struct Plant {
    pub name: &'static str,
    pub right: &'static str,
    pub wrong: &'static str,
    pub scale: f32,
    pub caught_by: &'static str,
}

/// A product that adds up 16 numbers at a time into a 16-bit sum, which it widens only at the end.
const SUM_IN_16_BITS: &str = r#"    auto cells = C.slice(col, row);
    constexpr auto piece = matmul2d_descriptor(ROWS, COLS, 16, FLIP_A, FLIP_B, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<piece, execution_simdgroup> step;
    using L = remove_addrspace_t<decltype(left)>;
    using T = remove_addrspace_t<decltype(top)>;
    auto sum = step.template get_destination_cooperative_tensor<L, T, N>();
    for (ushort i = 0; i < sum.get_capacity(); i++) sum[i] = 0;
    for (int k = 0; k < int(p.inner); k += 16) {
        auto l = FLIP_A ? A.slice(row, k) : A.slice(k, row);
        auto t = FLIP_B ? B.slice(k, col) : B.slice(col, k);
        step.run(l, t, sum);
    }
    device float* out = c + at.z * p.rows * p.cols;
    for (ushort i = 0; i < sum.get_capacity(); i++) {
        if (!sum.is_valid_element(i)) continue;
        auto cell = sum.get_multidimensional_index(i);
        uint r = row + cell[1], k = col + cell[0];
        if (r < p.rows && k < p.cols) out[r * p.cols + k] = float(sum[i]);
    }
    (void)cells;
}"#;

pub const PLANTS: [Plant; 6] = [
    Plant {
        name: "a product adds up in 16 bits",
        right: "    auto cells = C.slice(col, row);\n    product.run(left, top, cells);\n}",
        wrong: SUM_IN_16_BITS,
        scale: SCALE,
        caught_by: "sums_stay_32_bits",
    },
    Plant {
        name: "the length of all gradients is added up in 16 bits",
        right: "    float sum = 0;\n    for (uint i = group * CHUNK + at;",
        wrong: "    half sum = 0;\n    for (uint i = group * CHUNK + at;",
        scale: SCALE,
        caught_by: "length_of_all_gradients",
    },
    Plant {
        name: "FP16 without scaling the loss",
        right: "",
        wrong: "",
        scale: 1.0,
        caught_by: "small_gradients_survive",
    },
    Plant {
        name: "the scale is not taken back before cutting",
        right: "float length = sqrt(sum[0]) * p.grad_scale * p.unscale;",
        wrong: "float length = sqrt(sum[0]) * p.grad_scale;",
        scale: SCALE,
        caught_by: "scale_taken_back_before_cutting",
    },
    Plant {
        name: "the optimizer keeps its weights in 16 bits",
        right: "    w[i] = x;",
        wrong: "    w[i] = float(C(x));",
        scale: SCALE,
        caught_by: "weights_stay_32_bits",
    },
    Plant {
        name: "the copy is made from the weight before the step",
        right: "    w[i] = x;\n    if (COPY) copy[i] = C(x);",
        wrong: "    if (COPY) copy[i] = C(w[i]);\n    w[i] = x;",
        scale: SCALE,
        caught_by: "weights_stay_32_bits",
    },
];

/// The engine with one mistake: which checks fail, and what they say.
pub fn run(plant: &Plant) -> Vec<(&'static str, Result<String, String>)> {
    let mut gpu = Gpu::new();
    if !plant.right.is_empty() {
        assert_eq!(SOURCE.matches(plant.right).count(), 1, "{}: nothing to change", plant.name);
        gpu.replace_kernels(&SOURCE.replace(plant.right, plant.wrong))
            .unwrap_or_else(|e| panic!("{}: {e}", plant.name));
    }
    let setup = Setup { scale: plant.scale };
    CHECKS.iter().map(|(name, check)| (*name, check(&gpu, setup))).collect()
}
