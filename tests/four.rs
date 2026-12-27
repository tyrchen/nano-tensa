//! Weights in 4 bits: the packing, and the kernels that open them, against the same rounding in f64.

use nano_tensa::four::{GROUP, bf16, bytes, choose_scale, pack, squeeze, step};
use nano_tensa::gpu::Gpu;
use nano_tensa::tape::Tape;

fn numbers(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let next = |_| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.3
    };
    (0..count).map(next).collect()
}

/// What the squeezed bytes stand for, opened one weight at a time.
fn open(data: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let (steps, scales) = data.split_at(rows * cols / 2);
    let scale = |g: usize| f32::from_le_bytes([0, 0, scales[2 * g], scales[2 * g + 1]]);
    let open = |i: usize| ((steps[i / 2] >> (i % 2 * 4)) & 15) as f32 - 8.0;
    (0..rows * cols).map(|i| open(i) * scale(i / GROUP)).collect()
}

#[test]
fn two_steps_share_a_byte() {
    assert_eq!(pack(&[-8, 7, 0, -1]), [0xF0, 0x78]);
}

#[test]
fn a_scale_loses_at_most_half_a_step_when_nothing_is_cut_off() {
    let group = numbers(GROUP, 3);
    let largest = group.iter().fold(0.0f32, |most, &x| if x.abs() > most.abs() { x } else { most });
    let error =
        |scale: f32| -> f32 { group.iter().map(|&x| (x - step(x, scale) as f32 * scale).powi(2)).sum() };
    assert!(error(choose_scale(&group)) <= error(bf16(largest / -8.0)));
    assert_eq!(choose_scale(&[0.0; GROUP]), 0.0);
}

#[test]
fn the_kernels_open_what_was_squeezed() {
    let gpu = Gpu::new();
    for (rows, cols, inner) in
        [(1, 7, 32), (1, 40, 1024), (3, 33, 96), (8, 5, 64), (9, 64, 1056), (21, 130, 3072)]
    {
        let (a, b) = (numbers(rows * inner, 1), squeeze(&numbers(cols * inner, 2), inner));
        assert_eq!(b.len(), bytes(cols, inner));
        let weights = open(&b, cols, inner);
        let table = gpu.four(&b, [1, cols, inner]);
        let c = gpu.read(&gpu.matmul(&gpu.tensor(&a, [1, rows, inner]), false, &table, true));
        for (i, &got) in c.iter().enumerate() {
            let (row, line) = (&a[i / cols * inner..][..inner], &weights[i % cols * inner..][..inner]);
            let want: f64 = row.iter().zip(line).map(|(&x, &w)| x as f64 * w as f64).sum();
            let size: f64 = row.iter().zip(line).map(|(&x, &w)| (x as f64 * w as f64).abs()).sum();
            assert!(
                (got as f64 - want).abs() <= 1e-6 * size,
                "{rows}x{cols}x{inner} at {i}: {got}, not {want}"
            );
        }
    }
}

#[test]
#[should_panic(expected = "cannot be trained")]
fn the_way_back_is_refused() {
    let gpu = Gpu::new();
    let table = gpu.four(&squeeze(&numbers(64, 2), 32), [1, 2, 32]);
    let mut tape = Tape::new(&gpu);
    let (x, w) = (tape.input("x", &gpu.tensor(&[0.5; 32], [1, 1, 32])), tape.input("weight", &table));
    let y = tape.matmul(x, w, true);
    tape.backward(y, gpu.tensor(&[1.0; 2], [1, 1, 2]));
}
