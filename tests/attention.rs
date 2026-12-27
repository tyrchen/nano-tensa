//! Attention without the table of scores: against the definition in 64 bits, forward and back, and the cache that
//! grows in place.

use nano_tensa::attention::{Attention, FEW, Place, SHORT, Way, append, backward, choose, forward};
use nano_tensa::data::Rng;
use nano_tensa::gpu::{Gpu, Tensor};

/// Stacks of keys, heads that share one, rows of a head, characters before them, numbers in a key.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    stacks: usize,
    heads: usize,
    chars: usize,
    start: usize,
    width: usize,
}

struct Case {
    sizes: Sizes,
    /// q, k, v and the gradient that comes back.
    inputs: [Vec<f32>; 4],
}

/// The mixed values, and the gradients of q, k and v.
struct Right {
    y: Vec<f64>,
    gradients: [Vec<f64>; 3],
}

impl Case {
    /// `loud` stretches the scores: at 20 one key takes almost everything, and exp of a bare score would overflow.
    fn new(sizes: Sizes, loud: f32) -> Case {
        let Sizes { stacks, heads, chars, start, width } = sizes;
        let mut rng = Rng(7);
        let mut random = |count: usize| -> Vec<f32> { (0..count).map(|_| rng.normal()).collect() };
        let (rows, seen) = (stacks * heads * chars, stacks * (start + chars));
        let q = random(rows * width).iter().map(|x| x * loud).collect();
        Case { sizes, inputs: [q, random(seen * width), random(seen * width), random(rows * width)] }
    }

    fn shapes(&self) -> [[usize; 3]; 4] {
        let Sizes { stacks, heads, chars, start, width } = self.sizes;
        let (rows, seen) = ([stacks, heads * chars, width], [stacks, start + chars, width]);
        [rows, seen, seen, rows]
    }

    fn place(&self) -> Place {
        Place { start: self.sizes.start, chars: self.sizes.chars }
    }

    /// The definition, word for word, with the table.
    fn right(&self) -> Right {
        let Sizes { stacks, heads, chars, start, width } = self.sizes;
        let [q, k, v, dy] = self.inputs.each_ref().map(|x| x.iter().map(|&x| x as f64).collect::<Vec<f64>>());
        let scale = (width as f64).powf(-0.5);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let mut y = vec![0.0; q.len()];
        let mut gradients = [&q, &k, &v].map(|x| vec![0.0; x.len()]);
        for row in 0..stacks * heads * chars {
            let mine = row * width..(row + 1) * width;
            let first = row / chars / heads * (start + chars);
            let key = |j: usize| (first + j) * width..(first + j + 1) * width;
            let visible = 0..start + row % chars + 1;
            let scores: Vec<f64> = visible.map(|j| dot(&q[mine.clone()], &k[key(j)]) * scale).collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let sum: f64 = scores.iter().map(|s| (s - top).exp()).sum();
            let shares: Vec<f64> = scores.iter().map(|s| (s - top).exp() / sum).collect();
            let add = |to: &mut [f64], times: f64, x: &[f64]| {
                to.iter_mut().zip(x).for_each(|(y, x)| *y += times * x)
            };
            shares.iter().enumerate().for_each(|(j, share)| add(&mut y[mine.clone()], *share, &v[key(j)]));
            let middle = dot(&dy[mine.clone()], &y[mine.clone()]);
            for (j, share) in shares.iter().enumerate() {
                let pull = share * (dot(&dy[mine.clone()], &v[key(j)]) - middle) * scale;
                add(&mut gradients[0][mine.clone()], pull, &k[key(j)]);
                add(&mut gradients[1][key(j)], pull, &q[mine.clone()]);
                add(&mut gradients[2][key(j)], *share, &dy[mine.clone()]);
            }
        }
        Right { y, gradients }
    }

    fn on(&self, gpu: &Gpu) -> [Tensor; 4] {
        let shapes = self.shapes();
        [0, 1, 2, 3].map(|i| gpu.tensor(&self.inputs[i], shapes[i]))
    }
}

/// `loud` is about the largest number that went in: where everything cancels out, rounding still follows it.
fn close(what: &str, loud: f32, got: &[f32], right: &[f64]) {
    assert_eq!(got.len(), right.len());
    let largest = right.iter().fold(loud as f64, |most, x| most.max(x.abs()));
    for (i, (got, right)) in got.iter().zip(right).enumerate() {
        assert!((*got as f64 - right).abs() <= 2e-5 * largest, "{what}, number {i}: {got}, not {right}");
    }
}

fn sizes([stacks, heads, chars, start, width]: [usize; 5]) -> Sizes {
    Sizes { stacks, heads, chars, start, width }
}

fn units(gpu: &Gpu) -> bool {
    if gpu.no_units.is_some() {
        println!("skipped: this Mac has no matrix units, and the engine uses the table for many rows");
    }
    gpu.no_units.is_none()
}

#[test]
fn a_few_rows_match_the_definition() {
    let gpu = Gpu::new();
    // The width of the open model and of the small one, and one that keeps only three threads busy.
    for shape in
        [[8, 2, 1, 0, 128], [8, 2, 1, 1024, 128], [4, 1, 1, 14, 64], [2, 2, 4, 30, 12], [3, 1, 40, 0, 128]]
    {
        for loud in [1.0, 20.0] {
            let case = Case::new(sizes(shape), loud);
            let [q, k, v, _] = case.on(&gpu);
            let [y, _] = forward(&gpu, Way::Row, [&q, &k, &v], case.place());
            close(&format!("{shape:?}, loud {loud}"), loud, &gpu.read(&y), &case.right().y);
        }
    }
}

/// Lengths around the edges of a block, 16 x 64.
const MANY: [[usize; 5]; 9] = [
    [2, 2, 1, 0, 128],
    [2, 2, 15, 0, 128],
    [2, 1, 16, 0, 128],
    [1, 2, 17, 0, 64],
    [2, 2, 64, 0, 12],
    [1, 2, 65, 0, 128],
    [1, 1, 200, 0, 128],
    [2, 2, 21, 50, 128],
    [1, 2, 5, 128, 64],
];

#[test]
fn many_rows_match_the_definition() {
    let gpu = Gpu::new();
    if !units(&gpu) {
        return;
    }
    for shape in MANY {
        for loud in [1.0, 20.0] {
            let case = Case::new(sizes(shape), loud);
            let [q, k, v, _] = case.on(&gpu);
            let [y, _] = forward(&gpu, Way::Blocks, [&q, &k, &v], case.place());
            close(&format!("{shape:?}, loud {loud}"), loud, &gpu.read(&y), &case.right().y);
        }
    }
}

/// Whichever kernel went forward: both keep the same two numbers.
#[test]
fn the_way_back_matches_the_definition() {
    let gpu = Gpu::new();
    if !units(&gpu) {
        return;
    }
    for shape in MANY.into_iter().filter(|shape| shape[3] == 0) {
        for (loud, way) in [(1.0, Way::Blocks), (20.0, Way::Blocks), (1.0, Way::Row)] {
            let case = Case::new(sizes(shape), loud);
            let [q, k, v, dy] = case.on(&gpu);
            let [y, kept] = forward(&gpu, way, [&q, &k, &v], case.place());
            let got = backward(&gpu, [&q, &k, &v], [&y, &kept], &dy, case.place());
            for ((name, got), right) in ["dq", "dk", "dv"].iter().zip(&got).zip(&case.right().gradients) {
                close(&format!("{name} of {shape:?}, loud {loud}, {way:?}"), loud, &gpu.read(got), right);
            }
        }
    }
}

/// The formulas above could be wrong in the same way as the kernels. Nudging an input knows no formula.
#[test]
fn the_way_back_matches_a_nudge() {
    let gpu = Gpu::new();
    if !units(&gpu) {
        return;
    }
    let mut case = Case::new(sizes([2, 2, 19, 0, 12]), 1.0);
    let [q, k, v, dy] = case.on(&gpu);
    let [y, kept] = forward(&gpu, Way::Blocks, [&q, &k, &v], case.place());
    let got = backward(&gpu, [&q, &k, &v], [&y, &kept], &dy, case.place()).map(|x| gpu.read(&x));
    let mut rng = Rng(3);
    for (which, got) in got.iter().enumerate() {
        for _ in 0..60 {
            let at = rng.next_u64() as usize % got.len();
            let old = case.inputs[which][at];
            let mut loss = |x: f32| -> f64 {
                case.inputs[which][at] = x;
                case.right().y.iter().zip(&case.inputs[3]).map(|(y, dy)| y * *dy as f64).sum()
            };
            let (up, down) = (old + 1e-2, old - 1e-2);
            let slope = (loss(up) - loss(down)) / (up as f64 - down as f64);
            loss(old);
            assert!(
                (got[at] as f64 - slope).abs() < 1e-3,
                "input {which}, number {at}: {}, not {slope}",
                got[at]
            );
        }
    }
}

/// One character after the other in a cache that grows, against all of them at once. The memory must not move while
/// there is room, and the old rows must stay as they were.
#[test]
fn a_cache_grows_in_place() {
    let gpu = Gpu::new();
    let (cols, stack) = (8, 3);
    let row =
        |z: usize, j: usize| -> Vec<f32> { (0..cols).map(|c| (z * 10_000 + j * 10 + c) as f32).collect() };
    let rows = |from: usize, count: usize| -> Tensor {
        let data: Vec<f32> =
            (0..stack).flat_map(|z| (from..from + count).flat_map(move |j| row(z, j))).collect();
        gpu.tensor(&data, [stack, count, cols])
    };
    let mut cache = rows(0, 5);
    let mut moves = 0;
    for piece in [1, 1, 249, 1, 1, 300, 2] {
        let before = cache.stride();
        cache = append(&gpu, &cache, &rows(cache.shape[1], piece));
        moves += usize::from(cache.stride() != before);
        // Read it through the eyes of attention: every key as it lies in memory.
        let eye: Vec<f32> = (0..cols * cols).map(|i| f32::from(i % (cols + 1) == 0)).collect();
        let eye = gpu.tensor(&[&eye[..]; 3].concat(), [stack, cols, cols]);
        let seen = gpu.read(&gpu.matmul(&eye, false, &cache, true));
        for z in 0..stack {
            for j in 0..cache.shape[1] {
                let got: Vec<f32> = (0..cols).map(|c| seen[(z * cols + c) * cache.shape[1] + j]).collect();
                assert_eq!(got, row(z, j), "stack {z}, row {j} of {}", cache.shape[1]);
            }
        }
    }
    assert_eq!((cache.shape[1], moves), (560, 3), "256, 512 and 768 characters of room");
}

#[test]
fn the_shape_chooses_the_way() {
    let best = |units, shape| choose(Attention::Best, units, shape);
    // Writing, with either model.
    assert_eq!(best(true, [1, 1025, 128]), Way::Row);
    assert_eq!(best(false, [1, 1025, 128]), Way::Row);
    assert_eq!(best(true, [1, 20, 64]), Way::Row);
    // Reading a piece of text into a cache; training on a short text, and on a long one.
    assert_eq!(best(true, [24, 1025, 128]), Way::Blocks);
    assert_eq!(best(true, [SHORT, SHORT, 128]), Way::Table);
    assert_eq!(best(true, [SHORT + 1, SHORT + 1, 128]), Way::Blocks);
    // Without the matrix units, and with a width no kernel was written for.
    assert_eq!(best(false, [FEW + 1, 2048, 128]), Way::Table);
    assert_eq!(best(true, [1, 9, 30]), Way::Table);
    // Asked for one way only.
    assert_eq!(choose(Attention::Table, true, [1, 1025, 128]), Way::Table);
    assert_eq!(choose(Attention::Stream, true, [64, 64, 64]), Way::Blocks);
}
