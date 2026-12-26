//! The answers, prepared before the library. No strides, no graph, twice the precision: plain
//! lists of lists and the formulas as they stand on paper. It shares no code with the library.

pub type Matrix = Vec<Vec<f64>>;

pub fn build(rows: usize, cols: usize, cell: impl Fn(usize, usize) -> f64) -> Matrix {
    (0..rows).map(|i| (0..cols).map(|j| cell(i, j)).collect()).collect()
}

/// A small network that uses one table twice, as our engine does: W turns x into h, and the
/// same W, transposed, turns h back.
///   h = relu(x W + b),  z = h Wᵀ,  loss = mean of (z - x)²
/// Returns z, the loss, and the gradients of W and b, worked out by hand.
pub fn network(x: &Matrix, w: &Matrix, b: &Matrix) -> (Matrix, f64, Matrix, Matrix) {
    let (n, wide, narrow) = (x.len(), w.len(), w[0].len());
    let count = (n * wide) as f64;
    let before = build(n, narrow, |i, k| (0..wide).map(|j| x[i][j] * w[j][k]).sum::<f64>() + b[0][k]);
    let h = build(n, narrow, |i, k| before[i][k].max(0.0));
    let z = build(n, wide, |i, j| (0..narrow).map(|k| h[i][k] * w[j][k]).sum());
    let error = build(n, wide, |i, j| z[i][j] - x[i][j]);
    let loss = error.iter().flatten().map(|e| e * e).sum::<f64>() / count;

    // The slope of the loss for every cell of z, and then for every cell of h before relu.
    let dz = build(n, wide, |i, j| 2.0 * error[i][j] / count);
    let dh = build(n, narrow, |i, k| {
        let slope: f64 = (0..wide).map(|j| dz[i][j] * w[j][k]).sum();
        if before[i][k] > 0.0 { slope } else { 0.0 }
    });
    // W is used twice, so its gradient has two parts.
    let dw = build(wide, narrow, |j, k| (0..n).map(|i| x[i][j] * dh[i][k] + dz[i][j] * h[i][k]).sum());
    let db = build(1, narrow, |_, k| (0..n).map(|i| dh[i][k]).sum());
    (z, loss, dw, db)
}

/// The slope of any function by trying: a little up, a little down, for every number.
pub fn slope(x: &Matrix, step: f64, f: impl Fn(&Matrix) -> f64) -> Matrix {
    build(x.len(), x[0].len(), |i, j| {
        let nudged = |by: f64| {
            let mut x = x.clone();
            x[i][j] += by;
            f(&x)
        };
        (nudged(step) - nudged(-step)) / (2.0 * step)
    })
}
