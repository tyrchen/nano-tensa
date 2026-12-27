//! What the small steps mean, in 64 bits and one number at a time. tests/fuse.rs uses it too.

/// The definitions. b may be a single row.
pub fn define(name: &str, a: &[f64], b: &[f64], cols: usize) -> Vec<f64> {
    let each = |f: &dyn Fn(f64, f64) -> f64| {
        let b = |i: usize| if b.is_empty() { 0.0 } else { b[i % b.len()] };
        a.iter().enumerate().map(|(i, &a)| f(a, b(i))).collect::<Vec<f64>>()
    };
    let open = |a: f64| 1.0 / (1.0 + (-a).exp());
    match name {
        "add" => each(&|a, b| a + b),
        "multiply" => each(&|a, b| a * b),
        "relu" => each(&|a, _| a.max(0.0)),
        "relu_back" => each(&|a, b| if a > 0.0 { b } else { 0.0 }),
        "silu" => each(&|a, _| a * open(a)),
        "silu_back" => each(&|a, b| b * (open(a) + a * open(a) * (1.0 - open(a)))),
        "rmsnorm" | "rmsnorm_back" => {
            let mut y = vec![];
            for (row, x) in a.chunks(cols).enumerate() {
                let scale = (x.iter().map(|x| x * x).sum::<f64>() / cols as f64 + 1e-6).powf(-0.5);
                if name == "rmsnorm" {
                    y.extend(x.iter().map(|x| x * scale));
                } else {
                    let dy = &b[row * cols..(row + 1) * cols];
                    let dot: f64 = x.iter().zip(dy).map(|(x, dy)| x * dy).sum();
                    y.extend(
                        x.iter().zip(dy).map(|(x, dy)| scale * (dy - x * dot * scale * scale / cols as f64)),
                    );
                }
            }
            y
        }
        _ => panic!("{name}"),
    }
}
