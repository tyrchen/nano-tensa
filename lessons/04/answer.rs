//! The checks. Blanks 1 and 2 judge calculating, blanks 3 and 4 judge reading. Read TASK.md first.
//! A check returns if all is well and complains with `same` if not.

use crate::machines::{Calculator, Engine, Matrix, characters, numbers, same, turned};

// ---------- 1: the slow answer ----------

/// A x B, so plain that a glance shows it is right.
pub fn times(a: &Matrix, b: &Matrix) -> Matrix {
    // >>> 第 1 处(上):三层循环
    let mut c = vec![vec![0.0; b[0].len()]; a.len()];
    for i in 0..a.len() {
        for j in 0..b[0].len() {
            for k in 0..b.len() {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    c
    // <<<
}

/// Does the machine multiply like the loops, with B as it lies and with B flipped?
pub fn check_product(machine: &dyn Calculator) {
    // >>> 第 1 处(下):挑几个矩阵,和 times 比
    for [n, m, k] in [[2, 3, 5], [8, 4, 12]] {
        let (a, b, lying) = (numbers(1, n, m), numbers(2, m, k), numbers(3, k, m));
        same("A x B", &machine.times(&a, &b, false), &times(&a, &b), 1e-5);
        same("A x Bᵀ", &machine.times(&a, &lying, true), &times(&a, &turned(&lying)), 1e-5);
    }
    // <<<
}

/// The loss of the small network once more, built on your slow product.
pub fn slow_loss(x: &Matrix, w: &Matrix, b: &Matrix) -> f64 {
    let mut h = times(x, w);
    h.iter_mut().for_each(|row| row.iter_mut().zip(&b[0]).for_each(|(h, b)| *h = (*h + b).max(0.0)));
    let z = times(&h, &turned(w));
    let errors = z.iter().flatten().zip(x.iter().flatten()).map(|(z, x)| (z - x) * (z - x));
    errors.sum::<f64>() / (x.len() * x[0].len()) as f64
}

// ---------- 2: nudging ----------

/// Are the slopes right that the machine finds by walking backward?
pub fn check_slopes(machine: &dyn Calculator) {
    // >>> 第 2 处:把每个数往上、往下各挪一点,量出坡度,再和 machine.slopes 比
    let step = 1e-4;
    let nudge = |at: &Matrix, loss: &dyn Fn(&Matrix) -> f64| -> Matrix {
        let mut slopes = at.clone();
        for i in 0..at.len() {
            for j in 0..at[0].len() {
                let [up, down] = [step, -step].map(|by| {
                    let mut nudged = at.clone();
                    nudged[i][j] += by;
                    loss(&nudged)
                });
                slopes[i][j] = (up - down) / (2.0 * step);
            }
        }
        slopes
    };
    let (x, w, b) = (numbers(4, 4, 3), numbers(5, 3, 3), numbers(6, 1, 3));
    let [dw, db] = machine.slopes(&x, &w, &b);
    same("W 的坡度", &dw, &nudge(&w, &|w| slow_loss(&x, w, &b)), 1e-4);
    same("b 的坡度", &db, &nudge(&b, &|b| slow_loss(&x, &w, b)), 1e-4);
    // <<<
}

// ---------- 3: one character at a time ----------

/// Read texts side by side the way writing does: three characters at once, then one by one. For each
/// text: the scores after every character.
pub fn one_by_one(engine: &Engine, texts: &[&[u32]]) -> Vec<Matrix> {
    // >>> 第 3 处(上):先读开头三个字,再一个字一个字读,把每一步的分数接起来
    let mut reading = engine.start();
    let piece = |from: usize, to: usize| texts.iter().map(|t| &t[from..to]).collect::<Vec<_>>();
    let mut scores = reading.read(&piece(0, 3));
    for i in 3..texts[0].len() {
        for (all, new) in scores.iter_mut().zip(reading.read(&piece(i, i + 1))) {
            all.extend(new);
        }
    }
    scores
    // <<<
}

/// The KV cache is there to save time. Does it change a score?
pub fn check_cache(engine: &Engine) {
    // >>> 第 3 处(下):两种读法,每一步的分数都要一样
    let text = characters(1, 16);
    same("分数", &one_by_one(engine, &[&text])[0], &engine.read_at_once(&text), 1e-4);
    // <<<
}

// ---------- 4: alone and beside another ----------

/// Two texts share one batch. Does one disturb the other?
pub fn check_neighbours(engine: &Engine) {
    // >>> 第 4 处:两段文字一起读,再各自单独读,分数要一样
    let (a, b) = (characters(1, 16), characters(2, 16));
    let together = one_by_one(engine, &[&a, &b]);
    for (text, beside) in [a, b].iter().zip(&together) {
        same("分数", beside, &one_by_one(engine, &[text])[0], 1e-4);
    }
    // <<<
}
