//! The checks. Blanks 1 and 2 judge calculating, blanks 3 and 4 judge reading. Read TASK.md first.
//! A check returns if all is well and complains with `same` if not.

use crate::machines::{Calculator, Engine, Matrix, characters, numbers, same, turned};

// ---------- 1: the slow answer ----------

/// A x B, so plain that a glance shows it is right.
pub fn times(a: &Matrix, b: &Matrix) -> Matrix {
    // >>> 第 1 处(上):三层循环
    todo!("第 1 处(上)还没写");
    // <<<
}

/// Does the machine multiply like the loops, with B as it lies and with B flipped?
pub fn check_product(machine: &dyn Calculator) {
    // >>> 第 1 处(下):挑几个矩阵,和 times 比
    todo!("第 1 处(下)还没写");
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
    todo!("第 2 处还没写");
    // <<<
}

// ---------- 3: one character at a time ----------

/// Read texts side by side the way writing does: three characters at once, then one by one. For each
/// text: the scores after every character.
pub fn one_by_one(engine: &Engine, texts: &[&[u32]]) -> Vec<Matrix> {
    // >>> 第 3 处(上):先读开头三个字,再一个字一个字读,把每一步的分数接起来
    todo!("第 3 处(上)还没写");
    // <<<
}

/// The KV cache is there to save time. Does it change a score?
pub fn check_cache(engine: &Engine) {
    // >>> 第 3 处(下):两种读法,每一步的分数都要一样
    todo!("第 3 处(下)还没写");
    // <<<
}

// ---------- 4: alone and beside another ----------

/// Two texts share one batch. Does one disturb the other?
pub fn check_neighbours(engine: &Engine) {
    // >>> 第 4 处:两段文字一起读,再各自单独读,分数要一样
    todo!("第 4 处还没写");
    // <<<
}
