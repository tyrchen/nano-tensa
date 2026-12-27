//! How fast is a matmul? Timed by the GPU's own clock, without the cost of starting it.

use crate::data::Rng;
use crate::gpu::{Gpu, Tensor};
use crate::product::Way;

const RUNS: usize = 15;
const WARM_UP: usize = 5;

pub struct Speed {
    pub kernel: &'static str,
    pub size: usize,
    /// Billions of operations per second, one per run, in order of speed.
    pub gflops: Vec<f64>,
}

impl Speed {
    pub fn median(&self) -> f64 {
        self.gflops[self.gflops.len() / 2]
    }
}

/// Repeat `work`, drop the warm-up runs, and return billions of `amount` per GPU second, from slow to
/// fast: GFLOPS if the amount is operations, GB/s if it is bytes.
pub fn measure(gpu: &Gpu, amount: f64, work: impl Fn()) -> Vec<f64> {
    let once = || {
        gpu.wait();
        gpu.seconds.set(0.0);
        work();
        gpu.wait();
        amount / gpu.seconds.get() / 1e9
    };
    let mut speeds: Vec<f64> = (0..WARM_UP + RUNS).map(|_| once()).skip(WARM_UP).collect();
    speeds.sort_by(f64::total_cmp);
    speeds
}

/// Square matrices, n x n. Every cell takes n multiplications and n additions.
pub fn matmul(gpu: &Gpu, n: usize, way: Way) -> Speed {
    let mut rng = Rng(n as u64);
    let mut random = || -> Tensor {
        let data: Vec<f32> = (0..n * n).map(|_| rng.normal()).collect();
        gpu.tensor(&data, [1, n, n])
    };
    let (a, b) = (random(), random());
    let operations = 2.0 * (n as f64).powi(3);
    // Small products are over too soon to time one by one, so queue several.
    let repeat = (2e9 / operations).ceil().min(500.0);
    let before = gpu.way.replace(way);
    let gflops = measure(gpu, operations * repeat, || {
        for _ in 0..repeat as usize {
            gpu.matmul(&a, false, &b, false);
        }
    });
    gpu.way.set(before);
    let kernel = match way {
        Way::Plain => "naive",
        Way::Tiled => "tiled",
        Way::Best => "best",
    };
    Speed { kernel, size: n, gflops }
}

/// The most this GPU does when it only multiplies and adds, and never touches memory.
/// This is measured, not a figure from Apple.
pub fn ceiling(gpu: &Gpu) -> Speed {
    let (threads, rounds) = (1 << 20, 2048u32);
    let out = gpu.empty([1, 1, threads]);
    let operations = threads as f64 * rounds as f64 * 8.0 * 4.0 * 2.0;
    let gflops = measure(gpu, operations, || gpu.run("ceiling", &[&out], &[rounds], [threads, 1, 1]));
    Speed { kernel: "ceiling", size: 0, gflops }
}

pub fn bench(gpu: &Gpu) {
    let top = ceiling(gpu).median();
    println!("{}:只做乘加、不碰内存,实测上限 {top:.0} GFLOPS\n", gpu.name());
    println!("{:>6} {:>12} {:>7} {:>12} {:>7} {:>12}", "n", "naive", "", "tiled", "", "best");
    for n in [64, 128, 256, 512, 1024, 2048] {
        let [naive, tiled, best] = [Way::Plain, Way::Tiled, Way::Best].map(|w| matmul(gpu, n, w).median());
        let share = |speed: f64| speed / top * 100.0;
        println!(
            "{n:>6} {naive:>12.0} {:>6.1}% {tiled:>12.0} {:>6.1}% {best:>12.0}",
            share(naive),
            share(tiled)
        );
    }
    println!(
        "\n{}",
        match &gpu.no_units {
            None => "best 用的是矩阵单元,和上面那条上限不是同一批电路,所以不算百分比",
            Some(_) => "这台 Mac 用不上矩阵单元(要 macOS 26 以上),best 和 tiled 一样",
        }
    );
}
