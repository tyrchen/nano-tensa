//! Lesson 7: make the matrix product fast. Read TASK.md first.
//! This is the whole engine, but `product` is the file in this folder, with blanks, and so are the kernels
//! in matmul.metal and blocks.metal. With `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-07                     the tests; they need no model
//! cargo run  --release --example lesson-07                     your own ladder, on your chip
#![allow(unused, clippy::diverging_sub_expression)]

#[path = "../../src/attention.rs"]
mod attention;
#[path = "../../src/bench.rs"]
mod bench;
#[path = "../../src/data.rs"]
mod data;
#[path = "../../src/dice.rs"]
mod dice;
#[path = "../../src/four.rs"]
mod four;
#[path = "../../src/fuse.rs"]
mod fuse;
#[path = "../../src/gpu.rs"]
mod gpu;
#[path = "../../src/json.rs"]
mod json;
#[path = "../kernels.rs"]
mod kernels;
#[path = "../../src/limits.rs"]
mod limits;
#[path = "../../src/model.rs"]
mod model;
#[cfg_attr(feature = "solution", path = "../../src/product.rs")]
mod product;
#[path = "../../src/replay.rs"]
mod replay;
#[path = "../../src/small.rs"]
mod small;
#[path = "../../src/tape.rs"]
mod tape;
#[cfg(test)]
mod tests;
#[path = "../../src/timeline.rs"]
mod timeline;
#[path = "../../src/weights.rs"]
mod weights;
#[path = "../../src/write.rs"]
mod write;

use product::Way;

const ENGINE: &str = include_str!("../../src/kernels.metal");
const BLOCKS: &str = include_str!("../../src/blocks.metal");

/// The GPU with your kernels on it.
fn my_gpu() -> gpu::Gpu {
    if cfg!(feature = "solution") {
        return gpu::Gpu::with_sources(ENGINE, BLOCKS);
    }
    gpu::Gpu::with_sources(
        &kernels::replace(ENGINE, include_str!("matmul.metal")),
        include_str!("blocks.metal"),
    )
}

const WAYS: [(Way, &str); 3] =
    [(Way::Plain, "一个线程算一格"), (Way::Tiled, "一个线程算 4 × 4 格"), (Way::Best, "你选的内核")];

fn main() {
    let gpu = my_gpu();
    let limits = limits::Limits::measured(&gpu);
    println!("{}\n\n行很多的时候,看每秒算多少亿次(GFLOPS)。", gpu.name());
    println!("普通计算单元,只算不搬,量到 {:.0}。", limits.operations / 1e9);
    for (way, name) in WAYS {
        print!("  {name}:");
        for n in [512, 1024, 2048] {
            print!("  {n} × {n} {:>6.0}", bench::matmul(&gpu, n, way).median());
        }
        println!();
    }
    match &gpu.no_units {
        None => println!("  矩阵单元是另一批电路,有自己的上限,不要和上面那个数比。"),
        Some(why) => {
            println!(
                "  这台 Mac 没用上矩阵单元。要是系统够新(macOS 26 以上),多半是 blocks.metal 编译不过:\n{why}"
            );
        }
    }

    // One row, as in writing one token. 128 matrices of 4 MB, so that no cache holds them.
    let (n, count) = (1024, 128);
    let numbers: Vec<f32> = (0..n * n).map(|i| (i % 97) as f32 * 0.01).collect();
    let weights: Vec<gpu::Tensor> = (0..count).map(|_| gpu.tensor(&numbers, [1, n, n])).collect();
    let row = gpu.tensor(&numbers[..n], [1, 1, n]);
    println!("\n只有一行的时候,看每秒搬多少 GB。只搬不算,量到 {:.1}。", limits.bytes / 1e9);
    for (way, name) in WAYS {
        gpu.way.set(way);
        let speeds = bench::measure(&gpu, (count * n * n * 4) as f64, || {
            for weight in &weights {
                gpu.matmul(&row, false, weight, true);
            }
        });
        let speed = speeds[speeds.len() / 2];
        println!("  {name}:{speed:>6.1},是上限的 {:.0}%", speed / limits.bytes * 1e11);
    }
}
