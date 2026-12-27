//! How fast could a model possibly write on this chip? Count on paper what one token takes, measure the
//! two limits of the chip, and divide. No engine can be faster than that. It is not a forecast: a real
//! engine also waits, copies, and leaves threads idle.

use crate::bench::{ceiling, measure};
use crate::data::Rng;
use crate::four;
use crate::gpu::{Gpu, Tensor};
use crate::model::{CONFIG, Config, Model, Parts};
use crate::write::{pick, write};
use std::error::Error;
use std::path::Path;
use std::time::Instant;

/// Work on paper: how often to multiply, and how much to bring in from memory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    pub multiplications: usize,
    pub bytes: usize,
}

/// How many bits a number takes in memory. The cache is often kept finer than the weights.
#[derive(Clone, Copy)]
pub struct Bits {
    pub weights: usize,
    pub cache: usize,
}

/// `rows` rows of `inner` numbers times a matrix of weights with `cols` columns. Every cell of the
/// result adds up `inner` products. The matrix comes in from memory once, however many rows there are.
pub fn product(rows: usize, inner: usize, cols: usize, bits: usize) -> Work {
    // >>> 第 1 处:一次矩阵乘法要乘多少次,那份权重有多少字节
    todo!("第 1 处:一次矩阵乘法的乘法次数和字节数")
    // <<<
}

/// What the next token takes when `past` others are there already.
pub fn one_token(config: &Config, past: usize, bits: Bits) -> Work {
    let (key_heads, head_width) = match config.parts {
        Parts::Small => (config.heads, config.dim / config.heads),
        Parts::Qwen3 { key_heads, head_width, .. } => (key_heads, head_width),
    };
    let mut total = Work::default();
    for (name, [_, rows, cols]) in config.layout() {
        // >>> 第 2 处(上):这份权重要乘几次、搬多少字节,加进 total。名叫 places 的那张表只查一行,不做乘法
        todo!("第 2 处(上):每一份权重");
        // <<<
    }
    let seen = past + 1;
    for _ in 0..config.layers {
        // >>> 第 2 处(下):每一层的注意力。乘法按 heads 数,缓存按 key_heads 数,缓存的每个数占 bits.cache 位
        todo!("第 2 处(下):注意力和缓存");
        // <<<
    }
    total
}

/// How fast could a model possibly write whose matrices are in 4 bits, as in four.rs? The scales travel with the
/// steps. The norms and the cache stay FP32, and nothing is multiplied less often.
pub fn one_token_in_four(config: &Config, past: usize) -> Work {
    let work = one_token(config, past, Bits { weights: 32, cache: 32 });
    let matrices = config.layout().into_iter().filter(|(_, [_, rows, _])| *rows > 1);
    let saved: usize = matrices.map(|(_, [_, rows, cols])| 4 * rows * cols - four::bytes(rows, cols)).sum();
    Work { bytes: work.bytes - saved, ..work }
}

/// How much memory to read when measuring, in bytes. It must be far more than the chip can keep at hand,
/// or we measure its caches.
pub fn long() -> usize {
    // >>> 第 4 处(上):量内存的时候,要读多长的一段
    todo!("第 4 处(上):要读多少字节")
    // <<<
}

/// Read all of `x` once, with `readers` threads. The result holds the sums.
pub fn read_through(gpu: &Gpu, x: &Tensor, readers: usize) -> Tensor {
    let out = gpu.empty([1, readers, 4]);
    let steps = x.len() * 4 / 4096 / (readers / 32);
    gpu.run("read_through", &[x, &out], &[steps as u32], [readers, 1, 1]);
    out
}

/// What the chip can do in one second.
#[derive(Clone, Copy)]
pub struct Limits {
    /// Multiplications and additions, each counted as one operation.
    pub operations: f64,
    pub bytes: f64,
}

impl Limits {
    pub fn measured(gpu: &Gpu) -> Limits {
        let x = gpu.tensor(&vec![1.0; long() / 4], [1, 1, long() / 4]);
        let times = 4;
        let speeds = measure(gpu, (times * long()) as f64, || {
            for _ in 0..times {
                read_through(gpu, &x, 1 << 17);
            }
        });
        Limits { operations: ceiling(gpu).median() * 1e9, bytes: speeds[speeds.len() / 2] * 1e9 }
    }

    /// No engine on this chip does the work in less time.
    pub fn seconds(&self, work: Work) -> f64 {
        // >>> 第 5 处:算要多久,搬要多久,两件事可以同时做
        todo!("第 5 处:最少要花几秒")
        // <<<
    }
}

const WAYS: [(&str, Bits); 3] = [
    ("FP32", Bits { weights: 32, cache: 32 }),
    ("BF16", Bits { weights: 16, cache: 16 }),
    ("4 比特", Bits { weights: 4, cache: 16 }),
];

fn show(limits: &Limits, name: &str, config: &Config) {
    let past = 1024.min(config.context - 1);
    println!("\n{name}:写一个 token,前面已有 {past} 个");
    for (way, bits) in WAYS {
        let work = one_token(config, past, bits);
        println!(
            "  每个数用 {way}:乘 {} 次,搬 {} 字节,每秒不可能超过 {:.1} 个",
            work.multiplications,
            work.bytes,
            1.0 / limits.seconds(work)
        );
    }
}

/// The ceiling for our own model, and for an open model if there is a folder with its config.json. If the
/// weights are there too, write with it and see how far below the ceiling the engine stays.
pub fn limits(gpu: &Gpu, folder: Option<&str>) -> Result<(), Box<dyn Error>> {
    let limits = Limits::measured(gpu);
    println!("{}:每秒算 {:.0} 亿次,每秒搬 {:.1} GB", gpu.name(), limits.operations / 1e8, limits.bytes / 1e9);
    show(&limits, "自己训练的小模型", &CONFIG);
    let Some(folder) = folder else { return Ok(()) };
    let config = Config::open(&format!("{folder}/config.json"))?;
    show(&limits, folder, &config);
    if !Path::new(&format!("{folder}/model.safetensors")).is_file() {
        println!("\n没有权重文件,只算不跑。");
        return Ok(());
    }
    let model = Model::open(gpu, folder)?;
    println!("\n真的跑一遍,引擎里的权重是 {}:", if model.four() { "4 比特" } else { "FP32" });
    for past in [32, 256, 1024] {
        let work =
            if model.four() { one_token_in_four(&config, past) } else { one_token(&config, past, WAYS[0].1) };
        let (most, real) = (1.0 / limits.seconds(work), really(gpu, &model, past));
        println!(
            "  前面已有 {past:>4} 个:每秒 {real:.1} 个,上限 {most:.1} 个,到了 {:.0}%",
            real / most * 100.0
        );
    }
    Ok(())
}

/// Tokens a second when the engine really writes 32 of them after `past` others.
fn really(gpu: &Gpu, model: &Model, past: usize) -> f64 {
    let count = 32;
    let mut clock = None;
    write(gpu, model, &vec![0; past], count + 1, |scores| {
        clock.get_or_insert_with(Instant::now); // reading what is there already does not count
        Some(pick(scores, 0.0, &mut Rng(0)))
    });
    count as f64 / clock.unwrap().elapsed().as_secs_f64()
}
