//! One group of tests per blank. A later blank needs the earlier ones, so go in order.
//! No test needs a model file, and none depends on how fast this machine is or what else it is doing.

use crate::gpu::Gpu;
use crate::limits::{Bits, Limits, Work, long, one_token, product, read_through};
use crate::model::{CONFIG, Config, Habits, Parts};
use crate::my_gpu;

const FP32: Bits = Bits { weights: 32, cache: 32 };

// ---------- 1: one matrix product ----------

/// Small enough to count on your fingers: film/derivation-06.md does.
#[test]
fn blank_1_a_small_product() {
    let work = product(2, 3, 4, 32);
    assert_eq!(work.multiplications, 24, "第 1 处:结果有 2 × 4 格,每格要乘 3 次");
    assert_eq!(work.bytes, 48, "第 1 处:权重有 3 × 4 个数,每个 32 位,是 4 个字节");
}

#[test]
fn blank_1_more_rows_use_the_same_weights() {
    let (one, many) = (product(1, 1024, 3072, 16), product(100, 1024, 3072, 16));
    assert_eq!(many.multiplications, 100 * one.multiplications, "第 1 处:行数多 100 倍,乘法也多 100 倍");
    assert_eq!(many.bytes, one.bytes, "第 1 处:行数再多,权重也只搬一次");
    assert_eq!(product(1, 1024, 3072, 4).bytes, 1024 * 3072 / 2, "第 1 处:4 比特的数,两个占一个字节");
}

// ---------- 2: a whole model ----------

/// One layer, and every size is different.
const HAND: Config = Config {
    vocab: 10,
    context: 16,
    dim: 4,
    heads: 2,
    layers: 1,
    parts: Parts::Open { key_heads: 1, head_width: 3, wide: 5, slowest: 1e6, habits: Habits::QWEN3 },
};

/// The sizes in the config.json of Qwen3-0.6B.
const QWEN3: Config = Config {
    vocab: 151_936,
    context: 40_960,
    dim: 1024,
    heads: 16,
    layers: 28,
    parts: Parts::Open { key_heads: 8, head_width: 128, wide: 3072, slowest: 1e6, habits: Habits::QWEN3 },
};

/// 190 weights. Two tokens are there, a third one comes. The sum is in film/derivation-06.md.
#[test]
fn blank_2_a_model_counted_by_hand() {
    let work = one_token(&HAND, 2, FP32);
    assert_eq!(work.multiplications, 190 + 36, "第 2 处:权重乘 190 次,注意力乘 36 次");
    assert_eq!(work.bytes, (190 + 18) * 4, "第 2 处:190 个权重,加上缓存里 18 个数,每个 4 字节");
    let mixed = one_token(&HAND, 2, Bits { weights: 16, cache: 32 });
    assert_eq!(mixed.bytes, 190 * 2 + 18 * 4, "第 2 处:权重和缓存的位数是分开给的");
}

/// The file of the model holds this many bytes of weights, not counting the table it stores twice.
#[test]
fn blank_2_the_bytes_of_the_real_file() {
    let bits = Bits { weights: 16, cache: 16 };
    let (none, some) = (one_token(&QWEN3, 0, bits), one_token(&QWEN3, 1024, bits));
    let cache = |tokens: usize| 2 * 28 * 8 * 128 * tokens * 2;
    assert_eq!(none.bytes - cache(1), 1_192_099_840, "第 2 处:和真模型权重文件里的字节数对不上");
    assert_eq!(
        some.bytes - none.bytes,
        cache(1025) - cache(1),
        "第 2 处:前面每多一个 token,缓存多出来的字节"
    );
    assert_eq!(
        some.multiplications - none.multiplications,
        2 * 28 * 16 * 128 * 1024,
        "第 2 处:每个头都要和前面的每个 token 比一次,再混一次"
    );
}

#[test]
fn blank_2_the_small_model_looks_up_its_place() {
    let work = one_token(&CONFIG, 32, FP32);
    let weights = CONFIG.parameters() - 64 * 256;
    let attention = 2 * 4 * 256 * 33;
    assert_eq!(work.multiplications, weights + attention, "第 2 处:位置表不做乘法");
    assert_eq!(work.bytes, (weights + 256 + attention) * 4, "第 2 处:位置表有 64 行,只用到一行");
}

// ---------- 3: only computing ----------

/// The same chains on the CPU. Whoever drops a chain, a round or the result gets another sum.
#[test]
fn blank_3_matches_the_same_loop_on_the_cpu() {
    let gpu = my_gpu();
    for rounds in [1u32, 2, 100] {
        let out = gpu.empty([1, 1, 64]);
        gpu.run("ceiling", &[&out], &[rounds], [64, 1, 1]);
        for (i, got) in gpu.read(&out).into_iter().enumerate() {
            let m = 0.999f32 + 1e-9 * i as f32;
            let chain = |j: usize| (0..rounds).fold((i + j) as f32, |x, _| x.mul_add(m, m));
            let expected = 4.0 * (0..8).map(chain).sum::<f32>();
            let close = (got - expected).abs() <= 1e-4 * expected;
            assert!(close, "第 3 处:{rounds} 遍,第 {i} 个线程写的是 {got},应该是 {expected}");
        }
    }
}

// ---------- 4: only reading ----------

const STEP: usize = 1024; // numbers in one step of 32 threads: 4 KB

fn sum_of(gpu: &Gpu, numbers: &[f32], readers: usize) -> f32 {
    let x = gpu.tensor(numbers, [1, 1, numbers.len()]);
    gpu.read(&read_through(gpu, &x, readers)).iter().sum()
}

#[test]
fn blank_4_adds_up_every_number() {
    // Few digits, so that the sums are exact.
    let numbers: Vec<f32> = (0..6 * STEP).map(|i| (i % 251) as f32).collect();
    let got = sum_of(&my_gpu(), &numbers, 64);
    assert_eq!(got, numbers.iter().sum::<f32>(), "第 4 处(下):读到的数加起来不对");
}

/// A single 1 in a long row of zeros must be found wherever it lies, and only once.
#[test]
fn blank_4_reads_every_place_once() {
    let gpu = my_gpu();
    for place in [0, 5, 127, 128, 1000, 1024, 3071, 3072, 5000, 6143] {
        let mut numbers = vec![0.0; 6 * STEP];
        numbers[place] = 1.0;
        let got = sum_of(&gpu, &numbers, 64);
        assert_eq!(got, 1.0, "第 4 处(下):第 {place} 个数读了 {got} 次,应该正好一次");
    }
}

/// On the chip of the film, reading 16 MB again and again looks 1.6 times as fast as real memory.
#[test]
fn blank_4_the_memory_does_not_fit_into_a_cache() {
    let bytes = long();
    assert!(bytes >= 512 << 20, "第 4 处(上):{bytes} 字节太短,量到的可能是缓存。至少要 512 MB");
    assert!(bytes <= 4 << 30, "第 4 处(上):{bytes} 字节太长,很多机器放不下");
    assert_eq!(bytes % (4096 * 4096), 0, "第 4 处(上):4,096 组线程,每组要走整数步,一步 4 KB");
}

// ---------- 5: the floor ----------

/// A made-up chip with round numbers: 1,000 operations and 100 bytes a second.
const CHIP: Limits = Limits { operations: 1000.0, bytes: 100.0 };

#[test]
fn blank_5_a_multiplication_counts_as_two() {
    let seconds = CHIP.seconds(Work { multiplications: 1000, bytes: 0 });
    assert_eq!(seconds, 2.0, "第 5 处:1,000 次乘法带着 1,000 次加法,每秒 1,000 次,要 2 秒");
}

#[test]
fn blank_5_the_longer_one_decides() {
    let busy = CHIP.seconds(Work { multiplications: 1000, bytes: 50 });
    assert_eq!(busy, 2.0, "第 5 处:算要 2 秒,搬要 0.5 秒,同时做");
    let hungry = CHIP.seconds(Work { multiplications: 100, bytes: 300 });
    assert_eq!(hungry, 3.0, "第 5 处:算要 0.2 秒,搬要 3 秒,同时做");
}
