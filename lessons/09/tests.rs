//! One or more tests per blank. Blank 3 needs 1 and 2; the last test needs the first four.
//! No test needs a model file, and none depends on how fast this machine is or what else it is doing.

use crate::data::Rng;
use crate::four::{GROUP, bf16, bytes, choose_scale, pack, squeeze, step};
use crate::gpu::Gpu;
use crate::limits::{Bits, one_token, one_token_in_four};
use crate::model::{Config, Habits, Parts};
use crate::my_gpu;

/// Lies in C before the kernel starts, and behind it.
const UNTOUCHED: f32 = -12345.0;

fn error(group: &[f32], scale: f32) -> f32 {
    group.iter().map(|&x| (x - step(x, scale) as f32 * scale).powi(2)).sum()
}

fn random(count: usize) -> Vec<f32> {
    let mut rng = Rng(9);
    (0..count).map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0).collect()
}

// ---------- 1: a scale ----------

/// film/derivation-09.md does these with a pencil: steps of 0.25, with the largest weight on step -8.
#[test]
fn blank_1_a_scale_by_hand() {
    let mut group: Vec<f32> = (0..GROUP).map(|i| (i % 16) as f32 * 0.25 - 2.0).collect();
    assert_eq!(choose_scale(&group), 0.25, "第 1 处:-2.0 到 1.75,每格 0.25,一个数都不该变");
    group.iter_mut().for_each(|x| *x = -*x);
    assert_eq!(choose_scale(&group), -0.25, "第 1 处:最大的数是 +2.0,也要落在 -8 格,比例就是负的");
    assert_eq!(choose_scale(&[0.0; GROUP]), 0.0, "第 1 处:全是 0 的一组,比例是 0");
}

#[test]
fn blank_1_the_best_of_the_tries() {
    // One large weight, and 31 small ones just under half a step, which would all become 0. With a smaller scale
    // the large one is cut off a little, and the others are seen.
    let mut group = [0.06; GROUP];
    group[5] = -1.0;
    for group in [&group[..], &random(GROUP)] {
        let largest = group.iter().fold(0.0f32, |most, &x| if x.abs() > most.abs() { x } else { most });
        let scale = choose_scale(group);
        for i in 0..=20 {
            let other = bf16(largest / -8.0 * (1.0 - i as f32 / 40.0));
            assert!(
                error(group, scale) <= error(group, other),
                "第 1 处:选了 {scale},误差 {};换成 {other},误差只有 {}",
                error(group, scale),
                error(group, other)
            );
        }
    }
}

// ---------- 2: two numbers in a byte ----------

#[test]
fn blank_2_two_steps_share_a_byte() {
    assert_eq!(pack(&[-8, 7]), [0xF0], "第 2 处:-8 存成 0,放低 4 位;7 存成 15,放高 4 位");
    assert_eq!(pack(&[0, -1, 3, -5]), [0x78, 0x3B], "第 2 处:四个格数,两个字节");
}

// ---------- 3: the layout ----------

/// Two rows of two groups, each group with a scale of its own, and steps that can be told apart.
#[test]
fn blank_3_steps_first_then_scales() {
    let scales = [0.25f32, 0.5, 1.0, 2.0];
    let weights: Vec<f32> =
        (0..4 * GROUP).map(|i| (((i * 5 + i / GROUP) % 16) as f32 - 8.0) * scales[i / GROUP]).collect();
    let data = squeeze(&weights, 2 * GROUP);
    assert_eq!(data.len(), bytes(2, 2 * GROUP), "第 3 处:4 组,每组 16 字节的格数,2 字节的比例");
    for (i, weight) in weights.iter().enumerate() {
        let stored = data[i / 2] >> (i % 2 * 4) & 15;
        assert_eq!(stored as usize, (i * 5 + i / GROUP) % 16, "第 3 处:第 {i} 个权重 {weight} 的格数不对");
    }
    for (g, scale) in scales.iter().enumerate() {
        let at = 2 * GROUP + 2 * g;
        let found = f32::from_le_bytes([0, 0, data[at], data[at + 1]]);
        assert_eq!(found, *scale, "第 3 处:第 {g} 组的比例要放在所有格数的后面,留下高的 16 位");
    }
}

// ---------- 4: the kernel ----------

/// Bytes made here by hand, so that this blank does not need the earlier ones. A is whole numbers and the scales
/// are powers of two: every sum is exact.
fn check(cols: usize, inner: usize, stored: impl Fn(usize) -> u8, scale: impl Fn(usize) -> f32) {
    let gpu = my_gpu();
    let mut data: Vec<u8> = (0..cols * inner / 2).map(|i| stored(2 * i) | stored(2 * i + 1) << 4).collect();
    data.extend((0..cols * inner / GROUP).flat_map(|g| scale(g).to_le_bytes()[2..].to_vec()));
    let a: Vec<f32> = (0..inner).map(|k| (k * 7 % 9) as f32 - 4.0).collect();
    let b = gpu.four(&data, [1, cols, inner]);
    let c = gpu.tensor(&vec![UNTOUCHED; cols + 8], [1, 1, cols + 8]);
    let params = [1, cols, inner, inner, 1, inner, 1, inner, inner * cols].map(|n| n as u32);
    gpu.run("matmul_four", &[&gpu.tensor(&a, [1, 1, inner]), &b, &c], &params, [32 * cols, 1, 1]);
    let got = gpu.read(&c);
    for cell in 0..cols {
        let weight = |i: usize| (stored(i) as f32 - 8.0) * scale(i / GROUP);
        let right: f32 = (0..inner).map(|k| a[k] * weight(cell * inner + k)).sum();
        assert_eq!(got[cell], right, "第 4 处:{cols} 行,每行 {inner} 个权重,第 {cell} 行的和不对");
    }
    assert!(got[cols..].iter().all(|&x| x == UNTOUCHED), "第 4 处:写到 C 的后面去了");
}

#[test]
fn blank_4_one_group() {
    check(1, GROUP, |i| (i % 16) as u8, |_| 1.0);
}

#[test]
fn blank_4_every_group_has_its_scale() {
    check(3, 4 * GROUP, |i| (i * 11 % 16) as u8, |g| [0.5, -1.0, 2.0, 0.25, 4.0][g % 5]);
}

/// More groups than threads: some threads fetch twice.
#[test]
fn blank_4_long_rows() {
    for inner in [32 * GROUP, 33 * GROUP, 96 * GROUP] {
        check(5, inner, |i| (i * 13 % 16) as u8, |g| if g % 3 == 0 { -0.5 } else { 1.0 });
    }
}

// ---------- 5: the ceiling ----------

#[test]
fn blank_5_what_one_token_takes() {
    let parts = Parts::Open { key_heads: 1, head_width: 32, wide: 64, slowest: 1e6, habits: Habits::QWEN3 };
    let config = Config { vocab: 100, context: 64, dim: 32, heads: 2, layers: 1, parts };
    let past = 9;
    let work = one_token_in_four(&config, past);
    // Matrices: table 100 x 32, query 64 x 32, key and value 32 x 32, output 32 x 64, gate, up 64 x 32, down 32 x 64.
    let numbers = 3200 + 2048 + 1024 + 1024 + 2048 + 2048 + 2048 + 2048;
    let norms = 32 + 32 + 32 + 32 + 32;
    let cache = 2 * 32 * (past + 1);
    let right = numbers / 32 * 18 + 4 * (norms + cache);
    assert_eq!(work.bytes, right, "第 5 处:32 个权重 18 个字节,归一化的权重和缓存每个数还是 4 个字节");
    let before = one_token(&config, past, Bits { weights: 32, cache: 32 });
    assert_eq!(work.multiplications, before.multiplications, "第 5 处:乘法一次也没有少");
}

/// Everything together: squeeze random weights, multiply on the GPU, and compare with the weights before.
#[test]
fn squeezed_weights_give_nearly_the_same() {
    let gpu = my_gpu();
    let (cols, inner) = (64, 1024);
    let (a, weights) = (random(inner), random(cols * inner));
    let a = gpu.tensor(&a, [1, 1, inner]);
    let four = gpu.four(&squeeze(&weights, inner), [1, cols, inner]);
    let full = gpu.tensor(&weights, [1, cols, inner]);
    let [got, right] = [&four, &full].map(|b| gpu.read(&gpu.matmul(&a, false, b, true)));
    let size = right.iter().map(|x| x * x).sum::<f32>();
    let off = got.iter().zip(&right).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
    assert!((off / size).sqrt() < 0.1, "第 4 处:压过的权重乘出来,差了 {:.0}%", (off / size).sqrt() * 100.0);
}
