//! Weights in 4 bits. 32 neighbours in a row share one scale: a weight becomes a step from -8 to 7, and comes back
//! as step x scale. That is 16 bytes of steps and 2 bytes of scale for what took 128 bytes. The kernels in four.metal
//! open the weights while they read them.
//!
//! Only the matrices are squeezed. The norms stay as they are, and everything the engine computes is FP32 as before.

use crate::model::Config;
use crate::weights::Weights;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};

/// So many weights share a scale; four.metal has the same number.
pub const GROUP: usize = 32;

/// Bytes of a matrix: half a byte for each weight, then two bytes for each scale.
pub fn bytes(rows: usize, cols: usize) -> usize {
    rows * cols / 2 + rows * cols / GROUP * 2
}

/// The nearest number with 16 bits: the upper half of a 32-bit float.
pub fn bf16(x: f32) -> f32 {
    f32::from_bits(x.to_bits().saturating_add(1 << 15) & 0xFFFF_0000)
}

/// The step nearest to a weight.
pub fn step(weight: f32, scale: f32) -> i32 {
    if scale == 0.0 { 0 } else { (weight / scale).round().clamp(-8.0, 7.0) as i32 }
}

/// The scale for a group. If the largest weight lands on step -8, nothing is cut off, whatever its sign: the scale
/// may be negative. But a smaller scale has finer steps for all the others, so try some and keep the best.
pub fn choose_scale(group: &[f32]) -> f32 {
    // >>> 第 1 处:找出绝对值最大的数,让它落在 -8 格;再试 20 个小一点的比例,留下误差平方和最小的
    todo!("第 1 处:给一组数选一个比例")
    // <<<
}

/// Two steps to a byte, the first one in the lower half. A step is stored as a number from 0 to 15.
pub fn pack(steps: &[i32]) -> Vec<u8> {
    // >>> 第 2 处:每个格数加 8,两个拼成一个字节,前一个放低 4 位
    todo!("第 2 处:两个数装进一个字节")
    // <<<
}

/// A matrix as it lies in memory: first the steps of all weights, row by row, then all scales in the same order.
pub fn squeeze(weights: &[f32], cols: usize) -> Vec<u8> {
    assert!(cols.is_multiple_of(GROUP), "a row must be whole groups of {GROUP}");
    // >>> 第 3 处:每 32 个数一组,选比例,换成格数,装好;所有的格数放前面,所有的比例放后面
    todo!("第 3 处:一个矩阵在内存里怎么放")
    // <<<
}

/// Squeeze a model: read one folder, write another that `chat` can open. In the new model.safetensors a matrix has
/// two entries: its name, with rows x cols / 2 bytes of steps (U8), and its name with ".scales" behind it, rows x
/// cols / 32 scales (BF16). The norms are copied.
pub fn convert(from: &str, to: &str) -> Result<(), Box<dyn Error>> {
    let config = Config::open(&format!("{from}/config.json"))?;
    let file = Weights::open(&format!("{from}/model.safetensors"))?;
    fs::create_dir_all(to)?;
    let path = format!("{to}/model.safetensors");
    if fs::canonicalize(from)? == fs::canonicalize(to)? {
        return Err("the new folder must be another one".into());
    }
    // The list comes first in the file. Every size is known before any weight is read.
    let (mut list, mut at) = (vec![], 0);
    let mut entry = |name: &str, kind: &str, shape: &[usize], bytes: usize| {
        let ends = [at, at + bytes];
        at += bytes;
        list.push(format!("{name:?}:{{\"dtype\":{kind:?},\"shape\":{shape:?},\"data_offsets\":{ends:?}}}"));
    };
    for (name, [_, rows, cols]) in config.layout() {
        if rows == 1 {
            entry(&name, "BF16", &[cols], cols * 2);
        } else {
            entry(&name, "U8", &[rows, cols / 2], rows * cols / 2);
            entry(&format!("{name}.scales"), "BF16", &[rows, cols / GROUP], rows * cols / GROUP * 2);
        }
    }
    let mut list = format!("{{{}}}", list.join(","));
    list += &" ".repeat(list.len().next_multiple_of(8) - list.len());
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(&(list.len() as u64).to_le_bytes())?;
    out.write_all(list.as_bytes())?;
    for (name, [_, rows, cols]) in config.layout() {
        let weights = file.read(&name)?;
        if rows == 1 {
            weights.iter().try_for_each(|x| out.write_all(&bf16(*x).to_le_bytes()[2..]))?;
        } else {
            out.write_all(&squeeze(&weights, cols))?;
        }
    }
    out.flush()?;
    for name in ["config.json", "tokenizer.json"] {
        fs::write(format!("{to}/{name}"), fs::read(format!("{from}/{name}"))?)?;
    }
    Ok(())
}
