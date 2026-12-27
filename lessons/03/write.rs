//! Writing: pick a next character, append it, and ask again.

use crate::data::{END, Rng};
use crate::gpu::Gpu;
use crate::model::{Cache, Model};
use crate::tape::Tape;

/// Continue `opening` until the poem ends or the context is full. `show` sees every new
/// character as soon as it is chosen.
pub fn write_poem(
    gpu: &Gpu,
    model: &Model,
    opening: &[u32],
    temperature: f32,
    rng: &mut Rng,
    mut show: impl FnMut(u32),
) -> Vec<u32> {
    let mut poem = opening.to_vec();
    let mut cache: Cache = vec![None; model.config.layers];
    // First the whole opening at once, then one new character at a time: the cache
    // remembers the keys and values of everything before it.
    let mut new = [&[END], opening].concat();
    // >>> 第 5 处:写字的循环。读新字,挑下一个字,接上去,直到结束符或者写满
    todo!("第 5 处:写字的循环");
    // <<<
    poem
}

/// Scores to probabilities. A low temperature favours the likely, a high one the unlikely;
/// at 0 only the likeliest is left.
pub fn probabilities(scores: &[f32], temperature: f32) -> Vec<f32> {
    // >>> 第 3 处(上):分数变成概率。先除以温度,再算 exp,最后除以总和
    todo!("第 3 处:分数变成概率");
    // <<<
}

/// Draw one character: throw a dart at a line where each has a stretch of its own length.
pub fn sample(scores: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    // >>> 第 3 处(下):掷一次飞镖,看它落在谁的那一段
    todo!("第 3 处:挑一个字");
    // <<<
}

/// A line break after every full stop, for reading.
pub fn poem_lines(poem: &str) -> String {
    poem.replace('。', "。\n").trim_end().to_string()
}
