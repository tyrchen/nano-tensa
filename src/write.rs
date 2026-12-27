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
    while poem.len() < model.config.context {
        let mut tape = Tape::new(gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&new), 1, Some(&mut cache));
        let scores = gpu.read(&tape.value(scores));
        let next = sample(&scores[scores.len() - model.config.vocab..], temperature, rng);
        if next == END {
            break;
        }
        show(next);
        poem.push(next);
        new = vec![next];
    }
    poem
}

/// Scores to probabilities. A low temperature favours the likely, a high one the unlikely;
/// at 0 only the likeliest is left.
pub fn probabilities(scores: &[f32], temperature: f32) -> Vec<f32> {
    let top = scores.iter().copied().fold(f32::MIN, f32::max);
    // The likeliest always gets exp(0) = 1. Said outright, so that a temperature of 0 works too.
    let share = |&s: &f32| if s == top { 1.0 } else { ((s - top) / temperature).exp() };
    let shares: Vec<f32> = scores.iter().map(share).collect();
    let sum: f32 = shares.iter().sum();
    shares.iter().map(|s| s / sum).collect()
}

/// Draw one character: throw a dart at a line where each has a stretch of its own length.
pub fn sample(scores: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    let mut dart = rng.uniform();
    let shares = probabilities(scores, temperature);
    for (id, share) in shares.iter().enumerate() {
        dart -= share;
        if dart < 0.0 {
            return id as u32;
        }
    }
    END
}

/// A line break after every full stop, for reading.
pub fn poem_lines(poem: &str) -> String {
    poem.replace('。', "。\n").trim_end().to_string()
}
