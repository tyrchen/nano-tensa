//! Writing: pick the next character or token, append it, and ask again.

use crate::data::{END, Rng};
use crate::gpu::Gpu;
use crate::model::Model;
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
    let room = model.config.context - opening.len();
    let rest = write(gpu, model, &[&[END], opening].concat(), room, |scores| {
        let next = sample(scores, temperature, rng);
        (next != END).then(|| {
            show(next);
            next
        })
    });
    [opening, &rest].concat()
}

/// Continue `tokens` by at most `room`. `choose` looks at the scores and names the next
/// token, or stops the writing with None.
pub fn write(
    gpu: &Gpu,
    model: &Model,
    tokens: &[u32],
    room: usize,
    mut choose: impl FnMut(&[f32]) -> Option<u32>,
) -> Vec<u32> {
    let mut written = vec![];
    let mut cache = vec![None; model.config.layers];
    // First the whole opening at once, then one new token at a time: the cache remembers
    // the keys and values of everything before it.
    let mut new = tokens.to_vec();
    while written.len() < room {
        let mut tape = Tape::new(gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&new), 1, Some(&mut cache));
        let scores = gpu.read(&tape.value(scores));
        let Some(next) = choose(&scores[scores.len() - model.config.vocab..]) else { break };
        written.push(next);
        new = vec![next];
        drop(tape);
        gpu.tidy();
    }
    written
}

/// Draw only from the few likeliest tokens. With 150,000 to choose from, even very unlikely
/// ones would otherwise turn up now and then. Temperature 0 always takes the likeliest.
pub fn pick(scores: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    let (few, enough) = (20, 0.8);
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    let better = |a: &u32, b: &u32| scores[*b as usize].total_cmp(&scores[*a as usize]).then(a.cmp(b));
    order.select_nth_unstable_by(few, better);
    order.truncate(few);
    order.sort_by(better);
    if temperature == 0.0 {
        return order[0];
    }
    let best: Vec<f32> = order.iter().map(|&id| scores[id as usize]).collect();
    let shares = probabilities(&best, temperature);
    // Keep the likeliest until together they reach 80 percent, then throw the dart at those.
    let mut kept = 1;
    while kept < few && shares[..kept].iter().sum::<f32>() < enough {
        kept += 1;
    }
    let mut dart = rng.uniform() * shares[..kept].iter().sum::<f32>();
    let hit = shares[..kept].iter().position(|share| {
        dart -= share;
        dart < 0.0
    });
    order[hit.unwrap_or(0)]
}

/// Scores to probabilities. A low temperature favours the likely, a high one the unlikely.
pub fn probabilities(scores: &[f32], temperature: f32) -> Vec<f32> {
    let top = scores.iter().copied().fold(f32::MIN, f32::max);
    let shares: Vec<f32> = scores.iter().map(|s| ((s - top) / temperature).exp()).collect();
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
