//! The Transformer of src/model.rs once more, with every part on a switch. With all switches in their
//! usual position it must give exactly the numbers of the engine; `same_as_the_engine` checks that.

use crate::Lab;
use nano_tensa::data::{END, PADDING, Rng, batch};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{Cache, Model};
use nano_tensa::tape::{Tape, Var};
use nano_tensa::train::{BATCH, total};
use nano_tensa::write::sample;

/// Mistakes that people make with a KV cache. Only writing with the cache can show them.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Bug {
    None,
    /// Every new character believes it stands at the very beginning.
    PlaceStuck,
    /// The mask is counted from the beginning again, so a new character sees only the start mark.
    MaskStuck,
    /// The cache keeps the opening and never takes in what is written after it.
    NotStored,
    /// The last character of the opening is read once with the opening and once more on its own.
    ReadTwice,
    /// Two poems are written at the same time; after six more characters their caches change places.
    Swapped,
}

#[derive(Clone, Copy)]
pub struct How {
    pub attention: bool,
    pub places: bool,
    pub feed_forward: bool,
    pub residual: bool,
    pub norm: bool,
    pub mask: bool,
    pub bug: Bug,
}

pub const WHOLE: How = How {
    attention: true,
    places: true,
    feed_forward: true,
    residual: true,
    norm: true,
    mask: true,
    bug: Bug::None,
};

/// `start` characters are in the cache already. `shares` receives the attention table of every layer.
pub fn forward(
    tape: &mut Tape,
    model: &Model,
    how: &How,
    (tokens, batch): (&Tensor, usize),
    start: usize,
    mut cache: Option<&mut Cache>,
    mut tables: Option<&mut Vec<Tensor>>,
) -> Var {
    let (dim, heads) = (model.config.dim, model.config.heads);
    let w: Vec<Var> = model.weights.iter().map(|weight| tape.input("weight", weight)).collect();
    let chars = tokens.len() / batch;
    let norm = |tape: &mut Tape, x| if how.norm { tape.rmsnorm(x) } else { x };
    // Without the residual path the result of a part replaces what came in.
    let join = |tape: &mut Tape, x, new| if how.residual { tape.add(x, new) } else { new };

    let mut x = tape.embed(w[0], tokens);
    if how.places {
        let from = if how.bug == Bug::PlaceStuck { 0 } else { start };
        let places: Vec<u32> = (0..tokens.len()).map(|i| (from + i % chars) as u32).collect();
        let places = tape.gpu.ids(&places);
        let place = tape.embed(w[1], &places);
        x = tape.add(x, place);
    }
    for (layer, w) in w[2..].chunks(6).enumerate() {
        let [query, key, value, output, up, down] = *w else { unreachable!() };
        if how.attention {
            let h = norm(tape, x);
            let [q, mut k, mut v] = [query, key, value].map(|weight| {
                let all = tape.matmul(h, weight, false);
                tape.split_heads(all, batch, heads)
            });
            if let Some(cache) = &mut cache {
                let old = cache[layer].clone();
                if let Some((keys, values)) = &old {
                    k = tape.append(keys, k);
                    v = tape.append(values, v);
                }
                if old.is_none() || how.bug != Bug::NotStored {
                    cache[layer] = Some((tape.value(k), tape.value(v)));
                }
            }
            let scores = tape.matmul(q, k, true);
            // Beyond the end of the text there is nothing to hide: that is how the mask is switched off.
            let first = match (how.mask, how.bug) {
                (false, _) => model.config.context,
                (true, Bug::MaskStuck) => 0,
                _ => start,
            };
            let shares = tape.softmax(scores, ((dim / heads) as f32).powf(-0.5), first, chars);
            if let Some(tables) = &mut tables {
                tables.push(tape.value(shares));
            }
            let mixed = tape.matmul(shares, v, false);
            let mixed = tape.merge_heads(mixed, heads);
            let mixed = tape.matmul(mixed, output, false);
            x = join(tape, x, mixed);
        }
        if how.feed_forward {
            let h = norm(tape, x);
            let h = tape.matmul(h, up, false);
            let h = tape.relu(h);
            let h = tape.matmul(h, down, false);
            x = join(tape, x, h);
        }
    }
    let x = norm(tape, x);
    tape.matmul(x, w[0], true)
}

/// The scores after every character of one text, read in one go.
pub fn scores(gpu: &Gpu, model: &Model, how: &How, tokens: &[u32]) -> Vec<f32> {
    let mut tape = Tape::new(gpu);
    let out = forward(&mut tape, model, how, (&gpu.ids(tokens), 1), 0, None, None);
    gpu.read(&tape.value(out))
}

/// The switches change nothing unless they are used.
pub fn same_as_the_engine(lab: &Lab, model: &Model) {
    let poems: Vec<&Vec<u32>> = lab.held_out.iter().take(8).collect();
    let (inputs, _) = batch(&poems, model.config.context);
    let ids = lab.gpu.ids(&inputs);
    let mut tape = Tape::new(&lab.gpu);
    let engine = model.forward(&mut tape, &ids, 8, None);
    let ours = forward(&mut tape, model, &WHOLE, (&ids, 8), 0, None, None);
    assert_eq!(lab.gpu.read(&tape.value(engine)), lab.gpu.read(&tape.value(ours)), "not the engine");
}

/// The loss of a batch and how many characters count.
pub fn loss_of(tape: &mut Tape, model: &Model, how: &How, poems: &[&Vec<u32>]) -> (Var, usize) {
    let (inputs, targets) = batch(poems, model.config.context);
    let counted = targets.iter().filter(|&&t| t != PADDING).count();
    let (inputs, targets) = (tape.gpu.ids(&inputs), tape.gpu.ids(&targets));
    let scores = forward(tape, model, how, (&inputs, poems.len()), 0, None, None);
    (tape.cross_entropy(scores, &targets), counted)
}

/// The average loss per character over a set of poems.
pub fn exam(gpu: &Gpu, model: &Model, how: &How, poems: &[Vec<u32>]) -> f64 {
    let (mut sum, mut count) = (0.0, 0);
    for chunk in poems.iter().collect::<Vec<_>>().chunks(BATCH) {
        let mut tape = Tape::new(gpu);
        let (loss, counted) = loss_of(&mut tape, model, how, chunk);
        sum += total(gpu, &tape.value(loss));
        count += counted;
    }
    sum / count as f64
}

/// Write many poems at the same time, one per seed. The openings must have the same length.
/// Without the cache everything is read again for every character.
pub fn write_many(
    gpu: &Gpu,
    model: &Model,
    how: &How,
    openings: &[Vec<u32>],
    temperature: f32,
    seeds: &[u64],
    cached: bool,
) -> Vec<Vec<u32>> {
    let (rows, vocab) = (openings.len(), model.config.vocab);
    let mut poems = openings.to_vec();
    let mut rngs: Vec<Rng> = seeds.iter().map(|&s| Rng(s)).collect();
    let mut done = vec![false; rows];
    let mut cache: Cache = vec![None; model.config.layers];
    let mut texts: Vec<Vec<u32>> = openings.iter().map(|o| [&[END], &o[..]].concat()).collect();
    let opening = texts[0].len();
    let read = |new: &[Vec<u32>], start: usize, cache: &mut Cache| -> Vec<f32> {
        let mut tape = Tape::new(gpu);
        let ids = gpu.ids(&new.concat());
        let cache = cached.then_some(cache);
        let out = forward(&mut tape, model, how, (&ids, rows), start, cache, None);
        gpu.read(&tape.value(out))
    };
    // What the model reads next, and how many characters it has read before that.
    let (mut new, mut start) = (texts.clone(), 0);
    if cached && how.bug == Bug::ReadTwice {
        read(&new, 0, &mut cache);
        start = opening;
        new = texts.iter().map(|t| vec![t[opening - 1]]).collect();
    }
    while start + new[0].len() <= model.config.context && !done.iter().all(|&d| d) {
        if cached && how.bug == Bug::Swapped && texts[0].len() == opening + 6 {
            swap_halves(gpu, &mut cache);
        }
        let scores = read(&new, start, &mut cache);
        let chars = new[0].len();
        for (row, all) in scores.chunks(chars * vocab).enumerate() {
            let last = &all[(chars - 1) * vocab..];
            let next = if done[row] { END } else { sample(last, temperature, &mut rngs[row]) };
            done[row] |= next == END;
            if !done[row] {
                poems[row].push(next);
            }
            texts[row].push(next);
            new[row] = vec![next];
        }
        if cached {
            start += chars;
        } else {
            new = texts.clone();
        }
    }
    poems
}

/// The first half of the batch gets the cache of the second half, and the other way round.
fn swap_halves(gpu: &Gpu, cache: &mut Cache) {
    for (keys, values) in cache.iter_mut().flatten() {
        for x in [keys, values] {
            let mut data = gpu.read(x);
            let half = data.len() / 2;
            data.rotate_left(half);
            *x = gpu.tensor(&data, x.shape);
        }
    }
}
