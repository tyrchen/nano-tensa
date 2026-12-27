//! Going ahead: record a token once, play it again for the ones after it, and do not wait for the GPU in between.

use crate::gpu::{Gpu, Tensor};
use crate::model::{Cache, Model, Parts, angles};
use crate::product::GROUP;
use crate::replay::{Change, Line, Recording};
use crate::tape::Tape;
use crate::write;
use std::collections::VecDeque;

/// Somebody who reads and writes one text.
pub struct Writer<'a> {
    gpu: &'a Gpu,
    model: &'a Model,
    cache: Cache,
    /// Tokens in the cache.
    there: usize,
    /// Does the GPU choose the next token? Otherwise it hands over the scores.
    chooses: bool,
    /// The last token that was computed in the ordinary way, and whether it can be played again.
    last: Option<(Recorded, bool)>,
    /// Tokens that were played from a recording.
    pub played: usize,
}

/// A token and what goes in and out of it.
struct Recorded {
    recording: Recording,
    /// Its place in the text.
    at: usize,
    id: Tensor,
    result: Tensor,
}

impl<'a> Writer<'a> {
    pub fn new(gpu: &'a Gpu, model: &'a Model, chooses: bool) -> Writer<'a> {
        Writer::after(gpu, model, vec![None; model.config.layers], chooses)
    }

    /// Go on with a text that is in the cache already.
    pub fn after(gpu: &'a Gpu, model: &'a Model, cache: Cache, chooses: bool) -> Writer<'a> {
        let there = cache[0].as_ref().map_or(0, |(k, _)| k.shape[1]);
        Writer { gpu, model, cache, there, chooses, last: None, played: 0 }
    }

    /// Read some tokens. Returns the scores, or the likeliest next token. The GPU need not have finished.
    pub fn read(&mut self, ids: &Tensor) -> Tensor {
        // Tokens that were played are in the cache, but nobody has told the cache.
        for (k, v) in self.cache.iter_mut().flatten() {
            (k.shape[1], v.shape[1]) = (self.there, self.there);
        }
        self.there += ids.len();
        let mut tape = Tape::new(self.gpu);
        let scores = self.model.forward(&mut tape, ids, 1, Some(&mut self.cache));
        let scores = tape.finish(scores);
        let result = if self.chooses { likeliest(self.gpu, &scores) } else { scores };
        self.gpu.send_list();
        result
    }

    /// Read one more token. Returns the same as `read`.
    pub fn next(&mut self, id: &Tensor) -> Tensor {
        let gpu = self.gpu;
        if let Some((recorded, true)) = &self.last {
            // All that the CPU still has to do for a token.
            let place = place(gpu, self.model, self.there);
            let result = gpu.empty(recorded.result.shape);
            let tensors =
                [(&recorded.id, id), (&recorded.recording.uploads[0], &place), (&recorded.result, &result)];
            let change = Change { later: self.there - recorded.at, tensors: &tensors, numbers: None };
            if gpu.play(&recorded.recording, &change).is_ok() {
                self.there += 1;
                self.played += 1;
                return result;
            }
            // The cache is full. The ordinary way moves it to a larger place; after that we need a new recording.
            self.last = None;
        }
        // The pieces that lie around come from a longer row of tokens, or from a smaller cache. Nobody takes them again.
        gpu.tidy();
        let at = self.there;
        let (result, mut recording) = gpu.record(|| self.read(id));
        let ready = self.last.take().is_some_and(|(before, _)| recording.learn(&before.recording));
        self.last = Some((Recorded { recording, at, id: id.clone(), result: result.clone() }, ready));
        result
    }

    /// The recording that is being played, if there is one.
    pub fn recording(&self) -> Option<&Recording> {
        self.last.as_ref().filter(|(_, ready)| *ready).map(|(recorded, _)| &recorded.recording)
    }
}

/// What the model must know about a place in the text: the angles, or the number of the place.
pub fn place(gpu: &Gpu, model: &Model, at: usize) -> Tensor {
    match model.config.parts {
        Parts::Qwen3 { head_width, slowest, .. } => angles(gpu, at, 1, head_width, slowest),
        Parts::Small => gpu.ids(&[at as u32]),
    }
}

/// The number of the largest score in the last row, chosen by the GPU.
pub fn likeliest(gpu: &Gpu, scores: &Tensor) -> Tensor {
    let [_, rows, cols] = scores.shape;
    let id = gpu.empty([1, 1, 1]);
    let params = [cols, rows - 1].map(|n| n as u32);
    gpu.run_groups("likeliest", &[scores, &id], &params, [1, 1], 16 * GROUP, &[64, 64]);
    id
}

/// The same as `write::write`, but every token is computed once in the ordinary way and then played. The CPU chooses, so
/// the GPU has to wait for it.
pub fn write(
    gpu: &Gpu,
    model: &Model,
    tokens: &[u32],
    room: usize,
    mut choose: impl FnMut(&[f32]) -> Option<u32>,
) -> Vec<u32> {
    if gpu.line.get() < Line::Planned {
        return write::write(gpu, model, tokens, room, choose);
    }
    let mut written = vec![];
    let mut writer = Writer::new(gpu, model, false);
    let mut scores = writer.read(&gpu.ids(tokens));
    while written.len() < room {
        let numbers = gpu.read(&scores);
        let Some(next) = choose(&numbers[numbers.len() - model.config.vocab..]) else { break };
        written.push(next);
        if written.len() < room {
            scores = writer.next(&gpu.ids(&[next]));
        }
    }
    written
}

/// So many tokens are on their way at the same time: one that the GPU works on, and one that is ready to follow.
const AHEAD: usize = 2;

/// Always take the likeliest token. The GPU chooses it and goes on with it at once; the CPU looks at it later. `show`
/// sees every token and says whether to go on. If not, the GPU has already begun one token too many.
pub fn write_ahead(
    gpu: &Gpu,
    model: &Model,
    tokens: &[u32],
    room: usize,
    mut show: impl FnMut(u32) -> bool,
) -> Vec<u32> {
    let mut written = vec![];
    let mut writer = Writer::new(gpu, model, true);
    let mut newest = writer.read(&gpu.ids(tokens));
    let mut on_the_way = VecDeque::from([(gpu.commit(), newest.clone())]);
    while let Some((number, id)) = on_the_way.pop_front() {
        while on_the_way.len() + 1 < AHEAD && written.len() + on_the_way.len() + 1 < room {
            newest = writer.next(&newest);
            on_the_way.push_back((gpu.commit(), newest.clone()));
        }
        gpu.finish(number);
        let [id] = gpu.look(&id)[..] else { panic!("one token") };
        written.push(id);
        if !show(id) {
            break;
        }
    }
    gpu.wait();
    written
}
