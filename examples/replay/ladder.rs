//! One token after the other, on every rung: what does the CPU do, and when does the GPU stand still?

use crate::bench::{Bench, Run};
use nano_tensa::ahead::Writer;
use nano_tensa::data::Rng;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{Cache, Model};
use nano_tensa::replay::Line;
use nano_tensa::tape::Tape;
use nano_tensa::timeline::now;
use nano_tensa::write::pick;
use std::error::Error;

/// What happens between two tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    /// The CPU walks through the model for every token, waits, and chooses the next one.
    Anew,
    /// It plays a recording instead.
    Played,
    /// The GPU chooses. The CPU waits, looks, and only then sends the next token.
    GpuChooses,
    /// The CPU sends the next token before the last one is done.
    TwoAhead,
}

/// Every rung changes one thing.
pub struct Rung {
    pub name: &'static str,
    pub line: Line,
    /// Commands before a command buffer is sent early.
    pub piece: usize,
    /// Give all memory back after every token, as `write` did until episode 11.
    pub gives_back: bool,
    pub way: Way,
}

const ALL: usize = usize::MAX;

const fn rung(name: &'static str, line: Line, piece: usize, gives_back: bool, way: Way) -> Rung {
    Rung { name, line, piece, gives_back, way }
}

pub const RUNGS: [Rung; 11] = [
    rung("as in episode 11", Line::Stops, ALL, true, Way::Anew),
    rung("the memory is kept", Line::Stops, ALL, false, Way::Anew),
    rung("no stop for new numbers", Line::Early, ALL, false, Way::Anew),
    rung("sent in pieces of 128", Line::Early, 128, false, Way::Anew),
    rung("sent in pieces of 32", Line::Early, 32, false, Way::Anew),
    rung("sent in pieces of 8", Line::Early, 8, false, Way::Anew),
    rung("side by side", Line::SideBySide, 32, false, Way::Anew),
    rung("rounds and planned memory", Line::Planned, 32, false, Way::Anew),
    rung("played from a recording", Line::Planned, 32, false, Way::Played),
    rung("the GPU chooses", Line::Planned, 32, false, Way::GpuChooses),
    rung("two on their way", Line::Planned, 32, false, Way::TwoAhead),
];

impl Rung {
    pub fn set(&self, gpu: &Gpu) {
        gpu.line.set(self.line);
        gpu.piece.set(self.piece);
        gpu.tidy();
    }
}

/// So many tokens before the clock starts: the recording is made.
pub const WARM_UP: usize = 6;

/// Read this many tokens, a piece at a time. The cache has room for more: the place has been moved already.
pub fn read(gpu: &Gpu, model: &Model, past: usize) -> Cache {
    gpu.line.set(Line::Planned);
    let ids: Vec<u32> = (0..=past as u32).map(|i| 100 + i * 7 % 1000).collect();
    let mut cache = vec![None; model.config.layers];
    for piece in ids[..past].chunks(64).chain([&ids[past..]]) {
        model.forward(&mut Tape::new(gpu), &gpu.ids(piece), 1, Some(&mut cache));
        gpu.wait();
        gpu.tidy();
    }
    // Forget the last one again.
    cache.iter_mut().flatten().for_each(|(k, v)| (k.shape[1], v.shape[1]) = (past, past));
    cache
}

/// Go on with the text in the cache: `WARM_UP` tokens, and then `count` with the clock.
pub fn run(gpu: &Gpu, model: &Model, cache: &Cache, rung: &Rung, count: usize) -> Run {
    rung.set(gpu);
    let mut cache = cache.clone(); // names for the same memory, not a copy of it
    let choose = |scores: &Tensor| {
        let scores = gpu.read(scores);
        gpu.timeline.time("choose", || pick(&scores, 0.0, &mut Rng(0)))
    };
    let mut result = Run { count, ..Run::default() };
    if rung.way == Way::Anew {
        let mut new = 7;
        for n in 0..WARM_UP + count {
            if n == WARM_UP {
                gpu.timeline.start();
                result.start = now();
            }
            let ids = gpu.ids(&[new]);
            let scores = gpu.timeline.time("walk through the model", || {
                let mut tape = Tape::new(gpu);
                let scores = model.forward(&mut tape, &ids, 1, Some(&mut cache));
                tape.finish(scores)
            });
            new = choose(&scores);
            drop(scores);
            if rung.gives_back {
                gpu.timeline.time("give the memory back", || gpu.tidy());
            }
        }
    } else {
        let mut writer = Writer::after(gpu, model, cache, rung.way != Way::Played);
        let mut newest = writer.next(&gpu.ids(&[7]));
        for n in 0..WARM_UP + count {
            if n == WARM_UP {
                gpu.timeline.start();
                result.start = now();
            }
            if rung.way == Way::Played {
                newest = writer.next(&gpu.ids(&[choose(&newest)]));
                continue;
            }
            let number = gpu.commit();
            let this = newest.clone();
            if rung.way == Way::TwoAhead {
                newest = writer.next(&newest);
                gpu.commit();
            }
            gpu.finish(number);
            std::hint::black_box(gpu.look::<u32>(&this)[0]);
            if rung.way == Way::GpuChooses {
                newest = writer.next(&newest);
            }
        }
    }
    result.end = now();
    gpu.wait(); // the last commands are noted too
    result.spans = gpu.timeline.stop();
    result
}

const COUNT: usize = 24;
const RUNS: usize = 9;

/// Returns what goes into film/replay-token.json.
pub fn token(bench: &Bench, folders: &[(&str, &str)]) -> Result<String, Box<dyn Error>> {
    let (mut rows, mut drawn) = (vec![], vec![]);
    for (weights, folder) in folders {
        let gpu = Gpu::new();
        let model = Model::open(&gpu, folder)?;
        for past in [64, 1024] {
            let cache = read(&gpu, &model, past);
            for rung in &RUNGS {
                let label = format!("{weights} {past} {}", rung.name);
                let once = || run(&gpu, &model, &cache, rung, COUNT);
                let time = bench.runs(&label, RUNS, false, once);
                let memory = gpu.memory();
                println!(
                    "  {label:<44} {:>7.3} 毫秒,GPU {:>7.3},停着 {:>6.3},命令缓冲 {}",
                    time.ms,
                    time.field("gpu_ms"),
                    time.field("gpu_stands_still_ms"),
                    time.field("command_buffers")
                );
                rows.push(format!(
                    "{{\"weights\":{weights:?},\"already_there\":[{},{}],\"rung\":{:?},\"tokens_per_second\":{:.2},\"gpu_bytes\":{memory},{}}}",
                    past + WARM_UP,
                    past + WARM_UP + COUNT,
                    rung.name,
                    1e3 / time.ms,
                    time.json
                ));
            }
            // One token to draw, on the first rung, the last one and two in between.
            for rung in [0, 4, 8, 10].map(|i| &RUNGS[i]) {
                let label = format!("{weights} {past} {} drawn", rung.name);
                let time = bench.runs(&label, RUNS, true, || run(&gpu, &model, &cache, rung, 3));
                drawn.push(format!(
                    "{{\"weights\":{weights:?},\"already_there\":{past},\"rung\":{:?},\"tokens\":3,{}}}",
                    rung.name, time.json
                ));
            }
        }
    }
    Ok(format!("\"rungs\":[\n{}\n],\n\"drawn\":[\n{}\n]", rows.join(",\n"), drawn.join(",\n")))
}
