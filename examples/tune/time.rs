//! How long is a training step? The same eight poems, three ways. Needs a quiet GPU, and waits
//! for it, but not long: the machine may be shared. With `now` it does not wait, and the numbers are provisional.

use crate::bench::Bench;
use crate::chip::Chip;
use crate::idle::Quiet;
use crate::lab::Lab;
use crate::skills::Skill;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::small;
use nano_tensa::tape::Tape;
use nano_tensa::train::AdamW;
use nano_tensa::tune::{Example, Tuner, forward_loss, gather};
use std::error::Error;
use std::time::{Duration, Instant};

const RUNS: [usize; 2] = [2, 7];
/// Seconds to wait for one number, and for all of them.
const PATIENCE: [u64; 2] = [40, 180];

/// Milliseconds on the wall and on the GPU's own clock.
fn both(bench: &Bench, gpu: &Gpu, name: &str, work: &mut dyn FnMut()) -> String {
    let wall = bench.time_runs(&format!("{name} wall"), RUNS, || {
        let clock = Instant::now();
        work();
        gpu.wait();
        clock.elapsed().as_secs_f64() * 1e3
    });
    let on_the_gpu = bench.time_runs(&format!("{name} gpu"), RUNS, || {
        gpu.wait();
        gpu.seconds.set(0.0);
        work();
        gpu.wait();
        gpu.seconds.get() * 1e3
    });
    println!("  {name:<40} 墙上 {:>7.1} 毫秒,GPU {:>7.1} 毫秒", wall.ms, on_the_gpu.ms);
    format!("{{\"what\":{name:?},\n \"wall\":{{{}}},\n \"gpu\":{{{}}}}}", wall.json, on_the_gpu.json)
}

pub fn time(folder: &str, four: &str, now: bool) -> Result<(), Box<dyn Error>> {
    let [one, all] = PATIENCE.map(|seconds| Duration::from_secs(if now { 0 } else { seconds }));
    let chip = Chip::new(Quiet::new(one, all, &[]));
    let bench = Bench::new(&chip, "tune");
    let lab = Lab::new(folder, None)?;
    let gpu = &lab.gpu;
    let examples = lab.examples(&Skill::Poem.split().train[..8]);
    let examples: Vec<&Example> = examples.iter().collect();
    let mut rows = vec![];
    let mut model = Model::open(gpu, folder)?;
    {
        let mut all = AdamW::new(gpu, &model);
        rows.push(both(&bench, gpu, "all weights learn", &mut || {
            let mut tape = Tape::forgetful(gpu);
            let (loss, counted) = forward_loss(&mut tape, &model, &examples);
            let seed = tape.value(loss);
            tape.backward(loss, seed);
            all.step(&tape, &model, 0.0, counted); // a rate of 0: always the same work on the same model
        }));
    }
    gpu.tidy();
    small::attach(gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
    let mut time = |model: &Model, name: &str| {
        let mut tuner = Tuner::new(gpu, model);
        rows.push(both(&bench, gpu, name, &mut || {
            tuner.step(gpu, model, &gather(gpu, model, &examples, 8), 0.0);
        }));
    };
    time(&model, "q and v");
    drop(model);
    gpu.tidy();
    let mut model = Model::open(gpu, four)?;
    small::attach(gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
    time(&model, "q and v, beside 4 bits");
    let provisional = bench.provisional.get();
    crate::save(
        "film/tune-time.json",
        &format!("\"provisional\":{provisional},\"examples\":8,\"rows\":[\n{}\n]", rows.join(",\n")),
    )
}
