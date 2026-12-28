//! What does the KV cache save, and what does it take? One character is timed the way `write_poem` works:
//! read, copy the scores back, choose. First with a cache, then reading everything again.

use crate::Lab;
use crate::chip::Chip;
use crate::idle::{Note, Quiet};
use crate::json::{lines, num};
use crate::open::{WHOLE, same_as_the_engine, write_many};
use nano_tensa::data::{END, Rng};
use nano_tensa::gpu::Gpu;
use nano_tensa::model::{CONFIG, Cache, Config, Model, Parts};
use nano_tensa::product::Way;
use nano_tensa::tape::Tape;
use nano_tensa::train::{SEED, TEMPERATURE};
use nano_tensa::write::{sample, write_poem};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use std::io;
use std::process::Command;
use std::time::{Duration, Instant};

/// Ten times the weights and eight times the text. Its weights are random: it can be timed, not read.
const LARGER: Config =
    Config { vocab: 4096, context: 512, dim: 640, heads: 10, layers: 8, parts: Parts::Small };
const WARM_UP: usize = 10;
const RUNS: usize = 21;
/// See examples/limits: what `Chip::pace` says when the chip runs freely.
const USUAL_PACE: f64 = 6970.0;

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn allocated() -> usize {
    MTLCreateSystemDefaultDevice().unwrap().currentAllocatedSize()
}

/// The next character, from the scores after the last of `new`.
fn step(gpu: &Gpu, model: &Model, new: &[u32], cache: Option<&mut Cache>) -> u32 {
    let mut tape = Tape::new(gpu);
    let scores = model.forward(&mut tape, &gpu.ids(new), 1, cache);
    let scores = gpu.read(&tape.value(scores));
    sample(&scores[scores.len() - model.config.vocab..], TEMPERATURE, &mut Rng(SEED))
}

fn middle(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Milliseconds on the clock and milliseconds of GPU work, one pair per run.
type Runs = Vec<(f64, f64)>;

fn timed(gpu: &Gpu, runs: usize, mut work: impl FnMut()) -> Runs {
    (0..WARM_UP + runs)
        .map(|_| {
            gpu.wait();
            gpu.seconds.set(0.0);
            let clock = Instant::now();
            work();
            (clock.elapsed().as_secs_f64() * 1e3, gpu.seconds.get() * 1e3)
        })
        .skip(WARM_UP)
        .collect()
}

fn agree(runs: &Runs) -> bool {
    let mut gpu: Vec<f64> = runs.iter().map(|r| r.1).collect();
    gpu.sort_by(f64::total_cmp);
    gpu[gpu.len() / 2] < 1.1 * gpu[gpu.len() / 10]
}

fn condition(note: &Note) -> String {
    let [before, during, after] = note.others;
    format!(
        "\"provisional\":{},\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{},\"full_pace\":{},\"steady\":{}",
        note.disturbed || !note.fit || !note.steady,
        note.attempts,
        note.fit,
        note.steady
    )
}

/// The same position timed with and without the cache, in the same quiet moment.
fn sweep(lab: &Lab, chip: &Chip, label: &str, model: &Model, gpu: &Gpu, places: &[usize]) -> Vec<String> {
    let mut rng = Rng(SEED);
    let text: Vec<u32> = (0..model.config.context)
        .map(|i| if i == 0 { END } else { 1 + (rng.next_u64() % (model.config.vocab as u64 - 1)) as u32 })
        .collect();
    let runs = if lab.smoke { 3 } else { RUNS };
    let mut rows = vec![];
    for &before in places {
        // `before` characters have been read; now comes one more.
        let mut filled: Cache = vec![None; model.config.layers];
        if before > 0 {
            step(gpu, model, &text[..before], Some(&mut filled));
        }
        let work = || {
            let with = timed(gpu, runs, || {
                let mut cache = filled.clone();
                step(gpu, model, &text[before..before + 1], Some(&mut cache));
            });
            let without = timed(gpu, runs, || {
                step(gpu, model, &text[..before + 1], None);
            });
            (with, without)
        };
        let fit = || chip.pace() > 0.95 * USUAL_PACE;
        let ((with, without), note) = chip.quiet.moment(fit, work, |(a, b)| agree(a) && agree(b));
        let of = |runs: &Runs| {
            let [wall, gpu] =
                [0, 1].map(|k| runs.iter().map(|r| if k == 0 { r.0 } else { r.1 }).collect::<Vec<f64>>());
            (middle(wall), middle(gpu))
        };
        let ((a, a_gpu), (b, b_gpu)) = (of(&with), of(&without));
        let provisional = note.disturbed || !note.fit || !note.steady;
        println!(
            "{label:>7} {before:>4} there: with {a:>7.3} ms (GPU {a_gpu:>7.3}), without {b:>8.3} ms (GPU {b_gpu:>8.3}), {:>5.2}x{}",
            b / a,
            if provisional { "  provisional" } else { "" }
        );
        let bytes = 2 * model.config.layers * before * model.config.dim * 4;
        rows.push(format!(
            "{{\"already_there\":{before},\"matmul_without_cache\":{:?},\"with_cache_ms\":{},\"with_cache_gpu_ms\":{},\"without_ms\":{},\"without_gpu_ms\":{},\"cache_bytes\":{bytes},{}}}",
            if (before + 1).is_multiple_of(4) { "tiled" } else { "plain" },
            num(a), num(a_gpu), num(b), num(b_gpu), condition(&note)
        ));
    }
    rows
}

/// Write to the end of the context and see what stays behind in the memory pool.
fn growth(config: Config, characters: usize) -> String {
    let gpu = Gpu::as_filmed();
    let model = Model::new(&gpu, config, SEED);
    let mut cache: Cache = vec![None; config.layers];
    gpu.wait();
    let start = allocated();
    let mut next = END;
    let mut rows = vec![];
    for i in 0..characters {
        next = step(&gpu, &model, &[next], Some(&mut cache));
        if (i + 1).is_power_of_two() || i + 1 == characters {
            let live: usize = cache.iter().flatten().map(|(k, v)| (k.len() + v.len()) * 4).sum();
            println!(
                "{:>4} characters: the cache holds {live} bytes, the engine took {}",
                i + 1,
                allocated() - start
            );
            rows.push(format!("[{},{live},{}]", i + 1, allocated() - start));
        }
    }
    let weights: usize = model.weights.iter().map(|w| w.len() * 4).sum();
    format!("{{\"weights_bytes\":{weights},\"characters_cache_bytes_taken_bytes\":[{}]}}", rows.join(","))
}

pub fn cache(lab: &Lab) -> io::Result<()> {
    let model = lab.trained();
    same_as_the_engine(lab, &model);

    // The same characters, with the cache and without it.
    let seeds: Vec<u64> = (1..=lab.many(200) as u64).collect();
    let openings = ["春风", "明月", "江南", "战马"];
    let (mut same, mut characters, mut different) = (0, 0, vec![]);
    for (i, &seed) in seeds.iter().enumerate() {
        let opening = lab.encode(openings[i % 4]);
        let with = write_poem(&lab.gpu, &model, &opening, TEMPERATURE, &mut Rng(seed), |_| ());
        let without =
            write_many(&lab.gpu, &model, &WHOLE, std::slice::from_ref(&opening), TEMPERATURE, &[seed], false);
        characters += with.len() - opening.len();
        same += usize::from(with == without[0]);
        if with != without[0] {
            // The tiled matmul adds up in another order than the plain one, and only the way without a cache
            // ever uses it. Does the difference go away when both use the plain one?
            lab.gpu.way.set(Way::Plain);
            let plain = [true, false].map(|cached| {
                write_many(
                    &lab.gpu,
                    &model,
                    &WHOLE,
                    std::slice::from_ref(&opening),
                    TEMPERATURE,
                    &[seed],
                    cached,
                )
                .remove(0)
            });
            lab.gpu.way.set(Way::Tiled);
            let at = with.iter().zip(&without[0]).take_while(|(a, b)| a == b).count();
            different.push(format!(
                "{{\"seed\":{seed},\"with\":{:?},\"without\":{:?},\"first_different_character\":{},\"same_when_both_use_the_plain_matmul\":{}}}",
                lab.vocab.decode(&with),
                lab.vocab.decode(&without[0]),
                at + 1,
                plain[0] == plain[1]
            ));
            println!("{}", different.last().unwrap());
        }
    }
    println!(
        "{same} of {} poems are the same with and without the cache, {characters} characters",
        seeds.len()
    );

    // With `now`, take the times as they come and mark them.
    let seconds = if lab.now {
        [0, 0]
    } else if lab.smoke {
        [20, 5]
    } else {
        [20, 300]
    };
    let patience = seconds.map(Duration::from_secs);
    let power = shell("pmset -g batt | tr '\\n\\t' '  '");
    let chip = Chip::new(Quiet::new(patience[0], patience[1], &[]));
    let small = sweep(lab, &chip, "nano", &model, &lab.gpu, &[0, 3, 4, 7, 8, 15, 16, 31, 32, 47, 48, 62, 63]);
    let large = {
        let gpu = Gpu::as_filmed();
        let larger = Model::new(&gpu, LARGER, SEED);
        sweep(
            lab,
            &chip,
            "larger",
            &larger,
            &gpu,
            &[0, 7, 8, 31, 32, 63, 64, 127, 128, 255, 256, 383, 384, 510, 511],
        )
    };
    let provisional = small.iter().chain(&large).filter(|row| row.contains("\"provisional\":true")).count();
    let kept = growth(CONFIG, CONFIG.context);
    let kept_large = growth(LARGER, if lab.smoke { 16 } else { 256 });

    let describe = |c: &Config| {
        format!(
            "{{\"vocab\":{},\"context\":{},\"dim\":{},\"heads\":{},\"layers\":{},\"parameters\":{}}}",
            c.vocab,
            c.context,
            c.dim,
            c.heads,
            c.layers,
            c.parameters()
        )
    };
    lab.save(
        "cache.json",
        &format!(
            "{{\"date\":{:?},\"power\":{power:?},\"provisional_rows\":{},\"rows\":{},\n\"same_poems\":{{\"poems\":{},\"same\":{same},\"characters\":{characters},\"those_that_differ\":[{}]}},\n\"runs\":{RUNS},\"warm_up\":{WARM_UP},\"times_are\":\"medians\",\n\"nano\":{{\"weights\":\"trained\",\"config\":{},\n\"times\":{},\n\"memory\":{kept}}},\n\"larger\":{{\"weights\":\"random\",\"config\":{},\n\"times\":{},\n\"memory\":{kept_large}}}}}\n",
            shell("date '+%Y-%m-%d %H:%M'"), provisional, small.len() + large.len(),
            seeds.len(), different.join(","),
            describe(&CONFIG), lines(&small),
            describe(&LARGER), lines(&large)
        ),
    )
}
