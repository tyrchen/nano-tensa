//! Side by side, in shared memory, played again: not a single answer may change. The plan is checked against the plain
//! definition of what it should be, recordings by examples/replay/safe.rs, and whole models against the engine that
//! runs one command after the other.

#[path = "../examples/fuse/reference.rs"]
mod reference;
#[path = "../examples/replay/safe.rs"]
mod safe;

use nano_tensa::ahead::{self, Writer};
use nano_tensa::data::Rng;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::learner::Learner;
use nano_tensa::model::{Config, Habits, Model, Parts};
use nano_tensa::replay::{Change, Life, Line, Recording, Touched, Uses, follow, lives, rounds, share};
use nano_tensa::tape::Tape;
use nano_tensa::timeline::now;
use nano_tensa::train::AdamW;
use nano_tensa::write::{self, pick};
use reference::define;
use safe::{complaints, loud};

const ALL: [Line; 4] = [Line::Stops, Line::Early, Line::SideBySide, Line::Planned];

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

fn random(rng: &mut Rng, count: usize) -> Vec<f32> {
    (0..count).map(|_| rng.normal()).collect()
}

/// A list of commands on a few blocks, each reading up to three and writing one or two.
fn some_uses(rng: &mut Rng) -> Vec<Uses> {
    let one = |rng: &mut Rng| {
        let reads = (0..below(rng, 4)).map(|_| below(rng, 9)).collect();
        Uses { reads, writes: (0..1 + below(rng, 2)).map(|_| below(rng, 9)).collect() }
    };
    (0..20).map(|_| one(rng)).collect()
}

fn disturb(a: &Uses, b: &Uses) -> bool {
    let share = |a: &[usize], b: &[usize]| a.iter().any(|x| b.contains(x));
    share(&a.writes, &b.reads) || share(&a.reads, &b.writes) || share(&a.writes, &b.writes)
}

#[test]
fn a_command_waits_for_those_it_disturbs() {
    let mut rng = Rng(1);
    for _ in 0..300 {
        let list = some_uses(&mut rng);
        let (mut touched, mut since) = (Touched::default(), 0);
        for (i, uses) in list.iter().enumerate() {
            let right = list[since..i].iter().any(|before| disturb(before, uses));
            assert_eq!(touched.add(uses), right, "command {i} of {list:?}");
            if right {
                since = i;
            }
        }
    }
}

#[test]
fn rounds_are_as_early_as_they_can_be() {
    let mut rng = Rng(2);
    for _ in 0..300 {
        let list = some_uses(&mut rng);
        let mut right: Vec<usize> = vec![];
        for (i, uses) in list.iter().enumerate() {
            let after = (0..i).filter(|&j| disturb(&list[j], uses)).map(|j| right[j] + 1);
            right.push(after.max().unwrap_or(0));
        }
        assert_eq!(rounds(&list), right, "{list:?}");
    }
}

#[test]
fn a_life_goes_from_the_first_round_to_the_last() {
    let uses = |reads: &[usize], writes: &[usize]| Uses { reads: reads.to_vec(), writes: writes.to_vec() };
    let list = [uses(&[], &[0]), uses(&[0], &[1]), uses(&[0, 1], &[2])];
    let life = |bytes, first, last| Life { bytes, first, last };
    assert_eq!(lives(&list, &[0, 3, 5], &[10, 20, 30]), [life(10, 0, 5), life(20, 3, 5), life(30, 5, 5)]);
}

#[test]
fn results_that_meet_do_not_share_a_place() {
    let mut rng = Rng(3);
    for _ in 0..200 {
        let one = |rng: &mut Rng| {
            let first = below(rng, 30);
            Life { bytes: 1 + below(rng, 5000), first, last: first + below(rng, 10) }
        };
        let lives: Vec<Life> = (0..40).map(|_| one(&mut rng)).collect();
        let (places, whole) = share(&lives);
        let end = |i: usize| places[i] + lives[i].bytes;
        for i in 0..lives.len() {
            assert!(places[i].is_multiple_of(16) && end(i) <= whole);
            for j in 0..i {
                let apart = end(i) <= places[j] || end(j) <= places[i];
                assert!(apart || !lives[i].meets(&lives[j]), "{:?} at {}", (lives[i], lives[j]), places[i]);
            }
        }
        let together = |round| {
            let there = lives.iter().filter(|life| (life.first..=life.last).contains(&round));
            there.map(|life| life.bytes).sum::<usize>()
        };
        let least = (0..40).map(together).max().unwrap();
        assert!(whole >= least && whole < 2 * least, "{whole} bytes, and {least} would be the least");
    }
}

#[test]
fn only_what_grows_by_one_is_followed() {
    assert_eq!(follow(&[5, 7, 9], &[5, 8, 10]), Some(vec![1, 2]));
    assert_eq!(follow(&[5, 7], &[5, 7]), Some(vec![]));
    assert_eq!(follow(&[5, 7], &[5, 9]), None);
    assert_eq!(follow(&[5, 7], &[4, 7]), None);
    assert_eq!(follow(&[5, 7], &[5, 7, 9]), None);
}

// ---------- programs ----------

/// Steps in any order, on values of three shapes, some of them forgotten halfway, with new numbers from the CPU and
/// steps that write over something in between. Whatever is still held at the end must be right.
#[test]
fn random_programs_match_the_definition() {
    let shapes = [[1, 6, 64], [1, 6, 64], [1, 1, 100]];
    for (line, fuse) in ALL.into_iter().flat_map(|line| [Fuse::Off, Fuse::Best].map(|fuse| (line, fuse))) {
        let gpu = Gpu::new();
        gpu.line.set(line);
        gpu.fuse.set(fuse);
        gpu.piece.set(3);
        let mut rng = Rng(11);
        for program in 0..60 {
            let mut values: Vec<(Option<Tensor>, Vec<f64>, [usize; 3])> = vec![];
            for i in 0..26 {
                let shape = shapes[i % 3];
                if i < 6 || i == 15 {
                    let numbers = random(&mut rng, shape.iter().product());
                    let wide = numbers.iter().map(|&x| x as f64).collect();
                    values.push((Some(gpu.tensor(&numbers, shape)), wide, shape));
                    continue;
                }
                let held = |values: &[(Option<Tensor>, Vec<f64>, [usize; 3])]| -> Vec<usize> {
                    (0..values.len()).filter(|&j| values[j].0.is_some() && values[j].2 == shape).collect()
                };
                let there = held(&values);
                let [a, b, over] = [0; 3].map(|_| there[below(&mut rng, there.len())]);
                let name = ["add", "relu_back", "silu", "rmsnorm"][below(&mut rng, 4)];
                let two = ["add", "relu_back"].contains(&name);
                let right = define(name, &values[a].1, if two { &values[b].1 } else { &[] }, shape[2]);
                let largest = right.iter().fold(0.0f64, |most, x| most.max(x.abs()));
                if !(0.05..1e3).contains(&largest) {
                    continue; // nothing but rounding is left, or too much
                }
                let (x, y) = (values[a].0.clone().unwrap(), values[b].0.clone().unwrap());
                // Now and then write over a value that others have read.
                let again = below(&mut rng, 5) == 0 && over != a && over != b;
                let result = if again { values[over].0.clone().unwrap() } else { gpu.empty(shape) };
                let tensors = if two { vec![&x, &y, &result] } else { vec![&x, &result] };
                if name == "rmsnorm" {
                    gpu.run(name, &tensors, &[shape[2] as u32, 1e-6f32.to_bits()], [shape[1], 1, 1]);
                } else {
                    gpu.run(name, &tensors, &[], [x.len(), 1, 1]);
                }
                if again {
                    values[over].1 = right;
                } else {
                    values.push((Some(result), right, shape));
                }
                if there.len() > 2 && below(&mut rng, 2) == 0 {
                    values[there[below(&mut rng, there.len())]].0 = None;
                }
            }
            for (i, (tensor, right, _)) in values.iter().enumerate() {
                let Some(tensor) = tensor else { continue };
                let largest = right.iter().fold(1.0f64, |most, x| most.max(x.abs()));
                for (got, right) in gpu.read(tensor).iter().zip(right) {
                    let far = (*got as f64 - right).abs();
                    assert!(
                        far <= 1e-4 * largest,
                        "{line:?}, {fuse:?}, program {program}, value {i}: {far} away"
                    );
                }
            }
        }
    }
}

// ---------- whole models ----------

fn models() -> [Config; 2] {
    let small = Config { vocab: 50, context: 64, dim: 32, heads: 4, layers: 2, parts: Parts::Small };
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    [small, Config { parts, ..small }]
}

fn compare(what: &str, got: &[f32], right: &[f32], allowed: f32) {
    assert_eq!(got.len(), right.len());
    let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
    let far = got.iter().zip(right).map(|(x, y)| if x.is_finite() { (x - y).abs() } else { f32::INFINITY });
    let far = far.fold(0.0f32, f32::max);
    assert!(far <= allowed * largest, "{what}: {far} away, the largest number is {largest}");
}

/// Tokens, some of them twice, and targets, some of which do not count.
fn lesson(gpu: &Gpu, step: u32) -> [Tensor; 2] {
    let ids: Vec<u32> = (0..40).map(|i| (i * i + step) % 50).collect();
    let targets: Vec<u32> = (0..40).map(|i| (i * 7 + 3 + step) % 53).collect();
    [gpu.ids(&ids), gpu.ids(&targets)]
}

/// One step in the ordinary way. The loss of every token.
fn ordinary(gpu: &Gpu, model: &Model, optimizer: &mut AdamW, [tokens, targets]: &[Tensor; 2]) -> Tensor {
    let mut tape = Tape::forgetful(gpu);
    let scores = model.forward(&mut tape, tokens, 2, None);
    let loss = tape.cross_entropy(scores, targets);
    let seed = tape.value(loss);
    tape.backward(loss, seed);
    optimizer.step(&tape, model, 1e-3, 40);
    tape.finish(loss)
}

/// Three steps on every line, and three from a recording with two of them on their way: the same losses, and the
/// same weights at the end.
#[test]
fn a_model_learns_the_same() {
    let gpu = Gpu::new();
    for config in models() {
        let run = |line: Line, played: bool| {
            gpu.line.set(line);
            let model = loud(&gpu, config);
            let (mut learner, mut optimizer) = (Learner::new(&gpu, &model), AdamW::new(&gpu, &model));
            let step = |step| {
                let both = lesson(&gpu, step);
                if played {
                    learner.step(&both[0], &both[1], 2, 1e-3, 40)
                } else {
                    ordinary(&gpu, &model, &mut optimizer, &both)
                }
            };
            let losses: Vec<Tensor> = (0..3).map(step).collect();
            let losses: Vec<f32> = losses.iter().flat_map(|loss| gpu.read(loss)).collect();
            let weights: Vec<f32> = model.weights.iter().flat_map(|weight| gpu.read(weight)).collect();
            [losses, weights]
        };
        let right = run(Line::Stops, false);
        for (line, played) in ALL.map(|line| (line, false)).into_iter().chain([(Line::Planned, true)]) {
            for (got, right) in run(line, played).iter().zip(&right) {
                compare(&format!("{:?}, {line:?}, played: {played}", config.parts), got, right, 2e-5);
            }
        }
    }
}

/// Long enough for the cache to move twice, with a question of several tokens in front.
#[test]
fn a_model_writes_the_same() {
    let gpu = Gpu::new();
    for config in models() {
        let room = if config.parts == Parts::Small { 59 } else { 600 };
        let model = loud(&gpu, config);
        let question = [3, 1, 4, 1, 5];
        let write = |line: Line, played: bool| {
            gpu.line.set(line);
            let mut all = vec![];
            let write = if played { ahead::write } else { write::write };
            let written = write(&gpu, &model, &question, room, |scores: &[f32]| {
                all.extend_from_slice(scores);
                Some(pick(scores, 0.0, &mut Rng(0)))
            });
            (written, all)
        };
        let right = write(Line::Stops, false);
        for (line, played) in ALL.map(|line| (line, false)).into_iter().chain([(Line::Planned, true)]) {
            let (written, scores) = write(line, played);
            assert_eq!(written, right.0, "{line:?}, played: {played}");
            compare(&format!("{:?}, {line:?}, played: {played}", config.parts), &scores, &right.1, 1e-5);
        }
        let mut seen = vec![];
        let ahead = ahead::write_ahead(&gpu, &model, &question, room, |id| {
            seen.push(id);
            seen.len() < room - 7
        });
        assert_eq!(ahead, right.0[..room - 7], "the GPU chooses, and goes ahead");
        assert_eq!(seen, ahead);
    }
}

/// Every list of a token and of a step, looked at by somebody who trusts nothing.
#[test]
fn recordings_are_safe() {
    let gpu = Gpu::new();
    for config in models() {
        let model = loud(&gpu, config);
        for fuse in [Fuse::Off, Fuse::Chains, Fuse::Best] {
            gpu.fuse.set(fuse);
            let mut learner = Learner::new(&gpu, &model);
            let [tokens, targets] = lesson(&gpu, 0);
            learner.step(&tokens, &targets, 2, 0.0, 40);
            let mut writer = Writer::new(&gpu, &model, true);
            let mut id = writer.read(&gpu.ids(&[1, 2, 3]));
            (0..5).for_each(|_| id = writer.next(&id));
            gpu.wait();
            for recording in [learner.recording().unwrap(), writer.recording().unwrap()] {
                assert_eq!(complaints(recording), Vec::<String>::new(), "{fuse:?}");
                assert!(recording.steps.iter().filter(|step| step.waits).count() < recording.steps.len() - 1);
            }
        }
    }
}

/// Run every command by itself and look at all its memory before and after. What has changed must be what it says it
/// writes: a barrier is only as good as that.
#[test]
fn kernels_write_what_they_say() {
    let gpu = Gpu::new();
    gpu.attention.set(nano_tensa::attention::Attention::Stream);
    let mut seen = std::collections::BTreeSet::new();
    let mut check = |recording: &Recording| {
        let look = |step: &nano_tensa::replay::Step| -> Vec<Vec<u32>> {
            let part = |place: &nano_tensa::replay::Place| {
                let whole = place.block.reshape([1, 1, place.block.len()]);
                let all = gpu.look::<u32>(&whole);
                all[(place.offset / 4).min(all.len())..((place.offset + place.bytes) / 4).min(all.len())]
                    .to_vec()
            };
            step.places.iter().map(part).collect()
        };
        gpu.wait();
        for step in &recording.steps {
            let before = look(step);
            let alone =
                Recording { steps: vec![step.clone()], sheet: Default::default(), bytes: 0, uploads: vec![] };
            gpu.play(&alone, &Change::default()).unwrap();
            gpu.wait();
            for (i, (old, new)) in before.iter().zip(look(step)).enumerate() {
                assert!(step.writes[i] || *old == new, "{} has changed its tensor {i} in secret", step.name);
            }
            seen.insert(step.name.clone());
        }
    };
    for config in models() {
        let model = loud(&gpu, config);
        for fuse in [Fuse::Off, Fuse::Best] {
            gpu.fuse.set(fuse);
            let mut learner = Learner::new(&gpu, &model);
            let [tokens, targets] = lesson(&gpu, 0);
            learner.step(&tokens, &targets, 2, 1e-3, 40);
            check(learner.recording().unwrap());
            let mut writer = Writer::new(&gpu, &model, true);
            let mut id = writer.read(&gpu.ids(&[1, 2, 3]));
            (0..4).for_each(|_| id = writer.next(&id));
            check(writer.recording().unwrap());
        }
    }
    for name in
        ["adamw", "embed_add", "put_rows", "attend_row", "cross_entropy", "cross_entropy_row", "likeliest"]
    {
        assert!(seen.contains(name), "{name} was not among {seen:?}");
    }
}

// ---------- when a recording is of no use ----------

fn recorded<'a>(gpu: &'a Gpu, model: &'a Model) -> Writer<'a> {
    let mut writer = Writer::new(gpu, model, false);
    writer.read(&gpu.ids(&[1, 2, 3]));
    (0..3).for_each(|i| drop(writer.next(&gpu.ids(&[i]))));
    writer
}

#[test]
fn another_shape_is_refused() {
    let gpu = Gpu::new();
    let model = loud(&gpu, models()[1]);
    let writer = recorded(&gpu, &model);
    let recording = writer.recording().unwrap();
    let old = &recording.uploads[0];
    let refused = |new: &Tensor| {
        let change = Change { later: 1, tensors: &[(old, new)], numbers: None };
        gpu.play(recording, &change).unwrap_err()
    };
    let [_, _, width] = old.shape;
    assert!(refused(&gpu.empty([1, 2, width])).contains("recorded for"));
    let stranger = gpu.empty([1, 1, 1]);
    let change = Change { later: 1, tensors: &[(&stranger, &stranger)], numbers: None };
    assert!(gpu.play(recording, &change).unwrap_err().contains("does not use"));
}

/// The cache begins with 3 rows, moves to 256 with the first new one, and is full after 252 more.
#[test]
fn a_full_cache_ends_a_recording() {
    let gpu = Gpu::new();
    let model = loud(&gpu, models()[1]);
    let mut writer = recorded(&gpu, &model);
    let recording = writer.recording().unwrap();
    assert_eq!(recording.room(), 256 - 6);
    let play = |later| recording.fits(&Change { later, ..Change::default() });
    assert!(play(250).is_ok());
    assert!(play(251).unwrap_err().contains("room"));
    // The writer notices by itself, and plays again after three tokens in the ordinary way.
    (0..252).for_each(|_| drop(writer.next(&gpu.ids(&[7]))));
    assert_eq!(writer.played, 250);
    assert!(writer.recording().is_none());
    (0..3).for_each(|_| drop(writer.next(&gpu.ids(&[7]))));
    assert_eq!(writer.played, 252);
    assert_eq!(writer.recording().unwrap().room(), 512 - 259);
}

/// New numbers from the CPU never land in memory that the GPU is still working with.
#[test]
fn the_cpu_does_not_write_over_work_in_flight() {
    let gpu = Gpu::new();
    gpu.fuse.set(Fuse::Off);
    let count = 1 << 22;
    let shape = [1, 1024, count / 1024];
    let mut results = vec![];
    for i in 0..6 {
        let x = gpu.tensor(&vec![i as f32; count], shape);
        let y = gpu.empty(shape);
        gpu.run("add", &[&x, &x, &y], &[], [count, 1, 1]);
        gpu.send_list();
        gpu.commit();
        results.push(y); // and x goes back to the pool
    }
    for (i, y) in results.iter().enumerate() {
        assert!(gpu.read(y).iter().all(|&y| y == 2.0 * i as f32), "result {i}");
    }
}

#[test]
fn the_cpu_and_the_gpu_have_the_same_clock() {
    let gpu = Gpu::new();
    gpu.timeline.start();
    let before = now();
    let x = gpu.tensor(&vec![1.0; 1 << 20], [1, 1024, 1024]);
    gpu.read(&gpu.matmul(&x, false, &x, false));
    let after = now();
    let spans = gpu.timeline.stop();
    let work = spans.iter().find(|span| span.what == "GPU").unwrap();
    assert!(before < work.start && work.start < work.end && work.end < after, "{before} {work:?} {after}");
    assert!(gpu.timeline.stop().is_empty());
}
