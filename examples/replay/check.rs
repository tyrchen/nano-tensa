//! Is the executor right, and would anybody notice if it were not? Random programs are recorded, spoiled and played
//! again. No clock, no model file.

use crate::safe::{complaints, loud, numbers};
use nano_tensa::ahead::{Writer, place, write};
use nano_tensa::data::Rng;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{Cache, Config, Habits, Model, Parts};
use nano_tensa::replay::{Change, Life, Recording, lives, share};
use nano_tensa::tape::Tape;

const PROGRAMS: usize = 100;
const SHAPE: [usize; 3] = [1, 256, 256];

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

/// A program of 24 small steps, recorded, and the results that somebody still holds at the end.
fn program(gpu: &Gpu, rng: &mut Rng) -> (Recording, Vec<Tensor>) {
    let count = SHAPE.iter().product();
    let numbers: Vec<f32> = (0..count).map(|_| rng.normal()).collect();
    let inputs = [0; 3].map(|_| {
        let from = below(rng, count);
        gpu.tensor(&[&numbers[from..], &numbers[..from]].concat(), SHAPE)
    });
    let (held, recording) = gpu.record(|| {
        let mut values = inputs.to_vec();
        for _ in 0..24 {
            // Mostly the newest values, so that there is something to wait for.
            let [a, b] = [0; 2].map(|_| values[values.len() - 1 - below(rng, 5.min(values.len()))].clone());
            let y = gpu.empty(SHAPE);
            match below(rng, 3) {
                0 => gpu.run("add", &[&a, &b, &y], &[], [count, 1, 1]),
                1 => gpu.run("relu_back", &[&a, &b, &y], &[], [count, 1, 1]),
                _ => gpu.run("rmsnorm", &[&a, &y], &[SHAPE[2] as u32, 1e-6f32.to_bits()], [SHAPE[1], 1, 1]),
            }
            values.push(y);
        }
        values.split_off(values.len() - 2)
    });
    (recording, held)
}

/// Play it into memory that is full of rubbish: what an earlier run has left there would hide a mistake.
fn play(gpu: &Gpu, recording: &Recording, held: &[Tensor]) -> Vec<Vec<f32>> {
    let rubbish = |old: &Tensor| gpu.tensor(&vec![1e6; old.len()], old.shape);
    // The block that the results in between share, if there are any.
    let numbers = numbers(recording);
    let places =
        recording.steps.iter().zip(&numbers).flat_map(|(step, numbers)| step.places.iter().zip(numbers));
    let block =
        places.filter(|&(_, &n)| recording.sheet.inner[n]).map(|(place, _)| place.block.clone()).next();
    let old: Vec<Tensor> = held.iter().cloned().chain(block).collect();
    let new: Vec<Tensor> = old.iter().map(rubbish).collect();
    let tensors: Vec<(&Tensor, &Tensor)> = old.iter().zip(&new).collect();
    gpu.play(recording, &Change { tensors: &tensors, ..Change::default() }).unwrap();
    new[..held.len()].iter().map(|tensor| gpu.read(tensor)).collect()
}

/// Leave out one barrier.
fn no_barrier(recording: &mut Recording, rng: &mut Rng) {
    let waiting: Vec<usize> = (0..recording.steps.len()).filter(|&n| recording.steps[n].waits).collect();
    recording.steps[waiting[below(rng, waiting.len())]].waits = false;
}

/// Every place is given away one round before the last command that needs it.
fn too_early(recording: &mut Recording, _: &mut Rng) {
    let sheet = &recording.sheet;
    let all = lives(&sheet.uses, &sheet.rounds, &sheet.bytes);
    let wanted: Vec<usize> = (0..all.len()).filter(|&n| sheet.inner[n]).collect();
    let short = |life: Life| Life { last: life.last.saturating_sub(1).max(life.first), ..life };
    let (places, _) = share(&wanted.iter().map(|&n| short(all[n])).collect::<Vec<Life>>());
    let numbers = numbers(recording);
    for (step, numbers) in recording.steps.iter_mut().zip(numbers) {
        for (place, block) in step.places.iter_mut().zip(numbers) {
            if let Some(at) = wanted.iter().position(|&n| n == block) {
                place.offset = places[at];
            }
        }
    }
}

type Mistake = fn(&mut Recording, &mut Rng);
const MISTAKES: [(&str, Mistake); 2] =
    [("a missing barrier", no_barrier), ("a place given away one round too early", too_early)];

/// One long command, and one that needs its result. How many numbers are wrong without the barrier between them?
fn without_a_barrier(gpu: &Gpu) -> [usize; 3] {
    let shape = [1, 64, 1 << 16]; // a single thread for every row: the first command takes its time
    let count = shape.iter().product();
    let x = gpu.tensor(&vec![3.0; count], shape);
    let (y, mut recording) = gpu.record(|| {
        let (even, y) = (gpu.empty(shape), gpu.empty(shape));
        gpu.run("rmsnorm", &[&x, &even], &[shape[2] as u32, 1e-6f32.to_bits()], [shape[1], 1, 1]);
        gpu.run("add", &[&even, &even, &y], &[], [count, 1, 1]);
        y
    });
    let right = play(gpu, &recording, std::slice::from_ref(&y)).remove(0);
    recording.steps[1].waits = false;
    let wrong = play(gpu, &recording, std::slice::from_ref(&y)).remove(0);
    let count_wrong = |got: &[f32]| got.iter().filter(|x| (**x - 2.0).abs() > 1e-3).count();
    [count, count_wrong(&right), count_wrong(&wrong)]
}

// ---------- played again, but not as it should be ----------

/// What a careless writer does with the recording of a token.
#[derive(Clone, Copy, PartialEq)]
enum Careless {
    No,
    OldPosition,
    OldAngles,
    FullCache,
}

/// A tiny Qwen3 with random weights reads 200 tokens, and 80 more from a recording. The scores after every one of
/// those must be the ordinary ones. Returns how many are not, and which was the first.
fn careless(gpu: &Gpu, model: &Model, how: Careless) -> (usize, usize) {
    let text: Vec<u32> = (0..282).map(|i| (i * i + 3) % 50).collect();
    let ordinary = |cache: &mut Cache, id: &Tensor| {
        let mut tape = Tape::new(gpu);
        let scores = model.forward(&mut tape, id, 1, Some(cache));
        tape.finish(scores)
    };
    let mut cache: Cache = vec![None; model.config.layers];
    drop(ordinary(&mut cache, &gpu.ids(&text[..199])));
    drop(ordinary(&mut cache, &gpu.ids(&text[199..200])));
    // A second cache that goes on in the ordinary way.
    let mut other: Cache = vec![None; model.config.layers];
    drop(ordinary(&mut other, &gpu.ids(&text[..200])));

    let id = gpu.ids(&text[200..201]);
    let (_, before) = gpu.record(|| ordinary(&mut cache, &id));
    let id = gpu.ids(&text[201..202]);
    let (scores, mut recording) = gpu.record(|| ordinary(&mut cache, &id));
    assert!(recording.learn(&before));
    drop(ordinary(&mut other, &gpu.ids(&text[200..202])));
    if how == Careless::FullCache {
        // `room` looks for this name. Now it does not see how long the cache is.
        recording
            .steps
            .iter_mut()
            .filter(|step| step.name == "put_rows")
            .for_each(|step| step.name.push('?'));
    }
    let (mut wrong, mut first) = (0, 0);
    for later in 1..=80 {
        let new = gpu.ids(&text[201 + later..202 + later]);
        let right = gpu.read(&ordinary(&mut other, &new));
        let angles = place(gpu, model, 201 + later);
        let got = gpu.empty(scores.shape);
        let angles = if how == Careless::OldAngles { &recording.uploads[0] } else { &angles };
        let tensors = [(&id, &new), (&recording.uploads[0], angles), (&scores, &got)];
        let later_now = if how == Careless::OldPosition { 0 } else { later };
        if gpu.play(&recording, &Change { later: later_now, tensors: &tensors, numbers: None }).is_err() {
            break; // the cache is full, and it was noticed
        }
        let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
        if gpu.read(&got).iter().zip(&right).any(|(x, y)| (x - y).abs() > 1e-4 * largest) {
            wrong += 1;
            first = if wrong == 1 { later } else { first };
        }
    }
    (wrong, first)
}

/// A recording of one token gets two. The check is asked, and then it is ignored. Returns what the check says, and
/// whether the scores are those after the second token.
fn another_shape(gpu: &Gpu, model: &Model) -> (String, bool) {
    let read = |ids: &Tensor, mut cache: Cache| {
        let mut tape = Tape::new(gpu);
        let scores = model.forward(&mut tape, ids, 1, Some(&mut cache));
        tape.finish(scores)
    };
    let none: Cache = vec![None; model.config.layers];
    let (one, two) = (gpu.ids(&[7]), gpu.ids(&[7, 8]));
    let (scores, mut recording) = gpu.record(|| read(&one, none.clone()));
    let change = Change { tensors: &[(&one, &two)], ..Change::default() };
    let said = gpu.play(&recording, &change).unwrap_err();
    for place in recording.steps.iter_mut().flat_map(|step| &mut step.places) {
        if place.block.is(&one) {
            place.block = two.clone();
        }
    }
    gpu.play(&recording, &Change::default()).unwrap();
    let got = gpu.read(&scores);
    let right = gpu.read(&read(&two, none)).split_off(got.len());
    let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
    (said, got.iter().zip(&right).all(|(x, y)| (x - y).abs() <= 1e-4 * largest))
}

/// Going ahead for a long time must not take more and more memory. Bytes after 20 tokens and after 200. The tests cannot
/// ask this: many of them run at the same time, and the system counts the memory of the whole program.
fn memory_comes_back(gpu: &Gpu, model: &Model) -> [usize; 2] {
    let mut writer = Writer::new(gpu, model, true);
    let mut newest = writer.read(&gpu.ids(&[1, 2, 3]));
    let mut last = gpu.commit();
    let mut bytes = vec![];
    for _ in 0..200 {
        newest = writer.next(&newest);
        let number = gpu.commit();
        gpu.finish(std::mem::replace(&mut last, number));
        bytes.push(gpu.memory());
    }
    gpu.wait();
    [bytes[19], bytes[199]]
}

/// Bytes on the GPU after the first text and after the tenth, each a little shorter than the one before. Every text has
/// recordings of its own, and memory of sizes that no other text can use.
fn other_texts(gpu: &Gpu, model: &Model) -> [usize; 2] {
    let bytes: Vec<usize> = (0..10)
        .map(|text| {
            write(gpu, model, &vec![1; 200 - 10 * text], 8, |_| Some(1));
            gpu.memory()
        })
        .collect();
    [bytes[0], bytes[9]]
}

/// Returns what goes into film/replay-check.json.
pub fn check() -> String {
    let gpu = Gpu::new();
    gpu.fuse.set(Fuse::Off); // more commands, more to go wrong
    let mut rows = vec![];
    let mut fine = 0;
    for (which, (name, spoil)) in MISTAKES.into_iter().enumerate() {
        let mut rng = Rng(7);
        let (mut noticed, mut wrong) = (0, 0);
        for number in 0..PROGRAMS {
            let (mut recording, held) = program(&gpu, &mut rng);
            let right: Vec<Vec<f32>> = held.iter().map(|tensor| gpu.read(tensor)).collect();
            if which == 0 {
                assert!(complaints(&recording).is_empty(), "program {number}");
                assert!(play(&gpu, &recording, &held) == right, "program {number}");
                fine += 1;
            }
            spoil(&mut recording, &mut rng);
            noticed += usize::from(!complaints(&recording).is_empty());
            wrong += usize::from(play(&gpu, &recording, &held) != right);
            gpu.tidy();
        }
        println!("  种下 {name}:{PROGRAMS} 个程序,查地址查出 {noticed} 个,真的算错 {wrong} 个");
        assert!(noticed > 0 && wrong > 0, "not caught: {name}");
        rows.push(format!(
            "{{\"mistake\":{name:?},\"programs\":{PROGRAMS},\"noticed_from_the_addresses\":{noticed},\"wrong_numbers\":{wrong}}}"
        ));
    }
    println!("{fine} 个随机的程序,录下来重放,一位不差");
    let [count, with, without] = without_a_barrier(&gpu);
    println!(
        "  两条命令,后一条要用前一条的结果。有屏障错 {with} 个数,没有屏障错 {without} 个,一共 {count} 个"
    );
    assert!(with == 0 && without > 0);

    gpu.fuse.set(Fuse::Best);
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 50, context: 512, dim: 32, heads: 4, layers: 2, parts };
    let model = loud(&gpu, config);
    assert_eq!(careless(&gpu, &model, Careless::No), (0, 0));
    let [early, late] = memory_comes_back(&gpu, &model);
    println!("  两个 token 同时在路上:写了 20 个的时候占 {early} 字节,200 个的时候 {late}");
    assert_eq!(early, late);
    let [first, tenth] = other_texts(&gpu, &model);
    println!("  连着写十段长短不同的话:第一段写完占 {first} 字节,第十段 {tenth}");
    assert!(tenth <= first);
    let (said, right) = another_shape(&gpu, &model);
    println!(
        "  录的是一个 token,拿去放两个:检查说「{said}」;不听它的,分数{}",
        if right { "碰巧对" } else { "不对" }
    );
    assert!(!right);
    // The last one writes behind the end of the cache: nothing comes after it.
    let mut played = vec![];
    for (name, how) in [
        ("the position stays behind", Careless::OldPosition),
        ("the angles are those of the recording", Careless::OldAngles),
        ("the cache is full and it goes on", Careless::FullCache),
    ] {
        let (wrong, first) = careless(&gpu, &model, how);
        println!("  种下 {name}:重放 80 个 token,{wrong} 个的分数不对,第一个是第 {first} 个");
        assert!(wrong > 0, "not caught: {name}");
        played.push(format!(
            "{{\"mistake\":{name:?},\"played\":80,\"wrong\":{wrong},\"first_wrong\":{first}}}"
        ));
    }
    format!(
        "\"random_programs\":{fine},\"wrong\":0,\"planted\":[\n{}\n],\n\"two_commands\":{{\"numbers\":{count},\"wrong_with_the_barrier\":{with},\"wrong_without\":{without}}},\n\"played_carelessly\":[\n{}\n],\n\"bytes_after_20_and_200_tokens\":[{early},{late}],\n\"bytes_after_the_first_and_the_tenth_text\":[{first},{tenth}],\n\"another_shape\":{{\"the_check_says\":{said:?},\"right_if_ignored\":{right}}}",
        rows.join(",\n"),
        played.join(",\n")
    )
}
