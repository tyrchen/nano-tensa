//! One or more tests per blank, and none needs another blank, except the last ones: those need all of them.
//! No test needs a model file, and none depends on how fast this machine is or what else it is doing.

use crate::ahead::{self, Writer};
use crate::data::Rng;
use crate::gpu::{Gpu, Tensor};
use crate::learner::Learner;
use crate::model::{Config, Habits, Model, Parts};
use crate::replay::{
    Change, Life, Line, Place, Recording, Step, Touched, Uses, follow, lives, rounds, share,
};
use crate::tape::Tape;
use crate::train::AdamW;
use crate::write::{self, pick};

/// Blocks of memory are numbers here.
fn uses(reads: &[usize], writes: &[usize]) -> Uses {
    Uses { reads: reads.to_vec(), writes: writes.to_vec() }
}

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

// ---------- 1: does this command have to wait? ----------

fn after(reads: &[usize], writes: &[usize]) -> Touched {
    Touched { read: reads.iter().copied().collect(), written: writes.iter().copied().collect() }
}

#[test]
fn blank_1_a_reader_waits_for_the_writer() {
    let touched = after(&[0], &[1]);
    assert!(touched.holds_back(&uses(&[1], &[2])), "第 1 处:1 号还在写,就有人要读它,必须等");
    assert!(touched.holds_back(&uses(&[3, 1], &[2])), "第 1 处:读两块,其中一块还在写,也必须等");
    assert!(!touched.holds_back(&uses(&[3], &[2])), "第 1 处:3 号和 2 号都没有人碰过,不用等");
}

#[test]
fn blank_1_two_readers_do_not_disturb_each_other() {
    let touched = after(&[0], &[1]);
    assert!(!touched.holds_back(&uses(&[0], &[2])), "第 1 处:两条命令都只读 0 号,不用等");
}

#[test]
fn blank_1_a_writer_waits_for_everybody() {
    let touched = after(&[0], &[1]);
    assert!(touched.holds_back(&uses(&[3], &[0])), "第 1 处:0 号还有人在读,不能往里写");
    assert!(touched.holds_back(&uses(&[3], &[1])), "第 1 处:1 号还有人在写,不能再来一个人写");
}

// ---------- 2: the earliest round ----------

#[test]
fn blank_2_as_early_as_possible() {
    // Two short chains, and a command that needs both: the example of the derivation.
    let list = [uses(&[0], &[1]), uses(&[1], &[2]), uses(&[5], &[3]), uses(&[3], &[4]), uses(&[2, 4], &[6])];
    assert_eq!(rounds(&list), [0, 1, 0, 1, 2], "第 2 处:第三条谁也不用等,应该和第一条同一轮");
    let list = [uses(&[0], &[1]), uses(&[0], &[2]), uses(&[0], &[3])];
    assert_eq!(rounds(&list), [0, 0, 0], "第 2 处:三条都只读 0 号,可以同一轮");
}

#[test]
fn blank_2_a_writer_comes_after_the_last_reader() {
    // The reader in round 2 comes first in the list, the one in round 0 after it.
    let list = [uses(&[], &[1]), uses(&[1], &[2]), uses(&[2, 0], &[3]), uses(&[0], &[4]), uses(&[5], &[0])];
    assert_eq!(
        rounds(&list),
        [0, 1, 2, 0, 3],
        "第 2 处:最后一条要写 0 号,得等读它的两条都读完,包括第 2 轮的那条"
    );
}

/// The definition: one round after the last of those it disturbs.
#[test]
fn blank_2_the_same_as_the_slow_way() {
    let share = |a: &[usize], b: &[usize]| a.iter().any(|x| b.contains(x));
    let disturb = |a: &Uses, b: &Uses| {
        share(&a.writes, &b.reads) || share(&a.reads, &b.writes) || share(&a.writes, &b.writes)
    };
    let mut rng = Rng(2);
    for _ in 0..200 {
        let mut some =
            |most: usize| (0..below(&mut rng, most)).map(|_| below(&mut rng, 9)).collect::<Vec<_>>();
        let list: Vec<Uses> = (0..20).map(|_| Uses { reads: some(4), writes: some(3) }).collect();
        let mut right: Vec<usize> = vec![];
        for (i, uses) in list.iter().enumerate() {
            let before = (0..i).filter(|&j| disturb(&list[j], uses)).map(|j| right[j] + 1);
            right.push(before.max().unwrap_or(0));
        }
        assert_eq!(rounds(&list), right, "第 2 处:两条两条比出来的轮次不一样。命令是 {list:?}");
    }
}

// ---------- 3: from when to when? ----------

#[test]
fn blank_3_from_the_first_round_to_the_last() {
    let list = [uses(&[], &[0]), uses(&[0], &[1]), uses(&[0, 1], &[2])];
    let life = |bytes, first, last| Life { bytes, first, last };
    assert_eq!(
        lives(&list, &[0, 1, 2], &[10, 20, 30]),
        [life(10, 0, 2), life(20, 1, 2), life(30, 2, 2)],
        "第 3 处:0 号从第 0 轮写好,到第 2 轮还有人读"
    );
}

#[test]
fn blank_3_the_list_is_not_in_the_order_of_the_rounds() {
    let list = [uses(&[], &[0]), uses(&[0], &[1]), uses(&[0], &[2])];
    let all = lives(&list, &[0, 3, 1], &[1, 1, 1]);
    assert_eq!((all[0].first, all[0].last), (0, 3), "第 3 处:单子上后来的命令,轮次可能更早");
}

// ---------- 4: one place for several ----------

fn life(bytes: usize, first: usize, last: usize) -> Life {
    Life { bytes, first, last }
}

#[test]
fn blank_4_those_who_never_meet_share() {
    let chain = [life(1024, 0, 1), life(1024, 1, 2), life(1024, 2, 3), life(1024, 3, 4)];
    let (places, whole) = share(&chain);
    assert_eq!(whole, 2048, "第 4 处:四个结果一个接一个,两个地方轮流用就够了,你放在 {places:?}");
}

#[test]
fn blank_4_a_gap_must_be_wide_enough() {
    // 0 and 1 lie side by side. When 0 is gone, there is a gap of 1024 bytes in front of 1.
    let there = [life(1024, 0, 1), life(1024, 0, 9)];
    let small = share(&[there[0], there[1], life(512, 5, 6)]);
    assert_eq!(small, (vec![0, 1024, 0], 2048), "第 4 处:512 字节放得进前面空出来的 1024 字节");
    let together =
        share(&[life(2048, 0, 9), life(1024, 0, 1), life(768, 0, 9), life(512, 5, 6), life(512, 5, 6)]);
    assert_eq!(
        together.0[3..],
        [2048, 2560],
        "第 4 处:空出来的 1024 字节,正好放两个 512 字节的,前后都不能压到别人"
    );
}

#[test]
fn blank_4_nobody_lies_on_another() {
    let mut rng = Rng(3);
    for _ in 0..200 {
        let mut one = || {
            let first = below(&mut rng, 30);
            life(1 + below(&mut rng, 5000), first, first + below(&mut rng, 10))
        };
        let lives: Vec<Life> = (0..40).map(|_| one()).collect();
        let (places, whole) = share(&lives);
        let end = |i: usize| places[i] + lives[i].bytes;
        for i in 0..lives.len() {
            assert!(end(i) <= whole);
            for j in (0..i).filter(|&j| lives[i].meets(&lives[j])) {
                assert!(
                    end(i) <= places[j] || end(j) <= places[i],
                    "第 4 处:{:?} 放在 {},{:?} 放在 {},同时活着,却压在一起",
                    lives[i],
                    places[i],
                    lives[j],
                    places[j]
                );
            }
        }
        let there = |round| lives.iter().filter(move |life| (life.first..=life.last).contains(&round));
        let least = (0..40).map(|round| there(round).map(|life| life.bytes).sum::<usize>()).max().unwrap();
        assert!(whole < 2 * least, "第 4 处:至少要 {least} 字节,你用了 {whole},地方没有让出来");
    }
}

// ---------- 5: play it again ----------

#[test]
fn blank_5_what_follows_the_position() {
    let got = follow(&[4, 256, 70, 64], &[4, 256, 71, 64]);
    assert_eq!(got, Some(vec![2]), "第 5 处(上):只有第 2 个数多了 1");
    assert_eq!(follow(&[70, 9, 69], &[71, 9, 70]), Some(vec![0, 2]), "第 5 处(上):可以有好几个");
    assert_eq!(follow(&[3, 4], &[3, 4]), Some(vec![]), "第 5 处(上):一个也没变,也能重放");
}

#[test]
fn blank_5_any_other_change_is_other_work() {
    assert_eq!(follow(&[4, 70], &[4, 72]), None, "第 5 处(上):多了 2,不知道下一次是多少,不能重放");
    assert_eq!(follow(&[4, 70], &[4, 69]), None, "第 5 处(上):变小了,不能重放");
    assert_eq!(follow(&[4, 70], &[4, 70, 1]), None, "第 5 处(上):数的个数都不一样,不是同一条命令");
}

/// A recording with a single command, which puts a row into a cache: the cache has 256 rows, and this is number 200.
/// The kernel does not matter here.
fn one_row(gpu: &Gpu, new: &Tensor, cache: &Tensor) -> Recording {
    gpu.line.set(Line::Stops); // needs none of the blanks
    let mut tape = Tape::new(gpu);
    let x = tape.input("x", &gpu.tensor(&[1.0; 64], [1, 1, 64]));
    let y = tape.relu(x);
    gpu.read(&tape.finish(y));
    let kernel = gpu.shelf()[0].1.clone();
    let place = |block: &Tensor| Place { block: block.clone(), offset: 0, bytes: block.bytes() };
    let step = Step {
        name: "put_rows".into(),
        kernel,
        places: vec![place(new), place(cache)],
        writes: vec![false, true],
        numbers: vec![64, 256 * 64, 199, 64],
        grid: [64, 1, 1],
        group: [32, 1, 1],
        shared: vec![],
        waits: false,
        follows: vec![2],
    };
    Recording { steps: vec![step], sheet: Default::default(), bytes: 0, uploads: vec![] }
}

#[test]
fn blank_5_another_shape_does_not_fit() {
    let gpu = Gpu::new();
    let (new, cache) = (gpu.empty([1, 1, 64]), gpu.empty([1, 256, 64]));
    let recording = one_row(&gpu, &new, &cache);
    let fits = |other: &Tensor| recording.fits(&Change { tensors: &[(&new, other)], ..Change::default() });
    assert!(fits(&gpu.empty([1, 1, 64])).is_ok(), "第 5 处(下):一样的形状,换一块内存,可以重放");
    assert!(fits(&gpu.empty([1, 2, 64])).is_err(), "第 5 处(下):录的时候是 1 行,现在是 2 行,不能重放");
    assert!(fits(&gpu.empty([1, 2, 32])).is_err(), "第 5 处(下):字节数一样,形状不一样,也不能重放");
}

#[test]
fn blank_5_the_cache_is_full() {
    let gpu = Gpu::new();
    let (new, cache) = (gpu.empty([1, 1, 64]), gpu.empty([1, 256, 64]));
    let recording = one_row(&gpu, &new, &cache);
    let fits = |later| recording.fits(&Change { later, ..Change::default() });
    assert!(fits(1).is_ok(), "第 5 处(下):第 200 行录的,后面还有 56 行");
    assert!(fits(56).is_ok(), "第 5 处(下):最后一行也能放");
    assert!(fits(57).is_err(), "第 5 处(下):缓存只有 256 行,放不下第 257 行");
}

// ---------- all together ----------

/// A tiny Qwen3 with random weights that are large enough: a wrong angle or a wrong row must change the scores.
fn tiny(gpu: &Gpu) -> Model {
    let parts = Parts::Open { key_heads: 2, head_width: 16, wide: 48, slowest: 1e4, habits: Habits::QWEN3 };
    let config = Config { vocab: 50, context: 64, dim: 32, heads: 4, layers: 2, parts };
    let mut model = Model::new(gpu, config, 1);
    for weight in &mut model.weights {
        let louder = |x: &f32| if weight.shape[1] == 1 { 1.0 + 10.0 * x } else { 10.0 * x };
        *weight = gpu.tensor(&gpu.read(weight).iter().map(louder).collect::<Vec<f32>>(), weight.shape);
    }
    model
}

fn compare(what: &str, got: &[f32], right: &[f32], allowed: f32) {
    assert_eq!(got.len(), right.len());
    let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
    let far = got.iter().zip(right).map(|(x, y)| if x.is_finite() { (x - y).abs() } else { f32::INFINITY });
    let far = far.fold(0.0f32, f32::max);
    assert!(far <= allowed * largest, "{what}:差了 {far},最大的数是 {largest}");
}

/// Long enough for the cache to become full once: a new recording has to be made.
#[test]
fn all_a_model_writes_the_same() {
    let gpu = Gpu::new();
    let model = tiny(&gpu);
    let question = [3, 1, 4, 1, 5];
    let write = |line| {
        gpu.line.set(line);
        let mut all = vec![];
        let written = ahead::write(&gpu, &model, &question, 300, |scores: &[f32]| {
            all.extend_from_slice(scores);
            Some(pick(scores, 0.0, &mut Rng(0)))
        });
        (written, all)
    };
    let right = write(Line::Stops);
    for (line, what) in [(Line::SideBySide, "并排跑"), (Line::Planned, "放录音")] {
        let ours = write(line);
        assert_eq!(ours.0, right.0, "{what}写出来的,和一条一条算的不一样");
        compare(&format!("{what}的分数"), &ours.1, &right.1, 1e-5);
    }
    let ahead = ahead::write_ahead(&gpu, &model, &question, 300, |_| true);
    assert_eq!(ahead, right.0, "两个 token 同时在路上,写出来的不一样");
}

/// Three steps in the ordinary way, and three from a recording: the same losses, and the same weights at the end.
#[test]
fn all_a_model_learns_the_same() {
    let gpu = Gpu::new();
    let run = |line: Line| {
        gpu.line.set(line);
        let model = tiny(&gpu);
        let (mut learner, mut optimizer) = (Learner::new(&gpu, &model), AdamW::new(&gpu, &model));
        let mut losses: Vec<Tensor> = vec![];
        for step in 0..3 {
            let tokens = gpu.ids(&(0..40).map(|i| (i * i + step) % 50).collect::<Vec<u32>>());
            let targets = gpu.ids(&(0..40).map(|i| (i * 7 + 3 + step) % 50).collect::<Vec<u32>>());
            if line == Line::Planned {
                losses.push(learner.step(&tokens, &targets, 2, 1e-3, 40));
                continue;
            }
            let mut tape = Tape::forgetful(&gpu);
            let scores = model.forward(&mut tape, &tokens, 2, None);
            let loss = tape.cross_entropy(scores, &targets);
            let seed = tape.value(loss);
            tape.backward(loss, seed);
            optimizer.step(&tape, &model, 1e-3, 40);
            losses.push(tape.finish(loss));
        }
        let losses: Vec<f32> = losses.iter().flat_map(|loss| gpu.read(loss)).collect();
        let weights: Vec<f32> = model.weights.iter().flat_map(|weight| gpu.read(weight)).collect();
        [losses, weights]
    };
    let (right, played) = (run(Line::Stops), run(Line::Planned));
    compare("放录音训练,损失", &played[0], &right[0], 2e-5);
    compare("放录音训练三步以后,权重", &played[1], &right[1], 2e-5);
}
