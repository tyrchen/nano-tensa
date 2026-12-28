//! One group of tests per blank, in the order of the recipe. No test needs a model file: the tiny model, its tokenizer
//! and the numbers to compare with were written by reference.py.

use crate::attention::Attention;
use crate::chat::{Turn, page};
use crate::crowd::{self, Memory, Passes};
use crate::data::{PADDING, Rng};
use crate::dice::Dice;
use crate::fuse::Fuse;
use crate::gpu::Gpu;
use crate::json::Json;
use crate::model::{Config, Habits, Model, Parts};
use crate::serve::Piece;
use crate::tape::{Tape, Var};
use crate::train::total;
use crate::words::Words;
use crate::{PLAN, SETTINGS, TINY, ask, right, texts, tiny, together};

const FUSES: [Fuse; 2] = [Fuse::Off, Fuse::Best];

fn numbers(count: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..count).map(|_| rng.normal()).collect()
}

fn close(what: &str, a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len(), "{what}:个数不对");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "{what}:第 {i} 个数是 {x},应该是 {y}");
    }
}

// ---------- 1: the formula ----------

/// The slow, plain version: the definition, number by number.
fn dropped(x: &[f32], Dice { keep, seed }: Dice) -> Vec<f32> {
    let stir = |x: u32| {
        let x = (x ^ x >> 16).wrapping_mul(0x7feb352d);
        let x = (x ^ x >> 15).wrapping_mul(0x846ca68b);
        x ^ x >> 16
    };
    let stays = |i: usize| ((stir(i as u32 ^ stir(seed)) >> 8) as f64 / 2f64.powi(24)) < keep as f64;
    x.iter().enumerate().map(|(i, &x)| if stays(i) { (x as f64 / keep as f64) as f32 } else { 0.0 }).collect()
}

fn on_tape<T>(gpu: &Gpu, dice: Dice, work: impl FnOnce(&mut Tape) -> T) -> T {
    let mut tape = Tape::new(gpu);
    tape.dice = Some(dice);
    work(&mut tape)
}

/// The kernel alone, without a tape: the numbers of film/derivation-16.md among them.
fn thrown(gpu: &Gpu, x: &[f32], Dice { keep, seed }: Dice) -> Vec<f32> {
    let shape = [1, 1, x.len()];
    let y = gpu.empty(shape);
    gpu.run("drop", &[&gpu.tensor(x, shape), &gpu.ids(&[seed, keep.to_bits()]), &y], &[], [x.len(), 1, 1]);
    gpu.read(&y)
}

#[test]
fn blank_1_the_slow_version_says_the_same() {
    for fuse in FUSES {
        let gpu = Gpu::new();
        gpu.fuse.set(fuse);
        for (keep, seed) in [(0.5, 7), (0.9, 0), (0.1, 4_000_000_000), (1.0, 3)] {
            let (x, dice) = (numbers(5000, 1), Dice { keep, seed });
            close("第 1 处,和慢的写法比", &thrown(&gpu, &x, dice), &dropped(&x, dice), 1e-6);
        }
    }
}

#[test]
fn blank_1_the_sum_stays() {
    let (gpu, count) = (Gpu::new(), 1 << 20);
    for (keep, seed) in [(0.9, 1), (0.5, 2), (0.1, 3)] {
        let y = thrown(&gpu, &vec![1.0; count], Dice { keep, seed });
        let stayed = y.iter().filter(|&&y| y != 0.0).count() as f64 / count as f64;
        let mean = y.iter().map(|&y| y as f64).sum::<f64>() / count as f64;
        let spread = 5.0 * (keep as f64 * (1.0 - keep as f64) / count as f64).sqrt();
        assert!((stayed - keep as f64).abs() < spread, "第 1 处:留下了 {stayed:.4},应该是 {keep}");
        assert!((mean - 1.0).abs() < spread / keep as f64, "第 1 处:平均从 1 变成了 {mean:.4}");
    }
}

// ---------- 2: on the tape, and the way back ----------

/// A norm, its weights, the dice, a product; and all the way back.
fn there_and_back(gpu: &Gpu, inputs: &[Vec<f32>; 3], weights: &[f32], dice: Dice) -> (f64, Vec<Vec<f32>>) {
    let shapes = [[1, 5, 16], [1, 1, 16], [1, 7, 16]];
    let mut tape = Tape::new(gpu);
    tape.dice = Some(dice);
    let vars: Vec<Var> = (0..3).map(|n| tape.input("x", &gpu.tensor(&inputs[n], shapes[n]))).collect();
    let even = tape.rmsnorm(vars[0]);
    let even = tape.multiply(even, vars[1]);
    let some = tape.drop(even);
    let y = tape.matmul(some, vars[2], true);
    tape.backward(y, gpu.tensor(weights, [1, 5, 7]));
    let grads = vars.iter().map(|&x| gpu.read(tape.nodes[x].grad.as_ref().unwrap())).collect();
    let y = gpu.read(&tape.value(y));
    (y.iter().zip(weights).map(|(&y, &w)| y as f64 * w as f64).sum(), grads)
}

/// Nudge every number a little, and see how much the result moves.
#[test]
fn blank_2_the_slope_is_the_gradient() {
    let inputs = [80, 16, 112].map(|count| numbers(count, count as u64));
    let weights = numbers(35, 9);
    for fuse in FUSES {
        let gpu = Gpu::new();
        gpu.fuse.set(fuse);
        let run =
            |inputs: &[Vec<f32>; 3]| there_and_back(&gpu, inputs, &weights, Dice { keep: 0.6, seed: 5 });
        let (_, grads) = run(&inputs);
        for (which, input) in inputs.iter().enumerate() {
            let slope = |i: usize| {
                let [up, down] = [0.01, -0.01].map(|nudge| {
                    let mut nudged = inputs.clone();
                    nudged[which][i] += nudge;
                    run(&nudged).0
                });
                ((up - down) / 0.02) as f32
            };
            let slopes: Vec<f32> = (0..input.len()).map(slope).collect();
            close(&format!("第 2 处,输入 {which} 的梯度"), &grads[which], &slopes, 5e-3);
        }
    }
}

#[test]
fn blank_2_every_throw_has_a_seed_of_its_own() {
    let gpu = Gpu::new();
    let mut tape = Tape::new(&gpu);
    tape.dice = Some(Dice { keep: 0.5, seed: 40 });
    let ones = vec![1.0; 4096];
    let a = tape.input("x", &gpu.tensor(&ones, [1, 64, 64]));
    let [first, second] = [tape.drop(a), tape.drop(a)].map(|y| gpu.read(&tape.value(y)));
    assert_eq!(tape.dice.unwrap().seed, 42, "第 2 处:掷了两次,种子要走两步");
    assert!(first != second, "第 2 处:两次掷出来一样");
}

#[test]
fn blank_2_what_was_dropped_gets_no_gradient() {
    let gpu = Gpu::new();
    let mut tape = Tape::new(&gpu);
    tape.dice = Some(Dice { keep: 0.5, seed: 1 });
    let ones = gpu.tensor(&vec![1.0; 4096], [1, 64, 64]);
    let a = tape.input("x", &ones);
    let y = tape.drop(a);
    let there = gpu.read(&tape.value(y));
    tape.backward(y, ones);
    let back = gpu.read(tape.nodes[a].grad.as_ref().unwrap());
    assert!(there == back, "第 2 处:往前丢掉的和往回丢掉的不是同一些");
    assert!(there.contains(&0.0) && there.contains(&2.0), "第 2 处:什么也没有丢");
}

// ---------- 3: from a recording ----------

/// A pass for people who each read a few tokens, with their blocks scattered.
fn pass(texts: &[Vec<u32>], read: &mut [usize], counts: &[usize]) -> Vec<Piece> {
    let (mut pass, mut scores) = (vec![], 0);
    for (i, &count) in counts.iter().enumerate().filter(|(_, count)| **count > 0) {
        let tokens = texts[i][read[i]..read[i] + count].to_vec();
        let blocks =
            (0..(read[i] + count).div_ceil(64)).map(|b| (7 * (b * texts.len() + i) + 3) % 19).collect();
        let (id, start, wanted) = (i as u64, read[i], count.min(1));
        pass.push(Piece { id, tokens, start, blocks, guesses: 0, wanted, scores });
        scores += wanted;
        read[i] += count;
    }
    pass
}

/// People who write, one who comes later, one who leaves, one who starts a new block: played or worked out anew.
#[test]
fn blank_3_a_played_pass_is_the_same() {
    let gpu = Gpu::new();
    let model = tiny(&gpu);
    let texts: Vec<Vec<u32>> =
        (0..3).map(|n| (0..120).map(|i| (i * i * (n + 3) + n) % 96).collect()).collect();
    let [plain, played] = [0, 1].map(|_| Memory::new(&gpu, &TINY, 19));
    let (mut passes, mut read) = (Passes::default(), [0; 3]);
    let counts = [[60, 3, 9], [1, 1, 1], [1, 1, 1], [1, 2, 1], [1, 1, 1], [1, 0, 1], [0, 1, 1], [2, 1, 1]];
    for counts in counts.iter().chain(&[[1, 1, 1]; 5]) {
        let pass = pass(&texts, &mut read, counts);
        let right = gpu.read(&crowd::forward(&gpu, &model, &plain, &pass).unwrap());
        let got = gpu.read(&passes.forward(&gpu, &model, &played, &pass).unwrap());
        close(&format!("第 3 处,这一趟每人读 {counts:?} 个"), &got, &right, 1e-6);
    }
    assert_eq!((passes.recorded, passes.played), (3, 9), "第 3 处:录了几趟,放了几趟");
}

/// Nobody asks for scores: then there is one upload less.
#[test]
fn blank_3_a_pass_that_only_reads() {
    let gpu = Gpu::new();
    let model = tiny(&gpu);
    let [plain, played] = [0, 1].map(|_| Memory::new(&gpu, &TINY, 4));
    let mut passes = Passes::default();
    let piece = |start: usize, wanted: usize| Piece {
        id: 1,
        tokens: (0..5).map(|i| ((start + i) * 7 % 96) as u32).collect(),
        start,
        blocks: vec![2],
        guesses: 0,
        wanted,
        scores: 0,
    };
    for start in [0, 5, 10] {
        assert!(crowd::forward(&gpu, &model, &plain, &[piece(start, 0)]).is_none());
        assert!(passes.forward(&gpu, &model, &played, &[piece(start, 0)]).is_none(), "第 3 处:没有人要分数");
    }
    let right = gpu.read(&crowd::forward(&gpu, &model, &plain, &[piece(15, 1)]).unwrap());
    let got = gpu.read(&passes.forward(&gpu, &model, &played, &[piece(15, 1)]).unwrap());
    close("第 3 处,只读不写的三趟以后", &got, &right, 1e-6);
}

// ---------- 4: the settings ----------

fn reference() -> Json {
    Json::parse(include_str!("reference.json")).unwrap()
}

fn list(json: &Json) -> Vec<f32> {
    json.list().iter().map(|x| x.number().unwrap() as f32).collect()
}

fn ids(json: &Json) -> Vec<u32> {
    json.list().iter().map(|x| x.number().unwrap() as u32).collect()
}

/// The settings as a file, as the family writes them.
fn settings(name: &str, change: impl Fn(String) -> String) -> Result<Config, String> {
    let json = reference();
    let one = |(name, value): (&String, &Json)| match value {
        Json::Number(n) => format!("{name:?}:{n}"),
        Json::Bool(b) => format!("{name:?}:{b}"),
        Json::Text(text) => format!("{name:?}:{text:?}"),
        _ => format!("{name:?}:null"),
    };
    let text = json["config"].object().unwrap().iter().map(one).collect::<Vec<_>>().join(",");
    let path = std::env::temp_dir().join(format!("nano-tensa-{}-{name}.json", std::process::id()));
    std::fs::write(&path, change(format!("{{{text}}}"))).unwrap();
    let config = Config::open(path.to_str().unwrap()).map_err(|e| e.to_string());
    std::fs::remove_file(path).unwrap();
    config
}

/// The tiny model of lessons/16/reference.py: number i of all its weights is a fixed fraction.
fn tiny_ernie(gpu: &Gpu, config: Config) -> Model {
    let json = reference();
    let layout = config.layout();
    let mut weights = vec![None; layout.len()];
    let mut at = 0u64;
    for name in json["order"].list() {
        let name = name.text().unwrap();
        let place = layout
            .iter()
            .position(|(ours, _)| ours == name)
            .unwrap_or_else(|| panic!("第 4 处:引擎里没有 {name}"));
        let shape = layout[place].1;
        let one = |i: u64| {
            let x = (i * 2654435761 % (1 << 32)) as f64 / 2f64.powi(32) - 0.5;
            let scale = if name.contains("embed") { 0.05 } else { 0.4 };
            (if name.contains("norm") { 1.0 + x } else { x * scale }) as f32
        };
        let count = shape.iter().product::<usize>() as u64;
        weights[place] = Some(gpu.tensor(&(at..at + count).map(one).collect::<Vec<f32>>(), shape));
        at += count;
    }
    Model {
        config,
        weights: weights.into_iter().map(|w| w.expect("第 4 处:多了一个文件里没有的权重")).collect(),
    }
}

/// Scores, loss and gradients of the tiny model, against transformers.
#[test]
fn blank_4_the_other_family_matches_its_own_library() {
    let json = reference();
    let config = settings("match", |text| text).unwrap_or_else(|why| panic!("第 4 处:{why}"));
    let gpu = Gpu::new();
    let model = tiny_ernie(&gpu, config);
    let tokens = ids(&json["ids"]);
    let mut tape = Tape::new(&gpu);
    let scores = model.forward(&mut tape, &gpu.ids(&tokens), 1, None);
    let last = gpu.read(&tape.value(scores)).split_off(19 * config.vocab);
    close("第 4 处,最后一个字的分数", &last, &list(&json["last_scores"]), 2e-5);
    let targets: Vec<u32> = tokens[1..].iter().copied().chain([PADDING]).collect();
    let loss = tape.cross_entropy(scores, &gpu.ids(&targets));
    let seed = tape.value(loss);
    tape.backward(loss, seed);
    let loss = total(&gpu, &tape.value(loss));
    assert!((loss - json["loss"].number().unwrap()).abs() < 1e-3, "第 4 处:损失是 {loss}");
    for (i, (name, _)) in config.layout().iter().enumerate() {
        let ours = gpu.read(tape.nodes[i].grad.as_ref().unwrap());
        close(
            &format!("第 4 处,{name} 的梯度"),
            &ours[..8],
            &list(&json["gradient_starts"][&name[..]]),
            2e-4,
        );
    }
}

/// A model that this engine cannot compute must not be opened: it would talk nonsense, and nobody would know why.
#[test]
fn blank_4_what_we_cannot_do_is_refused() {
    let fine = settings("fine", |text| text);
    assert!(fine.is_ok(), "第 4 处:{fine:?}");
    let changes = [
        ("\"ernie4_5\"", "\"gemma3\""),
        ("\"use_bias\":false", "\"use_bias\":true"),
        ("\"silu\"", "\"gelu\""),
        ("\"tie_word_embeddings\":true", "\"tie_word_embeddings\":false"),
        ("\"rope_scaling\":null", "\"rope_scaling\":8"),
    ];
    for (n, (right, wrong)) in changes.into_iter().enumerate() {
        let read = settings(&format!("odd-{n}"), |text| {
            assert!(text.contains(right));
            text.replace(right, wrong)
        });
        assert!(read.is_err(), "第 4 处:{wrong} 也放过了");
    }
}

/// The first family still has its own habits.
#[test]
fn blank_4_the_first_family_as_before() {
    let read = settings("qwen", |text| text.replace("ernie4_5", "qwen3"));
    let config = read.unwrap_or_else(|why| panic!("第 4 处:{why}"));
    let Parts::Open { habits, .. } = config.parts else { panic!("第 4 处:不是公开模型的零件") };
    assert_eq!(habits, Habits { key_norms: true, neighbours: false, floor: 1e-3 }, "第 4 处");
}

// ---------- 5: the page ----------

#[test]
fn blank_5_the_page_of_the_other_family() {
    let words = Words::open(concat!(env!("CARGO_MANIFEST_DIR"), "/lessons/16/tiny_tokenizer.json")).unwrap();
    let json = reference();
    for case in json["pages"].list() {
        let who = |turn: &Json| {
            ["system", "user", "assistant"]
                .into_iter()
                .find(|who| turn.list()[0].text() == Some(who))
                .unwrap()
        };
        let turns: Vec<Turn> = case["turns"]
            .list()
            .iter()
            .map(|turn| (who(turn), turn.list()[1].text().unwrap().to_string()))
            .collect();
        let (ours, theirs) = (page(&words, &turns, false), ids(&case["ids"]));
        let text = |ids: &[u32]| String::from_utf8_lossy(&words.decode(ids)).into_owned();
        assert_eq!(ours, theirs, "第 5 处:写成了 {:?},应该是 {:?}", text(&ours), text(&theirs));
    }
}

// ---------- everything ----------

/// Taught with dice, pressed into 4 bits in memory, asked by eight people at once, played from recordings.
#[test]
fn all_from_the_last_step_to_the_first_answer() {
    let (gpu, texts) = (Gpu::new(), texts());
    let (model, [from, to]) = together::learn(&gpu, tiny(&gpu), [&texts, &texts], &PLAN);
    assert!(to < 0.1 * from, "第 2 处:损失从 {from} 只到 {to}");
    let mut engine = crowd::Engine::new(&gpu, &model, SETTINGS, 16);
    assert_eq!(right(&ask(&mut engine, &texts), &texts), 8, "第 3 处:背熟了的八段,有人听到别的");
    assert!(engine.passes.unwrap().played > 0, "第 3 处:一趟也没有放过");
    // Pressing changes what so small a model says, but not how: played or worked out anew, it is the same.
    let model = together::press(&gpu, model);
    let [played, anew] = [true, false].map(|play| {
        let mut engine = crowd::Engine::new(&gpu, &model, SETTINGS, 16);
        engine.passes = engine.passes.filter(|_| play);
        ask(&mut engine, &texts)
    });
    assert!(played == anew, "第 3 处:放录音和现排,说的不一样");
    assert!(right(&played, &texts) >= 4, "第 3 处:压成 4 比特以后几乎全忘了");
}
