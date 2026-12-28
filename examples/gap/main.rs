//! Where does the time go? film/count.json says how fast Qwen3-0.6B cannot be beaten on this chip. Here
//! our own engine runs it, and the distance is taken apart by changing one thing at a time.
//!
//!   cargo run --release --example gap -- <model folder>        # wait for a quiet GPU
//!   cargo run --release --example gap -- <model folder> now    # do not wait; everything is provisional
//!   cargo run --release --example gap -- <model folder> 7      # the same strip after episode 7
//!   cargo run --release --example gap -- <4-bit folder> 9      # and after episode 9, see src/four.rs
//!   cargo run --release --example gap -- <model folder> 10     # attention without the table, see src/attention.rs
//!   cargo run --release --example gap -- <4-bit folder> 9 10   # the same with weights in 4 bits
//!   cargo run --release --example gap -- <model folder> 11     # small steps in one kernel; 9 11 with 4 bits
//!   cargo run --release --example gap -- <model folder> 14     # a small part hangs beside the weights, see src/small.rs
//!
//! Episode 6 measured the engine with its first kernels, and that is what runs without the 7: film/gap.json
//! stays reproducible. With it the engine chooses its best kernels, parts 4 and 5 are left out, and the
//! result goes to film/gap-07.json. With 9 the same is done with weights in 4 bits: film/gap-09.json. With 10
//! attention no longer writes its table and the cache grows in place: film/gap-10.json and film/gap-10-four.json.
//! There every length is also measured the old way, in the same run. With 11 small steps are fused, see src/fuse.rs:
//! film/gap-11.json and film/gap-11-four.json. With 14 a new small part hangs beside q and v, and every length is also
//! measured without it: film/gap-14.json. Its numbers do not matter for the time, only its size.
//!
//! Needs film/count.json made with measured limits. The model takes 2.4 GB. Writes film/gap.json.
//!
//! 1. The commands of one token, as the engine really sends them, are compared with the ones on paper.
//! 2. The time of one token with more and more others already there: the GPU's own clock and the clock on
//!    the wall.
//! 3. The recorded commands are sent again: all together, one kind alone, all but one kind. The memory is
//!    the engine's own.
//! 4. The product with the weights: one matrix of the layer at a time, other threadgroups, one line changed.
//! 5. The small commands with a single thread each: what does it cost just to start them?
//!
//! src/ stays as it is. What a change would bring is only reported.

#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
#[path = "../count/model.rs"]
#[allow(dead_code)]
mod model;
#[path = "../count/paper.rs"]
#[allow(dead_code)]
mod paper;
mod replay;
#[path = "../count/spy.rs"]
mod spy;

use chip::Chip;
use idle::{Note, Quiet};
use model::{Shape, Work};
use nano_tensa::attention::Attention;
use nano_tensa::data::Rng;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::model::{Cache, Model};
use nano_tensa::product;
use nano_tensa::small;
use nano_tensa::tape::Tape;
use nano_tensa::words::Words;
use nano_tensa::write::{pick, write};
use paper::{Command, Numbers};
use replay::{CHANGES, Replay, Send, result};
use spy::{Seen, Spy, compare};
use std::error::Error;
use std::process::Command as Program;
use std::time::{Duration, Instant};

/// How many tokens are there already.
const LENGTHS: [usize; 9] = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
/// So many of them until episode 9.
const UNTIL_9: usize = 7;
/// For these the time is taken apart.
const APART: [usize; 2] = [64, 1024];
const WARM_UP: usize = 2;
const ROUNDS: usize = 9;
const PATIENCE: [Duration; 2] = [Duration::from_secs(60), Duration::from_secs(15 * 60)];
/// See examples/limits: what `Chip::pace` says when this chip runs freely.
const USUAL_PACE: f64 = 6970.0;

/// Where the time of one token goes, in milliseconds.
#[derive(Clone, Copy, Default)]
struct Spans {
    wall: f64,
    /// The GPU's own clock.
    gpu: f64,
    /// The CPU walks through the model and queues the commands.
    queue: f64,
    /// From sending the commands until the CPU goes on.
    wait: f64,
    copy: f64,
    pick: f64,
    clean: f64,
}

/// What the engine does after a token.
#[derive(Clone, Copy)]
struct Habits {
    /// Give the memory back to the system, as `write` does.
    tidy: bool,
    /// Copy the scores to the CPU and choose from them.
    read: bool,
}

const AS_IT_IS: Habits = Habits { tidy: true, read: true };
/// The memory of the last token is used again. This works only here, where the text never gets longer.
const KEEPS_THE_POOL: Habits = Habits { tidy: false, read: true };

/// One round of the loop in `write`, but always after the same tokens.
fn one_token(gpu: &Gpu, model: &Model, cache: &Cache, token: u32, habits: Habits) -> Spans {
    let mut cache = cache.clone(); // names for the same memory, not a copy of it
    gpu.wait();
    gpu.seconds.set(0.0);
    let clock = Instant::now();
    let at = || clock.elapsed().as_secs_f64() * 1e3;
    let mut tape = Tape::new(gpu);
    let scores = model.forward(&mut tape, &gpu.ids(&[token]), 1, Some(&mut cache));
    let fused = gpu.fuse.get() > Fuse::Off;
    let scores = tape.value(scores);
    if fused {
        // As `write` does it now: nobody else will ask for a value.
        tape.nodes.clear();
        gpu.send_list();
    }
    let queued = at();
    gpu.wait();
    let done = at();
    let (mut copied, mut picked) = (done, done);
    if habits.read {
        let scores = gpu.read(&scores);
        copied = at();
        std::hint::black_box(pick(&scores, 0.0, &mut Rng(0)));
        picked = at();
    }
    drop((tape, cache, scores));
    if habits.tidy {
        gpu.tidy();
    }
    let wall = at();
    Spans {
        wall,
        gpu: gpu.seconds.get() * 1e3,
        queue: queued,
        wait: done - queued,
        copy: copied - done,
        pick: picked - copied,
        clean: wall - picked,
    }
}

/// Warm up, then run in one quiet moment. The middle run by `key` counts, whole: its parts belong together.
struct Bench {
    chip: Chip,
    provisional: std::cell::Cell<bool>,
}

impl Bench {
    /// The middle run may be this much slower than the best one, or the measurement is made again.
    fn runs<T: Clone>(
        &self,
        spread: f64,
        key: impl Fn(&T) -> f64,
        mut work: impl FnMut() -> T,
    ) -> (T, String) {
        let fit = || self.chip.pace() > 0.95 * USUAL_PACE;
        let rounds = || (0..WARM_UP + ROUNDS).map(|_| work()).skip(WARM_UP).collect::<Vec<T>>();
        let sort = |rounds: &[T]| {
            let mut sorted = rounds.to_vec();
            sorted.sort_by(|a, b| key(a).total_cmp(&key(b)));
            sorted
        };
        let steady = |rounds: &Vec<T>| {
            let sorted = sort(rounds);
            key(&sorted[ROUNDS / 2]) < spread * key(&sorted[0])
        };
        let (rounds, note) = self.chip.quiet.moment(fit, rounds, steady);
        let Note { others: [before, during, after], attempts, disturbed, fit, steady } = note;
        self.provisional.set(self.provisional.get() || disturbed || !fit);
        let all: Vec<String> = rounds.iter().map(|r| format!("{:.4}", key(r))).collect();
        let json = format!(
            "\"runs_ms\":[{}],\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{attempts},\"provisional\":{},\"steady\":{steady}",
            all.join(","),
            disturbed || !fit
        );
        (sort(&rounds)[ROUNDS / 2].clone(), json)
    }

    fn milliseconds(&self, mut work: impl FnMut() -> f64) -> (f64, String) {
        self.runs(1.02, |&ms| ms, || work() * 1e3)
    }
}

/// The kinds the time is divided into, and the episode that takes each one on.
const KINDS: [(&str, &str, u32); 7] = [
    ("weights", "层里的权重乘法", 7),
    ("table", "和整张词表比对", 7),
    ("compare", "注意力:q 比 k", 10),
    ("softmax", "注意力:softmax", 10),
    ("mix", "注意力:混合 v", 10),
    ("cache", "缓存:抄旧的,添新的", 10),
    ("small", "其余的小计算", 11),
];

/// After episode 10 the three steps of attention are one command.
const KINDS_10: [(&str, &str, u32); 5] = [
    KINDS[0],
    KINDS[1],
    ("attention", "注意力:一条算完,不写表", 10),
    ("cache", "缓存:只添新的", 10),
    ("small", "其余的小计算", 11),
];

/// In episode 14 a small part hangs beside the weights.
const KINDS_14: [(&str, &str, u32); 6] =
    [KINDS_10[0], KINDS_10[1], KINDS_10[2], KINDS_10[3], ("thin", "旁边的薄矩阵", 14), KINDS_10[4]];

/// The commands of attention as src/attention.rs sends them: what was compare, softmax and mix is one, and the
/// cache only receives its new row.
fn stream(commands: Vec<Command>, named: &[&'static str], past: usize) -> (Vec<Command>, Vec<&'static str>) {
    let seen = past + 1;
    let room = |bytes: usize| bytes / seen * seen.next_multiple_of(256);
    let mut all: Vec<Command> = vec![];
    let mut names = vec![];
    for (mut c, &name) in commands.into_iter().zip(named) {
        match name {
            "compare" => {
                let (q, k, rows) = (c.buffers[0], c.buffers[1], c.buffers[2] / 4 / seen);
                c.kernel = "attend_row";
                c.grid = [rows * 512, 1, 1];
                c.buffers = vec![q, room(k), room(k), q, rows * 8];
                c.multiplications *= 2;
                (c.reads, c.writes) = (q + 2 * k, q + rows * 8);
            }
            "softmax" | "mix" => continue,
            "cache" => {
                let (new, whole) = (c.buffers[1], c.buffers[2]);
                c.kernel = "put_rows";
                c.grid[1] = 1;
                c.buffers = vec![new, room(whole)];
                (c.reads, c.writes) = (new, new);
            }
            _ => {}
        }
        names.push(if name == "compare" { "attention" } else { name });
        all.push(c);
    }
    (all, names)
}

/// The commands of episode 11 as the engine sent them: there is no paper for kernels that were written on the spot.
fn as_sent(seen: &[Seen], vocab: usize, thin: usize) -> (Vec<Command>, Vec<&'static str>) {
    let one = |s: &Seen| {
        let [out, all] = [s.buffers[s.buffers.len() - 1], s.buffers.iter().sum()];
        let mut c =
            Command { kernel: s.kernel, grid: s.grid, buffers: s.buffers.clone(), ..Command::default() };
        (c.reads, c.writes) = (all - out, out);
        let name = match s.kernel {
            "matmul_one_row" | "matmul_four" => {
                c.multiplications = s.params[..3].iter().map(|&n| n as usize).product();
                match s.params[1..3] {
                    [cols, inner] if cols.min(inner) as usize <= thin => "thin",
                    [cols, _] if cols as usize == vocab => "table",
                    _ => "weights",
                }
            }
            "attend_row" => {
                let [seen, width, q] = [s.params[3] as usize, s.params[5] as usize, s.buffers[0]];
                let keys = s.buffers[1] / 4 / s.params[4] as usize * seen * width * 4;
                c.multiplications = 2 * q / 4 * seen;
                (c.reads, c.writes) = (q + 2 * keys, q + s.buffers[4]);
                "attention"
            }
            "put_rows" => {
                (c.reads, c.writes) = (s.buffers[0], s.buffers[0]);
                "cache"
            }
            _ => "small",
        };
        (c, name)
    };
    seen.iter().map(one).unzip()
}

fn kind(command: &Command, shape: &Shape, past: usize) -> &'static str {
    match command.kernel {
        "matmul" | "matmul_tiled" => match command.grid {
            [cols, _, 1] if cols == shape.vocab => "table",
            [_, _, 1] => "weights",
            [cols, _, _] if cols == past + 1 => "compare",
            _ => "mix",
        },
        "softmax" => "softmax",
        "stack_rows" => "cache",
        _ => "small",
    }
}

/// The paper counts with the kernels of the first six episodes. Which one does the engine send now? While it
/// writes one token, the weights of an open model lie on their side; the rest are stacks of small products.
fn choose_again(command: &mut Command, units: bool, four: bool) {
    let scale = match command.kernel {
        "embed" if four => {
            command.kernel = "embed_four";
            return;
        }
        "matmul" => 1,
        "matmul_tiled" => 4,
        _ => return,
    };
    let [cols, rows, batch] = command.grid;
    let (cols, rows) = (cols * scale, rows * scale);
    let inner = command.multiplications / (cols * rows * batch);
    let shape = product::Shape { batch, rows, cols, inner, flip_b: true };
    (command.kernel, command.grid) = product::choose(product::Way::Best, units, shape);
    if four && command.kernel == "matmul_one_row" {
        command.kernel = "matmul_four"; // the same threads
    }
}

fn shell(command: &str) -> String {
    let out = Program::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn main() -> Result<(), Box<dyn Error>> {
    let folder = std::env::args().nth(1).ok_or("which model folder?")?;
    let [now, seven, four, ten, eleven, fourteen, fifteen] = ["now", "7", "9", "10", "11", "14", "15"]
        .map(|wanted| std::env::args().skip(2).any(|word| word == wanted));
    let eleven = eleven || fourteen || fifteen; // for one person alone, episode 15 changes nothing
    let ten = ten || eleven;
    let seven = seven || four || ten; // what episode 7 chose is still there
    let lengths_wanted = if ten { &LENGTHS[..] } else { &LENGTHS[..UNTIL_9] };
    let [patience, together] = if now { [Duration::ZERO; 2] } else { PATIENCE };
    let bench = Bench { chip: Chip::new(Quiet::new(patience, together, &[])), provisional: now.into() };

    // The envelope: written before anything runs.
    let sealed = Json::parse(&std::fs::read_to_string("film/count.json")?)?;
    let limits = &sealed["limits"];
    assert_eq!(limits["provisional"], Json::Bool(false), "film/count.json was made with provisional limits");
    let speed = limits["gigabytes_per_second"].number().ok_or("no limit")? * 1e9;
    let operations = limits["gflops"].number().ok_or("no limit")? * 1e9;

    // As the engine keeps it: every number in 32 bits, but for the matrices of episode 9.
    let config = format!("{folder}/config.json");
    let numbers = if four { Numbers::Ours } else { Numbers::Fp32 };
    let shape = Shape { numbers, ..model::load(&config)? };
    let on_paper = |past| shape.run(Work { batch: 1, chars: 1, past, train: false });
    let floor = |past| {
        let work = Work { batch: 1, chars: 1, past, train: false };
        let paper = on_paper(past);
        let multiplications: usize = paper.commands.iter().map(|c| c.multiplications).sum();
        let bytes = shape.floor_bytes(work, paper.weight_bytes());
        (2.0 * multiplications as f64 / operations).max(bytes as f64 / speed) * 1e3
    };

    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let poems = std::fs::read_to_string("data/train.txt")?;
    let mut text: Vec<u32> = vec![];
    for poem in poems.lines() {
        text.extend(words.encode(&format!("{poem}\n")));
        if text.len() > lengths_wanted[lengths_wanted.len() - 1] {
            break;
        }
    }
    let gpu = if seven { Gpu::new() } else { Gpu::as_filmed() };
    let now_attention = if ten { Attention::Best } else { Attention::Table };
    gpu.attention.set(now_attention);
    let now_fuse = if eleven { Fuse::Best } else { Fuse::Off };
    gpu.fuse.set(now_fuse);
    let spy = Spy::new(&gpu);
    let empty = gpu.memory();
    let mut model = Model::open(&gpu, &folder)?;
    assert_eq!(
        model.four(),
        four,
        "episode 9 needs a folder made with `nano-tensa four`, the others the model itself"
    );
    gpu.tidy();
    let weights: usize = model.weights.iter().map(|w| w.bytes()).sum();
    let (held, paper) = (gpu.memory() - empty, on_paper(0).weight_bytes());
    println!("权重:纸上 {paper} 字节,引擎里 {weights} 字节,GPU 上多占 {held} 字节");
    assert_eq!(paper, weights, "the engine holds other weights than we counted");
    // The weights of the norms: the only part of the ceiling that belongs to the small commands.
    let norm_bytes: usize = model.weights.iter().filter(|w| w.shape[1] == 1).map(|w| w.bytes()).sum();
    let on_disk = model::bytes_on_disk(&config, shape.tied)?;
    if !four {
        assert_eq!(paper, 2 * on_disk, "the file holds BF16, half of FP32");
    }

    let (mut lengths, mut parts, mut checks) = (vec![], vec![], vec![]);
    let bare = Model { config: model.config, weights: model.weights.clone() };
    if fourteen {
        small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
    }
    let mut changes = String::new();
    let mut habits = String::new();
    let mut cache: Cache = vec![None; shape.layers];
    // The same, kept the old way: with 10, every length is measured with the table too.
    let mut old_cache: Cache = vec![None; shape.layers];
    let mut there = 0;
    for &past in lengths_wanted {
        // Read the poems up to here, a piece at a time: the scores of every place would be too much.
        while there < past {
            let piece = (past - there).min(64);
            let ids = gpu.ids(&text[there..there + piece]);
            model.forward(&mut Tape::new(&gpu), &ids, 1, Some(&mut cache));
            if ten && !eleven {
                gpu.attention.set(Attention::Table);
                model.forward(&mut Tape::new(&gpu), &ids, 1, Some(&mut old_cache));
                gpu.attention.set(now_attention);
            }
            gpu.wait();
            gpu.tidy();
            there += piece;
        }
        let token = text[past];

        let mut more = String::new();
        if ten {
            // The old way, in the same minutes: before episode 11 the small steps one by one, before 10 the table.
            let old = if fourteen {
                ("without_the_small_part", "不挂小的那部分", &cache)
            } else if eleven {
                ("not_fused", "不融合", &cache)
            } else {
                ("with_the_table", "写表", &old_cache)
            };
            let old_attention = if eleven { now_attention } else { Attention::Table };
            // A cache without room would move: that token is measured below.
            let full = eleven && cache.iter().flatten().any(|(k, _)| k.stride() == past * k.shape[2]);
            let old_cache = if full { &with_room(&gpu, &model, old.2, token) } else { old.2 };
            gpu.attention.set(old_attention);
            gpu.fuse.set(if fourteen { now_fuse } else { Fuse::Off });
            let old_model = if fourteen { &bare } else { &model };
            let (spans, note) = bench.runs(
                1.05,
                |s: &Spans| s.wall,
                || one_token(&gpu, old_model, old_cache, token, AS_IT_IS),
            );
            gpu.attention.set(now_attention);
            gpu.fuse.set(now_fuse);
            println!("  {}:{:.2} 毫秒,其中 GPU {:.2}", old.1, spans.wall, spans.gpu);
            more += &format!(
                ",\n \"{}\":{{\"wall_ms\":{:.4},\"gpu_ms\":{:.4},\"tokens_per_second\":{:.2},{note}}}",
                old.0,
                spans.wall,
                spans.gpu,
                1e3 / spans.wall
            );
            if cache.iter().flatten().any(|(k, _)| k.stride() == past * k.shape[2]) {
                // No room behind the last row: this token is one of the few that move the cache.
                let (spans, note) =
                    bench.runs(1.05, |s: &Spans| s.wall, || one_token(&gpu, &model, &cache, token, AS_IT_IS));
                println!("  要搬一次缓存的那个 token:{:.2} 毫秒,其中 GPU {:.2}", spans.wall, spans.gpu);
                more += &format!(
                    ",\n \"when_the_cache_moves\":{{\"wall_ms\":{:.4},\"gpu_ms\":{:.4},{note}}}",
                    spans.wall, spans.gpu
                );
                // Everything else is measured with the ordinary token, which finds room: move it now, and forget the row.
                cache = with_room(&gpu, &model, &cache, token);
                gpu.tidy();
            }
        }

        // Is the paper right?
        let mut paper = on_paper(past);
        let mut named: Vec<&str> = paper.commands.iter().map(|c| kind(c, &shape, past)).collect();
        if seven {
            paper.commands.iter_mut().for_each(|command| choose_again(command, gpu.no_units.is_none(), four));
        }
        if ten {
            (paper.commands, named) = stream(paper.commands, &named, past);
        }
        let mut new_cache = cache.clone();
        let mut tape = Tape::new(&gpu);
        let seen = spy.watch_and_hold(|| {
            let scores = model.forward(&mut tape, &gpu.ids(&[token]), 1, Some(&mut new_cache));
            if eleven {
                let scores = tape.value(scores);
                tape.nodes.clear();
                gpu.send_list();
                drop(scores);
            }
            gpu.wait();
        });
        let products = if eleven {
            // The same products as on paper, whatever became of the small steps.
            // Those of the small steps are not in the parameters of a command.
            let big = paper.commands.iter().zip(&named).filter(|(_, name)| **name != "small");
            let on_paper: usize = big.map(|(command, _)| command.multiplications).sum();
            (paper.commands, named) = as_sent(&seen, shape.vocab, if fourteen { small::RANK } else { 0 });
            let sent = paper.commands.iter().map(|c| c.multiplications).sum();
            // One row meets every number of the small part once.
            let thin: usize = small::thin(&model).iter().map(|x| x.len()).sum();
            assert_eq!(on_paper + thin, sent, "the products are no longer those on paper");
            sent
        } else {
            compare(&paper.commands, &seen)
        };
        checks.push(format!(
            r#"{{"already_there":{past},"commands_on_paper":{},"commands_sent":{},"matmul_multiplications_sent":{products},"identical":true}}"#,
            paper.commands.len(),
            seen.len()
        ));

        let (spans, note) =
            bench.runs(1.05, |s: &Spans| s.wall, || one_token(&gpu, &model, &cache, token, AS_IT_IS));
        let most = 1e3 / floor(past);
        println!(
            "前面 {past:>4} 个:{:.2} 毫秒,其中 GPU {:.2};每秒 {:.1} 个,不可能超过 {most:.1} 个",
            spans.wall,
            spans.gpu,
            1e3 / spans.wall
        );
        lengths.push(format!(
            "{{\"already_there\":{past},\"at_least_ms\":{:.4},\"cannot_exceed_per_second\":{most:.2},\"wall_ms\":{:.4},\"gpu_ms\":{:.4},\"tokens_per_second\":{:.2},\"share_of_ceiling\":{:.4},\"queue_ms\":{:.4},\"wait_ms\":{:.4},\"copy_ms\":{:.4},\"pick_ms\":{:.4},\"clean_ms\":{:.4},{note}{more}}}",
            floor(past), spans.wall, spans.gpu, 1e3 / spans.wall, 1e3 / spans.wall / most,
            spans.queue, spans.wait, spans.copy, spans.pick, spans.clean
        ));
        if APART.contains(&past) {
            let replay = Replay::new(&bench.chip);
            let (kept, _) = bench.runs(
                1.05,
                |s: &Spans| s.wall,
                || one_token(&gpu, &model, &cache, token, KEEPS_THE_POOL),
            );
            gpu.tidy();
            parts.push(apart(
                &bench,
                &replay,
                &paper.commands,
                &seen,
                &named,
                [&spans, &kept],
                (past, floor(past)),
                speed,
                if fourteen {
                    &KINDS_14
                } else if ten {
                    &KINDS_10
                } else {
                    &KINDS
                },
                norm_bytes,
            ));
            if past == APART[0] && !seven {
                changes = change(&bench, &replay, &paper.commands, &seen, &named);
            }
        }
        drop(tape);
        drop(seen);
        gpu.tidy();
        if past == APART[1] && !seven {
            habits = habit(&bench, &gpu, &model, &cache, token);
        }
    }

    // The loop of the engine itself, as the user meets it.
    let mut loops = vec![];
    for past in APART {
        let count = 32;
        let (ms, note) = bench.milliseconds(|| {
            let mut clock = None;
            write(&gpu, &model, &text[..past], count + 1, |scores| {
                clock.get_or_insert_with(Instant::now);
                Some(pick(scores, 0.0, &mut Rng(0)))
            });
            clock.unwrap().elapsed().as_secs_f64() / count as f64
        });
        println!("write:前面 {past} 个,再写 {count} 个,每个 {ms:.2} 毫秒");
        loops.push(format!(
            "{{\"already_there\":{past},\"written\":{count},\"ms_per_token\":{ms:.4},\"tokens_per_second\":{:.2},{note}}}",
            1e3 / ms
        ));
    }

    let provisional = bench.provisional.get();
    let processor = idle::processor();
    let json = format!(
        "{{\"date\":{:?},\"machine\":{:?},\"macos\":{:?},\"power\":{:?},\"model\":\"Qwen/Qwen3-0.6B\",\"numbers\":\"{}\",\"provisional\":{provisional},\"processor_busy_percent_after\":{processor:.0},\n\
         \"weight_bytes_on_paper\":{paper},\"weight_bytes_in_the_engine\":{weights},\"weight_bytes_on_disk{}\":{on_disk},\n\
         \"check\":[\n{}\n],\n\"one_token\":[\n{}\n],\n\"the_loop_of_the_engine\":[\n{}\n],\n\"apart\":[\n{}\n],\n{more}}}\n",
        shell("date '+%Y-%m-%d %H:%M'"),
        gpu.name(),
        shell("sw_vers -productVersion"),
        shell("pmset -g batt | tr '\\n\\t' '  ' | sed 's/ (id=[0-9]*)//'"),
        numbers.name(),
        if four { "" } else { "_bf16" },
        checks.join(",\n"),
        lengths.join(",\n"),
        loops.join(",\n"),
        parts.join(",\n"),
        paper = on_paper(0).weight_bytes(),
        more = if seven {
            let episode = match (four, ten, eleven) {
                _ if fifteen => 15,
                (_, _, true) => 11,
                (_, true, _) => 10,
                (true, ..) => 9,
                _ => 7,
            };
            format!("\"episode\":{episode}")
        } else {
            format!("\"habits\":{habits},\n\"changes\":{changes}")
        },
    );
    let path = match (seven, four, ten) {
        _ if fourteen => "film/gap-14.json",
        _ if fifteen && four => "film/gap-15-four.json",
        _ if fifteen => "film/gap-15.json",
        _ if eleven && four => "film/gap-11-four.json",
        _ if eleven => "film/gap-11.json",
        (_, true, true) => "film/gap-10-four.json",
        (_, _, true) => "film/gap-10.json",
        (_, true, _) => "film/gap-09.json",
        (true, ..) => "film/gap-07.json",
        _ => "film/gap.json",
    };
    std::fs::write(path, &json)?;
    println!("{} measurements were not steady", json.matches("\"steady\":false").count());
    println!("-> {path}{}", if provisional { "  (暂定)" } else { "" });
    Ok(())
}

/// The same cache with room behind the last row: let one token move it, and forget the row.
fn with_room(gpu: &Gpu, model: &Model, cache: &Cache, token: u32) -> Cache {
    let mut cache = cache.clone();
    let past = cache.iter().flatten().next().unwrap().0.shape[1];
    model.forward(&mut Tape::new(gpu), &gpu.ids(&[token]), 1, Some(&mut cache));
    gpu.wait();
    for (k, v) in cache.iter_mut().flatten() {
        k.shape[1] = past;
        v.shape[1] = past;
    }
    cache
}

/// From the ceiling to the clock on the wall. Every line but one is measured; the one is what is left.
#[allow(clippy::too_many_arguments)]
fn apart(
    bench: &Bench,
    replay: &Replay,
    paper: &[Command],
    seen: &[Seen],
    named: &[&str],
    [spans, kept]: [&Spans; 2],
    (past, floor): (usize, f64),
    speed: f64,
    kinds: &[(&str, &str, u32)],
    norm_bytes: usize,
) -> String {
    let pick = |wanted: &dyn Fn(&str) -> bool| -> Vec<Send> {
        seen.iter().zip(named).filter(|(_, name)| wanted(name)).map(|(seen, _)| seen.into()).collect()
    };
    let time = |commands: Vec<Send>| bench.milliseconds(|| replay.run(&commands));
    let (whole, whole_note) = time(pick(&|_| true));
    let mut steps = vec![("ceiling", "上限:躲不掉的字节 ÷ 搬运速度".to_string(), 0, floor)];
    let (mut rows, mut together, mut floors) = (vec![], 0.0, 0.0);
    println!("  {:<10} {:>4} {:>9} {:>9} {:>9} {:>9}", "", "条", "单独", "拿掉", "GB/s", "GFLOPS");
    for &(name, title, episode) in kinds {
        let (alone, alone_note) = time(pick(&|other| other == name));
        let (rest, rest_note) = time(pick(&|other| other != name));
        let of_it = || paper.iter().zip(named).filter(|(_, other)| **other == name).map(|(c, _)| c);
        let sum = |part: fn(&Command) -> usize| of_it().map(part).sum::<usize>() as f64;
        let (reads, writes, products) = (sum(|c| c.reads), sum(|c| c.writes), sum(|c| c.multiplications));
        let threads = of_it().map(|c| c.grid.iter().product::<usize>());
        let (fewest, most) = (threads.clone().min().unwrap(), threads.max().unwrap());
        // The part of the ceiling that belongs to this kind: weights, keys and values, but no results in between.
        let must = match name {
            "weights" | "table" | "compare" | "mix" => sum(|c| c.buffers[1]),
            "attention" => sum(|c| c.reads - c.buffers[0]),
            "small" => norm_bytes as f64,
            _ => 0.0,
        } / speed
            * 1e3;
        floors += must;
        together += alone;
        steps.push((name, title.to_string(), episode, alone - must));
        println!(
            "  {name:<10} {:>4} {alone:>9.3} {:>9.3} {:>9.1} {:>9.1}",
            of_it().count(),
            whole - rest,
            (reads + writes) / alone / 1e6,
            2.0 * products / alone / 1e6
        );
        rows.push(format!(
            "{{\"kind\":\"{name}\",\"commands\":{},\"threads_fewest\":{fewest},\"threads_most\":{most},\"alone_ms\":{alone:.4},\"whole_minus_the_rest_ms\":{:.4},\"at_least_ms\":{must:.4},\"bytes_read\":{reads},\"bytes_written\":{writes},\"multiplications\":{products},\"gigabytes_per_second\":{:.2},\"gflops\":{:.2},\n \"alone\":{{{alone_note}}},\"rest\":{{{rest_note}}}}}",
            of_it().count(), whole - rest, (reads + writes) / alone / 1e6, 2.0 * products / alone / 1e6
        ));
    }
    println!("  全部重放 {whole:.3},各类单独相加 {together:.3},上限的各份相加 {floors:.4}(应为 {floor:.4})");
    steps.push((
        "together",
        "合在一起跑,和单独相加的差(说不清)".into(),
        0,
        whole - together - (floor - floors),
    ));
    steps.push(("engine", "引擎自己跑,和重放的差(说不清)".into(), 0, kept.gpu - whole));
    steps.push(("queue", "CPU 排命令,GPU 闲着".into(), 12, kept.queue));
    steps.push(("handover", "交给 GPU、等它回话".into(), 12, kept.wait - kept.gpu));
    steps.push(("copy", "把分数抄回 CPU".into(), 12, kept.copy));
    steps.push(("pick", "挑一个 token".into(), 12, kept.pick + kept.clean));
    steps.push(("fresh", "每个 token 都换一批新内存".into(), 12, spans.wall - kept.wall));
    let sum: f64 = steps.iter().map(|step| step.3).sum();
    let mut lines = vec![];
    for (name, title, episode, ms) in &steps {
        println!(
            "  {ms:>9.3} 毫秒  {title}{}",
            if *episode > 0 { format!("(第 {episode} 集)") } else { String::new() }
        );
        lines.push(format!(
            "{{\"step\":\"{name}\",\"title\":\"{title}\",\"episode\":{episode},\"ms\":{ms:.4}}}"
        ));
    }
    println!("  {sum:>9.3} 毫秒  合计;实测 {:.3}", spans.wall);
    format!(
        "{{\"already_there\":{},\"wall_ms\":{:.4},\"sum_ms\":{sum:.4},\"replay_ms\":{whole:.4},\"replay\":{{{whole_note}}},\n\"steps\":[\n{}\n],\n\"kinds\":[\n{}\n]}}",
        past,
        spans.wall,
        lines.join(",\n"),
        rows.join(",\n")
    )
}

/// The products with the weights again, with one thing changed: a line of the kernel, or the threadgroup.
fn change(bench: &Bench, replay: &Replay, paper: &[Command], seen: &[Seen], named: &[&str]) -> String {
    let weights = |name: &str| ["weights", "table"].contains(&name);
    let ours = || seen.iter().zip(named).filter(|(_, name)| weights(name)).map(|(seen, _)| seen);
    let bytes: usize =
        paper.iter().zip(named).filter(|(_, name)| weights(name)).map(|(c, _)| c.buffers[1]).sum();
    let mut rows = vec![];
    let mut row = |what: &str, group: usize, (ms, note): (f64, String), extra: String| {
        println!("  {what:<13} 每组 {group:>4}:{ms:>8.3} 毫秒,每秒读 {:.1} GB", bytes as f64 / ms / 1e6);
        rows.push(format!(
            "{{\"kernel\":\"{what}\",\"threadgroup\":{group},\"ms\":{ms:.4},\"gigabytes_per_second\":{:.2},{extra}{note}}}",
            bytes as f64 / ms / 1e6
        ));
    };
    for group in [32, 64, 256, 1024] {
        let commands: Vec<Send> = ours().map(|seen| Send { group: [group, 1, 1], ..seen.into() }).collect();
        row("matmul", group, bench.milliseconds(|| replay.run(&commands)), String::new());
    }
    // One matrix of the layer at a time: the same loop for all, but not the same number of threads.
    let mut matrices = vec![];
    let in_layers: Vec<usize> = (0..seen.len()).filter(|&i| named[i] == "weights").collect();
    let of_role = |role: usize| in_layers.iter().skip(role).step_by(7).copied().collect::<Vec<_>>();
    let table: Vec<usize> = (0..seen.len()).filter(|&i| named[i] == "table").collect();
    let roles = ["q", "k", "v", "output", "gate", "up", "down"];
    for (name, which) in
        roles.iter().enumerate().map(|(i, name)| (*name, of_role(i))).chain([("table", table)])
    {
        let commands: Vec<Send> = which.iter().map(|&i| (&seen[i]).into()).collect();
        let (ms, note) = bench.milliseconds(|| replay.run(&commands));
        let bytes: usize = which.iter().map(|&i| paper[i].buffers[1]).sum();
        let (threads, long) = (paper[which[0]].grid[0], seen[which[0]].params[2]);
        let rate = bytes as f64 / ms / 1e6;
        println!("  {name:<7} {threads:>6} 个线程,每个读 {long} 个数:{ms:>7.3} 毫秒,每秒读 {rate:.1} GB");
        matrices.push(format!(
            "{{\"matrix\":\"{name}\",\"commands\":{},\"threads\":{threads},\"numbers_per_thread\":{long},\"ms\":{ms:.4},\"gigabytes_per_second\":{rate:.2},{note}}}",
            which.len()
        ));
    }
    // Starting a command and doing nothing in it, 507 times.
    let small: Vec<&Seen> =
        seen.iter().zip(named).filter(|(_, name)| **name == "small").map(|(seen, _)| seen).collect();
    let mut starts = vec![];
    for (what, one) in [("as_it_is", false), ("one_thread_each", true)] {
        let commands: Vec<Send> = small
            .iter()
            .map(|&seen| if one { Send { grid: [1; 3], group: [1; 3], ..seen.into() } } else { seen.into() })
            .collect();
        let (ms, note) = bench.milliseconds(|| replay.run(&commands));
        println!("  {} 条小计算,{what}:{ms:.3} 毫秒", small.len());
        starts.push(format!("{{\"small\":\"{what}\",\"commands\":{},\"ms\":{ms:.4},{note}}}", small.len()));
    }
    // The numbers must stay the same, except where nothing is multiplied.
    let last = ours().next_back().unwrap();
    replay.run(&[last.into()]);
    let right = result(last);
    for kernel in CHANGES {
        let commands: Vec<Send> = ours().map(|seen| Send { kernel, ..seen.into() }).collect();
        let time = bench.milliseconds(|| replay.run(&commands));
        let mut extra = String::new();
        // What would the whole token take? Everything else stays the engine's.
        let whole: Vec<Send> = seen
            .iter()
            .zip(named)
            .map(|(seen, name)| if weights(name) { Send { kernel, ..seen.into() } } else { seen.into() })
            .collect();
        if kernel != "only_read" {
            replay.run(&whole);
            replay.run(&[last.into()]);
            replay.run(&[Send { kernel, ..last.into() }]);
            let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
            let difference =
                result(last).iter().zip(&right).fold(0.0f32, |most, (x, y)| most.max((x - y).abs()));
            assert!(
                difference < 1e-3 * largest,
                "{kernel} computes something else: {difference} of {largest}"
            );
            let (ms, _) = bench.milliseconds(|| replay.run(&whole));
            extra = format!(
                "\"largest_difference\":{difference:e},\"largest_number\":{largest:e},\"whole_token_gpu_ms\":{ms:.4},"
            );
            println!(
                "  {kernel}:整个 token 的 GPU 时间会是 {ms:.3} 毫秒,分数最多差 {difference:e}(最大的分数 {largest:.1})"
            );
        }
        row(kernel, 32, time, extra);
    }
    format!(
        "{{\"weight_bytes\":{bytes},\"rows\":[\n{}\n],\n\"matrices\":[\n{}\n],\n\"starting_a_command\":[\n{}\n]}}",
        rows.join(",\n"),
        matrices.join(",\n"),
        starts.join(",\n")
    )
}

/// What the engine does around the GPU's work, one habit at a time.
fn habit(bench: &Bench, gpu: &Gpu, model: &Model, cache: &Cache, token: u32) -> String {
    let mut rows = vec![];
    for (name, habits) in [
        ("as_it_is", AS_IT_IS),
        ("keeps_the_pool", KEEPS_THE_POOL),
        ("does_not_read_back", Habits { read: false, ..AS_IT_IS }),
        ("neither", Habits { tidy: false, read: false }),
    ] {
        gpu.tidy();
        let (s, note) = bench.runs(1.05, |s: &Spans| s.wall, || one_token(gpu, model, cache, token, habits));
        println!("  {name:<20} {:.3} 毫秒,其中 GPU {:.3}", s.wall, s.gpu);
        rows.push(format!(
            "{{\"habit\":\"{name}\",\"wall_ms\":{:.4},\"gpu_ms\":{:.4},\"queue_ms\":{:.4},\"wait_ms\":{:.4},\"copy_ms\":{:.4},\"pick_ms\":{:.4},\"clean_ms\":{:.4},{note}}}",
            s.wall, s.gpu, s.queue, s.wait, s.copy, s.pick, s.clean
        ));
    }
    gpu.tidy();
    format!("{{\"already_there\":{},\"rows\":[\n{}\n]}}", APART[1], rows.join(",\n"))
}
