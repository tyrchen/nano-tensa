//! Everything that needs a clock.

use crate::Limits;
use crate::bench::Bench;
use crate::ceiling::{self, PEOPLE};
use crate::counts;
use crate::guesses::{questions, settings};
use crate::spy::Spy;
use crate::visitors::{RULES, SHOP, Visitor};
use nano_tensa::chat::page;
use nano_tensa::crowd::{Engine, Memory, block_bytes, forward};
use nano_tensa::data::Rng;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::Model;
use nano_tensa::product::GROUP;
use nano_tensa::serve::{BLOCK, Piece, Request, Settings};
use nano_tensa::tape::Tape;
use nano_tensa::words::Words;
use nano_tensa::write::pick;
use std::collections::HashMap;
use std::thread;
use std::time::{Duration, Instant};

const USUAL: [usize; 2] = [3, 11];

pub struct Bed<'a> {
    pub bench: &'a Bench<'a>,
    pub gpu: &'a Gpu,
    pub model: &'a Model,
    pub words: &'a Words,
}

/// A person who has read `start` tokens, and reads so many more. Everybody has blocks of their own, one after the other.
fn piece(who: usize, each: usize, start: usize, count: usize, wanted: usize, scores: usize) -> Piece {
    let tokens = (0..count).map(|i| (1000 + who * 77 + i * 13) as u32).collect();
    let blocks = (who * each..(who + 1) * each).collect();
    Piece { id: who as u64, tokens, start, blocks, guesses: 0, wanted, scores }
}

const SPANS: [&str; 4] = ["ms", "gpu_ms", "queue_ms", "choose_ms"];

/// One pass, taken apart: all of it; the GPU by its own clock; the CPU that queues the commands; copying the scores
/// and choosing the tokens.
fn pass(bed: &Bed, memory: &Memory, pass: &[Piece]) -> Vec<f64> {
    let (gpu, vocab) = (bed.gpu, bed.model.config.vocab);
    gpu.wait();
    gpu.seconds.set(0.0);
    let clock = Instant::now();
    let at = || clock.elapsed().as_secs_f64() * 1e3;
    let scores = forward(gpu, bed.model, memory, pass);
    gpu.send_list();
    let queued = at();
    gpu.wait();
    let done = at();
    if let Some(scores) = scores {
        let scores = gpu.read(&scores);
        thread::scope(|scope| {
            for row in scores.chunks(vocab) {
                scope.spawn(move || std::hint::black_box(pick(row, 0.0, &mut Rng(0))));
            }
        });
    }
    vec![at(), gpu.seconds.get() * 1e3, queued, at() - done]
}

/// How many commands is a pass, for how many people, and how many bytes does the GPU hold? No clock.
pub fn commands(bed: &Bed) -> String {
    let spy = Spy::new(bed.gpu);
    let memory = Memory::new(bed.gpu, &bed.model.config, 2 * 33);
    let mut rows = vec![];
    println!("\n  几个人写 | 几个人读长问题 | 几条命令");
    for (people, readers) in [(1, 0), (2, 0), (8, 0), (32, 0), (8, 1)] {
        let mut all: Vec<Piece> = (0..people).map(|who| piece(who, 2, 64, 1, 1, who)).collect();
        all.extend((0..readers).map(|who| piece(people + who, 2, 0, 64, 0, 0)));
        let seen = spy.watch(|| {
            let scores = forward(bed.gpu, bed.model, &memory, &all);
            bed.gpu.wait();
            drop(scores);
        });
        println!("  {people:>4} | {readers:>4} | {:>5}", seen.len());
        rows.push(format!(
            "{{\"writing\":{people},\"reading_64_tokens\":{readers},\"commands\":{}}}",
            seen.len()
        ));
    }
    rows.join(",\n")
}

/// 1 to 32 people who write, with a short and with a long text behind them.
pub fn people(bed: &Bed, limits: &Limits) -> String {
    let mut rows = vec![];
    let four = bed.model.four();
    let crowds = if bed.bench.trial { &PEOPLE[..3] } else { &PEOPLE[..] };
    println!("\n  前面几个 | 几个人 | 一趟(毫秒) GPU 排命令 挑字 | 每人每秒 | 一共每秒 | 上限的百分之几");
    for past in [64, 1024] {
        let (each, most) = (past / BLOCK + 1, crowds[crowds.len() - 1]);
        let memory = Memory::new(bed.gpu, &bed.model.config, each * most);
        for who in 0..most {
            for start in (0..past).step_by(256) {
                forward(bed.gpu, bed.model, &memory, &[piece(who, each, start, 256.min(past), 0, 0)]);
                bed.gpu.wait();
            }
        }
        bed.gpu.tidy();
        for &people in crowds {
            let all: Vec<Piece> = (0..people).map(|who| piece(who, each, past, 1, 1, who)).collect();
            let name = format!("people-{past}-{people}");
            let (spans, json) = bed.bench.measure(&name, USUAL, &SPANS, || pass(bed, &memory, &all));
            let [moving, computing] =
                ceiling::times(limits, ceiling::pass(&bed.model.config, four, people, past));
            let least = moving.max(computing);
            let (each_second, share) = (1e3 / spans[0], least / spans[0] * 100.0);
            println!(
                "  {past:>5} {people:>4} | {:>8.2} {:>8.2} {:>6.2} {:>6.2} | {each_second:>7.1} | {:>8.1} | {share:>5.1}",
                spans[0],
                spans[1],
                spans[2],
                spans[3],
                each_second * people as f64
            );
            rows.push(format!(
                "{{\"past\":{past},\"people\":{people},\"at_least_ms\":{least:.4},\"tokens_per_second\":{:.2},\"share_of_the_ceiling\":{:.4},\"cache_bytes_per_person\":{},{json}}}",
                each_second * people as f64, share / 100.0, each * block_bytes(&bed.model.config)
            ));
        }
        drop(memory);
        bed.gpu.tidy();
    }
    rows.join(",\n")
}

/// Eight people write while a ninth reads a long question. How long do they wait for a slice of it?
pub fn slices(bed: &Bed) -> String {
    let mut rows = vec![];
    let (each, writers) = (17, 8);
    let memory = Memory::new(bed.gpu, &bed.model.config, each * (writers + 1));
    println!("\n  八个人写,一个人读:每趟读几个 | 一趟(毫秒) | 每秒读几个");
    for slice in [0, 16, 32, 64, 128, 256, 512, 1024] {
        let mut all: Vec<Piece> = (0..writers).map(|who| piece(who, each, 64, 1, 1, who)).collect();
        if slice > 0 {
            all.push(piece(writers, each, 0, slice, 0, 0));
        }
        let (spans, json) =
            bed.bench.measure(&format!("slice-{slice}"), USUAL, &SPANS, || pass(bed, &memory, &all));
        println!("  {slice:>5} | {:>8.2} | {:>8.0}", spans[0], slice as f64 / spans[0] * 1e3);
        rows.push(format!("{{\"slice\":{slice},\"writing\":{writers},{json}}}"));
    }
    rows.join(",\n")
}

/// Weights in 4 bits and a few rows: which kernel is the best one?
pub fn kernels(bed: &Bed) -> String {
    let gpu = bed.gpu;
    let mut rows = vec![];
    println!("\n  矩阵 | 几行 | 一行一行解 | 一块一块解 | 先全部打开(微秒)");
    let weights = &bed.model.weights;
    let small = weights.iter().find(|w| w.four && w.shape[1] < 4096).unwrap();
    for (name, w) in [("small", small), ("vocabulary", &weights[0])] {
        let [_, cols, inner] = w.shape;
        for count in [1, 2, 4, 8, 16, 32, 64, 128, 256] {
            let x = gpu.tensor(&vec![0.5; count * inner], [1, count, inner]);
            let y = gpu.empty([1, count, cols]);
            let sizes = [count, cols, inner, 0].map(|n| n as u32);
            let timed = |work: &dyn Fn() -> Option<Tensor>| {
                gpu.wait();
                gpu.seconds.set(0.0);
                let kept = work();
                gpu.wait();
                drop(kept);
                vec![gpu.seconds.get() * 1e6]
            };
            let ways: [(&str, &dyn Fn() -> Option<Tensor>); 3] = [
                ("rows", &|| {
                    gpu.run("matmul_four_rows", &[&x, w, &y], &sizes, [GROUP * cols, 1, 1]);
                    None
                }),
                ("blocks", &|| {
                    let grid = [cols.div_ceil(32), count.div_ceil(16)];
                    gpu.run_groups("matmul_four_blocks", &[&x, w, &y], &sizes, grid, GROUP, &[4 * 32 * 32]);
                    None
                }),
                ("open", &|| {
                    let mut tape = Tape::new(gpu);
                    let (a, b) = (tape.input("x", &x), tape.input("w", w));
                    let y = tape.matmul(a, b, true);
                    let y = tape.finish(y);
                    gpu.send_list();
                    Some(y)
                }),
            ];
            let mut line = format!("  {name:>10} {count:>4} |");
            for (way, work) in ways {
                if way == "rows" && count > 16 {
                    line += "          |";
                    continue;
                }
                let (us, json) =
                    bed.bench
                        .measure(&format!("kernel-{name}-{count}-{way}"), USUAL, &["us"], || timed(work));
                line += &format!(" {:>8.0} |", us[0]);
                rows.push(format!(
                    "{{\"matrix\":{name:?},\"cols\":{cols},\"rows\":{count},\"way\":{way:?},{json}}}"
                ));
            }
            println!("{line}");
        }
    }
    rows.join(",\n")
}

/// One step of the list of visitors, in seconds.
const STEP: f64 = 0.040;
const HEARD: [&str; 9] = [
    "seconds",
    "tokens",
    "first_ms_middle",
    "first_ms_90",
    "first_ms_most",
    "next_ms_middle",
    "next_ms_99",
    "next_ms_most",
    "known",
];

fn at_share(sorted: &[f64], share: f64) -> f64 {
    sorted.get(((sorted.len() - 1) as f64 * share) as usize).copied().unwrap_or(0.0)
}

/// Let the visitors come at their times. What do they hear, and when?
fn trace(engine: &mut Engine, visitors: &[Visitor]) -> Vec<f64> {
    let clock = Instant::now();
    let (mut left, mut heard) = (visitors.iter().peekable(), HashMap::<u64, (f64, bool)>::new());
    let (mut first, mut next, mut tokens, mut known) = (vec![], vec![], 0, 0);
    let now = || clock.elapsed().as_secs_f64();
    loop {
        while let Some(visitor) = left.next_if(|visitor| visitor.at as f64 * STEP <= now()) {
            let id = engine.scheduler.join(visitor.request.clone()).unwrap();
            // The clock of this visitor starts when they come, not when the engine has time for them.
            heard.insert(id, (visitor.at as f64 * STEP, false));
        }
        if engine.scheduler.is_empty() {
            let Some(visitor) = left.peek() else { break };
            thread::sleep(Duration::from_secs_f64((visitor.at as f64 * STEP - now()).max(0.0)));
            continue;
        }
        for news in engine.step() {
            let (last, writing) = heard[&news.id];
            let ms = (now() - last) * 1e3;
            if writing {
                next.push(ms)
            } else {
                first.push(ms)
            }
            if !writing {
                known += news.known;
            }
            heard.insert(news.id, (now(), true));
            tokens += news.tokens.len();
        }
    }
    let seconds = now();
    first.sort_by(f64::total_cmp);
    next.sort_by(f64::total_cmp);
    let of = |list, share| at_share(list, share);
    let next = [0.5, 0.99, 1.0].map(|share| of(&next, share));
    let first = [0.5, 0.9, 1.0].map(|share| of(&first, share));
    [&[seconds, tokens as f64][..], &first, &next, &[known as f64]].concat()
}

/// The ladder of counts.rs with a clock, and guesses on top.
pub fn arrivals(bed: &Bed, visitors: &[Visitor]) -> String {
    let visitors = if bed.bench.trial { &visitors[..6] } else { visitors };
    let mut rows = vec![];
    println!("\n  全部说完(秒) | 每秒几个 | 第一个字:中间 九成 最久 | 下一个字:中间 99% 最久(毫秒)");
    let mut ways: Vec<_> = counts::ways().into_iter().filter(|way| way.3 > 64).collect();
    let (_, _, last, blocks) = ways[ways.len() - 1].clone();
    ways.push(("guess", "再猜 4 个", Settings { guesses: 4, ..last }, blocks));
    for (name, title, settings, _) in ways {
        // Everything three times, in quiet moments of their own. The one in the middle is shown.
        let mut tries: Vec<(Vec<f64>, String)> = (0..if bed.bench.trial { 1 } else { 3 })
            .map(|n| {
                bed.bench.measure(
                    &format!("arrivals-{}-{n}", name.replace([' ', ','], "-")),
                    [0, 1],
                    &HEARD,
                    || {
                        let mut engine = Engine::new(bed.gpu, bed.model, settings.clone(), 128);
                        let numbers = trace(&mut engine, visitors);
                        bed.gpu.wait();
                        drop(engine);
                        bed.gpu.tidy();
                        numbers
                    },
                )
            })
            .collect();
        tries.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
        let x = &tries[tries.len() / 2].0;
        println!(
            "  {:>8.2} | {:>7.1} | {:>7.0} {:>7.0} {:>7.0} | {:>6.1} {:>6.1} {:>6.1} | {title}",
            x[0],
            x[1] / x[0],
            x[2],
            x[3],
            x[4],
            x[5],
            x[6],
            x[7]
        );
        let tries: Vec<String> = tries.iter().map(|(_, json)| format!("{{{json}}}")).collect();
        rows.push(format!(
            "{{\"way\":{name:?},\"tokens_per_second\":{:.2},\"tries\":[{}]}}",
            x[1] / x[0],
            tries.join(",\n ")
        ));
    }
    rows.join(",\n")
}

/// The time to the first token of a question behind the rules of the shop, when the rules are known and when not.
pub fn beginnings(bed: &Bed) -> String {
    let mut rows = vec![];
    println!("\n  记住开头 | 认得几个 token | 第一个字(毫秒)");
    for keep in [false, true] {
        let mut engine = Engine::new(bed.gpu, bed.model, Settings { keep, ..settings(bed.words, 1, 0) }, 64);
        let mut n = 0;
        let mut ask = || {
            n += 1;
            let turns = [("system", RULES.to_string()), ("user", SHOP[n % SHOP.len()].to_string())];
            let text = page(bed.words, &turns, false);
            let clock = Instant::now();
            engine.scheduler.join(Request { text, room: 1, temperature: 0.0, seed: 1 }).unwrap();
            let mut known = 0;
            while !engine.scheduler.is_empty() {
                engine.step().iter().for_each(|news| known = news.known);
            }
            vec![clock.elapsed().as_secs_f64() * 1e3, known as f64]
        };
        ask(); // somebody was here before
        let (numbers, json) =
            bed.bench.measure(&format!("beginning-{keep}"), USUAL, &["first_ms", "known"], ask);
        println!("  {keep:>5} | {:>5} | {:>8.2}", numbers[1], numbers[0]);
        rows.push(format!("{{\"keep\":{keep},{json}}}"));
        bed.gpu.wait();
        drop(engine);
        bed.gpu.tidy();
    }
    rows.join(",\n")
}

/// Text that repeats itself and text that does not, alone and in company, with and without guesses.
pub fn guessing(bed: &Bed) -> String {
    let mut rows = vec![];
    println!("\n  几个人 | 猜几个 | 每秒几个 token | 走了几趟");
    let (crowds, texts) = if bed.bench.trial { (&[1, 2][..], 1) } else { (&[1, 8, 32][..], 5) };
    for (kind, title, question) in questions().into_iter().take(texts) {
        for &people in crowds {
            for most in [0, 4, 8] {
                let name = format!("guess-{kind}-{people}-{most}");
                let text = page(bed.words, &[("user", question.clone())], false);
                let (numbers, json) =
                    bed.bench.measure(&name, [1, 3], &["seconds", "tokens", "passes"], || {
                        let blocks = people * (text.len() + 128).div_ceil(BLOCK);
                        let mut engine =
                            Engine::new(bed.gpu, bed.model, settings(bed.words, people, most), blocks);
                        for _ in 0..people {
                            let request =
                                Request { text: text.clone(), room: 128, temperature: 0.0, seed: 1 };
                            engine.scheduler.join(request).unwrap();
                        }
                        // Reading the question is not what is compared here.
                        while engine.scheduler.people.len() + engine.scheduler.line.len() == people
                            && (engine.scheduler.people.is_empty()
                                || engine.scheduler.people.iter().any(|person| person.unread() > 1))
                        {
                            engine.step();
                        }
                        let (clock, mut tokens, mut passes) = (Instant::now(), 0, 0);
                        while !engine.scheduler.is_empty() {
                            tokens += engine.step().iter().map(|news| news.tokens.len()).sum::<usize>();
                            passes += 1;
                        }
                        let seconds = clock.elapsed().as_secs_f64();
                        bed.gpu.wait();
                        drop(engine);
                        bed.gpu.tidy();
                        vec![seconds, tokens as f64, passes as f64]
                    });
                println!(
                    "  {title} {people:>3} {most:>3} | {:>8.1} | {:>4}",
                    numbers[1] / numbers[0],
                    numbers[2]
                );
                rows.push(format!(
                    "{{\"text\":{kind:?},\"people\":{people},\"guesses_at_most\":{most},\"tokens_per_second\":{:.2},{json}}}",
                    numbers[1] / numbers[0]
                ));
            }
        }
    }
    rows.join(",\n")
}
