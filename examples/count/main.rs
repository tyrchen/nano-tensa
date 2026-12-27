//! How fast could a model possibly run? Count before writing any kernel: how often each kind of
//! computation runs, how many multiplications it takes, and how many bytes it moves, for one
//! training step and for writing one character. Then divide by the two limits of the chip.
//!
//!   cargo run --release --example count -- [config.json ...] --gflops 7813.7 --gbs 291.4
//!
//! A model that this engine can run is counted three times: as the engine keeps it (FP32), as its file
//! keeps it (BF16), and in 4 bits.
//! The limits count as provisional until they have been measured: add --measured then.
//! The counts are checked against what the engine really sends to the GPU: for the tiny model, and for a
//! small model with the parts of Qwen3. examples/gap checks the real Qwen3-0.6B in the same way.
//! Writes film/count.json.

mod model;
mod paper;
mod spy;

use model::{Family, Shape, Work};
use nano_tensa::data::{END, Vocab, load_poems};
use nano_tensa::gpu::Gpu;
use nano_tensa::limits;
use nano_tensa::model::{CONFIG, Model};
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, BATCH, SEED, forward_loss};
use paper::{Command, Numbers, Paper};
use spy::{Seen, Spy, compare};

/// How many characters are already there when the next one is written.
const TINY_PAST: usize = 32;
const LARGE_PAST: usize = 1024;

struct Limits {
    gflops: f64,
    gbs: f64,
    measured: bool,
}

impl Limits {
    /// A multiplication takes at least one multiply-add, which counts as two operations.
    fn compute_seconds(&self, multiplications: usize) -> f64 {
        2.0 * multiplications as f64 / (self.gflops * 1e9)
    }

    fn move_seconds(&self, bytes: usize) -> f64 {
        bytes as f64 / (self.gbs * 1e9)
    }

    /// Computing and moving can overlap, so a command takes at least the longer of the two.
    fn seconds(&self, multiplications: usize, bytes: usize) -> f64 {
        self.compute_seconds(multiplications).max(self.move_seconds(bytes))
    }
}

/// All commands of one kind, added up.
#[derive(Default)]
struct Kind {
    name: &'static str,
    times: usize,
    by_phase: [usize; 3],
    multiplications: usize,
    comparisons: usize,
    reads: usize,
    writes: usize,
    seconds: f64,
}

fn kinds(commands: &[Command], limits: Option<&Limits>) -> Vec<Kind> {
    let mut kinds: Vec<Kind> = vec![];
    for c in commands {
        // Two kernels, one computation.
        let name = c.kernel.trim_end_matches("_tiled");
        let at = kinds.iter().position(|k| k.name == name).unwrap_or_else(|| {
            kinds.push(Kind { name, ..Kind::default() });
            kinds.len() - 1
        });
        let kind = &mut kinds[at];
        kind.times += 1;
        kind.by_phase[["forward", "backward", "update"].iter().position(|&p| p == c.phase).unwrap()] += 1;
        kind.multiplications += c.multiplications;
        kind.comparisons += c.comparisons;
        kind.reads += c.reads;
        kind.writes += c.writes;
        kind.seconds += limits.map_or(0.0, |l| l.seconds(c.multiplications, c.reads + c.writes));
    }
    kinds.sort_by_key(|k| std::cmp::Reverse((k.multiplications, k.reads + k.writes)));
    kinds
}

fn main() -> std::io::Result<()> {
    let (mut configs, mut gflops, mut gbs, mut measured) = (vec![], None, None, false);
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        let mut number = || words.next().and_then(|n| n.parse().ok()).expect("a number after the option");
        match word.as_str() {
            "--gflops" => gflops = Some(number()),
            "--gbs" => gbs = Some(number()),
            "--measured" => measured = true,
            _ => configs.push(word),
        }
    }
    let limits = gflops.zip(gbs).map(|(gflops, gbs)| Limits { gflops, gbs, measured });

    let tiny = model::tiny();
    let step = Work { batch: BATCH, chars: CONFIG.context, past: 0, train: true };
    let next = Work { batch: 1, chars: 1, past: TINY_PAST, train: false };
    let check = format!("{},\n{}", check(&tiny, step, next), check_open());
    let mut models = vec![report(&tiny, step, next, None, limits.as_ref())];
    let mut refused = vec![];
    for config in &configs {
        match model::load(config) {
            Ok(shape) => {
                let on_disk = Some(model::bytes_on_disk(config, shape.tied)?).filter(|&bytes| bytes > 0);
                let step = Work { batch: 1, chars: LARGE_PAST, past: 0, train: true };
                let next = Work { batch: 1, chars: 1, past: LARGE_PAST, train: false };
                if shape.engine_runs_it() {
                    for numbers in [Numbers::Fp32, Numbers::FourBit] {
                        models.push(report(
                            &Shape { numbers, ..shape.clone() },
                            step,
                            next,
                            None,
                            limits.as_ref(),
                        ));
                    }
                }
                models.push(report(&shape, step, next, on_disk, limits.as_ref()));
            }
            Err(reason) => {
                let name = config.split('/').find_map(|part| part.strip_prefix("models--")).unwrap_or(config);
                println!("\n{name}: 不会数 ({reason})");
                refused.push(format!(r#"{{"model":"{}","reason":{reason:?}}}"#, name.replace("--", "/")));
            }
        }
    }
    let limits = limits.map_or("null".into(), |l| {
        let crossover = l.gflops / 2.0 / l.gbs;
        format!(
            r#"{{"gflops":{},"gigabytes_per_second":{},"provisional":{},"multiplications_per_byte_where_they_meet":{crossover:.3}}}"#,
            l.gflops, l.gbs, !l.measured
        )
    });
    std::fs::write(
        "film/count.json",
        format!(
            "{{\"limits\":{limits},\n\"check\":{{{check}}},\n\"models\":[\n{}\n],\n\"refused\":[{}]}}\n",
            models.join(",\n"),
            refused.join(",")
        ),
    )
}

// ---------- is the paper right? ----------

/// Let the real engine train one step and write one character, and compare every command.
fn check(shape: &Shape, step: Work, next: Work) -> String {
    let gpu = Gpu::as_filmed();
    let spy = Spy::new(&gpu);
    let model = Model::new(&gpu, CONFIG, SEED);
    let poems = load_poems("data/train.txt", &Vocab::load());
    let batch: Vec<&Vec<u32>> = poems.iter().take(step.batch).collect();
    let mut optimizer = AdamW::new(&gpu, &model);
    let trained = spy.watch(|| {
        let mut tape = Tape::new(&gpu);
        let (loss, counted) = forward_loss(&mut tape, &model, &batch);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        optimizer.step(&tape, &model, 1e-3, counted);
        gpu.wait();
    });
    let mut cache = vec![None; CONFIG.layers];
    let poem = poems.iter().find(|p| p.len() >= next.past).unwrap();
    let old = gpu.ids(&[&[END], &poem[..next.past - 1]].concat());
    model.forward(&mut Tape::new(&gpu), &old, 1, Some(&mut cache));
    let new = gpu.ids(&poem[next.past - 1..next.past]);
    let written = spy.watch(|| {
        model.forward(&mut Tape::new(&gpu), &new, 1, Some(&mut cache));
        gpu.wait();
    });
    let train = checked("train_step", &shape.run(step), &trained);
    format!("{train},\n{}", checked("next_character", &shape.run(next), &written))
}

/// The same for the parts of Qwen3. The sizes are small and all different; four heads share two keys.
fn check_open() -> String {
    let shape = Shape {
        name: "small-qwen3".into(),
        vocab: 96,
        dim: 32,
        layers: 2,
        heads: 4,
        key_heads: 2,
        head_dim: 12,
        hidden: 48,
        family: Family::Qwen3,
        ..model::tiny()
    };
    let gpu = Gpu::as_filmed();
    let spy = Spy::new(&gpu);
    let model = Model::new(&gpu, shape.engine_config().unwrap(), SEED);
    let mut optimizer = AdamW::new(&gpu, &model);
    let text = |count: usize| (0..count as u32).map(|i| i * 7 % 96).collect::<Vec<u32>>();
    let trained = spy.watch(|| {
        let mut tape = Tape::new(&gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&text(16)), 1, None);
        let loss = tape.cross_entropy(scores, &gpu.ids(&text(16)));
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        optimizer.step(&tape, &model, 1e-3, 16);
        gpu.wait();
    });
    let step = Work { batch: 1, chars: 16, past: 0, train: true };
    let mut rows = vec![checked("small_qwen3_train_step", &shape.run(step), &trained)];
    let mut cache = vec![None; shape.layers];
    model.forward(&mut Tape::new(&gpu), &gpu.ids(&text(7)), 1, Some(&mut cache));
    let written = spy.watch(|| {
        model.forward(&mut Tape::new(&gpu), &gpu.ids(&text(1)), 1, Some(&mut cache));
        gpu.wait();
    });
    let next = Work { batch: 1, chars: 1, past: 7, train: false };
    rows.push(checked("small_qwen3_next_token", &shape.run(next), &written));
    rows.join(",\n")
}

fn checked(name: &str, paper: &Paper, seen: &[Seen]) -> String {
    let products = compare(&paper.commands, seen);
    println!("{name}: 纸上 {} 条,引擎真正发出 {} 条,逐条一致", paper.commands.len(), seen.len());
    format!(
        r#""{name}":{{"commands_on_paper":{},"commands_sent":{},"matmuls_sent":{},"matmul_multiplications_sent":{products},"identical":true}}"#,
        paper.commands.len(),
        seen.len(),
        seen.iter().filter(|s| s.kernel.starts_with("matmul")).count(),
    )
}

// ---------- the tables ----------

fn report(shape: &Shape, step: Work, next: Work, on_disk: Option<usize>, limits: Option<&Limits>) -> String {
    let write = shape.run(next);
    let (parameters, bytes) = (write.parameters(), write.weight_bytes());
    println!("\n{} ({}): {parameters} 个参数, {bytes} 字节", shape.name, shape.numbers.name());
    if let Some(on_disk) = on_disk {
        assert_eq!(on_disk, bytes, "the files hold other weights than we counted");
        println!("和磁盘上的权重文件核对: 一字节不差");
    }
    // Nobody trains the 4-bit numbers themselves.
    let train = (shape.numbers != Numbers::FourBit).then(|| table(shape, step, &shape.run(step), limits));
    let family = match shape.family {
        Family::Tiny { .. } => "tiny",
        Family::Qwen2 => "qwen2",
        Family::Qwen3 => "qwen3",
    };
    format!(
        "{{\"model\":\"{}\",\"family\":\"{family}\",\"vocab\":{},\"dim\":{},\"layers\":{},\"heads\":{},\"key_heads\":{},\"head_dim\":{},\"hidden\":{},\n\
         \"numbers\":\"{}\",\"bytes_per_number\":{},\"tied\":{},\"parameters\":{parameters},\"weight_bytes\":{},\"weight_bytes_on_disk\":{},\n\
         \"train_step\":{},\n\"next_character\":{}}}",
        shape.name,
        shape.vocab,
        shape.dim,
        shape.layers,
        shape.heads,
        shape.key_heads,
        shape.head_dim,
        shape.hidden,
        shape.numbers.name(),
        shape.numbers.width(),
        shape.tied,
        bytes,
        on_disk.map_or("null".into(), |b| b.to_string()),
        train.unwrap_or("null".into()),
        table(shape, next, &write, limits),
    )
}

fn table(shape: &Shape, work: Work, paper: &Paper, limits: Option<&Limits>) -> String {
    let Work { batch, chars, past, train } = work;
    if train {
        println!("\n训练一步: {batch} 段,每段 {chars} 个字");
    } else {
        println!("\n写一个字: 前面已有 {past} 个字");
    }
    println!("{:>14} {:>5} {:>18} {:>16} {:>9}", "", "次数", "乘法", "字节", "乘法/字节");
    let kinds = kinds(&paper.commands, limits);
    let mut rows = vec![];
    for k in &kinds {
        let bytes = k.reads + k.writes;
        let density = k.multiplications as f64 / bytes as f64;
        println!("{:>14} {:>5} {:>18} {bytes:>16} {density:>9.2}", k.name, k.times, k.multiplications);
        let bound = limits.map_or(String::new(), |l| {
            let by = if density > l.gflops / 2.0 / l.gbs { "compute" } else { "memory" };
            format!(
                r#","at_least_ms":{:.6},"limited_by":"{by}","provisional":{}"#,
                k.seconds * 1e3,
                !l.measured
            )
        });
        rows.push(format!(
            r#"{{"kind":"{}","times":{},"forward":{},"backward":{},"update":{},"multiplications":{},"bytes_read":{},"bytes_written":{},"multiplications_per_byte":{density:.4},"id_comparisons":{}{bound}}}"#,
            k.name, k.times, k.by_phase[0], k.by_phase[1], k.by_phase[2], k.multiplications, k.reads, k.writes, k.comparisons
        ));
    }
    for k in kinds.iter().filter(|k| k.comparisons > 0) {
        println!("{} 另外要比较编号 {} 次,一次乘法也没有", k.name, k.comparisons);
    }
    let multiplications: usize = kinds.iter().map(|k| k.multiplications).sum();
    let bytes: usize = kinds.iter().map(|k| k.reads + k.writes).sum();
    let floor = shape.floor_bytes(work, paper.weight_bytes());
    println!("{:>14} {:>5} {multiplications:>18} {bytes:>16}", "合计", paper.commands.len());
    let short = (!train && shape.numbers != Numbers::FourBit).then(|| shape.engine_config()).flatten().map(
        |config| {
            let bits = 8 * shape.numbers.width();
            let work = limits::one_token(&config, past, limits::Bits { weights: bits, cache: bits });
            assert_eq!(work.bytes, floor, "src/limits.rs counts other bytes");
            work.multiplications
        },
    );
    if let Some(short) = short {
        println!("{:>14} {:>5} {short:>18} {floor:>16}", "其中躲不掉的", "");
    }
    let bound = limits.map_or("null".into(), |l| {
        let apart = kinds.iter().map(|k| k.seconds).sum::<f64>();
        let merged = l.seconds(multiplications, floor);
        let note = if l.measured { "" } else { " (上限是暂定值)" };
        println!(
            "一条一条做,最快 {:.3} 毫秒;全部并成一条,最快 {:.3} 毫秒{note}",
            apart * 1e3,
            merged * 1e3
        );
        format!(
            r#"{{"provisional":{},"one_by_one_ms":{:.6},"one_by_one_per_second":{:.3},"merged_ms":{:.6},"merged_per_second":{:.3},"merged_compute_ms":{:.6},"merged_move_ms":{:.6}}}"#,
            !l.measured,
            apart * 1e3,
            1.0 / apart,
            merged * 1e3,
            1.0 / merged,
            l.compute_seconds(multiplications) * 1e3,
            l.move_seconds(floor) * 1e3
        )
    });
    format!(
        "{{\"batch\":{batch},\"characters\":{chars},\"already_there\":{past},\"commands\":{},\"kinds_of_computation\":{},\"multiplications\":{multiplications},\"bytes_moved\":{bytes},\"bytes_unavoidable\":{floor},\"multiplications_in_src_limits\":{},\n\
         \"fastest\":{bound},\n\"kinds\":[\n{}\n]}}",
        paper.commands.len(),
        kinds.len(),
        short.map_or("null".into(), |n| n.to_string()),
        rows.join(",\n")
    )
}
