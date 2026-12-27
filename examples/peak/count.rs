//! What can be known without a clock: for every rung, the commands of a step, its bytes and multiplications, the
//! ceiling of every piece, and the memory. Everything is worked out from the sheet of a recording, which says what
//! every command reads and writes, and from the limits of episode 6.

use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::learner::Learner;
use nano_tensa::mixed::{Recipe, Trainer};
use nano_tensa::model::Model;
use nano_tensa::replay::{Line, Recording, Step, lives};
use nano_tensa::words::Words;
use std::collections::BTreeMap;
use std::error::Error;

/// The limits of this chip from episode 6: GB/s, and GFLOPS of the shaders, of the matrix units in FP32, and in 16
/// bits. Each the best median of film/limits.json.
#[derive(Clone, Copy)]
pub struct Limits {
    pub read: f64,
    pub shader: f64,
    pub units: f64,
    pub units_16: f64,
}

impl Limits {
    pub fn load() -> Result<Limits, Box<dyn Error>> {
        let count = Json::parse(&std::fs::read_to_string("film/count.json")?)?;
        let limits = Json::parse(&std::fs::read_to_string("film/limits.json")?)?;
        let best = |numbers: &[&str]| {
            let shapes = limits["matrix_units"]["shapes"].list();
            let fits = shapes.iter().filter(|s| numbers.contains(&s["numbers"].text().unwrap_or("")));
            fits.filter_map(|s| s["median"].number()).fold(0.0, f64::max)
        };
        Ok(Limits {
            read: count["limits"]["gigabytes_per_second"].number().ok_or("no GB/s")?,
            shader: count["limits"]["gflops"].number().ok_or("no GFLOPS")?,
            units: best(&["FP32"]),
            units_16: best(&["FP16", "BF16"]).min(best(&["BF16"])),
        })
    }
}

/// The pieces of a step, as the strip of the film shows them.
pub const PIECES: [(&str, &str); 9] = [
    ("products", "矩阵乘法"),
    ("attention", "注意力"),
    ("loss", "损失和它的梯度"),
    ("narrow", "变成 16 位"),
    ("norms and the rest", "归一化和其余的小计算"),
    ("embed", "查表"),
    ("length", "所有梯度的长度"),
    ("update", "更新权重"),
    ("gather", "攒梯度"),
];

pub fn piece(step: &Step) -> &'static str {
    match step.name.as_str() {
        name if name.starts_with("matmul") || name.starts_with("product_") => "products",
        name if name.starts_with("attend") => "attention",
        name if name.starts_with("cross_entropy") || name == "scale" => "loss",
        name if name.starts_with("narrow_") => "narrow",
        name if name.starts_with("embed") => "embed",
        "squares" | "total" => "length",
        name if name.starts_with("adam") => "update",
        "gather" => "gather",
        _ => "norms and the rest",
    }
}

/// Multiplications of a command, and the limit that holds for it in GFLOPS.
pub fn work(step: &Step, limits: Limits) -> (f64, f64) {
    let n = |i: usize| step.numbers[i] as f64;
    let name = step.name.as_str();
    if name.starts_with("matmul") || name.starts_with("product_") {
        let units = name.starts_with("matmul_blocks") || name == "matmul_four";
        let limit = if name.starts_with("product_") {
            limits.units_16
        } else if units {
            limits.units
        } else {
            limits.shader
        };
        return (n(0) * n(1) * n(2) * step.grid[2] as f64, limit);
    }
    if name.starts_with("attend") {
        // [heads, chars, start, seen, stride, width]: with no cache, a row looks at itself and those before it.
        let (chars, width) = (n(1), n(5));
        let pairs = chars * (chars + 1.0) / 2.0;
        // How many products of a row of q with keys of the same length: scores and mixing forward; the way back
        // computes the scores again and three more.
        let (heads, products) = match name {
            "attend" => (step.grid[1] as f64, 2.0),
            "attend_back_q" => (step.grid[1] as f64, 3.0),
            "attend_back_kv" => (step.grid[1] as f64 * n(0), 4.0),
            _ => (step.grid[0] as f64 / chars, 2.0), // attend_row: a threadgroup for every row
        };
        let limit = if name == "attend_row" { limits.shader } else { limits.units };
        return (heads * pairs * width * products, limit);
    }
    (0.0, limits.shader)
}

/// The bytes of every place a command touches, once: the update without copies is handed the weight twice.
pub fn bytes(step: &Step) -> f64 {
    let places = &step.places;
    let first =
        |i: usize| !places[..i].iter().any(|p| p.block.is(&places[i].block) && p.offset == places[i].offset);
    (0..places.len()).filter(|&i| first(i)).map(|i| places[i].bytes as f64).sum()
}

/// Milliseconds at least: the bytes at the speed of reading, or the operations at the speed of the units it uses.
pub fn floor(step: &Step, limits: Limits) -> f64 {
    let (multiplications, limit) = work(step, limits);
    (bytes(step) / (limits.read * 1e9)).max(2.0 * multiplications / (limit * 1e9)) * 1e3
}

/// The commands in the order of the list, the phase of each: forward, loss, backward, update.
fn phases(recording: &Recording) -> Vec<(&Step, &'static str)> {
    let rounds = &recording.sheet.rounds;
    let mut order: Vec<usize> = (0..rounds.len()).collect();
    order.sort_by_key(|&i| rounds[i]);
    let mut in_list: Vec<(usize, &Step)> = order.into_iter().zip(&recording.steps).collect();
    in_list.sort_by_key(|(i, _)| *i);
    let mut phase = "forward";
    let mut all = vec![];
    for (_, step) in in_list {
        phase = match (phase, piece(step)) {
            // The next piece of a gathered step begins.
            (_, "embed") if step.name == "embed" => "forward",
            (_, "loss") => "loss",
            ("loss", _) => "backward",
            (_, "length" | "update") => "update",
            (now, _) => now,
        };
        all.push((step, phase));
    }
    all
}

/// The sums of a set of commands: bytes, multiplications, operations on each kind of unit, and their ceiling.
#[derive(Default, Clone, Copy)]
struct Sums {
    commands: usize,
    bytes: f64,
    multiplications: f64,
    floor_ms: f64,
}

impl Sums {
    fn add(&mut self, step: &Step, limits: Limits) {
        self.commands += 1;
        self.bytes += bytes(step);
        self.multiplications += work(step, limits).0;
        self.floor_ms += floor(step, limits);
    }

    fn json(&self) -> String {
        format!(
            "\"commands\":{},\"bytes\":{:.0},\"multiplications\":{:.0},\"floor_ms\":{:.4}",
            self.commands, self.bytes, self.multiplications, self.floor_ms
        )
    }
}

/// The ceiling of a step from its recording, by phase and by piece. Also the bytes that are kept from the way forward
/// for the way back.
fn ceiling(recording: &Recording, limits: Limits, tokens: usize) -> String {
    let list = phases(recording);
    let (mut all, mut by_phase, mut by_piece) = (Sums::default(), BTreeMap::new(), BTreeMap::new());
    for &(step, phase) in &list {
        all.add(step, limits);
        by_phase.entry(phase).or_insert_with(Sums::default).add(step, limits);
        by_piece.entry(piece(step)).or_insert_with(Sums::default).add(step, limits);
    }
    let only_bytes = all.bytes / (limits.read * 1e9) * 1e3;
    println!(
        "    天花板 {:.2} 毫秒({:.0} token/秒);只算搬运 {only_bytes:.2},{:.3e} 次乘法",
        all.floor_ms,
        tokens as f64 / all.floor_ms * 1e3,
        all.multiplications
    );
    let row = |(name, sums): (&&str, &Sums)| {
        println!(
            "      {name:<20} {:>5} 条 {:>9.3} 毫秒 {:>7.2} GB {:>10.3e} 次乘法",
            sums.commands,
            sums.floor_ms,
            sums.bytes / 1e9,
            sums.multiplications
        );
        format!("{{\"name\":{name:?},{}}}", sums.json())
    };
    let phases: Vec<String> = ["forward", "loss", "backward", "update"]
        .iter()
        .filter_map(|p| by_phase.get_key_value(p))
        .map(row)
        .collect();
    let pieces: Vec<String> = PIECES.iter().filter_map(|(p, _)| by_piece.get_key_value(p)).map(row).collect();

    // Results written on the way forward and read on the way back: what checkpointing would not keep.
    let sheet = &recording.sheet;
    let positions: Vec<usize> = (0..sheet.uses.len()).collect();
    let all_lives = lives(&sheet.uses, &positions, &sheet.bytes);
    // Of the first piece of text, if the gradients of several are gathered.
    let first_loss = list.iter().position(|(_, phase)| *phase == "loss").unwrap();
    let first_back = list.iter().position(|(_, phase)| *phase == "backward").unwrap();
    let kept: usize = (0..all_lives.len())
        .filter(|&n| sheet.inner[n] && all_lives[n].first < first_loss && all_lives[n].last >= first_back)
        .map(|n| sheet.bytes[n])
        .sum();
    format!(
        "\"ceiling_ms\":{:.4},\"ceiling_tokens_per_second\":{:.1},\"moving_alone_ms\":{only_bytes:.4},{},\n  \"kept_from_forward_for_backward_bytes\":{kept},\n  \"phases\":[{}],\n  \"pieces\":[{}]",
        all.floor_ms,
        tokens as f64 / all.floor_ms * 1e3,
        all.json(),
        phases.join(","),
        pieces.join(",")
    )
}

/// The rungs that change the step itself; more tokens in a step come after.
pub fn rungs() -> [(&'static str, Option<Recipe>); 5] {
    [
        ("as in episode 12", None),
        ("joined update, FP32", Some(Recipe::FP32)),
        ("products in BF16", Some(Recipe::BF16)),
        ("averages in BF16 too", Some(Recipe { narrow_moments: true, ..Recipe::BF16 })),
        ("products in FP16, loss x 1024", Some(Recipe::fp16(1024.0))),
    ]
}

pub fn text(folder: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    Ok(words.encode(&std::fs::read_to_string("data/train.txt")?.chars().take(8000).collect::<String>()))
}

/// A recorded step of a rung: its recording, the bytes it adds to the GPU, and the bytes of the weights and what the
/// optimizer keeps.
fn one(
    gpu: &Gpu,
    model: &Model,
    recipe: Option<Recipe>,
    pieces: &[&[u32]],
    batch: usize,
    limits: Limits,
) -> String {
    gpu.line.set(Line::Planned);
    gpu.wait();
    gpu.tidy();
    let tokens: usize = pieces.iter().map(|piece| piece.len() - batch).sum();
    let input = |piece: &[u32]| {
        let chars = piece.len() / batch - 1;
        let rows = |shift: usize| {
            (0..batch).flat_map(|b| piece[b * (chars + 1) + shift..][..chars].to_vec()).collect::<Vec<u32>>()
        };
        [gpu.ids(&rows(0)), gpu.ids(&rows(1))]
    };
    let given: Vec<[nano_tensa::gpu::Tensor; 2]> = pieces.iter().map(|piece| input(piece)).collect();
    // Counted, not read from the device: the device takes a while to give freed memory back.
    let told = |recording: &Recording, kept: usize| {
        let commands = recording.steps.len();
        let barriers = recording.steps.iter().filter(|step| step.waits).count();
        let all = kept + recording.bytes;
        println!(
            "    {commands} 条命令,{barriers} 道屏障;优化器 {:.2} GB,中间结果 {:.2} GB,合起来 {:.2} GB",
            kept as f64 / 1e9,
            recording.bytes as f64 / 1e9,
            all as f64 / 1e9
        );
        format!(
            "\"commands\":{commands},\"barriers\":{barriers},\"optimizer_bytes\":{kept},\"results_in_between_bytes\":{},\"both_bytes\":{all},\n  {}",
            recording.bytes,
            ceiling(recording, limits, tokens)
        )
    };
    match recipe {
        None => {
            assert_eq!(pieces.len(), 1);
            let mut learner = Learner::new(gpu, model);
            drop(learner.step(&given[0][0], &given[0][1], batch, 0.0, tokens));
            gpu.wait();
            // AdamW keeps two averages in FP32 for every weight.
            let kept = 2 * model.weights.iter().map(|w| w.bytes()).sum::<usize>();
            told(learner.recording().unwrap(), kept)
        }
        Some(recipe) => {
            let mut trainer = Trainer::new(gpu, model, recipe);
            drop(trainer.step(&given, batch, 0.0, tokens));
            gpu.wait();
            told(trainer.recording().unwrap(), trainer.optimizer.bytes())
        }
    }
}

/// Returns what goes into film/peak-count.json. The rate is 0: the weights stay as they are.
pub fn count(folder: &str) -> Result<String, Box<dyn Error>> {
    let limits = Limits::load()?;
    println!(
        "  上限:读 {} GB/s,着色器 {} GFLOPS,矩阵单元 FP32 {} / 16 位 {} GFLOPS",
        limits.read, limits.shader, limits.units, limits.units_16
    );
    let text = text(folder)?;
    let gpu = Gpu::new();
    let model = Model::open(&gpu, folder)?;
    let weight_bytes: usize = model.weights.iter().map(|w| w.bytes()).sum();
    let mut rows = vec![];
    for tokens in [128, 1024] {
        for (name, recipe) in rungs() {
            println!("  {tokens} 个 token,{name}");
            let told = one(&gpu, &model, recipe, &[&text[..=tokens]], 1, limits);
            rows.push(format!("{{\"tokens\":{tokens},\"rung\":{name:?},{told}}}"));
        }
    }
    // More tokens in a step: in one batch of texts, or in pieces whose gradients are gathered.
    let mut more = vec![];
    let piece = 512;
    let two = [&text[..=piece], &text[piece + 1..2 * piece + 2]].concat();
    for (name, pieces, batch) in [
        ("one text of 512", vec![&text[..=piece]], 1),
        ("two texts of 512 in one batch", vec![&two[..]], 2),
        ("two texts of 512, gathered", vec![&text[..=piece], &text[piece + 1..2 * piece + 2]], 1),
    ] {
        println!("  {name}");
        let told = one(&gpu, &model, Some(Recipe::BF16), &pieces, batch, limits);
        more.push(format!("{{\"step\":{name:?},{told}}}"));
    }
    let limits = format!(
        "\"limits\":{{\"read_gigabytes_per_second\":{},\"shader_gflops\":{},\"matrix_units_fp32_gflops\":{},\"matrix_units_16_bit_gflops\":{},\"from\":\"film/count.json and film/limits.json, best median of each kind\"}}",
        limits.read, limits.shader, limits.units, limits.units_16
    );
    let pieces: Vec<String> = PIECES.iter().map(|(name, title)| format!("[{name:?},{title:?}]")).collect();
    Ok(format!(
        "{limits},\n\"weight_bytes\":{weight_bytes},\n\"pieces\":[{}],\n\"rungs\":[\n{}\n],\n\"more_tokens\":[\n{}\n]",
        pieces.join(","),
        rows.join(",\n"),
        more.join(",\n")
    ))
}
