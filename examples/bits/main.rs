//! What is lost when a weight becomes one of 16 numbers? Round the weights of a real model in many ways, put them
//! back into the engine as FP32, and ask the model.
//!
//!   cargo run --release --example bits -- <model folder> <answers folder>            writes film/bits.json
//!   cargo run --release --example bits -- <model folder> <answers folder> shapes     only these blocks
//!
//! The answers folder is the one examples/open/reference.py made. The loss is measured on data/news_zh.txt and
//! data/news_en.txt, which are younger than the model. No clock is involved: other programs may use the GPU.
//! What is finished lies in out/bits/, and starting again goes on from there. After a change here, delete it.
//!
//! Only the block `engine` uses the 4-bit kernels, and checks them against the same rounding in FP32.

mod round;

use nano_tensa::attention::Attention;
use nano_tensa::data::Rng;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::json::Json;
use nano_tensa::model::{Config, Model};
use nano_tensa::replay::Line;
use nano_tensa::tape::Tape;
use nano_tensa::weights::Weights;
use nano_tensa::words::Words;
use nano_tensa::write::{pick, write};
use round::{Fit, Share, Way, lost};
use std::error::Error;
use std::fs;

/// Tokens the model reads at once.
const PIECE: usize = 512;
/// What the engine uses; see src/four.rs.
const OURS: Way = Way { bits: 4, share: Share::Group(32), fit: Fit::Search };

/// How to treat a weight, by its name and shape. None: leave it as it is.
type Plan<'a> = &'a dyn Fn(&str, [usize; 3]) -> Option<Way>;

struct Lab {
    folder: String,
    gpu: Gpu,
    words: Words,
    config: Config,
    file: Weights,
    texts: [(&'static str, Vec<u32>); 2],
    cases: Json,
}

/// The parts of a layer, by the name in the file.
fn part(name: &str) -> &str {
    let part = name.trim_end_matches(".weight").rsplit('.').next().unwrap();
    if name.contains("norm") { "norm" } else { part }
}

fn is_matrix(shape: [usize; 3]) -> bool {
    shape[1] > 1
}

fn best(scores: &[f32]) -> u32 {
    pick(scores, 0.0, &mut Rng(0))
}

impl Lab {
    fn open(folder: &str, answers: &str) -> Result<Lab, Box<dyn Error>> {
        let words = Words::open(&format!("{folder}/tokenizer.json"))?;
        let text = |name: &str| -> Result<Vec<u32>, Box<dyn Error>> {
            Ok(words.encode(&fs::read_to_string(format!("data/news_{name}.txt"))?))
        };
        let texts = [("zh", text("zh")?), ("en", text("en")?)];
        // Attention and the small steps as they were in episode 9.
        let gpu = Gpu::new();
        gpu.fuse.set(Fuse::Off);
        gpu.line.set(Line::Stops);
        gpu.attention.set(Attention::Table);
        Ok(Lab {
            folder: folder.into(),
            gpu,
            texts,
            config: Config::open(&format!("{folder}/config.json"))?,
            file: Weights::open(&format!("{folder}/model.safetensors"))?,
            cases: Json::parse(&fs::read_to_string(format!("{answers}/cases.json"))?)?,
            words,
        })
    }

    /// The model with rounded weights, the bytes its weights would take, and what was lost in the matrices.
    fn model(&self, plan: Plan) -> Result<(Model, f64, f64), Box<dyn Error>> {
        self.gpu.tidy();
        let (mut weights, mut bytes, mut error) = (vec![], 0.0, [0.0; 2]);
        for (name, shape) in self.config.layout() {
            let mut numbers = self.file.read(&name)?;
            // What is left alone stays BF16, as in the file.
            let mut bits = 16.0;
            if let Some(way) = plan(&name, shape) {
                let back = way.there_and_back(&numbers, shape[2]);
                let [off, all] = lost(&numbers, &back);
                error = [error[0] + off, error[1] + all];
                bits = way.real_bits(shape[1], shape[2]);
                numbers = back;
            }
            bytes += numbers.len() as f64 * bits / 8.0;
            weights.push(self.gpu.tensor(&numbers, shape));
        }
        Ok((Model { config: self.config, weights }, bytes, (error[0] / error[1].max(1e-300)).sqrt()))
    }

    fn scores(&self, model: &Model, ids: &[u32]) -> Tensor {
        let mut tape = Tape::new(&self.gpu);
        let scores = model.forward(&mut tape, &self.gpu.ids(ids), 1, None);
        tape.value(scores)
    }

    /// The mean loss of a token.
    fn loss(&self, model: &Model, text: &[u32]) -> f64 {
        let (mut sum, mut count) = (0.0, 0);
        for piece in text.chunks(PIECE + 1).filter(|piece| piece.len() > 1) {
            let mut tape = Tape::new(&self.gpu);
            let (inputs, targets) = (&piece[..piece.len() - 1], &piece[1..]);
            let scores = model.forward(&mut tape, &self.gpu.ids(inputs), 1, None);
            let loss = tape.cross_entropy(scores, &self.gpu.ids(targets));
            let losses = self.gpu.read(&tape.value(loss));
            assert!(losses.iter().all(|x| x.is_finite()) && losses.len() == targets.len());
            sum += losses.iter().map(|&x| x as f64).sum::<f64>();
            count += losses.len();
        }
        sum / count as f64
    }

    /// The FP32 model wrote an answer to each of the seven inputs. With the same words before it, how often does this
    /// model choose the same next token? And if it goes on from its own words, how far does it write the same?
    fn answers(&self, model: &Model, aloud: bool) -> String {
        let ends = [self.words.mark("<|im_end|>"), self.words.mark("<|endoftext|>")];
        let vocab = self.config.vocab;
        let (mut same, mut count, mut rows) = (0, 0, vec![]);
        for case in self.cases.list() {
            let ids = |field: &str| -> Vec<u32> {
                case[field].list().iter().filter_map(Json::number).map(|n| n as u32).collect()
            };
            let (question, answer) = (ids("ids"), ids("greedy"));
            let all = [&question[..], &answer[..answer.len() - 1]].concat();
            let scores = self.gpu.read(&self.scores(model, &all));
            let agree = scores[(question.len() - 1) * vocab..]
                .chunks(vocab)
                .zip(&answer)
                .filter(|(scores, next)| best(scores) == **next)
                .count();
            (same, count) = (same + agree, count + answer.len());
            if aloud {
                let mut done = false;
                let ours = write(&self.gpu, model, &question, answer.len(), |scores| {
                    let next = best(scores);
                    let stop = std::mem::replace(&mut done, ends.contains(&next));
                    (!stop).then_some(next)
                });
                let alike = ours.iter().zip(&answer).take_while(|(a, b)| a == b).count();
                rows.push(format!(
                    "{{\"name\":{:?},\"tokens\":{},\"same_choice\":{agree},\"same_from_the_start\":{alike},\"text\":{}}}",
                    case["name"].text().unwrap(),
                    answer.len(),
                    quoted(&String::from_utf8_lossy(&self.words.decode(&ours)))
                ));
            }
        }
        let rows = if aloud { format!(",\n\"answers\":[\n{}]", rows.join(",\n")) } else { String::new() };
        format!("\"same_choices\":{same},\"choices\":{count}{rows}")
    }

    /// Everything about one plan, as a line of JSON. Kept on disk.
    fn ask(&self, block: &str, name: &str, aloud: bool, plan: Plan) -> Result<String, Box<dyn Error>> {
        let path = format!("out/bits/{block}.{name}.json");
        if let Ok(old) = fs::read_to_string(&path) {
            return Ok(old);
        }
        let (model, bytes, error) = self.model(plan)?;
        let [zh, en] = [0, 1].map(|i| self.loss(&model, &self.texts[i].1));
        let answers = self.answers(&model, aloud);
        let row = format!(
            "{{\"name\":{name:?},\"weight_bytes\":{bytes:.0},\"bits_per_weight\":{:.3},\"lost\":{error:.4},\"loss_zh\":{zh:.4},\"loss_en\":{en:.4},{answers}}}",
            bytes * 8.0 / self.config.parameters() as f64
        );
        println!("{block:<8} {}", row.split(",\n").next().unwrap());
        fs::write(path, &row)?;
        Ok(row)
    }
}

fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            '\n' => out.push_str("\\n"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out + "\""
}

fn way(bits: u32, share: Share, fit: Fit) -> Way {
    Way { bits, share, fit }
}

/// The same rounding for every matrix, the table too.
fn everywhere(way: Way) -> impl Fn(&str, [usize; 3]) -> Option<Way> {
    move |_, shape| is_matrix(shape).then_some(way)
}

/// Who shares a scale, and how is it chosen?
fn shapes(lab: &Lab) -> Result<String, Box<dyn Error>> {
    use {Fit::*, Share::*};
    let mut rows = vec![lab.ask("shapes", "bf16", true, &|_, _| None)?];
    for share in [Matrix, Row, Group(128), Group(64), Group(32)] {
        for fit in [Even, Signed, Search, Offset] {
            // A whole matrix is one group: no need to try four ways.
            if share == Matrix && fit != Even && fit != Offset {
                continue;
            }
            let way = way(4, share, fit);
            rows.push(lab.ask("shapes", &way.name(), share == Matrix || way == OURS, &everywhere(way))?);
        }
    }
    Ok(rows.join(",\n"))
}

/// More bits, and fewer.
fn widths(lab: &Lab) -> Result<String, Box<dyn Error>> {
    use {Fit::*, Share::*};
    let mut rows = vec![];
    for way in [way(8, Matrix, Even), way(8, Row, Even), way(8, Group(32), Search)] {
        rows.push(lab.ask("widths", &way.name(), true, &everywhere(way))?);
    }
    for bits in [6, 5, 4, 3, 2] {
        let way = way(bits, Group(32), Search);
        rows.push(lab.ask("widths", &way.name(), true, &everywhere(way))?);
    }
    Ok(rows.join(",\n"))
}

/// What must stay finer? Round only one part of the model, or all but one.
fn parts(lab: &Lab) -> Result<String, Box<dyn Error>> {
    let mut rows = vec![];
    let names = ["embed_tokens", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
    for wanted in names {
        let only = |name: &str, shape| (is_matrix(shape) && part(name) == wanted).then_some(OURS);
        rows.push(lab.ask("parts", &format!("only_{wanted}"), false, &only)?);
    }
    for wanted in names {
        let but = |name: &str, shape| (is_matrix(shape) && part(name) != wanted).then_some(OURS);
        rows.push(lab.ask("parts", &format!("all_but_{wanted}"), false, &but)?);
    }
    let finer = Way { bits: 8, ..OURS };
    let table = |name: &str, shape| {
        is_matrix(shape).then_some(if part(name) == "embed_tokens" { finer } else { OURS })
    };
    rows.push(lab.ask("parts", "table_in_8_bits", true, &table)?);
    // The norms are single rows. In groups like a matrix, or one scale for a whole row.
    let norms = |_: &str, _| Some(OURS);
    rows.push(lab.ask("parts", "norms_too", false, &norms)?);
    let row = Way { share: Share::Row, fit: Fit::Even, ..OURS };
    let norms = |_: &str, shape| Some(if is_matrix(shape) { OURS } else { row });
    rows.push(lab.ask("parts", "norms_too_one_scale", true, &norms)?);
    let norms = |_: &str, shape| (!is_matrix(shape)).then_some(row);
    rows.push(lab.ask("parts", "only_norms_one_scale", false, &norms)?);
    Ok(rows.join(",\n"))
}

/// Round one layer only: does it matter where the error enters?
fn layers(lab: &Lab) -> Result<String, Box<dyn Error>> {
    let mut rows = vec![];
    for layer in 0..lab.config.layers {
        let start = format!("model.layers.{layer}.");
        let only = |name: &str, shape| (is_matrix(shape) && name.starts_with(&start)).then_some(OURS);
        rows.push(lab.ask("layers", &format!("only_layer_{layer}"), false, &only)?);
    }
    Ok(rows.join(",\n"))
}

/// No model runs here, only the weights are looked at: how large is the largest one, and what is lost?
fn weights(lab: &Lab) -> Result<String, Box<dyn Error>> {
    use {Fit::*, Share::*};
    let ways = [Matrix, Row, Group(128), Group(64), Group(32)].map(|share| way(4, share, Even));
    let more = [way(4, Group(64), Offset), way(4, Group(64), Search), OURS];
    let ways: Vec<Way> = ways.into_iter().chain(more).collect();
    let mut rows = vec![];
    for (name, shape) in lab.config.layout().into_iter().filter(|(_, shape)| is_matrix(*shape)) {
        let x = lab.file.read(&name)?;
        let typical = (x.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / x.len() as f64).sqrt();
        let largest = x.iter().fold(0.0f32, |most, x| most.max(x.abs()));
        let errors: Vec<String> = ways
            .iter()
            .map(|way| {
                let [off, all] = lost(&x, &way.there_and_back(&x, shape[2]));
                format!("{:?}:{:.4}", way.name(), (off / all).sqrt())
            })
            .collect();
        rows.push(format!(
            "{{\"name\":{name:?},\"shape\":[{},{}],\"typical\":{typical:.5},\"largest\":{largest:.4},\"largest_over_typical\":{:.1},\"lost\":{{{}}}}}",
            shape[1], shape[2], largest as f64 / typical, errors.join(",")
        ));
    }
    Ok(rows.join(",\n"))
}

/// For the film: how many weights of a matrix get which step, and one real group, number by number.
fn picture(lab: &Lab) -> Result<String, Box<dyn Error>> {
    use {Fit::*, Share::*};
    let mut rows = vec![];
    for name in ["model.layers.13.mlp.gate_proj.weight", "model.layers.2.mlp.down_proj.weight"] {
        let x = lab.file.read(name)?;
        let cols = lab.file.shape(name)[1];
        let mut used = vec![];
        for way in [way(4, Matrix, Even), way(4, Group(32), Even), OURS] {
            let size = if way.share == Matrix { x.len() } else { 32 };
            let mut count = [0usize; 16];
            for group in x.chunks(size) {
                way.steps(group).2.iter().for_each(|step| count[(step + 8) as usize] += 1);
            }
            used.push(format!("{:?}:{count:?}", way.name()));
        }
        // The group with the largest weight, and the first one of the matrix.
        let at = (0..x.len()).max_by(|&a, &b| x[a].abs().total_cmp(&x[b].abs())).unwrap();
        let group = |from: usize| {
            let x = &x[from..from + 32];
            let line = |way: Way| {
                let (scale, offset, steps) = way.steps(x);
                let [off, all] = lost(x, &way.there_and_back(x, 32));
                format!(
                    "{{\"scale\":{scale:?},\"offset\":{offset:?},\"lost\":{:.4},\"steps\":{steps:?}}}",
                    (off / all).sqrt()
                )
            };
            let fits: Vec<String> = [Even, Signed, Search, Offset]
                .map(|fit| {
                    format!("\"{}\":{}", format!("{fit:?}").to_lowercase(), line(way(4, Group(32), fit)))
                })
                .to_vec();
            format!(
                "{{\"row\":{},\"from_column\":{},\"weights\":{x:?},\n{}}}",
                from / cols,
                from % cols,
                fits.join(",\n")
            )
        };
        rows.push(format!(
            "{{\"name\":{name:?},\"weights_on_each_step_from_minus_8\":{{{}}},\n\"group_with_the_largest\":{},\n\"first_group\":{}}}",
            used.join(","),
            group(at / 32 * 32),
            group(0)
        ));
    }
    Ok(rows.join(",\n"))
}

/// The engine with real 4-bit weights and the kernels that open them. The scores must be those of the rounded FP32
/// weights, up to the last digits.
fn engine(lab: &Lab) -> Result<String, Box<dyn Error>> {
    let folder = "out/bits/four";
    if !fs::exists(format!("{folder}/tokenizer.json"))? {
        nano_tensa::four::convert(&lab.folder, folder)?;
    }
    lab.gpu.tidy();
    let before = lab.gpu.memory();
    let model = Model::open(&lab.gpu, folder)?;
    assert!(model.four());
    let bytes: usize = model.weights.iter().map(Tensor::bytes).sum();
    println!("engine   {} bytes of weights, {} more on the GPU", bytes, lab.gpu.memory() - before);
    let [zh, en] = [0, 1].map(|i| lab.loss(&model, &lab.texts[i].1));
    let answers = lab.answers(&model, true);
    let texts = [&lab.texts[0].1[..300], &lab.texts[0].1[..1]];
    let real = texts.map(|ids| lab.gpu.read(&lab.scores(&model, ids))).to_vec();
    drop(model);
    let (rounded, _, _) = lab.model(&everywhere(OURS))?;
    let (mut furthest, mut largest) = (0.0f32, 0.0f32);
    for (ids, real) in texts.iter().zip(&real) {
        for (a, b) in lab.gpu.read(&lab.scores(&rounded, ids)).iter().zip(real) {
            assert!(a.is_finite() && b.is_finite());
            (furthest, largest) = (furthest.max((a - b).abs()), largest.max(a.abs()));
        }
    }
    println!(
        "engine   loss {zh:.4} {en:.4}, scores differ by {furthest:.1e} at most, the largest is {largest:.1}"
    );
    assert!(furthest < 1e-3 * largest, "the kernels do not open what was rounded");
    Ok(format!(
        "{{\"weight_bytes\":{bytes},\"loss_zh\":{zh:.4},\"loss_en\":{en:.4},\"furthest_score\":{furthest:e},\"largest_score\":{largest:.3},{answers}}}"
    ))
}

/// Memory on the GPU, with FP32 and with 4 bits: the weights alone, after a question of 24 tokens has been read at
/// once, and after one more token. Many rows open a matrix into FP32 for a moment, and the table is the largest.
fn memory(lab: &Lab) -> Result<String, Box<dyn Error>> {
    let mut rows = vec![];
    for (name, folder) in [("FP32", lab.folder.as_str()), ("4 bits", "out/bits/four")] {
        lab.gpu.tidy();
        let empty = lab.gpu.memory();
        let model = Model::open(&lab.gpu, folder)?;
        lab.gpu.tidy();
        let weights = lab.gpu.memory() - empty;
        let mut cache = vec![None; model.config.layers];
        let mut reach = |ids: &[u32]| {
            let mut tape = Tape::new(&lab.gpu);
            model.forward(&mut tape, &lab.gpu.ids(ids), 1, Some(&mut cache));
            lab.gpu.wait();
            let most = lab.gpu.memory() - empty;
            drop(tape);
            lab.gpu.tidy();
            most
        };
        let text = &lab.texts[0].1;
        let (question, token) = (reach(&text[..24]), reach(&text[24..25]));
        println!(
            "memory   {name}: weights {weights}, reading 24 tokens {question}, writing one {token} bytes"
        );
        rows.push(format!(
            "{{\"weights_in\":{name:?},\"weights\":{weights},\"reading_24_tokens\":{question},\"writing_one\":{token}}}"
        ));
    }
    Ok(rows.join(",\n"))
}

type Block = fn(&Lab) -> Result<String, Box<dyn Error>>;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [folder, answers, wanted @ ..] = &args[..] else {
        return Err("which model, and which answers?".into());
    };
    fs::create_dir_all("out/bits")?;
    let lab = Lab::open(folder, answers)?;
    let [zh, en] = [0, 1].map(|i| lab.texts[i].1.len());
    println!("{zh} tokens of Chinese, {en} of English");
    let blocks: [(&str, Block); 8] = [
        ("memory", memory),
        ("engine", engine),
        ("picture", picture),
        ("weights", weights),
        ("shapes", shapes),
        ("widths", widths),
        ("parts", parts),
        ("layers", layers),
    ];
    let mut all = vec![];
    for (name, block) in blocks {
        if wanted.is_empty() || wanted.iter().any(|word| word == name) {
            fs::write(format!("out/bits/{name}.block"), block(&lab)?)?;
        }
        if let Ok(rows) = fs::read_to_string(format!("out/bits/{name}.block")) {
            all.push(format!("\"{name}\":[\n{rows}\n]"));
        }
    }
    if all.len() < blocks.len() {
        println!("some blocks are still missing: film/bits.json is not written");
        return Ok(());
    }
    let head = format!(
        "\"model\":\"Qwen/Qwen3-0.6B\",\"tokens_zh\":{zh},\"tokens_en\":{en},\"tokens_at_once\":{PIECE},\"ours\":{:?}",
        OURS.name()
    );
    fs::write("film/bits.json", format!("{{{head},\n{}\n}}\n", all.join(",\n")))?;
    println!("-> film/bits.json");
    Ok(())
}
