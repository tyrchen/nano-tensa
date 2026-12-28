//! The shape of a model, where to find it, and the Transformer built from it on paper.

use crate::paper::{Numbers, Paper, Value};
use nano_tensa::model::{CONFIG, Config, Habits, Parts};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

#[derive(Clone)]
pub struct Shape {
    pub name: String,
    pub vocab: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    /// Fewer than `heads` when several queries share one key.
    pub key_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub numbers: Numbers,
    /// The same table reads characters in and scores them at the end.
    pub tied: bool,
    /// It also hears or sees, and only its text part is counted.
    pub more_than_text: bool,
    pub family: Family,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Family {
    /// This repository: a table of places, ReLU, no other weights than matrices.
    Tiny { context: usize },
    /// Gated feed-forward, rotary places, weighted norms; biases on query, key and value.
    Qwen2,
    /// The same without biases, but with a norm on query and key.
    Qwen3,
}

/// One piece of work: read `batch` texts of `chars` new characters after `past` old ones.
#[derive(Clone, Copy)]
pub struct Work {
    pub batch: usize,
    pub chars: usize,
    pub past: usize,
    pub train: bool,
}

pub fn tiny() -> Shape {
    let c = CONFIG;
    Shape {
        name: "nano-tensa".into(),
        vocab: c.vocab,
        dim: c.dim,
        layers: c.layers,
        heads: c.heads,
        key_heads: c.heads,
        head_dim: c.dim / c.heads,
        hidden: 4 * c.dim,
        numbers: Numbers::Fp32,
        tied: true,
        more_than_text: false,
        family: Family::Tiny { context: c.context },
    }
}

/// The text after `"key":`, up to the next comma or bracket.
fn field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let (_, rest) = json.split_once(&format!("\"{key}\":"))?;
    Some(rest.split([',', '}', '\n']).next()?.trim().trim_matches('"'))
}

/// Read a Hugging Face config.json. Refuse what this program does not know how to count.
pub fn load(path: &str) -> Result<Shape, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    // Models that also hear or see keep the part we want under text_config.
    let json = text.split_once("\"text_config\"").map_or(text.as_str(), |(_, rest)| rest);
    let number = |key| field(json, key).and_then(|x| x.parse::<usize>().ok());
    let need = |key| number(key).ok_or(format!("no {key}"));
    let family = match field(json, "model_type") {
        Some("qwen2") => Family::Qwen2,
        Some("qwen3") => Family::Qwen3,
        other => return Err(format!("unknown layers: {}", other.unwrap_or("no model_type"))),
    };
    if !text.contains("dtype\": \"bfloat16\"") {
        return Err("numbers that are not bfloat16".into());
    }
    // MLX writes its settings for 4 bits into the same file.
    let squeezed = text.split_once("\"quantization\"").map(|(_, rest)| rest);
    let numbers = match squeezed.map(|rest| (field(rest, "group_size"), field(rest, "bits"))) {
        None => Numbers::Bf16,
        Some((Some("64"), Some("4"))) => Numbers::FourBit,
        Some(other) => return Err(format!("squeezed in another way: {other:?}")),
    };
    let (dim, heads) = (need("hidden_size")?, need("num_attention_heads")?);
    let folder = path.split('/').find_map(|part| part.strip_prefix("models--"));
    Ok(Shape {
        name: folder.unwrap_or(path).replace("--", "/"),
        vocab: need("vocab_size")?,
        dim,
        layers: need("num_hidden_layers")?,
        heads,
        key_heads: need("num_key_value_heads")?,
        head_dim: number("head_dim").unwrap_or(dim / heads),
        hidden: need("intermediate_size")?,
        numbers,
        tied: field(json, "tie_word_embeddings") == Some("true"),
        more_than_text: json.len() < text.len(),
        family,
    })
}

/// How many bytes of text-model weights lie beside config.json? Only the list at the start of
/// each file is read, not the weights.
pub fn bytes_on_disk(config: &str, tied: bool) -> std::io::Result<usize> {
    let mut total = 0;
    for entry in fs::read_dir(Path::new(config).parent().unwrap())? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "safetensors") {
            continue;
        }
        let (mut file, mut size) = (File::open(path)?, [0; 8]);
        file.read_exact(&mut size)?;
        let mut list = vec![0; u64::from_le_bytes(size) as usize];
        file.read_exact(&mut list)?;
        for tensor in String::from_utf8_lossy(&list).split("},") {
            // "name":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]
            let name = tensor.split('"').nth(1).unwrap_or("");
            let Some((_, offsets)) = tensor.split_once("\"data_offsets\":[") else { continue };
            // A tied model may still store its table a second time, as lm_head.
            if name.contains("model.") || (name.contains("lm_head") && !tied) {
                let ends: Vec<usize> =
                    offsets.split([',', ']']).filter_map(|n| n.trim().parse().ok()).collect();
                total += ends[1] - ends[0];
            }
        }
    }
    Ok(total)
}

impl Shape {
    /// Whether src/model.rs can load it: a small Qwen3 in BF16, and nothing but text.
    pub fn engine_runs_it(&self) -> bool {
        self.family == Family::Qwen3 && self.tied && self.numbers == Numbers::Bf16 && !self.more_than_text
    }

    /// The same model for the engine, if it has the parts. Only its sizes count here, so the context and
    /// the slowest rotation do not matter.
    pub fn engine_config(&self) -> Option<Config> {
        let Shape { vocab, dim, layers, heads, key_heads, head_dim, hidden, .. } = *self;
        let parts = Parts::Open {
            key_heads,
            head_width: head_dim,
            wide: hidden,
            slowest: 1e6,
            habits: Habits::QWEN3,
        };
        match self.family {
            Family::Tiny { .. } => Some(CONFIG),
            Family::Qwen3 if self.tied => Some(Config { vocab, context: 4096, dim, heads, layers, parts }),
            _ => None,
        }
    }

    /// The Transformer of src/model.rs, command by command, with the parts of larger models.
    pub fn run(&self, work: Work) -> Paper {
        let Work { batch, chars, past, train } = work;
        let Shape { vocab, dim, layers, heads, key_heads, head_dim, hidden, .. } = *self;
        let (count, writing) = (batch * chars, !train);
        let is_tiny = matches!(self.family, Family::Tiny { .. });
        let mut paper = Paper::new(self.numbers);
        let p = &mut paper;

        let table = p.weight([1, vocab, dim]);
        let places = match self.family {
            Family::Tiny { context } => Some(p.weight([1, context, dim])),
            _ => None,
        };
        let ids = p.ids(count);
        let mut x = p.embed(table, ids);
        if let Some(places) = places {
            let ids = p.ids(count);
            let place = p.embed(places, ids);
            x = p.add(x, place);
        }
        let norm = |p: &mut Paper, x: Value| {
            let y = p.rmsnorm(x);
            if is_tiny {
                return y;
            }
            let weight = p.weight([1, 1, y.shape[2]]);
            p.multiply(y, weight)
        };

        // The matrices of a published model lie on their side: [out, in].
        let matrix = |p: &mut Paper, from: usize, to: usize| {
            p.weight(if is_tiny { [1, from, to] } else { [1, to, from] })
        };

        for _ in 0..layers {
            let h = norm(p, x);
            let mut parts = vec![];
            for (which, n) in [heads, key_heads, key_heads].into_iter().enumerate() {
                let weight = matrix(p, dim, n * head_dim);
                let mut y = p.matmul(h, weight, !is_tiny);
                if self.family == Family::Qwen2 {
                    y = p.shift_columns(y);
                }
                y = p.swap_axes(y, [batch * n, chars, head_dim]);
                if self.family == Family::Qwen3 && which < 2 {
                    y = norm(p, y);
                }
                if !is_tiny && which < 2 {
                    y = p.rope(y);
                }
                parts.push(y);
            }
            let [mut q, mut k, mut v] = parts[..] else { unreachable!() };
            if writing && past > 0 {
                k = p.stack_rows(past, k);
                v = p.stack_rows(past, v);
            }
            if key_heads < heads {
                // Heads that share their keys are read as one tall matrix.
                q = p.reshape(q, [batch * key_heads, heads / key_heads * chars, head_dim]);
            }
            let scores = p.matmul(q, k, true);
            let shares = p.softmax(scores, past, chars);
            let mut mixed = p.matmul(shares, v, false);
            if key_heads < heads {
                mixed = p.reshape(mixed, [batch * heads, chars, head_dim]);
            }
            let mixed = p.swap_axes(mixed, [1, count, heads * head_dim]);
            let output = matrix(p, heads * head_dim, dim);
            let mixed = p.matmul(mixed, output, !is_tiny);
            x = p.add(x, mixed);

            let h = norm(p, x);
            let wide = if is_tiny {
                let up = matrix(p, dim, hidden);
                let up = p.matmul(h, up, false);
                p.relu(up)
            } else {
                let gate = matrix(p, dim, hidden);
                let gate = p.matmul(h, gate, true);
                let gate = p.silu(gate);
                let up = matrix(p, dim, hidden);
                let up = p.matmul(h, up, true);
                p.multiply(up, gate)
            };
            let down = matrix(p, hidden, dim);
            let h = p.matmul(wide, down, !is_tiny);
            x = p.add(x, h);
        }
        let x = norm(p, x);
        let last = if self.tied { table } else { p.weight([1, vocab, dim]) };
        let scores = p.matmul(x, last, true);
        if train {
            let loss = p.cross_entropy(scores);
            p.phase = "backward";
            p.backward(loss);
            p.phase = "update";
            p.adamw();
        }
        paper
    }

    /// Bytes no rewrite can avoid, however well commands are merged: what has to outlive the
    /// step lies in memory. Everything else could, in theory, stay on the chip.
    pub fn floor_bytes(&self, work: Work, weights: usize) -> usize {
        if work.train {
            // Weights and two running averages, each read once and written once.
            return 6 * weights;
        }
        // A table that is only looked up gives one row per character, not all of itself.
        let mut looked_up = if self.tied { 0 } else { self.vocab };
        if let Family::Tiny { context } = self.family {
            looked_up += context;
        }
        let rows = if looked_up > 0 { work.chars } else { 0 };
        let weights = weights - (looked_up - rows) * self.numbers.row(self.dim);
        let cache = 2 * self.layers * self.key_heads * self.head_dim * (work.past + work.chars);
        weights + cache * self.numbers.width()
    }
}
