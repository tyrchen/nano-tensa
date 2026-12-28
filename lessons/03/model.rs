//! The Transformer: characters in, a score for every possible next character out.
//!
//! The small model and an open model share one `forward`. They differ in a few parts, and
//! `Parts` says which ones a model uses.

use crate::attention::{self, Way};
use crate::data::Rng;
use crate::four;
use crate::gpu::{Gpu, Tensor};
use crate::json::Json;
use crate::tape::{Tape, Var};
use crate::weights::Weights;
use std::error::Error;
use std::{fs, io};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub vocab: usize,
    pub context: usize,
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub parts: Parts,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Parts {
    /// A learned table of places, and relu.
    Small,
    /// Places by rotation, keys and values shared between heads, norms with weights, and a
    /// gate in the feed-forward step.
    Open {
        /// How many heads have keys and values of their own; the others share them.
        key_heads: usize,
        head_width: usize,
        /// The width of the feed-forward step.
        wide: usize,
        /// The slowest rotation takes about this many characters to turn by one radian.
        slowest: f64,
        habits: Habits,
    },
}

/// What open models of one family do in one way and those of another in another way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Habits {
    /// Do questions and keys have norms of their own?
    pub key_norms: bool,
    /// Which two numbers of a row are a point that is turned: neighbours, or two that are half a row apart?
    pub neighbours: bool,
    /// A norm adds this before it divides, so that it never divides by 0.
    pub floor: f32,
}

impl Habits {
    pub const QWEN3: Habits = Habits { key_norms: true, neighbours: false, floor: 1e-6 };
    pub const ERNIE: Habits = Habits { key_norms: false, neighbours: true, floor: 1e-5 };
}

/// 64 characters are enough for eight lines of seven, with their punctuation.
pub const CONFIG: Config =
    Config { vocab: 4096, context: 64, dim: 256, heads: 4, layers: 4, parts: Parts::Small };

pub struct Model {
    pub config: Config,
    /// In the order of `Config::layout`, which is also the order in which `forward` uses them.
    pub weights: Vec<Tensor>,
}

/// What each layer remembers of the text so far: its keys and values.
pub type Cache = Vec<Option<(Tensor, Tensor)>>;

impl Config {
    /// The name and shape of every weight.
    pub fn layout(&self) -> Vec<(String, [usize; 3])> {
        let Config { vocab, context, dim, heads, .. } = *self;
        let (first, layer, last) = match self.parts {
            Parts::Small => (
                vec![("characters", [1, vocab, dim]), ("places", [1, context, dim])],
                vec![
                    ("query", [1, dim, dim]),
                    ("key", [1, dim, dim]),
                    ("value", [1, dim, dim]),
                    ("output", [1, dim, dim]),
                    ("up", [1, dim, 4 * dim]),
                    ("down", [1, 4 * dim, dim]),
                ],
                vec![],
            ),
            // The names in the file. These matrices lie on their side: [out, in].
            Parts::Open { key_heads, head_width, wide, .. } => (
                vec![("model.embed_tokens.weight", [1, vocab, dim])],
                vec![
                    ("input_layernorm.weight", [1, 1, dim]),
                    ("self_attn.q_proj.weight", [1, heads * head_width, dim]),
                    ("self_attn.q_norm.weight", [1, 1, head_width]),
                    ("self_attn.k_proj.weight", [1, key_heads * head_width, dim]),
                    ("self_attn.k_norm.weight", [1, 1, head_width]),
                    ("self_attn.v_proj.weight", [1, key_heads * head_width, dim]),
                    ("self_attn.o_proj.weight", [1, dim, heads * head_width]),
                    ("post_attention_layernorm.weight", [1, 1, dim]),
                    ("mlp.gate_proj.weight", [1, wide, dim]),
                    ("mlp.up_proj.weight", [1, wide, dim]),
                    ("mlp.down_proj.weight", [1, dim, wide]),
                ],
                vec![("model.norm.weight", [1, 1, dim])],
            ),
        };
        let bare = matches!(self.parts, Parts::Open { habits, .. } if !habits.key_norms);
        let there = |(name, _): &&(&str, _)| !(bare && ["q_norm", "k_norm"].iter().any(|x| name.contains(x)));
        let layer: Vec<_> = layer.iter().filter(there).copied().collect();
        let layers = (0..self.layers).flat_map(|i| {
            layer.iter().map(move |(name, shape)| (format!("model.layers.{i}.{name}"), *shape))
        });
        let named = |(name, shape): (&str, _)| (name.to_string(), shape);
        first.into_iter().map(named).chain(layers).chain(last.into_iter().map(named)).collect()
    }

    pub fn parameters(&self) -> usize {
        self.layout().iter().map(|(_, shape)| shape.iter().product::<usize>()).sum()
    }

    /// Read the `config.json` of an open model.
    pub fn open(path: &str) -> Result<Config, Box<dyn Error>> {
        let json = Json::parse(&fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?;
        let number = |name: &str| json[name].number().ok_or(format!("{path}: no {name}"));
        let size = |name: &str| number(name).map(|n| n as usize);
        // A model with other habits would load and then talk nonsense: refuse it here.
        let yes = |name: &str| json[name] == Json::Bool(true);
        let habits = || -> Option<Habits> {
            let family = match json["model_type"].text() {
                Some("qwen3") => Habits::QWEN3,
                Some("ernie4_5") => Habits::ERNIE,
                _ => return None,
            };
            let strange = ["use_sliding_window", "use_bias", "attention_bias"].into_iter().any(yes);
            let usual = yes("tie_word_embeddings")
                && json["rope_scaling"] == Json::Null
                && json["hidden_act"].text() == Some("silu");
            let floor = number("rms_norm_eps").ok()? as f32;
            (usual && !strange).then_some(Habits { floor, ..family })
        };
        let Some(habits) = habits() else {
            return Err(format!("{path}: this engine reads only small Qwen3 and ERNIE 4.5 models").into());
        };
        Ok(Config {
            vocab: size("vocab_size")?,
            context: size("max_position_embeddings")?,
            dim: size("hidden_size")?,
            heads: size("num_attention_heads")?,
            layers: size("num_hidden_layers")?,
            parts: Parts::Open {
                key_heads: size("num_key_value_heads")?,
                head_width: size("head_dim")?,
                wide: size("intermediate_size")?,
                slowest: number("rope_theta")?,
                habits,
            },
        })
    }
}

impl Model {
    /// Weights start as small random numbers.
    pub fn new(gpu: &Gpu, config: Config, seed: u64) -> Model {
        let mut rng = Rng(seed);
        let mut random = |shape: [usize; 3]| {
            let data: Vec<f32> = (0..shape.iter().product()).map(|_| 0.02 * rng.normal()).collect();
            gpu.tensor(&data, shape)
        };
        Model { config, weights: config.layout().into_iter().map(|(_, shape)| random(shape)).collect() }
    }

    /// Load an open model from its folder, one weight at a time.
    pub fn open(gpu: &Gpu, folder: &str) -> Result<Model, Box<dyn Error>> {
        let config = Config::open(&format!("{folder}/config.json"))?;
        let file = Weights::open(&format!("{folder}/model.safetensors"))?;
        let mut weights = vec![];
        for (name, shape) in config.layout() {
            // A matrix in 4 bits, as four.rs writes it: the steps, and the scales under a second name.
            let scales = format!("{name}.scales");
            if file.has(&scales) {
                let data = [file.bytes(&name)?, file.bytes(&scales)?].concat();
                if data.len() != four::bytes(shape[1], shape[2]) {
                    return Err(format!("{name}: {shape:?} does not fit the data").into());
                }
                weights.push(gpu.four(&data, shape));
                continue;
            }
            // The file writes a row of numbers as [n], we write it as [1, 1, n].
            let found = file.shape(&name);
            if ![&shape[1..], &shape[2..]].contains(&&found[..]) || found.is_empty() {
                return Err(format!("{name}: expected {shape:?}, found {found:?}").into());
            }
            weights.push(gpu.tensor(&file.read(&name)?, shape));
        }
        Ok(Model { config, weights })
    }

    /// Are the matrices in 4 bits?
    pub fn four(&self) -> bool {
        self.weights.iter().any(|weight| weight.four)
    }

    /// Read `batch` texts of equal length and score the next character at every place.
    /// The weights become the first values on the tape, so weight i is Var i.
    ///
    /// With a cache, `tokens` are only the new characters; the cache holds the rest.
    pub fn forward(
        &self,
        tape: &mut Tape,
        tokens: &Tensor,
        batch: usize,
        mut cache: Option<&mut Cache>,
    ) -> Var {
        let Config { dim, heads, .. } = self.config;
        let (open, key_heads, head_width, habits) = match self.config.parts {
            Parts::Small => (false, heads, dim / heads, Habits::QWEN3),
            Parts::Open { key_heads, head_width, habits, .. } => (true, key_heads, head_width, habits),
        };
        tape.floor = habits.floor;
        for weight in &self.weights {
            tape.input("weight", weight);
        }
        // Every weight is used once, in the order of the layout; the first one twice.
        let mut weights = 0..self.weights.len();
        let mut next = || weights.next().expect("a weight for every step");
        let start = cache.iter().find_map(|c| c.first()?.as_ref()).map_or(0, |(keys, _)| keys.shape[1]);
        let chars = tokens.len() / batch;

        // Every character becomes a row of numbers: what it is, plus where it stands. An
        // open model adds the place later, by turning the questions and the keys.
        let table = next();
        let mut x;
        let mut turns = None;
        if let Parts::Open { slowest, .. } = self.config.parts {
            x = tape.embed(table, tokens);
            turns = Some(angles(tape.gpu, start, chars, head_width, slowest));
        } else {
            let places: Vec<u32> = (0..tokens.len()).map(|i| (start + i % chars) as u32).collect();
            let places = tape.gpu.ids(&places);
            let what = tape.embed(table, tokens);
            let place = tape.embed(next(), &places);
            x = tape.add(what, place);
        }

        for layer in 0..self.config.layers {
            // Attention: each character asks a question, and the answers it finds in
            // earlier characters are mixed in proportion to how well they match.
            let h = norm(tape, x, open.then(&mut next));
            let [mut q, mut k, mut v] =
                [(heads, true), (key_heads, true), (key_heads, false)].map(|(heads, asks)| {
                    let all = tape.matmul(h, next(), open);
                    let mut each = tape.split_heads(all, batch, heads);
                    if let (Some(turns), true) = (&turns, asks) {
                        if habits.key_norms {
                            each = norm(tape, each, Some(next()));
                        }
                        each = tape.turn(each, turns, habits.neighbours);
                    }
                    each
                });
            if let Some(cache) = &mut cache {
                // >>> 第 4 处:KV 缓存。把这一层以前的 key 和 value 接在新的前面,再把接好的存回 cache[layer]
                todo!("第 4 处:KV 缓存");
                // <<<
            }
            if key_heads < heads {
                // Heads that share keys lie next to each other: read them as one tall matrix.
                q = tape.reshape(q, [batch * key_heads, heads / key_heads * chars, head_width]);
            }
            let (how, units) = (tape.gpu.attention.get(), tape.gpu.no_units.is_none());
            let way = attention::choose(how, units, [chars, start + chars, head_width]);
            let mut mixed = if way == Way::Table {
                // >>> 第 1 处:注意力。问题和标签比对,变成比例,再按比例把答案混起来,这就是 mixed。else 里是第 10 集的,先不管
                todo!("第 1 处:注意力")
                // <<<
            } else {
                tape.attention(way, q, k, v, start, chars)
            };
            if key_heads < heads {
                mixed = tape.reshape(mixed, [batch * heads, chars, head_width]);
            }
            let mixed = tape.merge_heads(mixed, heads);
            let mixed = tape.matmul(mixed, next(), open);
            // >>> 第 2 处(上):残差。把 mixed 加回 x
            todo!("第 2 处:残差和前馈");
            // <<<

            // Feed-forward: each character thinks for itself.
            let h = norm(tape, x, open.then(&mut next));
            let h = if open {
                let gate = tape.matmul(h, next(), true);
                let gate = tape.silu(gate);
                let up = tape.matmul(h, next(), true);
                tape.multiply(up, gate)
            } else {
                // >>> 第 2 处(中):前馈。乘以 up 放大,再过一遍 relu。next() 交出的就是 up
                todo!("第 2 处:残差和前馈")
                // <<<
            };
            let h = tape.matmul(h, next(), open);
            // >>> 第 2 处(下):前馈的结果也加回 x
            todo!("第 2 处:残差和前馈");
            // <<<
        }

        // Compare the result with every character in the table.
        let x = norm(tape, x, open.then(&mut next));
        tape.matmul(x, table, true)
    }

    /// The file is five sizes, then every weight, all little-endian.
    pub fn save(&self, gpu: &Gpu, path: &str) -> io::Result<()> {
        let Config { vocab, context, dim, heads, layers, parts } = self.config;
        assert_eq!(parts, Parts::Small, "this file format is only for the small model");
        let mut bytes: Vec<u8> = vec![];
        for n in [vocab, context, dim, heads, layers] {
            bytes.extend((n as u32).to_le_bytes());
        }
        for weight in &self.weights {
            bytes.extend(gpu.read(weight).iter().flat_map(|x| x.to_le_bytes()));
        }
        fs::write(path, bytes)
    }

    pub fn load(gpu: &Gpu, path: &str) -> io::Result<Model> {
        let bytes = fs::read(path)?;
        let (words, _) = bytes.as_chunks::<4>();
        let bad = || io::Error::new(io::ErrorKind::InvalidData, "not a nano-tensa model");
        let (sizes, mut rest) = words.split_at_checked(5).ok_or_else(bad)?;
        let [vocab, context, dim, heads, layers] =
            [0, 1, 2, 3, 4].map(|i| u32::from_le_bytes(sizes[i]) as usize);
        let config = Config { vocab, context, dim, heads, layers, parts: Parts::Small };
        let mut weights = vec![];
        for (_, shape) in config.layout() {
            let (data, tail) = rest.split_at_checked(shape.iter().product()).ok_or_else(bad)?;
            let data: Vec<f32> = data.iter().map(|&b| f32::from_le_bytes(b)).collect();
            weights.push(gpu.tensor(&data, shape));
            rest = tail;
        }
        if rest.is_empty() { Ok(Model { config, weights }) } else { Err(bad()) }
    }
}

/// Bring every row to the same length; an open model then scales each column by a weight.
fn norm(tape: &mut Tape, x: Var, weight: Option<Var>) -> Var {
    let even = tape.rmsnorm(x);
    weight.map_or(even, |weight| tape.multiply(even, weight))
}

/// For every place in the text, the cosines and then the sines of `width / 2` angles. The
/// first angle grows by one radian per character, the last ones hardly move.
pub fn angles(gpu: &Gpu, start: usize, chars: usize, width: usize, slowest: f64) -> Tensor {
    let mut table = vec![];
    for place in start..start + chars {
        let angle = |j: usize| place as f64 / slowest.powf(2.0 * j as f64 / width as f64);
        table.extend((0..width / 2).map(|j| angle(j).cos() as f32));
        table.extend((0..width / 2).map(|j| angle(j).sin() as f32));
    }
    gpu.tensor(&table, [1, chars, width])
}
