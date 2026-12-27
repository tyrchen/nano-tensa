//! The Transformer: characters in, a score for every possible next character out.

use crate::data::Rng;
use crate::gpu::{Gpu, Tensor};
use crate::tape::{Tape, Var};
use std::{fs, io};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub vocab: usize,
    pub context: usize,
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
}

/// 64 characters are enough for eight lines of seven, with their punctuation.
pub const CONFIG: Config = Config { vocab: 4096, context: 64, dim: 256, heads: 4, layers: 4 };

pub struct Model {
    pub config: Config,
    /// characters, places, then for each layer: query, key, value, output, up, down
    pub weights: Vec<Tensor>,
}

/// What each layer remembers of the text so far: its keys and values.
pub type Cache = Vec<Option<(Tensor, Tensor)>>;

impl Config {
    fn shapes(&self) -> Vec<[usize; 3]> {
        let Config { vocab, context, dim, .. } = *self;
        let layer = [
            [1, dim, dim],
            [1, dim, dim],
            [1, dim, dim],
            [1, dim, dim],
            [1, dim, 4 * dim],
            [1, 4 * dim, dim],
        ];
        let mut shapes = vec![[1, vocab, dim], [1, context, dim]];
        shapes.extend(layer.repeat(self.layers));
        shapes
    }

    pub fn parameters(&self) -> usize {
        self.shapes().iter().map(|shape| shape.iter().product::<usize>()).sum()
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
        Model { config, weights: config.shapes().into_iter().map(&mut random).collect() }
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
        let w: Vec<Var> = self.weights.iter().map(|weight| tape.input("weight", weight)).collect();
        let start = cache.iter().find_map(|c| c.first()?.as_ref()).map_or(0, |(keys, _)| keys.shape[1]);
        let chars = tokens.len() / batch;
        let places: Vec<u32> = (0..tokens.len()).map(|i| (start + i % chars) as u32).collect();
        let places = tape.gpu.ids(&places);

        // Every character becomes a row of numbers: what it is, plus where it stands.
        let what = tape.embed(w[0], tokens);
        let place = tape.embed(w[1], &places);
        let mut x = tape.add(what, place);

        for (layer, w) in w[2..].chunks(6).enumerate() {
            let [query, key, value, output, up, down] = *w else { unreachable!() };

            // Attention: each character asks a question, and the answers it finds in
            // earlier characters are mixed in proportion to how well they match.
            let h = tape.rmsnorm(x);
            let [q, mut k, mut v] = [query, key, value].map(|weight| {
                let all = tape.matmul(h, weight, false);
                tape.split_heads(all, batch, heads)
            });
            if let Some(cache) = &mut cache {
                // >>> 第 4 处:KV 缓存。把这一层以前的 key 和 value 接在新的前面,再把接好的存回 cache[layer]
                todo!("第 4 处:KV 缓存");
                // <<<
            }
            // >>> 第 1 处:注意力。问题和标签比对,变成比例,再按比例把答案混起来
            let mixed: Var = todo!("第 1 处:注意力");
            // <<<
            let mixed = tape.merge_heads(mixed, heads);
            let mixed = tape.matmul(mixed, output, false);
            // >>> 第 2 处:残差和前馈。加回 x,归一化,放大,relu,缩回来,再加回 x
            todo!("第 2 处:残差和前馈");
            // <<<
        }

        // Compare the result with every character in the table.
        let x = tape.rmsnorm(x);
        tape.matmul(x, w[0], true)
    }

    /// The file is five sizes, then every weight, all little-endian.
    pub fn save(&self, gpu: &Gpu, path: &str) -> io::Result<()> {
        let Config { vocab, context, dim, heads, layers } = self.config;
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
        let config = Config { vocab, context, dim, heads, layers };
        let mut weights = vec![];
        for shape in config.shapes() {
            let (data, tail) = rest.split_at_checked(shape.iter().product()).ok_or_else(bad)?;
            let data: Vec<f32> = data.iter().map(|&b| f32::from_le_bytes(b)).collect();
            weights.push(gpu.tensor(&data, shape));
            rest = tail;
        }
        if rest.is_empty() { Ok(Model { config, weights }) } else { Err(bad()) }
    }
}
