//! What your checks have to judge: two ways to calculate and one way to read a text. Each comes sound,
//! or with a mistake planted on purpose. A check is not told which one it got.

use crate::graph::{Bug, Graph, Var as Place};
use crate::tensor;
use nano_tensa::data::Rng;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{Cache, Config, Model, Parts};
use nano_tensa::tape::{Tape, Var};

/// Rows of numbers. A row of scores belongs to one character of the text.
pub type Matrix = Vec<Vec<f64>>;

/// Characters are numbers below this.
pub const VOCAB: usize = 96;
/// No text may have more characters.
pub const LONGEST: usize = 32;

// ---------- calculating ----------

pub trait Calculator {
    /// A x B, or A x Bᵀ if `flip_b`.
    fn times(&self, a: &Matrix, b: &Matrix, flip_b: bool) -> Matrix;
    /// A small network: h = relu(x W + b), z = h Wᵀ, loss = mean of (z - x)². b is a single row.
    fn loss(&self, x: &Matrix, w: &Matrix, b: &Matrix) -> f64;
    /// The slopes of that loss for every number in W and in b, by walking backward.
    fn slopes(&self, x: &Matrix, w: &Matrix, b: &Matrix) -> [Matrix; 2];
}

/// The tensor library of examples/check. It has a switch for each of its six mistakes.
pub struct Library(pub Bug);

impl Library {
    fn network(&self, inputs: [&Matrix; 3]) -> (Graph, Place) {
        let mut g = Graph::new(self.0);
        let [x, w, b] = inputs.map(|m| g.input(&single(m)));
        let sum = g.matmul(x, w);
        let sum = g.add(sum, b);
        let h = g.relu(sum);
        let turned = g.transpose(w);
        let z = g.matmul(h, turned);
        let error = g.sub(z, x);
        let square = g.mul(error, error);
        let loss = g.mean(square);
        (g, loss)
    }
}

fn single(m: &Matrix) -> tensor::Tensor {
    tensor::Tensor::from_fn([m.len(), m[0].len()], |i, j| m[i][j] as f32)
}

fn double(t: &tensor::Tensor) -> Matrix {
    rows(&t.numbers(), t.shape[1])
}

fn rows(numbers: &[f32], cols: usize) -> Matrix {
    numbers.chunks(cols).map(|row| row.iter().map(|&x| x as f64).collect()).collect()
}

impl Calculator for Library {
    fn times(&self, a: &Matrix, b: &Matrix, flip_b: bool) -> Matrix {
        let mut g = Graph::new(self.0);
        let (a, mut b) = (g.input(&single(a)), g.input(&single(b)));
        if flip_b {
            b = g.transpose(b);
        }
        let c = g.matmul(a, b);
        double(g.value(c))
    }

    fn loss(&self, x: &Matrix, w: &Matrix, b: &Matrix) -> f64 {
        let (g, loss) = self.network([x, w, b]);
        g.value(loss).at(0, 0) as f64
    }

    fn slopes(&self, x: &Matrix, w: &Matrix, b: &Matrix) -> [Matrix; 2] {
        let (mut g, loss) = self.network([x, w, b]);
        g.backward(loss, tensor::Tensor::new(vec![1.0], [1, 1]));
        [1, 2].map(|i| double(g.nodes[i].gradient.as_ref().unwrap()))
    }
}

/// The engine itself, on the GPU: always sound here.
pub struct OnGpu(pub Gpu);

impl OnGpu {
    fn tensor(&self, m: &Matrix) -> Tensor {
        let numbers: Vec<f32> = m.iter().flatten().map(|&x| x as f32).collect();
        self.0.tensor(&numbers, [1, m.len(), m[0].len()])
    }

    /// The network up to z. The engine has no mean, so the loss is taken on the CPU.
    fn network(&self, inputs: [&Matrix; 3]) -> (Tape<'_>, Var, Matrix) {
        let mut tape = Tape::new(&self.0);
        let [x, w, b] = inputs.map(|m| tape.input("input", &self.tensor(m)));
        let every_row = self.0.ids(&vec![0; inputs[0].len()]);
        let b = tape.embed(b, &every_row);
        let sum = tape.matmul(x, w, false);
        let sum = tape.add(sum, b);
        let h = tape.relu(sum);
        let z = tape.matmul(h, w, true);
        let numbers = rows(&self.0.read(&tape.value(z)), inputs[0][0].len());
        let error = numbers.iter().zip(inputs[0]).map(|(z, x)| z.iter().zip(x).map(|(z, x)| z - x).collect());
        let error = error.collect();
        (tape, z, error)
    }
}

impl Calculator for OnGpu {
    fn times(&self, a: &Matrix, b: &Matrix, flip_b: bool) -> Matrix {
        let c = self.0.matmul(&self.tensor(a), false, &self.tensor(b), flip_b);
        rows(&self.0.read(&c), c.shape[2])
    }

    fn loss(&self, x: &Matrix, w: &Matrix, b: &Matrix) -> f64 {
        let (_, _, error) = self.network([x, w, b]);
        error.iter().flatten().map(|e| e * e).sum::<f64>() / (x.len() * x[0].len()) as f64
    }

    fn slopes(&self, x: &Matrix, w: &Matrix, b: &Matrix) -> [Matrix; 2] {
        let (mut tape, z, error) = self.network([x, w, b]);
        let count = (x.len() * x[0].len()) as f64;
        let dz = error.iter().map(|row| row.iter().map(|e| 2.0 * e / count).collect()).collect();
        tape.backward(z, self.tensor(&dz));
        [(1, w), (2, b)].map(|(i, m)| rows(&self.0.read(tape.nodes[i].grad.as_ref().unwrap()), m[0].len()))
    }
}

// ---------- reading ----------

/// The mistakes of film/planted.json: one forgotten mask, and five ways to spoil a KV cache.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Slip {
    None,
    /// Every new character believes it stands at the very beginning.
    PlaceStuck,
    /// The mask is counted from the beginning again, so a new character sees only the first one.
    MaskStuck,
    /// The cache keeps the opening and never takes in what comes after it.
    NotStored,
    /// The last character of the opening is read once with the opening and once more on its own.
    ReadTwice,
    /// Nothing hides the characters that come later.
    MaskForgotten,
    /// Two texts are read side by side; after five more characters their caches change places.
    Swapped,
}

/// The real engine with a small model of random weights. No training is needed: a sound engine gives
/// the same scores on every way through the text, whatever the weights are.
pub struct Engine {
    gpu: Gpu,
    model: Model,
    slip: Slip,
}

impl Engine {
    pub fn new(slip: Slip) -> Engine {
        let mut kernels = include_str!("../../src/kernels.metal").to_string();
        let visible = "min(p.start + i % p.chars + 1, p.cols)";
        assert_eq!(kernels.matches(visible).count(), 1, "the softmax kernel has changed");
        match slip {
            Slip::MaskStuck => kernels = kernels.replace(visible, "min(i % p.chars + 1, p.cols)"),
            Slip::MaskForgotten => kernels = kernels.replace(visible, "p.cols"),
            _ => (),
        }
        let gpu = Gpu::with_kernels(&kernels);
        // One place more than the longest text, for the character that is read twice.
        let config =
            Config { vocab: VOCAB, context: LONGEST + 1, dim: 32, heads: 4, layers: 2, parts: Parts::Small };
        let mut model = Model::new(&gpu, config, 3);
        // Larger weights than those of a new model, so that every part has a say in the scores.
        for weight in &mut model.weights {
            let data: Vec<f32> = gpu.read(weight).iter().map(|x| 20.0 * x).collect();
            *weight = gpu.tensor(&data, weight.shape);
        }
        Engine { gpu, model, slip }
    }

    /// Read a whole text in one go, without a cache. Row i: the scores after character i.
    pub fn read_at_once(&self, text: &[u32]) -> Matrix {
        self.forward(&self.model, &[text], None).remove(0)
    }

    /// Begin to read with an empty KV cache.
    pub fn start(&self) -> Reading<'_> {
        Reading { engine: self, cache: vec![None; self.model.config.layers], read: 0, swapped: false }
    }

    fn forward(&self, model: &Model, texts: &[&[u32]], cache: Option<&mut Cache>) -> Vec<Matrix> {
        let chars = texts[0].len();
        assert!(
            chars > 0 && texts.iter().all(|t| t.len() == chars),
            "一起读的几段文字要一样长,而且不能是空的"
        );
        assert!(chars <= LONGEST, "一段文字最多 {LONGEST} 个字");
        assert!(texts.iter().all(|t| t.iter().all(|&id| id < VOCAB as u32)), "字的编号要小于 {VOCAB}");
        let mut tape = Tape::new(&self.gpu);
        let out = model.forward(&mut tape, &self.gpu.ids(&texts.concat()), texts.len(), cache);
        self.gpu.read(&tape.value(out)).chunks(chars * VOCAB).map(|text| rows(text, VOCAB)).collect()
    }
}

/// A text, or several side by side, read piece by piece. The KV cache remembers what was read before.
pub struct Reading<'a> {
    engine: &'a Engine,
    cache: Cache,
    read: usize,
    swapped: bool,
}

impl Reading<'_> {
    /// Read the next characters of every text. For each text: one row of scores per new character.
    pub fn read(&mut self, new: &[&[u32]]) -> Vec<Matrix> {
        let (slip, opening) = (self.engine.slip, self.read == 0);
        assert!(self.read + new[0].len() <= LONGEST + 1, "一段文字最多 {LONGEST} 个字");
        if slip == Slip::Swapped && new.len() == 2 && self.read >= OPENING_AND_FIVE && !self.swapped {
            self.swap();
        }
        let mut scores = self.pass(new);
        if slip == Slip::ReadTwice && opening {
            let last: Vec<&[u32]> = new.iter().map(|t| &t[t.len() - 1..]).collect();
            for (all, again) in scores.iter_mut().zip(self.pass(&last)) {
                *all.last_mut().unwrap() = again[0].clone();
            }
        }
        scores
    }

    fn pass(&mut self, new: &[&[u32]]) -> Vec<Matrix> {
        let Engine { gpu, model, slip } = self.engine;
        // The engine takes the place of a character from the length of the cache. To give it another
        // place, turn the table of places round until the wanted row lies there.
        let cached = self.cache[0].as_ref().map_or(0, |(keys, _)| keys.shape[1]);
        let wanted = if *slip == Slip::PlaceStuck { 0 } else { self.read };
        let mut weights = model.weights.clone();
        if wanted != cached {
            let mut places = gpu.read(&weights[1]);
            let (count, dim) = (model.config.context, model.config.dim);
            places.rotate_left((wanted + count - cached) % count * dim);
            weights[1] = gpu.tensor(&places, weights[1].shape);
        }
        let old = self.cache.clone();
        let model = Model { config: model.config, weights };
        let scores = self.engine.forward(&model, new, Some(&mut self.cache));
        if *slip == Slip::NotStored && cached > 0 {
            self.cache = old;
        }
        self.read += new[0].len();
        scores
    }

    /// The first text gets the cache of the second, and the other way round.
    fn swap(&mut self) {
        for (keys, values) in self.cache.iter_mut().flatten() {
            for x in [keys, values] {
                let mut data = self.engine.gpu.read(x);
                let half = data.len() / 2;
                data.rotate_left(half);
                *x = self.engine.gpu.tensor(&data, x.shape);
            }
        }
        self.swapped = true;
    }
}

/// When the caches change places: an opening of three characters, as in the film, and five more.
const OPENING_AND_FIVE: usize = 8;

// ---------- material for the checks ----------

/// Random numbers around 0, about 1 in size. The same seed gives the same numbers.
pub fn numbers(seed: u64, rows: usize, cols: usize) -> Matrix {
    let mut rng = Rng(seed);
    (0..rows).map(|_| (0..cols).map(|_| rng.normal() as f64).collect()).collect()
}

/// A random text.
pub fn characters(seed: u64, count: usize) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..count).map(|_| (rng.next_u64() % VOCAB as u64) as u32).collect()
}

/// Rows become columns.
pub fn turned(m: &Matrix) -> Matrix {
    (0..m[0].len()).map(|j| m.iter().map(|row| row[j]).collect()).collect()
}

/// Complain if `got` is not `right`. The largest difference may be `tolerance` times the largest number
/// in `right`.
pub fn same(what: &str, got: &Matrix, right: &Matrix, tolerance: f64) {
    let shape = |m: &Matrix| m.iter().map(Vec::len).collect::<Vec<_>>();
    let complain = |message: String| std::panic::resume_unwind(Box::new(message));
    if shape(got) != shape(right) {
        complain(format!("{what}:形状不一样"));
    }
    let size = right.iter().flatten().fold(f64::MIN_POSITIVE, |top, x| top.max(x.abs()));
    for (i, (a, b)) in got.iter().zip(right).enumerate() {
        for (j, (x, y)) in a.iter().zip(b).enumerate() {
            let far = (x - y).abs();
            if far > tolerance * size || far.is_nan() {
                complain(format!("{what}:第 {} 行第 {} 个数是 {x:.6},应该是 {y:.6}", i + 1, j + 1));
            }
        }
    }
}
