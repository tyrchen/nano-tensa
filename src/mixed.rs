//! Mixed precision. A product on the matrix units runs about four times as fast when both of its inputs are 16 bits
//! wide (film/notes-06-limits.md), and 16-bit numbers are half the bytes to move. But a number with 16 bits keeps only
//! 8 or 11 of its leading binary digits. So the engine narrows only what a product reads, and keeps 32 bits wherever
//! numbers are added up again and again:
//!
//! - every product on the matrix units reads 16-bit copies of its two inputs (`Gpu::narrow`, `product_*` in
//!   mixed.metal), and adds up in 32 bits;
//! - the optimizer keeps a 16-bit copy of every weight, so that products need not make one;
//! - the loss, every gradient, the norms and the weights that the optimizer keeps stay 32 bits wide.
//!
//! BF16 has as many bits for the exponent as FP32: it never runs over and never loses a small gradient, but it is
//! coarse. FP16 is finer, but nothing below 6e-8 survives and nothing above 65,504: small gradients need the loss to
//! be scaled up first, and the scale has to be taken back before anything else looks at a gradient.

pub use crate::gpu::Narrow;
use crate::gpu::{Gpu, Tensor};
use crate::model::Model;
use crate::product::GROUP;
use crate::replay::{Change, Recording};
use crate::tape::Tape;

/// What may be narrow, and how the optimizer looks after it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recipe {
    /// The width of the copies that products read; None: everything 32 bits, as before.
    pub copies: Option<Narrow>,
    /// The two running averages of AdamW in BF16 instead of FP32.
    pub narrow_moments: bool,
    /// The loss is multiplied by this before the way back, and every gradient divided by it again.
    pub scale: f32,
    /// The longest the gradients of all weights together may be; None: no limit.
    pub longest: Option<f32>,
}

impl Recipe {
    pub const FP32: Recipe = Recipe { copies: None, narrow_moments: false, scale: 1.0, longest: None };
    pub const BF16: Recipe = Recipe { copies: Some(Narrow::Bf16), ..Recipe::FP32 };

    /// FP16, with the loss scaled by `scale`.
    pub fn fp16(scale: f32) -> Recipe {
        Recipe { copies: Some(Narrow::Fp16), scale, ..Recipe::FP32 }
    }

    /// Whether the optimizer needs the length of all gradients before it may change a weight: to cut it, or to see
    /// that a scaled gradient ran over.
    pub fn needs_length(&self) -> bool {
        self.longest.is_some() || self.scale != 1.0
    }
}

/// A 16-bit tensor widened to 32 bits again, to look at it.
pub fn widen(gpu: &Gpu, x: &Tensor) -> Tensor {
    let kind = x.narrow.expect("a 16-bit tensor");
    let y = gpu.empty(x.shape);
    gpu.run(&format!("widen_{}", kind.name()), &[x, &y], &[], [x.len(), 1, 1]);
    y
}

/// Numbers a `squares` threadgroup adds up, and its threads; mixed.metal has the same.
const CHUNK: usize = 65536;
const THREADS: usize = 256;

/// AdamW for mixed precision: one pass over every weight, which also writes its 16-bit copy.
pub struct Joined {
    pub recipe: Recipe,
    /// The copy of every weight, if the recipe wants copies. The norms get one too, though only products read
    /// copies: then one kernel does all weights.
    copies: Vec<Option<Tensor>>,
    /// The two running averages of every weight.
    memory: Vec<(Tensor, Tensor)>,
    /// Sums of squares, one for each threadgroup of `squares`, and their sum.
    parts: Tensor,
    sum: Tensor,
    steps: i32,
}

impl Joined {
    pub fn new(gpu: &Gpu, model: &Model, recipe: Recipe) -> Joined {
        let zeros = |w: &Tensor| {
            let zero = gpu.tensor(&vec![0.0; w.len()], w.shape);
            if recipe.narrow_moments { gpu.narrow_copy(&zero, Narrow::Bf16, 1.0) } else { zero }
        };
        let parts: usize = model.weights.iter().map(|w| w.len().div_ceil(CHUNK)).sum();
        Joined {
            recipe,
            copies: model.weights.iter().map(|w| Some(gpu.narrow_copy(w, recipe.copies?, 1.0))).collect(),
            memory: model.weights.iter().map(|w| (zeros(w), zeros(w))).collect(),
            parts: gpu.tensor(&vec![0.0; parts], [1, 1, parts]),
            sum: gpu.tensor(&[0.0], [1, 1, 1]),
            steps: 0,
        }
    }

    /// Pairs of a weight and its copy, for `Gpu::copies`.
    pub fn copies(&self, model: &Model) -> Vec<(Tensor, Tensor)> {
        let pairs = model.weights.iter().zip(&self.copies);
        pairs.filter_map(|(w, copy)| Some((w.clone(), copy.clone()?))).collect()
    }

    /// The name of the update kernel: the width of the averages, then that of the copies.
    pub fn kernel(&self) -> String {
        let moments = if self.recipe.narrow_moments { "bf16" } else { "f32" };
        match self.recipe.copies {
            Some(kind) => format!("adam_{moments}_{}", kind.name()),
            None => format!("adam_{moments}"),
        }
    }

    /// The numbers of the next step: those of AdamW, and two more.
    pub fn numbers(&mut self, rate: f32, counted: usize) -> Vec<u32> {
        self.steps += 1;
        // As in AdamW::numbers.
        let (beta1, beta2, decay) = (0.9f32, 0.99f32, 0.1);
        let (fix1, fix2) = (1.0 / (1.0 - beta1.powi(self.steps)), 1.0 / (1.0 - beta2.powi(self.steps)));
        let longest = self.recipe.longest.unwrap_or(0.0);
        let numbers =
            [rate, decay, beta1, beta2, fix1, fix2, 1.0 / counted as f32, 1.0 / self.recipe.scale, longest];
        numbers.map(f32::to_bits).to_vec()
    }

    /// Update every weight from its gradient. The gradients are as the tape left them: added up over all tokens and
    /// multiplied by the scale of the loss.
    pub fn step(&mut self, gpu: &Gpu, model: &Model, grads: &[Tensor], rate: f32, counted: usize) {
        if self.recipe.needs_length() {
            // Every threadgroup writes its own place in `parts`. replay.rs counts that as reading, so that they may
            // run side by side; `total` counts as writing, so it waits for all of them.
            let mut first = 0;
            for grad in grads {
                let groups = grad.len().div_ceil(CHUNK);
                let params = [grad.len() as u32, first as u32];
                gpu.run_groups(
                    "squares",
                    &[grad, &self.parts],
                    &params,
                    [groups, 1],
                    THREADS,
                    &[THREADS / 8],
                );
                first += groups;
            }
            gpu.run_groups("total", &[&self.parts, &self.sum], &[first as u32], [1, 1], 1024, &[32 * 4]);
        }
        let numbers = self.numbers(rate, counted);
        let all = model.weights.iter().zip(&self.memory).zip(&self.copies).zip(grads);
        for (((weight, (mean, square)), copy), grad) in all {
            let copy = copy.as_ref().unwrap_or(weight); // not written when there is no copy
            let tensors = [grad, &self.sum, weight, mean, square, copy];
            gpu.run(&self.kernel(), &tensors, &numbers, [weight.len(), 1, 1]);
        }
    }

    /// Bytes it keeps on the GPU: the averages, the copies and the parts of the length.
    pub fn bytes(&self) -> usize {
        let copies = self.copies.iter().flatten().map(Tensor::bytes);
        let memory = self.memory.iter().flat_map(|(m, v)| [m.bytes(), v.bytes()]);
        copies.chain(memory).sum::<usize>() + self.parts.bytes() + self.sum.bytes()
    }

    /// The squared length of all gradients in the last step, scaled. Only if the recipe needs it.
    pub fn squared_length(&self, gpu: &Gpu) -> f32 {
        gpu.read(&self.sum)[0]
    }

    /// The running averages of a weight, widened to 32 bits.
    pub fn moments(&self, gpu: &Gpu, weight: usize) -> [Vec<f32>; 2] {
        let (mean, square) = &self.memory[weight];
        let look = |x: &Tensor| if x.narrow.is_some() { gpu.read(&widen(gpu, x)) } else { gpu.read(x) };
        [look(mean), look(square)]
    }
}

/// The loss of every token, and its gradient multiplied by `scale`: as `Tape::cross_entropy`, which cannot scale.
pub fn loss(gpu: &Gpu, scores: &Tensor, targets: &Tensor, scale: f32) -> [Tensor; 2] {
    let [_, rows, cols] = scores.shape;
    let (loss, dx) = (gpu.empty([1, rows, 1]), gpu.empty(scores.shape));
    gpu.run_groups(
        "cross_entropy_row",
        &[scores, targets, &loss, &dx],
        &[cols as u32],
        [rows, 1],
        GROUP,
        &[],
    );
    if scale != 1.0 {
        gpu.run("scale", &[&dx], &[scale.to_bits()], [dx.len(), 1, 1]);
    }
    [loss, dx]
}

/// Training with a recipe. Several pieces of text may make one step: their gradients are gathered first. The first
/// step is recorded, the others are played, as in learner.rs.
pub struct Trainer<'a> {
    gpu: &'a Gpu,
    model: &'a Model,
    pub optimizer: Joined,
    /// The step, the tokens and targets of its pieces, and their losses.
    recorded: Option<(Recording, Vec<Tensor>, Vec<Tensor>)>,
    /// Record and play, or walk through the model every time.
    pub records: bool,
}

impl<'a> Trainer<'a> {
    /// Sets the GPU to the recipe: its products and the copies they read.
    pub fn new(gpu: &'a Gpu, model: &'a Model, recipe: Recipe) -> Trainer<'a> {
        let optimizer = Joined::new(gpu, model, recipe);
        gpu.narrow.set(recipe.copies);
        gpu.copies.replace(optimizer.copies(model));
        Trainer { gpu, model, optimizer, recorded: None, records: true }
    }

    /// The gradients of one piece of text, and the loss of every token. `batch` texts of equal length.
    pub fn gradients(&self, tokens: &Tensor, targets: &Tensor, batch: usize) -> (Vec<Tensor>, Tensor) {
        let mut tape = Tape::forgetful(self.gpu);
        let scores = self.model.forward(&mut tape, tokens, batch, None);
        let [loss, dx] = loss(self.gpu, &tape.value(scores), targets, self.optimizer.recipe.scale);
        tape.backward(scores, dx);
        let grads = (0..self.model.weights.len()).map(|i| tape.nodes[i].grad.clone().expect("a gradient"));
        (grads.collect(), loss)
    }

    /// One step on pieces of text: the tokens and targets of each, `batch` texts of equal length in each. Returns the
    /// loss of every token of every piece; the GPU need not have finished.
    pub fn step(&mut self, pieces: &[[Tensor; 2]], batch: usize, rate: f32, counted: usize) -> Vec<Tensor> {
        let gpu = self.gpu;
        if let Some((recording, inputs, losses)) = &self.recorded {
            let new: Vec<Tensor> = losses.iter().map(|loss| gpu.empty(loss.shape)).collect();
            let given = pieces.iter().flatten();
            let mut tensors: Vec<(&Tensor, &Tensor)> = inputs.iter().zip(given).collect();
            tensors.extend(losses.iter().zip(&new));
            let numbers = self.optimizer.numbers(rate, counted);
            let kernel = self.optimizer.kernel();
            let change = Change { later: 0, tensors: &tensors, numbers: Some((&kernel, &numbers)) };
            gpu.play(recording, &change).unwrap_or_else(|why| panic!("{why}"));
            return new;
        }
        if !self.records {
            return self.walk(pieces, batch, rate, counted);
        }
        let (losses, recording) = gpu.record(|| self.walk(pieces, batch, rate, counted));
        let inputs = pieces.iter().flatten().cloned().collect();
        self.recorded = Some((recording, inputs, losses.clone()));
        losses
    }

    /// Walk through the model for every piece, gather the gradients, and update the weights.
    fn walk(&mut self, pieces: &[[Tensor; 2]], batch: usize, rate: f32, counted: usize) -> Vec<Tensor> {
        let (mut total, mut losses): (Vec<Tensor>, Vec<Tensor>) = (vec![], vec![]);
        for [tokens, targets] in pieces {
            let (grads, loss) = self.gradients(tokens, targets, batch);
            if total.is_empty() {
                total = grads;
            } else {
                for (total, grad) in total.iter().zip(&grads) {
                    self.gpu.run("gather", &[grad, total], &[], [grad.len(), 1, 1]);
                }
            }
            losses.push(loss);
        }
        self.optimizer.step(self.gpu, self.model, &total, rate, counted);
        losses
    }

    /// The recording, once there is one.
    pub fn recording(&self) -> Option<&Recording> {
        self.recorded.as_ref().map(|(recording, _, _)| recording)
    }
}

impl Drop for Trainer<'_> {
    /// Products go back to 32 bits, and the copies may go.
    fn drop(&mut self) {
        self.gpu.narrow.set(None);
        self.gpu.copies.take();
        self.gpu.forget_narrowed();
    }
}
