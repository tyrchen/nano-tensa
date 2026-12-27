//! Training step after step from one recording, without waiting for the GPU in between.

use crate::gpu::{Gpu, Tensor};
use crate::model::Model;
use crate::replay::{Change, Recording};
use crate::tape::Tape;
use crate::train::AdamW;

/// Training on texts of one size: the first step is recorded, the others are played.
pub struct Learner<'a> {
    gpu: &'a Gpu,
    model: &'a Model,
    optimizer: AdamW,
    /// The step, and its tokens, its targets and its loss.
    recorded: Option<(Recording, [Tensor; 3])>,
}

impl<'a> Learner<'a> {
    pub fn new(gpu: &'a Gpu, model: &'a Model) -> Learner<'a> {
        Learner { gpu, model, optimizer: AdamW::new(gpu, model), recorded: None }
    }

    /// One step on `batch` texts of equal length. Returns the loss of every token; the GPU need not have finished.
    pub fn step(
        &mut self,
        tokens: &Tensor,
        targets: &Tensor,
        batch: usize,
        rate: f32,
        counted: usize,
    ) -> Tensor {
        let gpu = self.gpu;
        if let Some((recording, [old_tokens, old_targets, old_loss])) = &self.recorded {
            let loss = gpu.empty(old_loss.shape);
            let tensors = [(old_tokens, tokens), (old_targets, targets), (old_loss, &loss)];
            let numbers = self.optimizer.numbers(rate, counted);
            let change = Change { later: 0, tensors: &tensors, numbers: Some(("adamw", &numbers)) };
            gpu.play(recording, &change).unwrap_or_else(|why| panic!("{why}"));
            return loss;
        }
        let (loss, recording) = gpu.record(|| {
            let mut tape = Tape::forgetful(gpu);
            let scores = self.model.forward(&mut tape, tokens, batch, None);
            let loss = tape.cross_entropy(scores, targets);
            let seed = tape.value(loss);
            tape.backward(loss, seed);
            self.optimizer.step(&tape, self.model, rate, counted);
            tape.finish(loss)
        });
        self.recorded = Some((recording, [tokens.clone(), targets.clone(), loss.clone()]));
        loss
    }

    /// The recording, once there is one.
    pub fn recording(&self) -> Option<&Recording> {
        self.recorded.as_ref().map(|(recording, _)| recording)
    }
}
