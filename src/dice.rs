//! A kernel that was added later, with everything it needs: the formula in drop.metal, its place on the tape and its
//! gradient here, and one line in the table of fuse.rs. Whoever adds a kernel of their own can start from this file.

use crate::gpu::{Gpu, Tensor};
use crate::tape::{Tape, Var};

/// The formula. The kernel written by hand and those that fuse.rs writes both use it.
pub const DROP: &str = include_str!("drop.metal");

/// While a model learns, some numbers may be left out at random, others every time. It cannot rely on any of them.
#[derive(Clone, Copy, Debug)]
pub struct Dice {
    /// The share of the numbers that stay.
    pub keep: f32,
    /// The seed of the next throw. Every throw takes one of its own.
    pub seed: u32,
}

impl Tape<'_> {
    /// Throw a die for every number: some become 0, the others grow by as much as is lost on average.
    /// Back: the same dice again. What was dropped gets no gradient, and what grew gets more.
    pub fn drop(&mut self, a: Var) -> Var {
        let Some(dice) = &mut self.dice else { return a };
        let thrown = [dice.seed, dice.keep.to_bits()];
        dice.seed += 1;
        let (x, thrown) = (self.value(a), self.gpu.ids(&thrown));
        let throw = move |gpu: &Gpu, x: &Tensor| {
            let y = gpu.empty(x.shape);
            gpu.run("drop", &[x, &thrown, &y], &[], [x.len(), 1, 1]);
            y
        };
        let y = throw(self.gpu, &x);
        self.push("drop", y, &[a], Some(Box::new(move |gpu, dy| vec![(a, throw(gpu, dy))])))
    }
}
