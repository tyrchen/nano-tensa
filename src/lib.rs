//! nano-tensa: a training and inference engine small enough to read in one sitting.
//!
//! Read in this order: `gpu` (memory and kernels), `tape` (operations and the way back),
//! `model` (the Transformer), `data`, `train`, `write`, `bench`.

pub mod bench;
pub mod data;
pub mod gpu;
pub mod model;
pub mod tape;
pub mod train;
pub mod write;
