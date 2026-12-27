//! nano-tensa: a training and inference engine small enough to read in one sitting.
//!
//! Read in this order: `gpu` (memory and kernels), `tape` (operations and the way back),
//! `model` (the Transformer), `data`, `train`, `write`, `bench`.
//!
//! An open model needs four more: `json`, `weights` (its file), `words` (its tokenizer), `chat`.
//! `product` chooses the kernel for a matrix product by its shape.
//! `attention` looks back without writing the table of scores, forward and back.
//! `fuse` turns several small steps into one kernel, and writes that kernel itself.
//! `limits` says how fast a model could possibly write on this chip.
//! `four` squeezes the weights into 4 bits, so that there is less to move.

pub mod attention;
pub mod bench;
pub mod chat;
pub mod data;
pub mod four;
pub mod fuse;
pub mod gpu;
pub mod json;
pub mod limits;
pub mod model;
pub mod product;
pub mod tape;
pub mod train;
pub mod weights;
pub mod words;
pub mod write;
