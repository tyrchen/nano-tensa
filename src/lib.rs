//! nano-tensa: a training and inference engine small enough to read in one sitting.
//!
//! Read in this order: `gpu` (memory and kernels), `tape` (operations and the way back),
//! `model` (the Transformer), `data`, `train`, `write`, `bench`.
//!
//! An open model needs four more: `json`, `weights` (its file), `words` (its tokenizer), `chat`.
//! `product` chooses the kernel for a matrix product by its shape.
//! `attention` looks back without writing the table of scores, forward and back.
//! `fuse` turns several small steps into one kernel, and writes that kernel itself.
//! `replay` lets commands run side by side, plans the memory, and plays a list of commands again and again.
//! `ahead` writes that way, `learner` trains that way. `timeline` notes who did what, and when.
//! `limits` says how fast a model could possibly write on this chip.
//! `four` squeezes the weights into 4 bits, so that there is less to move.
//! `mixed` lets products read 16-bit numbers, and keeps 32 bits where numbers are added up.
//! `small` hangs a small part beside frozen weights, and `tune` teaches it a skill.
//! `dice` drops some numbers while it learns: a kernel that was added at the end, as an example of how to add one.
//! `serve` decides who takes part in the next pass, and `crowd` computes it for everybody at once.
//! `server` lets other programs ask.
//! `together` does all of it in one go: teach with 16 bits, press into 4 bits, answer.

pub mod ahead;
pub mod attention;
pub mod bench;
pub mod chat;
pub mod crowd;
pub mod data;
pub mod dice;
pub mod four;
pub mod fuse;
pub mod gpu;
pub mod json;
pub mod learner;
pub mod limits;
pub mod mixed;
pub mod model;
pub mod product;
pub mod replay;
pub mod serve;
pub mod server;
pub mod small;
pub mod tape;
pub mod timeline;
pub mod together;
pub mod train;
pub mod tune;
pub mod weights;
pub mod words;
pub mod write;
