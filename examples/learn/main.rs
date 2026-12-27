//! The experiments behind episode 2: what training does to 4.21 million numbers.
//! Run `train` first (it writes out/model.bin), then: cargo run --release --example learn
//! One part alone: add its name after `--`: sweep, rates, sick, poem, price or memory.
//! `-- smoke` tries every part on a few steps and writes to out/smoke instead of film.
//! Everything is seeded; no result depends on speed.

mod json;
mod memory;
mod poem;
mod runs;

use nano_tensa::data::{Vocab, load_poems};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{CONFIG, Model};
use std::{fs, io};

const PARTS: [&str; 6] = ["memory", "poem", "price", "sweep", "rates", "sick"];

pub struct Lab {
    pub gpu: Gpu,
    pub vocab: Vocab,
    pub poems: Vec<Vec<u32>>,
    pub held_out: Vec<Vec<u32>>,
    pub smoke: bool,
}

impl Lab {
    pub fn trained(&self) -> Model {
        Model::load(&self.gpu, "out/model.bin").expect("run `train` first")
    }

    pub fn save(&self, name: &str, text: &str) -> io::Result<()> {
        let folder = if self.smoke { "out/smoke" } else { "film" };
        fs::create_dir_all(folder)?;
        println!("-> {folder}/{name}");
        fs::write(format!("{folder}/{name}"), text)
    }

    /// All weights as plain numbers.
    pub fn read(&self, weights: &[Tensor]) -> Vec<Vec<f32>> {
        weights.iter().map(|w| self.gpu.read(w)).collect()
    }
}

/// What each weight tensor is, in the order of `Model::weights`.
pub fn tensor_names() -> Vec<String> {
    let mut names = vec!["characters".to_string(), "places".to_string()];
    for layer in 1..=CONFIG.layers {
        names.extend(["query", "key", "value", "output", "up", "down"].map(|n| format!("layer {layer} {n}")));
    }
    names
}

fn main() -> io::Result<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let smoke = words.iter().any(|w| w == "smoke");
    let chosen: Vec<&str> = words.iter().map(String::as_str).filter(|&w| w != "smoke").collect();
    assert!(chosen.iter().all(|w| PARTS.contains(w)), "parts: {PARTS:?}");

    let (gpu, vocab) = (Gpu::as_filmed(), Vocab::load());
    let (poems, held_out) = (load_poems("data/train.txt", &vocab), load_poems("data/val.txt", &vocab));
    assert_eq!((poems.len(), held_out.len(), vocab.len()), (28536, 1475, CONFIG.vocab), "other data");
    let lab = Lab { gpu, vocab, poems, held_out, smoke };
    for part in PARTS {
        if !chosen.is_empty() && !chosen.contains(&part) {
            continue;
        }
        println!("== {part}");
        match part {
            "memory" => memory::memory(&lab)?,
            "poem" => poem::one_poem(&lab)?,
            "price" => poem::price(&lab)?,
            "sweep" => runs::sweep(&lab)?,
            "rates" => runs::rates(&lab)?,
            _ => runs::sick(&lab)?,
        }
    }
    Ok(())
}
