//! The experiments behind episode 3: what each part of the Transformer is for, how a character is
//! chosen, and what the KV cache saves.
//! Run `train` first (it writes out/model.bin), then: cargo run --release --example assemble
//! One part alone: add its name after `--`: parts, heads, choose, cache or planted.
//! `-- cache now` does not wait for a quiet GPU; it marks what was disturbed.
//! `-- smoke` tries every part on a few steps and writes to out/smoke instead of film.
//! Everything is seeded. Only `cache` measures time, and it says so when the GPU was not ours alone.

mod cache;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
mod choose;
mod form;
mod heads;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
#[path = "../learn/json.rs"]
#[allow(dead_code)]
mod json;
mod open;
mod parts;
mod planted;

use nano_tensa::data::{Vocab, load_poems};
use nano_tensa::gpu::Gpu;
use nano_tensa::model::{CONFIG, Model};
use std::{fs, io};

const PARTS: [&str; 5] = ["choose", "planted", "heads", "cache", "parts"];

pub struct Lab {
    pub gpu: Gpu,
    pub vocab: Vocab,
    pub poems: Vec<Vec<u32>>,
    pub held_out: Vec<Vec<u32>>,
    pub smoke: bool,
    /// Time things at once, whatever else the GPU is doing.
    pub now: bool,
}

impl Lab {
    pub fn trained(&self) -> Model {
        Model::load(&self.gpu, "out/model.bin").expect("run `train` first")
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.vocab.encode(text).unwrap()
    }

    /// `count`, or a handful when only trying things out.
    pub fn many(&self, count: usize) -> usize {
        if self.smoke { count.min(8) } else { count }
    }

    pub fn save(&self, name: &str, text: &str) -> io::Result<()> {
        let folder = if self.smoke { "out/smoke" } else { "film" };
        fs::create_dir_all(folder)?;
        println!("-> {folder}/{name}");
        fs::write(format!("{folder}/{name}"), text)
    }
}

fn main() -> io::Result<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let [smoke, now] = ["smoke", "now"].map(|word| words.iter().any(|w| w == word));
    let chosen: Vec<&str> =
        words.iter().map(String::as_str).filter(|w| !["smoke", "now"].contains(w)).collect();
    assert!(chosen.iter().all(|w| PARTS.contains(w)), "parts: {PARTS:?}");

    let (gpu, vocab) = (Gpu::as_filmed(), Vocab::load());
    let (poems, held_out) = (load_poems("data/train.txt", &vocab), load_poems("data/val.txt", &vocab));
    assert_eq!((poems.len(), held_out.len(), vocab.len()), (28536, 1475, CONFIG.vocab), "other data");
    let lab = Lab { gpu, vocab, poems, held_out, smoke, now };
    for part in PARTS {
        if !chosen.is_empty() && !chosen.contains(&part) {
            continue;
        }
        println!("== {part}");
        match part {
            "parts" => parts::parts(&lab)?,
            "heads" => heads::heads(&lab)?,
            "choose" => choose::choose(&lab)?,
            "cache" => cache::cache(&lab)?,
            _ => planted::planted(&lab)?,
        }
    }
    Ok(())
}
