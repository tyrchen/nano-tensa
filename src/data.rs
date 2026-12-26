//! Poems to numbers and back, batches, and random numbers.

use std::collections::HashMap;
use std::fs;

/// Id 0 marks both the start and the end of a poem.
pub const END: u32 = 0;
/// A target that is not counted: the space after a short poem.
pub const PADDING: u32 = u32::MAX;

pub struct Vocab {
    chars: Vec<char>,
    ids: HashMap<char, u32>,
}

impl Vocab {
    pub fn load() -> Vocab {
        let chars: Vec<char> = ("\n".to_string() + &read("data/vocab.txt")).chars().collect();
        let ids = chars.iter().enumerate().map(|(i, &c)| (c, i as u32)).collect();
        Vocab { chars, ids }
    }

    pub fn len(&self) -> usize {
        self.chars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let id = |c| self.ids.get(&c).copied().ok_or(format!("字表里没有“{c}”"));
        text.chars().map(id).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        ids.iter().map(|&id| self.chars[id as usize]).collect()
    }
}

/// One poem per line of the file.
pub fn load_poems(path: &str, vocab: &Vocab) -> Vec<Vec<u32>> {
    read(path).lines().map(|poem| vocab.encode(poem).unwrap()).collect()
}

fn read(path: &str) -> String {
    let root = env!("CARGO_MANIFEST_DIR");
    fs::read_to_string(format!("{root}/{path}")).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// Inputs and targets: at every place the target is the character that comes next.
/// Each poem takes one row of `context` characters.
pub fn batch(poems: &[&Vec<u32>], context: usize) -> (Vec<u32>, Vec<u32>) {
    let mut inputs = vec![END; poems.len() * context];
    let mut targets = vec![PADDING; poems.len() * context];
    for (row, poem) in poems.iter().enumerate() {
        for i in 0..context.min(poem.len() + 1) {
            inputs[row * context + i] = if i == 0 { END } else { poem[i - 1] };
            targets[row * context + i] = poem.get(i).copied().unwrap_or(END);
        }
    }
    (inputs, targets)
}

/// A small random number generator (SplitMix64): the same seed gives the same numbers.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Evenly spread over 0..1.
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The bell curve, by Box and Muller.
    pub fn normal(&mut self) -> f32 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f32::consts::TAU * self.uniform()).cos()
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, (self.next_u64() % (i as u64 + 1)) as usize);
        }
    }
}
