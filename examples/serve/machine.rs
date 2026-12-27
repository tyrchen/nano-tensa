//! A machine without a model and without a GPU, to check the scheduler: exact, and small enough to follow with a pencil.
//! Its cache holds one number for every token. The number is mixed from the token and from all numbers before it, read
//! from the cache, block by block, just as attention would. The next token is made from the last number. So whoever
//! reads a wrong block, loses one, or stands at a wrong place says something else from then on.

use crate::data::Rng;
use crate::serve::{BLOCK, News, Piece, Scheduler};

pub struct Machine {
    pub cache: Vec<u64>,
    /// Tokens go from 0 to this. With few of them the same three soon come again, and guesses are often right.
    pub vocab: u32,
}

fn mix(a: u64, b: u64) -> u64 {
    let x = (a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 29)
}

impl Machine {
    pub fn new(blocks: usize, vocab: u32) -> Machine {
        Machine { cache: vec![u64::MAX; blocks * BLOCK], vocab }
    }

    /// A number for every token that somebody asked about.
    pub fn compute(&mut self, pass: &[Piece]) -> Vec<u64> {
        let mut numbers = vec![];
        for piece in pass {
            let slot = |place: usize| piece.blocks[place / BLOCK] * BLOCK + place % BLOCK;
            for (i, &token) in piece.tokens.iter().enumerate() {
                let place = piece.start + i;
                let before = (0..place).fold(place as u64, |sum, j| mix(sum, self.cache[slot(j)]));
                self.cache[slot(place)] = mix(before, token as u64);
                if i + piece.wanted >= piece.tokens.len() {
                    numbers.push(self.cache[slot(place)]);
                }
            }
        }
        numbers
    }

    /// What `pick` is for a model. With a temperature, luck has a say.
    pub fn choose(&self, number: u64, temperature: f32, rng: &mut Rng) -> u32 {
        let luck = if temperature > 0.0 { rng.next_u64() % 2 } else { 0 };
        ((number >> 7) % self.vocab as u64 + luck) as u32 % self.vocab
    }

    pub fn learn(&self, scheduler: &mut Scheduler, pass: &[Piece], numbers: &[u64]) -> Vec<News> {
        scheduler.learn(pass, |row, temperature, rng| self.choose(numbers[row], temperature, rng))
    }

    #[allow(dead_code)] // only the tests let it run by itself
    pub fn step(&mut self, scheduler: &mut Scheduler) -> Vec<News> {
        let pass = scheduler.plan();
        let numbers = self.compute(&pass);
        self.learn(scheduler, &pass, &numbers)
    }
}
