//! Many people, one engine. A pass over the weights can serve everybody at once. Who takes part in the next one, and
//! where in the cache does each of them live? That is decided here. Nothing is computed here: crowd.rs does that.
//!
//! What a person asked and what they were told is one text. The cache holds the keys and values of its first `read`
//! tokens. Whoever has one token left to read is writing: the pass reads it and says the next one. Whoever has more is
//! still reading. There is no third case. Somebody new, somebody with a beginning we know, somebody who had to give
//! their memory back: they all have a text of which a part is still to be read.

use crate::data::Rng;
use std::collections::{HashMap, VecDeque};
use std::thread;

/// So many tokens share a block of the cache. crowd.metal and crowd_blocks.metal have the same number.
pub const BLOCK: usize = 64;
/// A guess needs so many tokens that were there before.
const SAME: usize = 3;

/// The blocks of the cache: how many people use each, and what is in it.
pub struct Blocks {
    pub users: Vec<usize>,
    /// For a full block, the text from its very start to the end of this block. A key depends on everything before
    /// it, so the same 64 tokens after another beginning are something else.
    holds: Vec<Vec<u32>>,
    /// The other way round: a text, and the block with its end.
    found: HashMap<Vec<u32>, usize>,
    /// When it was given back; 0 if there is nothing in it that is worth keeping.
    left: Vec<u64>,
    clock: u64,
}

impl Blocks {
    pub fn new(count: usize) -> Blocks {
        let (users, holds, left) = (vec![0; count], vec![vec![]; count], vec![0; count]);
        Blocks { users, holds, found: HashMap::new(), left, clock: 0 }
    }

    /// How many blocks nobody uses. Some of them hold a text that may be wanted again.
    pub fn unused(&self) -> usize {
        self.users.iter().filter(|&&users| users == 0).count()
    }

    /// A block for somebody: of those that nobody uses, the one that was left the longest ago. What it held is gone.
    pub fn take(&mut self) -> Option<usize> {
        let unused = (0..self.users.len()).filter(|&block| self.users[block] == 0);
        let block = unused.min_by_key(|&block| self.left[block])?;
        self.found.remove(&self.holds[block]);
        self.holds[block].clear();
        self.users[block] = 1;
        Some(block)
    }

    /// The longest beginning of a text that is still there, as blocks with one more user each. At least one token stays
    /// to be read, or nobody would know how the text goes on.
    pub fn find(&mut self, text: &[u32]) -> Vec<usize> {
        let mut blocks = vec![];
        for end in (BLOCK..text.len()).step_by(BLOCK) {
            let Some(&block) = self.found.get(&text[..end]) else { break };
            self.users[block] += 1;
            blocks.push(block);
        }
        blocks
    }

    /// Remember what is in a full block. If another block holds the same, that one is enough.
    pub fn keep(&mut self, block: usize, text: &[u32]) {
        if !self.found.contains_key(text) {
            self.found.insert(text.to_vec(), block);
            self.holds[block] = text.to_vec();
        }
    }

    /// One user less. The last block goes first: a beginning is of use to more people than an end.
    pub fn give_back(&mut self, blocks: &[usize]) {
        for &block in blocks.iter().rev() {
            self.users[block] -= 1;
            self.clock += 1;
            self.left[block] = if self.holds[block].is_empty() { 0 } else { self.clock };
        }
    }
}

/// What somebody wants.
#[derive(Clone)]
pub struct Request {
    pub text: Vec<u32>,
    /// At most so many tokens for the answer.
    pub room: usize,
    pub temperature: f32,
    pub seed: u64,
}

pub struct Person {
    pub id: u64,
    /// The question, and the answer as far as it goes.
    pub text: Vec<u32>,
    /// Where the answer has to stop.
    longest: usize,
    temperature: f32,
    rng: Rng,
    /// So many tokens have their keys and values in the cache, in these blocks.
    pub read: usize,
    pub blocks: Vec<usize>,
    /// So many tokens of the question were in the cache already.
    known: usize,
}

impl Person {
    pub fn unread(&self) -> usize {
        self.text.len() - self.read
    }
}

#[derive(Clone)]
pub struct Settings {
    /// At most so many people at a time, and so many tokens in a pass, all together.
    pub people: usize,
    pub rows: usize,
    /// At most so many guesses for a person in a pass.
    pub guesses: usize,
    /// Keep the text of people who have left, for others with the same beginning.
    pub keep: bool,
    /// Let nobody in before everybody has left. Only to compare with.
    pub together: bool,
    /// The tokens that end an answer.
    pub ends: Vec<u32>,
}

/// What one person contributes to a pass: some neighbouring tokens of their text.
pub struct Piece {
    pub id: u64,
    pub tokens: Vec<u32>,
    /// The place of the first of them in the text.
    pub start: usize,
    /// Where the text of this person is kept, from its very start.
    pub blocks: Vec<usize>,
    /// The last so many tokens are only guessed.
    pub guesses: usize,
    /// Somebody needs the scores after the last so many tokens; the first of them is row number `scores` of all.
    pub wanted: usize,
    pub scores: usize,
}

/// What a pass has brought for one person.
#[derive(Debug, PartialEq)]
pub struct News {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub end: Option<End>,
    /// Tokens of the question that did not have to be read.
    pub known: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    /// The model has said that it is done.
    Said,
    /// There was no more room.
    Full,
}

pub struct Scheduler {
    pub settings: Settings,
    pub blocks: Blocks,
    /// Those who take part, in the order in which they came in.
    pub people: Vec<Person>,
    /// Those who wait outside.
    pub line: VecDeque<Person>,
    next: u64,
}

impl Scheduler {
    pub fn new(settings: Settings, blocks: usize) -> Scheduler {
        assert!(
            settings.rows > settings.people,
            "a pass must have room for a token of everybody, and one more"
        );
        let (people, line) = (vec![], VecDeque::new());
        Scheduler { settings, blocks: Blocks::new(blocks), people, line, next: 0 }
    }

    /// Stand in line. Whoever could never fit, even alone, is told so at once.
    pub fn join(&mut self, request: Request) -> Result<u64, String> {
        let Request { text, room, temperature, seed } = request;
        let (longest, most) = (text.len() + room, self.blocks.users.len() * BLOCK);
        if text.is_empty() || room == 0 || longest > most {
            return Err(format!("{} tokens and {room} for the answer: there is room for {most}", text.len()));
        }
        self.next += 1;
        let (id, rng) = (self.next, Rng(seed));
        let (read, blocks, known) = (0, vec![], 0);
        self.line.push_back(Person { id, text, longest, temperature, rng, read, blocks, known });
        Ok(id)
    }

    /// Somebody does not want the answer any more.
    pub fn leave(&mut self, id: u64) {
        self.line.retain(|person| person.id != id);
        if let Some(at) = self.people.iter().position(|person| person.id == id) {
            self.blocks.give_back(&self.people.remove(at).blocks);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.people.is_empty() && self.line.is_empty()
    }

    /// Everybody needs a place for one more token. If there is no memory left, whoever came in last gives theirs back
    /// and stands first in line. Nothing they were told is lost: it is in their text, and they will read it again.
    pub fn make_room(&mut self) {
        let mut i = 0;
        while i < self.people.len() {
            let person = &mut self.people[i];
            if person.read < person.blocks.len() * BLOCK {
                i += 1;
            } else if let Some(block) = self.blocks.take() {
                person.blocks.push(block);
            } else {
                let last = self.people.pop().unwrap();
                self.blocks.give_back(&last.blocks);
                self.line.push_front(Person { read: 0, blocks: vec![], ..last });
            }
        }
    }

    /// Whoever comes in gets memory for their whole text, and everybody inside keeps a block to go on with.
    fn let_in(&mut self) {
        if self.settings.together && !self.people.is_empty() {
            return;
        }
        while self.people.len() < self.settings.people {
            let Some(mut person) = self.line.pop_front() else { return };
            person.blocks = self.blocks.find(&person.text);
            person.read = person.blocks.len() * BLOCK;
            let missing = person.text.len().div_ceil(BLOCK) - person.blocks.len();
            if missing + self.people.len() > self.blocks.unused() {
                self.blocks.give_back(&person.blocks);
                self.line.push_front(person);
                return;
            }
            person.known = person.known.max(person.read);
            person.blocks.extend((0..missing).filter_map(|_| self.blocks.take()));
            self.people.push(person);
        }
    }

    /// How many tokens of everybody the next pass reads. Those who write come first, with one token each, so nobody
    /// waits for a long question. The rest of the pass goes to those who read, in the order in which they came.
    pub fn shares(&self) -> Vec<usize> {
        let writing = self.people.iter().filter(|person| person.unread() == 1).count();
        let mut left = self.settings.rows - writing;
        let mut share = |person: &Person| {
            if person.unread() == 1 {
                return 1;
            }
            let share = person.unread().min(left);
            left -= share;
            share
        };
        self.people.iter().map(&mut share).collect()
    }

    /// The next pass. It is empty if there is nobody.
    pub fn plan(&mut self) -> Vec<Piece> {
        self.make_room();
        self.let_in();
        let shares = self.shares();
        let mut left = self.settings.rows - shares.iter().sum::<usize>();
        let (mut pass, mut scores) = (vec![], 0);
        for (person, share) in self.people.iter().zip(shares).filter(|(_, share)| *share > 0) {
            let (start, end) = (person.read, person.read + share);
            let mut tokens = person.text[start..end].to_vec();
            let done = end == person.text.len();
            // A guess may use what is left of the pass and of the blocks. It never takes memory from others.
            let most = if done { self.settings.guesses } else { 0 };
            let most = most.min(left).min(person.blocks.len() * BLOCK - end).min(person.longest - end - 1);
            let guesses = guess(&person.text, most);
            tokens.extend(guesses);
            left -= guesses.len();
            let (guesses, wanted) = (guesses.len(), if done { guesses.len() + 1 } else { 0 });
            let blocks = person.blocks.clone();
            pass.push(Piece { id: person.id, tokens, start, blocks, guesses, wanted, scores });
            scores += wanted;
        }
        pass
    }

    /// The pass is done. `choose` names the next token from a row of scores. Everybody has their own luck, so what
    /// others do changes nothing.
    pub fn learn(
        &mut self,
        pass: &[Piece],
        choose: impl Fn(usize, f32, &mut Rng) -> u32 + Sync,
    ) -> Vec<News> {
        let piece_of = |id: u64| pass.iter().find(|piece| piece.id == id);
        // To choose one token out of 150,000 takes a while. Everybody gets a thread.
        let choose = &choose;
        let said: Vec<Vec<u32>> = thread::scope(|scope| {
            let start = |person| {
                scope.spawn(move || {
                    let person: &mut Person = person;
                    let Some(piece) = piece_of(person.id).filter(|piece| piece.wanted > 0) else {
                        return vec![];
                    };
                    let guesses = &piece.tokens[piece.tokens.len() - piece.guesses..];
                    accept(guesses, |i| choose(piece.scores + i, person.temperature, &mut person.rng))
                })
            };
            let threads: Vec<_> = self.people.iter_mut().map(start).collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });

        let mut news = vec![];
        for (person, said) in self.people.iter_mut().zip(said) {
            let Some(piece) = piece_of(person.id) else { continue };
            let (before, mut tokens, mut end) = (person.read, vec![], None);
            person.read += piece.tokens.len() - piece.guesses;
            for token in said {
                if self.settings.ends.contains(&token) {
                    end = Some(End::Said);
                    break;
                }
                tokens.push(token);
                person.text.push(token);
                // The guesses that were right have been read. The others are in the cache too, behind `read`: nobody
                // looks there, and the next tokens are written over them.
                person.read = person.text.len() - 1;
                if person.text.len() == person.longest {
                    end = Some(End::Full);
                    break;
                }
            }
            for block in before / BLOCK..person.read / BLOCK {
                if self.settings.keep {
                    self.blocks.keep(person.blocks[block], &person.text[..(block + 1) * BLOCK]);
                }
            }
            if piece.wanted > 0 {
                news.push(News { id: person.id, tokens, end, known: person.known });
            }
        }
        for news in news.iter().filter(|news| news.end.is_some()) {
            self.leave(news.id);
        }
        news
    }
}

/// A guess that costs nothing: look for the last few tokens earlier in the same text, and say what came next there. The
/// latest such place counts.
pub fn guess(text: &[u32], most: usize) -> &[u32] {
    let Some(before) = text.len().checked_sub(SAME) else { return &[] };
    let end = &text[before..];
    let Some(at) = (0..before).rev().find(|&i| text[i..].starts_with(end)) else { return &[] };
    let next = at + SAME;
    &text[next..text.len().min(next + most)]
}

/// The guesses were read in the same pass, so there are scores after each of them. `choose(0)` says what comes after the
/// last token that is certain, `choose(1)` what comes after the first guess, and so on. A guess is right if the model says
/// the same by itself. The first token that is not the guess still counts: the model has said it. Behind it, the
/// scores belong to a text that does not exist.
pub fn accept(guesses: &[u32], mut choose: impl FnMut(usize) -> u32) -> Vec<u32> {
    let mut said = vec![];
    for guess in guesses {
        said.push(choose(said.len()));
        if said.last() != Some(guess) {
            return said;
        }
    }
    said.push(choose(said.len()));
    said
}
