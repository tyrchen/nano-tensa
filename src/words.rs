//! The tokenizer of an open model: text to token numbers and back.
//!
//! The small model has one number per character. An open model starts from bytes, so it can
//! spell anything, and then glues together the pairs it met most often while it was made.

use crate::json::Json;
use objc2_foundation::NSString;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs;

pub struct Words {
    /// The bytes behind every number.
    bytes: Vec<Vec<u8>>,
    /// The number of every single byte.
    letters: [u32; 256],
    /// Some tokenizers start from whole characters, and spell only the unknown ones in bytes. Their numbers.
    characters: HashMap<char, u32>,
    /// For those: two characters that stand side by side in some token. Nothing is glued between any others.
    bonds: HashSet<(char, char)>,
    /// Two neighbours: how early they are glued (0 is first), and into what.
    glue: HashMap<(u32, u32), (u32, u32)>,
    /// Marks such as <|im_start|>. Text typed by a user never turns into one.
    marks: HashMap<String, u32>,
}

impl Words {
    pub fn open(path: &str) -> Result<Words, Box<dyn Error>> {
        let file = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let json = Json::parse(&file)?;
        let bad = || format!("{path}: not a tokenizer this program can read");

        // The file must stay readable, so every byte is written as some visible character. A tokenizer that starts
        // from characters writes them as they are, a space as ▁, and a single byte as <0xE4>.
        let whole = json["model"]["byte_fallback"] == Json::Bool(true);
        let seen = visible();
        let table: HashMap<char, u8> = seen.iter().copied().zip(0..=255).collect();
        let spell = |word: &str| -> Option<Vec<u8>> {
            if !whole {
                return word.chars().map(|c| table.get(&c).copied()).collect();
            }
            let byte = word.strip_prefix("<0x").and_then(|rest| rest.strip_suffix('>'));
            let byte = byte.and_then(|digits| u8::from_str_radix(digits, 16).ok());
            Some(byte.map_or_else(|| word.replace('▁', " ").into_bytes(), |byte| vec![byte]))
        };
        let mut numbers = HashMap::new();
        for (word, number) in json["model"]["vocab"].object().ok_or_else(bad)? {
            numbers.insert(word.as_str(), number.number().ok_or_else(bad)? as u32);
        }
        let mut marks = HashMap::new();
        for mark in json["added_tokens"].list() {
            let (Some(name), Some(number)) = (mark["content"].text(), mark["id"].number()) else {
                return Err(bad().into());
            };
            marks.insert(name.to_string(), number as u32);
        }

        let mut glue = HashMap::new();
        for (rank, pair) in json["model"]["merges"].list().iter().enumerate() {
            let [left, right] = pair.list() else { return Err(bad().into()) };
            let [left, right] = [left, right].map(|word| word.text().unwrap_or(""));
            let number = |word: &str| numbers.get(word).copied().ok_or_else(bad);
            glue.insert((number(left)?, number(right)?), (rank as u32, number(&[left, right].concat())?));
        }

        let mut letters = [0; 256];
        for byte in 0..=255u8 {
            let name = if whole { format!("<0x{byte:02X}>") } else { seen[byte as usize].to_string() };
            letters[byte as usize] = *numbers.get(&name[..]).ok_or_else(bad)?;
        }
        let (mut characters, mut bonds) = (HashMap::new(), HashSet::new());
        for (word, &number) in numbers.iter().filter(|_| whole) {
            let word: Vec<char> = word.chars().map(|c| if c == '▁' { ' ' } else { c }).collect();
            if let [one] = word[..] {
                characters.insert(one, number);
            }
            bonds.extend(word.windows(2).map(|two| (two[0], two[1])));
        }
        let count = numbers.values().chain(marks.values()).max().map_or(0, |&n| n as usize + 1);
        let mut bytes = vec![vec![]; count];
        for (word, number) in numbers {
            bytes[number as usize] = spell(word).ok_or_else(bad)?;
        }
        for (name, &number) in &marks {
            bytes[number as usize] = name.clone().into_bytes();
        }
        Ok(Words { bytes, letters, characters, bonds, glue, marks })
    }

    pub fn has(&self, name: &str) -> bool {
        self.marks.contains_key(name)
    }

    pub fn mark(&self, name: &str) -> u32 {
        *self.marks.get(name).unwrap_or_else(|| panic!("the tokenizer has no {name}"))
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if !self.characters.is_empty() {
            let text = &text.replace('▁', " "); // the tokenizer cannot tell them apart
            return self.loose(text).into_iter().flat_map(|piece| self.glue_together(piece)).collect();
        }
        // An accented letter can be stored as one character or as two: always use one.
        let text = NSString::from_str(text).precomposedStringWithCanonicalMapping().to_string();
        pieces(&text).into_iter().flat_map(|piece| self.glue_together(piece)).collect()
    }

    /// Cut a text wherever nothing could be glued anyway. This tokenizer has no rules for words, and to look for the
    /// best pair in a whole page again and again would take long. Digits are marks of their own: they stay alone.
    fn loose<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let (mut pieces, mut start, mut before) = (vec![], 0, None);
        for (at, c) in text.char_indices() {
            if let Some(before) = before.replace(c)
                && (before.is_ascii_digit() || c.is_ascii_digit() || !self.bonds.contains(&(before, c)))
            {
                pieces.push(&text[start..at]);
                start = at;
            }
        }
        pieces.push(&text[start..]);
        pieces
    }

    /// A character that has a number of its own is one token at first, any other as many as it has bytes.
    fn start(&self, c: char) -> Vec<u32> {
        let bytes = |c: char| c.to_string().bytes().map(|b| self.letters[b as usize]).collect();
        self.characters.get(&c).map_or_else(|| bytes(c), |&number| vec![number])
    }

    /// Start from single bytes. Again and again, glue the pair that comes first in the list.
    fn glue_together(&self, piece: &str) -> Vec<u32> {
        let mut tokens: Vec<u32> = piece.chars().flat_map(|c| self.start(c)).collect();
        loop {
            let pairs = tokens.windows(2).enumerate();
            let known = pairs.filter_map(|(i, pair)| Some((self.glue.get(&(pair[0], pair[1]))?, i)));
            let Some((&(_, whole), i)) = known.min() else { return tokens };
            tokens.splice(i..i + 2, [whole]);
        }
    }

    /// Bytes, not text: one Chinese character may be spread over two tokens.
    pub fn decode(&self, tokens: &[u32]) -> Vec<u8> {
        tokens.iter().filter_map(|&t| self.bytes.get(t as usize)).flatten().copied().collect()
    }
}

/// The character that stands for each byte: itself if it can be seen, otherwise one from 256 on.
fn visible() -> Vec<char> {
    let mut spare = 256..;
    let seen = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    (0..256).map(|b| if seen(b) { b } else { spare.next().unwrap() }).filter_map(char::from_u32).collect()
}

/// Cut text into words, single digits, punctuation and spaces. Pairs are only glued inside a
/// piece. The rules are those of the model's own tokenizer, tried from top to bottom.
pub fn pieces(text: &str) -> Vec<&str> {
    let letter = |c: char| c.is_alphabetic() && !c.is_numeric();
    let line = |c: char| c == '\r' || c == '\n';
    let sign = |c: char| !c.is_whitespace() && !letter(c) && !c.is_numeric();

    let mut pieces = vec![];
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let after = &rest[first.len_utf8()..];
        let run = |text: &str, wanted: &dyn Fn(char) -> bool| text.find(|c| !wanted(c)).unwrap_or(text.len());
        let short = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .into_iter()
            .find(|s| rest.get(..s.len()).is_some_and(|start| start.eq_ignore_ascii_case(s)));
        let spaces = run(rest, &char::is_whitespace);

        let length = if let Some(short) = short {
            short.len()
        } else if letter(first) {
            run(rest, &letter)
        } else if !line(first) && !first.is_numeric() && after.starts_with(letter) {
            first.len_utf8() + run(after, &letter) // a word takes one space or sign before it along
        } else if first.is_numeric() {
            first.len_utf8()
        } else if sign(first) || first == ' ' && after.starts_with(sign) {
            let signs = first.len_utf8() + run(after, &sign);
            signs + run(&rest[signs..], &line)
        } else if let Some(last) = rest[..spaces].rfind(line) {
            last + 1
        } else if spaces == rest.len() {
            spaces
        } else {
            // Leave the last space to the word that follows.
            let last = rest[..spaces].char_indices().last().map_or(0, |(i, _)| i);
            if last == 0 { spaces } else { last }
        };
        let (piece, tail) = rest.split_at(length);
        pieces.push(piece);
        rest = tail;
    }
    pieces
}
