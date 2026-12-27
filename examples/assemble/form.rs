//! What can be counted in a poem without understanding it.

use crate::Lab;
use crate::json::num;
use std::collections::{HashMap, HashSet};

pub struct Ruler {
    pub comma: u32,
    pub stop: u32,
    /// Every two neighbours inside a line of a training poem.
    pairs: HashSet<(u32, u32)>,
}

/// Counts over many poems.
pub struct Counts {
    pub poems: usize,
    pub regular: usize,
    json: String,
}

impl Ruler {
    pub fn new(lab: &Lab) -> Ruler {
        let (comma, stop) = (lab.encode("，")[0], lab.encode("。")[0]);
        let mut pairs = HashSet::new();
        for poem in &lab.poems {
            for line in poem.split(|&c| c == comma || c == stop) {
                pairs.extend(line.windows(2).map(|p| (p[0], p[1])));
            }
        }
        Ruler { comma, stop, pairs }
    }

    pub fn is_mark(&self, c: u32) -> bool {
        c == self.comma || c == self.stop
    }

    /// The length of the lines, if the poem has the shape of the training poems: all lines five or all
    /// seven characters long, comma and full stop in turn, an even number of lines, a full stop at the end.
    pub fn regular(&self, poem: &[u32]) -> Option<usize> {
        let length = poem.iter().position(|&c| self.is_mark(c))?;
        let whole = [5, 7].contains(&length) && poem.len().is_multiple_of(2 * (length + 1));
        let fits = |(i, &c): (usize, &u32)| match i % (2 * (length + 1)) {
            at if at == length => c == self.comma,
            at if at == 2 * length + 1 => c == self.stop,
            _ => !self.is_mark(c),
        };
        (whole && poem.iter().enumerate().all(fits)).then_some(length)
    }

    pub fn count(&self, poems: &[Vec<u32>]) -> Counts {
        let mut lengths: HashMap<usize, usize> = HashMap::new();
        let (mut regular, mut five, mut again, mut chars, mut known, mut pairs) = (0, 0, 0, 0, 0, 0);
        let (mut twins, mut ended) = (0, 0);
        for poem in poems {
            regular += usize::from(self.regular(poem).is_some());
            five += usize::from(self.regular(poem) == Some(5));
            ended += usize::from(poem.len() < 64);
            let mut seen = HashSet::new();
            for line in poem.split(|&c| self.is_mark(c)) {
                *lengths.entry(line.len().min(15)).or_default() += 1;
                again += line.iter().filter(|&&c| !seen.insert(c)).count();
                chars += line.len();
                known += line.windows(2).filter(|p| self.pairs.contains(&(p[0], p[1]))).count();
                twins += line.windows(2).filter(|p| p[0] == p[1]).count();
                pairs += line.len().saturating_sub(1);
            }
            // The full stop at the end leaves an empty piece behind it.
            if poem.last().is_some_and(|&c| self.is_mark(c)) {
                *lengths.get_mut(&0).unwrap() -= 1;
            }
        }
        let lengths: Vec<String> =
            (0..16).map(|n| lengths.get(&n).copied().unwrap_or(0).to_string()).collect();
        let share = |part: usize, whole: usize| num(part as f64 / whole.max(1) as f64);
        let json = format!(
            "{{\"poems\":{},\"regular\":{regular},\"regular_with_5\":{five},\"stopped_by_itself\":{ended},\
             \"characters\":{chars},\"seen_before_in_the_poem\":{},\"pairs_known_from_training\":{},\
             \"same_character_twice_in_a_row\":{},\"lines_by_length_0_to_15_or_more\":[{}]}}",
            poems.len(),
            share(again, chars),
            share(known, pairs),
            share(twins, pairs),
            lengths.join(",")
        );
        Counts { poems: poems.len(), regular, json }
    }
}

impl Counts {
    pub fn json(&self) -> &str {
        &self.json
    }

    pub fn share(&self) -> f64 {
        self.regular as f64 / self.poems as f64
    }
}
