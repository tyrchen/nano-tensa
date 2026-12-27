//! What the scheduler does with the 48 visitors, counted in passes and tokens, on the machine without a model. A count
//! does not depend on how fast anything is, and it comes out the same every time.

use crate::machine::Machine;
use crate::visitors::Visitor;
use nano_tensa::serve::{Scheduler, Settings};
use std::collections::HashMap;

/// So many at a time. More would make every way look the same here: 48 visitors are not many.
const PEOPLE: usize = 16;
const PLAIN: Settings =
    Settings { people: PEOPLE, rows: 1 << 20, guesses: 0, keep: false, together: false, ends: vec![] };

#[derive(Default)]
pub struct Count {
    pub passes: usize,
    /// Tokens that were read, whether they were asked, said, or read a second time.
    pub tokens: usize,
    /// Passes from coming to the first token, and tokens in passes that somebody who was writing had to sit through.
    pub first: Vec<usize>,
    pub largest: usize,
    pub known: usize,
    pub gave_back: usize,
    pub blocks: usize,
}

pub fn run(settings: Settings, blocks: usize, visitors: &[Visitor]) -> Count {
    let (mut scheduler, mut machine) = (Scheduler::new(settings, blocks), Machine::new(blocks, 1000));
    let (mut count, mut left, mut came) = (Count::default(), visitors.iter().peekable(), HashMap::new());
    let mut now = 0;
    loop {
        while let Some(visitor) = left.next_if(|visitor| visitor.at <= now) {
            came.insert(scheduler.join(visitor.request.clone()).unwrap(), visitor.at);
        }
        if scheduler.is_empty() {
            let Some(next) = left.peek() else { break };
            now = next.at; // nobody is there: no pass
            continue;
        }
        let inside: Vec<u64> = scheduler.people.iter().map(|person| person.id).collect();
        let pass = scheduler.plan();
        let outside = |id: &&u64| scheduler.line.iter().any(|person| person.id == **id);
        count.gave_back += inside.iter().filter(outside).count();
        let tokens: usize = pass.iter().map(|piece| piece.tokens.len()).sum();
        if scheduler.people.iter().any(|person| person.unread() == 1) {
            count.largest = count.largest.max(tokens);
        }
        count.blocks = count.blocks.max(blocks - scheduler.blocks.unused());
        (count.passes, count.tokens, now) = (count.passes + 1, count.tokens + tokens, now + 1);
        let numbers = machine.compute(&pass);
        for news in machine.learn(&mut scheduler, &pass, &numbers) {
            if let Some(at) = came.remove(&news.id) {
                count.first.push(now - at);
                count.known += news.known;
            }
        }
    }
    count.first.sort();
    count
}

/// The usual picture of a batch: a rectangle. Every question is filled up to the longest one, and every answer goes on
/// until the longest one is done. Returns its cells, and how many of them are of use.
fn rectangles(visitors: &[Visitor]) -> [usize; 2] {
    let longest = |group: &[Visitor], of: fn(&Visitor) -> usize| group.iter().map(of).max().unwrap();
    let cells = |group: &[Visitor]| {
        group.len() * (longest(group, |v| v.request.text.len()) + longest(group, |v| v.request.room) - 1)
    };
    let useful = visitors.iter().map(|v| v.request.text.len() + v.request.room - 1).sum();
    [visitors.chunks(PEOPLE).map(cells).sum(), useful]
}

/// Name, title, what the scheduler is told, blocks of memory.
pub type Way = (&'static str, &'static str, Settings, usize);

pub fn ways() -> Vec<Way> {
    vec![
        ("one after the other", "一个一个来", Settings { people: 1, ..PLAIN }, 1000),
        ("in groups, wait for the longest", "一批一批,等最长的", Settings { together: true, ..PLAIN }, 1000),
        ("come and go after every pass", "随到随走", PLAIN, 1000),
        ("read long questions in slices", "长问题切开读", Settings { rows: 128, ..PLAIN }, 1000),
        ("keep beginnings", "记住开头", Settings { rows: 128, keep: true, ..PLAIN }, 1000),
        (
            "the same with memory for 2,048 tokens",
            "同上,只有 32 块",
            Settings { rows: 128, keep: true, ..PLAIN },
            32,
        ),
    ]
}

pub fn ladder(visitors: &[Visitor]) -> String {
    let [cells, useful] = rectangles(visitors);
    println!("\n48 个人,同时最多 {PEOPLE} 个。摆成长方形要算 {cells} 格,有用的 {useful} 格");
    println!(
        "  趟数   读过的 token   等第一个字(中间/最久,趟)   写字的人陪过的最长一趟   认得的   让出来过   用过几块"
    );
    let mut rows = vec![];
    for (name, title, settings, blocks) in ways() {
        let limit = settings.rows;
        let c = run(settings, blocks, visitors);
        let (middle, worst) = (c.first[c.first.len() / 2], c.first[c.first.len() - 1]);
        println!(
            "  {:>4} {:>10} {middle:>10} / {worst:<6} {:>12} {:>12} {:>6} {:>8}   {title}",
            c.passes, c.tokens, c.largest, c.known, c.gave_back, c.blocks
        );
        rows.push(format!(
            "{{\"way\":{name:?},\"most_tokens_in_a_pass\":{},\"blocks\":{blocks},\"passes\":{},\"tokens_read\":{},\"passes_to_first_token\":{:?},\"largest_pass_while_somebody_writes\":{},\"tokens_known\":{},\"gave_memory_back\":{},\"most_blocks_used\":{}}}",
            if limit > 1 << 16 { "null".into() } else { limit.to_string() },
            c.passes, c.tokens, c.first, c.largest, c.known, c.gave_back, c.blocks
        ));
    }
    format!(
        "\"people_at_most\":{PEOPLE},\"rectangle_cells\":{cells},\"rectangle_cells_of_use\":{useful},\"ways\":[\n{}]",
        rows.join(",\n")
    )
}
