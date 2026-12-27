//! Does everybody hear what they would hear alone? On the real model, with everything at once: people who come and go,
//! questions in slices, shared beginnings, guesses, and so little memory that some have to give theirs back. Then
//! mistakes are planted between the scheduler and the GPU, and somebody must hear the difference.

use crate::machine::Machine;
use crate::visitors::Visitor;
use nano_tensa::crowd::{Engine, forward};
use nano_tensa::data::Rng;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::serve::{News, Piece, Scheduler, Settings};
use nano_tensa::write::{pick, write};
use std::collections::HashMap;

const EVERYTHING: Settings =
    Settings { people: 16, rows: 128, guesses: 4, keep: true, together: false, ends: vec![] };
const BLOCKS: usize = 28;

/// The likeliest tokens with their scores: enough to see how close a choice was, and how far the scores moved.
type Best = Vec<(u32, f32)>;

fn best(scores: &[f32]) -> Best {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    let better = |a: &u32, b: &u32| scores[*b as usize].total_cmp(&scores[*a as usize]).then(a.cmp(b));
    order.select_nth_unstable_by(20, better);
    order.truncate(20);
    order.sort_by(better);
    order.into_iter().map(|id| (id, scores[id as usize])).collect()
}

/// A visitor alone, with the plain loop of write.rs: for every token of the answer, the best ones.
fn alone(gpu: &Gpu, model: &Model, visitor: &Visitor) -> Vec<Best> {
    let mut all = vec![];
    write(gpu, model, &visitor.request.text, visitor.request.room, |scores| {
        all.push(best(scores));
        Some(pick(scores, 0.0, &mut Rng(0)))
    });
    all
}

/// Let everybody in at their time and run until all have gone. `compute` does a pass.
fn all(
    scheduler: &mut Scheduler,
    visitors: &[Visitor],
    mut compute: impl FnMut(&mut Scheduler, Vec<Piece>) -> Vec<News>,
) -> (Vec<Vec<u32>>, usize) {
    let (mut answers, mut gave_back) = (vec![vec![]; visitors.len()], 0);
    let mut left = visitors.iter().peekable();
    for now in 0..20_000 {
        while let Some(visitor) = left.next_if(|visitor| visitor.at <= now) {
            scheduler.join(visitor.request.clone()).unwrap();
        }
        let inside: Vec<u64> = scheduler.people.iter().map(|person| person.id).collect();
        let pass = scheduler.plan();
        gave_back += inside.iter().filter(|id| scheduler.line.iter().any(|person| person.id == **id)).count();
        for news in compute(scheduler, pass) {
            answers[news.id as usize - 1].extend(news.tokens);
        }
        if left.peek().is_none() && scheduler.is_empty() {
            break;
        }
    }
    (answers, gave_back)
}

/// Returns what goes into film/serve-check.json.
pub fn check(gpu: &Gpu, model: &Model, weights: &str, visitors: &[Visitor]) -> String {
    let alone: Vec<Vec<Best>> = visitors.iter().map(|visitor| alone(gpu, model, visitor)).collect();
    let mut engine = Engine::new(gpu, model, EVERYTHING, BLOCKS);
    let vocab = model.config.vocab;
    // The scores of everybody at every place where the text is still the same, against those they get alone.
    let (mut furthest, mut compared) = (0.0f32, 0);
    let mut said: HashMap<u64, Vec<u32>> = HashMap::new();
    let mut scheduler = std::mem::replace(&mut engine.scheduler, Scheduler::new(EVERYTHING, 1));
    let (answers, gave_back) = all(&mut scheduler, visitors, |scheduler, pass| {
        let scores =
            forward(gpu, model, &engine.memory, &pass).map(|scores| gpu.read(&scores)).unwrap_or_default();
        gpu.wait();
        for piece in pass.iter().filter(|piece| piece.wanted > 0) {
            let (who, asked) = (piece.id as usize - 1, visitors[piece.id as usize - 1].request.text.len());
            let end = piece.start + piece.tokens.len();
            let before = said.entry(piece.id).or_default().clone();
            let text = [&before[..], &piece.tokens[piece.tokens.len() - piece.guesses..]].concat();
            for i in 0..piece.wanted {
                let at = end - piece.wanted + i + 1 - asked; // the number of the token that comes next
                let same = |n: usize| alone[who].get(n).is_some_and(|best| best[0].0 == text[n]);
                if at >= alone[who].len() || !(0..at).all(same) {
                    break;
                }
                for &(id, score) in &alone[who][at] {
                    furthest = furthest.max((scores[(piece.scores + i) * vocab + id as usize] - score).abs());
                }
                compared += 1;
            }
        }
        let news = scheduler.learn(&pass, |row, temperature, rng| {
            pick(&scores[row * vocab..(row + 1) * vocab], temperature, rng)
        });
        for news in &news {
            said.entry(news.id).or_default().extend(&news.tokens);
        }
        news
    });
    let (mut same, mut tokens, mut parted) = (0, 0, vec![]);
    for (who, (answer, alone)) in answers.iter().zip(&alone).enumerate() {
        assert_eq!(answer.len(), alone.len());
        let agree = answer.iter().zip(alone).take_while(|(token, best)| **token == best[0].0).count();
        tokens += agree;
        if agree == answer.len() {
            same += 1;
        } else {
            let gap = alone[agree][0].1 - alone[agree][1].1;
            // The rule: two scores that are closer than twice what rounding moves a score may change places.
            assert!(
                gap <= 2.0 * furthest,
                "visitor {who} parts at {agree}, where the choice was not close: {gap}"
            );
            parted.push(format!(
                "{{\"visitor\":{who},\"after_tokens\":{agree},\"of\":{},\"gap_alone\":{gap:e}}}",
                answer.len()
            ));
        }
    }
    // How many choices were that close at all, whether they changed or not?
    let choices: Vec<f32> = alone.iter().flatten().map(|best| best[0].1 - best[1].1).collect();
    let close = choices.iter().filter(|gap| **gap <= 2.0 * furthest).count();
    println!(
        "  {weights}:{} 个人,{same} 个人的答案一字不差;{} 个 token 里前后一样的 {tokens} 个;让出过内存 {gave_back} 次",
        visitors.len(),
        choices.len()
    );
    println!(
        "  分数最多差 {furthest:.2e}(比了 {compared} 个位置,每个位置最好的 20 个);头两名差得比它的两倍还近的有 {close} 处;分开的:{parted:?}"
    );
    format!(
        "{{\"weights\":{weights:?},\"visitors\":{},\"same_answer\":{same},\"tokens\":{},\"tokens_before_parting\":{tokens},\"gave_memory_back\":{gave_back},\"places_compared\":{compared},\"largest_difference_of_a_score\":{furthest:e},\"close_choices\":{close},\"parted\":[{}]}}",
        visitors.len(),
        choices.len(),
        parted.join(",")
    )
}

// ---------- planted mistakes ----------

/// A mistake may spoil the pass, or the books of the scheduler. Returns whether there was anything to spoil.
type Spoil = fn(&mut Scheduler, &mut Vec<Piece>) -> bool;

#[derive(Clone, Copy, PartialEq)]
enum When {
    BeforeThePass,
    AfterThePass,
    /// While the guesses are looked at.
    Choosing,
}
use When::{AfterThePass, BeforeThePass, Choosing};

fn nothing(_: &mut Scheduler, _: &mut Vec<Piece>) -> bool {
    false
}

const MISTAKES: [(&str, Spoil, When); 6] = [
    (
        "读了别人的缓存:两个人的第一块弄反",
        |_, pass| {
            let [one, two, ..] = &mut pass[..] else { return false };
            let differ = one.blocks[0] != two.blocks[0];
            std::mem::swap(&mut one.blocks[0], &mut two.blocks[0]);
            differ
        },
        BeforeThePass,
    ),
    (
        "后来的人位置差一个",
        |_, pass| {
            // Whoever joins others who are writing already.
            let late = pass.iter().any(|piece| piece.wanted > 0);
            let new = pass.iter_mut().find(|piece| late && piece.start == 0 && piece.tokens.len() > 1);
            new.map(|piece| {
                piece.start = 1;
                piece.blocks.push(piece.blocks[0]); // a place behind the last block, if it was full
            })
            .is_some()
        },
        BeforeThePass,
    ),
    (
        "开头的块还有人在用,就给了别人",
        |scheduler, pass| {
            let mut spoiled = false;
            // Whoever has found a beginning forgets to say that they use it.
            for piece in
                pass.iter().filter(|piece| piece.start > 0 && piece.tokens.len() > 1 && piece.wanted == 0)
            {
                scheduler.blocks.users[piece.blocks[0]] = 0;
                spoiled = true;
            }
            // Giving it back twice must not count below nobody.
            scheduler.blocks.users.iter_mut().filter(|users| **users > 1 << 32).for_each(|users| *users = 0);
            spoiled
        },
        BeforeThePass,
    ),
    ("多收了一个猜错的", nothing, Choosing),
    (
        "两个人的分数拿反",
        |_, pass| {
            let mut writing: Vec<&mut Piece> = pass.iter_mut().filter(|piece| piece.wanted == 1).collect();
            let [one, two, ..] = &mut writing[..] else { return false };
            std::mem::swap(&mut one.scores, &mut two.scores);
            true
        },
        AfterThePass,
    ),
    (
        "读长问题的时候漏了一个字",
        |_, pass| {
            let long = pass.iter_mut().find(|piece| piece.tokens.len() > 1 && piece.wanted == 0);
            long.map(|piece| *piece.tokens.last_mut().unwrap() = 0).is_some()
        },
        BeforeThePass,
    ),
];

/// The first guess that is wrong is taken for right; after that everything is as it should be.
fn one_too_many(pass: &[Piece], row: usize, choose: &dyn Fn(usize) -> u32) -> u32 {
    let piece = pass.iter().find(|piece| (piece.scores..piece.scores + piece.wanted).contains(&row)).unwrap();
    let guesses = &piece.tokens[piece.tokens.len() - piece.guesses..];
    let at = row - piece.scores;
    let right = (0..at).all(|i| choose(piece.scores + i) == guesses[i]);
    if at < guesses.len() && right { guesses[at] } else { choose(row) }
}

/// For every mistake, how many people hear something else: on the paper machine, and on the real model.
pub fn planted(gpu: &Gpu, model: &Model, visitors: &[Visitor]) -> String {
    let few = &visitors[..16];
    let mut rows = vec![];
    let mut right: [Vec<Vec<u32>>; 2] = [vec![], vec![]];
    let vocab = model.config.vocab;
    for (name, spoil, when) in std::iter::once(("没有种错", nothing as Spoil, Choosing)).chain(MISTAKES) {
        let too_many = when == Choosing && name != "没有种错";
        let mut counts = [[0; 2]; 2];
        for (real, right) in right.iter_mut().enumerate() {
            let visitors = if real == 1 { few } else { visitors };
            let mut machine = Machine::new(BLOCKS, 4);
            let mut engine = Engine::new(gpu, model, EVERYTHING, BLOCKS);
            let mut scheduler = std::mem::replace(&mut engine.scheduler, Scheduler::new(EVERYTHING, 1));
            let mut spoiled = 0;
            let (answers, _) = all(&mut scheduler, visitors, |scheduler, mut pass| {
                if when == BeforeThePass {
                    spoiled += usize::from(spoil(scheduler, &mut pass));
                }
                if real == 0 {
                    let numbers = machine.compute(&pass);
                    if when == AfterThePass {
                        spoil(scheduler, &mut pass);
                    }
                    return scheduler.learn(&pass, |row, _, _| {
                        let choose = |row: usize| machine.choose(numbers[row], 0.0, &mut Rng(0));
                        if too_many { one_too_many(&pass, row, &choose) } else { choose(row) }
                    });
                }
                let scores = forward(gpu, model, &engine.memory, &pass)
                    .map(|scores| gpu.read(&scores))
                    .unwrap_or_default();
                gpu.wait();
                if when == AfterThePass {
                    spoiled += usize::from(spoil(scheduler, &mut pass));
                }
                scheduler.learn(&pass, |row, _, _| {
                    let choose = |row: usize| pick(&scores[row * vocab..(row + 1) * vocab], 0.0, &mut Rng(0));
                    if too_many { one_too_many(&pass, row, &choose) } else { choose(row) }
                })
            });
            if right.is_empty() {
                *right = answers.clone();
            }
            counts[real] = [answers.iter().zip(right.iter()).filter(|(a, b)| a != b).count(), spoiled];
        }
        let [[paper, _], [real, spoiled]] = counts;
        println!(
            "  {name}:纸上的机器 {paper} / {} 个人听到了别的,真的模型 {real} / {} 个(动了 {spoiled} 趟)",
            visitors.len(),
            few.len()
        );
        if right[0].len() == visitors.len() && name != "没有种错" {
            assert!(paper > 0 && real > 0, "not caught: {name}");
            rows.push(format!("{{\"mistake\":{name:?},\"wrong_on_paper\":{paper},\"of\":{},\"wrong_on_the_model\":{real},\"of_the_first\":{}}}", visitors.len(), few.len()));
        }
    }
    rows.join(",\n")
}
