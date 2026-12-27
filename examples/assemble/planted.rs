//! Mistakes planted in the KV cache. None of them stops the program. What does each one write, and which
//! check notices it?

use crate::Lab;
use crate::form::Ruler;
use crate::json::{lines, num};
use crate::open::{Bug, How, WHOLE, exam, forward, same_as_the_engine, scores, write_many};
use nano_tensa::data::END;
use nano_tensa::model::{Cache, Model};
use nano_tensa::tape::Tape;
use nano_tensa::train::TEMPERATURE;
use std::io;

/// Of two scores: more than rounding.
const DIFFERENT: f32 = 0.001;

/// The scores after every character, the way writing gets them: the opening at once, then one by one.
/// For the swap a second text is read beside the first.
fn step_by_step(lab: &Lab, model: &Model, how: &How, text: &[u32], opening: usize) -> Vec<Vec<f32>> {
    let mut cache: Cache = vec![None; model.config.layers];
    let mut rows = vec![];
    let mut start = 0;
    let mut read = |new: &[u32], start: usize| -> Vec<Vec<f32>> {
        let mut tape = Tape::new(&lab.gpu);
        let out = forward(&mut tape, model, how, (&lab.gpu.ids(new), 1), start, Some(&mut cache), None);
        lab.gpu.read(&tape.value(out)).chunks(model.config.vocab).map(<[f32]>::to_vec).collect()
    };
    rows.extend(read(&text[..opening], 0));
    start += opening;
    if how.bug == Bug::ReadTwice {
        *rows.last_mut().unwrap() = read(&text[opening - 1..opening], start).remove(0);
        start += 1;
    }
    for i in opening..text.len() {
        if start < model.config.context {
            rows.push(read(&text[i..i + 1], start).remove(0));
            start += 1;
        }
    }
    rows
}

/// The largest difference between two rows of scores.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

pub fn planted(lab: &Lab) -> io::Result<()> {
    let model = lab.trained();
    same_as_the_engine(lab, &model);
    let (gpu, ruler) = (&lab.gpu, Ruler::new(lab));
    let bug = |bug| How { bug, ..WHOLE };
    let plans = [
        ("no mistake", WHOLE),
        ("places do not advance", bug(Bug::PlaceStuck)),
        ("mask does not advance", bug(Bug::MaskStuck)),
        ("mask forgotten", How { mask: false, ..WHOLE }),
        ("new characters not stored", bug(Bug::NotStored)),
        ("last character of the opening read twice", bug(Bug::ReadTwice)),
        ("caches of two poems swapped", bug(Bug::Swapped)),
    ];
    // Two poems at a time; the swap needs a neighbour. Every other row has the opening of the film.
    let pair = ["春风", "战马"].map(|o| lab.encode(o));
    let seeds: Vec<u64> = (1..=lab.many(100) as u64).collect();
    let real = &lab.held_out[..lab.many(50)];
    let mut rows = vec![];
    let mut right: Vec<Vec<u32>> = vec![];
    for (name, how) in plans {
        let mut poems: Vec<Vec<u32>> = vec![];
        for seed in &seeds {
            poems.extend(write_many(gpu, &model, &how, &pair, TEMPERATURE, &[*seed, *seed], true));
        }
        if name == "no mistake" {
            right = poems.clone();
        }
        let same = poems.iter().zip(&right).filter(|(a, b)| a == b).count();
        let counts = ruler.count(&poems);

        // Would a reader notice? The sound engine reads the text: how surprised is it per character?
        let texts: Vec<Vec<u32>> = poems.iter().filter(|p| p.len() > 2).cloned().collect();
        let surprise = exam(gpu, &model, &WHOLE, &texts);

        // Check 1: one pass over whole texts, no cache, against the engine.
        let mut one_pass = 0.0f32;
        // Check 2 and 3: the first step after the opening, and all steps, against one pass.
        let (mut first_step, mut any_step, mut first_bad) = (0.0f32, 0.0f32, vec![]);
        for poem in real {
            let text = [&[END], &poem[..poem.len() - 1]].concat();
            let truth = scores(gpu, &model, &WHOLE, &text);
            one_pass = one_pass.max(apart(&scores(gpu, &model, &how, &text), &truth));
            let truth: Vec<&[f32]> = truth.chunks(model.config.vocab).collect();
            let steps = step_by_step(lab, &model, &how, &text, 3);
            let gaps: Vec<f32> = steps.iter().zip(&truth).map(|(a, b)| apart(a, b)).collect();
            first_step = first_step.max(gaps[2]);
            any_step = any_step.max(gaps.iter().copied().fold(0.0, f32::max));
            first_bad.push(gaps.iter().position(|&g| g > DIFFERENT));
        }
        first_bad.sort();
        // Check 4: change the last character; nothing before it may change.
        let mut peeking = 0.0f32;
        for poem in real {
            let mut text = [&[END], &poem[..8]].concat();
            let before = scores(gpu, &model, &how, &text);
            text[8] = poem[8] % 4095 + 1;
            let after = scores(gpu, &model, &how, &text);
            peeking = peeking.max(apart(&before[..8 * model.config.vocab], &after[..8 * model.config.vocab]));
        }
        // Check 5: a poem written beside another must be the poem written alone.
        let mut alone = 0;
        for (i, seed) in seeds.iter().enumerate().take(lab.many(20)) {
            let single = write_many(gpu, &model, &how, &pair[..1], TEMPERATURE, &[*seed], false_swap(&how));
            alone += usize::from(single[0] == poems[2 * i]);
        }
        let first: Vec<String> = poems
            .chunks(2)
            .take(8)
            .map(|p| format!("[{:?},{:?}]", lab.vocab.decode(&p[0]), lab.vocab.decode(&p[1])))
            .collect();
        println!(
            "{name:<42} one pass {one_pass:<8.4} first step {first_step:<8.4} all steps {any_step:<8.4} peeking {peeking:<8.4} same poems {same}/{} surprise {surprise:.2} regular {:.0}%\n    {}",
            poems.len(),
            100.0 * counts.share(),
            first[0]
        );
        let caught = |yes: bool| if yes { "caught" } else { "passes" };
        rows.push(format!(
            "{{\"mistake\":{name:?},\n\"checks\":{{\"one pass over the whole text\":{:?},\"first step after the opening\":{:?},\"every step against one pass\":{:?},\"changing a later character\":{:?},\"alone and beside another\":{:?}}},\n\
             \"largest_difference_of_scores\":{{\"one_pass\":{},\"first_step\":{},\"every_step\":{},\"later_character\":{}}},\n\
             \"alone_same_of_20\":{alone},\"poems_same_as_without_the_mistake\":{same},\"of\":{},\"mean_surprise_of_the_sound_engine\":{},\"median_first_wrong_place\":{},\n\"count\":{},\n\"poems_two_at_a_time_seed_1_to_8\":{}}}",
            caught(one_pass > DIFFERENT),
            caught(first_step > DIFFERENT),
            caught(any_step > DIFFERENT),
            caught(peeking > DIFFERENT),
            caught(alone < lab.many(20)),
            num(one_pass as f64), num(first_step as f64), num(any_step as f64), num(peeking as f64),
            poems.len(),
            num(surprise),
            first_bad[first_bad.len() / 2].map_or("null".to_string(), |p| p.to_string()),
            counts.json(),
            lines(&first)
        ));
    }
    let real_surprise = exam(gpu, &model, &WHOLE, &lab.held_out);
    lab.save(
        "planted.json",
        &format!(
            "{{\"temperature\":{TEMPERATURE},\"openings\":[\"春风\",\"战马\"],\"different_means_more_than\":{DIFFERENT},\"mean_surprise_of_held_out_poems\":{},\n\"mistakes\":{}}}\n",
            num(real_surprise),
            lines(&rows)
        ),
    )
}

/// A single poem has no neighbour to swap with, and half a cache of one is no cache at all.
fn false_swap(how: &How) -> bool {
    how.bug != Bug::Swapped
}
