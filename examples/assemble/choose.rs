//! Choosing a character: the probabilities at every step of one poem, and the same opening again and again
//! at several temperatures.

use crate::Lab;
use crate::form::Ruler;
use crate::json::{lines, num};
use crate::open::{WHOLE, same_as_the_engine, scores, write_many};
use nano_tensa::data::{END, Rng};
use nano_tensa::train::{OPENING, SEED, TEMPERATURE};
use nano_tensa::write::{probabilities, write_poem};
use std::collections::HashMap;
use std::io;

const TEMPERATURES: [f32; 7] = [0.0, 0.2, 0.5, 0.8, 1.0, 1.2, 2.0];

pub fn choose(lab: &Lab) -> io::Result<()> {
    let model = lab.trained();
    same_as_the_engine(lab, &model);
    let (gpu, ruler) = (&lab.gpu, Ruler::new(lab));
    let show = |id: u32| if id == END { "(end)".to_string() } else { lab.vocab.decode(&[id]) };

    // One poem, the one of episode 1: what the model thought before every character.
    let poem = write_poem(gpu, &model, &lab.encode(OPENING), TEMPERATURE, &mut Rng(SEED), |_| ());
    let text = [&[END], &poem[..]].concat();
    let all = scores(gpu, &model, &WHOLE, &text);
    let mut steps = vec![];
    for (i, row) in all.chunks(model.config.vocab).enumerate() {
        let taken = text.get(i + 1).copied().unwrap_or(END);
        let plain = probabilities(row, 1.0);
        let used = probabilities(row, TEMPERATURE);
        let mut order: Vec<usize> = (0..plain.len()).collect();
        order.sort_by(|&a, &b| plain[b].total_cmp(&plain[a]));
        let rank = order.iter().position(|&id| id == taken as usize).unwrap() + 1;
        // How many characters it takes to cover nine tenths of the probability.
        let mut sum = 0.0;
        let nine = order.iter().take_while(|&&id| {
            let before = sum;
            sum += used[id];
            before < 0.9
        });
        let nine = nine.count();
        let doubt: f64 = plain.iter().filter(|&&p| p > 0.0).map(|&p| -(p as f64) * (p as f64).ln()).sum();
        let top: Vec<String> = order[..10]
            .iter()
            .map(|&id| format!("[{:?},{},{}]", show(id as u32), num(plain[id] as f64), num(used[id] as f64)))
            .collect();
        steps.push(format!(
            "{{\"place\":{i},\"after\":{:?},\"given\":{},\"taken\":{:?},\"rank\":{rank},\"p\":{},\"p_at_temperature\":{},\"characters_for_90_percent_at_temperature\":{nine},\"entropy\":{},\"top_char_p_p_at_temperature\":[{}]}}",
            if i == 0 { "(start)".to_string() } else { show(text[i]) },
            i < lab.encode(OPENING).len(),
            show(taken),
            num(plain[taken as usize] as f64),
            num(used[taken as usize] as f64),
            num(doubt),
            top.join(",")
        ));
    }
    println!("{}", lab.vocab.decode(&poem));

    // The same opening, 200 different kinds of luck, seven temperatures.
    let seeds: Vec<u64> = (1..=lab.many(200) as u64).collect();
    let mut rows = vec![];
    for temperature in TEMPERATURES {
        let mut poems = vec![];
        for some in seeds.chunks(100) {
            let openings = vec![lab.encode(OPENING); some.len()];
            poems.extend(write_many(gpu, &model, &WHOLE, &openings, temperature, some, true));
        }
        let mut times: HashMap<&Vec<u32>, usize> = HashMap::new();
        poems.iter().for_each(|p| *times.entry(p).or_default() += 1);
        let most = times.values().max().unwrap();
        let mut first_lines: HashMap<&[u32], usize> = HashMap::new();
        poems.iter().for_each(|p| {
            *first_lines.entry(p.split(|&c| ruler.is_mark(c)).next().unwrap()).or_default() += 1
        });
        // How far down the list does it reach? The poems are read again to see the rank of each choice.
        let (mut ranks, mut surprise) = (vec![], 0.0);
        for poem in poems.iter().take(lab.many(50)) {
            let text = [&[END], &poem[..]].concat();
            let all = scores(gpu, &model, &WHOLE, &text);
            for (i, row) in
                all.chunks(model.config.vocab).enumerate().take(poem.len()).skip(lab.encode(OPENING).len())
            {
                let mine = row[text[i + 1] as usize];
                ranks.push(1 + row.iter().filter(|&&s| s > mine).count());
                surprise -= (probabilities(row, 1.0)[text[i + 1] as usize].max(1e-30) as f64).ln();
            }
        }
        ranks.sort_unstable();
        let beyond = |n: usize| ranks.iter().filter(|&&r| r > n).count() as f64 / ranks.len() as f64;
        let counts = ruler.count(&poems);
        let first: Vec<String> = poems.iter().take(8).map(|p| format!("{:?}", lab.vocab.decode(p))).collect();
        println!(
            "T {temperature:<4} {:>4} different poems, {:>4} first lines, the commonest {most} times, {:>5.1}% regular  {}",
            times.len(),
            first_lines.len(),
            100.0 * counts.share(),
            first[0]
        );
        rows.push(format!(
            "{{\"temperature\":{temperature},\"different_poems\":{},\"commonest_poem_times\":{most},\"different_first_lines\":{},\"median_rank\":{},\"beyond_the_first_10\":{},\"beyond_the_first_100\":{},\"beyond_the_first_1000\":{},\"mean_surprise_at_temperature_1\":{},\n\"count\":{},\n\"poems_seed_1_to_8\":{}}}",
            times.len(),
            first_lines.len(),
            ranks[ranks.len() / 2],
            num(beyond(10)), num(beyond(100)), num(beyond(1000)),
            num(surprise / ranks.len() as f64),
            counts.json(),
            lines(&first)
        ));
    }

    // Always the likeliest, from the first two characters of held-out poems: how much variety is left?
    let mut starts: Vec<Vec<u32>> = vec![];
    for poem in &lab.held_out {
        if !starts.contains(&poem[..2].to_vec()) && starts.len() < lab.many(200) {
            starts.push(poem[..2].to_vec());
        }
    }
    let mut variety = vec![];
    for temperature in [0.0, TEMPERATURE] {
        let mut poems = vec![];
        for (some, seeds) in starts.chunks(100).zip(seeds.chunks(100)) {
            poems.extend(write_many(gpu, &model, &WHOLE, some, temperature, &seeds[..some.len()], true));
        }
        let mut heard: HashMap<Vec<u32>, usize> = HashMap::new();
        for poem in &poems {
            let mut own: Vec<Vec<u32>> =
                poem.split(|&c| ruler.is_mark(c)).filter(|l| !l.is_empty()).map(<[u32]>::to_vec).collect();
            own.sort();
            own.dedup();
            own.into_iter().for_each(|line| *heard.entry(line).or_default() += 1);
        }
        let mut often: Vec<(&Vec<u32>, &usize)> = heard.iter().filter(|(_, n)| **n > 1).collect();
        often.sort_by_key(|&(line, n)| (std::cmp::Reverse(*n), line.clone()));
        let often: Vec<String> =
            often.iter().take(20).map(|(line, n)| format!("[{:?},{n}]", lab.vocab.decode(line))).collect();
        let counts = ruler.count(&poems);
        println!("{} openings at T {temperature}: {}", poems.len(), often.join(" "));
        let first: Vec<String> =
            poems.iter().take(12).map(|p| format!("{:?}", lab.vocab.decode(p))).collect();
        variety.push(format!(
            "{{\"temperature\":{temperature},\"openings\":{},\"count\":{},\n\"lines_in_more_than_one_poem\":[{}],\n\"first_12\":{}}}",
            poems.len(),
            counts.json(),
            often.join(","),
            lines(&first)
        ));
    }
    let same = seeds
        .iter()
        .take(lab.many(50))
        .map(|&seed| {
            let one = write_poem(gpu, &model, &lab.encode(OPENING), TEMPERATURE, &mut Rng(seed), |_| ());
            let many = write_many(gpu, &model, &WHOLE, &[lab.encode(OPENING)], TEMPERATURE, &[seed], true);
            one == many[0]
        })
        .filter(|&same| same)
        .count();
    lab.save(
        "choose.json",
        &format!(
            "{{\"opening\":{OPENING:?},\"poem\":{:?},\"seed\":{SEED},\"temperature\":{TEMPERATURE},\"same_as_the_engine_of_50\":{},\n\"steps\":{},\n\"temperatures\":{},\n\"many_openings\":{}}}\n",
            lab.vocab.decode(&poem),
            same,
            lines(&steps),
            lines(&rows),
            lines(&variety)
        ),
    )
}
