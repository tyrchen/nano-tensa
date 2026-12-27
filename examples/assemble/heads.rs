//! What do the heads look at? Every head is measured against the same list of plain descriptions
//! ("the character before", "the same place one line up"), over many poems. The description of a head is
//! found on one half of the poems and measured on the other half. Then every head is switched off.

use crate::Lab;
use crate::form::Ruler;
use crate::json::{lines, num};
use crate::open::{WHOLE, forward, same_as_the_engine, scores, write_many};
use nano_tensa::data::{END, PADDING, Rng, batch};
use nano_tensa::model::Model;
use nano_tensa::tape::Tape;
use nano_tensa::train::{BATCH, OPENING, SEED, TEMPERATURE};
use nano_tensa::write::{probabilities, write_poem};
use std::io;

/// Where a head may look, seen from character number `i` of the text (the start mark is number 0).
/// `line` is the length of a line without its mark, `p` the place in the line, from 1; the mark is line + 1.
const LOOKS: [&str; 11] = [
    "itself",
    "one before",
    "two before",
    "start mark",
    "last mark",
    "first character of this line",
    "one line up, same place",
    "one line up, next place",
    "two lines up, same place",
    "two lines up, next place",
    "all marks",
];

fn target(look: usize, i: usize, line: usize) -> Option<usize> {
    let p = (i - 1) % (line + 1) + 1;
    let up = |n: usize| i.checked_sub(n * (line + 1)).filter(|&j| j > 0);
    match look {
        0 => Some(i),
        1 => Some(i - 1),
        2 => i.checked_sub(2),
        3 => Some(0),
        4 => (p != line + 1).then(|| i.checked_sub(p)).flatten().filter(|&j| j > 0),
        5 => Some(i - p + 1),
        6 => up(1),
        7 => up(1).map(|j| j + 1),
        8 => up(2),
        9 => up(2).map(|j| j + 1),
        _ => None,
    }
}

/// For one head and one description: how much of the attention goes there.
#[derive(Clone, Copy, Default)]
struct Tally {
    rows: usize,
    share: f64,
    /// What a head would give that looks at everything equally.
    even: f64,
    /// Rows where this is the place it looks at most.
    first: usize,
}

type Tallies = Vec<[Tally; LOOKS.len()]>; // one row per head, layer after layer

fn tables(lab: &Lab, model: &Model, tokens: &[u32]) -> Vec<Vec<f32>> {
    let mut tape = Tape::new(&lab.gpu);
    let mut tables = vec![];
    forward(&mut tape, model, &WHOLE, (&lab.gpu.ids(tokens), 1), 0, None, Some(&mut tables));
    let (n, heads) = (tokens.len(), model.config.heads);
    tables
        .iter()
        .flat_map(|t| lab.gpu.read(t).chunks(n * n).map(<[f32]>::to_vec).collect::<Vec<_>>())
        .inspect(|t| assert_eq!(t.len(), n * n))
        .collect::<Vec<_>>()
        .into_iter()
        .take(heads * model.config.layers)
        .collect()
}

/// Only poems of regular shape can be measured, because the descriptions speak of lines. A row counts from
/// the third line on, and only if the place is not also "itself", "one before" or the start mark.
fn tally(lab: &Lab, model: &Model, ruler: &Ruler, poems: &[Vec<u32>]) -> Tallies {
    let mut all = vec![[Tally::default(); LOOKS.len()]; model.config.layers * model.config.heads];
    for poem in poems {
        let line = ruler.regular(poem).expect("a regular poem");
        let text = [&[END], &poem[..poem.len() - 1]].concat();
        let n = text.len();
        for (head, table) in tables(lab, model, &text).iter().enumerate() {
            for i in 2 * (line + 1) + 1..n {
                let row = &table[i * n..(i + 1) * n];
                let top = (0..=i).fold(0, |best, j| if row[j] > row[best] { j } else { best });
                for (look, tally) in all[head].iter_mut().enumerate() {
                    if look == LOOKS.len() - 1 {
                        let marks: Vec<usize> = (1..=i).filter(|&j| ruler.is_mark(text[j])).collect();
                        tally.rows += 1;
                        tally.share += marks.iter().map(|&j| row[j] as f64).sum::<f64>();
                        tally.even += marks.len() as f64 / (i + 1) as f64;
                        tally.first += usize::from(marks.contains(&top));
                        continue;
                    }
                    let Some(j) = target(look, i, line) else { continue };
                    if look > 1 && look != 3 && (j == i || j + 1 == i || j == 0) {
                        continue;
                    }
                    tally.rows += 1;
                    tally.share += row[j] as f64;
                    tally.even += 1.0 / (i + 1) as f64;
                    tally.first += usize::from(top == j);
                }
            }
        }
    }
    all
}

fn mean(tally: &Tally) -> (f64, f64, f64) {
    let n = tally.rows.max(1) as f64;
    (tally.share / n, tally.even / n, tally.first as f64 / n)
}

/// The description that fits best, by the share of attention, "all marks" left out: it is not one place.
fn best(tallies: &[Tally; LOOKS.len()]) -> usize {
    (0..LOOKS.len() - 1).fold(0, |a, b| if mean(&tallies[b]).0 > mean(&tallies[a]).0 { b } else { a })
}

/// Switch heads off: nothing of what they found reaches the output matrix of their layer.
fn without(lab: &Lab, model: &Model, heads: &[usize]) -> Model {
    let (dim, per_layer) = (model.config.dim, model.config.heads);
    let width = dim / per_layer;
    let mut weights = model.weights.clone();
    for head in heads {
        let at = 2 + head / per_layer * 6 + 3;
        let mut data = lab.gpu.read(&weights[at]);
        data[head % per_layer * width * dim..(head % per_layer + 1) * width * dim].fill(0.0);
        weights[at] = lab.gpu.tensor(&data, weights[at].shape);
    }
    Model { config: model.config, weights }
}

/// The held-out loss of all characters, and apart for marks, the end, and the characters between them.
fn exam(lab: &Lab, model: &Model, ruler: &Ruler) -> [f64; 4] {
    let (mut sums, mut counts) = ([0.0; 4], [0usize; 4]);
    for chunk in lab.held_out.iter().collect::<Vec<_>>().chunks(BATCH) {
        let (inputs, targets) = batch(chunk, model.config.context);
        let mut tape = Tape::new(&lab.gpu);
        let scores = model.forward(&mut tape, &lab.gpu.ids(&inputs), chunk.len(), None);
        let loss = tape.cross_entropy(scores, &lab.gpu.ids(&targets));
        for (&target, loss) in targets.iter().zip(lab.gpu.read(&tape.value(loss))) {
            if target == PADDING {
                continue;
            }
            let kind = if target == END {
                2
            } else if ruler.is_mark(target) {
                1
            } else {
                3
            };
            for k in [0, kind] {
                sums[k] += loss as f64;
                counts[k] += 1;
            }
        }
    }
    [0, 1, 2, 3].map(|k| sums[k] / counts[k] as f64)
}

/// How sure is the model of a mark at the first, second, ... eighth place where one belongs? And, last,
/// everywhere else?
fn sure_of_marks(lab: &Lab, model: &Model, ruler: &Ruler, poems: &[Vec<u32>]) -> [f64; 9] {
    let mut sums = [(0.0, 0usize); 9];
    for poem in poems {
        let text = [&[END], &poem[..poem.len() - 1]].concat();
        let all = scores(&lab.gpu, model, &WHOLE, &text);
        let mut number = 0;
        for (i, row) in all.chunks(model.config.vocab).enumerate() {
            let shares = probabilities(row, 1.0);
            let marks = (shares[ruler.comma as usize] + shares[ruler.stop as usize]) as f64;
            let kind = if ruler.is_mark(poem[i]) { number } else { 8 };
            number += usize::from(kind < 8);
            sums[kind] = (sums[kind].0 + marks, sums[kind].1 + 1);
        }
    }
    sums.map(|(sum, count)| sum / count as f64)
}

/// The mean attention of every head by place in the line (rows) and by distance back (columns, 0 is the
/// character itself), from the third line on. All poems must have lines of the same length.
fn by_distance(lab: &Lab, model: &Model, poems: &[Vec<u32>], line: usize) -> Vec<String> {
    let far = 2 * line + 3;
    let mut sums = vec![vec![vec![0.0f64; far]; line + 1]; model.config.layers * model.config.heads];
    let mut counts = vec![0usize; line + 1];
    for poem in poems {
        let text = [&[END], &poem[..poem.len() - 1]].concat();
        let n = text.len();
        for (head, table) in tables(lab, model, &text).iter().enumerate() {
            for i in 2 * (line + 1) + 1..n {
                let place = (i - 1) % (line + 1);
                counts[place] += usize::from(head == 0);
                (0..far).for_each(|d| sums[head][place][d] += table[i * n + i - d] as f64);
            }
        }
    }
    let row = |(sums, &count): (&Vec<f64>, &usize)| {
        let cells: Vec<String> = sums.iter().map(|s| format!("{:.3}", s / count as f64)).collect();
        format!("[{}]", cells.join(","))
    };
    sums.iter()
        .map(|head| format!("[{}]", head.iter().zip(&counts).map(row).collect::<Vec<_>>().join(",")))
        .collect()
}

pub fn heads(lab: &Lab) -> io::Result<()> {
    let model = lab.trained();
    same_as_the_engine(lab, &model);
    let (gpu, ruler, per_layer) = (&lab.gpu, Ruler::new(lab), model.config.heads);

    // Poems of the model itself, without an opening, and poems it has never seen.
    let seeds: Vec<u64> = (1..=lab.many(400) as u64).collect();
    let mut own = vec![];
    for some in seeds.chunks(100) {
        own.extend(write_many(gpu, &model, &WHOLE, &vec![vec![]; some.len()], TEMPERATURE, some, true));
    }
    own.retain(|p| ruler.regular(p).is_some());
    let real: Vec<Vec<u32>> =
        lab.held_out.iter().filter(|p| ruler.regular(p).is_some()).take(lab.many(400)).cloned().collect();
    let (found_on, measured_on) = own.split_at(own.len() / 2);
    let of_length = |poems: &[Vec<u32>], n| -> Vec<Vec<u32>> {
        poems.iter().filter(|p| ruler.regular(p) == Some(n)).cloned().collect()
    };
    let sets =
        [found_on.to_vec(), measured_on.to_vec(), real.clone(), of_length(&real, 5), of_length(&real, 7)];
    let tallied: Vec<Tallies> = sets.iter().map(|poems| tally(lab, &model, &ruler, poems)).collect();
    let names = ["found_on", "measured_on", "held_out", "held_out_lines_of_5", "held_out_lines_of_7"];

    let mut rows = vec![];
    for head in 0..model.config.layers * per_layer {
        let look = best(&tallied[0][head]);
        let (share, even, first) = mean(&tallied[1][head][look]);
        println!(
            "layer {} head {}: {:<28} {:>5.1}% (even: {:>4.1}%), its first choice in {:>5.1}% | held-out {:>5.1}%",
            head / per_layer + 1,
            head % per_layer + 1,
            LOOKS[look],
            share * 100.0,
            even * 100.0,
            first * 100.0,
            mean(&tallied[2][head][look]).0 * 100.0
        );
        let sets: Vec<String> = names
            .iter()
            .zip(&tallied)
            .map(|(name, tallies)| {
                let cells: Vec<String> = tallies[head]
                    .iter()
                    .map(|t| {
                        let (share, even, first) = mean(t);
                        format!("[{},{},{},{}]", num(share), num(even), num(first), t.rows)
                    })
                    .collect();
                format!("{name:?}:[{}]", cells.join(","))
            })
            .collect();
        rows.push(format!(
            "{{\"layer\":{},\"head\":{},\"best_description\":{:?},\"clear\":{},\n{}}}",
            head / per_layer + 1,
            head % per_layer + 1,
            LOOKS[look],
            share >= 0.4 && share >= 5.0 * even,
            sets.join(",\n")
        ));
    }

    let distances = [5, 7].map(|line| by_distance(lab, &model, &of_length(&real, line), line));

    // Every head of one poem, the poem of episode 1.
    let poem = write_poem(gpu, &model, &lab.encode(OPENING), TEMPERATURE, &mut Rng(SEED), |_| ());
    let text = [&[END], &poem[..]].concat();
    let shown: Vec<String> = tables(lab, &model, &text)
        .iter()
        .map(|table| {
            let rows: Vec<String> = table
                .chunks(text.len())
                .enumerate()
                .map(|(i, row)| {
                    let cells: Vec<String> = row[..=i].iter().map(|x| format!("{:.3}", x)).collect();
                    format!("[{}]", cells.join(","))
                })
                .collect();
            format!("[{}]", rows.join(","))
        })
        .collect();

    // Switch off one head at a time, then whole layers.
    let all: Vec<usize> = (0..model.config.layers * per_layer).collect();
    let mut plans: Vec<(String, Vec<usize>)> = vec![("nothing".to_string(), vec![])];
    plans.extend(
        all.iter().map(|&h| (format!("layer {} head {}", h / per_layer + 1, h % per_layer + 1), vec![h])),
    );
    plans.extend(all.chunks(per_layer).enumerate().map(|(l, hs)| (format!("layer {}", l + 1), hs.to_vec())));
    plans.push(("layers 2, 3 and 4".to_string(), all[per_layer..].to_vec()));
    let seeds: Vec<u64> = (1..=lab.many(200) as u64).collect();
    let split = [5, 7].map(|line| of_length(&real, line).into_iter().take(lab.many(100)).collect::<Vec<_>>());
    let written = |sure: &[f64; 9]| sure.iter().map(|&x| num(x)).collect::<Vec<_>>().join(",");
    let mut off = vec![];
    for (name, heads) in &plans {
        let cut = without(lab, &model, heads);
        let [loss, marks, end, others] = exam(lab, &cut, &ruler);
        let mut poems = vec![];
        for some in seeds.chunks(100) {
            let openings = vec![lab.encode(OPENING); some.len()];
            poems.extend(write_many(gpu, &cut, &WHOLE, &openings, TEMPERATURE, some, true));
        }
        let counts = ruler.count(&poems);
        let sure = [0, 1].map(|k| sure_of_marks(lab, &cut, &ruler, &split[k]));
        let first: Vec<String> = poems.iter().take(6).map(|p| format!("{:?}", lab.vocab.decode(p))).collect();
        println!(
            "without {name:<16} held-out {loss:.3} (marks {marks:.3}, end {end:.3}, others {others:.3}) sure of the 2nd mark (lines of 5) {:.1}%  regular {:>5.1}%  {}",
            sure[0][1] * 100.0,
            100.0 * counts.share(),
            first[0]
        );
        off.push(format!(
            "{{\"without\":{name:?},\"held_out_loss\":{},\"loss_of_marks\":{},\"loss_of_the_end\":{},\"loss_of_other_characters\":{},\"p_mark_at_mark_1_to_8_then_elsewhere\":{{\"5\":[{}],\"7\":[{}]}},\n\"count\":{},\n\"poems_seed_1_to_6\":{}}}",
            num(loss), num(marks), num(end), num(others), written(&sure[0]),
            written(&sure[1]), counts.json(), lines(&first)
        ));
    }
    let looks: Vec<String> = LOOKS.iter().map(|l| format!("{l:?}")).collect();
    let sizes: Vec<String> = names.iter().zip(&sets).map(|(n, s)| format!("{n:?}:{}", s.len())).collect();
    lab.save(
        "heads.json",
        &format!(
            "{{\"rule\":\"best description: largest mean share on found_on, 'all marks' left out; clear: on measured_on at least 0.4 and at least 5 times an even look\",\n\
             \"looks\":[{}],\n\"each_look\":\"[mean share, share of an even look, part of rows where it is the first choice, rows]\",\n\"poems\":{{{}}},\n\
             \"heads\":{},\n\"switched_off\":{},\n\"held_out_attention_by_place_and_distance\":{{\"5\":{},\n\"7\":{}}},\n\"one_poem\":{{\"text\":{:?},\"tables_by_layer_and_head\":{}}}}}\n",
            looks.join(","),
            sizes.join(","),
            lines(&rows),
            lines(&off),
            lines(&distances[0]),
            lines(&distances[1]),
            lab.vocab.decode(&poem),
            lines(&shown)
        ),
    )
}
