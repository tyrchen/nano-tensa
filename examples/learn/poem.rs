//! One lesson on 静夜思, number by number: which of the 4.21 million numbers move, how far,
//! and which of the moves turn 夜 into 光? And what does the lesson do to everything else?

use crate::json::{lines, list, num};
use crate::{Lab, tensor_names};
use nano_tensa::data::{END, PADDING, Rng};
use nano_tensa::model::{CONFIG, Model};
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, BATCH, TEMPERATURE, forward_loss, total};
use nano_tensa::write::{probabilities, write_poem};
use std::{fs, io};

const POEM: &str = "床前明月光，疑是地上霜。举头望明月，低头思故乡。";
const PROMPT: &str = "床前明月";
const STEPS: usize = 7;
const RATE: f32 = 1e-4;

type Numbers = Vec<Vec<f32>>;

/// Probabilities of the character after `opening`.
fn next(lab: &Lab, model: &Model, opening: &[u32]) -> Vec<f32> {
    let mut tape = Tape::new(&lab.gpu);
    let scores = model.forward(&mut tape, &lab.gpu.ids(&[&[END], opening].concat()), 1, None);
    probabilities(&lab.gpu.read(&tape.value(scores))[opening.len() * CONFIG.vocab..], 1.0)
}

fn best(shares: &[f32]) -> usize {
    (0..shares.len()).max_by(|&a, &b| shares[a].total_cmp(&shares[b])).unwrap()
}

/// How the surprise at seeing `answer` after `opening`, -log(probability), changes with every weight.
fn slopes(lab: &Lab, model: &Model, opening: &[u32], answer: u32) -> Numbers {
    let tokens = [&[END], opening].concat();
    let mut targets = vec![PADDING; tokens.len()];
    targets[opening.len()] = answer;
    let mut tape = Tape::new(&lab.gpu);
    let scores = model.forward(&mut tape, &lab.gpu.ids(&tokens), 1, None);
    let loss = tape.cross_entropy(scores, &lab.gpu.ids(&targets));
    let seed = tape.value(loss);
    tape.backward(loss, seed);
    (0..model.weights.len()).map(|i| lab.gpu.read(tape.nodes[i].grad.as_ref().unwrap())).collect()
}

/// One update on the poem, as in examples/teach.rs. Returns the average loss before it.
fn practise(lab: &Lab, model: &Model, optimizer: &mut AdamW, poem: &Vec<u32>) -> f64 {
    let mut tape = Tape::new(&lab.gpu);
    let (loss, counted) = forward_loss(&mut tape, model, &[poem]);
    let mean = total(&lab.gpu, &tape.value(loss)) / counted as f64;
    let seed = tape.value(loss);
    tape.backward(loss, seed);
    optimizer.step(&tape, model, RATE, counted);
    mean
}

fn minus(a: &Numbers, b: &Numbers) -> Numbers {
    a.iter().zip(b).map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect()).collect()
}

pub fn one_poem(lab: &Lab) -> io::Result<()> {
    let model = lab.trained();
    let [poem, prompt, answers] = [POEM, PROMPT, "光夜"].map(|text| lab.vocab.encode(text).unwrap());
    let [light, night] = [answers[0] as usize, answers[1] as usize];
    let checked = fs::read_to_string("film/teach.json")?;
    let start = lab.read(&model.weights);
    let count: usize = start.iter().map(Vec::len).sum();
    let mut optimizer = AdamW::new(&lab.gpu, &model);

    // For every number: how much its moves lowered -log p(光), by slope times move, with the
    // average of the slopes before and after each step. Added up, this must give the whole change.
    let mut credit: Vec<Vec<f64>> = start.iter().map(|w| vec![0.0; w.len()]).collect();
    let (mut rows, mut before) = (vec![], start.clone());
    let first = next(lab, &model, &prompt)[light] as f64;
    let flat: Vec<usize> = slopes(lab, &model, &prompt, light as u32)
        .iter()
        .map(|slopes| slopes.iter().filter(|&&s| s == 0.0).count())
        .collect();
    for step in 0..=STEPS {
        let shares = next(lab, &model, &prompt);
        let rank = shares.iter().filter(|&&p| p > shares[light]).count() + 1;
        let known = format!("\"right\":{:.5},\"rank\":{rank},", shares[light]);
        assert!(checked.contains(&known), "step {step} is not the lesson in film/teach.json: {known}");
        let mut row = format!(
            "{{\"step\":{step},\"light\":{},\"light_rank\":{rank},\"night\":{},\"likeliest\":{:?}",
            num(shares[light] as f64),
            num(shares[night] as f64),
            lab.vocab.decode(&[best(&shares) as u32])
        );
        let mut say = format!("{step}  光 {:.4}  夜 {:.4}", shares[light], shares[night]);
        if step < STEPS {
            let slope = slopes(lab, &model, &prompt, light as u32);
            let loss = practise(lab, &model, &mut optimizer, &poem);
            let after = lab.read(&model.weights);
            let slope_after = slopes(lab, &model, &prompt, light as u32);
            let moves = minus(&after, &before);
            let (mut toward, mut away, mut neither) = (0usize, 0usize, 0usize);
            for t in 0..moves.len() {
                for i in 0..moves[t].len() {
                    let gain = -(slope[t][i] as f64) * moves[t][i] as f64;
                    match gain {
                        g if g > 0.0 => toward += 1,
                        g if g < 0.0 => away += 1,
                        _ => neither += 1,
                    }
                    credit[t][i] -= 0.5 * (slope[t][i] + slope_after[t][i]) as f64 * moves[t][i] as f64;
                }
            }
            let sizes = || moves.iter().flatten().map(|m| m.abs() as f64);
            let (total, most) = (sizes().sum::<f64>(), sizes().fold(0.0, f64::max));
            let moved = sizes().filter(|&m| m > 0.0).count();
            say += &format!(
                "  then {toward} toward 光, {away} away, {neither} neither; moved {total:.1} in all, {most:.6} at most"
            );
            row += &format!(
                ",\"poem_loss\":{},\"next_update\":{{\"moved\":{moved},\"moved_in_all\":{},\"moved_at_most\":{},\
                 \"toward_light\":{toward},\"away_from_light\":{away},\"no_effect\":{neither}}}",
                num(loss),
                num(total),
                num(most)
            );
            before = after;
        }
        println!("{say}");
        rows.push(row + "}");
    }
    let end = before;
    let moves = minus(&end, &start);
    let last = next(lab, &model, &prompt)[light] as f64;
    let (gained, credited) = ((last / first).ln(), credit.iter().flatten().sum::<f64>());
    println!("log p(光) rose by {gained:.4}; the credits add up to {credited:.4}");

    // Is the change spread out? Share of the whole held by the largest 1 % and so on.
    let concentration = |values: Vec<f64>| {
        let mut sorted = values;
        sorted.sort_by(|a, b| b.total_cmp(a));
        let whole: f64 = sorted.iter().sum();
        let share = |part: f64| sorted[..(count as f64 * part) as usize].iter().sum::<f64>() / whole;
        [0.0001, 0.001, 0.01, 0.1, 0.5].map(|p| format!("[{p},{}]", num(share(p)))).join(",")
    };
    let distance = concentration(moves.iter().flatten().map(|m| m.abs() as f64).collect());
    let net_moves: f64 = moves.iter().flatten().map(|m| m.abs() as f64).sum();
    let most = moves.iter().flatten().fold(0.0f32, |a, m| a.max(m.abs()));
    let helped = credit.iter().flatten().filter(|&&c| c > 0.0).count();
    let hurt = credit.iter().flatten().filter(|&&c| c < 0.0).count();

    let names = tensor_names();
    let tensors: Vec<String> = (0..names.len())
        .map(|t| {
            let moved: f64 = moves[t].iter().map(|m| m.abs() as f64).sum();
            let most = moves[t].iter().fold(0.0f32, |a, m| a.max(m.abs()));
            let credit: f64 = credit[t].iter().sum();
            println!(
                "{:>16}  mean move {:.6}  credit {credit:>8.4}",
                names[t],
                moved / moves[t].len() as f64
            );
            format!(
                "{{\"tensor\":{:?},\"count\":{},\"mean_move\":{},\"largest_move\":{},\"credit\":{},\"slope_zero_at_start\":{}}}",
                names[t],
                moves[t].len(),
                num(moved / moves[t].len() as f64),
                num(most as f64),
                num(credit),
                flat[t]
            )
        })
        .collect();

    // Transplants: take the old model and give it only some of the new numbers.
    let graft = |label: String, taken: usize, pick: &dyn Fn(usize, usize) -> bool| {
        let weights = (0..start.len())
            .map(|t| {
                let mixed: Vec<f32> =
                    (0..start[t].len()).map(|i| if pick(t, i) { end[t][i] } else { start[t][i] }).collect();
                lab.gpu.tensor(&mixed, model.weights[t].shape)
            })
            .collect();
        let shares = next(lab, &Model { config: CONFIG, weights }, &prompt);
        let rank = shares.iter().filter(|&&p| p > shares[light]).count() + 1;
        println!(
            "{label:>34} ({taken:>7} numbers): 光 {:.4}, rank {rank}; 夜 {:.4}",
            shares[light], shares[night]
        );
        format!(
            "{{\"new_numbers\":{label:?},\"count\":{taken},\"light\":{},\"light_rank\":{rank},\"night\":{},\"likeliest\":{:?}}}",
            num(shares[light] as f64),
            num(shares[night] as f64),
            lab.vocab.decode(&[best(&shares) as u32])
        )
    };
    let dim = CONFIG.dim;
    let sizes = |from: usize, to: usize| start[from..to].iter().map(Vec::len).sum::<usize>();
    let mut grafts = vec![
        graft("none".into(), 0, &|_, _| false),
        graft("all".into(), count, &|_, _| true),
        graft("only the row of 光".into(), dim, &|t, i| t == 0 && i / dim == light),
        graft("all but the row of 光".into(), count - dim, &|t, i| !(t == 0 && i / dim == light)),
        graft("only characters".into(), sizes(0, 1), &|t, _| t == 0),
        graft("all but characters".into(), count - sizes(0, 1), &|t, _| t != 0),
        graft("only places".into(), sizes(1, 2), &|t, _| t == 1),
        graft("only moves that helped 光".into(), helped, &|t, i| credit[t][i] > 0.0),
        graft("only moves that hurt 光".into(), hurt, &|t, i| credit[t][i] < 0.0),
    ];
    for layer in 0..CONFIG.layers {
        let (from, to) = (2 + layer * 6, 8 + layer * 6);
        let size = sizes(from, to);
        grafts.push(graft(format!("only layer {}", layer + 1), size, &|t, _| (from..to).contains(&t)));
        grafts.push(graft(format!("all but layer {}", layer + 1), count - size, &|t, _| {
            !(from..to).contains(&t)
        }));
    }
    // The k numbers with the most credit, against k numbers drawn blindly.
    let mut order: Vec<(f64, u32, u32)> = vec![];
    for (t, credit) in credit.iter().enumerate() {
        order.extend(credit.iter().enumerate().map(|(i, &c)| (c, t as u32, i as u32)));
    }
    let mut blind = order.clone();
    Rng(1).shuffle(&mut blind);
    order.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (name, order) in [("best", &order), ("blind", &blind)] {
        for k in [100, 1_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 2_000_000] {
            let mut chosen: Vec<Vec<bool>> = start.iter().map(|w| vec![false; w.len()]).collect();
            order[..k].iter().for_each(|&(_, t, i)| chosen[t as usize][i as usize] = true);
            grafts.push(graft(format!("{name} {k}"), k, &|t, i| chosen[t][i]));
        }
    }
    lab.save(
        "one_poem.json",
        &format!(
            "{{\"poem\":{POEM:?},\"prompt\":{PROMPT:?},\"learning_rate\":{RATE},\"count\":{count},\n\"steps\":{},\n\
             \"start_to_end\":{{\"moved_in_all\":{},\"moved_at_most\":{},\"helped_light\":{helped},\"hurt_light\":{hurt},\n\
             \"log_probability_gained\":{},\"credits_added_up\":{},\n\
             \"share_of_distance_in_the_largest\":[{distance}]}},\n\"tensors\":{},\n\"transplants\":{}}}\n",
            lines(&rows),
            num(net_moves),
            num(most as f64),
            num(gained),
            num(credited),
            lines(&tensors),
            lines(&grafts)
        ),
    )
}

/// Average loss of every held-out poem by itself, and all of them together.
fn each_loss(lab: &Lab, model: &Model) -> (Vec<f64>, f64) {
    let (mut means, mut sum, mut count) = (vec![], 0.0, 0);
    for chunk in lab.held_out.iter().collect::<Vec<_>>().chunks(BATCH) {
        let mut tape = Tape::new(&lab.gpu);
        let (loss, _) = forward_loss(&mut tape, model, chunk);
        let losses = lab.gpu.read(&tape.value(loss));
        for (poem, row) in chunk.iter().zip(losses.chunks(CONFIG.context)) {
            let counted = (poem.len() + 1).min(CONFIG.context);
            let whole: f64 = row.iter().map(|&x| x as f64).sum();
            means.push(whole / counted as f64);
            sum += whole;
            count += counted;
        }
    }
    (means, sum / count as f64)
}

/// Openings chosen by hand: some close to the poem, some far from it.
const OPENINGS: [&str; 16] = [
    "床前",
    "窗前明月",
    "床前明",
    "明月",
    "举头",
    "低头",
    "疑是",
    "故乡", // close
    "春风",
    "山随平野",
    "海上生明",
    "白日依山",
    "秋风",
    "江南",
    "君不见",
    "独坐", // far
];

pub fn price(lab: &Lab) -> io::Result<()> {
    let [old, new] = [lab.trained(), lab.trained()];
    let poem = lab.vocab.encode(POEM).unwrap();
    let mut optimizer = AdamW::new(&lab.gpu, &new);
    for _ in 0..STEPS {
        practise(lab, &new, &mut optimizer, &poem);
    }
    let ((old_each, old_loss), (new_each, new_loss)) = (each_loss(lab, &old), each_loss(lab, &new));
    let worse = old_each.iter().zip(&new_each).filter(|(a, b)| b > a).count();
    println!("held-out loss {old_loss:.4} -> {new_loss:.4}; {worse} of {} poems got worse", old_each.len());

    // Every held-out poem: the likeliest character after its first four.
    let likeliest = |model: &Model, opening: &[u32]| best(&next(lab, model, opening)) as u32;
    let (mut changed, mut list_changed, mut right) = (0, vec![], [0, 0]);
    for poem in &lab.held_out {
        let (opening, answer) = (&poem[..4], poem[4]);
        let [a, b] = [&old, &new].map(|model| likeliest(model, opening));
        right[0] += (a == answer) as usize;
        right[1] += (b == answer) as usize;
        if a != b {
            changed += 1;
            let [o, x, y, z] = [opening, &[a], &[b], &[answer]].map(|ids| lab.vocab.decode(ids));
            list_changed.push(format!("[{o:?},{x:?},{y:?},{z:?}]"));
        }
    }
    println!("next character after four: {changed} of {} changed; right {right:?}", lab.held_out.len());

    let write = |model: &Model, opening: &[u32], temperature| {
        lab.vocab.decode(&write_poem(&lab.gpu, model, opening, temperature, &mut Rng(1), |_| ()))
    };
    let lines_of_poem: Vec<&str> = POEM.split(['，', '。']).filter(|l| !l.is_empty()).collect();
    let rows: Vec<String> = OPENINGS
        .iter()
        .map(|text| {
            let opening = lab.vocab.encode(text).unwrap();
            let shares = [&old, &new].map(|model| next(lab, model, &opening));
            let [a, b] = [0, 1].map(|i| lab.vocab.decode(&[best(&shares[i]) as u32]));
            let [x, y] = [&old, &new].map(|model| write(model, &opening, 0.001));
            let [s, t] = [&old, &new].map(|model| write(model, &opening, TEMPERATURE));
            let stolen = lines_of_poem.iter().filter(|l| y.contains(*l)).count();
            println!("{text}: {a} -> {b}\n   {x}\n   {y}");
            format!(
                "{{\"opening\":{text:?},\"next\":[{a:?},{b:?}],\"probability_of_first_choice\":{},\n\"likeliest_poem\":[{x:?},{y:?}],\
                 \"lines_of_the_lesson\":{stolen},\n\"poem_seed_1\":[{s:?},{t:?}]}}",
                list(shares.iter().map(|s| s[best(s)] as f64))
            )
        })
        .collect();
    lab.save(
        "price.json",
        &format!(
            "{{\"held_out_loss\":[{},{}],\"held_out_poems\":{},\"poems_that_got_worse\":{worse},\n\
             \"first_choice_after_four_characters\":{{\"changed\":{changed},\"right_before\":{},\"right_after\":{},\n\
             \"opening_before_after_truth\":{}}},\n\"openings_chosen_by_hand\":{}}}\n",
            num(old_loss),
            num(new_loss),
            old_each.len(),
            right[0],
            right[1],
            lines(&list_changed),
            lines(&rows)
        ),
    )
}
