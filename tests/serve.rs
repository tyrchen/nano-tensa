//! Whoever shares the engine with others must hear exactly what they would hear alone.

use nano_tensa::{crowd, data, serve};
#[path = "../examples/serve/machine.rs"]
mod machine;

use machine::Machine;
use nano_tensa::attention::Attention;
use nano_tensa::crowd::{Engine, Memory, Passes};
use nano_tensa::data::Rng;
use nano_tensa::four::squeeze;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::{Config, Habits, Model, Parts};
use nano_tensa::serve::{BLOCK, End, Piece, Request, Scheduler, Settings, accept, guess};
use nano_tensa::tape::Tape;
use nano_tensa::write::{pick, write};
use std::collections::HashMap;

const PLAIN: Settings =
    Settings { people: 8, rows: 100, guesses: 0, keep: false, together: false, ends: vec![] };

/// Questions of many lengths. Half of them begin with one of two long beginnings. Some have luck in their answers.
fn requests(count: usize, vocab: u32) -> Vec<Request> {
    let mut rng = Rng(3);
    let mut below = |n: usize| (rng.uniform() * n as f32) as usize % n;
    let mut one = |i: usize| {
        let mut text: Vec<u32> = match i % 4 {
            0 => (0..200).map(|j| (j * j + j / 7) % vocab).collect(),
            1 => (0..150).map(|j| (j * 5 + j / 3 + 1) % vocab).collect(),
            _ => vec![],
        };
        text.extend((0..1 + below(130)).map(|_| below(vocab as usize) as u32));
        Request { text, room: 1 + below(100), temperature: [0.0, 0.8][below(2)], seed: i as u64 }
    };
    (0..count).map(&mut one).collect()
}

/// Every block has as many users as there are lists with it.
fn count_users(scheduler: &Scheduler) {
    let mut users = vec![0; scheduler.blocks.users.len()];
    scheduler.people.iter().flat_map(|person| &person.blocks).for_each(|&block| users[block] += 1);
    assert_eq!(users, scheduler.blocks.users);
}

/// Everybody's answer on the paper machine. A few people come after every pass.
fn answers(settings: Settings, blocks: usize, requests: &[Request]) -> (Vec<Vec<u32>>, usize) {
    let (rows, people) = (settings.rows, settings.people);
    let (mut scheduler, mut machine) = (Scheduler::new(settings, blocks), Machine::new(blocks, 4));
    let (mut answers, mut left) = (vec![vec![]; requests.len()], requests.iter());
    let (mut passes, mut done) = (0, 0);
    while done < requests.len() {
        for request in left.by_ref().take(passes % 3) {
            scheduler.join(request.clone()).unwrap();
        }
        let pass = scheduler.plan();
        assert!(pass.iter().map(|piece| piece.tokens.len()).sum::<usize>() <= rows && pass.len() <= people);
        let writing = |person: &&serve::Person| person.unread() == 1;
        let writing = scheduler.people.iter().filter(writing).all(|p| pass.iter().any(|x| x.id == p.id));
        assert!(writing, "somebody who writes was left out");
        count_users(&scheduler);
        let numbers = machine.compute(&pass);
        for news in machine.learn(&mut scheduler, &pass, &numbers) {
            answers[news.id as usize - 1].extend(news.tokens);
            done += usize::from(news.end.is_some());
        }
        passes += 1;
        assert!(passes < 100_000, "nobody gets ahead any more");
    }
    assert!(scheduler.is_empty());
    assert_eq!(scheduler.blocks.unused(), blocks, "somebody has left, but not their blocks");
    (answers, passes)
}

#[test]
fn everybody_hears_what_they_would_hear_alone() {
    let requests = requests(60, 4);
    let alone: Vec<Vec<u32>> = requests
        .iter()
        .map(|request| answers(PLAIN, 10, std::slice::from_ref(request)).0.remove(0))
        .collect();
    assert!(alone.iter().zip(&requests).all(|(answer, request)| answer.len() == request.room));
    for people in [1, 3, 8] {
        for guesses in [0, 1, 5] {
            for (keep, together) in [(false, false), (true, false), (true, true)] {
                // 7 blocks are just enough for the longest text: people have to give their memory back.
                for blocks in [7, 20, 200] {
                    for rows in [9, 100] {
                        let settings = Settings { people, rows, guesses, keep, together, ends: vec![] };
                        let (all, _) = answers(settings, blocks, &requests);
                        let same = all.iter().zip(&alone).filter(|(a, b)| a == b).count();
                        assert_eq!(
                            same, 60,
                            "{people} people, {guesses} guesses, keep {keep}, {blocks} blocks, {rows} rows"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_known_beginning_is_not_read_again() {
    let text: Vec<u32> = (0..200).map(|i| i % 7).collect();
    let request = |text: &[u32]| Request { text: text.to_vec(), room: 5, temperature: 0.0, seed: 1 };
    let mut scheduler = Scheduler::new(Settings { keep: true, rows: 1000, ..PLAIN }, 20);
    let mut machine = Machine::new(20, 7);
    let mut known = |text: &[u32]| {
        scheduler.join(request(text)).unwrap();
        let mut known = 0;
        while !scheduler.is_empty() {
            machine.step(&mut scheduler).iter().for_each(|news| known = news.known);
        }
        known
    };
    assert_eq!(known(&text), 0);
    assert_eq!(known(&text), 3 * BLOCK, "three full blocks, and the rest is read");
    assert_eq!(
        known(&text[..3 * BLOCK]),
        2 * BLOCK,
        "the last token must be read, or nobody knows how to go on"
    );
    let mut other = text.clone();
    other[100] = 6 - other[100];
    assert_eq!(known(&other), BLOCK, "only as far as it is the same");
    other[0] += 1;
    assert_eq!(known(&other), 0, "the same tokens after another beginning are something else");
}

#[test]
fn the_oldest_is_forgotten_first() {
    let mut scheduler = Scheduler::new(Settings { keep: true, ..PLAIN }, 6);
    let mut machine = Machine::new(6, 50);
    let mut ask = |start: u32| {
        let text = (0..130).map(|i| (start + i) % 50).collect(); // two full blocks, and one with the rest
        scheduler.join(Request { text, room: 2, temperature: 0.0, seed: 1 }).unwrap();
        let mut known = 0;
        while !scheduler.is_empty() {
            machine.step(&mut scheduler).iter().for_each(|news| known = news.known);
        }
        known / BLOCK
    };
    assert_eq!([ask(1), ask(2)], [0, 0]); // 4 blocks kept, 2 empty
    assert_eq!(ask(1), 2);
    assert_eq!(ask(3), 0); // takes the two empty ones, and one from 2: its end
    assert_eq!(ask(1), 2, "somebody has just used it");
    assert_eq!(ask(2), 1, "the end was thrown away, the beginning is still there");
}

#[test]
fn whoever_came_last_makes_room() {
    let settings = Settings { people: 3, ..PLAIN };
    let (mut scheduler, mut machine) = (Scheduler::new(settings, 5), Machine::new(5, 50));
    for i in 0..3 {
        let text = vec![i; 60];
        scheduler.join(Request { text, room: 100, temperature: 0.0, seed: 1 }).unwrap();
    }
    let mut left = vec![];
    let mut order = vec![];
    while !scheduler.is_empty() {
        let before: Vec<u64> = scheduler.people.iter().map(|person| person.id).collect();
        for news in machine.step(&mut scheduler) {
            order.extend(news.end.map(|end| (news.id, end)));
        }
        let gone = before.iter().filter(|&&id| scheduler.line.iter().any(|person| person.id == id));
        left.extend(gone.copied());
    }
    // At place 64 there are two blocks for three people, at place 128 one for two.
    assert_eq!(left, [3, 2], "the last one gives their memory back, and nobody twice");
    assert_eq!(order, [(1, End::Full), (2, End::Full), (3, End::Full)]);
}

#[test]
fn whoever_never_fits_is_told_at_once() {
    let mut scheduler = Scheduler::new(PLAIN, 2);
    let request = |tokens, room| Request { text: vec![1; tokens], room, temperature: 0.0, seed: 1 };
    assert!(scheduler.join(request(100, 28)).is_ok());
    assert!(scheduler.join(request(100, 29)).is_err());
    assert!(scheduler.join(request(0, 5)).is_err());
}

#[test]
fn whoever_leaves_gives_everything_back() {
    let (mut scheduler, mut machine) = (Scheduler::new(PLAIN, 10), Machine::new(10, 50));
    for i in 0..3 {
        scheduler.join(Request { text: vec![i; 80], room: 50, temperature: 0.0, seed: 1 }).unwrap();
    }
    machine.step(&mut scheduler);
    machine.step(&mut scheduler);
    scheduler.leave(2);
    count_users(&scheduler);
    for id in [1, 3, 9] {
        scheduler.leave(id); // number 9 never came
    }
    assert!(scheduler.is_empty() && scheduler.blocks.unused() == 10);
}

/// The model may end its answer in the middle of guesses that were right.
#[test]
fn an_answer_ends_in_the_middle_of_guesses() {
    let text = vec![1, 2, 3, 9, 4, 1, 2, 3];
    let mut scheduler = Scheduler::new(Settings { guesses: 4, ends: vec![9], ..PLAIN }, 10);
    let id = scheduler.join(Request { text, room: 50, temperature: 0.0, seed: 1 }).unwrap();
    let pass = scheduler.plan();
    assert_eq!((&pass[0].tokens[..], pass[0].guesses), (&[1, 2, 3, 9, 4, 1, 2, 3, 9, 4, 1, 2][..], 4));
    let news = scheduler.learn(&pass, |row, _, _| [9, 4, 1, 2, 3][row]);
    assert_eq!((news[0].id, &news[0].tokens[..], news[0].end), (id, &[][..], Some(End::Said)));
}

#[test]
fn guesses_come_from_the_text_itself() {
    assert_eq!(guess(&[1, 2, 3, 7, 8, 1, 2, 3], 9), [7, 8, 1, 2, 3]);
    assert_eq!(guess(&[1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3], 1), [8], "the latest place counts");
    assert_eq!(guess(&[5, 5, 5, 5], 9), [5]);
    assert!(guess(&[1, 2, 3, 4], 9).is_empty() && guess(&[1, 2], 9).is_empty());
}

#[test]
fn only_what_the_model_says_itself_is_accepted() {
    let run = |guesses: &[u32], model: &[u32]| {
        let mut asked = 0;
        let said = accept(guesses, |i| {
            asked = asked.max(i + 1);
            model[i]
        });
        assert_eq!(asked, said.len(), "asked about a text that does not exist");
        said
    };
    assert_eq!(run(&[], &[7]), [7]);
    assert_eq!(run(&[4, 5, 6], &[4, 5, 6, 7]), [4, 5, 6, 7]);
    assert_eq!(run(&[4, 5, 6], &[4, 8, 6, 7]), [4, 8]);
    assert_eq!(run(&[4, 5, 6], &[9, 5, 6, 7]), [9]);
}

// ---------- on the GPU ----------

const CONFIG: Config = Config {
    vocab: 50,
    context: 1024,
    dim: 64,
    heads: 4,
    layers: 2,
    parts: Parts::Open { key_heads: 2, head_width: 16, wide: 96, slowest: 1e4, habits: Habits::QWEN3 },
};

/// A small model with random weights, and the same one in 4 bits.
fn models(gpu: &Gpu) -> [Model; 2] {
    let model = Model::new(gpu, CONFIG, 1);
    let mut weights = vec![];
    for weight in &model.weights {
        let [_, rows, cols] = weight.shape;
        let numbers = gpu.read(weight);
        weights.push(if rows == 1 {
            weight.clone()
        } else {
            gpu.four(&squeeze(&numbers, cols), weight.shape)
        });
    }
    [model, Model { config: CONFIG, weights }]
}

/// The scores after every token of a text, from the engine for one person.
fn alone(gpu: &Gpu, model: &Model, text: &[u32]) -> Vec<f32> {
    let mut tape = Tape::new(gpu);
    let scores = model.forward(&mut tape, &gpu.ids(text), 1, None);
    gpu.read(&tape.finish(scores))
}

/// Three people in the same passes: one writes, one guesses, one reads a long text in uneven slices. Their blocks lie
/// scattered in the cache.
#[test]
fn the_scores_are_those_of_a_person_alone() {
    let gpu = Gpu::new();
    let models = models(&gpu);
    let mut rng = Rng(9);
    let mut text =
        |count: usize| -> Vec<u32> { (0..count).map(|_| (rng.uniform() * 50.0) as u32 % 50).collect() };
    let texts = [text(260), text(260), text(260)];
    let blocks = [vec![7, 2, 9, 0, 5], vec![1, 8, 3, 11, 10], vec![4, 6, 14, 12, 13]];
    for (model, bits) in models.iter().zip([32, 4]) {
        let right = texts.each_ref().map(|text| alone(&gpu, model, text));
        for (attention, fuse) in
            [(Attention::Best, Fuse::Best), (Attention::Table, Fuse::Best), (Attention::Best, Fuse::Off)]
        {
            gpu.attention.set(attention);
            gpu.fuse.set(fuse);
            let memory = Memory::new(&gpu, &CONFIG, 15);
            let mut read = [0; 3];
            // How many tokens everybody reads in each pass.
            let passes = [
                [62, 3, 100],
                [1, 5, 17],
                [1, 1, 1],
                [1, 6, 16],
                [0, 90, 2],
                [70, 0, 33],
                [1, 1, 0],
                [3, 3, 3],
            ];
            for counts in passes {
                let (mut pass, mut scores) = (vec![], 0);
                for (i, &count) in counts.iter().enumerate().filter(|(_, count)| **count > 0) {
                    let tokens = texts[i][read[i]..read[i] + count].to_vec();
                    let (blocks, wanted) = (blocks[i].clone(), count.min(5));
                    pass.push(Piece {
                        id: i as u64,
                        tokens,
                        start: read[i],
                        blocks,
                        guesses: 0,
                        wanted,
                        scores,
                    });
                    scores += wanted;
                    read[i] += count;
                }
                let got = gpu.read(&crowd::forward(&gpu, model, &memory, &pass).unwrap());
                for piece in &pass {
                    let right = &right[piece.id as usize];
                    let end = (piece.start + piece.tokens.len()) * CONFIG.vocab;
                    let right = &right[end - piece.wanted * CONFIG.vocab..end];
                    let got = &got[piece.scores * CONFIG.vocab..][..right.len()];
                    let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
                    for (x, y) in got.iter().zip(right) {
                        assert!(
                            (x - y).abs() <= 2e-5 * largest,
                            "{bits} bits, {attention:?}, {fuse:?}, person {}, from place {}: {x}, not {y}",
                            piece.id,
                            piece.start
                        );
                    }
                }
            }
        }
        gpu.attention.set(Attention::Best);
        gpu.fuse.set(Fuse::Best);
    }
}

/// The whole engine, against the plain loop for one person. A random model has close calls: where the two best scores
/// alone are nearer to each other than rounding can move them, either choice is right, and the texts part there.
#[test]
fn a_crowd_writes_what_everybody_writes_alone() {
    let gpu = Gpu::new();
    let requests: Vec<Request> =
        requests(16, 50).into_iter().map(|request| Request { temperature: 0.0, ..request }).collect();
    for model in models(&gpu) {
        // Every pass worked out anew, or played from recordings.
        for (guesses, records) in [(0, false), (4, false), (0, true), (4, true)] {
            let settings =
                Settings { people: 6, rows: 90, guesses, keep: true, together: false, ends: vec![] };
            let memory = Memory::new(&gpu, &CONFIG, 24);
            let mut engine = Engine {
                gpu: &gpu,
                model: &model,
                memory,
                scheduler: Scheduler::new(settings, 24),
                passes: records.then(Passes::default),
            };
            for request in &requests {
                engine.scheduler.join(request.clone()).unwrap();
            }
            let mut answers = HashMap::<u64, Vec<u32>>::new();
            while !engine.scheduler.is_empty() {
                for news in engine.step() {
                    answers.entry(news.id).or_default().extend(news.tokens);
                }
            }
            for (i, request) in requests.iter().enumerate() {
                let mut close = vec![];
                let alone = write(&gpu, &model, &request.text, request.room, |scores| {
                    let mut sorted = scores.to_vec();
                    sorted.sort_by(|a, b| b.total_cmp(a));
                    close.push(sorted[0] - sorted[1] < 1e-4 * sorted[0].abs());
                    Some(pick(scores, 0.0, &mut Rng(0)))
                });
                let answer = &answers[&(i as u64 + 1)];
                let same = answer.iter().zip(&alone).take_while(|(a, b)| a == b).count();
                assert!(same == alone.len() || close[same], "person {i} parts from the text at {same}");
                assert_eq!(answer.len(), alone.len());
            }
        }
    }
}
