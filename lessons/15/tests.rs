//! One or more tests per blank; blank 4 also needs blank 1, and the last tests need all of them. No test needs a model
//! or a GPU: examples/serve/machine.rs is a machine whose answers are exact.

use crate::data::Rng;
use crate::machine::Machine;
use crate::serve::{BLOCK, Blocks, Request, Scheduler, Settings, accept};

const PLAIN: Settings =
    Settings { people: 8, rows: 100, guesses: 0, keep: false, together: false, ends: vec![] };

fn request(text: Vec<u32>, room: usize) -> Request {
    Request { text, room, temperature: 0.0, seed: 1 }
}

/// Blocks that are full and in use by one person each; block i ends at token 64 (i + 1) of the text.
fn full(count: usize, text: &[u32]) -> Blocks {
    let mut blocks = Blocks::new(count);
    for i in 0..text.len() / BLOCK {
        blocks.users[i] = 1;
        blocks.keep(i, &text[..(i + 1) * BLOCK]);
    }
    blocks
}

// ---------- 1: a block for somebody ----------

#[test]
fn blank_1_nobody_gets_a_block_that_is_in_use() {
    let mut blocks = Blocks::new(3);
    let mut taken: Vec<_> = (0..3).map(|_| blocks.take()).collect();
    taken.sort();
    assert_eq!(taken, [Some(0), Some(1), Some(2)], "第 1 处:三次要拿到三块不同的");
    assert_eq!(blocks.users, [1; 3], "第 1 处:拿走的块,要记上一个人在用");
    assert_eq!(blocks.take(), None, "第 1 处:都有人在用,就没有了");
}

#[test]
fn blank_1_what_was_left_longest_ago_goes_first() {
    let text: Vec<u32> = (0..192).collect();
    let mut blocks = full(4, &text);
    for block in [1, 2, 0] {
        blocks.give_back(&[block]);
    }
    assert_eq!(blocks.take(), Some(3), "第 1 处:先拿空的,别急着扔掉还有用的");
    assert_eq!(blocks.take(), Some(1), "第 1 处:最早放下的是第 1 块");
    assert_eq!(blocks.take(), Some(2), "第 1 处:然后是第 2 块");
}

// ---------- 2: a beginning that is known ----------

#[test]
fn blank_2_as_far_as_it_is_the_same() {
    let text: Vec<u32> = (0..200).map(|i| i % 7).collect();
    let mut blocks = full(5, &text);
    assert_eq!(blocks.find(&text), [0, 1, 2], "第 2 处:200 个 token 里有三个满块");
    assert_eq!(blocks.users, [2, 2, 2, 0, 0], "第 2 处:找到的每一块,都多了一个人在用");
    let mut other = text.clone();
    other[100] += 1;
    assert_eq!(blocks.find(&other), [0], "第 2 处:第 100 个 token 不同,只有第一块能用");
}

#[test]
fn blank_2_one_token_stays_to_be_read() {
    let text: Vec<u32> = (0..128).collect();
    let mut blocks = full(3, &text);
    assert_eq!(blocks.find(&text), [0], "第 2 处:全都认得也要留下最后一块,不然没人知道下一个字是什么");
}

#[test]
fn blank_2_the_same_tokens_after_another_beginning() {
    // Two texts, two blocks each. The third one begins like the first and goes on like the second.
    let [one, two]: [Vec<u32>; 2] = [(0..128).collect(), (200..328).collect()];
    let mut blocks = Blocks::new(4);
    for (i, text) in [&one[..64], &one, &two[..64], &two].into_iter().enumerate() {
        blocks.users[i] = 1;
        blocks.keep(i, text);
    }
    let mixed = [&one[..64], &two[64..], &[7]].concat();
    assert_eq!(blocks.find(&mixed), [0], "第 2 处:开头不同,后面的 64 个 token 一样也不能用");
}

#[test]
fn blank_2_no_holes() {
    let text: Vec<u32> = (0..200).collect();
    let mut blocks = Blocks::new(5);
    for i in [0, 2] {
        blocks.users[i] = 1;
        blocks.keep(i, &text[..(i + 1) * BLOCK]);
    }
    assert_eq!(blocks.find(&text), [0], "第 2 处:中间断了一块,后面的就接不上了");
}

#[test]
fn blanks_1_and_2_what_was_thrown_away_is_not_found() {
    let text: Vec<u32> = (0..100).collect();
    let mut blocks = full(1, &text);
    blocks.give_back(&[0]);
    assert_eq!(blocks.take(), Some(0), "第 1 处:没人用的块可以拿");
    assert!(blocks.find(&text).is_empty(), "第 1 处:块给了别人,它从前装的东西就要忘掉");
}

// ---------- 3: who reads how much ----------

/// People inside, of whom so many tokens are still to be read.
fn inside(rows: usize, unread: &[usize]) -> Scheduler {
    let mut scheduler = Scheduler::new(Settings { rows, ..PLAIN }, 100);
    for &unread in unread {
        scheduler.join(request(vec![1; 300], 9)).unwrap();
        let mut person = scheduler.line.pop_front().unwrap();
        person.read = 300 - unread;
        scheduler.people.push(person);
    }
    scheduler
}

#[test]
fn blank_3_who_writes_never_waits() {
    let shares = inside(100, &[250, 1, 1]).shares();
    assert_eq!(shares, [98, 1, 1], "第 3 处:先给正在写的人各留 1 个,剩下的才给长问题");
}

#[test]
fn blank_3_a_pass_has_an_end() {
    assert_eq!(
        inside(100, &[60, 1, 70, 30]).shares(),
        [60, 1, 39, 0],
        "第 3 处:先来的先读,一共不超过 100 个"
    );
    assert_eq!(inside(100, &[5, 7]).shares(), [5, 7], "第 3 处:不够一趟,有多少读多少");
}

// ---------- 4: no memory left ----------

/// Three people with one full block each, and so many blocks in all.
fn crowded(count: usize) -> Scheduler {
    let mut scheduler = Scheduler::new(PLAIN, count);
    for block in 0..3 {
        scheduler.join(request(vec![block as u32; BLOCK + 1], 9)).unwrap();
        let mut person = scheduler.line.pop_front().unwrap();
        (person.read, person.blocks) = (BLOCK, vec![block]);
        scheduler.blocks.users[block] = 1;
        scheduler.people.push(person);
    }
    scheduler
}

#[test]
fn blank_4_everybody_gets_a_place() {
    let mut scheduler = crowded(6);
    scheduler.make_room();
    assert!(scheduler.people.iter().all(|person| person.blocks.len() == 2), "第 4 处:块满了的人要再拿一块");
    scheduler.make_room();
    assert_eq!(scheduler.blocks.unused(), 0, "第 4 处:还有空位的人不用再拿");
    assert_eq!(scheduler.people.len(), 3, "第 4 处:内存够,谁也不用让");
}

#[test]
fn blank_4_whoever_came_last_makes_room() {
    let mut scheduler = crowded(4);
    scheduler.join(request(vec![7; 10], 9)).unwrap(); // number 4 waits outside
    scheduler.make_room();
    let inside: Vec<u64> = scheduler.people.iter().map(|person| person.id).collect();
    let line: Vec<u64> = scheduler.line.iter().map(|person| person.id).collect();
    assert_eq!(inside, [1, 2], "第 4 处:最后来的人让");
    assert_eq!(line, [3, 4], "第 4 处:让出来的人站在队伍最前面");
    let gone = &scheduler.line[0];
    assert!(gone.read == 0 && gone.blocks.is_empty(), "第 4 处:内存给了别人,就要从头再读");
    assert_eq!(gone.text.len(), BLOCK + 1, "第 4 处:说过的话一个字也不丢");
    assert_eq!(scheduler.blocks.users, [1; 4], "第 4 处:让出来的块要还回去,一块只有一个人用");
}

// ---------- 5: which guesses count ----------

/// What is accepted if the model says `model[i]` after i guesses.
fn accepted(guesses: &[u32], model: &[u32]) -> Vec<u32> {
    accept(guesses, |i| *model.get(i).expect("第 5 处:分数没有那么多"))
}

#[test]
fn blank_5_right_guesses_and_one_more() {
    assert_eq!(accepted(&[], &[7]), [7], "第 5 处:没有猜,就和从前一样说一个");
    assert_eq!(accepted(&[4, 5], &[4, 5, 6]), [4, 5, 6], "第 5 处:全对,最后还白送一个");
}

#[test]
fn blank_5_nothing_behind_a_wrong_guess() {
    assert_eq!(
        accepted(&[4, 5, 6], &[4, 8, 6, 7]),
        [4, 8],
        "第 5 处:第二个猜错了:要模型自己说的,后面的都不要"
    );
    assert_eq!(accepted(&[4, 5], &[9, 5, 6]), [9], "第 5 处:第一个就错了,也还能说一个");
}

/// The dice are thrown once for every token that is said, no more: else the next ones would fall differently.
#[test]
fn blank_5_no_question_too_many() {
    let mut asked = vec![];
    accept(&[4, 5, 6], |i| {
        asked.push(i);
        [4, 8, 6, 7][i]
    });
    assert_eq!(asked, [0, 1], "第 5 处:每个位置只问一次,错了就不再往后问");
}

// ---------- all of them ----------

/// Everybody's answer, and how many tokens were read.
fn answers(settings: Settings, blocks: usize, requests: &[Request]) -> (Vec<Vec<u32>>, usize) {
    let (mut scheduler, mut machine) = (Scheduler::new(settings, blocks), Machine::new(blocks, 4));
    let (mut answers, mut tokens) = (vec![vec![]; requests.len()], 0);
    for request in requests {
        scheduler.join(request.clone()).unwrap();
    }
    for _ in 0..50_000 {
        let pass = scheduler.plan();
        tokens += pass.iter().map(|piece| piece.tokens.len()).sum::<usize>();
        let numbers = machine.compute(&pass);
        for news in machine.learn(&mut scheduler, &pass, &numbers) {
            answers[news.id as usize - 1].extend(news.tokens);
        }
        if scheduler.is_empty() {
            assert_eq!(scheduler.blocks.unused(), blocks, "人都走了,块没有还完");
            return (answers, tokens);
        }
    }
    panic!("走了五万趟还没有说完");
}

/// 24 people, half of them with the same beginning, some with luck in their answers.
fn crowd() -> Vec<Request> {
    let mut rng = Rng(4);
    let mut below = |n: usize| (rng.uniform() * n as f32) as usize % n;
    let mut one = |i: usize| {
        let mut text: Vec<u32> =
            if i.is_multiple_of(2) { (0..150).map(|j| j * j % 4).collect() } else { vec![] };
        text.extend((0..1 + below(90)).map(|_| below(4) as u32));
        Request { text, room: 1 + below(90), temperature: [0.0, 0.8][i / 2 % 2], seed: i as u64 }
    };
    (0..24).map(&mut one).collect()
}

#[test]
fn all_everybody_hears_what_they_would_hear_alone() {
    let requests = crowd();
    let alone = |request| answers(PLAIN, 10, std::slice::from_ref(request)).0.remove(0);
    let alone: Vec<Vec<u32>> = requests.iter().map(alone).collect();
    for (guesses, keep, blocks) in [(0, false, 100), (4, false, 100), (0, true, 100), (4, true, 7)] {
        let (all, _) = answers(Settings { guesses, keep, ..PLAIN }, blocks, &requests);
        assert_eq!(all, alone, "猜 {guesses} 个,记住开头 {keep},{blocks} 块:有人听到的和一个人的时候不一样");
    }
}

#[test]
fn all_a_known_beginning_saves_reading() {
    let requests = crowd();
    let [(_, all), (_, fewer)] =
        [false, true].map(|keep| answers(Settings { people: 2, keep, ..PLAIN }, 100, &requests));
    // 12 people share two full blocks. The first two may come in together, before anything is known.
    assert!(all - fewer >= 10 * 2 * BLOCK, "记住开头,应该少读至少 1280 个 token,实际少了 {}", all - fewer);
}
