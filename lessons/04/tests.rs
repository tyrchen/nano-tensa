//! One test per blank: a sound machine passes, and every mistake this blank should notice is noticed.

use crate::checks::times;
use crate::planted::{MISTAKES, Verdict, on_mistake, on_sound};

fn try_blank(blank: usize) {
    match on_sound(blank) {
        Verdict::Passes => (),
        Verdict::Empty => panic!("第 {blank} 处还没写"),
        Verdict::Complains(why) => panic!("第 {blank} 处冤枉了没有错的引擎。{why}"),
    }
    let mine = MISTAKES.iter().filter(|m| m.caught_by.contains(&blank));
    let missed: Vec<&str> =
        mine.filter(|m| on_mistake(blank, m) == Verdict::Passes).map(|m| m.name).collect();
    assert!(missed.is_empty(), "第 {blank} 处漏了:{}", missed.join("、"));
}

#[test]
fn blank_1_the_slow_answer() {
    // The numbers of film/derivation-02.md, small enough for a pencil.
    let (a, b) = (vec![vec![1., 2., 0.], vec![3., 1., 2.]], vec![vec![3., 1.], vec![0., 2.], vec![1., -1.]]);
    assert_eq!(times(&a, &b), [[3., 5.], [11., 3.]], "第 1 处的 times 和铅笔算的不一样");
    try_blank(1);
}

#[test]
fn blank_2_nudging() {
    try_blank(2);
}

#[test]
fn blank_3_one_character_at_a_time() {
    try_blank(3);
}

#[test]
fn blank_4_alone_and_beside_another() {
    try_blank(4);
}
