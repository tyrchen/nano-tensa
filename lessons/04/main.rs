//! Lesson 4: how do you know it is right? Read TASK.md first.
//! This time you write the checks, in checks.rs. They are tried on sound machines, which must pass, and
//! on twelve machines with a planted mistake, which must not. No trained model is needed.
//! With `--features solution` the checks are the ones in answer.rs.
//!
//! cargo run  --release --example lesson-04          which mistake is caught by which check
//! cargo test --release --example lesson-04          one test per blank
#![allow(unused, clippy::diverging_sub_expression, clippy::needless_range_loop)]

#[cfg_attr(feature = "solution", path = "answer.rs")]
mod checks;
#[path = "../../examples/check/graph.rs"]
mod graph;
mod machines;
mod planted;
#[path = "../../examples/check/tensor.rs"]
mod tensor;
#[cfg(test)]
mod tests;

use planted::{BLANKS, MISTAKES, Verdict, on_mistake, on_sound};

/// Chinese characters are twice as wide as others.
fn pad(text: &str, width: usize) -> String {
    let taken: usize = text.chars().map(|c| if c.is_ascii() || c == '·' { 1 } else { 2 }).sum();
    text.to_string() + &" ".repeat(width.saturating_sub(taken))
}

fn main() {
    // A complaint is a result here and goes into the table.
    std::panic::set_hook(Box::new(|_| ()));

    println!("一、没有种错的引擎,你的检查应该全部通过\n");
    let mut usable = [false; 4];
    for (i, name) in BLANKS.iter().enumerate() {
        let verdict = on_sound(i + 1);
        usable[i] = verdict == Verdict::Passes;
        let word = match verdict {
            Verdict::Passes => "通过".to_string(),
            Verdict::Empty => "还没写".to_string(),
            Verdict::Complains(why) => format!("冤枉了它。{why}"),
        };
        println!("  第 {} 处  {}{word}", i + 1, pad(name, 32));
    }

    println!("\n二、种了错的引擎,每一个都应该被抓住\n");
    let heads: String = (1..=4).map(|i| pad(&format!("第{i}处"), 8)).collect();
    println!("  {}{heads}结果", pad("种下的错", 32));
    let (mut slipped, mut partly, mut nobody) = (vec![], vec![], 0);
    for mistake in &MISTAKES {
        let mut line = String::new();
        let (mut caught, mut missed) = (false, vec![]);
        for blank in 1..=4 {
            let word = if !mistake.concerns(blank) {
                "·"
            } else if !usable[blank - 1] {
                "-"
            } else if on_mistake(blank, mistake) == Verdict::Passes {
                if mistake.caught_by.contains(&blank) {
                    missed.push(blank);
                    "漏"
                } else {
                    "看不出"
                }
            } else {
                caught = true;
                "抓住"
            };
            line += &pad(word, 8);
        }
        println!("  {}{line}{}", pad(mistake.name, 32), if caught { "抓住" } else { "溜走了" });
        if !mistake.caught_by.iter().any(|&blank| usable[blank - 1]) {
            nobody += 1;
        } else if !caught {
            slipped.push(mistake);
        } else if !missed.is_empty() {
            partly.push((mistake, missed));
        }
    }
    println!("\n  漏      本来该抓住,没抓住");
    println!("  看不出  这种检查写得再好,也看不出这个错");
    println!("  ·       这一处不管这种错");
    println!("  -       还没写,或者冤枉了好引擎,不算数");

    println!("\n三、{} 个错,抓住 {} 个", MISTAKES.len(), MISTAKES.len() - slipped.len() - nobody);
    if nobody > 0 {
        println!("\n有 {nobody} 个还没有检查管:该管它们的那几处还没写,或者冤枉了好引擎。");
    }
    if !slipped.is_empty() {
        println!("\n检查写了,还是溜走的:");
    }
    for mistake in &slipped {
        println!("  {}\n      {}", mistake.name, mistake.hint);
    }
    if !partly.is_empty() {
        println!("\n别处抓住了,但下面这几处本来也该抓住:");
    }
    for (mistake, missed) in &partly {
        println!("  第 {} 处漏了:{}\n      {}", missed[0], mistake.name, mistake.hint);
    }
    if slipped.is_empty() && partly.is_empty() && usable == [true; 4] {
        println!("\n全部抓住,也没有冤枉好引擎。这只说明没有这十二种错,不说明一个错都没有。");
    }
}
