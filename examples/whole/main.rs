//! The engine as a whole: the parts joined, a kernel added, a model of another family added, and a look back.
//!
//!   cargo run --release --example whole -- crowd <4-bit folder>...      # 48 visitors from recordings: film/whole-crowd.json
//!   cargo run --release --example whole -- learn <folder> <4-bit folder>  # 16-bit teaching, counted: film/whole-learn.json
//!   cargo run --release --example whole -- answer <folder> <4-bit folder> # last step to first answer: film/whole-answer.json
//!   cargo run --release --example whole -- alone <folder>...             # a crowd against everybody alone, on a model of
//!                                                                        # another family: film/whole-alone.json
//!   cargo run --release --example whole -- tokens <folder> <answers>    # its tokenizer against its own library, see
//!                                                                        # reference_words.py: film/whole-tokens.json
//!   cargo run --release --example whole -- drop <folder>                 # the new kernel on paper: film/whole-drop.json
//!   cargo run --release --example whole -- dice <folder>                 # does dropping help to learn? film/whole-dice.json
//!                                                                        # Code 3 says: not done yet, start again.
//!   cargo run --release --example whole -- table                         # every episode, from film/: film/whole-table.json
//!   cargo run --release --example whole -- time <folder> <4-bit folder>  # everything with a clock: film/whole-time.json
//!   sh examples/whole/measure.sh <folder> <4-bit folder>                 # all the clocks of the episode
//!
//! With the word `now` at the end, `time` only shows that everything runs: nothing goes into film/.

mod answer;
#[path = "../serve/bench.rs"]
#[allow(dead_code)]
mod bench;
#[path = "../serve/check.rs"]
#[allow(dead_code)]
mod check;
#[path = "../limits/chip.rs"]
#[allow(dead_code)]
mod chip;
mod clock;
mod crowd;
mod dice;
#[path = "../limits/idle.rs"]
#[allow(dead_code)]
mod idle;
mod learn;
#[path = "../serve/machine.rs"]
#[allow(dead_code)]
mod machine;
mod paper;
#[path = "../tune/skills.rs"]
#[allow(dead_code)]
mod skills;
mod table;
mod tokens;
#[path = "../serve/visitors.rs"]
#[allow(dead_code)]
mod visitors;

// examples/serve/machine.rs is also part of tests/serve.rs and finds these two at the top.
use nano_tensa::{data, serve};
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn save(path: &str, json: &str) -> Result<()> {
    std::fs::write(path, format!("{{{json}}}\n"))?;
    println!("\n-> {path}");
    Ok(())
}

/// The family of a model, for the files in film/.
fn family(folder: &str) -> Result<String> {
    let json = nano_tensa::json::Json::parse(&std::fs::read_to_string(format!("{folder}/config.json"))?)?;
    Ok(json["model_type"].text().unwrap_or("unknown").to_string())
}

fn main() -> Result<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = words.iter().map(|word| word.as_str()).collect();
    match words[..] {
        ["crowd", ref folders @ ..] if !folders.is_empty() => crowd::crowd(folders),
        ["learn", folder, four] => learn::learn(folder, four),
        ["answer", folder, four] => answer::answer(folder, four),
        ["alone", ref folders @ ..] if !folders.is_empty() => crowd::alone(folders),
        ["drop", folder] => paper::drop(folder),
        ["dice", folder] => dice::dice(folder),
        ["tokens", folder, answers] => tokens::tokens(folder, answers),
        ["table"] => table::table(),
        ["time", folder, four] => clock::time(folder, four, false),
        ["time", folder, four, "now"] => clock::time(folder, four, true),
        _ => Err("see the first lines of examples/whole/main.rs".into()),
    }
}
