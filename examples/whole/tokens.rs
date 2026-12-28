//! The tokenizer of the other family, against its own library: thousands of texts, cut from real ones and thrown
//! together from odd characters. The answers come from examples/whole/reference_words.py.

use crate::{Result, family, save};
use nano_tensa::json::Json;
use nano_tensa::words::Words;

pub fn tokens(folder: &str, answers: &str) -> Result<()> {
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let json = Json::parse(&std::fs::read_to_string(answers)?)?;
    let (mut same, mut tokens) = (0, 0);
    for case in json.list() {
        let text = case["text"].text().unwrap();
        let ids: Vec<u32> = case["ids"].list().iter().map(|x| x.number().unwrap() as u32).collect();
        let ours = words.encode(text);
        tokens += ids.len();
        if ours == ids {
            same += 1;
        } else {
            println!("{text:?}\n  ours   {ours:?}\n  theirs {ids:?}");
        }
    }
    let texts = json.list().len();
    println!("{same} / {texts} 段文字切得一样,一共 {tokens} 个 token");
    save(
        "film/whole-tokens.json",
        &format!(
            "\"model_type\":{:?},\"texts\":{texts},\"same\":{same},\"tokens\":{tokens}",
            family(folder)?
        ),
    )
}
