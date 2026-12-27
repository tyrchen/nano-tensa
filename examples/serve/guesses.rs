//! How often is a guess from the text itself right? Counted on a real model, for one person: nothing here depends on
//! the clock or on what others do.

use nano_tensa::chat::page;
use nano_tensa::crowd::Engine;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::serve::{Request, Settings};
use nano_tensa::words::Words;

const CODE: &str = "def total(prices, rate):\n    result = 0\n    for price in prices:\n        result = result + price\n    result = result + result * rate\n    return result\n\ndef average(prices):\n    result = 0\n    for price in prices:\n        result = result + price\n    return result / len(prices)";

/// What an answer says again, and what it makes up.
pub fn questions() -> Vec<(&'static str, &'static str, String)> {
    let news = std::fs::read_to_string("data/news_zh.txt").unwrap();
    let news: String = news.chars().take(160).collect();
    vec![
        ("copy", "把一段话抄一遍", format!("把下面这段话一字不差地抄一遍,不要加别的话。\n\n{news}")),
        (
            "rename",
            "改代码里的一个名字",
            format!(
                "In this program, rename \"result\" to \"amount\" everywhere. Print the whole program and nothing else.\n\n{CODE}"
            ),
        ),
        ("summary", "概括一段新闻", format!("{news}\n\n用三句话概括上面这段新闻。")),
        ("story", "编一个故事", "写一个三百字的故事,主角是一只会修钟表的猫。".to_string()),
        ("explain", "讲一个道理", "为什么夏天比冬天热?详细解释。".to_string()),
    ]
}

pub fn settings(words: &Words, people: usize, guesses: usize) -> Settings {
    Settings { people, guesses, keep: false, ..nano_tensa::server::settings(words) }
}

pub fn count(gpu: &Gpu, model: &Model, words: &Words) -> String {
    let mut rows = vec![];
    println!("\n  每次最多猜几个 | 说了几个 token,用了几趟,猜了几个,对了几个");
    for (kind, title, question) in questions() {
        for temperature in [0.0, 0.7] {
            let mut answer = None;
            for most in [0, 1, 2, 4, 8, 16] {
                let mut engine = Engine::new(gpu, model, settings(words, 1, most), 16);
                let text = page(words, &[("user", question.clone())], false);
                engine.scheduler.join(Request { text, room: 256, temperature, seed: 1 }).unwrap();
                let (mut said, mut passes, mut guessed, mut right) = (vec![], 0, 0, 0);
                while !engine.scheduler.is_empty() {
                    let pass = engine.scheduler.plan();
                    let writing = pass[0].wanted > 0;
                    let news = engine.compute(&pass);
                    guessed += pass[0].guesses;
                    passes += usize::from(writing);
                    for news in news {
                        right += (news.tokens.len()
                            + usize::from(news.end == Some(nano_tensa::serve::End::Said)))
                            - 1;
                        said.extend(news.tokens);
                    }
                }
                // With or without guesses, the answer is the same, also when luck has a say.
                let same = *answer.get_or_insert_with(|| said.clone()) == said;
                println!(
                    "  {title},温度 {temperature},{most:>2} | {:>4} {passes:>4} {guessed:>4} {right:>4}{}",
                    said.len(),
                    if same { "" } else { "  答案变了" }
                );
                rows.push(format!("{{\"text\":{kind:?},\"temperature\":{temperature},\"guesses_at_most\":{most},\"tokens\":{},\"passes\":{passes},\"guessed\":{guessed},\"right\":{right},\"same_answer\":{same}}}", said.len()));
            }
            println!(
                "    {:?}",
                String::from_utf8_lossy(&words.decode(&answer.unwrap())).chars().take(60).collect::<String>()
            );
        }
    }
    rows.join(",\n")
}
