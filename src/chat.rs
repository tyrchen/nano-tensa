//! A conversation with an open model.

use crate::data::Rng;
use crate::gpu::Gpu;
use crate::model::Model;
use crate::words::Words;
use crate::write::{pick, write};
use std::error::Error;
use std::io::{BufRead, Write, stdin, stdout};
use std::time::Instant;

/// The longest answer, in tokens.
const LONGEST: usize = 1024;

/// Who speaks, and what they say.
pub type Turn = (&'static str, String);

/// The page the model reads: every turn between two marks, then the start of its own answer.
/// It has learned to go on from exactly this form. `think` lets it think aloud first.
pub fn page(words: &Words, turns: &[Turn], think: bool) -> Vec<u32> {
    let (start, end) = (words.mark("<|im_start|>"), words.mark("<|im_end|>"));
    let mut page = vec![];
    for (who, text) in turns {
        page.push(start);
        page.extend(words.encode(&format!("{who}\n{text}")));
        page.push(end);
        page.extend(words.encode("\n"));
    }
    page.push(start);
    page.extend(words.encode("assistant\n"));
    if !think {
        // An empty thought: as if the thinking were already done.
        let gap = words.encode("\n\n");
        page.push(words.mark("<think>"));
        page.extend(&gap);
        page.push(words.mark("</think>"));
        page.extend(&gap);
    }
    page
}

pub fn chat(folder: &str, seed: u64) -> Result<(), Box<dyn Error>> {
    let gpu = Gpu::new();
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let model = Model::open(&gpu, folder)?;
    println!("{}: {} 个参数。输入一句话,按回车;Ctrl-D 结束。", gpu.name(), model.config.parameters());

    let ends = [words.mark("<|im_end|>"), words.mark("<|endoftext|>")];
    let mut rng = Rng(seed);
    let mut turns: Vec<Turn> = vec![];
    let mut lines = stdin().lock().lines();
    loop {
        print!("\n> ");
        stdout().flush()?;
        let Some(line) = lines.next().transpose()? else { return Ok(()) };
        if line.trim().is_empty() {
            continue;
        }
        turns.push(("user", line));
        // The whole conversation is read again for every answer: slow, but plain.
        let page = page(&words, &turns, false);
        let clock = Instant::now();
        let mut waiting = vec![]; // bytes that are not a whole character yet
        let answer = write(&gpu, &model, &page, LONGEST, |scores| {
            let next = pick(scores, 0.7, &mut rng);
            if ends.contains(&next) {
                return None;
            }
            waiting.extend(words.decode(&[next]));
            let whole = str::from_utf8(&waiting).map_or_else(|e| e.valid_up_to(), str::len);
            print!("{}", String::from_utf8_lossy(&waiting.drain(..whole).collect::<Vec<u8>>()));
            stdout().flush().ok()?;
            Some(next)
        });
        println!(
            "\n({} 个 token,每秒 {:.1} 个)",
            answer.len(),
            answer.len() as f64 / clock.elapsed().as_secs_f64()
        );
        turns.push(("assistant", String::from_utf8_lossy(&words.decode(&answer)).into_owned()));
    }
}
