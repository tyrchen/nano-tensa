//! Lesson 5: an open model in your own engine. Read TASK.md first.
//! This is the whole engine, but `weights`, `words`, `model` and `chat` are the files in this folder, with
//! blanks, and so is the kernel in rotate.metal. With `--features solution` they are the engine's own.
//!
//! cargo test --release --example lesson-05                      the tests; they need no model
//! cargo run  --release --example lesson-05 -- <model folder>    check against the reference, then chat
#![allow(unused, clippy::diverging_sub_expression)]

#[path = "../../src/ahead.rs"]
mod ahead;
#[path = "../../src/attention.rs"]
mod attention;
#[cfg_attr(feature = "solution", path = "../../src/chat.rs")]
mod chat;
#[path = "../../src/data.rs"]
mod data;
#[path = "../../src/dice.rs"]
mod dice;
#[path = "../../src/four.rs"]
mod four;
#[path = "../../src/fuse.rs"]
mod fuse;
#[path = "../../src/gpu.rs"]
mod gpu;
#[path = "../../src/json.rs"]
mod json;
#[path = "../kernels.rs"]
mod kernels;
#[cfg_attr(feature = "solution", path = "../../src/model.rs")]
mod model;
#[path = "../../src/product.rs"]
mod product;
#[path = "../../src/replay.rs"]
mod replay;
#[path = "../../src/small.rs"]
mod small;
#[path = "../../src/tape.rs"]
mod tape;
#[cfg(test)]
mod tests;
#[path = "../../src/timeline.rs"]
mod timeline;
#[cfg_attr(feature = "solution", path = "../../src/weights.rs")]
mod weights;
#[cfg_attr(feature = "solution", path = "../../src/words.rs")]
mod words;
#[path = "../../src/write.rs"]
mod write;

use json::Json;
use std::error::Error;
use std::path::Path;

/// The GPU with your kernel on it.
fn my_gpu() -> gpu::Gpu {
    let engine = include_str!("../../src/kernels.metal");
    let mine = if cfg!(feature = "solution") { "" } else { include_str!("rotate.metal") };
    gpu::Gpu::with_kernels(&kernels::replace(engine, mine))
}

/// The answers of other programs, written down by reference.py.
fn reference() -> Json {
    Json::parse(include_str!("reference.json")).expect("reference.json is not damaged")
}

fn ids(list: &Json) -> Vec<u32> {
    list.list().iter().filter_map(Json::number).map(|n| n as u32).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let folder = std::env::args().nth(1);
    let files = ["config.json", "tokenizer.json", "model.safetensors"];
    let missing = match &folder {
        None => Some("没有给出模型文件夹".to_string()),
        Some(folder) => {
            let lost = files.iter().find(|name| !Path::new(folder).join(name).is_file());
            lost.map(|name| format!("{folder} 里没有 {name}"))
        }
    };
    if let Some(why) = missing {
        println!("跳过了:{why}。");
        println!("和标准答案的核对没有做,这里不能说明你写得对不对。\n");
        println!("模型怎么下载,见 README.md 的「和一个公开模型聊天」。下载好以后:");
        println!("  cargo run --release --example lesson-05 -- <模型文件夹>");
        println!("测试不需要模型:");
        println!("  cargo test --release --example lesson-05");
        return Ok(());
    }

    let (folder, gpu) = (folder.unwrap(), my_gpu());
    let words = words::Words::open(&format!("{folder}/tokenizer.json"))?;
    let model = model::Model::open(&gpu, &folder)?;
    check(&gpu, &words, &model)?;
    println!("\n对上了,可以聊了。");
    chat::chat(&gpu, &words, &model, 1)
}

/// One question, always taking the likeliest token: the same tokens as the reference, or an error.
fn check(gpu: &gpu::Gpu, words: &words::Words, model: &model::Model) -> Result<(), Box<dyn Error>> {
    let reference = &reference()["model"];
    let question = reference["question"].text().ok_or("no question")?;
    println!("先和标准答案对一遍。问:{question}\n");

    let page = chat::page(words, &[("user", question.to_string())], false);
    let expected = ids(&reference["page"]);
    if page != expected {
        println!("你的:{:?}", String::from_utf8_lossy(&words.decode(&page)));
        println!("标准:{:?}", String::from_utf8_lossy(&words.decode(&expected)));
        // The text can be the same and still be cut in other places: show the first piece that differs.
        let at = page.iter().zip(&expected).take_while(|(a, b)| a == b).count();
        let piece = |tokens: &[u32]| tokens.get(at).map(|&t| words.decode(&[t])).unwrap_or_default();
        let [mine, right] = [&page, &expected].map(|t| String::from_utf8_lossy(&piece(t)).into_owned());
        println!("第 {} 个 token,你的是 {mine:?},标准答案是 {right:?}", at + 1);
        return Err("交给模型的 token 和标准答案不一样,先看第 2 处和第 5 处".into());
    }
    println!("交给模型的 {} 个 token:全部相同", expected.len());

    let expected = ids(&reference["answer"]);
    let answer = write::write(gpu, model, &page, expected.len(), |scores| {
        Some(write::pick(scores, 0.0, &mut data::Rng(0)))
    });
    let same = answer.iter().zip(&expected).take_while(|(a, b)| a == b).count();
    println!("模型写的 {} 个 token:从头数起,相同的有 {same} 个\n", expected.len());
    println!("{}", String::from_utf8_lossy(&words.decode(&answer)));
    if same < expected.len() {
        println!("\n标准答案是:\n\n{}", String::from_utf8_lossy(&words.decode(&expected)));
        return Err(format!("第 {} 个 token 就不一样了,先看第 1、3、4 处", same + 1).into());
    }
    Ok(())
}
