//! Looking back: every episode's numbers, read from the files that the episodes wrote themselves. Conditions are never
//! mixed: a row is only compared with an earlier one of the same model, the same weights and the same work. What has
//! not been measured yet stays empty.

use crate::{Result, save};
use nano_tensa::json::Json;

/// The strips of one token with 64 tokens in the cache, by examples/gap.
const STRIPS: [(&str, &str); 2] = [("FP32", ""), ("4 bits", "-four")];

fn read(path: &str) -> Option<Json> {
    Json::parse(&std::fs::read_to_string(path).ok()?).ok()
}

/// The entry of a list for 64 tokens in the cache.
fn after_64(list: &Json) -> Option<&Json> {
    list.list().iter().find(|row| row["already_there"].number() == Some(64.0))
}

fn shown(x: Option<f64>, digits: usize) -> String {
    x.map_or("【待量】".into(), |x| format!("{x:.digits$}"))
}

fn json(x: Option<f64>) -> String {
    x.map_or("null".into(), |x| format!("{x:.4}"))
}

/// One column: the episodes that measured it, in their order.
fn column(name: &str, what: &str, more_is_better: bool, found: &[(usize, f64)]) -> String {
    println!("\n{name}({what})");
    println!("| 集 | 数 | 是上一次的几倍快 |\n| --- | --- | --- |");
    let (mut rows, mut before) = (vec![], None::<f64>);
    for episode in [3, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16] {
        let now = found.iter().find(|x| x.0 == episode).map(|x| x.1);
        if now.is_none() && episode < 12 {
            continue; // this episode did not measure it
        }
        let times =
            now.zip(before).map(|(now, before)| if more_is_better { now / before } else { before / now });
        println!("| {episode} | {} | {} |", shown(now, 2), times.map_or("—".into(), |x| format!("{x:.2}")));
        rows.push(format!(
            "{{\"episode\":{episode},\"value\":{},\"times_faster_than_the_last\":{}}}",
            json(now),
            json(times)
        ));
        before = now.or(before);
    }
    format!("{{\"name\":{name:?},\"unit\":{what:?},\"rows\":[\n{}\n]}}", rows.join(",\n"))
}

pub fn table() -> Result<()> {
    let pace = read("film/pace.json").ok_or("film/pace.json")?;
    let rows: Vec<&Json> =
        pace.list().iter().filter(|row| matches!(row["provisional"], Json::Bool(false))).collect();
    let pick = |model: &str, four: Option<bool>, value: &dyn Fn(&Json) -> Option<f64>| -> Vec<(usize, f64)> {
        let fits = |row: &&&Json| {
            let bytes = row["writing"]["weight_bytes"].number();
            row["model"].text() == Some(model)
                && four.is_none_or(|four| bytes.is_some_and(|b| b < 1e9) == four)
        };
        let one = |row: &&Json| Some((row["episode"].number()? as usize, value(row)?));
        rows.iter().filter(fits).filter_map(one).collect()
    };
    let speed = |row: &Json| row["characters_per_second"].number();
    let step = |row: &Json| {
        // From episode 14 on a row may teach only the small part: that is other work, and has a column of its own.
        let few = row["training"]["numbers_that_learn"].number().is_some_and(|n| n < 1e8);
        row["training_step_ms"].number().filter(|_| !few)
    };
    let few = |row: &Json| {
        let few = row["training"]["numbers_that_learn"].number().is_some_and(|n| n < 1e8);
        row["training_step_ms"].number().filter(|_| few)
    };
    let (ours, open) = ("nano-tensa", "Qwen/Qwen3-0.6B");
    let columns = [
        column("小模型写字", "每秒几个字", true, &pick(ours, None, &speed)),
        column("小模型训练一步", "毫秒", false, &pick(ours, None, &step)),
        column("Qwen3-0.6B 写字,FP32", "每秒几个 token", true, &pick(open, Some(false), &speed)),
        column("Qwen3-0.6B 写字,4 比特", "每秒几个 token", true, &pick(open, Some(true), &speed)),
        column("Qwen3-0.6B 训练一步,全部权重", "毫秒", false, &pick(open, Some(false), &step)),
        column("Qwen3-0.6B 教一步,只学旁边的", "毫秒", false, &pick(open, None, &few)),
    ];

    let mut strips = vec![];
    for (weights, end) in STRIPS {
        println!("\n一个 token,{weights},前面 64 个");
        println!("| 集 | 至少 毫秒 | 实测 毫秒 | GPU 毫秒 | 上限的几成 |\n| --- | --- | --- | --- | --- |");
        let mut last = vec![];
        for episode in 6..=11 {
            // Episode 9 is the first with 4 bits, and its file has no second name.
            let path = match (episode, end) {
                (6, "") => "film/gap.json".to_string(),
                (9, "-four") => "film/gap-09.json".to_string(),
                (9, "") | (6..=8, "-four") => continue,
                _ => format!("film/gap-{episode:02}{end}.json"),
            };
            let file = read(&path);
            if file.is_none() && episode < 12 {
                continue;
            }

            let token = file.as_ref().and_then(|file| after_64(&file["one_token"]));
            let number = |name: &str| token.as_ref().and_then(|token| token[name].number());
            let [least, wall, gpu, share] =
                ["at_least_ms", "wall_ms", "gpu_ms", "share_of_ceiling"].map(number);
            println!(
                "| {episode} | {} | {} | {} | {} |",
                shown(least, 3),
                shown(wall, 3),
                shown(gpu, 3),
                shown(share, 3)
            );
            strips.push(format!(
                "{{\"weights\":{weights:?},\"episode\":{episode},\"at_least_ms\":{},\"wall_ms\":{},\"gpu_ms\":{},\"share_of_ceiling\":{}}}",
                json(least),
                json(wall),
                json(gpu),
                json(share)
            ));
            if let Some(apart) = file.as_ref().and_then(|file| after_64(&file["apart"])) {
                let line = |step: &Json| Some((step["ms"].number()?, step["title"].text()?.to_string()));
                last = apart["steps"].list().iter().filter_map(line).collect();
            }
        }
        println!("最近量过的一条,拆开:");
        last.iter().for_each(|(ms, title)| println!("  {ms:>8.3} 毫秒  {title}"));
    }
    // Since episode 12 one token starts before the last one is read, so a strip measures a text that goes on and on:
    // the same work, but another way to look at it. Episode 11 is measured this way as well, in the same run.
    let mut on_and_on = vec![];
    println!("\n一直往下写,前面 64 个多一点:每秒几个 token,上限的几成");
    println!("| 集 | 权重 | 怎么跑 | 每秒 | 上限的几成 |\n| --- | --- | --- | --- | --- |");
    for episode in [12, 16] {
        for (weights, end) in STRIPS {
            let file = read(&format!("film/gap-{episode}{end}.json"));
            let Some(file) = file.filter(|file| matches!(file["provisional"], Json::Bool(false))) else {
                println!("| {episode} | {weights} | 【待量】 | 【待量】 | 【待量】 |");
                continue;
            };
            let Some(length) = file["lengths"].list().get(1) else { continue };
            for rung in length["rungs"].list() {
                let name = rung["rung"].text().unwrap_or("");
                let [speed, share] = ["tokens_per_second", "share_of_ceiling"].map(|key| rung[key].number());
                println!("| {episode} | {weights} | {name} | {} | {} |", shown(speed, 1), shown(share, 3));
                on_and_on.push(format!(
                    "{{\"episode\":{episode},\"weights\":{weights:?},\"way\":{name:?},\"tokens_per_second\":{},\"share_of_ceiling\":{}}}",
                    json(speed),
                    json(share)
                ));
            }
        }
    }
    save(
        "film/whole-table.json",
        &format!(
            "\"from\":\"film/pace.json and film/gap*.json\",\"columns\":[\n{}\n],\n\"one_token_after_64\":[\n{}\n],\n\"on_and_on\":[\n{}\n]",
            columns.join(",\n"),
            strips.join(",\n"),
            on_and_on.join(",\n")
        ),
    )
}
