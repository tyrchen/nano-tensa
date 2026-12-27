//! The strip of one token once more: how far from the ceiling, and where does the time go? The model and the ceiling are
//! those of examples/gap. There every token was measured by itself, always after the same tokens; here the text goes on
//! and on, because that is what this episode is about.

use crate::Limits;
use crate::bench::Bench;
use crate::kinds::{Kind, kinds};
use crate::ladder::{RUNGS, WARM_UP, read, run};
use crate::model::{self, Shape, Work};
use crate::paper::Numbers;
use nano_tensa::ahead::Writer;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::replay::Step;
use std::error::Error;

const LENGTHS: [usize; 9] = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
const APART: [usize; 2] = [64, 1024];
const COUNT: usize = 12;
const RUNS: usize = 9;

const KINDS: [Kind; 5] = [
    ("weights", "层里的权重乘法"),
    ("table", "和整张词表比对"),
    ("attention", "注意力"),
    ("cache", "缓存:只添新的"),
    ("small", "其余的小计算"),
];

/// Returns what goes into film/gap-12.json or film/gap-12-four.json, and whether the weights are in 4 bits.
pub fn strip(bench: &Bench, limits: &Limits, folder: &str) -> Result<(String, bool), Box<dyn Error>> {
    let gpu = Gpu::new();
    let model = Model::open(&gpu, folder)?;
    let four = model.four();
    let label = if four { "4 bit" } else { "FP32" };
    let numbers = if four { Numbers::Ours } else { Numbers::Fp32 };
    let shape = Shape { numbers, ..model::load(&format!("{folder}/config.json"))? };
    let weight_bytes: usize = model.weights.iter().map(|w| w.bytes()).sum();
    // The bytes that must be read for a token, the weights alone, and the least time in milliseconds.
    let floor = |past: usize| {
        let work = Work { batch: 1, chars: 1, past, train: false };
        let paper = shape.run(work);
        assert_eq!(paper.weight_bytes(), weight_bytes, "the engine holds other weights than we counted");
        let products: usize = paper.commands.iter().map(|c| c.multiplications).sum();
        let bytes = shape.floor_bytes(work, weight_bytes) as f64;
        (2.0 * products as f64 / limits.compute).max(bytes / limits.read) / 1e6
    };
    let (mut lengths, mut parts) = (vec![], vec![]);
    for past in LENGTHS {
        let from = past + WARM_UP;
        let least = (from..from + COUNT).map(floor).sum::<f64>() / COUNT as f64;
        let cache = read(&gpu, &model, past);
        let mut rows = vec![];
        let mut last = None;
        // Everything as in episode 11; the CPU still chooses; and the GPU chooses and goes ahead.
        for rung in [0, 8, 10].map(|i| &RUNGS[i]) {
            let name = format!("{label} {past} {}", rung.name);
            let time = bench.runs(&name, RUNS, false, || run(&gpu, &model, &cache, rung, COUNT));
            println!(
                "  {name:<44} {:>7.2} 毫秒,每秒 {:>6.1} 个,上限的 {:.1} %",
                time.ms,
                1e3 / time.ms,
                least / time.ms * 100.0
            );
            rows.push(format!(
                "{{\"rung\":{:?},\"tokens_per_second\":{:.2},\"share_of_ceiling\":{:.4},{}}}",
                rung.name,
                1e3 / time.ms,
                least / time.ms,
                time.json
            ));
            last = Some(time);
        }
        lengths.push(format!(
            "{{\"already_there\":[{from},{}],\"at_least_ms\":{least:.4},\"cannot_exceed_per_second\":{:.2},\"rungs\":[\n  {}]}}",
            from + COUNT,
            1e3 / least,
            rows.join(",\n  ")
        ));
        if !APART.contains(&past) {
            continue;
        }

        // The strip. The commands of one token, one kind at a time.
        let whole = last.unwrap();
        RUNGS[8].set(&gpu);
        let mut writer = Writer::after(&gpu, &model, cache, true);
        let mut newest = gpu.ids(&[7]);
        (0..WARM_UP + COUNT / 2).for_each(|_| newest = writer.next(&newest));
        let vocab = model.config.vocab;
        let kind = |step: &Step| match step.name.as_str() {
            "matmul_one_row" | "matmul_four" if step.numbers[1] as usize == vocab => "table",
            "matmul_one_row" | "matmul_four" => "weights",
            "attend_row" => "attention",
            "put_rows" => "cache",
            _ => "small",
        };
        let all =
            kinds(bench, &gpu, &format!("{label} {past}"), writer.recording().unwrap(), &KINDS, 4, kind);
        // The part of the ceiling that belongs to each kind: weights, keys and values, but no results in between.
        let bytes_of = |wanted: &dyn Fn(&nano_tensa::gpu::Tensor) -> bool| {
            model.weights.iter().filter(|w| wanted(w)).map(|w| w.bytes()).sum::<usize>() as f64
        };
        let norms = bytes_of(&|w| w.shape[1] == 1);
        let table = bytes_of(&|w| w.shape[1] == vocab);
        let ms = |bytes: f64| bytes / limits.read / 1e6;
        let must = |name: &str| match name {
            "weights" => ms(weight_bytes as f64 - norms - table),
            "table" => ms(table),
            "small" => ms(norms),
            "attention" => least - ms(weight_bytes as f64),
            _ => 0.0,
        };
        let mut steps = vec![("ceiling".to_string(), "上限:躲不掉的字节 ÷ 搬运速度".to_string(), least)];
        let mut together = 0.0;
        for alone in &all {
            let ms = alone.time.field("gpu_ms");
            together += ms;
            steps.push((alone.kind.0.into(), alone.kind.1.into(), ms - must(alone.kind.0)));
        }
        let busy = whole.field("gpu_ms");
        steps.push(("together".into(), "合在一起跑,和单独相加的差".into(), busy - together));
        steps.push(("still".into(), "GPU 停着".into(), whole.field("gpu_stands_still_ms")));
        let sum: f64 = steps.iter().map(|step| step.2).sum();
        let lines: Vec<String> = steps
            .iter()
            .map(|(name, title, ms)| {
                println!("  {ms:>9.3} 毫秒  {title}");
                format!("{{\"step\":{name:?},\"title\":{title:?},\"ms\":{ms:.4}}}")
            })
            .collect();
        println!("  {sum:>9.3} 毫秒  合计;实测 {:.3}", whole.ms);
        let alone: Vec<String> = all
            .iter()
            .map(|a| format!("{{\"kind\":{:?},\"commands\":{},{}}}", a.kind.0, a.commands, a.time.json))
            .collect();
        parts.push(format!(
            "{{\"already_there\":[{from},{}],\"wall_ms\":{:.4},\"sum_ms\":{sum:.4},\n\"steps\":[\n{}\n],\n\"alone\":[\n{}\n]}}",
            from + COUNT,
            whole.ms,
            lines.join(",\n"),
            alone.join(",\n")
        ));
    }
    let json = format!(
        "\"weights\":{label:?},\"weight_bytes\":{weight_bytes},\"limits\":{{\"gigabytes_per_second\":{},\"gflops\":{}}},\n\"lengths\":[\n{}\n],\n\"apart\":[\n{}\n]",
        limits.read,
        limits.compute,
        lengths.join(",\n"),
        parts.join(",\n")
    );
    Ok((json, four))
}
