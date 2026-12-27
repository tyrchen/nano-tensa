//! Every rung must give the same answers: the 574 tokens of episode 5, and the gradients of one training step. The
//! answers come from examples/open/reference.py and reference_step.py. No clock.

use crate::ladder::{RUNGS, Rung, Way};
use nano_tensa::ahead;
use nano_tensa::data::{PADDING, Rng};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::json::Json;
use nano_tensa::learner::Learner;
use nano_tensa::model::Model;
use nano_tensa::replay::{Change, Line};
use nano_tensa::tape::Tape;
use nano_tensa::weights::Weights;
use nano_tensa::words::Words;
use nano_tensa::write::{pick, write};
use std::error::Error;

fn ids(json: &Json) -> Vec<u32> {
    json.list().iter().filter_map(Json::number).map(|n| n as u32).collect()
}

/// Write until one of the ends, and the end too. No more than `room` tokens.
fn answer(gpu: &Gpu, model: &Model, rung: &Rung, question: &[u32], room: usize, ends: &[u32]) -> Vec<u32> {
    let mut done = false;
    if matches!(rung.way, Way::GpuChooses | Way::TwoAhead) {
        return ahead::write_ahead(gpu, model, question, room, |id| !ends.contains(&id));
    }
    let choose = |scores: &[f32]| {
        let next = pick(scores, 0.0, &mut Rng(0));
        let stop = std::mem::replace(&mut done, ends.contains(&next));
        (!stop).then_some(next)
    };
    match rung.way {
        Way::Anew => write(gpu, model, question, room, choose),
        _ => ahead::write(gpu, model, question, room, choose),
    }
}

/// The tokens of episode 5 on every rung.
fn tokens(folder: &str, answers: &str, weights: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let gpu = Gpu::new();
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let ends = [words.mark("<|im_end|>"), words.mark("<|endoftext|>")];
    let model = Model::open(&gpu, folder)?;
    let cases = Json::parse(&std::fs::read_to_string(format!("{answers}/greedy/cases.json"))?)?;
    let (mut rows, mut first) = (vec![], vec![]);
    for rung in &RUNGS {
        // One way to let the GPU choose is enough here: the two differ only in when the CPU looks.
        if rung.way == Way::GpuChooses {
            continue;
        }
        rung.set(&gpu);
        let (mut all, mut same, mut as_first, mut place) = (0, 0, 0, 0);
        for case in cases.list() {
            let (question, right) = (ids(&case["ids"]), ids(&case["greedy"]));
            let ours = answer(&gpu, &model, rung, &question, right.len(), &ends);
            gpu.tidy();
            if rung.line == Line::Stops {
                first.push(ours.clone());
            }
            all += right.len();
            same += ours.iter().zip(&right).take_while(|(a, b)| a == b).count();
            as_first += ours.iter().zip(&first[place % cases.list().len()]).filter(|(a, b)| a == b).count();
            place += 1;
        }
        let ours: usize = first[..cases.list().len()].iter().map(Vec::len).sum();
        println!(
            "  {weights} {}: {same}/{all} 和标准答案相同,{as_first}/{ours} 和第 11 集的走法相同",
            rung.name
        );
        assert_eq!(as_first, ours, "{} chooses something else", rung.name);
        rows.push(format!(
            "{{\"weights\":{weights:?},\"rung\":{:?},\"tokens\":{all},\"as_the_reference\":{same},\"as_in_episode_11\":{as_first}}}",
            rung.name
        ));
    }
    Ok(rows)
}

/// The gradients on every line, and from a recording that is played again.
fn gradients(folder: &str, answers: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let json = Json::parse(&std::fs::read_to_string(format!("{answers}/step.json"))?)?;
    let (ask, answer) = (ids(&json["ask"]), ids(&json["answer"]));
    let losses: Vec<f64> = json["losses"].list().iter().filter_map(Json::number).collect();
    let text = [&ask[..], &answer].concat();
    let mut targets = text[1..].to_vec();
    targets[..ask.len() - 1].fill(PADDING); // only the answer counts
    let theirs = Weights::open(&format!("{answers}/grads.safetensors"))?;

    let gpu = Gpu::new();
    let model = Model::open(&gpu, folder)?;
    let names = model.config.layout();
    let work = || {
        let (tokens, targets) = (gpu.ids(&text[..text.len() - 1]), gpu.ids(&targets));
        let mut tape = Tape::forgetful(&gpu);
        let scores = model.forward(&mut tape, &tokens, 1, None);
        let loss = tape.cross_entropy(scores, &targets);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        let gradients = tape.nodes[..names.len()].iter().map(|node| node.grad.clone().unwrap());
        gradients.collect::<Vec<Tensor>>()
    };
    let length = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>().sqrt();
    let compare = |ours: &[Tensor]| -> Result<[f64; 2], Box<dyn Error>> {
        let mut shares = vec![];
        for (ours, (name, _)) in ours.iter().zip(&names) {
            let ours = gpu.read(ours);
            let ours = ours.iter().map(|&x| x as f64 / answer.len() as f64);
            let theirs: Vec<f64> = theirs.read(name)?.into_iter().map(f64::from).collect();
            let difference = length(&mut ours.zip(&theirs).map(|(a, b)| a - b));
            shares.push(difference / length(&mut theirs.iter().copied()));
        }
        shares.sort_by(f64::total_cmp);
        Ok([shares[shares.len() - 1], shares[shares.len() / 2]])
    };
    let mut rows = vec![];
    let mut row = |way: &str, [furthest, middle]: [f64; 2]| {
        println!("  {} 个梯度,{way}:最远 {furthest:.2e},中间 {middle:.2e}", names.len());
        assert!(furthest < 1e-2, "{way}: a gradient is far from the reference");
        rows.push(format!(
            "{{\"way\":{way:?},\"gradients\":{},\"furthest\":{furthest:e},\"middle\":{middle:e}}}",
            names.len()
        ));
    };
    for line in [Line::Stops, Line::Early, Line::SideBySide, Line::Planned] {
        gpu.line.set(line);
        row(&format!("{line:?}"), compare(&work())?);
        gpu.tidy();
    }
    let (old, recording) = gpu.record(work);
    gpu.wait();
    let new: Vec<Tensor> = old.iter().map(|old| gpu.empty(old.shape)).collect();
    let tensors: Vec<(&Tensor, &Tensor)> = old.iter().zip(&new).collect();
    gpu.play(&recording, &Change { tensors: &tensors, ..Change::default() })?;
    row("played again", compare(&new)?);
    drop((old, new, recording));
    gpu.tidy();

    // And step after step, with an update of the weights each time.
    let mut learner = Learner::new(&gpu, &model);
    for (step, right) in losses.iter().enumerate() {
        let (tokens, targets) = (gpu.ids(&text[..text.len() - 1]), gpu.ids(&targets));
        let loss = learner.step(&tokens, &targets, 1, 1e-5, answer.len());
        let loss = gpu.read(&loss).iter().map(|&x| x as f64).sum::<f64>() / answer.len() as f64;
        println!(
            "  第 {step} 步,{}:loss {loss:.6},标准答案 {right:.6}",
            if step > 0 { "重放" } else { "录" }
        );
        assert!((loss - right).abs() < 1e-3);
        rows.push(format!(
            "{{\"way\":\"learner\",\"step\":{step},\"played\":{},\"loss\":{loss},\"reference\":{right}}}",
            step > 0
        ));
    }
    Ok(rows)
}

/// Returns what goes into film/replay-answers.json.
pub fn answers(folder: &str, four: &str, answers: &str) -> Result<String, Box<dyn Error>> {
    let mut rows = tokens(folder, answers, "FP32")?;
    rows.extend(tokens(four, answers, "4 bit")?);
    let gradients = gradients(folder, answers)?;
    Ok(format!("\"tokens\":[\n{}\n],\n\"training\":[\n{}\n]", rows.join(",\n"), gradients.join(",\n")))
}
