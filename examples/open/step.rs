//! Does the way back still work on an open model? Teach it one answer, and compare the loss
//! and every gradient with those of torch, which `reference_step.py` wrote down.

use nano_tensa::attention::Attention;
use nano_tensa::data::PADDING;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::model::Model;
use nano_tensa::replay::Line;
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, total};
use nano_tensa::weights::Weights;
use std::error::Error;
use std::fs;
use std::time::Instant;

pub fn step(
    folder: &str,
    answers: &str,
    stream: bool,
    fuse: bool,
    replay: bool,
) -> Result<(), Box<dyn Error>> {
    let json = Json::parse(&fs::read_to_string(format!("{answers}/step.json"))?)?;
    let numbers = |field: &str| json[field].list().iter().filter_map(Json::number).collect::<Vec<f64>>();
    let ids = |field: &str| numbers(field).into_iter().map(|n| n as u32).collect::<Vec<u32>>();
    let (ask, answer, expected) = (ids("ask"), ids("answer"), numbers("losses"));

    // Only the answer counts; what the user asked is not something to learn.
    let text = [&ask[..], &answer].concat();
    let (tokens, mut targets) = (&text[..text.len() - 1], text[1..].to_vec());
    targets[..ask.len() - 1].fill(PADDING);

    let gpu = Gpu::new();
    gpu.fuse.set(if fuse { Fuse::Best } else { Fuse::Off });
    gpu.line.set(if replay { Line::Planned } else { Line::Stops });
    if stream {
        gpu.attention.set(Attention::Stream);
    }
    let model = Model::open(&gpu, folder)?;
    let names = model.config.layout();
    println!("weights: {} bytes on the GPU", gpu.memory());
    let loaded = gpu.memory();
    let mut optimizer = AdamW::new(&gpu, &model);
    println!("and the optimizer: {} bytes", gpu.memory());

    let ready = gpu.memory();
    let mut steps = vec![];
    let mut gradients = String::new();
    for (step, expected) in expected.iter().enumerate() {
        let clock = Instant::now();
        let mut tape = if fuse { Tape::forgetful(&gpu) } else { Tape::new(&gpu) };
        let (tokens, targets) = (gpu.ids(tokens), gpu.ids(&targets));
        let scores = model.forward(&mut tape, &tokens, 1, None);
        let loss = tape.cross_entropy(scores, &targets);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        let average = total(&gpu, &tape.value(loss)) / answer.len() as f64;
        println!("step {step}: loss {average:.6}, torch {expected:.6}");
        if step == 0 {
            println!("after the way back: {} bytes", gpu.memory());
            // Every gradient: the length of the difference, as a share of the length of torch's.
            let theirs = Weights::open(&format!("{answers}/grads.safetensors"))?;
            let length = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>().sqrt();
            let mut shares = vec![];
            for (i, (name, _)) in names.iter().enumerate() {
                let ours = gpu.read(tape.nodes[i].grad.as_ref().unwrap());
                let ours = ours.iter().map(|&x| x as f64 / answer.len() as f64);
                let theirs: Vec<f64> = theirs.read(name)?.into_iter().map(f64::from).collect();
                let difference = length(&mut ours.zip(&theirs).map(|(a, b)| a - b));
                shares.push((difference / length(&mut theirs.iter().copied()), name));
            }
            shares.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!("{} gradients; the three furthest from torch:", shares.len());
            shares.iter().take(3).for_each(|(share, name)| println!("  {share:.2e} {name}"));
            let (furthest, middle) = (shares[0].0, shares[shares.len() / 2].0);
            println!("  middle one {middle:.2e}");
            gradients = format!(r#""count":{},"furthest":{furthest:e},"middle":{middle:e}"#, shares.len());
        }
        let update = Instant::now();
        optimizer.step(&tape, &model, 1e-5, answer.len());
        gpu.wait();
        let (seconds, update) = (clock.elapsed().as_secs_f64(), update.elapsed().as_secs_f64());
        println!("  {seconds:.2} s, of which the update {update:.2} s");
        steps.push(format!(r#"{{"loss":{average},"torch":{expected},"seconds":{seconds:.3}}}"#));
    }
    println!("at the end: {} bytes", gpu.memory());
    let json = format!(
        r#"{{"tokens":{},"counted":{},"gpu_bytes":{{"weights":{loaded},"with_optimizer":{ready},"with_gradients":{}}},
"gradient_difference_as_share":{{{gradients}}},
"steps":[
{}
]}}
"#,
        tokens.len(),
        answer.len(),
        gpu.memory(),
        steps.join(",\n")
    );
    let path = match (fuse, stream) {
        _ if super::is_other(&model) => "film/open_step-16.json",
        _ if replay => "film/open_step-12.json",
        (true, _) => "film/open_step-11.json",
        (_, true) => "film/open_step-10.json",
        _ => "film/open_step.json",
    };
    fs::write(path, json)?;
    Ok(())
}
