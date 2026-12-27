//! Against the answers of examples/open/reference_step.py (episode 5): the gradients of 310 weights, and 6 steps of
//! AdamW. With every recipe; how far each may be is worked out in film/derivation-13.md before looking. No clock.

use crate::checks::{allowed_gradient, allowed_loss, lost};
use nano_tensa::data::PADDING;
use nano_tensa::gpu::{Gpu, Narrow};
use nano_tensa::json::Json;
use nano_tensa::mixed::{Recipe, Trainer};
use nano_tensa::model::Model;
use nano_tensa::weights::Weights;
use std::error::Error;

fn ids(json: &Json) -> Vec<u32> {
    json.list().iter().filter_map(Json::number).map(|n| n as u32).collect()
}

/// A number for JSON: infinity and no number are null.
fn number(x: f64) -> String {
    if x.is_finite() { format!("{x:e}") } else { "null".into() }
}

/// The recipes against the answers, and FP16 with other scales to see what scaling does.
fn recipes() -> [(&'static str, Recipe); 6] {
    [
        ("FP32", Recipe::FP32),
        ("BF16", Recipe::BF16),
        ("FP16, loss x 1024", Recipe::fp16(1024.0)),
        ("FP16, loss not scaled", Recipe::fp16(1.0)),
        ("FP16, loss x 65536", Recipe::fp16(65536.0)),
        ("FP16, loss x 2^24", Recipe::fp16(16_777_216.0)),
    ]
}

/// Returns what goes into film/peak-answers.json.
pub fn answers(folder: &str, answers: &str) -> Result<String, Box<dyn Error>> {
    let json = Json::parse(&std::fs::read_to_string(format!("{answers}/step.json"))?)?;
    let (ask, answer) = (ids(&json["ask"]), ids(&json["answer"]));
    let right: Vec<f64> = json["losses"].list().iter().filter_map(Json::number).collect();
    let text = [&ask[..], &answer].concat();
    let mut targets = text[1..].to_vec();
    targets[..ask.len() - 1].fill(PADDING); // only the answer counts
    let theirs = Weights::open(&format!("{answers}/grads.safetensors"))?;

    let gpu = Gpu::new();
    let mut rows = vec![];
    {
        let model = Model::open(&gpu, folder)?;
        let names = model.config.layout();
        let layers = model.config.layers;
        let theirs: Vec<Vec<f32>> =
            names.iter().map(|(name, _)| theirs.read(name)).collect::<Result<_, _>>()?;
        for (name, recipe) in recipes() {
            let trainer = Trainer::new(&gpu, &model, recipe);
            let (tokens, given) = (gpu.ids(&text[..text.len() - 1]), gpu.ids(&targets));
            let (grads, _) = trainer.gradients(&tokens, &given, 1);
            let divide = recipe.scale * answer.len() as f32;
            let ours: Vec<Vec<f32>> =
                grads.iter().map(|g| gpu.read(g).iter().map(|x| x / divide).collect()).collect();
            drop((grads, trainer));
            gpu.tidy();
            let ([zero, broken, alive], furthest) = lost(&theirs, &ours);
            // The middle weight too, by the same measure.
            let mut shares: Vec<f64> = theirs
                .iter()
                .zip(&ours)
                .map(|(t, o)| {
                    let d: f64 = t.iter().zip(o).map(|(t, o)| (*t as f64 - *o as f64).powi(2)).sum();
                    let l: f64 = t.iter().map(|t| (*t as f64).powi(2)).sum();
                    (d / l).sqrt()
                })
                .collect();
            shares.sort_by(f64::total_cmp);
            let middle = shares[shares.len() / 2];
            let allowed = recipe.copies.map(|kind| allowed_gradient(kind, layers));
            let within = broken == 0 && allowed.is_none_or(|allowed| furthest <= allowed);
            println!(
                "  {name:<24} 最远 {furthest:.2e},中间 {middle:.2e}(允许 {}),{alive} 个不为 0 的数里 {zero} 个变成 0,{broken} 个溢出",
                allowed.map_or("-".into(), |a| format!("{a:.2e}"))
            );
            rows.push(format!(
                "{{\"recipe\":{name:?},\"gradients\":{},\"furthest\":{},\"middle\":{},\"allowed\":{},\"within\":{within},\"numbers_not_zero_in_the_answer\":{alive},\"became_zero\":{zero},\"ran_over\":{broken}}}",
                names.len(),
                number(furthest),
                number(middle),
                allowed.map_or("null".into(), |a| format!("{a:e}"))
            ));
        }
    }
    gpu.tidy();

    // Six steps with a rate of 1e-5, from the same weights each time.
    let mut steps = vec![];
    for (name, recipe) in recipes().into_iter().take(3) {
        let model = Model::open(&gpu, folder)?;
        let layers = model.config.layers;
        let mut trainer = Trainer::new(&gpu, &model, recipe);
        let mut losses = vec![];
        for (step, right) in right.iter().enumerate() {
            let pieces = [[gpu.ids(&text[..text.len() - 1]), gpu.ids(&targets)]];
            let loss = trainer.step(&pieces, 1, 1e-5, answer.len());
            let loss = gpu.read(&loss[0]).iter().map(|&x| x as f64).sum::<f64>() / answer.len() as f64;
            let allowed = recipe.copies.map_or(1e-3, |kind: Narrow| allowed_loss(kind, layers, *right));
            let within = (loss - right).abs() <= allowed;
            println!("  {name:<24} 第 {step} 步 loss {loss:.6},标准答案 {right:.6},允许差 {allowed:.2e}");
            losses.push(format!(
                "{{\"step\":{step},\"loss\":{loss},\"reference\":{right},\"allowed\":{allowed:e},\"within\":{within}}}"
            ));
        }
        steps.push(format!("{{\"recipe\":{name:?},\"steps\":[\n  {}]}}", losses.join(",\n  ")));
        drop(trainer);
        drop(model);
        gpu.tidy();
    }
    Ok(format!(
        "\"answers_from\":\"examples/open/reference_step.py\",\n\"gradients\":[\n{}\n],\n\"six_steps\":[\n{}\n]",
        rows.join(",\n"),
        steps.join(",\n")
    ))
}
