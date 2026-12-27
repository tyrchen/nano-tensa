//! Is it right, on the real model? Learn a few poems by heart, and look: do the frozen weights stay as they are? Do the
//! gradients agree with torch (reference.py in this folder)? Does the folded model say the same? No clock.

use crate::lab::{FOLDER, Lab};
use crate::skills::Skill;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::json::Json;
use nano_tensa::model::Model;
use nano_tensa::small;
use nano_tensa::tune::{Example, Plan, Tuner, evaluate, gather, teach};
use nano_tensa::weights::Weights;
use std::error::Error;
use std::hash::{DefaultHasher, Hash, Hasher};

/// A number that changes if a single bit of the weights does.
fn fingerprint(gpu: &Gpu, weights: &[Tensor]) -> u64 {
    let mut hash = DefaultHasher::new();
    for weight in weights {
        gpu.bytes(weight).hash(&mut hash);
    }
    hash.finish()
}

/// The gradients are compared after so many steps: both matrices have moved, and there is still a loss. Near a loss of 0
/// little is left but rounding.
const EARLY: usize = 10;

/// For reference.py: the small part, the folded model, the texts.
fn for_torch(gpu: &Gpu, model: &Model, folder: &str, examples: &[Example]) -> Result<(), Box<dyn Error>> {
    small::save(gpu, &small::list(gpu, model), false, &format!("{FOLDER}/check-FP32"))?;
    let folded = small::fold_all(gpu, model);
    small::save_model(gpu, &folded, folder, &format!("{FOLDER}/check-folded"), false)?;
    let texts: Vec<String> = examples[..2]
        .iter()
        .map(|x| format!("{{\"tokens\":{:?},\"asked\":{}}}", x.tokens, x.asked))
        .collect();
    std::fs::write(format!("{FOLDER}/check-texts.json"), format!("[{}]", texts.join(",")))?;
    Ok(())
}

pub fn check(folder: &str, four: &str) -> Result<(), Box<dyn Error>> {
    let lab = Lab::new(folder, None)?;
    let gpu = &lab.gpu;
    let split = Skill::Poem.split();
    let examples = lab.examples(&split.train[..8]);
    let plan = Plan { steps: 40, batch: 4, portion: 4, climb: 5, rate: 2e-3, ..Plan::default() };
    let mut rows = vec![];
    for (name, folder) in [("FP32", folder), ("4 bits", four)] {
        let mut model = Model::open(gpu, folder)?;
        let before = evaluate(gpu, &model, &examples, 4);
        small::attach(gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
        let fresh = evaluate(gpu, &model, &examples, 4);
        let print = fingerprint(gpu, &model.weights);
        let mut losses = vec![];
        let mut tuner = Tuner::new(gpu, &model);
        teach(gpu, &model, &mut tuner, &examples, &plan, EARLY, |line| losses.push(line.loss));
        if name == "FP32" {
            for_torch(gpu, &model, folder, &examples)?;
        }
        teach(gpu, &model, &mut tuner, &examples, &plan, plan.steps, |line| losses.push(line.loss));
        let same = print == fingerprint(gpu, &model.weights);
        let after = evaluate(gpu, &model, &examples, 4);
        println!(
            "{name}: 损失 {before:.4},挂上新的 {fresh:.4},{} 步以后 {after:.4};原来的权重一位没变:{same}",
            plan.steps
        );

        // Folded: the scores of the last places of every example.
        let folded = small::fold_all(gpu, &model);
        let (mut same_choice, mut all, mut furthest) = (0, 0, 0.0f32);
        for x in &examples {
            let [(a, x_scores), (b, y_scores)] = [&model, &folded].map(|model| lab.choices(model, &x.tokens));
            same_choice += a.iter().zip(&b).filter(|(a, b)| a == b).count();
            all += a.len();
            let far = x_scores.iter().zip(&y_scores).map(|(a, b)| (a - b).abs());
            furthest = far.fold(furthest, |most, x| if x.is_nan() { f32::INFINITY } else { most.max(x) });
        }
        println!("  折进去:{all} 处选择 {same_choice} 处一样,分数最多差 {furthest:.2e}");
        rows.push(format!(
            "{{\"weights\":{name:?},\"loss_before\":{before:.6},\"loss_with_a_new_small_part\":{fresh:.6},\"loss_after\":{after:.6},\"steps\":{},\"frozen_weights_bit_for_bit\":{same},\"folded_choices\":{all},\"folded_same\":{same_choice},\"folded_furthest_score\":{furthest:e},\"losses\":{:?}}}",
            plan.steps,
            losses.iter().map(|x| (x * 1e4).round() / 1e4).collect::<Vec<f64>>()
        ));
        drop((model, folded));
        gpu.tidy();
    }

    // torch, if reference.py has run.
    let mut torch = "null".to_string();
    if let Ok(theirs) = Weights::open(&format!("{FOLDER}/check-grads.safetensors")) {
        let mut model = Model::open(gpu, folder)?;
        small::load(gpu, &mut model, &format!("{FOLDER}/check-FP32"))?;
        let two: Vec<&Example> = examples[..2].iter().collect();
        let found = gather(gpu, &model, &two, 2);
        let told = Json::parse(&std::fs::read_to_string(format!("{FOLDER}/check-torch.json"))?)?;
        let length = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>().sqrt();
        let names = small::list(gpu, &model).into_iter().skip(1).map(|(name, _)| name);
        let mut shares = vec![];
        for (name, grad) in names.zip(&found.grads) {
            let (ours, theirs) = (gpu.read(grad), theirs.read(&name)?);
            let difference = length(&mut ours.iter().zip(&theirs).map(|(&a, &b)| a as f64 - b as f64));
            shares.push(difference / length(&mut theirs.iter().map(|&x| x as f64)));
        }
        shares.sort_by(f64::total_cmp);
        let number = |name: &str| told[name].number().unwrap();
        torch = format!(
            "{{\"after_steps\":{EARLY},\"gradients\":{},\"furthest\":{:e},\"middle\":{:e},\"loss\":{},\"torch_loss\":{},\"torch_loss_of_the_folded_folder\":{},\"torch_choices_of_the_folded_folder\":{},\"of\":{}}}",
            shares.len(),
            shares[shares.len() - 1],
            shares[shares.len() / 2],
            found.loss,
            number("loss"),
            number("folded_loss"),
            number("folded_same"),
            number("places")
        );
        println!("torch: {torch}");
    } else {
        println!("没有 torch 的答案:先运行 examples/tune/reference.py <模型文件夹>,再来一次");
    }
    crate::save(
        "film/tune-check.json",
        &format!(
            "\"model\":\"Qwen/Qwen3-0.6B\",\"examples\":8,\"rows\":[\n{}\n],\n\"torch\":{torch}",
            rows.join(",\n")
        ),
    )
}
