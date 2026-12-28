//! What is the new kernel good for? With few examples a model soon knows them by heart, and gets worse at poems it has
//! not seen. Does it help to drop some of the input of the small part? Three seeds each, and only the seeds, the
//! examples and the share that stays are different. Judged by the loss on poems that nobody has taught.

use crate::learn::poems;
use crate::{Result, save};
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::tune::{Plan, Tuner, evaluate, leaks, teach};
use nano_tensa::words::Words;
use nano_tensa::{small, together};
use std::time::{Duration, Instant};

const FEW: usize = 64;
const STEPS: usize = 240;
const LOOK: usize = 40;
const HOME: &str = "out/whole/dice";

pub fn dice(folder: &str) -> Result<()> {
    std::fs::create_dir_all(HOME)?;
    let deadline = Instant::now() + Duration::from_secs(150);
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let [lessons, held] = poems(&words);
    let mut rows = vec![];
    for seed in [14, 15, 16] {
        // Other examples for every seed, and they are the same for every share.
        let from = (seed as usize - 14) * FEW;
        let few = &lessons[from..from + FEW];
        assert!(!few.is_empty() && !held.is_empty() && leaks(few, &held) == 0);
        for keep in [1.0f32, 0.9, 0.5] {
            let path = format!("{HOME}/{keep}-{seed}.json");
            if !std::fs::exists(&path)? {
                if Instant::now() > deadline {
                    println!("还没做完,再运行一次会接着做");
                    std::process::exit(3);
                }
                let gpu = Gpu::new();
                let mut model = Model::open(&gpu, folder)?;
                together::narrow(&gpu, &mut model);
                small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, seed);
                let plan = Plan { steps: STEPS, portion: 4, climb: 10, keep, seed, ..Plan::default() };
                let mut tuner = Tuner::new(&gpu, &model);
                let mut looks = vec![[0.0, evaluate(&gpu, &model, few, 4), evaluate(&gpu, &model, &held, 4)]];
                for until in (LOOK..=STEPS).step_by(LOOK) {
                    teach(&gpu, &model, &mut tuner, few, &plan, until, |line| assert!(line.loss.is_finite()));
                    looks.push([
                        until as f64,
                        evaluate(&gpu, &model, few, 4),
                        evaluate(&gpu, &model, &held, 4),
                    ]);
                }
                let looks: Vec<String> = looks
                    .iter()
                    .map(|[step, taught, unseen]| {
                        format!("{{\"step\":{step},\"taught_loss\":{taught:.5},\"unseen_loss\":{unseen:.5}}}")
                    })
                    .collect();
                std::fs::write(
                    &path,
                    format!("{{\"keep\":{keep},\"seed\":{seed},\"looks\":[{}]}}", looks.join(",")),
                )?;
            }
            let row = std::fs::read_to_string(&path)?;
            println!("{row}");
            rows.push(row);
        }
    }
    save(
        "film/whole-dice.json",
        &format!(
            "\"model\":\"Qwen/Qwen3-0.6B\",\"examples\":{FEW},\"poems_a_step\":8,\"steps\":{STEPS},\"unseen_poems\":{},\"rows\":[\n{}\n]",
            held.len(),
            rows.join(",\n")
        ),
    )
}
