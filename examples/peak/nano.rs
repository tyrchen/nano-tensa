//! A longer training of our own small model with every recipe: do the losses of 32 bits and of mixed precision lie
//! on each other? As a yardstick, the same model in FP32 that only sees the poems in another order.

use nano_tensa::data::{Rng, Vocab, batch, load_poems};
use nano_tensa::gpu::Gpu;
use nano_tensa::mixed::{Recipe, Trainer};
use nano_tensa::model::{CONFIG, Model};
use nano_tensa::train::{BATCH, SEED, evaluate};

pub const STEPS: usize = 1000;
const EVERY: usize = 25;

/// Its name, the recipe, and the seed of the order of the poems.
pub fn runs() -> [(&'static str, Recipe, u64); 7] {
    let narrow_moments = Recipe { narrow_moments: true, ..Recipe::BF16 };
    [
        ("FP32", Recipe::FP32, SEED),
        ("FP32, another order", Recipe::FP32, SEED + 1),
        ("BF16", Recipe::BF16, SEED),
        ("BF16, averages in BF16", narrow_moments, SEED),
        ("FP16, loss x 1024", Recipe::fp16(1024.0), SEED),
        ("FP16, loss not scaled", Recipe::fp16(1.0), SEED),
        ("FP16, loss x 65536", Recipe::fp16(65536.0), SEED),
    ]
}

/// As train.rs: climb for the first 100 steps, then glide down along a cosine.
fn learning_rate(step: usize, steps: usize) -> f32 {
    let warm = ((step + 1) as f32 / 100.0).min(1.0);
    let progress = step as f32 / steps as f32;
    1e-3 * warm * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()))
}

/// Train from the same start as train.rs. Returns the average loss of every 25 steps, and the loss on poems it never
/// saw at the start and every 250 steps.
pub fn train(gpu: &Gpu, recipe: Recipe, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let vocab = Vocab::load();
    let (poems, held_out) = (load_poems("data/train.txt", &vocab), load_poems("data/val.txt", &vocab));
    let model = Model::new(gpu, CONFIG, SEED);
    let mut trainer = Trainer::new(gpu, &model, recipe);
    let mut rng = Rng(seed);
    let mut order: Vec<&Vec<u32>> = vec![];
    let (mut train, mut val) = (vec![], vec![]);
    let (mut sum, mut count) = (0.0, 0);
    for step in 0..=STEPS {
        if step % 250 == 0 {
            val.push(evaluate(gpu, &model, &held_out));
            println!("    第 {step} 步,检验损失 {:.4}", val.last().unwrap());
        }
        if step == STEPS {
            break;
        }
        if order.len() < BATCH {
            order = poems.iter().collect();
            rng.shuffle(&mut order);
        }
        let chosen = order.split_off(order.len() - BATCH);
        let (inputs, targets) = batch(&chosen, CONFIG.context);
        let counted = targets.iter().filter(|&&t| t != nano_tensa::data::PADDING).count();
        let pieces = [[gpu.ids(&inputs), gpu.ids(&targets)]];
        let losses = trainer.step(&pieces, BATCH, learning_rate(step, STEPS), counted);
        sum += gpu.read(&losses[0]).iter().map(|&x| x as f64).sum::<f64>();
        count += counted;
        if (step + 1) % EVERY == 0 {
            train.push(sum / count as f64);
            (sum, count) = (0.0, 0);
        }
    }
    (train, val)
}
