//! Training: guess the next character, measure the surprise, go back, adjust, repeat.

use crate::data::{PADDING, Rng, Vocab, batch, load_poems};
use crate::gpu::{Gpu, Tensor};
use crate::model::{CONFIG, Config, Model};
use crate::tape::{Tape, Var};
use crate::write::{poem_lines, write_poem};
use std::fs::{self, File};
use std::io::{self, Write};
use std::time::Instant;

pub const BATCH: usize = 64;
pub const SEED: u64 = 1;
/// During training the model writes from this opening again and again, with the same luck.
pub const OPENING: &str = "春风";
pub const TEMPERATURE: f32 = 0.8;

/// Gradient descent with a memory: each weight keeps an average of its gradients and of
/// their squares, so that every weight moves at a sensible pace.
pub struct AdamW {
    memory: Vec<(Tensor, Tensor)>,
    steps: i32,
}

impl AdamW {
    pub fn new(gpu: &Gpu, model: &Model) -> AdamW {
        let zeros = |w: &Tensor| gpu.tensor(&vec![0.0; w.len()], w.shape);
        AdamW { memory: model.weights.iter().map(|w| (zeros(w), zeros(w))).collect(), steps: 0 }
    }

    /// What the kernel must know for the next step. `counted` is the number of characters the
    /// loss was added up over.
    pub fn numbers(&mut self, rate: f32, counted: usize) -> [u32; 7] {
        self.steps += 1;
        let (beta1, beta2, decay) = (0.9f32, 0.99f32, 0.1);
        let (fix1, fix2) = (1.0 / (1.0 - beta1.powi(self.steps)), 1.0 / (1.0 - beta2.powi(self.steps)));
        [rate, decay, beta1, beta2, fix1, fix2, 1.0 / counted as f32].map(f32::to_bits)
    }

    /// Update the weights in place from the gradients on the tape.
    pub fn step(&mut self, tape: &Tape, model: &Model, rate: f32, counted: usize) {
        let params = self.numbers(rate, counted);
        for (i, (weight, (mean, square))) in model.weights.iter().zip(&self.memory).enumerate() {
            let grad = tape.nodes[i].grad.as_ref().expect("every weight has a gradient");
            tape.gpu.run("adamw", &[weight, grad, mean, square], &params, [weight.len(), 1, 1]);
        }
    }
}

/// Run a batch forward up to the loss. Returns the loss and how many characters count.
pub fn forward_loss(tape: &mut Tape, model: &Model, poems: &[&Vec<u32>]) -> (Var, usize) {
    let (inputs, targets) = batch(poems, model.config.context);
    let counted = targets.iter().filter(|&&t| t != PADDING).count();
    let (inputs, targets) = (tape.gpu.ids(&inputs), tape.gpu.ids(&targets));
    let scores = model.forward(tape, &inputs, poems.len(), None);
    (tape.cross_entropy(scores, &targets), counted)
}

pub fn total(gpu: &Gpu, loss: &Tensor) -> f64 {
    gpu.read(loss).iter().map(|&x| x as f64).sum()
}

/// The average loss per character over a whole set of poems, without learning from it.
pub fn evaluate(gpu: &Gpu, model: &Model, poems: &[Vec<u32>]) -> f64 {
    let (mut sum, mut count) = (0.0, 0);
    for chunk in poems.iter().collect::<Vec<_>>().chunks(BATCH) {
        let mut tape = Tape::new(gpu);
        let (loss, counted) = forward_loss(&mut tape, model, chunk);
        sum += total(gpu, &tape.finish(loss));
        count += counted;
    }
    sum / count as f64
}

/// Climb for the first 100 steps, then glide down along a cosine.
fn learning_rate(step: usize, steps: usize) -> f32 {
    let warm = ((step + 1) as f32 / 100.0).min(1.0);
    let progress = step as f32 / steps as f32;
    1e-3 * warm * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()))
}

/// Train from scratch. Everything it reports also goes to files in `folder`.
pub fn train(gpu: &Gpu, steps: usize, folder: &str) -> io::Result<()> {
    let vocab = Vocab::load();
    let (poems, held_out) = (load_poems("data/train.txt", &vocab), load_poems("data/val.txt", &vocab));
    assert_eq!(vocab.len(), CONFIG.vocab);
    assert!(poems.iter().chain(&held_out).all(|p| (24..=CONFIG.context).contains(&p.len())));
    fs::create_dir_all(folder)?;
    let mut log = File::create(format!("{folder}/log.jsonl"))?;
    let mut samples = File::create(format!("{folder}/samples.jsonl"))?;

    let model = Model::new(gpu, CONFIG, SEED);
    let mut optimizer = AdamW::new(gpu, &model);
    let mut rng = Rng(SEED);
    let mut order: Vec<&Vec<u32>> = vec![];
    let Config { dim, heads, layers, .. } = CONFIG;
    println!("{}: {} 个参数({layers} 层,{heads} 头,宽 {dim})", gpu.name(), CONFIG.parameters());
    println!("{} 首诗用来训练,{} 首用来检验", poems.len(), held_out.len());

    let clock = Instant::now();
    let (mut recent, mut recent_count) = (0.0, 0);
    for step in 0..=steps {
        // Look at the model from time to time: at 0, 25, 50, 100, 200, ... and at the end.
        let sampling = step == steps || step == 0 || (step % 25 == 0 && (step / 25).is_power_of_two());
        if sampling || step % 250 == 0 {
            let val = evaluate(gpu, &model, &held_out);
            let seconds = clock.elapsed().as_secs_f64();
            println!("第 {step} 步  检验损失 {val:.3}  {seconds:.0} 秒");
            writeln!(log, r#"{{"step":{step},"seconds":{seconds:.2},"val_loss":{val:.4}}}"#)?;
            if sampling {
                let opening = vocab.encode(OPENING).unwrap();
                let poem = write_poem(gpu, &model, &opening, TEMPERATURE, &mut Rng(SEED), |_| ());
                let poem = vocab.decode(&poem);
                println!("\n{}\n", poem_lines(&poem));
                writeln!(
                    samples,
                    r#"{{"step":{step},"seconds":{seconds:.2},"val_loss":{val:.4},"text":{poem:?}}}"#
                )?;
            }
        }
        if step == steps {
            break;
        }

        // One pass over all poems in random order, then shuffle again.
        if order.len() < BATCH {
            order = poems.iter().collect();
            rng.shuffle(&mut order);
        }
        let chosen = order.split_off(order.len() - BATCH);

        let mut tape = Tape::forgetful(gpu);
        let (loss, counted) = forward_loss(&mut tape, &model, &chosen);
        let seed = tape.value(loss); // the end of the tape does not read its seed
        tape.backward(loss, seed);
        optimizer.step(&tape, &model, learning_rate(step, steps), counted);
        let sum = total(gpu, &tape.finish(loss));
        assert!(sum.is_finite(), "the loss is no longer a number");

        recent += sum;
        recent_count += counted;
        if (step + 1) % 10 == 0 {
            let (seconds, loss) = (clock.elapsed().as_secs_f64(), recent / recent_count as f64);
            writeln!(log, r#"{{"step":{},"seconds":{seconds:.2},"train_loss":{loss:.4}}}"#, step + 1)?;
            if (step + 1) % 50 == 0 {
                println!("第 {} 步  训练损失 {loss:.3}", step + 1);
            }
            (recent, recent_count) = (0.0, 0);
        }
    }
    println!("用时 {:.0} 秒,其中 GPU 计算 {:.0} 秒", clock.elapsed().as_secs_f64(), gpu.seconds.get());
    model.save(gpu, &format!("{folder}/model.bin"))
}
