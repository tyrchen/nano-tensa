//! Take one part of the Transformer away, train again from the same start on the same poems, and read
//! what comes out. A finished run is kept in out/parts/, so starting again goes on with the next one.

use crate::Lab;
use crate::form::Ruler;
use crate::json::{lines, num};
use crate::open::{How, WHOLE, exam, loss_of, same_as_the_engine, write_many};
use nano_tensa::data::{END, Rng};
use nano_tensa::gpu::Tensor;
use nano_tensa::model::{CONFIG, Model};
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, BATCH, OPENING, SEED, TEMPERATURE, total};
use std::{fs, io};

const STEPS: usize = 3000;
const PROMPT: &str = "床前明月";

/// A copy of the private schedule in src/train.rs; the run with every part proves that it is the same.
fn schedule(step: usize) -> f32 {
    let warm = ((step + 1) as f32 / 100.0).min(1.0);
    let progress = step as f32 / STEPS as f32;
    1e-3 * warm * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()))
}

fn plans() -> Vec<(&'static str, How)> {
    vec![
        ("whole", WHOLE),
        ("no attention", How { attention: false, ..WHOLE }),
        ("no places", How { places: false, ..WHOLE }),
        ("no feed-forward", How { feed_forward: false, ..WHOLE }),
        ("no residual", How { residual: false, ..WHOLE }),
        ("no norm", How { norm: false, ..WHOLE }),
        ("no mask", How { mask: false, ..WHOLE }),
    ]
}

/// How many numbers the model really uses. The others stay in the file but nothing reads them.
fn used(how: &How) -> usize {
    let (dim, layers) = (CONFIG.dim, CONFIG.layers);
    let mut count = CONFIG.parameters();
    if !how.attention {
        count -= layers * 4 * dim * dim;
    }
    if !how.places {
        count -= CONFIG.context * dim;
    }
    if !how.feed_forward {
        count -= layers * 8 * dim * dim;
    }
    count
}

fn write(lab: &Lab, model: &Model, how: &How, opening: &str, temperature: f32, seeds: &[u64]) -> Vec<String> {
    let openings = vec![lab.encode(opening); seeds.len()];
    // Without the mask an old character looks different once a new one has come: no cache then.
    let poems = write_many(&lab.gpu, model, how, &openings, temperature, seeds, how.mask);
    poems.iter().map(|p| lab.vocab.decode(p)).collect()
}

fn run(lab: &Lab, name: &str, how: &How) -> (String, Model) {
    let (gpu, steps) = (&lab.gpu, if lab.smoke { 3 } else { STEPS });
    let model = Model::new(gpu, CONFIG, SEED);
    let zeros: Vec<Tensor> = model.weights.iter().map(|w| gpu.tensor(&vec![0.0; w.len()], w.shape)).collect();
    let (mut optimizer, mut rng) = (AdamW::new(gpu, &model), Rng(SEED));
    let mut order: Vec<&Vec<u32>> = vec![];
    let (mut train, mut val, mut honest, mut samples) = (vec![], vec![], vec![], vec![]);
    let (mut recent, mut recent_count, mut broke) = (0.0, 0, None);
    for step in 0..=steps {
        let sampling = step == steps || step == 0 || (step % 25 == 0 && (step / 25).is_power_of_two());
        if sampling || step % 250 == 0 {
            let loss = exam(gpu, &model, how, &lab.held_out);
            val.push(format!("[{step},{}]", num(loss)));
            if !how.mask {
                let covered = How { mask: true, ..*how };
                honest.push(format!("[{step},{}]", num(exam(gpu, &model, &covered, &lab.held_out))));
            }
            if sampling {
                let text = write(lab, &model, how, OPENING, TEMPERATURE, &[SEED]).remove(0);
                let likeliest = write(lab, &model, how, PROMPT, 0.0, &[SEED]).remove(0);
                println!("{name:>16} {step:>5}  held-out {loss:.3}  {text}  | {likeliest}");
                samples.push(format!(
                    "{{\"step\":{step},\"held_out_loss\":{},\"text\":{text:?},\"likeliest\":{likeliest:?}}}",
                    num(loss)
                ));
            }
        }
        if step == steps || broke.is_some() {
            break;
        }
        if order.len() < BATCH {
            order = lab.poems.iter().collect();
            rng.shuffle(&mut order);
        }
        let chosen = order.split_off(order.len() - BATCH);
        let mut tape = Tape::new(gpu);
        let (loss, counted) = loss_of(&mut tape, &model, how, &chosen);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        // A weight that is not used has no gradient, and AdamW wants one for each.
        for (node, zero) in tape.nodes.iter_mut().zip(&zeros) {
            node.grad.get_or_insert_with(|| zero.clone());
        }
        optimizer.step(&tape, &model, schedule(step), counted);
        let sum = total(gpu, &tape.value(loss));
        if !sum.is_finite() {
            println!("{name:>16} {step:>5}  the loss is no longer a number");
            broke = Some(step);
        }
        recent += sum;
        recent_count += counted;
        if (step + 1) % 10 == 0 {
            train.push(format!("[{},{}]", step + 1, num(recent / recent_count as f64)));
            (recent, recent_count) = (0.0, 0);
        }
    }

    let seeds: Vec<u64> = (1..=lab.many(200) as u64).collect();
    let ruler = Ruler::new(lab);
    let mut poems = vec![];
    for some in seeds.chunks(100) {
        let openings = vec![lab.encode(OPENING); some.len()];
        poems.extend(write_many(gpu, &model, how, &openings, TEMPERATURE, some, how.mask));
    }
    let counts = ruler.count(&poems);
    let first: Vec<String> = poems.iter().take(10).map(|p| format!("{:?}", lab.vocab.decode(p))).collect();
    println!("{name:>16}  {} of {} poems are regular", counts.regular, counts.poems);
    let text = format!(
        "{{\"name\":{name:?},\"parameters_used\":{},\"steps\":{steps},\"stopped_being_a_number_at\":{},\n\
         \"train_loss_every_10\":[{}],\n\"held_out_loss\":[{}],\n\"held_out_loss_with_the_mask_on\":[{}],\n\
         \"samples\":{},\n\"poems_seed_1_to_10\":{},\n\"count\":{}}}",
        used(how),
        broke.map_or("null".to_string(), |s: usize| s.to_string()),
        train.join(","),
        val.join(","),
        honest.join(","),
        lines(&samples),
        lines(&first),
        counts.json()
    );
    (text, model)
}

/// The held-out loss of a guesser that knows only how often each character occurs in the training poems.
fn by_frequency(lab: &Lab) -> f64 {
    let mut seen = vec![1.0f64; CONFIG.vocab]; // one for free, so that no character is impossible
    let with_end = |p: &Vec<u32>| p.iter().copied().chain([END]).collect::<Vec<u32>>();
    lab.poems.iter().flat_map(with_end).for_each(|c| seen[c as usize] += 1.0);
    let sum: f64 = seen.iter().sum();
    let all: Vec<u32> = lab.held_out.iter().flat_map(with_end).collect();
    all.iter().map(|&c| -(seen[c as usize] / sum).ln()).sum::<f64>() / all.len() as f64
}

pub fn parts(lab: &Lab) -> io::Result<()> {
    let folder = if lab.smoke { "out/smoke/parts" } else { "out/parts" };
    fs::create_dir_all(folder)?;
    same_as_the_engine(lab, &lab.trained());
    let mut all = vec![];
    for (name, how) in plans() {
        let path = format!("{folder}/{}", name.replace(' ', "-"));
        if lab.smoke || !fs::exists(format!("{path}.json"))? {
            let (text, model) = run(lab, name, &how);
            if name == "whole" && !lab.smoke {
                let same = |a: &Tensor, b: &Tensor| lab.gpu.read(a) == lab.gpu.read(b);
                assert!(
                    model.weights.iter().zip(&lab.trained().weights).all(|(a, b)| same(a, b)),
                    "not the training that made out/model.bin"
                );
                println!("the run with every part ends in exactly the weights of out/model.bin");
            }
            model.save(&lab.gpu, &format!("{path}.bin"))?;
            fs::write(format!("{path}.json"), text)?;
        }
        all.push(fs::read_to_string(format!("{path}.json"))?);
    }
    let real = Ruler::new(lab).count(&lab.held_out);
    let head = format!(
        "\"opening\":{OPENING:?},\"temperature\":{TEMPERATURE},\"likeliest_opening\":{PROMPT:?},\n\
         \"held_out_loss_by_frequency_alone\":{},\n\"held_out_poems\":{}",
        num(by_frequency(lab)),
        real.json()
    );
    lab.save("parts.json", &format!("{{{head},\n\"runs\":{}}}\n", lines(&all)))
}
