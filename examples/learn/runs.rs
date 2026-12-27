//! Whole training runs that differ in one thing only: the learning rate, or one fault.
//! The healthy run must end in exactly the weights that `train` saved, or the program stops.

use crate::json::{lines, list, num};
use crate::{Lab, tensor_names};
use nano_tensa::data::{PADDING, Rng, batch};
use nano_tensa::gpu::Tensor;
use nano_tensa::model::{CONFIG, Model};
use nano_tensa::tape::{Tape, Var};
use nano_tensa::train::{AdamW, BATCH, OPENING, SEED, TEMPERATURE, evaluate, total};
use nano_tensa::write::write_poem;
use std::io;

/// The shipped training: 3000 steps, and the schedule belongs to that length.
const STEPS: usize = 3000;
const SHIPPED_PEAK: f32 = 1e-3;
const PROMPT: &str = "床前明月";

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// Gradients of earlier batches are never cleared: each new one is added on top.
    NotCleared,
    /// Off by one: the target is the character the model is looking at.
    TargetIsInput,
    /// Off by one the other way: the target is the character after the next.
    TargetTwoAhead,
    /// The poems are taken in the order of the file, the same in every pass.
    NotShuffled,
}

struct Plan {
    name: &'static str,
    /// The shipped schedule times this.
    factor: f32,
    steps: usize,
    fault: Fault,
}

/// A copy of the private schedule in src/train.rs; `rates` proves that it is the same.
fn schedule(step: usize) -> f32 {
    let warm = ((step + 1) as f32 / 100.0).min(1.0);
    let progress = step as f32 / STEPS as f32;
    SHIPPED_PEAK * warm * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()))
}

fn loss_of(tape: &mut Tape, model: &Model, poems: &[&Vec<u32>], fault: Fault) -> (Var, usize) {
    let (inputs, mut targets) = batch(poems, CONFIG.context);
    match fault {
        Fault::TargetIsInput => {
            for (target, &input) in targets.iter_mut().zip(&inputs) {
                if *target != PADDING {
                    *target = input;
                }
            }
        }
        Fault::TargetTwoAhead => {
            for row in targets.chunks_mut(CONFIG.context) {
                row.rotate_left(1);
                row[CONFIG.context - 1] = PADDING;
            }
        }
        _ => (),
    }
    let counted = targets.iter().filter(|&&t| t != PADDING).count();
    let (inputs, targets) = (tape.gpu.ids(&inputs), tape.gpu.ids(&targets));
    let scores = model.forward(tape, &inputs, poems.len(), None);
    (tape.cross_entropy(scores, &targets), counted)
}

fn add(tape: &Tape, a: &Tensor, b: &Tensor) -> Tensor {
    let y = tape.gpu.empty(a.shape);
    tape.gpu.run("add", &[a, b, &y], &[], [a.len(), 1, 1]);
    y
}

/// Train once. `watch` sees the tape after the way back and before the update.
/// Returns the JSON of the run and the model.
fn run(lab: &Lab, plan: &Plan, mut watch: impl FnMut(usize, &Tape, usize)) -> (String, Model) {
    let (gpu, steps) = (&lab.gpu, plan.steps);
    let model = Model::new(gpu, CONFIG, SEED);
    let (mut optimizer, mut rng) = (AdamW::new(gpu, &model), Rng(SEED));
    let mut order: Vec<&Vec<u32>> = vec![];
    let mut old: Option<Vec<Tensor>> = None;
    let (mut train, mut val, mut samples) = (vec![], vec![], vec![]);
    let (mut recent, mut recent_count, mut broke) = (0.0, 0, None);
    for step in 0..=steps {
        let sampling = step == steps || step == 0 || (step % 25 == 0 && (step / 25).is_power_of_two());
        if sampling || step % 250 == 0 {
            let loss = evaluate(gpu, &model, &lab.held_out);
            val.push(format!("[{step},{}]", num(loss)));
            if sampling {
                let write = |opening, temperature| {
                    let opening = lab.vocab.encode(opening).unwrap();
                    let poem = write_poem(gpu, &model, &opening, temperature, &mut Rng(SEED), |_| ());
                    lab.vocab.decode(&poem)
                };
                let (text, likeliest) = (write(OPENING, TEMPERATURE), write(PROMPT, 0.001));
                println!("{:>16} {step:>5}  held-out {loss:.3}  {text}  | {likeliest}", plan.name);
                samples.push(format!(
                    "{{\"step\":{step},\"val_loss\":{},\"text\":{text:?},\"likeliest\":{likeliest:?}}}",
                    num(loss)
                ));
            }
        }
        if step == steps || broke.is_some() {
            break;
        }
        if order.len() < BATCH {
            order = lab.poems.iter().collect();
            if plan.fault == Fault::NotShuffled {
                order.reverse(); // batches are taken from the end
            } else {
                rng.shuffle(&mut order);
            }
        }
        let chosen = order.split_off(order.len() - BATCH);

        let mut tape = Tape::new(gpu);
        let (loss, counted) = loss_of(&mut tape, &model, &chosen, plan.fault);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        if plan.fault == Fault::NotCleared {
            let grads = (0..model.weights.len()).map(|i| {
                let new = tape.nodes[i].grad.as_ref().unwrap();
                old.as_ref().map_or(new.clone(), |old| add(&tape, &old[i], new))
            });
            let grads: Vec<Tensor> = grads.collect();
            for (node, grad) in tape.nodes.iter_mut().zip(&grads) {
                node.grad = Some(grad.clone());
            }
            old = Some(grads);
        }
        watch(step, &tape, counted);
        optimizer.step(&tape, &model, plan.factor * schedule(step), counted);
        let sum = total(gpu, &tape.value(loss));
        if !sum.is_finite() {
            println!("{:>16} {step:>5}  the loss is no longer a number", plan.name);
            broke = Some(step);
        }
        recent += sum;
        recent_count += counted;
        if (step + 1) % 10 == 0 {
            train.push(format!("[{},{}]", step + 1, num(recent / recent_count as f64)));
            (recent, recent_count) = (0.0, 0);
        }
    }
    let text = format!(
        "{{\"name\":{:?},\"peak_rate\":{},\"steps\":{steps},\"stopped_being_a_number_at\":{},\n\
         \"train_loss_every_10\":[{}],\n\"held_out_loss\":[{}],\n\"samples\":{}}}",
        plan.name,
        num((plan.factor * SHIPPED_PEAK) as f64),
        broke.map_or("null".to_string(), |s: usize| s.to_string()),
        train.join(","),
        val.join(","),
        lines(&samples)
    );
    (text, model)
}

/// Where are the honest boundaries? The same 400 first steps at thirteen learning rates.
pub fn sweep(lab: &Lab) -> io::Result<()> {
    let steps = if lab.smoke { 3 } else { 400 };
    let factors = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0];
    let runs: Vec<String> = factors
        .into_iter()
        .map(|factor| {
            println!("peak rate {:e}", factor * SHIPPED_PEAK);
            run(lab, &Plan { name: "sweep", factor, steps, fault: Fault::None }, |_, _, _| ()).0
        })
        .collect();
    lab.save("rate_sweep.json", &format!("{{\"runs\":{}}}\n", lines(&runs)))
}

/// Three learning rates over the whole training, and single numbers followed through the healthy one.
pub fn rates(lab: &Lab) -> io::Result<()> {
    let steps = if lab.smoke { 3 } else { STEPS };
    let plan = |name, factor| Plan { name, factor, steps, fault: Fault::None };
    let small = run(lab, &plan("too small", 0.001), |_, _, _| ()).0;

    let new = Model::new(&lab.gpu, CONFIG, SEED);
    let (start, end) = (lab.read(&new.weights), lab.read(&lab.trained().weights));
    let mut picks = choose(&new.weights, &start, &end);
    let (shipped, model) = run(lab, &plan("shipped", 1.0), |_, tape, counted| {
        for pick in &mut picks {
            let node = &tape.nodes[pick.tensor];
            let value = lab.gpu.read(&node.value)[pick.at];
            let grad = lab.gpu.read(node.grad.as_ref().unwrap())[pick.at] / counted as f32;
            pick.path.push((value, grad));
        }
    });
    if !lab.smoke {
        assert_eq!(lab.read(&model.weights), end, "not the training that made out/model.bin");
        println!("the healthy run ends in exactly the weights of out/model.bin");
    }
    follow(lab, &start, &end, &picks)?;

    let large = run(lab, &plan("too large", 300.0), |_, _, _| ()).0;
    lab.save("rates.json", &format!("{{\"runs\":{}}}\n", lines(&[small, shipped, large])))
}

/// Faults that a training run survives while its curve gives them away.
pub fn sick(lab: &Lab) -> io::Result<()> {
    let steps = if lab.smoke { 3 } else { 1000 };
    let faults = [
        ("not cleared", Fault::NotCleared),
        ("target is input", Fault::TargetIsInput),
        ("target two ahead", Fault::TargetTwoAhead),
        ("not shuffled", Fault::NotShuffled),
    ];
    let runs =
        faults.map(|(name, fault)| run(lab, &Plan { name, factor: 1.0, steps, fault }, |_, _, _| ()).0);
    lab.save("sick.json", &format!("{{\"runs\":{}}}\n", lines(&runs)))
}

// ---------- single numbers ----------

struct Pick {
    rule: &'static str,
    tensor: usize,
    at: usize,
    cols: usize,
    /// Value before the update and gradient of the average loss, one pair per step.
    path: Vec<(f32, f32)>,
}

/// Eight numbers drawn blindly, then three chosen with hindsight: the one that ends farthest from
/// its start, the one in the middle, and the one that ends nearest to it.
fn choose(weights: &[Tensor], start: &[Vec<f32>], end: &[Vec<f32>]) -> Vec<Pick> {
    let mut far: Vec<(f32, usize, usize)> = vec![];
    for (t, (a, b)) in start.iter().zip(end).enumerate() {
        far.extend(a.iter().zip(b).enumerate().map(|(i, (x, y))| ((y - x).abs(), t, i)));
    }
    let pick = |rule, (_, tensor, at): (f32, usize, usize)| Pick {
        rule,
        tensor,
        at,
        cols: weights[tensor].shape[2],
        path: vec![],
    };
    let mut rng = Rng(2);
    let mut draw = || far[(rng.next_u64() % far.len() as u64) as usize];
    let mut picks: Vec<Pick> = (0..8).map(|_| pick("drawn blindly", draw())).collect();
    far.sort_by(|a, b| a.0.total_cmp(&b.0));
    picks.push(pick("moved farthest", far[far.len() - 1]));
    picks.push(pick("moved the median distance", far[far.len() / 2]));
    picks.push(pick("moved least", far[0]));
    picks
}

fn rms(numbers: impl Iterator<Item = f32>) -> f64 {
    let (mut sum, mut count) = (0.0, 0);
    for x in numbers {
        sum += (x as f64).powi(2);
        count += 1;
    }
    (sum / count as f64).sqrt()
}

/// The paths of the picked numbers, and how far all numbers are from where they started.
fn follow(lab: &Lab, start: &[Vec<f32>], end: &[Vec<f32>], picks: &[Pick]) -> io::Result<()> {
    let names = tensor_names();
    let rows: Vec<String> = picks
        .iter()
        .map(|p| {
            format!(
                "{{\"rule\":{:?},\"tensor\":{:?},\"row\":{},\"col\":{},\"start\":{},\"end\":{},\n\"value\":{},\n\"grad\":{}}}",
                p.rule,
                names[p.tensor],
                p.at / p.cols,
                p.at % p.cols,
                num(start[p.tensor][p.at] as f64),
                num(end[p.tensor][p.at] as f64),
                list(p.path.iter().map(|v| v.0 as f64)),
                list(p.path.iter().map(|v| v.1 as f64))
            )
        })
        .collect();

    let moves: Vec<Vec<f32>> =
        start.iter().zip(end).map(|(a, b)| a.iter().zip(b).map(|(x, y)| y - x).collect()).collect();
    let mut sorted: Vec<f32> = moves.iter().flatten().map(|m| m.abs()).collect();
    sorted.sort_by(f32::total_cmp);
    let share = |q: f64| sorted[((sorted.len() - 1) as f64 * q) as usize] as f64;
    let quantiles: Vec<String> = [0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 1.0]
        .map(|q| format!("[{q},{}]", num(share(q))))
        .to_vec();
    // Bins of 0.01 from -0.5 to 0.5; what lies outside is counted in the first and last bin.
    let mut bins = [0usize; 100];
    moves.iter().flatten().for_each(|&m| bins[((m + 0.5) * 100.0).floor().clamp(0.0, 99.0) as usize] += 1);
    let flipped =
        start.iter().flatten().zip(end.iter().flatten()).filter(|(a, b)| a.signum() != b.signum()).count();
    let tensors: Vec<String> = (0..names.len())
        .map(|i| {
            format!(
                "{{\"tensor\":{:?},\"count\":{},\"rms_start\":{},\"rms_end\":{},\"rms_move\":{}}}",
                names[i],
                start[i].len(),
                num(rms(start[i].iter().copied())),
                num(rms(end[i].iter().copied())),
                num(rms(moves[i].iter().copied()))
            )
        })
        .collect();
    println!(
        "{} numbers; |move| median {:.4}, largest {:.4}; {flipped} changed sign",
        sorted.len(),
        share(0.5),
        share(1.0)
    );
    lab.save(
        "follow.json",
        &format!(
            "{{\"count\":{},\n\"changed_sign\":{flipped},\n\"moved_less_than_0.001\":{},\n\"distance_quantiles\":[{}],\n\
             \"move_bins_from_-0.5_width_0.01\":{bins:?},\n\"tensors\":{},\n\"numbers\":{}}}\n",
            sorted.len(),
            sorted.partition_point(|&m| m < 0.001),
            quantiles.join(","),
            lines(&tensors),
            lines(&rows)
        ),
    )
}
