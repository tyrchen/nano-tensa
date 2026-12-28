//! Teaching an open model something new. The weights stay as they are; only the small part of small.rs learns.

use crate::chat::{ends, page};
use crate::data::{PADDING, Rng};
use crate::dice::Dice;
use crate::gpu::{Gpu, Tensor};
use crate::model::Model;
use crate::small;
use crate::tape::{Tape, Var};
use crate::train::total;
use crate::weights::Weights;
use crate::words::Words;
use std::collections::HashSet;
use std::error::Error;

/// The gradient may be this long and no longer: one odd example must not undo what many others have taught.
const LONGEST: f64 = 1.0;

/// A question and its answer, exactly as the model sees them in a conversation.
pub struct Example {
    pub tokens: Vec<u32>,
    /// So many of the tokens are the question.
    pub asked: usize,
}

impl Example {
    pub fn new(words: &Words, question: &str, answer: &str) -> Example {
        let mut tokens = page(words, &[("user", question.to_string())], false);
        let asked = tokens.len();
        tokens.extend(words.encode(answer));
        tokens.push(ends(words)[0]); // to stop is a part of the answer
        Example { tokens, asked }
    }
}

/// Questions and answers from a file: one example per line, a tab between the two.
pub fn read_examples(words: &Words, path: &str) -> Result<Vec<Example>, Box<dyn Error>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let one = |line: &str| {
        let (question, answer) = line.split_once('\t').ok_or(format!("{path}: no tab in {line:?}"))?;
        Ok(Example::new(words, question, answer))
    };
    text.lines().filter(|line| !line.trim().is_empty()).map(one).collect()
}

/// Inputs and targets, one row per example, all rows as long as the longest. Only the tokens of the answer are
/// targets: what the user asks is not something to learn, and neither is the space behind a short example.
pub fn batch(examples: &[&Example]) -> (Vec<u32>, Vec<u32>) {
    let chars = examples.iter().map(|example| example.tokens.len() - 1).max().unwrap();
    let mut inputs = vec![0; examples.len() * chars];
    let mut targets = vec![PADDING; examples.len() * chars];
    for (row, Example { tokens, asked }) in examples.iter().enumerate() {
        for i in 0..tokens.len() - 1 {
            inputs[row * chars + i] = tokens[i];
            if i + 1 >= *asked {
                targets[row * chars + i] = tokens[i + 1];
            }
        }
    }
    (inputs, targets)
}

/// Forward up to the loss. Returns the loss of every place, and how many places count.
pub fn forward_loss(tape: &mut Tape, model: &Model, examples: &[&Example]) -> (Var, usize) {
    let (inputs, targets) = batch(examples);
    let counted = targets.iter().filter(|&&target| target != PADDING).count();
    let (inputs, targets) = (tape.gpu.ids(&inputs), tape.gpu.ids(&targets));
    let scores = model.forward(tape, &inputs, examples.len(), None);
    (tape.cross_entropy(scores, &targets), counted)
}

/// The average loss per token of the answers, without learning from them.
pub fn evaluate(gpu: &Gpu, model: &Model, examples: &[Example], portion: usize) -> f64 {
    let (mut sum, mut count) = (0.0, 0);
    for few in examples.iter().collect::<Vec<_>>().chunks(portion) {
        let mut tape = Tape::new(gpu);
        let (loss, counted) = forward_loss(&mut tape, model, few);
        sum += total(gpu, &tape.finish(loss));
        count += counted;
    }
    sum / count as f64
}

/// What one step has found out: the loss added up over all places that count, their number, and the gradients.
pub struct Found {
    pub loss: f64,
    pub counted: usize,
    pub grads: Vec<Tensor>,
}

/// Forward and back over all examples of a step, a portion at a time, and add up the gradients. It is as if all of
/// them had been read at once, but only one portion is in memory.
pub fn gather(gpu: &Gpu, model: &Model, examples: &[&Example], portion: usize) -> Found {
    gather_some(gpu, model, examples, portion, None)
}

/// The same, while the small part has to do without some of its input.
pub fn gather_some(
    gpu: &Gpu,
    model: &Model,
    examples: &[&Example],
    portion: usize,
    mut dice: Option<Dice>,
) -> Found {
    let mut found = Found { loss: 0.0, counted: 0, grads: vec![] };
    for few in examples.chunks(portion) {
        let mut tape = Tape::tuning(gpu);
        tape.dice = dice;
        let (loss, counted) = forward_loss(&mut tape, model, few);
        let seed = tape.value(loss); // the end of the tape does not read its seed
        tape.backward(loss, seed);
        dice = tape.dice; // the next portion throws anew
        let new = tape.learned.iter().map(|&var| tape.nodes[var].grad.clone().expect("a gradient"));
        add_up(gpu, &mut found.grads, new.collect());
        found.loss += total(gpu, &tape.value(loss));
        found.counted += counted;
    }
    found
}

/// Add the gradients of one more portion to the sums so far. At first there are no sums.
pub fn add_up(gpu: &Gpu, sums: &mut Vec<Tensor>, new: Vec<Tensor>) {
    if sums.is_empty() {
        *sums = new;
        return;
    }
    for (sum, new) in sums.iter_mut().zip(&new) {
        let more = gpu.empty(new.shape);
        gpu.run("add", &[sum, new, &more], &[], [new.len(), 1, 1]);
        *sum = more;
    }
}

/// How long the average gradient is, all matrices together, and what the sums must be multiplied by: 1 / counted, or
/// less if the average would be longer than `LONGEST`.
pub fn cut(gpu: &Gpu, sums: &[Tensor], counted: usize) -> (f64, f32) {
    let squares = |sum: &Tensor| gpu.read(sum).iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
    let length = sums.iter().map(squares).sum::<f64>().sqrt() / counted as f64;
    (length, ((LONGEST / length).min(1.0) / counted as f64) as f32)
}

/// AdamW, as in train.rs, but only for the small part.
pub struct Tuner {
    /// For every thin matrix the average of its gradients and of their squares.
    tables: Vec<[Tensor; 2]>,
    pub steps: usize,
}

impl Tuner {
    pub fn new(gpu: &Gpu, model: &Model) -> Tuner {
        let zeros = |x: &Tensor| gpu.tensor(&vec![0.0; x.len()], x.shape);
        Tuner { tables: small::thin(model).iter().map(|x| [zeros(x), zeros(x)]).collect(), steps: 0 }
    }

    /// Update A and B in place. Returns how long the average gradient was before it was cut.
    pub fn step(&mut self, gpu: &Gpu, model: &Model, found: &Found, rate: f32) -> f64 {
        self.steps += 1;
        let (length, scale) = cut(gpu, &found.grads, found.counted);
        // No decay: with B at zero the small part starts as nothing, and nothing else pulls at it.
        let (beta1, beta2, decay) = (0.9f32, 0.99f32, 0.0);
        let [fix1, fix2] = [beta1, beta2].map(|beta| 1.0 / (1.0 - beta.powi(self.steps as i32)));
        let params = [rate, decay, beta1, beta2, fix1, fix2, scale].map(f32::to_bits);
        for ((x, grad), [mean, square]) in small::thin(model).iter().zip(&found.grads).zip(&self.tables) {
            gpu.run("adamw", &[x, grad, mean, square], &params, [x.len(), 1, 1]);
        }
        length
    }

    /// Everything that is needed to go on later: the small part, both tables, and the number of steps.
    pub fn save(&self, gpu: &Gpu, model: &Model, path: &str) -> std::io::Result<()> {
        let mut list = small::list(gpu, model);
        list.push(("steps".into(), gpu.tensor(&[self.steps as f32], [1, 1, 1])));
        for (n, tables) in self.tables.iter().enumerate() {
            list.extend(
                ["mean", "square"].iter().zip(tables).map(|(name, x)| (format!("{name}.{n}"), x.clone())),
            );
        }
        small::save(gpu, &list, false, path)
    }

    pub fn load(gpu: &Gpu, model: &mut Model, path: &str) -> Result<Tuner, Box<dyn Error>> {
        small::load(gpu, model, path)?;
        let file = Weights::open(path)?;
        let mut tables = vec![];
        for (n, x) in small::thin(model).iter().enumerate() {
            let read = |name: &str| {
                Ok::<_, Box<dyn Error>>(gpu.tensor(&file.read(&format!("{name}.{n}"))?, x.shape))
            };
            tables.push([read("mean")?, read("square")?]);
        }
        Ok(Tuner { tables, steps: file.read("steps")?[0] as usize })
    }
}

/// So many of the questions we ask have been taught. It must be 0, or the test tells only what was learned by heart.
pub fn leaks(taught: &[Example], asked: &[Example]) -> usize {
    let question = |example: &Example| example.tokens[..example.asked].to_vec();
    let known: HashSet<Vec<u32>> = taught.iter().map(question).collect();
    asked.iter().filter(|example| known.contains(&question(example))).count()
}

/// How to teach. The numbers of the film are in `Plan::default`.
#[derive(Clone, Debug)]
pub struct Plan {
    pub steps: usize,
    /// Examples for a step, and how many of them are in memory at once.
    pub batch: usize,
    pub portion: usize,
    /// The highest learning rate, and the steps it takes to climb there.
    pub rate: f32,
    pub climb: usize,
    /// Look at the choosing set, and save, after so many steps.
    pub every: usize,
    pub seed: u64,
    /// The share of the numbers that the small part gets to see while it learns; 1: all of them.
    pub keep: f32,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan { steps: 600, batch: 8, portion: 8, rate: 5e-4, climb: 30, every: 100, seed: 14, keep: 1.0 }
    }
}

impl Plan {
    /// Climb, then glide down along a cosine.
    pub fn rate_at(&self, step: usize) -> f32 {
        let climbed = ((step + 1) as f32 / self.climb as f32).min(1.0);
        let progress = step as f32 / self.steps as f32;
        self.rate * climbed * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()))
    }

    /// The examples of a step. Every pass over all of them has an order of its own, which depends on nothing but
    /// the seed: whoever starts again in the middle sees the same examples.
    pub fn chosen<'a>(&self, step: usize, examples: &'a [Example]) -> Vec<&'a Example> {
        let batch = self.batch.min(examples.len());
        let steps_per_pass = examples.len() / batch;
        let mut order: Vec<&Example> = examples.iter().collect();
        Rng(self.seed + (step / steps_per_pass) as u64).shuffle(&mut order);
        order[step % steps_per_pass * batch..][..batch].to_vec()
    }
}

/// One line of the log.
pub struct Line {
    /// So many steps are done.
    pub step: usize,
    /// The average loss of the step, before it changed anything.
    pub loss: f64,
    pub length: f64,
    pub rate: f32,
}

/// Teach from where `tuner` stands up to step `until`. `show` sees every step.
pub fn teach(
    gpu: &Gpu,
    model: &Model,
    tuner: &mut Tuner,
    examples: &[Example],
    plan: &Plan,
    until: usize,
    mut show: impl FnMut(Line),
) {
    while tuner.steps < until.min(plan.steps) {
        let (step, rate) = (tuner.steps, plan.rate_at(tuner.steps));
        // Every step has 4,096 seeds of its own. A pass takes one for each pair.
        let seed = (plan.seed as u32) << 24 | (step as u32) << 12;
        let dice = (plan.keep < 1.0).then_some(Dice { keep: plan.keep, seed });
        let found = gather_some(gpu, model, &plan.chosen(step, examples), plan.portion, dice);
        let loss = found.loss / found.counted as f64;
        assert!(loss.is_finite(), "the loss is no longer a number");
        let length = tuner.step(gpu, model, &found, rate);
        show(Line { step: step + 1, loss, length, rate });
    }
    gpu.wait();
}

/// Teach a skill from two files, for `nano-tensa tune`. The small part with the lowest loss on `held` is kept in
/// `to`; what is needed to go on after a stop is beside it, in `to`.state.
pub fn tune(folder: &str, [lessons, held]: [&str; 2], to: &str, plan: &Plan) -> Result<(), Box<dyn Error>> {
    let gpu = Gpu::new();
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let [lessons, held] = [read_examples(&words, lessons)?, read_examples(&words, held)?];
    let shared = leaks(&lessons, &held);
    if lessons.is_empty() || held.is_empty() || shared > 0 {
        return Err(format!("{} lessons, {} held out, {shared} in both", lessons.len(), held.len()).into());
    }
    let mut model = Model::open(&gpu, folder)?;
    let state = format!("{to}.state");
    let mut tuner = if std::fs::exists(&state)? {
        Tuner::load(&gpu, &mut model, &state)?
    } else {
        small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, plan.seed);
        Tuner::new(&gpu, &model)
    };
    let mut best = match std::fs::exists(to)? {
        true => {
            let now = small::thin(&model);
            let mut kept = Model { config: model.config, weights: model.weights.clone() };
            small::load(&gpu, &mut kept, to)?;
            assert_eq!(now.len(), small::thin(&kept).len(), "{to} belongs to another plan");
            evaluate(&gpu, &kept, &held, plan.portion)
        }
        false => f64::INFINITY,
    };
    let parameters: usize = small::thin(&model).iter().map(Tensor::len).sum();
    println!("{} 个例子,{} 个留作检验;要学的数 {parameters} 个", lessons.len(), held.len());
    if tuner.steps == 0 {
        println!("第 0 步  检验损失 {:.3}", evaluate(&gpu, &model, &held, plan.portion));
    }
    while tuner.steps < plan.steps {
        let until = (tuner.steps / plan.every + 1) * plan.every;
        let mut sum = 0.0;
        let from = tuner.steps;
        teach(&gpu, &model, &mut tuner, &lessons, plan, until, |line| sum += line.loss);
        let loss = evaluate(&gpu, &model, &held, plan.portion);
        let average = sum / (tuner.steps - from) as f64;
        println!("第 {} 步  训练损失 {average:.3}  检验损失 {loss:.3}", tuner.steps);
        if loss < best {
            best = loss;
            small::save(&gpu, &small::list(&gpu, &model), false, to)?;
        }
        tuner.save(&gpu, &model, &state)?;
    }
    println!("检验损失最低的是 {best:.3},放在 {to}");
    Ok(())
}
