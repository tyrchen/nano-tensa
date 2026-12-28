//! The second join: teaching the small part with 16-bit products. Eight poems a step, as in episode 14. Counted: bytes,
//! commands. Compared: the gradients of one step, and the losses of forty.

use crate::skills::Skill;
use crate::{Result, save};
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::tune::{Example, Plan, Tuner, evaluate, gather, teach};
use nano_tensa::words::Words;
use nano_tensa::{small, together};

const STEPS: usize = 40;

/// The plan of the short trainings here: eight poems a step, four at a time.
pub fn plan(steps: usize) -> Plan {
    Plan { steps, batch: 8, portion: 4, climb: 5, ..Plan::default() }
}

/// Poems to teach, and poems that nobody has taught.
pub fn poems(words: &Words) -> [Vec<Example>; 2] {
    let split = Skill::Poem.split();
    [&split.train[..], &split.held[..]].map(|tasks| {
        tasks.iter().map(|task| Example::new(words, &task.question, &task.answer)).collect::<Vec<_>>()
    })
}

pub fn learn(folder: &str, four: &str) -> Result<()> {
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let [lessons, held] = poems(&words);
    let mut rows = vec![];
    let mut right: Option<Vec<Vec<f32>>> = None;
    for (name, folder, narrow) in
        [("FP32", folder, false), ("BF16", folder, true), ("beside 4 bits", four, false)]
    {
        let gpu = Gpu::new();
        let mut model = Model::open(&gpu, folder)?;
        if narrow {
            together::narrow(&gpu, &mut model);
        }
        small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
        let plan = plan(STEPS);
        let weights: usize = model.weights.iter().map(|w| w.bytes()).sum::<usize>()
            + gpu.copies.borrow().iter().map(|(_, copy)| copy.bytes()).sum::<usize>();
        // The part starts with B = 0, and then A gets no gradient. One step first.
        let mut tuner = Tuner::new(&gpu, &model);
        let mut losses = vec![];
        teach(&gpu, &model, &mut tuner, &lessons, &plan, 1, |line| losses.push(line.loss));
        gpu.wait();
        gpu.tidy();
        let before = gpu.sent.get();
        let some: Vec<&Example> = lessons[..8].iter().collect();
        let found = gather(&gpu, &model, &some, plan.portion);
        let grads: Vec<Vec<f32>> = found.grads.iter().map(|grad| gpu.read(grad)).collect();
        let commands = gpu.sent.get() - before;
        let bytes = gpu.memory();
        let (counted, loss) = (found.counted, found.loss);
        drop(found);
        // How long is the difference, compared with how long the gradient is?
        let length = |x: &mut dyn Iterator<Item = f64>| x.map(|x| x * x).sum::<f64>().sqrt();
        let right = right.get_or_insert_with(|| grads.clone());
        let difference = length(
            &mut grads
                .iter()
                .zip(right.iter())
                .flat_map(|(a, b)| a.iter().zip(b).map(|(&a, &b)| a as f64 - b as f64)),
        ) / length(&mut right.iter().flatten().map(|&x| x as f64));
        teach(&gpu, &model, &mut tuner, &lessons, &plan, STEPS, |line| losses.push(line.loss));
        let unseen = evaluate(&gpu, &model, &held, plan.portion);
        println!(
            "{name}:权重 {:.3} GB,一步 {commands} 条命令,GPU 上最多 {:.2} GB;梯度和 FP32 差 {difference:.2e};第一步损失 {:.4},第 {STEPS} 步 {:.4},没见过的 {} 首 {unseen:.4}",
            weights as f64 / 1e9,
            bytes as f64 / 1e9,
            losses[0],
            losses[STEPS - 1],
            held.len()
        );
        let list: Vec<String> = losses.iter().map(|loss| format!("{loss:.5}")).collect();
        rows.push(format!(
            "{{\"weights\":{name:?},\"weight_bytes\":{weights},\"commands_for_the_gradients\":{commands},\"gpu_bytes\":{bytes},\"answer_tokens\":{counted},\"loss_of_the_step\":{:.6},\"gradient_difference\":{difference:e},\"losses\":[{}],\"unseen_loss\":{unseen:.5}}}",
            loss / counted as f64,
            list.join(",")
        ));
    }
    save(
        "film/whole-learn.json",
        &format!(
            "\"model\":\"Qwen/Qwen3-0.6B\",\"poems_a_step\":8,\"steps\":{STEPS},\"unseen_poems\":{},\"rows\":[\n{}\n]",
            held.len(),
            rows.join(",\n")
        ),
    )
}
