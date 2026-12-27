//! Why not all weights? One training step on eight poems, counted and not timed: the numbers that learn, the bytes,
//! the commands, the multiplications.

use crate::lab::Lab;
use crate::skills::Skill;
use crate::spy::{Seen, Spy};
use nano_tensa::model::Model;
use nano_tensa::small;
use nano_tensa::tape::Tape;
use nano_tensa::train::AdamW;
use nano_tensa::tune::{Example, Tuner, forward_loss};
use std::error::Error;

const BATCH: usize = 8;

/// What learns, and what is computed on the way back.
enum Learns {
    Everything,
    /// The small part, but every weight gets a gradient all the same, and nobody looks at it.
    SmallAndWaste,
    Small,
}

/// The multiplications of all matrix products, taken from the sizes the GPU was given.
fn multiplications(seen: &[Seen]) -> usize {
    let one = |s: &Seen| {
        let [rows, cols, inner, a_size] = [0, 1, 2, 5].map(|n| s.params[n] as usize);
        s.buffers[0] / 4 / a_size * rows * cols * inner
    };
    seen.iter().filter(|s| s.kernel.starts_with("matmul")).map(one).sum()
}

fn row(
    lab: &Lab,
    spy: &Spy,
    model: &Model,
    examples: &[&Example],
    learns: Learns,
    name: &str,
) -> Result<String, Box<dyn Error>> {
    let gpu = &lab.gpu;
    gpu.wait();
    gpu.tidy();
    let weights: usize = model.weights.iter().map(|w| w.bytes()).sum();
    let thin: usize = small::thin(model).iter().map(|x| x.len()).sum();
    let everything = matches!(learns, Learns::Everything);
    let learning = if everything { model.config.parameters() } else { thin };
    // Every number that learns has a gradient and two averages, 4 bytes each.
    println!("\n{name}: 要学的数 {learning}");
    let mut all = everything.then(|| AdamW::new(gpu, model));
    let mut few = (!everything).then(|| Tuner::new(gpu, model));
    let ready = gpu.memory();
    let mut loss_value = 0.0;
    let mut grads = 0;
    let mut step = || {
        let mut tape = match learns {
            Learns::Small => Tape::tuning(gpu),
            _ => Tape::forgetful(gpu),
        };
        let (loss, counted) = forward_loss(&mut tape, model, examples);
        let seed = tape.value(loss);
        tape.backward(loss, seed);
        grads = tape.nodes.iter().filter_map(|node| node.grad.as_ref()).map(|grad| grad.bytes()).sum();
        // A rate of 0: every row starts from the same model.
        if let Some(all) = &mut all {
            all.step(&tape, model, 0.0, counted);
        }
        if let Some(few) = &mut few {
            let grads = tape.learned.iter().map(|&n| tape.nodes[n].grad.clone().unwrap()).collect();
            few.step(gpu, model, &nano_tensa::tune::Found { loss: 0.0, counted, grads }, 0.0);
        }
        loss_value = nano_tensa::train::total(gpu, &tape.value(loss)) / counted as f64;
    };
    step(); // the kernels are written now, and the pool is filled
    let after = gpu.memory();
    let seen = spy.watch(&mut step);
    let products = seen.iter().filter(|s| s.kernel.starts_with("matmul")).count();
    let work = multiplications(&seen);
    println!(
        "  一步 {} 条命令,其中矩阵乘法 {products} 条,乘 {:.1} G 次;梯度 {:.3} GB,GPU 内存 {:.2} GB;损失 {loss_value:.4}",
        seen.len(),
        work as f64 / 1e9,
        grads as f64 / 1e9,
        after as f64 / 1e9
    );
    Ok(format!(
        "{{\"what\":{name:?},\"four_bits\":{},\"numbers_that_learn\":{learning},\"weight_bytes\":{weights},\"gradient_bytes\":{grads},\"table_bytes\":{},\"gpu_bytes_before_the_step\":{ready},\"gpu_bytes_after_the_step\":{after},\"commands\":{},\"products\":{products},\"multiplications\":{work},\"loss\":{loss_value:.6}}}",
        model.four(),
        learning * 8,
        seen.len()
    ))
}

pub fn count(folder: &str, four: &str) -> Result<(), Box<dyn Error>> {
    let lab = Lab::new(folder, None)?;
    let gpu = &lab.gpu;
    let spy = Spy::new(gpu);
    let split = Skill::Poem.split();
    let examples = lab.examples(&split.train[..BATCH]);
    let examples: Vec<&Example> = examples.iter().collect();
    let places = examples.len() * (examples.iter().map(|x| x.tokens.len()).max().unwrap() - 1);
    let answers: usize = examples.iter().map(|x| x.tokens.len() - x.asked).sum();
    let mut model = Model::open(gpu, folder)?;
    let mut rows = vec![];
    let late: Vec<String> =
        (24..28).flat_map(|n| small::PLACES.map(|place| format!(".{n}.self_attn.{place}"))).collect();
    let late: Vec<&str> = late.iter().map(String::as_str).collect();
    let attention = ["q_proj", "k_proj", "v_proj", "o_proj"];
    let all = [&attention[..], &["gate_proj", "up_proj", "down_proj"]].concat();
    let attach =
        |model: &mut Model, places: &[&str]| small::attach(gpu, model, places, small::RANK, small::SCALE, 14);

    rows.push(row(&lab, &spy, &model, &examples, Learns::Everything, "all weights learn")?);
    attach(&mut model, &small::PLACES);
    rows.push(row(&lab, &spy, &model, &examples, Learns::SmallAndWaste, "q and v, nothing left out")?);
    rows.push(row(&lab, &spy, &model, &examples, Learns::Small, "q and v")?);
    attach(&mut model, &late);
    rows.push(row(&lab, &spy, &model, &examples, Learns::Small, "q and v of the last four layers")?);
    attach(&mut model, &attention);
    rows.push(row(&lab, &spy, &model, &examples, Learns::Small, "q, k, v and o")?);
    attach(&mut model, &all);
    rows.push(row(&lab, &spy, &model, &examples, Learns::Small, "all seven matrices")?);
    drop(model);
    gpu.tidy();
    let mut model = Model::open(gpu, four)?;
    attach(&mut model, &small::PLACES);
    rows.push(row(&lab, &spy, &model, &examples, Learns::Small, "q and v, beside 4 bits")?);
    crate::save(
        "film/tune-count.json",
        &format!(
            "\"model\":\"Qwen/Qwen3-0.6B\",\"examples\":{BATCH},\"places\":{places},\"places_that_count\":{answers},\"rank\":{},\"rows\":[\n{}\n]",
            small::RANK,
            rows.join(",\n")
        ),
    )
}
