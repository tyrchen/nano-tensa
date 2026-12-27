//! The course's opening and ending: what does the model put after 床前明月, and what changes
//! when it practises that one poem? Run `train` first, then: cargo run --release --example teach
//! Writes film/teach.json; it never touches out/model.bin.

use nano_tensa::data::{END, Rng, Vocab, load_poems};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{CONFIG, Model};
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, TEMPERATURE, evaluate, forward_loss, total};
use nano_tensa::write::{probabilities, write_poem};
use std::fs;
use std::time::Instant;

const POEM: &str = "床前明月光，疑是地上霜。举头望明月，低头思故乡。";
const PROMPT: &str = "床前明月";
const STEPS: usize = 7;
const RATE: f32 = 1e-4;
const HEAD: usize = 0;

fn main() -> std::io::Result<()> {
    let (gpu, vocab) = (Gpu::as_filmed(), Vocab::load());
    let model = Model::load(&gpu, "out/model.bin")?;
    let held_out = load_poems("data/val.txt", &vocab);
    let [poem, prompt, other] = [POEM, PROMPT, "春风"].map(|text| vocab.encode(text).unwrap());
    let write =
        |opening: &[u32]| vocab.decode(&write_poem(&gpu, &model, opening, TEMPERATURE, &mut Rng(1), |_| ()));
    // As good as always taking the likeliest character.
    let likeliest =
        |opening: &[u32]| vocab.decode(&write_poem(&gpu, &model, opening, 0.001, &mut Rng(1), |_| ()));

    let product = trace(&gpu, &vocab, &model, &prompt);
    let (before, other_before) = (likeliest(&prompt), write(&other));
    let val_before = evaluate(&gpu, &model, &held_out);
    let mut optimizer = AdamW::new(&gpu, &model);
    let mut rows = vec![];
    let clock = Instant::now(); // includes looking at the model after every step
    for step in 0..=STEPS {
        let next = guesses(&gpu, &vocab, &model, &prompt, poem[prompt.len()]);
        let mut tape = Tape::new(&gpu);
        let (loss, counted) = forward_loss(&mut tape, &model, &[&poem]);
        let mean = total(&gpu, &tape.value(loss)) / counted as f64;
        let text = likeliest(&prompt);
        println!("{step:>3}  loss {mean:.3}  {next}  {text}");
        rows.push(format!(r#"{{"step":{step},"loss":{mean:.4},{next},"likeliest":{text:?}}}"#));
        if step < STEPS {
            let seed = tape.value(loss);
            tape.backward(loss, seed);
            optimizer.step(&tape, &model, RATE, counted);
        }
    }
    let seconds = clock.elapsed().as_secs_f64();
    let val_after = evaluate(&gpu, &model, &held_out);
    println!(
        "{seconds:.2} s, held-out loss {val_before:.4} -> {val_after:.4}\n{other_before}\n{}",
        write(&other)
    );
    fs::write(
        "film/teach.json",
        format!(
            "{{\"poem\":{POEM:?},\n\"prompt\":{PROMPT:?},\n\"learning_rate\":{RATE},\n\"before\":{before:?},\n\"after\":{:?},\n\
             \"seconds\":{seconds:.2},\n\"held_out_loss\":[{val_before:.4},{val_after:.4}],\n\"other_poem_seed_1\":[{other_before:?},{:?}],\n\
             \"product\":{product},\n\"steps\":[\n{}\n]}}\n",
            likeliest(&prompt),
            write(&other),
            rows.join(",\n")
        ),
    )
}

/// The forty likeliest characters after `opening`, and where the right one stands.
fn guesses(gpu: &Gpu, vocab: &Vocab, model: &Model, opening: &[u32], right: u32) -> String {
    let mut tape = Tape::new(gpu);
    let scores = model.forward(&mut tape, &gpu.ids(&[&[END], opening].concat()), 1, None);
    let shares = probabilities(&gpu.read(&tape.value(scores))[opening.len() * CONFIG.vocab..], 1.0);
    let mut order: Vec<usize> = (0..shares.len()).collect();
    order.sort_by(|&x, &y| shares[y].total_cmp(&shares[x]));
    let top: Vec<String> =
        order[..40].iter().map(|&i| format!("[{:?},{:.5}]", vocab.decode(&[i as u32]), shares[i])).collect();
    let rank = order.iter().position(|&i| i == right as usize).unwrap() + 1;
    format!(r#""right":{:.5},"rank":{rank},"top":[{}]"#, shares[right as usize], top.join(","))
}

/// The first attention product of the first layer, C = A x B, with every number that goes
/// into it: one query per row of A, one key per column of B.
fn trace(gpu: &Gpu, vocab: &Vocab, model: &Model, opening: &[u32]) -> String {
    let tokens = [&[END], opening].concat();
    let mut tape = Tape::new(gpu);
    model.forward(&mut tape, &gpu.ids(&tokens), 1, None);
    // What the engine is handed and what it orders: the character table (meaning + place) that
    // enters the first layer, and the GPU commands of one forward pass in their order.
    let commands: Vec<&str> = tape.nodes.iter().skip(model.weights.len()).map(|n| n.name).collect();
    let first_add = tape.nodes.iter().position(|n| n.name == "add").unwrap();
    let softmax = tape.nodes.iter().position(|n| n.name == "softmax").unwrap();
    let heads: Vec<usize> = (0..softmax).filter(|&i| tape.nodes[i].name == "split_heads").collect();
    let head = |t: &Tensor| {
        let (data, [_, rows, cols]) = (gpu.read(t), t.shape);
        let row = |i: usize| format!("{:?}", &data[(HEAD * rows + i) * cols..][..cols]);
        format!("[{}]", (0..rows).map(row).collect::<Vec<_>>().join(","))
    };
    let table: Vec<String> = gpu
        .read(&tape.value(first_add))
        .chunks(CONFIG.dim)
        .map(|row| format!("[{}]", row.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(",")))
        .collect();
    let characters: Vec<String> = tokens.iter().map(|&t| vocab.decode(&[t])).collect();
    format!(
        "{{\"characters\":{characters:?},\"token_ids\":{tokens:?},\n\"table\":[{}],\n\"commands\":{commands:?},\n\"layer\":0,\"head\":{HEAD},\n\"A\":{},\n\"B_one_key_per_row\":{},\n\"C\":{},\n\"attention\":{}}}",
        table.join(","),
        head(&tape.value(heads[0])),
        head(&tape.value(heads[1])),
        head(&tape.value(softmax - 1)),
        head(&tape.value(softmax))
    )
}
