//! Everything the film shows, exported from real runs into film/. See film/notes.md.
//! Run `train` first, then: cargo run --release --example film

use nano_tensa::bench;
use nano_tensa::data::{END, Rng, Vocab, load_poems};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{CONFIG, Model};
use nano_tensa::product::Way;
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, OPENING, TEMPERATURE, total};
use nano_tensa::write::{probabilities, write_poem};
use std::cell::OnceCell;
use std::collections::HashSet;
use std::fs::{self, read_to_string};

/// The traced prompt: the start of a held-out poem, so the model has never seen it.
/// Picked by hand for its plain words, before looking at what the model makes of it.
const TRACE_POEM: usize = 41;
const TRACE_CHARS: usize = 9;
const LAYER: usize = 0;
const HEAD: usize = 0;

fn main() -> std::io::Result<()> {
    let gpu = Gpu::as_filmed();
    let vocab = Vocab::load();
    let model = Model::load(&gpu, "out/model.bin")?;
    fs::create_dir_all("film")?;

    // 1 and 2: what training wrote down, as JSON arrays.
    for (from, to) in [("samples", "samples_during_training"), ("log", "loss_curve")] {
        let lines = read_to_string(format!("out/{from}.jsonl"))?;
        let rows = lines.lines().collect::<Vec<_>>().join(",\n");
        fs::write(format!("film/{to}.json"), format!("[\n{rows}\n]\n"))?;
    }
    let poems = final_samples(&gpu, &vocab, &model)?;
    copying(&vocab, &poems)?;
    trace(&gpu, &vocab, &model)?;
    speed(&gpu)
}

/// Twenty poems, seeds 1 to 20, none left out: ten from the opening used in training, ten
/// from nothing at all.
fn final_samples(gpu: &Gpu, vocab: &Vocab, model: &Model) -> std::io::Result<Vec<String>> {
    let mut poems = vec![];
    let mut rows = vec![];
    for seed in 1..=20 {
        let opening = if seed <= 10 { OPENING } else { "" };
        let ids = vocab.encode(opening).unwrap();
        let poem = vocab.decode(&write_poem(gpu, model, &ids, TEMPERATURE, &mut Rng(seed), |_| ()));
        rows.push(format!(
            r#"{{"seed":{seed},"opening":{opening:?},"temperature":{TEMPERATURE},"text":{poem:?}}}"#
        ));
        poems.push(poem);
    }
    fs::write("film/samples_final.json", array(&rows))?;
    Ok(poems)
}

/// How much is copied? For every generated line: is it in the training set word for word?
/// For every poem: the longest run of characters that also appears in some training poem.
/// The same is done for held-out poems, written by people, to have something to compare with.
fn copying(vocab: &Vocab, generated: &[String]) -> std::io::Result<()> {
    let text =
        |path: &str| -> Vec<String> { load_poems(path, vocab).iter().map(|p| vocab.decode(p)).collect() };
    let (train, val) = (text("data/train.txt"), text("data/val.txt"));
    let lines = |poem: &str| {
        poem.split(['，', '。']).filter(|l| !l.is_empty()).map(str::to_string).collect::<Vec<_>>()
    };
    let known: HashSet<String> = train.iter().flat_map(|p| lines(p)).collect();
    let chars: Vec<Vec<char>> = train.iter().map(|p| p.chars().collect()).collect();
    // runs[n]: every run of n characters in the training set, built when first needed.
    let runs: Vec<OnceCell<HashSet<&[char]>>> = (0..=64).map(|_| OnceCell::new()).collect();
    let longest = |poem: &str| -> String {
        let poem: Vec<char> = poem.chars().collect();
        let mut best: &[char] = &[];
        for (n, runs) in runs.iter().enumerate().take(poem.len() + 1).skip(1) {
            let known = runs.get_or_init(|| chars.iter().flat_map(|p| p.windows(n)).collect());
            let Some(found) = poem.windows(n).find(|w| known.contains(w)) else { break };
            best = found;
        }
        best.iter().collect()
    };
    let mut rows = vec![];
    for (i, poem) in generated.iter().enumerate() {
        let copied: Vec<String> = lines(poem).into_iter().filter(|l| known.contains(l)).collect();
        let run = longest(poem);
        let source = train.iter().find(|p| p.contains(&run)).unwrap();
        rows.push(format!(
            r#"{{"seed":{},"lines":{},"copied_lines":{copied:?},"longest_run":{run:?},"longest_run_chars":{},"found_in":{source:?}}}"#,
            i + 1, lines(poem).len(), run.chars().count()
        ));
    }
    let summary = |poems: &[String]| {
        let all: Vec<String> =
            poems.iter().flat_map(|p| lines(p)).filter(|l| l.chars().count() >= 5).collect();
        let copied = all.iter().filter(|l| known.contains(*l)).count();
        let mut runs: Vec<usize> = poems.iter().map(|p| longest(p).chars().count()).collect();
        runs.sort();
        format!(
            r#"{{"poems":{},"lines":{},"copied_lines":{copied},"longest_run_median":{},"longest_run_max":{}}}"#,
            poems.len(),
            all.len(),
            runs[runs.len() / 2],
            runs[runs.len() - 1]
        )
    };
    let people = summary(&val[..200]);
    println!("copying, generated: {}\ncopying, held-out poems: {people}", summary(generated));
    fs::write(
        "film/copying.json",
        format!(
            "{{\"generated\":{},\n\"held_out_poems_by_people\":{people},\n\"each\":{}}}\n",
            summary(generated),
            array(&rows)
        ),
    )
}

/// One step forward, one step back, and one update, with the real numbers.
fn trace(gpu: &Gpu, vocab: &Vocab, model: &Model) -> std::io::Result<()> {
    gpu.way.set(Way::Plain); // the film shows the naive kernel
    let poem = &load_poems("data/val.txt", vocab)[TRACE_POEM];
    let tokens = [&[END], &poem[..TRACE_CHARS]].concat();
    let targets = &poem[..=TRACE_CHARS];
    let count = tokens.len();
    let run = |tape: &mut Tape| {
        let scores = model.forward(tape, &gpu.ids(&tokens), 1, None);
        (scores, tape.cross_entropy(scores, &gpu.ids(targets)))
    };
    let mut tape = Tape::new(gpu);
    let (scores, loss) = run(&mut tape);
    let seed = tape.value(loss);
    tape.backward(loss, seed);

    // The softmax of our layer follows its attention matmul, C = A x Bᵀ, right after it.
    let softmax = (0..loss).filter(|&i| tape.nodes[i].name == "softmax").nth(LAYER).unwrap();
    let c = softmax - 1;
    let [a, b] =
        [0, 1].map(|i| (0..c).filter(|&n| tape.nodes[n].name == "split_heads").nth(LAYER * 3 + i).unwrap());
    let head = |t: &Tensor| matrix(gpu, t, HEAD, t.shape[1], t.shape[2]);
    let corner = |t: &Tensor| matrix(gpu, t, HEAD, 8, 8);
    let grad = |i: usize| tape.nodes[i].grad.clone().unwrap();
    // On the tape B holds one key per row; the product uses it transposed, one key per column.
    let flipped = |t: &Tensor| {
        let (data, [_, rows, cols]) = (gpu.read(t), t.shape);
        let rows =
            (0..8).map(|i| numbers(&(0..8).map(|j| data[(HEAD * rows + j) * cols + i]).collect::<Vec<_>>()));
        format!("[{}]", rows.collect::<Vec<_>>().join(","))
    };

    let stages: Vec<String> =
        tape.nodes.iter().map(|n| format!(r#"{{"op":"{}","shape":{:?}}}"#, n.name, n.value.shape)).collect();
    let shares = probabilities(&gpu.read(&tape.value(scores))[(count - 1) * CONFIG.vocab..], 1.0);
    let mut order: Vec<usize> = (0..shares.len()).collect();
    order.sort_by(|&x, &y| shares[y].total_cmp(&shares[x]));
    let top: Vec<String> = order[..10]
        .iter()
        .map(|&i| {
            format!(r#"{{"char":{:?},"id":{i},"probability":{}}}"#, vocab.decode(&[i as u32]), shares[i])
        })
        .collect();
    let answer = targets[count - 1];
    let rank = order.iter().position(|&i| i == answer as usize).unwrap() + 1;
    let characters: Vec<String> = tokens.iter().map(|&t| vocab.decode(&[t])).collect();
    fs::write(
        "film/forward.json",
        format!(
            "{{\"poem\":{:?},\n\"characters\":{characters:?},\n\"token_ids\":{tokens:?},\n\"layer\":{LAYER},\"head\":{HEAD},\n\
         \"A_shape\":{:?},\"B_shape\":{:?},\"C_shape\":{:?},\n\"A\":{},\n\"B\":{},\n\"C\":{},\n\
         \"A_full\":{},\n\"B_full_one_key_per_row\":{},\n\"C_full\":{},\n\"attention\":{},\n\
         \"next_top10\":{},\n\"true_next\":{{\"char\":{:?},\"id\":{answer},\"probability\":{},\"rank\":{rank}}},\n\"stages\":{}}}\n",
            vocab.decode(poem),
            &tape.value(a).shape[1..],
            [CONFIG.dim / CONFIG.heads, count],
            &tape.value(c).shape[1..],
            corner(&tape.value(a)),
            flipped(&tape.value(b)),
            corner(&tape.value(c)),
            head(&tape.value(a)),
            head(&tape.value(b)),
            head(&tape.value(c)),
            head(&tape.value(softmax)),
            array(&top),
            vocab.decode(&[answer]),
            shares[answer as usize],
            array(&stages)
        ),
    )?;

    // The gradients on the tape belong to the sum of the losses; the update uses their
    // average, so that is what we show.
    let mean = |text_of: &dyn Fn(&Tensor) -> String, i: usize| {
        let g = grad(i);
        let scaled: Vec<f32> = gpu.read(&g).iter().map(|x| x / count as f32).collect();
        text_of(&gpu.tensor(&scaled, g.shape))
    };
    let query = 2 + LAYER * 6; // the weight that makes A
    let weight = |t: &Tensor| matrix(gpu, t, 0, 8, 8);
    let (rate, before) = (1e-3, weight(&model.weights[query]));
    let losses: Vec<f32> = gpu.read(&tape.value(loss));
    let loss_before = total(gpu, &tape.value(loss)) / count as f64;
    let (dc, da, db, dw) = (mean(&corner, c), mean(&corner, a), mean(&flipped, b), mean(&weight, query));
    AdamW::new(gpu, model).step(&tape, model, rate, count);
    let after = weight(&model.weights[query]);
    let mut again = Tape::new(gpu);
    let (_, loss) = run(&mut again);
    let loss_after = total(gpu, &again.value(loss)) / count as f64;
    println!("trace {:?}: loss {loss_before:.4} -> {loss_after:.4} after one update", characters.concat());
    fs::write(
        "film/backward.json",
        format!(
            "{{\"targets\":{:?},\n\"loss_per_character\":{},\n\"loss\":{loss_before},\n\"dC\":{dc},\n\"dA\":{da},\n\"dB\":{db},\n\
         \"weight\":\"layer {LAYER} query, rows 0-7, columns 0-7\",\n\"dW\":{dw},\n\"W_before\":{before},\n\"W_after\":{after},\n\
         \"learning_rate\":{rate},\n\"loss_after_update\":{loss_after}}}\n",
            targets.iter().map(|&t| vocab.decode(&[t])).collect::<Vec<_>>(),
            numbers(&losses)
        ),
    )?;
    gpu.way.set(Way::Tiled);
    Ok(())
}

fn speed(gpu: &Gpu) -> std::io::Result<()> {
    let mut speeds = vec![bench::ceiling(gpu)];
    for n in [64, 128, 256, 512, 1024, 2048] {
        speeds.extend([Way::Plain, Way::Tiled].map(|way| bench::matmul(gpu, n, way)));
    }
    let rows: Vec<String> = speeds
        .iter()
        .map(|s| {
            println!("{:>8} {:>5} {:>7.0} GFLOPS", s.kernel, s.size, s.median());
            format!(
                r#"{{"kernel":"{}","n":{},"median_gflops":{:.1},"runs":{:.1?}}}"#,
                s.kernel,
                s.size,
                s.median(),
                s.gflops
            )
        })
        .collect();
    fs::write("film/bench.json", format!("{{\"gpu\":\"{}\",\"results\":{}}}\n", gpu.name(), array(&rows)))
}

/// The top left corner of one matrix of the stack.
fn matrix(gpu: &Gpu, t: &Tensor, which: usize, rows: usize, cols: usize) -> String {
    let (data, [_, height, width]) = (gpu.read(t), t.shape);
    let row = |i: usize| numbers(&data[(which * height + i) * width..][..cols]);
    format!("[{}]", (0..rows).map(row).collect::<Vec<_>>().join(","))
}

fn numbers(data: &[f32]) -> String {
    format!("{data:?}")
}

fn array(rows: &[String]) -> String {
    format!("[\n{}\n]", rows.join(",\n"))
}
