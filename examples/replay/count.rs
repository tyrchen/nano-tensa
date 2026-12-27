//! What can be known without a clock: commands, rounds, barriers and bytes. Everything is worked out from the sheet of a
//! recording, which says what every command of the engine reads and writes.

use crate::safe::order;
use nano_tensa::ahead::Writer;
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::learner::Learner;
use nano_tensa::model::Model;
use nano_tensa::replay::{Life, Line, Recording, Sheet, Touched, Uses, lives, rounds, share};
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, total};
use nano_tensa::words::Words;
use std::error::Error;

/// How many barriers does the encoder set if it takes the commands in this order?
fn barriers(uses: impl IntoIterator<Item = Uses>) -> usize {
    let mut touched = Touched::default();
    uses.into_iter().filter(|uses| touched.add(uses)).count()
}

/// Every result in between gets a place in one block, planned with these rounds. Returns who then reads and writes the
/// same bytes, and the size of the block. It is cut wherever a place begins or ends, and a command names all the pieces
/// that it touches.
fn after_sharing(sheet: &Sheet, when: &[usize]) -> (Vec<Uses>, usize) {
    let all = lives(&sheet.uses, when, &sheet.bytes);
    let wanted: Vec<usize> = (0..all.len()).filter(|&n| sheet.inner[n]).collect();
    let (places, whole) = share(&wanted.iter().map(|&n| all[n]).collect::<Vec<Life>>());
    let ends = |i: usize| [places[i], places[i] + sheet.bytes[wanted[i]]];
    let mut cuts: Vec<usize> = (0..wanted.len()).flat_map(ends).collect();
    cuts.sort_unstable();
    cuts.dedup();
    // What stays outside of the block keeps its number; the pieces are numbered after all of them.
    let mut pieces: Vec<Vec<usize>> = (0..all.len()).map(|n| vec![n]).collect();
    for (i, &n) in wanted.iter().enumerate() {
        let [from, to] = ends(i).map(|at| all.len() + cuts.binary_search(&at).unwrap());
        pieces[n] = (from..to).collect();
    }
    let cut = |blocks: &[usize]| blocks.iter().flat_map(|&n| pieces[n].clone()).collect();
    let uses = sheet.uses.iter().map(|uses| Uses { reads: cut(&uses.reads), writes: cut(&uses.writes) });
    (uses.collect(), whole)
}

/// The most bytes that are needed at the same time: no plan can do with less.
fn least(sheet: &Sheet, when: &[usize]) -> usize {
    let all = lives(&sheet.uses, when, &sheet.bytes);
    let mut there = vec![0; when.iter().max().unwrap() + 1];
    for (life, _) in all.iter().zip(&sheet.inner).filter(|(_, inner)| **inner) {
        there[life.first..=life.last].iter_mut().for_each(|bytes| *bytes += life.bytes);
    }
    *there.iter().max().unwrap()
}

/// What fills the memory in the fullest round? By the command that wrote it first: its name, how many results, bytes.
fn fullest(recording: &Recording) -> Vec<(String, usize, usize)> {
    let sheet = &recording.sheet;
    let all = lives(&sheet.uses, &sheet.rounds, &sheet.bytes);
    let there = |round: usize| -> Vec<usize> {
        let needed = |n: &usize| sheet.inner[*n] && (all[*n].first..=all[*n].last).contains(&round);
        (0..sheet.bytes.len()).filter(needed).collect()
    };
    let bytes = |results: &[usize]| results.iter().map(|&n| sheet.bytes[n]).sum::<usize>();
    let there: Vec<Vec<usize>> = (0..=*sheet.rounds.iter().max().unwrap()).map(there).collect();
    let results = there.iter().max_by_key(|results| bytes(results)).unwrap();
    let mut by_name = std::collections::BTreeMap::<&str, Vec<usize>>::new();
    for &n in results {
        let writer = order(recording).into_iter().position(|i| sheet.uses[i].writes.contains(&n)).unwrap();
        by_name.entry(&recording.steps[writer].name).or_default().push(n);
    }
    let mut parts: Vec<_> =
        by_name.into_iter().map(|(name, all)| (name.to_string(), all.len(), bytes(&all))).collect();
    parts.sort_by_key(|(_, _, bytes)| std::cmp::Reverse(*bytes));
    parts
}

/// All that a recording tells.
fn sheet(recording: &Recording) -> String {
    let sheet = &recording.sheet;
    let commands = sheet.uses.len();
    let in_order: Vec<usize> = (0..commands).collect();
    let mut sizes = vec![0; sheet.rounds.iter().max().unwrap() + 1];
    sheet.rounds.iter().for_each(|&round| sizes[round] += 1);
    let mut with = std::collections::BTreeMap::<usize, usize>::new();
    sizes.iter().for_each(|&size| *with.entry(size).or_default() += 1);

    let waiting = recording.steps.iter().filter(|step| step.waits).count();
    assert_eq!(waiting + 1, sizes.len(), "a barrier between two rounds");
    let own_places = barriers(sheet.uses.clone());
    // Sharing planned in the order of the list, as if every command were a round.
    let (tight, in_the_order_of_the_list) = after_sharing(sheet, &in_order);
    let (loose, bytes) = after_sharing(sheet, &sheet.rounds);
    assert_eq!(bytes, recording.bytes);
    let shared_places = barriers(tight.clone());
    // With places that were planned in rounds, sharing makes nobody wait longer.
    assert!(rounds(&tight).iter().max() >= sheet.rounds.iter().max());
    let mut by_round: Vec<usize> = in_order.clone();
    by_round.sort_by_key(|&i| sheet.rounds[i]);
    assert_eq!(barriers(by_round.iter().map(|&i| loose[i].clone())), waiting);

    let inner = || sheet.bytes.iter().zip(&sheet.inner).filter(|(_, inner)| **inner).map(|(bytes, _)| bytes);
    let (results, own): (usize, usize) = (inner().count(), inner().sum());
    let numbers: usize = recording.steps.iter().map(|step| step.numbers.len()).sum();
    let follow: usize = recording.steps.iter().map(|step| step.follows.len()).sum();
    let follow_in = recording.steps.iter().filter(|step| !step.follows.is_empty()).count();
    let [least_list, least_rounds] = [&in_order, &sheet.rounds].map(|when| least(sheet, when));
    println!(
        "    {commands} 条命令,{} 轮;按原来的顺序要 {own_places} 道屏障(按顺序让了地方以后 {shared_places}),排成轮 {waiting} 道,按顺序让地方再排 {} 道",
        sizes.len(),
        rounds(&tight).iter().max().unwrap()
    );
    println!("    一轮里的命令数 → 轮数 {with:?}");
    println!(
        "    中间结果 {results} 个,各占各的 {own} 字节,按顺序让地方 {in_the_order_of_the_list}(最少 {least_list}),按轮让地方 {bytes}(最少 {least_rounds})"
    );
    let widest = (0..sizes.len()).max_by_key(|&round| (sizes[round], std::cmp::Reverse(round))).unwrap();
    let mut widest: Vec<&str> = recording
        .steps
        .iter()
        .zip(order(recording))
        .filter(|(_, i)| sheet.rounds[*i] == widest)
        .map(|(step, _)| step.name.as_str())
        .collect();
    widest.sort_unstable();
    println!("      最宽的一轮:{widest:?}");
    let fullest: Vec<String> = fullest(recording)
        .iter()
        .take(6)
        .map(|(name, results, bytes)| {
            println!("      最满的一轮里:{name} {results} 个,{bytes} 字节");
            format!("[{name:?},{results},{bytes}]")
        })
        .collect();
    println!("    命令里一共 {numbers} 个数,每个 token 变的 {follow} 个,在 {follow_in} 条命令里");
    let with: Vec<String> = with.iter().map(|(size, rounds)| format!("[{size},{rounds}]")).collect();
    format!(
        "\"commands\":{commands},\"rounds\":{},\"barriers\":{{\"in_the_order_of_the_list\":{own_places},\"in_the_order_of_the_list_after_sharing\":{shared_places},\"sorted_into_rounds\":{waiting},\"sorted_after_sharing_in_the_order_of_the_list\":{}}},\"commands_in_a_round_and_how_many_rounds\":[{}],\n \"results_in_between\":{results},\"bytes\":{{\"a_place_for_every_result\":{own},\"shared_in_the_order_of_the_list\":{in_the_order_of_the_list},\"least_in_the_order_of_the_list\":{least_list},\"shared_in_rounds\":{bytes},\"least_in_rounds\":{least_rounds}}},\n \"most_of_the_fullest_round\":[{}],\n \"the_first_of_the_widest_rounds\":{widest:?},\n \"numbers_in_all_commands\":{numbers},\"numbers_that_follow\":{follow},\"commands_with_such_numbers\":{follow_in}",
        sizes.len(),
        rounds(&tight).iter().max().unwrap(),
        with.join(","),
        fullest.join(",")
    )
}

/// Command buffers and bytes on the GPU for one round of some work on every line. The memory pool is empty before.
fn on_every_line(gpu: &Gpu, mut work: impl FnMut()) -> String {
    let mut rows = vec![];
    for line in [Line::Stops, Line::Early, Line::SideBySide, Line::Planned] {
        gpu.line.set(line);
        gpu.wait();
        gpu.tidy();
        let before = gpu.memory();
        gpu.timeline.start();
        work();
        gpu.wait();
        let buffers = gpu.timeline.stop().iter().filter(|span| span.what == "GPU").count();
        let bytes = gpu.memory() - before;
        println!("    {line:?}: {buffers} 个命令缓冲,用掉 {bytes} 字节新内存");
        rows.push(format!("{{\"line\":\"{line:?}\",\"command_buffers\":{buffers},\"new_bytes\":{bytes}}}"));
    }
    gpu.tidy();
    rows.join(",\n  ")
}

/// Texts of so many tokens that are there already.
const PAST: [usize; 2] = [64, 1024];
const STEPS: [usize; 2] = [128, 1024];

fn token(folder: &str, weights: &str, rows: &mut Vec<String>) -> Result<(), Box<dyn Error>> {
    let gpu = Gpu::new();
    let model = Model::open(&gpu, folder)?;
    for past in PAST {
        println!("  {weights},前面 {past} 个 token");
        let ids: Vec<u32> = (0..past as u32).map(|i| 100 + i * 7 % 1000).collect();
        for chooses in [false, true] {
            gpu.line.set(Line::Planned);
            let mut writer = Writer::new(&gpu, &model, chooses);
            writer.read(&gpu.ids(&ids));
            (0..3).for_each(|_| drop(writer.next(&gpu.ids(&[7]))));
            let recording = writer.recording().unwrap();
            let told = sheet(recording);
            rows.push(format!(
                "{{\"weights\":{weights:?},\"already_there\":{past},\"the_gpu_chooses\":{chooses},\"room_for\":{},{told}",
                recording.room()
            ));
        }
        // One token in the ordinary way, always the same one, on every line.
        let mut cache = vec![None; model.config.layers];
        let forward = |ids: &Tensor, cache: &mut nano_tensa::model::Cache| {
            let mut tape = Tape::new(&gpu);
            let scores = model.forward(&mut tape, ids, 1, Some(cache));
            tape.finish(scores)
        };
        gpu.read(&forward(&gpu.ids(&ids), &mut cache));
        gpu.read(&forward(&gpu.ids(&[7]), &mut cache)); // moves the cache to a place with room
        let lines = on_every_line(&gpu, || drop(gpu.read(&forward(&gpu.ids(&[7]), &mut cache.clone()))));
        // Both rows tell the same about a token in the ordinary way, so only the first one does.
        let last = rows.len() - 2;
        rows[last] += &format!(",\n \"computed_anew\":[\n  {lines}]}}");
        rows[last + 1] += "}";
    }
    Ok(())
}

fn step(folder: &str, rows: &mut Vec<String>) -> Result<(), Box<dyn Error>> {
    let gpu = Gpu::new();
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let model = Model::open(&gpu, folder)?;
    let text =
        words.encode(&std::fs::read_to_string("data/train.txt")?.chars().take(4000).collect::<String>());
    for chars in STEPS {
        println!("  训练一步,{chars} 个 token");
        let (tokens, targets) = (gpu.ids(&text[..chars]), gpu.ids(&text[1..=chars]));
        gpu.line.set(Line::Planned);
        let mut learner = Learner::new(&gpu, &model);
        gpu.wait();
        let (before, clock) = (gpu.memory(), "gpu_bytes_with_weights_and_optimizer");
        learner.step(&tokens, &targets, 1, 0.0, chars);
        gpu.wait();
        let told = sheet(learner.recording().unwrap());
        drop(learner);
        gpu.tidy();
        let mut optimizer = AdamW::new(&gpu, &model);
        let lines = on_every_line(&gpu, || {
            let (tokens, targets) = (gpu.ids(&text[..chars]), gpu.ids(&text[1..=chars]));
            let mut tape = Tape::forgetful(&gpu);
            let scores = model.forward(&mut tape, &tokens, 1, None);
            let loss = tape.cross_entropy(scores, &targets);
            let seed = tape.value(loss);
            tape.backward(loss, seed);
            optimizer.step(&tape, &model, 0.0, chars);
            total(&gpu, &tape.finish(loss));
        });
        rows.push(format!(
            "{{\"tokens\":{chars},\"{clock}\":{before},{told},\n \"computed_anew\":[\n  {lines}]}}"
        ));
    }
    Ok(())
}

/// Returns what goes into film/replay-count.json.
pub fn count(folder: &str, four: &str) -> Result<String, Box<dyn Error>> {
    let (mut tokens, mut steps) = (vec![], vec![]);
    for (weights, folder) in [("FP32", folder), ("4 bit", four)] {
        token(folder, weights, &mut tokens)?;
    }
    step(folder, &mut steps)?;
    Ok(format!("\"token\":[\n{}\n],\n\"training_step\":[\n{}\n]", tokens.join(",\n"), steps.join(",\n")))
}
