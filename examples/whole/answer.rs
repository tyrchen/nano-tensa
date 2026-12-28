//! The third join: from the last training step to the first answer. Four ways, their bytes and commands, and whether
//! the model says the same afterwards.

use crate::learn::{plan, poems};
use crate::skills::Skill;
use crate::{Result, save};
use nano_tensa::chat::{ends, page};
use nano_tensa::crowd::Engine;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::serve::{Request, Settings};
use nano_tensa::tune::{Tuner, evaluate, teach};
use nano_tensa::words::Words;
use nano_tensa::{four, small, together};

const STEPS: usize = 40;
const HOME: &str = "out/whole";

/// Sixteen questions at once to the engine of many. Returns the answers, and the commands of a pass in which all write.
fn ask(gpu: &Gpu, model: &Model, words: &Words, questions: &[Vec<u32>]) -> (Vec<Vec<u32>>, usize) {
    let settings =
        Settings { people: 16, rows: 128, guesses: 0, keep: true, together: false, ends: ends(words) };
    let mut engine = Engine::new(gpu, model, settings, 64);
    engine.passes = None; // the commands of every pass are counted
    for text in questions {
        let request = Request { text: text.clone(), room: 48, temperature: 0.0, seed: 1 };
        engine.scheduler.join(request).unwrap();
    }
    let (mut answers, mut commands) = (vec![vec![]; questions.len()], 0);
    while !engine.scheduler.is_empty() {
        let (pass, before) = (engine.scheduler.plan(), gpu.sent.get());
        for news in engine.compute(&pass) {
            answers[news.id as usize - 1].extend(news.tokens);
        }
        if pass.iter().all(|piece| piece.tokens.len() == 1) && pass.len() > 1 {
            commands = commands.max(gpu.sent.get() - before);
        }
    }
    (answers, commands)
}

fn size(path: &str) -> u64 {
    std::fs::metadata(path).map_or(0, |file| file.len())
}

pub fn answer(folder: &str, small_folder: &str) -> Result<()> {
    std::fs::create_dir_all(HOME)?;
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let [lessons, held] = poems(&words);
    let split = Skill::Poem.split();
    let questions: Vec<Vec<u32>> = split.choose[..16]
        .iter()
        .map(|task| page(&words, &[("user", task.question.clone())], false))
        .collect();
    let taught = format!("{HOME}/small.safetensors");

    // Teach a little with 16-bit products, and go on in the same process.
    let gpu = Gpu::new();
    let mut model = Model::open(&gpu, folder)?;
    together::narrow(&gpu, &mut model);
    small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
    teach(&gpu, &model, &mut Tuner::new(&gpu, &model), &lessons, &plan(STEPS), STEPS, |_| ());
    together::widen(&gpu);
    small::save(&gpu, &small::list(&gpu, &model), false, &taught)?;
    let taught_bytes = size(&taught);

    let matrices: Vec<usize> = model.weights.iter().filter(|w| w.shape[1] > 1).map(|w| w.len()).collect();
    let changed: Vec<usize> = model.weights.iter().filter(|w| w.beside.is_some()).map(|w| w.len()).collect();
    let (all, few): (usize, usize) = (matrices.iter().sum(), changed.iter().sum());
    let mut rows = vec![];
    let mut right: Vec<Vec<u32>> = vec![];
    let mut row = |gpu: &Gpu, model: &Model, name: &str, pressed: [usize; 2], disk: [u64; 2]| {
        let (answers, commands) = ask(gpu, model, &words, &questions);
        if right.is_empty() {
            right = answers.clone();
        }
        let same = answers.iter().zip(&right).filter(|(a, b)| a == b).count();
        let unseen = evaluate(gpu, model, &held, 4);
        let weights: usize = model.weights.iter().map(|w| w.bytes()).sum();
        let first = String::from_utf8_lossy(&words.decode(&answers[0])).into_owned();
        println!(
            "{name}:压 {} 块矩阵、{} 个数,写盘 {:.3} GB,读盘 {:.3} GB;权重 {:.3} GB,一趟 {commands} 条命令;{same} / 16 个答案一样,没见过的 {} 首损失 {unseen:.4};{first:?}",
            pressed[0],
            pressed[1],
            disk[0] as f64 / 1e9,
            disk[1] as f64 / 1e9,
            weights as f64 / 1e9,
            held.len()
        );
        rows.push(format!(
            "{{\"way\":{name:?},\"matrices_pressed\":{},\"numbers_pressed\":{},\"bytes_written_to_disk\":{},\"bytes_read_from_disk\":{},\"weight_bytes\":{weights},\"commands_of_a_pass\":{commands},\"same_answers_as_the_first_way\":{same},\"questions\":{},\"unseen_loss\":{unseen:.5}}}",
            pressed[0],
            pressed[1],
            disk[0],
            disk[1],
            questions.len()
        ));
    };

    // In memory first: it takes the place of the model that was taught.
    let pressed = together::press(&gpu, model);
    row(&gpu, &pressed, "in memory: fold, press, serve", [matrices.len(), all], [0, 0]);
    let bytes: Vec<Vec<u8>> = pressed.weights.iter().map(|w| gpu.bytes(w)).collect();
    drop(pressed);
    gpu.tidy();

    // The way of episodes 14 and 9, with two folders in between.
    let mut model = Model::open(&gpu, folder)?;
    small::load(&gpu, &mut model, &taught)?;
    let [whole, folder_of_four] = ["folded", "four"].map(|name| format!("{HOME}/{name}"));
    small::save_model(&gpu, &small::fold_all(&gpu, &model), folder, &whole, false)?;
    drop(model);
    gpu.tidy();
    four::convert(&whole, &folder_of_four)?;
    let [big, little] = [&whole, &folder_of_four].map(|folder| size(&format!("{folder}/model.safetensors")));
    let model = Model::open(&gpu, &folder_of_four)?;
    let same_bytes = model.weights.iter().zip(&bytes).all(|(w, bytes)| &gpu.bytes(w) == bytes);
    println!("两条路,权重的每一个字节都一样:{same_bytes}");
    assert!(same_bytes);
    let disk = [
        taught_bytes + big + little,
        size(&format!("{folder}/model.safetensors")) + taught_bytes + big + little,
    ];
    row(&gpu, &model, "through files: save, fold, press, open", [matrices.len(), all], disk);
    drop(model);
    gpu.tidy();
    std::fs::remove_dir_all(&whole)?;
    std::fs::remove_dir_all(&folder_of_four)?;

    // Taught beside weights that are in 4 bits already: only what has learned is pressed, for the second time.
    let mut model = Model::open(&gpu, small_folder)?;
    small::attach(&gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, 14);
    teach(&gpu, &model, &mut Tuner::new(&gpu, &model), &lessons, &plan(STEPS), STEPS, |_| ());
    row(&gpu, &model, "taught beside 4 bits, nothing folded", [0, 0], [0, 0]);
    let model = together::press(&gpu, model);
    row(&gpu, &model, "taught beside 4 bits, fold and press what has learned", [changed.len(), few], [0, 0]);
    save(
        "film/whole-answer.json",
        &format!(
            "\"model\":\"Qwen/Qwen3-0.6B\",\"steps\":{STEPS},\"unseen_poems\":{},\"same_bytes_in_memory_and_through_files\":{same_bytes},\"rows\":[\n{}\n]",
            held.len(),
            rows.join(",\n")
        ),
    )
}
