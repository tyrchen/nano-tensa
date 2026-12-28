//! Teach, choose, judge. The choosing set decides everything that has to be decided; the final set is asked once, at
//! the end, and nothing is changed after that.

use crate::lab::{Ask, FOLDER, Lab, quoted, verdict};
use crate::skills::{Skill, Split, Task, ask_for_poem, leaks};
use nano_tensa::four;
use nano_tensa::json::Json;
use nano_tensa::model::Model;
use nano_tensa::small;
use nano_tensa::tune::{Example, Plan, Tuner, evaluate, teach};
use std::error::Error;
use std::fmt::Write as _;
use std::io::Write as _;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// One training. Each has a folder of its own in out/tune.
struct Training {
    name: String,
    skill: Skill,
    plan: Plan,
    /// Only so many examples, if not all.
    only: Option<usize>,
    /// Beside weights in 4 bits.
    four: bool,
    /// Ask the choosing questions too, not only the loss.
    ask: bool,
}

/// The checkpoint that did best on the choosing set.
struct Kept {
    path: String,
    step: usize,
    json: String,
}

/// Four examples for those who only get to see some: for poems, two of each width.
fn shown(skill: Skill, split: &Split) -> Vec<Task> {
    let half = split.train.len() / 2;
    let which = if skill == Skill::Poem { [0, half, 1, half + 1] } else { [0, 1, 2, 3] };
    which.iter().map(|&n| split.train[n].clone()).collect()
}

struct Run<'a> {
    lab: Lab,
    folder: &'a str,
    four: &'a str,
}

impl Run<'_> {
    fn open(&self, four: bool, small_part: Option<&str>) -> Result<Model> {
        self.lab.gpu.tidy();
        let mut model = Model::open(&self.lab.gpu, if four { self.four } else { self.folder })?;
        if let Some(path) = small_part {
            small::load(&self.lab.gpu, &mut model, path)?;
        }
        Ok(model)
    }

    /// Something that is computed once and kept as text.
    fn once(&self, name: &str, work: impl FnOnce() -> Result<String>) -> Result<String> {
        let path = format!("{FOLDER}/{name}.json");
        if let Ok(text) = std::fs::read_to_string(&path) {
            return Ok(text);
        }
        self.lab.go_on()?;
        let text = work()?;
        std::fs::write(path, &text)?;
        println!("{name}: {text}");
        Ok(text)
    }

    fn train(&self, training: &Training) -> Result<Kept> {
        let Training { name, skill, plan, only, four, ask } = training;
        let (lab, gpu) = (&self.lab, &self.lab.gpu);
        let home = format!("{FOLDER}/{name}");
        std::fs::create_dir_all(&home)?;
        let split = skill.split();
        assert_eq!(leaks(&split.train, &split.choose), Default::default());
        assert_eq!(leaks(&split.train, &split.held), Default::default());
        let taught = &split.train[..only.unwrap_or(split.train.len())];
        let read = |file: &str| std::fs::read_to_string(format!("{home}/{file}")).unwrap_or_default();
        let whole = |text: String| text.rfind('\n').map_or(String::new(), |end| text[..=end].to_string());
        let mut log = whole(read("log.jsonl"));
        let looks = plan.steps / plan.every + 1;
        if log.lines().count() < looks {
            println!("{name}: {plan:?}, {} 个例子", taught.len());
            let (lessons, held) = (lab.examples(taught), lab.examples(&split.held));
            let mut model = self.open(*four, None)?;
            let state = format!("{home}/state");
            let mut tuner = if std::fs::exists(&state)? {
                Tuner::load(gpu, &mut model, &state)?
            } else {
                small::attach(gpu, &mut model, &small::PLACES, small::RANK, small::SCALE, plan.seed);
                Tuner::new(gpu, &model)
            };
            // Steps after the last save are made again, so forget what was written about them.
            let mut steps: String =
                read("steps.jsonl").lines().take(tuner.steps).fold(String::new(), |mut all, line| {
                    all += line;
                    all.push('\n');
                    all
                });
            loop {
                let look = log.lines().count() * plan.every;
                if tuner.steps < look {
                    lab.go_on()?;
                    teach(gpu, &model, &mut tuner, &lessons, plan, look, |line| {
                        let (step, loss, length, rate) = (line.step, line.loss, line.length, line.rate);
                        writeln!(steps, "{{\"step\":{step},\"loss\":{loss:.4},\"gradient\":{length:.4},\"rate\":{rate:e}}}").unwrap();
                    });
                    std::fs::write(format!("{home}/steps.jsonl"), &steps)?;
                    small::save(gpu, &small::list(gpu, &model), false, &format!("{home}/step-{look}"))?;
                    tuner.save(gpu, &model, &state)?;
                }
                lab.go_on()?;
                let mut line = format!("{{\"step\":{look}");
                let recent: Vec<f64> = steps
                    .lines()
                    .skip(look.saturating_sub(plan.every))
                    .map(|line| Json::parse(line).unwrap()["loss"].number().unwrap())
                    .collect();
                if !recent.is_empty() {
                    write!(line, ",\"train_loss\":{:.4}", recent.iter().sum::<f64>() / recent.len() as f64)?;
                }
                write!(line, ",\"held_loss\":{:.4}", evaluate(gpu, &model, &held, 10))?;
                if only.is_some() {
                    write!(
                        line,
                        ",\"loss_on_what_it_was_taught\":{:.4}",
                        evaluate(gpu, &model, &lessons, 8)
                    )?;
                }
                if *ask {
                    let again = || Ok(Model { config: model.config, weights: model.weights.clone() });
                    let answers =
                        lab.ask(&format!("{name}-{look}-choose"), &again, (Ask::Plain, &[]), &split.choose)?;
                    let right = split
                        .choose
                        .iter()
                        .zip(&answers)
                        .filter(|(task, answer)| skill.right(task, answer))
                        .count();
                    write!(line, ",\"choose_right\":{right},\"choose_asked\":{}", answers.len())?;
                    if look % (4 * plan.every) == 0 || look == plan.every {
                        write!(
                            line,
                            ",\"an_answer\":[{},{}]",
                            quoted(&split.choose[0].key),
                            quoted(&answers[0])
                        )?;
                    }
                }
                line.push('}');
                println!("  {line}");
                log += &line;
                log.push('\n');
                let mut file = std::fs::File::create(format!("{home}/log.jsonl"))?;
                file.write_all(log.as_bytes())?;
                if log.lines().count() == looks {
                    break;
                }
            }
        }
        // More right answers win; if two are equal, the lower loss on the held out examples.
        let score = |line: &str| {
            let json = Json::parse(line).unwrap();
            let number = |name: &str| json[name].number();
            (
                number("choose_right").unwrap_or(0.0),
                -number("held_loss").unwrap(),
                number("step").unwrap() as usize,
            )
        };
        let after = log.lines().skip(1).map(score);
        let best = after.max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))).ok_or("no steps")?;
        let steps = read("steps.jsonl");
        let json = format!(
            "{{\"name\":{name:?},\"skill\":{:?},\"examples\":{},\"beside_four_bits\":{four},\"steps\":{},\"batch\":{},\"rate\":{:e},\"climb\":{},\"kept_step\":{},\n\"looks\":[\n{}\n],\n\"every_step\":[\n{}\n]}}",
            skill.name(),
            taught.len(),
            plan.steps,
            plan.batch,
            plan.rate,
            plan.climb,
            best.2,
            log.trim_end().replace('\n', ",\n"),
            steps.trim_end().replace('\n', ",\n")
        );
        Ok(Kept { path: format!("{home}/step-{}", best.2), step: best.2, json })
    }

    /// The final set, once.
    fn last(
        &self,
        who: &str,
        model: &dyn Fn() -> Result<Model>,
        how: (Ask, &[Task]),
        skill: Skill,
        tasks: &[Task],
    ) -> Result<String> {
        let answers = self.lab.ask(&format!("{who}-last"), model, how, tasks)?;
        let (right, json) = verdict(skill, &skill.split().train, tasks, &answers);
        println!("{who}: {right} / {}", tasks.len());
        Ok(format!("{{\"who\":{who:?},\"skill\":{:?},{json}}}", skill.name()))
    }

    /// What has it forgotten? Ordinary questions, and the 574 tokens of episode 5.
    fn forgotten(&self, who: &str, model: &dyn Fn() -> Result<Model>, answers: &str) -> Result<String> {
        let (now, right) = self.lab.ordinary(who, model)?;
        let (before, _) = self.lab.ordinary("base", &|| self.open(false, None))?;
        let same = now.iter().zip(&before).filter(|(a, b)| a == b).count();
        self.once(&format!("forgotten-{who}"), || {
            let [chosen, all] = self.lab.the_574(&model()?, answers)?;
            Ok(format!(
                "{{\"who\":{who:?},\"ordinary_right\":{right},\"ordinary_asked\":{},\"ordinary_answers_unchanged\":{same},\"choices_as_the_reference\":{chosen},\"choices\":{all}}}",
                now.len()
            ))
        })
    }

    /// The small part folded into the weights: does the model still choose the same, place by place, along the
    /// answers it gave itself? As FP32, with the touched weights cut to BF16, and squeezed to 4 bits.
    fn folded(&self, kept: &Kept, tasks: &[Task], answers: &[String]) -> Result<String> {
        let (lab, gpu) = (&self.lab, &self.lab.gpu);
        let texts: Vec<Example> = tasks
            .iter()
            .zip(answers)
            .map(|(task, answer)| Example::new(&lab.words, &task.question, answer))
            .collect();
        let along = |model: &Model| -> Vec<(Vec<u32>, Vec<f32>)> {
            texts
                .iter()
                .map(|x| {
                    let (choices, scores) = lab.choices(model, &x.tokens[..x.tokens.len() - 1]);
                    (choices[x.asked - 1..].to_vec(), scores[(x.asked - 1) * model.config.vocab..].to_vec())
                })
                .collect()
        };
        let model = self.open(false, Some(&kept.path))?;
        let beside = along(&model);
        let folded = small::fold_all(gpu, &model);
        let touched: Vec<bool> = model.weights.iter().map(|weight| weight.beside.is_some()).collect();
        let changed = |change: &dyn Fn(usize, &nano_tensa::gpu::Tensor) -> nano_tensa::gpu::Tensor| {
            let weights = folded.weights.iter().enumerate().map(|(n, weight)| change(n, weight)).collect();
            Model { config: folded.config, weights }
        };
        let half = changed(&|n, weight| {
            if !touched[n] {
                return weight.clone();
            }
            let cut: Vec<f32> = gpu.read(weight).into_iter().map(four::bf16).collect();
            gpu.tensor(&cut, weight.shape)
        });
        let four_bits = changed(&|_, weight| {
            if weight.shape[1] == 1 {
                return weight.clone();
            }
            gpu.four(&four::squeeze(&gpu.read(weight), weight.shape[2]), weight.shape)
        });
        let plain = self.open(false, None)?;
        let mut rows = vec![];
        for (name, model) in
            [("FP32", &folded), ("BF16", &half), ("4 bits", &four_bits), ("without the small part", &plain)]
        {
            let now = along(model);
            let all: usize = beside.iter().map(|x| x.0.len()).sum();
            let same: usize = beside
                .iter()
                .zip(&now)
                .map(|(a, b)| a.0.iter().zip(&b.0).filter(|(a, b)| a == b).count())
                .sum();
            let differences =
                beside.iter().zip(&now).flat_map(|(a, b)| a.1.iter().zip(&b.1).map(|(a, b)| (a - b).abs()));
            let furthest =
                differences.fold(0.0f32, |most, x| if x.is_nan() { f32::INFINITY } else { most.max(x) });
            rows.push(format!(
                "{{\"folded_as\":{name:?},\"choices\":{all},\"same\":{same},\"furthest_score\":{furthest:e}}}"
            ));
        }
        Ok(format!("[\n{}\n]", rows.join(",\n")))
    }
}

fn plan(steps: usize, every: usize, rate: f32) -> Plan {
    Plan { steps, every, rate, ..Plan::default() }
}

/// Which skill? What the model does before anybody taught it anything, on a few questions of the choosing sets.
pub fn look(folder: &str) -> Result<()> {
    let lab = Lab::new(folder, None)?;
    let model = || Model::open(&lab.gpu, folder);
    let mut rows = vec![];
    for skill in [Skill::Poem, Skill::Ledger, Skill::Year] {
        let split = skill.split();
        let (shown, tasks) = (shown(skill, &split), &split.choose[..20]);
        for how in [Ask::Plain, Ask::InOne, Ask::Turns] {
            let answers = lab.ask(&format!("look-{}-{how:?}", skill.name()), &model, (how, &shown), tasks)?;
            let (right, json) = verdict(skill, &split.train, tasks, &answers);
            println!("{} {how:?}: {right} / 20  {:?}", skill.name(), &answers[..2]);
            rows.push(format!("{{\"skill\":{:?},\"asked_how\":\"{how:?}\",{json}}}", skill.name()));
        }
    }
    crate::save(
        "film/tune-look.json",
        &format!("\"model\":\"Qwen/Qwen3-0.6B\",\"rows\":[\n{}\n]", rows.join(",\n")),
    )
}

pub fn run(folder: &str, four: &str, answers: &str, minutes: Option<f64>) -> Result<()> {
    let run = Run { lab: Lab::new(folder, minutes)?, folder, four };
    let base = || run.open(false, None);
    let (poem, ledger) = (Skill::Poem.split(), Skill::Ledger.split());

    // 1. The rate, by the loss on the held out poems after a short training.
    let mut rates = vec![];
    for rate in [1e-4, 5e-4, 2e-3] {
        let name = format!("rate-{rate:e}");
        let kept = run.train(&Training {
            name,
            skill: Skill::Poem,
            plan: plan(200, 200, rate),
            only: None,
            four: false,
            ask: false,
        })?;
        let loss = Json::parse(&kept.json)?["looks"].list()[1]["held_loss"].number().unwrap();
        rates.push((loss, rate, kept.json));
    }
    let rate = rates.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;

    // 2. The trainings.
    let training = |name: &str, skill, steps, only, four| Training {
        name: name.into(),
        skill,
        plan: plan(steps, 100, rate),
        only,
        four,
        ask: true,
    };
    let taught = run.train(&training("poem", Skill::Poem, 800, None, false))?;
    let by_heart = run.train(&training("poem-64", Skill::Poem, 800, Some(64), false))?;
    let beside_four = run.train(&training("poem-four", Skill::Poem, 800, None, true))?;
    let second = run.train(&training("ledger", Skill::Ledger, 400, None, false))?;

    // 3. The base model may see four examples, in the better one of two forms.
    let mut few = vec![];
    for (skill, split) in [(Skill::Poem, &poem), (Skill::Ledger, &ledger)] {
        let shown = shown(skill, split);
        let mut tried = vec![];
        for how in [Ask::InOne, Ask::Turns] {
            let name = format!("base-{}-{how:?}-choose", skill.name());
            let answers = run.lab.ask(&name, &base, (how, &shown), &split.choose)?;
            tried.push((verdict(skill, &split.train, &split.choose, &answers).0, how));
        }
        let how = if tried[1].0 > tried[0].0 { Ask::Turns } else { Ask::InOne };
        few.push((
            how,
            shown,
            format!("{{\"skill\":{:?},\"in_one\":{},\"turns\":{}}}", skill.name(), tried[0].0, tried[1].0),
        ));
    }

    // 4. The final sets. Everything is decided by now.
    println!("保留的是第 {} 步", taught.step);
    let with = |path: &str| run.open(false, Some(path));
    let plain = (Ask::Plain, &[][..]);
    let mut last = vec![
        run.last("base-poem", &base, plain, Skill::Poem, &poem.last)?,
        run.last("base-poem-with-4-examples", &base, (few[0].0, &few[0].1), Skill::Poem, &poem.last)?,
        run.last("poem", &|| with(&taught.path), plain, Skill::Poem, &poem.last)?,
        run.last("poem-64", &|| with(&by_heart.path), plain, Skill::Poem, &poem.last)?,
        run.last("poem-four", &|| run.open(true, Some(&beside_four.path)), plain, Skill::Poem, &poem.last)?,
        run.last("base-ledger", &base, plain, Skill::Ledger, &ledger.last)?,
        run.last("base-ledger-with-4-examples", &base, (few[1].0, &few[1].1), Skill::Ledger, &ledger.last)?,
        run.last("ledger", &|| with(&second.path), plain, Skill::Ledger, &ledger.last)?,
    ];
    // The other small part, or other words: is it the skill that was learned, or the sentence?
    last.push(run.last(
        "poem-asked-for-ledger",
        &|| with(&taught.path),
        plain,
        Skill::Ledger,
        &ledger.last[..60],
    )?);
    last.push(run.last(
        "ledger-asked-for-poem",
        &|| with(&second.path),
        plain,
        Skill::Poem,
        &poem.last[..60],
    )?);
    for way in 1..=3 {
        let other = |task: &Task| {
            let width = if task.key.starts_with('5') { 5 } else { 7 };
            Task { question: ask_for_poem(width, &task.key[1..], way), ..task.clone() }
        };
        let tasks: Vec<Task> = poem.last[..60].iter().map(other).collect();
        last.push(run.last(&format!("base-poem-words-{way}"), &base, plain, Skill::Poem, &tasks)?);
        last.push(run.last(
            &format!("poem-words-{way}"),
            &|| with(&taught.path),
            plain,
            Skill::Poem,
            &tasks,
        )?);
    }

    // 5. What it forgot, and folding.
    let forgotten = [
        run.forgotten("base", &base, answers)?,
        run.forgotten("poem", &|| with(&taught.path), answers)?,
        run.forgotten("poem-64", &|| with(&by_heart.path), answers)?,
        run.forgotten("ledger", &|| with(&second.path), answers)?,
    ];
    let folded = run.once("folded", || {
        let answers = run.lab.ask("poem-last", &|| with(&taught.path), plain, &poem.last)?;
        run.folded(&taught, &poem.last, &answers)
    })?;
    let sizes = [&taught.path, &format!("{folder}/model.safetensors")]
        .map(|path| std::fs::metadata(path).unwrap().len());
    let sets = [("poem", &poem), ("ledger", &ledger)].map(|(name, split)| {
        format!(
            "{{\"skill\":{name:?},\"train\":{},\"held\":{},\"choose\":{},\"last\":{}}}",
            split.train.len(),
            split.held.len(),
            split.choose.len(),
            split.last.len()
        )
    });
    let rates: Vec<String> = rates.into_iter().map(|rate| rate.2).collect();
    let few: Vec<&str> = few.iter().map(|x| x.2.as_str()).collect();
    crate::save(
        "film/tune.json",
        &format!(
            "\"model\":\"Qwen/Qwen3-0.6B\",\"beside\":{:?},\"rank\":{},\"scale\":{},\"small_file_bytes\":{},\"model_file_bytes\":{},\n\"sets\":[{}],\n\"rates\":[\n{}\n],\n\"trainings\":[\n{}\n],\n\"examples_in_the_question_on_the_choosing_set\":[{}],\n\"last\":[\n{}\n],\n\"forgotten\":[\n{}\n],\n\"folded\":{folded}",
            small::PLACES,
            small::RANK,
            small::SCALE,
            sizes[0],
            sizes[1],
            sets.join(","),
            rates.join(",\n"),
            [&taught.json[..], &by_heart.json, &beside_four.json, &second.json].join(",\n"),
            few.join(","),
            last.join(",\n"),
            forgotten.join(",\n")
        ),
    )
}

/// One more poem from what was taught: first in the words of the lessons, then in three it has never seen. film/ keeps
/// nothing of it.
pub fn ask(folder: &str, small_part: &str, heads: &str) -> Result<()> {
    let lab = Lab::new(folder, None)?;
    let mut model = Model::open(&lab.gpu, folder)?;
    small::load(&lab.gpu, &mut model, small_part)?;
    let again = || Ok(Model { config: model.config, weights: model.weights.clone() });
    let some = Skill::Poem.split().last[0].clone();
    let ways = [5, 7].map(|width| (0..=3).map(move |way| ask_for_poem(width, heads, way)));
    let tasks: Vec<Task> =
        ways.into_iter().flatten().map(|question| Task { question, ..some.clone() }).collect();
    let answers = lab.ask(&format!("ask-{heads}"), &again, (Ask::Plain, &[]), &tasks)?;
    for (task, answer) in tasks.iter().zip(answers) {
        println!("{}\n    {answer}", task.question);
    }
    Ok(())
}
