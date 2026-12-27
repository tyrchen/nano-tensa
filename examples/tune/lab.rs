//! The model, and asking it questions. Every answer goes to out/tune at once, so that a run can stop at any moment.

use crate::skills::{Skill, Task, copied, interval};
use nano_tensa::chat::{Turn, page};
use nano_tensa::data::Rng;
use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::model::Model;
use nano_tensa::tape::Tape;
use nano_tensa::tune::Example;
use nano_tensa::words::Words;
use nano_tensa::write::{pick, write};
use std::error::Error;
use std::io::Write;
use std::time::{Duration, Instant};

pub const FOLDER: &str = "out/tune";
/// The longest answer to a question of a skill, and to any other question.
const LONGEST: [usize; 2] = [96, 64];

/// The time of this run is over; everything so far is on disk.
#[derive(Debug)]
pub struct TimeIsUp;

impl std::fmt::Display for TimeIsUp {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "time is up: start again to go on")
    }
}

impl Error for TimeIsUp {}

pub struct Lab {
    pub gpu: Gpu,
    pub words: Words,
    pub deadline: Option<Instant>,
}

/// How the base model is asked: only the question, or with four examples, all in one question or as a conversation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ask {
    Plain,
    InOne,
    Turns,
}

impl Ask {
    fn turns(self, examples: &[Task], question: &str) -> Vec<Turn> {
        let ask = |text: String| ("user", text);
        match self {
            Ask::Plain => vec![ask(question.to_string())],
            Ask::InOne => {
                let shown = examples.iter().map(|x| format!("问：{}\n答：{}\n\n", x.question, x.answer));
                vec![ask(format!(
                    "照着例子回答，只写答案。\n\n{}问：{question}\n答：",
                    shown.collect::<String>()
                ))]
            }
            Ask::Turns => {
                let turns =
                    examples.iter().flat_map(|x| [ask(x.question.clone()), ("assistant", x.answer.clone())]);
                turns.chain([ask(question.to_string())]).collect()
            }
        }
    }
}

impl Lab {
    pub fn new(folder: &str, minutes: Option<f64>) -> Result<Lab, Box<dyn Error>> {
        std::fs::create_dir_all(format!("{FOLDER}/answers"))?;
        let deadline = minutes.map(|minutes| Instant::now() + Duration::from_secs_f64(60.0 * minutes));
        Ok(Lab { gpu: Gpu::new(), words: Words::open(&format!("{folder}/tokenizer.json"))?, deadline })
    }

    pub fn go_on(&self) -> Result<(), TimeIsUp> {
        if self.deadline.is_some_and(|deadline| Instant::now() > deadline) { Err(TimeIsUp) } else { Ok(()) }
    }

    fn write(&self, model: &Model, turns: &[Turn], longest: usize) -> String {
        let ends = [self.words.mark("<|im_end|>"), self.words.mark("<|endoftext|>")];
        let written = write(&self.gpu, model, &page(&self.words, turns, false), longest, |scores| {
            Some(pick(scores, 0.0, &mut Rng(0))).filter(|next| !ends.contains(next))
        });
        String::from_utf8_lossy(&self.words.decode(&written)).into_owned()
    }

    /// Ask every question once and keep the answers under a name. What is there already is not asked again. `get`
    /// gives the model only if somebody has to answer.
    pub fn answers(
        &self,
        name: &str,
        model: &dyn Fn() -> Result<Model, Box<dyn Error>>,
        questions: &[Vec<Turn>],
        longest: usize,
    ) -> Result<Vec<String>, Box<dyn Error>> {
        let path = format!("{FOLDER}/answers/{name}.jsonl");
        let old = std::fs::read_to_string(&path).unwrap_or_default();
        // A line that was cut off by a stop is written again.
        let whole = old.rfind('\n').map_or("", |end| &old[..=end]);
        let mut answers = vec![];
        for line in whole.lines() {
            answers.push(Json::parse(line)?.text().ok_or("not a text")?.to_string());
        }
        if answers.len() == questions.len() {
            return Ok(answers);
        }
        std::fs::write(&path, whole)?;
        let mut file = std::fs::OpenOptions::new().append(true).open(&path)?;
        let model = model()?;
        for turns in &questions[answers.len()..] {
            self.go_on()?;
            let answer = self.write(&model, turns, longest);
            writeln!(file, "{}", quoted(&answer))?;
            answers.push(answer);
        }
        Ok(answers)
    }

    /// Ask the questions of a skill.
    pub fn ask(
        &self,
        name: &str,
        model: &dyn Fn() -> Result<Model, Box<dyn Error>>,
        (how, examples): (Ask, &[Task]),
        tasks: &[Task],
    ) -> Result<Vec<String>, Box<dyn Error>> {
        let questions: Vec<Vec<Turn>> =
            tasks.iter().map(|task| how.turns(examples, &task.question)).collect();
        self.answers(name, model, &questions, LONGEST[0])
    }

    /// The ordinary questions of data/ordinary.tsv. Returns the answers and how many are right.
    pub fn ordinary(
        &self,
        name: &str,
        model: &dyn Fn() -> Result<Model, Box<dyn Error>>,
    ) -> Result<(Vec<String>, usize), Box<dyn Error>> {
        let text = std::fs::read_to_string("data/ordinary.tsv")?;
        let rows: Vec<(&str, &str)> = text.lines().filter_map(|line| line.split_once('\t')).collect();
        let questions: Vec<Vec<Turn>> = rows.iter().map(|row| Ask::Plain.turns(&[], row.0)).collect();
        let answers = self.answers(&format!("{name}-ordinary"), model, &questions, LONGEST[1])?;
        let right =
            |(answer, row): (&String, &(&str, &str))| row.1.split('|').any(|good| answer.contains(good));
        let count = answers.iter().zip(&rows).filter(|pair| right(*pair)).count();
        Ok((answers, count))
    }

    pub fn examples(&self, tasks: &[Task]) -> Vec<Example> {
        tasks.iter().map(|task| Example::new(&self.words, &task.question, &task.answer)).collect()
    }

    /// The likeliest next token at every place of a text, and all the scores if they are wanted.
    pub fn choices(&self, model: &Model, tokens: &[u32]) -> (Vec<u32>, Vec<f32>) {
        let mut tape = Tape::new(&self.gpu);
        let scores = model.forward(&mut tape, &self.gpu.ids(tokens), 1, None);
        let scores = self.gpu.read(&tape.finish(scores));
        let best = |row: &[f32]| pick(row, 0.0, &mut Rng(0));
        (scores.chunks(model.config.vocab).map(best).collect(), scores)
    }

    /// The 574 tokens of episode 5: how many would this model still choose?
    pub fn the_574(&self, model: &Model, answers: &str) -> Result<[usize; 2], Box<dyn Error>> {
        let cases = Json::parse(&std::fs::read_to_string(format!("{answers}/cases.json"))?)?;
        let (mut same, mut all) = (0, 0);
        for case in cases.list() {
            let ids = |name: &str| -> Vec<u32> {
                case[name].list().iter().filter_map(Json::number).map(|n| n as u32).collect()
            };
            let (asked, expected) = (ids("ids"), ids("greedy"));
            let text = [&asked[..], &expected[..expected.len() - 1]].concat();
            let (choices, _) = self.choices(model, &text);
            same += choices[asked.len() - 1..].iter().zip(&expected).filter(|(a, b)| a == b).count();
            all += expected.len();
        }
        Ok([same, all])
    }
}

/// A text as JSON. Rust's own way of quoting differs for a few characters.
pub fn quoted(text: &str) -> String {
    let one = |c: char| match c {
        '"' => "\\\"".to_string(),
        '\\' => "\\\\".to_string(),
        '\n' => "\\n".to_string(),
        c if (c as u32) < 32 => format!("\\u{:04x}", c as u32),
        c => c.to_string(),
    };
    format!("\"{}\"", text.chars().map(one).collect::<String>())
}

/// How many are right, as JSON, with a few answers to look at.
pub fn verdict(skill: Skill, train: &[Task], tasks: &[Task], answers: &[String]) -> (usize, String) {
    let pairs = || tasks.iter().zip(answers);
    let right = pairs().filter(|(task, answer)| skill.right(task, answer)).count();
    let somewhere = pairs().filter(|(task, answer)| skill.somewhere(task, answer)).count();
    let [low, high] = interval(right, tasks.len());
    let mut json = format!(
        "\"asked\":{},\"right\":{right},\"interval_95\":[{low:.4},{high:.4}],\"right_somewhere_in_the_answer\":{somewhere}",
        tasks.len()
    );
    if skill == Skill::Poem {
        let (copied, lines) = copied(train, answers);
        json += &format!(",\"lines\":{lines},\"lines_copied_from_training\":{copied}");
    }
    let shown: Vec<String> = pairs()
        .take(10)
        .map(|(task, answer)| {
            format!("[{},{},{}]", quoted(&task.key), quoted(answer), skill.right(task, answer))
        })
        .collect();
    (right, format!("{json},\n\"first_ten\":[{}]", shown.join(",\n")))
}
