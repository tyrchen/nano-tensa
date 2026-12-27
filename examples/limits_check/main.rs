//! Open the envelope: film/count.json says how fast DeepSeek-R1-Distill-Qwen-1.5B can
//! possibly write one token after 1,024 others. Here a real engine, the installed tensa command, does it.
//!
//!   cargo run --release --example limits_check -- <model directory>
//!
//! Needs film/count.json made with measured limits, and an idle GPU. Writes film/limits_check.json.

#[path = "../limits/idle.rs"]
mod idle;

use idle::{Note, Quiet};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const ADDRESS: &str = "127.0.0.1:8497";
const PROMPT: usize = 1024;
/// Tokens written after the first one; their time is what we want.
const WRITTEN: usize = 128;
const WARM_UP: usize = 2;
const ROUNDS: usize = 9;
const PATIENCE: [Duration; 2] = [Duration::from_secs(60), Duration::from_secs(8 * 60)];

/// Does the time of one token depend on how many are there already? Prompts of these lengths, each
/// measured this many times, writing this many tokens.
const LENGTHS: [usize; 6] = [64, 256, 512, 1024, 1536, 2048];
const LENGTH_ROUNDS: usize = 5;
const LENGTH_WRITTEN: usize = 32;

/// The server is stopped however this program ends.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// One finished request: seconds, tokens in the prompt, tokens written.
struct Answer {
    seconds: f64,
    prompt: usize,
    written: usize,
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

/// The number that follows a name in a JSON text.
fn number(text: &str, name: &str) -> f64 {
    let after = text.split(&format!("\"{name}\":")).nth(1).unwrap_or_else(|| panic!("no {name} in {text}"));
    after.split([',', '}', '\n']).next().unwrap().trim().parse().unwrap()
}

fn ask(prompt: &str, tokens: usize) -> Answer {
    let content = prompt.replace('\n', "\\n");
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":"{content}"}}],"max_tokens":{tokens},"temperature":0}}"#
    );
    let url = format!("http://{ADDRESS}/v1/lm/chat/completions");
    let args = [
        "-sS",
        "--fail-with-body",
        "-H",
        "Content-Type: application/json",
        "-d",
        &body,
        "-w",
        "\n%{time_total}",
        &url,
    ];
    let out = Command::new("curl").args(args).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "{text}{}", String::from_utf8_lossy(&out.stderr));
    let (answer, seconds) = text.rsplit_once('\n').unwrap();
    let count = |name| number(answer, name) as usize;
    Answer {
        seconds: seconds.parse().unwrap(),
        prompt: count("prompt_tokens"),
        written: count("completion_tokens"),
    }
}

/// Poems, cut so that the whole prompt has the wanted number of tokens, or one or two more.
fn prompt(tokens: usize) -> String {
    let poems = std::fs::read_to_string("data/train.txt").unwrap();
    let text = |chars: usize| {
        let some: String = poems.chars().filter(|c| !"\"\\".contains(*c)).take(chars).collect();
        format!("{some}\n\n请逐首详细解释上面这些诗，写得越长越好。")
    };
    let (mut short, mut long) = (1, 4 * tokens);
    while short < long {
        let middle = (short + long) / 2;
        if ask(&text(middle), 1).prompt < tokens { short = middle + 1 } else { long = middle }
    }
    text(short)
}

/// One line of JSON for each length, and whether any measurement was disturbed.
fn lengths(quiet: &Quiet) -> (Vec<String>, bool) {
    let mut disturbed = false;
    let row = |tokens| {
        let prompt = prompt(tokens);
        let (mut each, note) = quiet.moment(
            || true,
            || {
                let once = |_| {
                    let (first, whole) = (ask(&prompt, 1), ask(&prompt, 1 + LENGTH_WRITTEN));
                    assert_eq!(whole.written, 1 + LENGTH_WRITTEN, "it stopped early");
                    let writing = (whole.seconds - first.seconds) / LENGTH_WRITTEN as f64;
                    [writing * 1e3, first.seconds * 1e3, first.prompt as f64]
                };
                (0..=LENGTH_ROUNDS).map(once).skip(1).collect::<Vec<_>>()
            },
            |_| true,
        );
        disturbed |= note.disturbed;
        each.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let [median, reading, there] = each[LENGTH_ROUNDS / 2];
        let [best, ..] = each[0];
        println!(
            "{there} tokens there: {median:.2} ms a token, best {best:.2}; reading them {reading:.1} ms"
        );
        format!(
            "{{\"prompt_tokens\":{there},\"median_ms_per_token\":{median:.3},\"best_ms_per_token\":{best:.3},\"disturbed\":{}}}",
            note.disturbed
        )
    };
    (LENGTHS.map(row).to_vec(), disturbed)
}

fn main() {
    let model = std::env::args().nth(1).expect("the directory of the model");
    let count = std::fs::read_to_string("film/count.json").unwrap();
    assert!(count.contains("\"provisional\":false"), "film/count.json was made with provisional limits");
    let envelope = count.split("DeepSeek-R1-Distill-Qwen-1.5B").nth(1).expect("count this model first");
    let envelope = envelope.split("\"next_character\":").nth(1).unwrap();
    let ceiling = number(envelope, "merged_per_second");

    let free: f64 = shell("memory_pressure | tail -1 | grep -o '[0-9]*'").parse().unwrap();
    assert!(free > 30.0, "only {free} % of the memory is free");
    let data = std::env::temp_dir().join("limits_check");
    let words = [
        "serve",
        "--bind",
        ADDRESS,
        "--lm-model",
        &model,
        "--lm-quant",
        "bf16",
        "--data-dir",
        data.to_str().unwrap(),
    ];
    let log = std::fs::File::create(std::env::temp_dir().join("limits_check.log")).unwrap();
    let child = Command::new("tensa").args(words).stdout(Stdio::null()).stderr(log).spawn().unwrap();
    let pid = child.id();
    let _server = Server(child);
    println!("tensa {} (pid {pid})", words.join(" "));
    let clock = Instant::now();
    while shell(&format!("curl -s -o /dev/null -w '%{{http_code}}' http://{ADDRESS}/v1/lm/models")) != "200" {
        assert!(clock.elapsed() < Duration::from_secs(120), "the server did not start");
        std::thread::sleep(Duration::from_millis(500));
    }

    let quiet = Quiet::new(PATIENCE[0], PATIENCE[1], &[pid]);
    let gpu = || idle::seconds_of(pid);
    let (lengths, lengths_disturbed) = lengths(&quiet);
    let prompt = prompt(PROMPT);
    let (mut rows, mut speeds, mut readings, mut disturbed) = (vec![], vec![], vec![], lengths_disturbed);
    for round in 0..WARM_UP + ROUNDS {
        let ((first, whole, gpu_reading, gpu_writing), note) = quiet.moment(
            || true,
            || {
                // Read the prompt and write one token; then the same again and WRITTEN more.
                let start = gpu();
                let first = ask(&prompt, 1);
                let between = gpu();
                let whole = ask(&prompt, 1 + WRITTEN);
                let end = gpu();
                (first, whole, between - start, end - between)
            },
            |_| true,
        );
        assert!(first.written == 1 && whole.written == 1 + WRITTEN, "it stopped early");
        assert_eq!(first.prompt, whole.prompt);
        let per_token = (whole.seconds - first.seconds) / WRITTEN as f64;
        let gpu_per_token = (gpu_writing - gpu_reading) / WRITTEN as f64;
        println!(
            "{} tokens read in {:.1} ms (GPU {:.1}), then {:.3} ms a token (GPU {:.3}): {:.1} tokens a second",
            first.prompt,
            first.seconds * 1e3,
            gpu_reading * 1e3,
            per_token * 1e3,
            gpu_per_token * 1e3,
            1.0 / per_token
        );
        if round < WARM_UP {
            continue;
        }
        let Note { others: [before, during, after], attempts, disturbed: this, .. } = note;
        disturbed |= this;
        speeds.push(1.0 / per_token);
        readings.push(first.seconds * 1e3);
        rows.push(format!(
            "[{},{:.3},{:.3},{:.3},{:.4},{:.4},{:.2},{before:.2},{during:.2},{after:.2},{attempts}]",
            first.prompt,
            first.seconds * 1e3,
            whole.seconds * 1e3,
            gpu_reading * 1e3,
            per_token * 1e3,
            gpu_per_token * 1e3,
            1.0 / per_token
        ));
    }
    speeds.sort_by(f64::total_cmp);
    readings.sort_by(f64::total_cmp);
    let (median, best) = (speeds[ROUNDS / 2], speeds[ROUNDS - 1]);
    println!("median {median:.1}, best {best:.1} tokens a second; the ceiling is {ceiling:.1}");
    let json = format!(
        "{{\"date\":{:?},\"tensa\":{:?},\"model\":\"DeepSeek-R1-Distill-Qwen-1.5B\",\"numbers\":\"BF16\",\"streams\":1,\n\
         \"server_command\":{:?},\n\
         \"request\":\"curl -H 'Content-Type: application/json' -d '{{messages:[user: poems + a question], max_tokens: 1 or {}, temperature: 0}}' http://{ADDRESS}/v1/lm/chat/completions\",\n\
         \"already_there_when_writing\":[{PROMPT},{}],\"provisional\":{disturbed},\n\
         \"ceiling_tokens_per_second\":{ceiling},\"ceiling_from\":\"film/count.json, next_character, merged_per_second\",\n\
         \"median_tokens_per_second\":{median:.2},\"best_tokens_per_second\":{best:.2},\"median_share_of_ceiling\":{:.4},\"best_share_of_ceiling\":{:.4},\n\
         \"median_ms_to_read_the_prompt_and_write_one\":{:.2},\"best_ms_to_read_the_prompt_and_write_one\":{:.2},\n\
         \"when_more_is_there_already\":[\n{}\n],\n\
         \"rounds_columns\":[\"prompt_tokens\",\"ms_for_1_token\",\"ms_for_{}_tokens\",\"gpu_ms_for_1_token\",\"ms_per_token\",\"gpu_ms_per_token\",\"tokens_per_second\",\"others_before\",\"others_during\",\"others_after\",\"attempts\"],\n\
         \"rounds\":[\n{}\n]}}\n",
        shell("date '+%Y-%m-%d %H:%M'"),
        shell("tensa --version"),
        // the folders are this machine's own business
        format!("tensa {}", words.join(" "))
            .replace(&model, "MODEL_FOLDER")
            .replace(data.to_str().unwrap(), "DATA_FOLDER"),
        1 + WRITTEN,
        PROMPT + WRITTEN,
        median / ceiling,
        best / ceiling,
        readings[ROUNDS / 2],
        readings[0],
        lengths.join(",\n"),
        1 + WRITTEN,
        rows.join(",\n")
    );
    std::fs::write("film/limits_check.json", json).unwrap();
}
