//! The server from outside: real connections to a small model with random weights. No download.

use nano_tensa::chat::page;
use nano_tensa::crowd::block_bytes;
use nano_tensa::data::Rng;
use nano_tensa::gpu::Gpu;
use nano_tensa::json::Json;
use nano_tensa::model::{Config, Habits, Model, Parts};
use nano_tensa::server::serve;
use nano_tensa::words::Words;
use nano_tensa::write::{pick, write};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

const CONFIG: Config = Config {
    vocab: 270,
    context: 4096,
    dim: 64,
    heads: 4,
    layers: 2,
    parts: Parts::Open { key_heads: 2, head_width: 16, wide: 96, slowest: 1e4, habits: Habits::QWEN3 },
};

fn words() -> Words {
    Words::open(concat!(env!("CARGO_MANIFEST_DIR"), "/lessons/05/tiny_tokenizer.json")).unwrap()
}

/// A server on a port that is free, with room for so many blocks. It runs until the tests are over.
fn start(blocks: usize) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        let gpu = Gpu::new();
        let model = Model::new(&gpu, CONFIG, 1);
        serve(&gpu, &words(), &model, listener, blocks * block_bytes(&CONFIG)).unwrap();
    });
    port
}

fn send(port: u16, head: &str, body: &str) -> TcpStream {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(stream, "{head} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n", body.len()).unwrap();
    write!(stream, "Content-Type: application/json\r\n\r\n{body}").unwrap();
    stream
}

/// Status and body.
fn ask(port: u16, head: &str, body: &str) -> (u16, String) {
    let mut all = String::new();
    send(port, head, body).read_to_string(&mut all).unwrap();
    let (head, body) = all.split_once("\r\n\r\n").unwrap();
    (head[9..12].parse().unwrap(), body.to_string())
}

const CHAT: &str = "POST /v1/chat/completions";

fn question(i: usize, more: &str) -> String {
    let text = "why? ".repeat(1 + i * 7);
    format!(r#"{{"messages":[{{"role":"user","content":"{text}"}}],"temperature":0,"max_tokens":40{more}}}"#)
}

/// Everybody asks at the same time, half of them token by token. The text is what the plain loop writes for one.
#[test]
fn many_clients_at_once() {
    let port = start(64);
    let clients: Vec<_> = (0..12)
        .map(|i| {
            thread::spawn(move || {
                let streaming = i % 2 == 1;
                let (status, body) =
                    ask(port, CHAT, &question(i, if streaming { r#","stream":true"# } else { "" }));
                assert_eq!(status, 200, "{body}");
                if !streaming {
                    let json = Json::parse(&body).unwrap();
                    let choice = &json["choices"].list()[0];
                    assert!(json["usage"]["completion_tokens"].number() <= Some(40.0));
                    return choice["message"]["content"].text().unwrap().to_string();
                }
                assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
                let lines = body.lines().filter_map(|line| line.strip_prefix("data: {"));
                let chunks: Vec<Json> =
                    lines.map(|line| Json::parse(&format!("{{{line}")).unwrap()).collect();
                assert!(chunks.last().unwrap()["choices"].list()[0]["finish_reason"].text().is_some());
                chunks
                    .iter()
                    .map(|chunk| chunk["choices"].list()[0]["delta"]["content"].text().unwrap())
                    .collect()
            })
        })
        .collect();
    let answers: Vec<String> = clients.into_iter().map(|client| client.join().unwrap()).collect();

    let (gpu, words) = (Gpu::new(), words());
    let model = Model::new(&gpu, CONFIG, 1);
    for (i, answer) in answers.iter().enumerate() {
        let text = page(&words, &[("user", "why? ".repeat(1 + i * 7))], false);
        let alone = write(&gpu, &model, &text, 40, |scores| {
            let next = pick(scores, 0.0, &mut Rng(0));
            (![265, 267].contains(&next)).then_some(next)
        });
        assert_eq!(*answer, String::from_utf8_lossy(&words.decode(&alone)), "client {i}");
    }
}

/// The question fills more than half of the cache, so two of them never fit together. Whoever hangs up makes room for
/// the next one long before the answer would have come to its end.
#[test]
fn who_hangs_up_frees_the_place() {
    let port = start(48);
    let long = |more: &str| question(60, more).replace(":40", ":900");
    let clock = Instant::now();
    let (_, body) = ask(port, CHAT, &long(""));
    let whole = clock.elapsed();
    let usage = &Json::parse(&body).unwrap()["usage"];
    assert_eq!(usage["completion_tokens"].number(), Some(900.0));
    assert!(usage["prompt_tokens"].number() > Some(24.0 * 64.0));

    for streaming in [true, false] {
        let mut stream = send(port, CHAT, &long(if streaming { r#","stream":true"# } else { "" }));
        if streaming {
            stream.read_exact(&mut [0; 200]).unwrap(); // it has begun
        } else {
            thread::sleep(whole / 10);
        }
        let clock = Instant::now();
        drop(stream);
        // Other words, or the two would share the beginning, and both would fit.
        let (status, _) = ask(port, CHAT, &question(61, "").replace("why", "how").replace(":40", ":1"));
        assert_eq!(status, 200);
        assert!(clock.elapsed() < whole / 2, "{:?} of {whole:?}: the place was not free", clock.elapsed());
    }
}

#[test]
fn what_it_cannot_do_it_says() {
    let port = start(4);
    let refused = |body: &str, why: &str| {
        let (status, answer) = ask(port, CHAT, body);
        let json = Json::parse(&answer).unwrap();
        let message = json["error"]["message"].text().unwrap();
        assert!(status == 400 && message.contains(why), "{body}: {status} {message}");
    };
    refused("{", "JSON");
    refused(r#"{"messages":[]}"#, "empty");
    refused(r#"{"messages":[{"role":"judge","content":"x"}]}"#, "role");
    refused(r#"{"messages":[{"role":"user","content":"x"}],"tools":[1]}"#, "tools");
    refused(r#"{"messages":[{"role":"user","content":"x"}],"temperature":9}"#, "temperature");
    refused(&question(1, "").replace(":40", ":4000"), "there is room for 256");
    refused(&"[".repeat(100_000), "brackets");
    assert_eq!(ask(port, "GET /nothing", "").0, 404);
    assert_eq!(ask(port, "GET /v1/models", "").0, 200);
    // Text in parts, as some clients send it.
    let parts = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"}]}],"max_tokens":3}"#;
    assert_eq!(ask(port, CHAT, parts).0, 200);
}
