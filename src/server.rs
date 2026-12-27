//! The engine for the outside world: a small HTTP server that speaks the language chat programs already know,
//! `POST /v1/chat/completions`, whole or token by token. It listens on this machine only.
//!
//! The GPU belongs to one thread. It does nothing but passes: let in whoever has come, compute, tell the news. Every
//! connection has a thread of its own that reads the question, waits for tokens and writes them out. The two sides
//! talk through channels. When a client goes away, its thread ends; the engine sees that nobody listens any more, and
//! the next pass has a free place.

use crate::chat::{Turn, page};
use crate::crowd::{Engine, block_bytes};
use crate::gpu::Gpu;
use crate::json::Json;
use crate::model::Model;
use crate::serve::{End, News, Request, Settings};
use crate::words::Words;
use std::collections::HashMap;
use std::error::Error;
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Weak};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The longest answer, if the client does not say.
const ROOM: usize = 1024;
/// A question may not be longer than this, in bytes, nor lists in it be nested deeper.
const LONGEST: usize = 1 << 20;
const DEEPEST: i32 = 64;
/// So many clients at a time, those who wait included.
const CLIENTS: usize = 256;
/// How often a thread looks whether its client is still there.
const LOOK: Duration = Duration::from_millis(200);

type Reply = Result<News, String>;
/// A question on its way to the engine: where the answer goes, and a sign that somebody still listens.
type Ask = (Request, Sender<Reply>, Weak<()>);

/// What a new engine is told, with a cache of so many bytes at most.
pub fn settings(words: &Words) -> Settings {
    let ends = ["<|im_end|>", "<|endoftext|>"].map(|mark| words.mark(mark)).to_vec();
    Settings { people: 32, rows: 256, guesses: 4, keep: true, together: false, ends }
}

/// Answer everybody who connects, for ever.
pub fn serve(gpu: &Gpu, words: &Words, model: &Model, listener: TcpListener, cache: usize) -> io::Result<()> {
    let engine = Engine::new(gpu, model, settings(words), cache / block_bytes(&model.config));
    let (door, asks) = channel::<Ask>();
    let clients = Arc::new(());
    thread::scope(|scope| {
        scope.spawn(move || {
            for stream in listener.incoming().flatten() {
                let (door, client) = (door.clone(), clients.clone());
                scope.spawn(move || {
                    let full = Arc::strong_count(&client) > CLIENTS + 1;
                    // Whatever goes wrong here is between this client and us.
                    drop(if full {
                        refuse(&stream, 503, "too many clients")
                    } else {
                        answer(&stream, words, &door)
                    });
                });
            }
        });
        run(engine, &asks);
    });
    Ok(())
}

/// The thread that owns the GPU.
fn run(mut engine: Engine, asks: &Receiver<Ask>) {
    let mut listeners = HashMap::<u64, (Sender<Reply>, Weak<()>)>::new();
    loop {
        // With nobody there, sleep until somebody comes.
        let first = if engine.scheduler.is_empty() { asks.recv().ok() } else { None };
        for (request, reply, alive) in first.into_iter().chain(asks.try_iter()) {
            match engine.scheduler.join(request) {
                Ok(id) => drop(listeners.insert(id, (reply, alive))),
                Err(why) => drop(reply.send(Err(why))),
            }
        }
        listeners.retain(|&id, (_, alive)| {
            let stays = alive.strong_count() > 0;
            if !stays {
                engine.scheduler.leave(id);
            }
            stays
        });
        for news in engine.step() {
            let (id, done) = (news.id, news.end.is_some());
            if let Some((reply, _)) = listeners.get(&id) {
                drop(reply.send(Ok(news)));
            }
            if done {
                listeners.remove(&id);
            }
        }
    }
}

// ---------- one client ----------

fn refuse(mut stream: &TcpStream, status: u16, why: &str) -> io::Result<()> {
    let body = format!("{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}", quoted(why));
    stream.write_all(head(status, "application/json", Some(body.len())).as_bytes())?;
    stream.write_all(body.as_bytes())
}

fn head(status: u16, kind: &str, length: Option<usize>) -> String {
    let name = match status {
        200 => "OK",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Bad Request",
    };
    let length = length.map(|length| format!("Content-Length: {length}\r\n")).unwrap_or_default();
    format!("HTTP/1.1 {status} {name}\r\nContent-Type: {kind}\r\n{length}Connection: close\r\n\r\n")
}

/// The first line of a request and its body. A web page in a browser may send plain text anywhere without asking;
/// JSON it may not. So insisting on JSON keeps strange pages out.
fn read(stream: &TcpStream) -> Result<(String, String), String> {
    stream.set_read_timeout(Some(Duration::from_secs(10))).map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(stream).take(LONGEST as u64);
    let mut line = || {
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        Ok::<String, String>(line.trim_end().to_string())
    };
    let first = line()?;
    let (mut length, mut json) = (0, false);
    loop {
        let line = line()?.to_ascii_lowercase();
        let Some((name, value)) = line.split_once(':') else { break };
        match name {
            "content-length" => length = value.trim().parse().map_err(|_| "bad content-length")?,
            "content-type" => json = value.trim().starts_with("application/json"),
            _ => {}
        }
    }
    if length > LONGEST || length > 0 && !json {
        return Err(format!("the body must be application/json, and at most {LONGEST} bytes"));
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    Ok((first, String::from_utf8(body).map_err(|_| "the body is not UTF-8")?))
}

fn answer(mut stream: &TcpStream, words: &Words, door: &Sender<Ask>) -> io::Result<()> {
    let (first, body) = match read(stream) {
        Ok(request) => request,
        Err(why) => return refuse(stream, 400, &why),
    };
    let path = first.split(' ').take(2).collect::<Vec<_>>().join(" ");
    if path == "GET /v1/models" {
        let body = r#"{"object":"list","data":[{"id":"nano-tensa","object":"model"}]}"#;
        stream.write_all(head(200, "application/json", Some(body.len())).as_bytes())?;
        return stream.write_all(body.as_bytes());
    }
    if path != "POST /v1/chat/completions" {
        return refuse(stream, 404, "there is only POST /v1/chat/completions, and GET /v1/models");
    }
    let (request, streaming) = match understand(&body, words) {
        Ok(understood) => understood,
        Err(why) => return refuse(stream, 400, &why),
    };
    let asked = request.text.len();
    let (reply, news) = channel();
    let alive = Arc::new(());
    if door.send((request, reply, Arc::downgrade(&alive))).is_err() {
        return Ok(());
    }

    // Some characters are spread over two tokens: hold back what is not whole yet.
    let (mut waiting, mut all) = (vec![], String::new());
    let (mut said, mut started) = (0, false);
    loop {
        let news = match news.recv_timeout(LOOK) {
            Ok(Ok(news)) => news,
            Ok(Err(why)) => return refuse(stream, 400, &why),
            Err(RecvTimeoutError::Timeout) if gone(stream) => return Ok(()),
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        };
        said += news.tokens.len();
        waiting.extend(words.decode(&news.tokens));
        let whole = match str::from_utf8(&waiting) {
            Err(e) if e.error_len().is_none() && news.end.is_none() => e.valid_up_to(),
            _ => waiting.len(),
        };
        let text = String::from_utf8_lossy(&waiting.drain(..whole).collect::<Vec<u8>>()).into_owned();
        let finish = match news.end {
            Some(End::Said) => "\"stop\"",
            Some(End::Full) => "\"length\"",
            None => "null",
        };
        let usage = format!(
            "{{\"prompt_tokens\":{asked},\"completion_tokens\":{said},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
            asked + said,
            news.known
        );
        if streaming {
            if !started {
                stream.write_all(head(200, "text/event-stream", None).as_bytes())?;
                started = true;
            }
            let delta = format!("\"delta\":{{\"role\":\"assistant\",\"content\":{}}}", quoted(&text));
            write!(
                stream,
                "data: {}\n\n",
                completion(news.id, "chat.completion.chunk", &delta, finish, "null")
            )?;
            if news.end.is_some() {
                return stream.write_all(b"data: [DONE]\n\n");
            }
        } else if gone(stream) {
            return Ok(());
        } else {
            all += &text;
            if news.end.is_some() {
                let message = format!("\"message\":{{\"role\":\"assistant\",\"content\":{}}}", quoted(&all));
                let body = completion(news.id, "chat.completion", &message, finish, &usage);
                stream.write_all(head(200, "application/json", Some(body.len())).as_bytes())?;
                return stream.write_all(body.as_bytes());
            }
        }
    }
}

/// Has the client hung up? It sends nothing more after its question, so there is nothing to read but the end.
fn gone(stream: &TcpStream) -> bool {
    let mut byte = [0];
    let looked = stream.set_nonblocking(true).and_then(|()| stream.peek(&mut byte));
    let back = stream.set_nonblocking(false);
    back.is_err()
        || !matches!(looked, Ok(1..)) && !matches!(looked, Err(e) if e.kind() == ErrorKind::WouldBlock)
}

/// The JSON of a question, as a text for the model. What this engine cannot do, it says; it does not look away.
fn understand(body: &str, words: &Words) -> Result<(Request, bool), String> {
    // The reader of json.rs calls itself for a list in a list. A stranger must not send it down without end.
    let mut depth = 0;
    let deepest = body.bytes().map(|byte| {
        depth += i32::from(b"[{".contains(&byte)) - i32::from(b"]}".contains(&byte));
        depth
    });
    if deepest.max() > Some(DEEPEST) {
        return Err("too many brackets".into());
    }
    let json = Json::parse(body)?;
    for name in ["tools", "stop", "top_p", "logprobs", "response_format"] {
        if json[name] != Json::Null {
            return Err(format!("this engine does not know \"{name}\""));
        }
    }
    let number = |name: &str, usual: f64, least: f64, most: f64| match &json[name] {
        Json::Null => Ok(usual),
        Json::Number(n) if (least..=most).contains(n) => Ok(*n),
        _ => Err(format!("\"{name}\" must be a number from {least} to {most}")),
    };
    number("n", 1.0, 1.0, 1.0)?;
    let mut turns: Vec<Turn> = vec![];
    for message in json["messages"].list() {
        let who = message["role"].text();
        let who = ["system", "user", "assistant"].into_iter().find(|known| who == Some(known));
        let content = &message["content"];
        let parts: Vec<&str> = content.list().iter().filter_map(|part| part["text"].text()).collect();
        let text = content.text().map_or(parts.concat(), str::to_string);
        turns.push((who.ok_or("\"role\" must be system, user or assistant")?, text));
    }
    if turns.is_empty() {
        return Err("\"messages\" is empty".into());
    }
    let most = LONGEST as f64;
    let room = number("max_completion_tokens", number("max_tokens", ROOM as f64, 1.0, most)?, 1.0, most)?;
    let temperature = number("temperature", 0.7, 0.0, 2.0)? as f32;
    // Another answer every time, unless the client names a seed.
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.subsec_nanos());
    let seed = number("seed", now as f64, 0.0, u32::MAX as f64)? as u64;
    let text = page(words, &turns, json["think"] == Json::Bool(true));
    Ok((Request { text, room: room as usize, temperature, seed }, json["stream"] == Json::Bool(true)))
}

fn completion(id: u64, kind: &str, choice: &str, finish: &str, usage: &str) -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.as_secs());
    format!(
        "{{\"id\":\"chatcmpl-{id}\",\"object\":\"{kind}\",\"created\":{now},\"model\":\"nano-tensa\",\"choices\":[{{\"index\":0,{choice},\"finish_reason\":{finish}}}],\"usage\":{usage}}}"
    )
}

/// A text as JSON writes it.
fn quoted(text: &str) -> String {
    let mut out = String::from('"');
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            '\n' => out += "\\n",
            c if c < ' ' => out += &format!("\\u{:04x}", c as u32),
            c => out.push(c),
        }
    }
    out + "\""
}

/// The command line: `serve <folder> [port] [GB for the cache]`.
pub fn start(gpu: &Gpu, folder: &str, port: u16, gigabytes: f64) -> Result<(), Box<dyn Error>> {
    let words = Words::open(&format!("{folder}/tokenizer.json"))?;
    let model = Model::open(gpu, folder)?;
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    println!(
        "{}: http://{}/v1/chat/completions,缓存 {gigabytes} GB。Ctrl-C 结束。",
        gpu.name(),
        listener.local_addr()?
    );
    Ok(serve(gpu, &words, &model, listener, (gigabytes * 1e9) as usize)?)
}
