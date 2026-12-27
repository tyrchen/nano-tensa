//! How a program guesses better and better. How long does this engine take to write n characters? Guess a
//! line y = w x + b, look at the error, and nudge w and b until it fits; then do the same with
//! matrix products and the tape. Run: cargo run --release --example line
//! It reads the measured points in film/line_points.json and writes film/line.json. To measure
//! again (needs a trained model and an idle GPU), add: -- measure

use nano_tensa::data::{END, Rng};
use nano_tensa::gpu::Gpu;
use nano_tensa::model::Model;
use nano_tensa::tape::{Tape, Var};
use nano_tensa::train::TEMPERATURE;
use nano_tensa::write::sample;
use std::fs;
use std::process::Command;
use std::time::{Duration, Instant};

const POINTS: &str = "film/line_points.json";
const LENGTHS: [usize; 8] = [4, 8, 16, 24, 32, 40, 48, 60];
const ROUNDS: usize = 5;
/// The line is learned with x = characters / 60, so that x, like the 1 beside b, is at most 1.
const LONGEST: f64 = 60.0;
const STEPS: usize = 150;
const RATE: f64 = 0.5;

type Points = Vec<(f64, f64)>;
type Matrix = Vec<Vec<f64>>;

fn main() -> std::io::Result<()> {
    if std::env::args().any(|word| word == "measure") {
        return measure();
    }
    let gpu = Gpu::as_filmed();
    let parts = [line(&gpu), backward_by_hand(&gpu), curve(&gpu)];
    fs::write("film/line.json", format!("{{{}}}\n", parts.join(",\n")))
}

// ---------- measuring ----------

/// From nothing to n characters: compile the kernels, load the model, write with the cache.
/// Returns the milliseconds of the whole and of the part before the first character.
fn time_writing(count: usize) -> [f64; 2] {
    let clock = Instant::now();
    let ms = || clock.elapsed().as_secs_f64() * 1000.0;
    let gpu = Gpu::as_filmed();
    let model = Model::load(&gpu, "out/model.bin").expect("train first");
    let ready = ms();
    let (mut cache, mut rng, mut next) = (vec![None; model.config.layers], Rng(1), END);
    for _ in 0..count {
        // Unlike write_poem, do not stop when a poem ends: the end mark counts as a character.
        let mut tape = Tape::new(&gpu);
        let scores = model.forward(&mut tape, &gpu.ids(&[next]), 1, Some(&mut cache));
        next = sample(&gpu.read(&tape.value(scores)), TEMPERATURE, &mut rng);
    }
    [ms(), ready]
}

fn measure() -> std::io::Result<()> {
    let (mut busy, mut rows) = (vec![gpu_busy()], vec![]);
    for _ in 0..ROUNDS {
        time_writing(60); // the first run after a rest is slow: not counted
        for count in LENGTHS {
            let [whole, ready] = time_writing(count);
            println!("{count:>3} characters {whole:>8.2} ms, of which start-up {ready:.2}");
            rows.push(format!("[{count},{whole:.3},{ready:.3}]"));
        }
        busy.push(gpu_busy());
    }
    let provisional = busy.iter().any(|&percent| percent > 20);
    let (machine, date) = (Gpu::as_filmed().name(), shell("date '+%Y-%m-%d %H:%M'"));
    let head = format!(
        "\"machine\":{machine:?},\"date\":{date:?},\"provisional\":{provisional},\n\
         \"gpu_busy_percent_between_rounds\":{busy:?}"
    );
    println!("{head}");
    let rows = rows.join(",\n");
    fs::write(POINTS, format!("{{{head},\n\"characters_ms_startup_ms\":[\n{rows}\n]}}\n"))
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

/// How busy the GPU is with other people's work, in percent, while we do nothing. The first
/// answer of the meter may still contain our own work, so it is thrown away.
fn gpu_busy() -> u32 {
    let meter = "ioreg -r -c IOAccelerator -d 1 | grep -o '\"Device Utilization %\"=[0-9]*' | cut -d= -f2";
    let look = |seconds| {
        std::thread::sleep(Duration::from_secs(seconds));
        shell(meter).parse().unwrap()
    };
    look(2);
    look(1)
}

/// The rows of the points file: characters, milliseconds, milliseconds of start-up.
fn load_points() -> Matrix {
    let text = fs::read_to_string(POINTS).expect("run with -- measure first");
    let numbers = |line: &str| {
        let inside = line.trim_end_matches(',').strip_prefix('[')?.strip_suffix(']')?;
        inside.split(',').map(|n| n.parse().ok()).collect::<Option<Vec<f64>>>()
    };
    text.lines().filter_map(numbers).collect()
}

// ---------- the line, by hand ----------

/// How wrong is the line, and which way should w and b go?
/// Returns the loss (the mean of the squared errors), its slope along w, and along b.
fn look(points: &Points, w: f64, b: f64) -> [f64; 3] {
    let (mut loss, mut dw, mut db) = (0.0, 0.0, 0.0);
    for (x, y) in points {
        let error = w * x + b - y;
        loss += error * error;
        dw += 2.0 * error * x;
        db += 2.0 * error;
    }
    [loss, dw, db].map(|sum| sum / points.len() as f64)
}

/// Guess, look at the error, nudge against the slope. One row a step: w, b, loss, dw, db.
fn learn(points: &Points, rate: f64, steps: usize) -> Matrix {
    let (mut w, mut b) = (0.0, 0.0);
    let mut rows = vec![];
    for _ in 0..=steps {
        let [loss, dw, db] = look(points, w, b);
        rows.push(vec![w, b, loss, dw, db]);
        w -= rate * dw;
        b -= rate * db;
    }
    rows
}

/// The best line, straight from the textbook formula: the answer to check against.
fn best_line(points: &Points) -> [f64; 2] {
    let mean = |f: &dyn Fn(&(f64, f64)) -> f64| points.iter().map(f).sum::<f64>() / points.len() as f64;
    let (x, y) = (mean(&|p| p.0), mean(&|p| p.1));
    let w = mean(&|p| (p.0 - x) * (p.1 - y)) / mean(&|p| (p.0 - x).powi(2));
    [w, y - w * x]
}

fn line(gpu: &Gpu) -> String {
    let measured = load_points();
    let provisional = fs::read_to_string(POINTS).unwrap().contains("\"provisional\":true");
    if provisional {
        println!("PROVISIONAL: the GPU was busy with other work when these points were measured");
    }
    // One point per length: the median of its rounds.
    let median = |count: usize| {
        let mut runs: Vec<f64> = measured.iter().filter(|r| r[0] == count as f64).map(|r| r[1]).collect();
        runs.sort_by(f64::total_cmp);
        runs[runs.len() / 2]
    };
    let raw: Points = LENGTHS.iter().map(|&count| (count as f64, median(count))).collect();
    let points: Points = raw.iter().map(|&(x, y)| (x / LONGEST, y)).collect();

    let path = learn(&points, RATE, STEPS);
    let (w, b) = (path[STEPS][0], path[STEPS][1]);
    let best = best_line(&points);
    println!("learned: {:.4} ms a character, {b:.4} ms to start", w / LONGEST);
    println!("formula: {:.4} ms a character, {:.4} ms to start", best[0] / LONGEST, best[1]);
    // How straight are the points? 1 means the line explains all of the difference in y.
    let mean = raw.iter().map(|p| p.1).sum::<f64>() / raw.len() as f64;
    let spread = raw.iter().map(|p| (p.1 - mean).powi(2)).sum::<f64>() / raw.len() as f64;
    let straight = 1.0 - path[STEPS][2] / spread;
    println!("the line explains {:.2} % of the spread", straight * 100.0);

    let slow = learn(&points, 0.005, STEPS);
    let wild = learn(&points, 1.0, 20);
    let unscaled = learn(&raw, 5e-4, STEPS);
    println!("rate 0.005 stops at loss {:.2}, rate 1 at {:.2e}", slow[STEPS][2], wild[20][2]);
    println!("x not scaled: {:.4} ms a character, {:.4} ms to start", unscaled[STEPS][0], unscaled[STEPS][1]);

    // The bowl: the loss of 41 x 41 lines, centred on the answer and wide enough for the path.
    let reach = |i: usize| path.iter().map(|row| (row[i] - path[STEPS][i]).abs()).fold(0.0, f64::max) * 1.2;
    let ruler = |i: usize| -> Vec<f64> {
        (0..41).map(|k| path[STEPS][i] + reach(i) * (k as f64 / 20.0 - 1.0)).collect()
    };
    let (ws, bs) = (ruler(0), ruler(1));
    let bowl: Matrix = bs.iter().map(|&b| ws.iter().map(|&w| look(&points, w, b)[0]).collect()).collect();

    // Is the slope right? Move w a little and watch the loss.
    let [loss, dw, _] = look(&points, 0.0, 0.0);
    let nudges: Matrix = [10.0, 1.0, 0.1, 0.01]
        .iter()
        .map(|&nudge| {
            let moved = look(&points, nudge, 0.0)[0];
            vec![nudge, loss, moved, (moved - loss) / nudge]
        })
        .collect();
    println!("slope along w at the first guess: formula {dw:.4}, nudging {:.4}", nudges[3][3]);

    let tape = learn_with_tape(gpu, &points);
    let apart = |i: usize| path.iter().zip(&tape).map(|(p, t)| (p[i] - t[i]).abs()).fold(0.0, f64::max);
    println!("by hand and by tape, w is never more than {:.1e} apart, b {:.1e}", apart(0), apart(1));

    format!(
        "\"provisional_points\":{provisional},\n\"all_runs\":{},\n\"points\":{},\n\
         \"x_divided_by\":{LONGEST},\n\"best_line\":{},\n\"r_squared\":{straight:.6},\n\
         \"rate\":{RATE},\n\"steps_w_b_loss_dw_db\":{},\n\
         \"too_small\":{{\"rate\":0.005,\"steps\":{}}},\n\"too_large\":{{\"rate\":1.0,\"steps\":{}}},\n\
         \"x_not_scaled\":{{\"rate\":0.0005,\"steps\":{}}},\n\
         \"bowl\":{{\"w\":{},\"b\":{},\"loss_one_row_per_b\":{}}},\n\
         \"nudge_w\":{{\"at\":[0,0],\"formula\":{},\"nudge_loss_newloss_slope\":{}}},\n\
         \"tape_steps_w_b\":{}",
        json(&measured),
        json(&raw.iter().map(|p| vec![p.0, p.1]).collect()),
        list(&best),
        json(&path),
        json(&slow),
        json(&wild),
        json(&unscaled),
        list(&ws),
        list(&bs),
        json(&bowl),
        list(&[dw]),
        json(&nudges),
        json(&tape)
    )
}

// ---------- the way back through a matrix product ----------

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    let cell = |row: &Vec<f64>, j: usize| row.iter().zip(b).map(|(x, line)| x * line[j]).sum();
    a.iter().map(|row| (0..b[0].len()).map(|j| cell(row, j)).collect()).collect()
}

fn flip(m: &Matrix) -> Matrix {
    (0..m[0].len()).map(|j| m.iter().map(|row| row[j]).collect()).collect()
}

/// Add 1 to one entry of m at a time. Which cells of C move, and by how much? Each move times
/// that cell's dC, added up, is the gradient of the entry. C is a sum of products, so a nudge
/// of 1 gives the exact slope.
fn nudge_each(m: &Matrix, dc: &Matrix, c_from: impl Fn(&Matrix) -> Matrix) -> (Matrix, String) {
    let (before, mut gradient, mut notes) = (c_from(m), m.clone(), vec![]);
    for i in 0..m.len() {
        for j in 0..m[0].len() {
            let mut nudged = m.clone();
            nudged[i][j] += 1.0;
            let after = c_from(&nudged);
            let (mut sum, mut touched) = (0.0, vec![]);
            for (r, row) in dc.iter().enumerate() {
                for (c, slope) in row.iter().enumerate() {
                    let moved = after[r][c] - before[r][c];
                    if moved != 0.0 {
                        sum += moved * slope;
                        touched.push(format!("{{\"cell\":[{r},{c}],\"moves\":{moved},\"dC\":{slope}}}"));
                    }
                }
            }
            gradient[i][j] = sum;
            notes.push(format!("{{\"entry\":[{i},{j}],\"touches\":[{}],\"sum\":{sum}}}", touched.join(",")));
        }
    }
    (gradient, notes.join(",\n"))
}

fn backward_by_hand(gpu: &Gpu) -> String {
    let a = vec![vec![1.0, 2.0, 0.0], vec![3.0, 1.0, 2.0]];
    let b = vec![vec![3.0, 1.0], vec![0.0, 2.0], vec![1.0, -1.0]];
    let dc = vec![vec![1.0, -2.0], vec![3.0, 1.0]];
    let c = product(&a, &b);
    let (da, a_notes) = nudge_each(&a, &dc, |a| product(a, &b));
    let (db, b_notes) = nudge_each(&b, &dc, |b| product(&a, b));

    // The same two answers as matrix products, and from the engine's tape on the GPU.
    assert_eq!(da, product(&dc, &flip(&b)));
    assert_eq!(db, product(&flip(&a), &dc));
    let upload = |m: &Matrix| {
        let numbers: Vec<f32> = m.iter().flatten().map(|&x| x as f32).collect();
        gpu.tensor(&numbers, [1, m.len(), m[0].len()])
    };
    let mut tape = Tape::new(gpu);
    let (x, y) = (tape.input("A", &upload(&a)), tape.input("B", &upload(&b)));
    let z = tape.matmul(x, y, false);
    tape.backward(z, upload(&dc));
    let back = |numbers: Vec<f32>, cols: usize| -> Matrix {
        numbers.chunks(cols).map(|row| row.iter().map(|&x| x as f64).collect()).collect()
    };
    let from_tape = [back(gpu.read(&tape.value(z)), 2), back(grad(&tape, x), 3), back(grad(&tape, y), 2)];
    assert_eq!(from_tape, [c.clone(), da.clone(), db.clone()]);
    println!("dA {da:?} and dB {db:?}: nudging, the formula and the tape agree");
    let [tape_c, tape_da, tape_db] = from_tape;
    format!(
        "\"backward\":{{\"A\":{a:?},\"B\":{b:?},\"C\":{c:?},\"dC\":{dc:?},\n\"dA\":{da:?},\"dB\":{db:?},\n\
         \"from_tape\":{{\"C\":{tape_c:?},\"dA\":{tape_da:?},\"dB\":{tape_db:?}}},\n\
         \"nudge_A_by_1\":[\n{a_notes}],\n\"nudge_B_by_1\":[\n{b_notes}]}}"
    )
}

// ---------- learning with the tape ----------

fn grad(tape: &Tape, x: Var) -> Vec<f32> {
    tape.gpu.read(tape.nodes[x].grad.as_ref().unwrap())
}

/// Rows [x 1], one per point.
fn rows(points: &Points) -> Vec<f32> {
    points.iter().flat_map(|p| [p.0 as f32, 1.0]).collect()
}

/// Send the errors back from `out`. Returns the predictions and the loss.
fn send_back(tape: &mut Tape, out: Var, points: &Points) -> (Vec<f64>, f64) {
    let guesses: Vec<f64> = tape.gpu.read(&tape.value(out)).iter().map(|&y| y as f64).collect();
    let errors: Vec<f64> = guesses.iter().zip(points).map(|(guess, p)| guess - p.1).collect();
    let count = points.len() as f64;
    let slopes: Vec<f32> = errors.iter().map(|e| (2.0 * e / count) as f32).collect();
    let seed = tape.gpu.tensor(&slopes, [1, points.len(), 1]);
    tape.backward(out, seed);
    (guesses, errors.iter().map(|e| e * e).sum::<f64>() / count)
}

fn nudge(weights: &mut [f32], slopes: &[f32], rate: f32) {
    weights.iter_mut().zip(slopes).for_each(|(w, slope)| *w -= rate * slope);
}

/// The same line as a matrix product: rows [x 1] times the column [w b].
fn learn_with_tape(gpu: &Gpu, points: &Points) -> Matrix {
    let x = gpu.tensor(&rows(points), [1, points.len(), 2]);
    let mut weights = [0.0f32; 2];
    let mut path = vec![];
    for _ in 0..=STEPS {
        path.push(weights.iter().map(|&w| w as f64).collect());
        let mut tape = Tape::new(gpu);
        let (x, w) = (tape.input("x", &x), tape.input("w", &gpu.tensor(&weights, [1, 2, 1])));
        let out = tape.matmul(x, w, false);
        send_back(&mut tape, out, points);
        nudge(&mut weights, &grad(&tape, w), RATE as f32);
    }
    path
}

/// A curve no line can follow: the engine's own training loss over its first 300 steps.
/// Two matrix products with relu between them, 2 x 8 and 8 x 1: 24 numbers.
fn curve(gpu: &Gpu) -> String {
    const HIDDEN: usize = 8;
    const LAST: usize = 5000;
    let text = fs::read_to_string("film/loss_curve.json").unwrap();
    let point = |line: &str| {
        let number = |key: &str| line.split_once(key)?.1.split([',', '}']).next()?.parse::<f64>().ok();
        Some((number("\"step\":")? / 300.0, number("\"train_loss\":")?))
    };
    let points: Points = text.lines().filter_map(point).filter(|p| p.0 <= 1.0).collect();
    let [w, b] = best_line(&points);
    let line_loss = look(&points, w, b)[0];

    let mut rng = Rng(1);
    let mut first: Vec<f32> = (0..2 * HIDDEN).map(|_| rng.normal()).collect();
    let mut second: Vec<f32> = (0..HIDDEN).map(|_| rng.normal()).collect();
    let x = gpu.tensor(&rows(&points), [1, points.len(), 2]);
    let (mut losses, mut looks) = (vec![], vec![]);
    for step in 0..=LAST {
        let mut tape = Tape::new(gpu);
        let x = tape.input("x", &x);
        let w1 = tape.input("first", &gpu.tensor(&first, [1, 2, HIDDEN]));
        let w2 = tape.input("second", &gpu.tensor(&second, [1, HIDDEN, 1]));
        let bends = tape.matmul(x, w1, false);
        let bends = tape.relu(bends);
        let out = tape.matmul(bends, w2, false);
        let (guesses, loss) = send_back(&mut tape, out, &points);
        if step % 50 == 0 {
            losses.push(vec![step as f64, loss]);
        }
        if [0, 10, 100, 1000, 2000, LAST].contains(&step) {
            println!("curve, step {step:>4}: loss {loss:.4} (the best line: {line_loss:.4})");
            looks.push(format!("{{\"step\":{step},\"loss\":{loss:.6},\"y\":{}}}", list(&guesses)));
        }
        nudge(&mut first, &grad(&tape, w1), 0.03);
        nudge(&mut second, &grad(&tape, w2), 0.03);
    }
    let points: Matrix = points.iter().map(|p| vec![(p.0 * 300.0).round(), p.1]).collect();
    format!(
        "\"curve\":{{\"points_step_loss\":{},\"x_divided_by\":300,\"numbers\":{},\"rate\":0.03,\n\
         \"best_line\":{},\"best_line_loss\":{line_loss:.6},\n\"loss_every_50_steps\":{},\n\"predictions\":[\n{}]}}",
        json(&points),
        3 * HIDDEN,
        list(&[w, b]),
        json(&losses),
        looks.join(",\n")
    )
}

// ---------- JSON ----------

/// Six decimals are enough for drawing.
fn list(numbers: &[f64]) -> String {
    format!("{:?}", numbers.iter().map(|x| (x * 1e6).round() / 1e6).collect::<Vec<_>>())
}

fn json(rows: &Matrix) -> String {
    format!("[\n{}]", rows.iter().map(|row| list(row)).collect::<Vec<_>>().join(",\n"))
}
