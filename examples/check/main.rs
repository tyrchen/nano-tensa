//! Prepare the answers first, then write the tensor library. A matrix is memory plus strides, a
//! computation is a graph that can be walked backward, and every part is compared with answers
//! that were not made by it: a slow second version, formulas worked out by hand, and slopes
//! found by trying. Then six mistakes are planted, to see which check notices which.
//!
//!   cargo run --release --example check
//!
//! Everything runs on the CPU. Writes film/check.json.

mod graph;
mod slow;
mod tensor;

use graph::{Bug, Graph, Var};
use nano_tensa::data::Rng;
use slow::{Matrix, build};
use std::panic::{AssertUnwindSafe, catch_unwind};
use tensor::Tensor;

const BUGS: [Bug; 6] =
    [Bug::Overwrite, Bug::WrongStride, Bug::ForgottenTranspose, Bug::OneCopy, Bug::NoMask, Bug::NoDivision];
/// A check fails when the largest difference exceeds this share of the largest right number.
const TOLERANCE: f64 = 1e-5;
/// Slopes found by trying in single precision are rougher.
const TRYING_TOLERANCE: f64 = 1e-2;
const TRYING_STEP: f64 = 0.01;
const STEPS: usize = 300;
const RATE: f32 = 0.1;

fn main() -> std::io::Result<()> {
    let parts = [
        format!("\"strides\":{}", strides()),
        format!("\"network\":{}", network()),
        format!("\"step_sizes\":{}", step_sizes()),
        format!("\"bugs\":{}", bugs()),
    ];
    std::fs::write("film/check.json", format!("{{{}}}\n", parts.join(",\n")))
}

// ---------- one line of memory, many ways to walk it ----------

fn strides() -> String {
    let a = Tensor::new((1..=6).map(|n| n as f32).collect(), [2, 3]);
    let turned = a.transpose();
    let mut wrong = turned.clone();
    wrong.strides = [2, 1];
    let row = Tensor::new(vec![10.0, 20.0, 30.0], [1, 3]);
    let stretched = row.broadcast([4, 3]);
    println!("转置: 步长 {:?} -> {:?}, 没有搬动一个数", a.strides, turned.strides);
    println!("  对的 {:?}\n  忘了换步长 {:?}", turned.numbers(), wrong.numbers());
    println!("广播: 内存里 {} 个数, 看起来 {} 个", stretched.memory.len(), stretched.numbers().len());
    let show = |name: &str, x: &Tensor, from: &Tensor| {
        format!(
            r#""{name}":{{"shape":{:?},"strides":{:?},"addresses":{:?},"numbers":{:?},"numbers_in_memory":{},"same_memory":{}}}"#,
            x.shape,
            x.strides,
            x.walk(),
            x.numbers(),
            x.memory.len(),
            std::rc::Rc::ptr_eq(&x.memory, &from.memory)
        )
    };
    let rows = [
        show("matrix", &a, &a),
        show("transposed", &turned, &a),
        show("transposed_with_wrong_strides", &wrong, &a),
        show("row", &row, &row),
        show("row_stretched", &stretched, &row),
    ];
    format!("{{\n{}\n}}", rows.join(",\n"))
}

// ---------- comparing ----------

fn random(rng: &mut Rng, shape: [usize; 2]) -> Tensor {
    Tensor::from_fn(shape, |_, _| rng.normal())
}

fn precise(x: &Tensor) -> Matrix {
    build(x.shape[0], x.shape[1], |i, j| x.at(i, j) as f64)
}

fn single(x: &Matrix) -> Tensor {
    Tensor::from_fn([x.len(), x[0].len()], |i, j| x[i][j] as f32)
}

/// The largest difference, as a share of the largest right number.
fn difference(ours: &Matrix, right: &Matrix) -> f64 {
    let pairs = || ours.iter().flatten().zip(right.iter().flatten());
    assert_eq!(ours.iter().flatten().count(), right.iter().flatten().count());
    let size = right.iter().flatten().fold(0.0, |top: f64, x| top.max(x.abs()));
    pairs().fold(0.0, |top: f64, (a, b)| top.max((a - b).abs())) / size
}

/// Where the difference is largest: our number and the right one.
fn worst(ours: &Matrix, right: &Matrix) -> [f64; 2] {
    let pairs = ours.iter().flatten().zip(right.iter().flatten());
    let (a, b) = pairs.max_by(|(a, b), (c, d)| (*a - *b).abs().total_cmp(&(*c - *d).abs())).unwrap();
    [*a, *b]
}

type Build = dyn Fn(&mut Graph, &[Var]) -> Var;
type Slow = dyn Fn(&[Matrix]) -> Matrix;

/// What three checks say about one computation, as differences.
struct Verdict {
    /// The result against the slow version.
    result: f64,
    result_worst: [f64; 2],
    /// The gradients against slopes found by nudging the library itself, in single precision.
    trying: f64,
    /// The gradients against slopes of the slow version.
    slow_slopes: f64,
    gradient_worst: [f64; 2],
}

impl Verdict {
    fn caught(&self) -> [bool; 3] {
        [self.result > TOLERANCE, self.trying > TRYING_TOLERANCE, self.slow_slopes > TOLERANCE]
    }

    fn json(&self) -> String {
        let [result, trying, slow] = self.caught();
        format!(
            r#"{{"result_vs_slow":{{"difference":{:e},"ours_and_right":{:?},"caught":{result}}},"gradient_vs_trying_itself":{{"difference":{:e},"caught":{trying}}},"gradient_vs_slow":{{"difference":{:e},"ours_and_right":{:?},"caught":{slow}}}}}"#,
            self.result, self.result_worst, self.trying, self.slow_slopes, self.gradient_worst
        )
    }
}

/// Run the library, with or without a mistake, and hold it against the answers. The output is
/// reduced to one number by fixed random weights, so that no error can cancel out.
fn judge(bug: Bug, inputs: &[Tensor], build_graph: &Build, slow: &Slow) -> Verdict {
    let run = |inputs: &[Tensor]| {
        let mut graph = Graph::new(bug);
        let vars: Vec<Var> = inputs.iter().map(|x| graph.input(x)).collect();
        let out = build_graph(&mut graph, &vars);
        (graph, out)
    };
    let exact: Vec<Matrix> = inputs.iter().map(precise).collect();
    let (mut graph, out) = run(inputs);
    let result = precise(graph.value(out));
    let right = slow(&exact);
    let seed = random(&mut Rng(5), graph.value(out).shape);
    let weights = precise(&seed);
    graph.backward(out, seed);
    let score =
        |y: &Matrix| -> f64 { y.iter().flatten().zip(weights.iter().flatten()).map(|(y, w)| y * w).sum() };

    let (mut trying, mut slow_slopes, mut gradient_worst) = (0.0f64, 0.0f64, [0.0; 2]);
    for (which, x) in exact.iter().enumerate() {
        let ours = precise(graph.nodes[which].gradient.as_ref().unwrap());
        let with = |x: &Matrix| {
            let mut all = exact.clone();
            all[which] = x.clone();
            all
        };
        let itself = slow::slope(x, TRYING_STEP, |x| {
            let (graph, out) = run(&with(x).iter().map(single).collect::<Vec<_>>());
            score(&precise(graph.value(out)))
        });
        let reference = slow::slope(x, 1e-5, |x| score(&slow(&with(x))));
        trying = trying.max(difference(&ours, &itself));
        if difference(&ours, &reference) >= slow_slopes {
            slow_slopes = difference(&ours, &reference);
            gradient_worst = worst(&ours, &reference);
        }
    }
    let (difference, result_worst) = (difference(&result, &right), worst(&result, &right));
    Verdict { result: difference, result_worst, trying, slow_slopes, gradient_worst }
}

// ---------- a small network ----------

/// x is given; W and b are to be learned.
fn data() -> [Tensor; 3] {
    let mut rng = Rng(1);
    [random(&mut rng, [4, 3]), random(&mut rng, [3, 3]), random(&mut rng, [1, 3])]
}

/// The network of slow.rs, written with the library. Uses all seven operations.
fn build_network(g: &mut Graph, inputs: &[Var]) -> Var {
    let [x, w, b] = *inputs else { unreachable!() };
    let sum = g.matmul(x, w);
    let sum = g.add(sum, b);
    let h = g.relu(sum);
    let back = g.transpose(w);
    let z = g.matmul(h, back);
    let error = g.sub(z, x);
    let square = g.mul(error, error);
    g.mean(square)
}

fn one() -> Tensor {
    Tensor::new(vec![1.0], [1, 1])
}

fn network() -> String {
    let inputs = data();
    let [x, w, b] = [0, 1, 2].map(|i| precise(&inputs[i]));
    let mut graph = Graph::new(Bug::None);
    let vars = inputs.each_ref().map(|x| graph.input(x));
    let loss = build_network(&mut graph, &vars);
    graph.backward(loss, one());
    let (_, right, dw, db) = slow::network(&x, &w, &b);
    let ours = |i: usize| precise(graph.nodes[i].gradient.as_ref().unwrap());
    let [w_off, b_off] = [difference(&ours(1), &dw), difference(&ours(2), &db)];
    println!("\n小网络: 误差 {}, 手算 {right:.8}", graph.value(loss).at(0, 0));
    println!("W 的梯度和手算最多差 {w_off:.1e}, b 的梯度最多差 {b_off:.1e}");
    assert!(w_off < TOLERANCE && b_off < TOLERANCE);
    let nodes: Vec<String> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let gradient = node.gradient.as_ref().unwrap();
            format!(
                r#"{{"node":{i},"operation":"{:?}","shape":{:?},"strides":{:?},"numbers":{:?},"gradient":{:?}}}"#,
                node.op,
                node.value.shape,
                node.value.strides,
                node.value.numbers(),
                gradient.numbers()
            )
        })
        .collect();
    let handed: Vec<String> = graph
        .handed
        .iter()
        .map(|(from, to, g)| format!(r#"{{"from":{from},"to":{to},"numbers":{:?}}}"#, g.numbers()))
        .collect();
    format!(
        "{{\"nodes\":[\n{}\n],\n\"handed_back\":[\n{}\n],\n\"loss\":{},\"loss_by_hand\":{right:?},\n\"dW_by_hand\":{dw:?},\n\"db_by_hand\":{db:?},\n\"dW_difference\":{w_off:e},\"db_difference\":{b_off:e}}}",
        nodes.join(",\n"),
        handed.join(",\n"),
        graph.value(loss).at(0, 0)
    )
}

/// How large a nudge? Too large and the curve bends, too small and the digits run out.
fn step_sizes() -> String {
    let inputs = data();
    let [x, w, b] = [0, 1, 2].map(|i| precise(&inputs[i]));
    let (_, _, dw, _) = slow::network(&x, &w, &b);
    println!("\n{:>9} {:>12} {:>12}", "步长", "单精度误差", "双精度误差");
    let rows: Vec<String> = (0..=24)
        .map(|half| {
            let step = 10f64.powf(-half as f64 / 2.0);
            let library = slow::slope(&w, step, |w| {
                let mut graph = Graph::new(Bug::None);
                let vars = [&inputs[0], &single(w), &inputs[2]].map(|x| graph.input(x));
                let loss = build_network(&mut graph, &vars);
                graph.value(loss).at(0, 0) as f64
            });
            let double = slow::slope(&w, step, |w| slow::network(&x, w, &b).1);
            let [library, double] = [library, double].map(|slopes| difference(&slopes, &dw));
            println!("{step:>9.1e} {library:>12.1e} {double:>12.1e}");
            format!(r#"{{"step":{step:e},"single_precision":{library:e},"double_precision":{double:e}}}"#)
        })
        .collect();
    format!("[\n{}\n]", rows.join(",\n"))
}

// ---------- six mistakes ----------

/// One operation with an input that hides the mistake and one that shows it.
struct Case {
    easy: Vec<Tensor>,
    easy_input: &'static str,
    sharp: Vec<Tensor>,
    sharp_input: &'static str,
    graph: Box<Build>,
    slow: Box<Slow>,
}

fn case(bug: Bug) -> Case {
    let rng = &mut Rng(3);
    let product = |x: &[Matrix]| {
        let (a, b) = (&x[0], &x[1]);
        build(a.len(), b[0].len(), |i, j| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum())
    };
    let symmetric = Tensor::new(vec![2.0, 1.0, 1.0, 3.0], [2, 2]);
    match bug {
        Bug::None => unreachable!(),
        Bug::Overwrite => Case {
            easy: vec![random(rng, [2, 3]), random(rng, [2, 3])],
            easy_input: "x * y, each used once",
            sharp: vec![random(rng, [2, 3])],
            sharp_input: "x * x, one value used twice",
            graph: Box::new(|g, x| g.mul(x[0], x[x.len() - 1])),
            slow: Box::new(|x| {
                let (a, b) = (&x[0], &x[x.len() - 1]);
                build(a.len(), a[0].len(), |i, j| a[i][j] * b[i][j])
            }),
        },
        Bug::WrongStride => Case {
            easy: vec![symmetric],
            easy_input: "a symmetric 2 x 2 matrix",
            sharp: vec![random(rng, [2, 3])],
            sharp_input: "a 2 x 3 matrix",
            graph: Box::new(|g, x| g.transpose(x[0])),
            slow: Box::new(|x| build(x[0][0].len(), x[0].len(), |i, j| x[0][j][i])),
        },
        Bug::ForgottenTranspose => Case {
            easy: vec![random(rng, [2, 2]), symmetric],
            easy_input: "A x B with a symmetric 2 x 2 matrix B",
            sharp: vec![random(rng, [2, 2]), random(rng, [2, 2])],
            sharp_input: "A x B with a 2 x 2 matrix B that is not symmetric",
            graph: Box::new(|g, x| g.matmul(x[0], x[1])),
            slow: Box::new(product),
        },
        Bug::OneCopy => Case {
            easy: vec![random(rng, [1, 3]), random(rng, [1, 3])],
            easy_input: "one row plus b",
            sharp: vec![random(rng, [4, 3]), random(rng, [1, 3])],
            sharp_input: "four rows plus b",
            graph: Box::new(|g, x| g.add(x[0], x[1])),
            slow: Box::new(|x| build(x[0].len(), x[0][0].len(), |i, j| x[0][i][j] + x[1][0][j])),
        },
        Bug::NoMask => Case {
            easy: vec![random(rng, [2, 3]).map(|x| x.abs() + 0.1)],
            easy_input: "only positive numbers",
            sharp: vec![Tensor::new(vec![1.5, -0.5, 2.0, -1.0, 0.5, -2.0], [2, 3])],
            sharp_input: "positive and negative numbers",
            graph: Box::new(|g, x| g.relu(x[0])),
            slow: Box::new(|x| build(x[0].len(), x[0][0].len(), |i, j| x[0][i][j].max(0.0))),
        },
        Bug::NoDivision => Case {
            easy: vec![random(rng, [1, 1])],
            easy_input: "the mean of one number",
            sharp: vec![random(rng, [2, 3])],
            sharp_input: "the mean of six numbers",
            graph: Box::new(|g, x| g.mean(x[0])),
            slow: Box::new(|x| {
                let all: Vec<f64> = x[0].iter().flatten().copied().collect();
                vec![vec![all.iter().sum::<f64>() / all.len() as f64]]
            }),
        },
    }
}

fn bugs() -> String {
    println!("\n{:<20} {:<8} {:>10} {:>10} {:>10}", "", "", "结果", "试出来的", "慢实现的");
    let line = |name: &str, input: &str, v: &Verdict| {
        let mark = v.caught().map(|caught| if caught { "✗" } else { " " });
        println!(
            "{name:<20} {input:<8} {:>9.1e}{} {:>9.1e}{} {:>9.1e}{}",
            v.result, mark[0], v.trying, mark[1], v.slow_slopes, mark[2]
        );
    };
    let whole =
        |bug| judge(bug, &data(), &build_network, &|x| vec![vec![slow::network(&x[0], &x[1], &x[2]).1]]);
    let healthy = whole(Bug::None);
    line("None", "network", &healthy);
    assert_eq!(healthy.caught(), [false; 3]);
    let right_course = learn(Bug::None);
    let rows = BUGS.map(|bug| {
        let name = format!("{bug:?}");
        let Case { easy, easy_input, sharp, sharp_input, graph, slow } = case(bug);
        // The answers themselves must be right: without the mistake, both inputs pass.
        for inputs in [&easy, &sharp] {
            assert_eq!(judge(Bug::None, inputs, &graph, &slow).caught(), [false; 3]);
        }
        let [easy, sharp] = [&easy, &sharp].map(|inputs| judge(bug, inputs, &graph, &slow));
        let network = whole(bug);
        line(&name, "easy", &easy);
        line(&name, "sharp", &sharp);
        line(&name, "network", &network);
        // The checks most people write, the result and nudging the library itself, see nothing.
        assert_eq!(easy.caught()[..2], [false; 2]);
        assert!(sharp.caught().contains(&true) && network.caught().contains(&true));
        format!(
            "{{\"bug\":\"{name}\",\n\"easy_input\":\"{easy_input}\",\"easy\":{},\n\"sharp_input\":\"{sharp_input}\",\"sharp\":{},\n\"network\":{},\n\"learning\":{}}}",
            easy.json(),
            sharp.json(),
            network.json(),
            course(&name, &learn(bug))
        )
    });
    format!(
        "{{\"tolerance\":{TOLERANCE:e},\"tolerance_when_trying_itself\":{TRYING_TOLERANCE:e},\n\"no_bug\":{{\"network\":{},\n\"learning\":{}}},\n\"wrong_shape\":{},\n\"planted\":[\n{}\n]}}",
        healthy.json(),
        course("None", &right_course),
        wrong_shape(),
        rows.join(",\n")
    )
}

/// The forgotten transpose with a matrix that is not square: the shapes no longer fit, and the
/// library stops by itself.
fn wrong_shape() -> String {
    std::panic::set_hook(Box::new(|_| ())); // the message goes to the file, not to the screen
    let stopped = catch_unwind(AssertUnwindSafe(|| {
        let mut graph = Graph::new(Bug::ForgottenTranspose);
        let rng = &mut Rng(3);
        let [a, b] = [[2, 2], [2, 3]].map(|shape| graph.input(&random(rng, shape)));
        let out = graph.matmul(a, b);
        graph.backward(out, random(rng, [2, 3]));
    }));
    let _ = std::panic::take_hook();
    let message = *stopped.unwrap_err().downcast::<String>().unwrap();
    println!("矩阵不是正方形时,忘了转置会当场停下");
    format!(r#"{{"bug":"ForgottenTranspose","input":"A 2 x 2, B 2 x 3","stopped_with":{message:?}}}"#)
}

/// Would anybody notice from the loss alone? Learn W and b with the mistake in place. Returns the
/// loss the library reports and the true loss, computed by the slow version, for every step.
fn learn(bug: Bug) -> Vec<[f64; 2]> {
    let [x, mut w, mut b] = data();
    (0..=STEPS)
        .map(|_| {
            let mut graph = Graph::new(bug);
            let vars = [&x, &w, &b].map(|x| graph.input(x));
            let loss = build_network(&mut graph, &vars);
            graph.backward(loss, one());
            let truth = slow::network(&precise(&x), &precise(&w), &precise(&b)).1;
            for (weight, var) in [(&mut w, 1), (&mut b, 2)] {
                *weight = weight.zip(graph.nodes[var].gradient.as_ref().unwrap(), |w, g| w - RATE * g);
            }
            [graph.value(loss).at(0, 0) as f64, truth]
        })
        .collect()
}

fn course(name: &str, losses: &[[f64; 2]]) -> String {
    let [first, last] = [losses[0], losses[STEPS]];
    println!(
        "{name:<20} 学 {STEPS} 步: 报告的误差 {:.4} -> {:.4}, 真正的误差 {:.4}",
        first[0], last[0], last[1]
    );
    // A loss that has blown up is no number in JSON.
    let number = |x: f64| if x.is_finite() { format!("{x:?}") } else { "null".into() };
    let list = |which: usize| losses.iter().map(|l| number(l[which])).collect::<Vec<_>>().join(",");
    format!(r#"{{"steps":{STEPS},"rate":{RATE},"reported_loss":[{}],"true_loss":[{}]}}"#, list(0), list(1))
}
