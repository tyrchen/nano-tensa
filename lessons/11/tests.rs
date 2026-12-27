//! One or more tests per blank, and none needs another blank, except the last ones: those need all of them.
//! No test needs a model file, and none depends on how fast this machine is or what else it is doing.

#[path = "../../examples/fuse/reference.rs"]
mod reference;

use crate::data::Rng;
use crate::fuse::{From, Fuse, Group, Shape, Shelf, early, fill, step};
use crate::gpu::{Command, Gpu, Tensor};
use crate::tape::Tape;
use reference::define;

/// A small step that waits on the list. The last tensor is the result.
fn command(name: &str, tensors: &[&Tensor]) -> Command {
    Command {
        kernel: name.into(),
        step: step(name),
        tensors: tensors.iter().copied().cloned().collect(),
        params: vec![],
        grid: [0; 3],
        group: [0; 3],
        shared: vec![],
    }
}

fn group(commands: Vec<Command>) -> Group {
    let mut group = Group::default();
    commands.into_iter().for_each(|command| group.push(command));
    group
}

/// A shape from the names of its steps. No name of a kernel that is not a small step.
fn shape(steps: &[(&str, &[From])]) -> Shape {
    let steps = steps.iter().map(|(name, from)| (step(name).unwrap(), from.to_vec())).collect();
    Shape { steps, ..Shape::default() }
}

// ---------- 1: may this step join? ----------

#[test]
fn blank_1_the_same_shape_walks_together() {
    let gpu = Gpu::new();
    let new = |shape| gpu.empty(shape);
    let (a, b, y, z) = (new([1, 6, 64]), new([1, 6, 64]), new([1, 6, 64]), new([1, 6, 64]));
    let open = group(vec![command("add", &[&a, &b, &y])]);
    assert!(open.takes(&command("relu", &[&y, &z])), "第 1 处:一样大,接着上一步算,应该能加入");
    assert!(open.takes(&command("relu", &[&a, &z])), "第 1 处:一样大,和上一步没有关系,也能一起走");
    let (c, d) = (new([2, 3, 64]), new([2, 3, 64]));
    assert!(open.takes(&command("relu", &[&c, &d])), "第 1 处:两叠 3 行也是 6 行,一样大");
    let (c, d) = (new([1, 3, 128]), new([1, 3, 128]));
    assert!(
        !open.takes(&command("relu", &[&c, &d])),
        "第 1 处:都是 384 个数,可是 3 行 128 列不能和 6 行 64 列一起走"
    );
}

#[test]
fn blank_1_a_second_sum_has_to_wait() {
    let gpu = Gpu::new();
    let [x, y, z, w, other] = [0; 5].map(|_| gpu.empty([1, 2, 64]));
    let open = group(vec![command("rmsnorm", &[&x, &y]), command("multiply", &[&y, &w, &z])]);
    let new = gpu.empty([1, 2, 64]);
    assert!(
        !open.takes(&command("rmsnorm", &[&z, &new])),
        "第 1 处:要求和的数,是上一个和算出来的,得再走一趟"
    );
    assert!(open.takes(&command("rmsnorm", &[&other, &new])), "第 1 处:两个互不相干的和,可以一趟加完");
    assert!(open.takes(&command("relu", &[&z, &new])), "第 1 处:不求和的,能接在求和后面");
}

#[test]
fn blank_1_nobody_writes_where_another_reads() {
    let gpu = Gpu::new();
    let [x, y, z] = [0; 3].map(|_| gpu.empty([1, 2, 64]));
    let open = group(vec![command("relu", &[&x, &y])]);
    assert!(!open.takes(&command("relu", &[&z, &x])), "第 1 处:这一组还在读 x,新的一步不能写进 x");
}

#[test]
fn blank_1_not_more_memory_than_metal_allows() {
    let gpu = Gpu::new();
    let new = || gpu.empty([1, 2, 64]);
    let add = || command("add", &[&new(), &new(), &new()]);
    let open = group((0..9).map(|_| add()).collect());
    assert!(open.takes(&add()), "第 1 处:9 步 27 块内存,再来 3 块是 30 块,还放得下");
    let open = group((0..10).map(|_| add()).collect());
    assert!(!open.takes(&add()), "第 1 处:10 步 30 块内存,再来 3 块就超过 31 块了");
}

// ---------- 2: what must be written? ----------

#[test]
fn blank_2_only_what_somebody_holds() {
    let gpu = Gpu::new();
    let [x, y, z] = [0; 3].map(|_| gpu.empty([1, 2, 64]));
    let open = group(vec![command("relu", &[&x, &y]), command("silu", &[&y, &z])]);
    assert_eq!(open.written(), [0, 1], "第 2 处:两个结果外面都还拿着,都要写");
    drop(y);
    assert_eq!(open.written(), [1], "第 2 处:第一个结果外面没人要了,不用写");
    drop(z);
    assert!(open.written().is_empty(), "第 2 处:谁都不要了,一个也不用写");
}

#[test]
fn blank_2_used_twice_in_here() {
    let gpu = Gpu::new();
    let [x, y, z] = [0; 3].map(|_| gpu.empty([1, 2, 64]));
    let open = group(vec![command("relu", &[&x, &y]), command("multiply", &[&y, &y, &z])]);
    drop(y);
    assert_eq!(open.written(), [1], "第 2 处:第一个结果在组里用了两次,组外没人要");
}

// ---------- 3: a line of Metal ----------

#[test]
fn blank_3_where_a_number_comes_from() {
    use From::{Memory, Row, Step};
    for (text, n, from, right) in [
        ("A + B", 0, &[Memory(0), Memory(1)][..], "m0[i] + m1[i]"),
        ("A * B", 2, &[Step(1), Row(3)], "v1 * m3[c]"),
        ("A > 0 ? B : 0", 4, &[Step(3), Step(0)], "v3 > 0 ? v0 : 0"),
        ("max(A, 0.0f)", 1, &[Step(0)], "max(v0, 0.0f)"),
    ] {
        assert_eq!(fill(text, n, from), right, "第 3 处:第 {n} 步的「{text}」,数从 {from:?} 来");
    }
}

#[test]
fn blank_3_every_step_has_its_own_sums() {
    let got = fill("B - A * T / S", 7, &[From::Memory(2), From::Step(5)]);
    assert_eq!(got, "v5 - m2[i] * t7 / s7", "第 3 处:第 7 步的两个和叫 s7 和 t7");
}

// ---------- 4: what can be done before the sums? ----------

#[test]
fn blank_4_what_need_not_wait() {
    use From::{Memory, Step};
    let chain = shape(&[
        ("add", &[Memory(0), Memory(1)]),
        ("rmsnorm", &[Step(0)]),
        ("multiply", &[Step(1), Memory(2)]),
        ("relu", &[Step(0)]),
    ]);
    assert_eq!(
        early(&chain),
        [0, 3],
        "第 4 处:加、归一化、乘权重、另一个 relu。第 1 步要等和,第 2 步要等第 1 步"
    );
}

#[test]
fn blank_4_waiting_is_handed_on() {
    use From::{Memory, Step};
    let chain = shape(&[
        ("rmsnorm", &[Memory(0)]),
        ("relu", &[Step(0)]),
        ("silu", &[Step(1)]),
        ("add", &[Memory(0), Step(2)]),
    ]);
    assert!(early(&chain).is_empty(), "第 4 处:后面三步一个接一个,都要等第 0 步的和");
}

// ---------- 5: the shelf ----------

#[test]
fn blank_5_what_the_label_must_say() {
    use From::{Memory, Row, Step};
    let plain = shape(&[("add", &[Memory(0), Memory(1)]), ("relu", &[Step(0)])]);
    assert!(!plain.needs_cols(), "第 5 处(上):一个数归一个数算,一行多长都行,不用写在标签上");
    let sum = shape(&[("rmsnorm", &[Memory(0)])]);
    assert!(sum.needs_cols(), "第 5 处(上):要加一整行,得知道一行多长");
    let row = shape(&[("multiply", &[Memory(0), Row(1)])]);
    assert!(row.needs_cols(), "第 5 处(上):大家共用一行,得知道自己在第几列");
}

#[test]
fn blank_5_made_once() {
    use From::{Memory, Step};
    let mut shelf = Shelf(Default::default());
    let one = shape(&[("relu", &[Memory(0)])]);
    let two = shape(&[("relu", &[Memory(0)]), ("relu", &[Step(0)])]);
    let mut made = 0;
    let mut get = |shape: &Shape| {
        shelf.get(shape, |_| {
            made += 1;
            made
        })
    };
    assert_eq!([get(&one), get(&one)], [1, 1], "第 5 处(下):第二次要同一个内核,应该从架子上拿,不该再做一个");
    assert_eq!([get(&two), get(&one), get(&two)], [2, 1, 2], "第 5 处(下):两种形状,各拿各的");
}

// ---------- all together ----------

/// Programs of random steps, against the definition in 64 bits.
#[test]
fn all_random_programs_match_the_definition() {
    let gpu = Gpu::new();
    gpu.fuse.set(Fuse::Chains);
    let mut rng = Rng(5);
    for program in 0..30 {
        let mut tape = Tape::new(&gpu);
        let cols = [64, 128][program % 2];
        let mut right: Vec<Vec<f64>> = vec![];
        for _ in 0..3 {
            let numbers: Vec<f32> = (0..5 * cols).map(|_| rng.normal()).collect();
            tape.input("x", &gpu.tensor(&numbers, [1, 5, cols]));
            right.push(numbers.iter().map(|&x| x as f64).collect());
        }
        for _ in 0..12 {
            let mut below = |n: usize| (rng.uniform() * n as f32) as usize % n;
            let (a, b) = (below(right.len()), below(right.len()));
            let name = ["add", "multiply", "silu", "relu", "rmsnorm"][below(5)];
            let two = ["add", "multiply"].contains(&name);
            let y = define(name, &right[a], if two { &right[b] } else { &[] }, cols);
            let largest = y.iter().fold(0.0f64, |most, x| most.max(x.abs()));
            if !(0.05..1e3).contains(&largest) {
                continue; // nothing but rounding is left, or too much
            }
            match name {
                "add" => tape.add(a, b),
                "multiply" => tape.multiply(a, b),
                "silu" => tape.silu(a),
                "relu" => tape.relu(a),
                _ => tape.rmsnorm(a),
            };
            right.push(y);
        }
        for (i, right) in right.iter().enumerate() {
            let largest = right.iter().fold(1.0f64, |most, x| most.max(x.abs()));
            for (x, y) in gpu.read(&tape.value(i)).iter().zip(right) {
                let name = tape.nodes[i].name;
                assert!(
                    (*x as f64 - y).abs() < 1e-4 * largest,
                    "第 {program} 个程序,第 {i} 个值({name}):{x},应该是 {y}"
                );
            }
        }
    }
}

/// A block with a norm, a gate and a way back: the same gradients, one kernel per step or fused.
#[test]
fn all_the_gradient_stays_the_same() {
    let gpu = Gpu::new();
    let mut rng = Rng(7);
    let mut new = |shape: [usize; 3]| {
        gpu.tensor(&(0..shape.iter().product()).map(|_| rng.normal()).collect::<Vec<f32>>(), shape)
    };
    let (x, weight, wide) = (new([1, 6, 64]), new([1, 1, 64]), new([1, 64, 64]));
    let seed = new([1, 6, 64]);
    let run = |how| {
        gpu.fuse.set(how);
        let mut tape = Tape::forgetful(&gpu);
        let inputs = [&x, &weight, &wide].map(|x| tape.input("input", x));
        let even = tape.rmsnorm(inputs[0]);
        let weighed = tape.multiply(even, inputs[1]);
        let gate = tape.matmul(weighed, inputs[2], false);
        let open = tape.silu(gate);
        let product = tape.multiply(open, gate);
        let y = tape.add(product, inputs[0]);
        tape.backward(y, seed.clone());
        inputs.map(|i| gpu.read(tape.nodes[i].grad.as_ref().unwrap()))
    };
    let (alone, fused) = (run(Fuse::Off), run(Fuse::Chains));
    for (which, (got, right)) in ["x", "权重", "矩阵"].iter().zip(fused.iter().zip(&alone)) {
        let largest = right.iter().fold(0.0f32, |most, x| most.max(x.abs()));
        let far = got.iter().zip(right).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(far <= 2e-5 * largest, "{which} 的梯度,并起来以后差了 {far},最大的数是 {largest}");
    }
}
