//! Is the compiler right? Programs of random steps on values of a few shapes, some of them forgotten halfway, against
//! the definitions in 64 bits. Then mistakes are planted between the plan and the kernel: every one must show.

use crate::reference::define;
use nano_tensa::data::Rng;
use nano_tensa::fuse::{From, Fuse, Shape, Work, plan, step};
use nano_tensa::gpu::{Command, Gpu, Tensor};
use std::collections::HashMap;

const NAMES: [&str; 8] =
    ["add", "multiply", "relu", "relu_back", "silu", "silu_back", "rmsnorm", "rmsnorm_back"];
const SHAPES: [[usize; 3]; 4] = [[1, 6, 64], [2, 3, 32], [1, 1, 128], [1, 6, 128]];
const PROGRAMS: usize = 100;

/// A mistake changes the shape before the kernel is written. It says whether there was anything to change.
type Mistake = fn(&mut Shape, &mut Vec<Tensor>, &mut Shelf) -> bool;
/// The key of a careless shelf: everything but the length of a row.
type Shelf = HashMap<Shape, Shape>;

const MISTAKES: [(&str, Mistake); 6] = [
    ("两步的先后弄反:拿的是上一步的结果", |shape, _, _| {
        if shape.sums() > 0 {
            return false; // that could ask a sum for something it has not made yet, and Metal would not compile it
        }
        let later = shape.steps.iter_mut().flat_map(|step| &mut step.1).find_map(|from| match from {
            From::Step(n) if *n > 0 => Some(n),
            _ => None,
        });
        later.map(|n| *n -= 1).is_some()
    }),
    ("两个输入弄反", |shape, _, _| {
        let odd = shape.steps.iter_mut().find(|(step, from)| {
            ["relu_back", "silu_back", "rmsnorm_back"].contains(&NAMES[*step]) && from[0] != from[1]
        });
        odd.map(|(_, from)| from.reverse()).is_some()
    }),
    ("别人还要的结果没有写", |shape, memory, _| {
        if shape.written.len() < 2 {
            return false;
        }
        let read = memory.len() - shape.written.len();
        shape.written.remove(0);
        memory.remove(read);
        true
    }),
    ("两种形状混在一起", |shape, _, _| {
        let mixed = shape.cols >= 64;
        if mixed {
            shape.cols /= 2;
        }
        mixed
    }),
    ("大家共用的一行,当成每行都有自己的", |shape, _, _| {
        let row =
            shape.steps.iter_mut().flat_map(|step| &mut step.1).find(|from| matches!(from, From::Row(_)));
        row.map(|from| {
            let From::Row(n) = *from else { unreachable!() };
            *from = From::Memory(n);
        })
        .is_some()
    }),
    ("架子上的标签太短:没有写一行多长", |shape, _, shelf| {
        let short = Shape { cols: 0, ..shape.clone() };
        let found = shelf.entry(short).or_insert(shape.clone()).clone();
        std::mem::replace(shape, found.clone()) != found
    }),
];

struct Value {
    tensor: Option<Tensor>,
    right: Vec<f64>,
    shape: [usize; 3],
}

/// Programs with a number that is wrong, and programs in which there was something to spoil.
fn wrong(gpu: &Gpu, mistake: Option<Mistake>) -> [usize; 2] {
    let (mut rng, mut shelf) = (Rng(11), Shelf::new());
    let (mut wrong, mut spoiled) = (0, 0);
    for _ in 0..PROGRAMS {
        let mut values = vec![];
        for i in 0..8 {
            let shape = SHAPES[i % SHAPES.len()];
            let numbers: Vec<f32> = (0..shape.iter().product()).map(|_| rng.normal()).collect();
            let right = numbers.iter().map(|&x| x as f64).collect();
            values.push(Value { tensor: Some(gpu.tensor(&numbers, shape)), right, shape });
        }
        let mut list = vec![];
        for _ in 0..16 {
            let mut pick = |values: &[Value], fits: &dyn Fn([usize; 3]) -> bool| {
                let held: Vec<usize> = (0..values.len())
                    .filter(|&i| values[i].tensor.is_some() && fits(values[i].shape))
                    .collect();
                held[(rng.uniform() * held.len() as f32) as usize % held.len()]
            };
            let a = pick(&values, &|_| true);
            let shape = values[a].shape;
            let mut b = pick(&values, &|other| other == shape);
            let which = pick(&values[..8], &|_| true); // any number from 0 to 7
            if NAMES[which] == "multiply" && shape == [1, 6, 128] {
                b = 2; // a single row for all rows
            }
            let forget = pick(&values, &|other| other == shape);
            let two = !["relu", "silu", "rmsnorm"].contains(&NAMES[which]);
            let inputs = if two { vec![a, b] } else { vec![a] };
            let second: &[f64] = if two { &values[b].right } else { &[] };
            let right = define(NAMES[which], &values[a].right, second, shape[2]);
            let largest = right.iter().fold(0.0f64, |most, x| most.max(x.abs()));
            if !(0.05..1e3).contains(&largest) {
                continue; // nothing but rounding is left, or too much
            }
            let result = gpu.empty(shape);
            let tensors = inputs.iter().map(|&i| values[i].tensor.clone().unwrap()).chain([result.clone()]);
            list.push(Command {
                kernel: NAMES[which].into(),
                step: step(NAMES[which]),
                tensors: tensors.collect(),
                params: vec![],
                grid: [0; 3],
                group: [0; 3],
                shared: vec![],
            });
            values.push(Value { tensor: Some(result), right, shape });
            if forget >= 8 {
                values[forget].tensor = None;
            }
        }
        let mut changed = false;
        for work in plan(list, Fuse::Chains) {
            let Work::Fused { mut shape, mut memory, size } = work else { panic!("only small steps") };
            if let Some(mistake) = mistake {
                changed |= mistake(&mut shape, &mut memory, &mut shelf);
            }
            gpu.send_fused(shape, memory, size);
        }
        let right = |value: &Value| {
            let Some(tensor) = &value.tensor else { return true };
            let largest = value.right.iter().fold(1.0f64, |most, x| most.max(x.abs()));
            gpu.read(tensor)
                .iter()
                .zip(&value.right)
                .all(|(x, right)| (*x as f64 - right).abs() <= 1e-4 * largest)
        };
        wrong += usize::from(!values.iter().all(right));
        spoiled += usize::from(changed);
    }
    [wrong, spoiled]
}

/// Returns what goes into film/fuse.json.
pub fn check() -> String {
    let gpu = Gpu::new();
    let [none, _] = wrong(&gpu, None);
    assert_eq!(none, 0, "the compiler is wrong");
    println!("{PROGRAMS} 个随机的程序,和 64 位的定义都对得上");
    let mut rows = vec![];
    for (name, mistake) in MISTAKES {
        let [wrong, spoiled] = wrong(&Gpu::new(), Some(mistake));
        println!("  种下:{name}。{spoiled} 个程序里有得改,{wrong} 个算错");
        assert!(wrong > 0, "not caught: {name}");
        rows.push(format!(
            "{{\"mistake\":{name:?},\"programs_changed\":{spoiled},\"programs_wrong\":{wrong}}}"
        ));
    }
    format!(
        "\"checked\":{{\"random_programs\":{PROGRAMS},\"wrong\":{none},\"tolerance\":1e-4,\"planted\":[\n{}]}}",
        rows.join(",\n")
    )
}
