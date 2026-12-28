//! Fusing: several small steps become one kernel, so that nothing between them goes back to memory.
//!
//! Commands wait on a list until somebody wants to see a result. Then `plan` reads the list once more and puts
//! neighbours together, `source` writes the kernel for them, and gpu.rs compiles it and keeps it for the next time.

use crate::dice::DROP;
use crate::gpu::{Command, Tensor};
use crate::product::GROUP;
use std::collections::HashMap;

/// How far to go. All but the last are kept to check it and to compare with it.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub enum Fuse {
    /// Send every command at once, as in the first ten episodes.
    Off,
    /// Let the compiler write the kernels, but one for every step.
    Alone,
    /// Put steps together.
    Chains,
    /// And use the kernels of by_hand.metal where the compiler cannot do as well.
    Best,
}

/// The small steps: one number of the result from one number of every input, called A and B. Some need a sum over
/// the whole row first: S is the first one, T the second. E is the floor of a norm, D the
/// dice of drop.metal, i the place of the number.
const STEPS: [(&str, &[&str], &str); 9] = [
    ("add", &[], "A + B"),
    ("multiply", &[], "A * B"),
    ("relu", &[], "max(A, 0.0f)"),
    ("relu_back", &[], "A > 0 ? B : 0"),
    ("silu", &[], "A / (1 + exp(-A))"),
    ("silu_back", &[], "B / (1 + exp(-A)) * (1 + A - A / (1 + exp(-A)))"),
    ("rmsnorm", &["A * A"], "A * rsqrt(S / cols + E)"),
    ("rmsnorm_back", &["A * A", "A * B"], "rsqrt(S / cols + E) * (B - A * T / (S + E * cols))"),
    ("drop", &[], "keep_or_drop(A, D, i)"),
];

/// Metal hands a kernel at most 31 blocks of memory.
const MOST: usize = 31;

/// The place of a kernel among the small steps, if it is one.
pub fn step(name: &str) -> Option<usize> {
    STEPS.iter().position(|step| step.0 == name)
}

fn has_sum(step: usize) -> bool {
    !STEPS[step].1.is_empty()
}

/// Where a step finds a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum From {
    /// Step number n of the same kernel has just made it.
    Step(usize),
    /// In block number n of the memory, at the place of the thread.
    Memory(usize),
    /// In block number n, which is a single row that all rows share.
    Row(usize),
}

/// What a norm adds to the mean of the squares, as the bits of a float: only then can two shapes be compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Floor(pub u32);

impl Default for Floor {
    fn default() -> Floor {
        Floor(1e-6f32.to_bits())
    }
}

/// The floor of a command, if it is a norm.
fn floor(command: &Command) -> Option<Floor> {
    has_sum(command.step?).then(|| command.params.get(1).map_or(Floor::default(), |&bits| Floor(bits)))
}

/// All that the text of a kernel depends on. Two groups with the same shape share one kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Shape {
    /// The step, and where its inputs come from.
    pub steps: Vec<(usize, Vec<From>)>,
    /// The steps whose results go to memory.
    pub written: Vec<usize>,
    /// Numbers in a row; 0 if the kernel does not care.
    pub cols: usize,
    pub floor: Floor,
}

impl Shape {
    /// Such as add+rmsnorm+multiply.
    pub fn name(&self) -> String {
        self.steps.iter().map(|(step, _)| STEPS[*step].0).collect::<Vec<_>>().join("+")
    }

    /// How many sums over a row does it need?
    pub fn sums(&self) -> usize {
        sums(self).len()
    }

    /// Must the kernel know how long a row is? Only then does the length belong to the shape.
    pub fn needs_cols(&self) -> bool {
        // It adds up a row, or finds its place in a row that all rows share.
        let shares_a_row = self.steps.iter().flat_map(|step| &step.1).any(|x| matches!(x, From::Row(_)));
        self.sums() > 0 || shares_a_row
    }

    /// Without a sum there is a thread for every number. With one, this many SIMD groups walk along a row together:
    /// a single thread would be alone with a thousand numbers while the rest of the GPU waits.
    pub fn groups(&self) -> usize {
        (self.cols / 64).clamp(1, 16)
    }
}

/// Steps that will become one kernel.
#[derive(Default)]
pub struct Group {
    commands: Vec<Command>,
    /// Which of the results are known only after the sums.
    late: Vec<bool>,
}

/// The rows and columns of the result, which is always the last tensor.
fn size(command: &Command) -> [usize; 2] {
    let result = command.result();
    [result.len() / result.shape[2], result.shape[2]]
}

impl Group {
    /// The step of this group that made a tensor.
    fn maker(&self, tensor: &Tensor) -> Option<usize> {
        self.commands.iter().position(|command| command.result().is(tensor))
    }

    fn is_late(&self, command: &Command) -> bool {
        command.inputs().iter().filter_map(|x| self.maker(x)).any(|maker| self.late[maker])
    }

    /// May this step join?
    pub fn takes(&self, next: &Command) -> bool {
        let tensors: usize = self.commands.iter().map(|command| command.tensors.len()).sum();
        let sums = has_sum(next.step.unwrap());
        // 0. One kernel has one floor.
        if sums && self.commands.iter().filter_map(floor).any(|x| Some(x) != floor(next)) {
            return false;
        }
        // 1. Only the same shape walks together.
        size(&self.commands[0]) == size(next)
            // 2. A sum is ready when the whole row has been read. A second sum over what came out of the first
            // would have to read the row again: that is another kernel.
            && !(sums && self.is_late(next))
            // Nobody may write where another step of the group still reads.
            && !self.holds(next.result())
            && tensors + next.tensors.len() <= MOST
    }

    pub fn push(&mut self, next: Command) {
        self.late.push(self.is_late(&next) || has_sum(next.step.unwrap()));
        self.commands.push(next);
    }

    fn holds(&self, tensor: &Tensor) -> bool {
        self.commands.iter().flat_map(|command| &command.tensors).any(|x| x.is(tensor))
    }

    fn touches(&self, other: &Command) -> bool {
        other.tensors.iter().any(|tensor| self.holds(tensor))
    }

    /// Norm, weight, and now a turn: that is a question or a key while writing, and by_hand.metal has a kernel for
    /// all three. In training the results in between are needed again on the way back.
    fn becomes_norm_turn(&self, next: &Command) -> bool {
        let [norm, weigh] = &self.commands[..] else { return false };
        next.kernel == "rotate"
            && [&norm.kernel, &weigh.kernel] == ["rmsnorm", "multiply"]
            && weigh.inputs()[0].is(norm.result())
            && next.inputs()[0].is(weigh.result())
            && floor(norm) == Some(Floor::default())
            && [norm, weigh].iter().all(|command| command.result().holders() == 2)
    }

    fn norm_turn(self, turn: Command) -> Command {
        let rows = turn.grid[0] / turn.params[1] as usize;
        Command {
            kernel: "norm_turn".into(),
            step: None,
            tensors: [&self.commands[0], &self.commands[1], &turn]
                .map(|command| command.inputs().last().unwrap().clone())
                .into_iter()
                .chain([turn.result().clone()])
                .collect(),
            params: turn.params[..2].to_vec(),
            grid: [rows * GROUP, 1, 1],
            group: [GROUP, 1, 1],
            shared: vec![],
        }
    }

    /// The steps whose results must go to memory.
    pub fn written(&self) -> Vec<usize> {
        let needed = |n: &usize| {
            let result = self.commands[*n].result();
            // 3. Whoever still needs a result holds on to it. If more hands hold it than there are in this group,
            // it must be written.
            let here =
                self.commands.iter().flat_map(|command| &command.tensors).filter(|x| x.is(result)).count();
            result.holders() > here
        };
        (0..self.commands.len()).filter(needed).collect()
    }

    /// Settle what comes from where. Returns the memory in the order of the shape: first
    /// everything that is read, then everything that is written.
    pub fn finish(&self) -> (Shape, Vec<Tensor>) {
        let [rows, cols] = size(&self.commands[0]);
        let (mut shape, mut memory) = (Shape::default(), Vec::<Tensor>::new());
        for command in &self.commands {
            let mut from = |x: &Tensor| {
                if let Some(maker) = self.maker(x) {
                    return From::Step(maker);
                }
                let at = memory.iter().position(|y| y.is(x)).unwrap_or(memory.len());
                if at == memory.len() {
                    memory.push(x.clone());
                }
                if x.len() == rows * cols { From::Memory(at) } else { From::Row(at) }
            };
            shape.steps.push((command.step.unwrap(), command.inputs().iter().map(&mut from).collect()));
        }
        shape.floor = self.commands.iter().find_map(floor).unwrap_or_default();
        shape.written = self.written();
        if shape.needs_cols() {
            shape.cols = cols;
        }
        memory.extend(shape.written.iter().map(|&n| self.commands[n].result().clone()));
        (shape, memory)
    }
}

/// The kernels that were made so far, each under its shape.
pub struct Shelf<K>(pub HashMap<Shape, K>);

impl<K: Clone> Shelf<K> {
    /// The kernel for a shape: from the shelf, or made now and kept for the next time.
    pub fn get(&mut self, shape: &Shape, make: impl FnOnce(&Shape) -> K) -> K {
        if let Some(kernel) = self.0.get(shape) {
            return kernel.clone();
        }
        let kernel = make(shape);
        self.0.insert(shape.clone(), kernel.clone());
        kernel
    }
}

/// What goes to the GPU: a command as it was, or a group that has become one.
pub enum Work {
    One(Command),
    Fused { shape: Shape, memory: Vec<Tensor>, size: [usize; 2] },
}

/// Read the list once more. One group is open at a time; steps join it as long as they may. Every other command
/// goes ahead of the open group, unless both touch the same memory: then the group is closed and goes first.
pub fn plan(list: Vec<Command>, how: Fuse) -> Vec<Work> {
    let mut plan = vec![];
    let mut open = Group::default();
    let close = |open: &mut Group, plan: &mut Vec<Work>| {
        let group = std::mem::take(open);
        if !group.commands.is_empty() {
            let (shape, memory) = group.finish();
            // Nobody needs any of it: nothing to do.
            if !shape.written.is_empty() {
                plan.push(Work::Fused { shape, memory, size: size(&group.commands[0]) });
            }
        }
    };
    for mut next in list {
        if how == Fuse::Best && open.becomes_norm_turn(&next) {
            next = std::mem::take(&mut open).norm_turn(next);
        }
        // A step that writes over its own input stays alone: in a group, its result and its input would be one name.
        let in_place = next.inputs().iter().any(|x| x.is(next.result()));
        if next.step.is_some() && !in_place && how > Fuse::Off {
            if !open.commands.is_empty() && (how == Fuse::Alone || !open.takes(&next)) {
                close(&mut open, &mut plan);
            }
            open.push(next);
        } else {
            if open.touches(&next) {
                close(&mut open, &mut plan);
            }
            plan.push(Work::One(next));
        }
    }
    close(&mut open, &mut plan);
    plan
}

/// Put the names of the numbers in place of A and B, and the names of the sums of step n in place of S and T.
pub fn fill(text: &str, n: usize, from: &[From]) -> String {
    let name = |x: From| match x {
        From::Step(n) => format!("v{n}"),
        From::Memory(n) => format!("m{n}[i]"),
        From::Row(n) => format!("m{n}[c]"),
    };
    let word = |letter: char| match letter {
        'A' => name(from[0]),
        'B' => name(from[1]),
        'S' => format!("s{n}"),
        'T' => format!("t{n}"),
        _ => letter.to_string(),
    };
    text.chars().map(word).collect()
}

/// The text of step n of a shape, with every name in its place.
fn formula(shape: &Shape, n: usize, text: &str) -> String {
    let from = &shape.steps[n].1;
    let text = fill(text, n, from).replace('E', &format!("{:?}f", f32::from_bits(shape.floor.0)));
    match from[..] {
        // Not a number of a row, but the memory itself.
        [_, From::Memory(dice) | From::Row(dice)] => text.replace('D', &format!("m{dice}")),
        _ => text,
    }
}

/// The sums of a kernel: what each is called, and what it adds up. Step 2 has s2 and perhaps t2.
fn sums(shape: &Shape) -> Vec<(String, String)> {
    let mut sums = vec![];
    for (n, (step, _)) in shape.steps.iter().enumerate() {
        for (letter, text) in ["s", "t"].iter().zip(STEPS[*step].1) {
            sums.push((format!("{letter}{n}"), formula(shape, n, text)));
        }
    }
    sums
}

/// The steps that do not have to wait for a sum.
pub fn early(shape: &Shape) -> Vec<usize> {
    let mut early = vec![];
    for (n, (step, from)) in shape.steps.iter().enumerate() {
        let ready = |x: &From| if let From::Step(n) = x { early.contains(n) } else { true };
        if !has_sum(*step) && from.iter().all(ready) {
            early.push(n);
        }
    }
    early
}

/// The kernel for a shape, in Metal: `m` is memory to read, `y` memory to write, `v` a number on its way.
pub fn source(shape: &Shape) -> String {
    let inputs = shape.steps.iter().flat_map(|step| &step.1);
    let read = inputs.map(|x| if let From::Memory(n) | From::Row(n) = x { n + 1 } else { 0 }).max().unwrap();
    let mut places: Vec<String> = (0..read).map(|n| format!("device const float* m{n}")).collect();
    places.extend(shape.written.iter().map(|n| format!("device float* y{n}")));
    let places: Vec<String> =
        places.iter().enumerate().map(|(n, place)| format!("{place} [[buffer({n})]]")).collect();
    let drops = shape.steps.iter().any(|(step, _)| STEPS[*step].0 == "drop");
    let start = if drops { DROP } else { "#include <metal_stdlib>\nusing namespace metal;\n" };
    let head = format!("{start}kernel void fused({}", places.join(",\n                  "));
    let line = |n: usize| format!("float v{n} = {};", formula(shape, n, STEPS[shape.steps[n].0].2));
    let writes = shape.written.iter().map(|n| format!("y{n}[i] = v{n};"));
    let all: Vec<String> = (0..shape.steps.len()).map(line).chain(writes).collect();
    let (cols, sums) = (shape.cols, sums(shape));
    if sums.is_empty() {
        let col = if cols > 0 { format!("uint c = i % {cols};\n    ") } else { String::new() };
        let all = all.join("\n    ");
        return format!(
            "{head},\n                  uint i [[thread_position_in_grid]]) {{\n    {col}{all}\n}}\n"
        );
    }
    // The threads of a threadgroup share a row. They walk along it twice: first to add up, then to write.
    let (count, groups) = (sums.len(), shape.groups());
    let each = |text: &dyn Fn(usize, &str, &str) -> String| -> String {
        sums.iter().enumerate().map(|(at, (sum, what))| text(at, sum, what)).collect()
    };
    let start = each(&|_, sum, _| format!("    float {sum} = 0;\n"));
    let hand_in = each(&|at, sum, _| format!("    parts[group * {count} + {at}] = simd_sum({sum});\n"));
    let together = each(&|at, sum, _| {
        format!(
            "    {sum} = 0;\n    for (uint g = 0; g < {groups}; g++) {sum} += parts[g * {count} + {at}];\n"
        )
    });
    let mut first: Vec<String> = early(shape).into_iter().map(line).collect();
    first.extend(sums.iter().map(|(sum, what)| format!("{sum} += {what};")));
    let walk = |lines: Vec<String>| {
        let threads = groups * GROUP;
        let lines = lines.join("\n        ");
        format!(
            "    for (uint c = at; c < cols; c += {threads}) {{\n        uint i = row * cols + c;\n        {lines}\n    }}\n"
        )
    };
    format!(
        "{head},
                  threadgroup float* parts [[threadgroup(0)]],
                  uint row [[threadgroup_position_in_grid]], uint at [[thread_index_in_threadgroup]],
                  uint group [[simdgroup_index_in_threadgroup]]) {{
    const uint cols = {cols};
{start}{}{hand_in}    threadgroup_barrier(mem_flags::mem_threadgroup);
{together}{}}}
",
        walk(first),
        walk(all)
    )
}
