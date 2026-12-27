//! A chain of small steps on many numbers, written back after every step or fused into one kernel. The steps are those
//! of examples/cuda/fuse.cpp, so that film/cuda/*/fuse.json can be laid beside it.

use crate::Limits;
use crate::bench::Bench;
use crate::chip::{Kernel, Memory, numbers, numbers_mut};
use crate::send::{Command, Lab, send};
use std::cell::Cell;
use std::time::Instant;

/// A line of Metal, the same on the CPU, and how many additions, multiplications and so on it is.
type Step = (&'static str, fn(f32) -> f32, usize);
const STEPS: [Step; 16] = [
    ("y * 1.5f + 0.25f", |y| y * 1.5 + 0.25, 2),
    ("y > 0 ? y : 0.1f * y", |y| if y > 0.0 { y } else { 0.1 * y }, 2),
    ("y * y - 0.5f", |y| y * y - 0.5, 2),
    ("y / (1 + abs(y))", |y| y / (1.0 + y.abs()), 3),
    ("y * -0.75f + 0.5f", |y| y * -0.75 + 0.5, 2),
    ("max(y, -0.4f)", |y| y.max(-0.4), 1),
    ("y * (1 - 0.3f * y)", |y| y * (1.0 - 0.3 * y), 3),
    ("y / (1.5f + abs(y))", |y| y / (1.5 + y.abs()), 3),
    ("y * 1.25f - 0.125f", |y| y * 1.25 - 0.125, 2),
    ("y > 0 ? 0.9f * y : y", |y| if y > 0.0 { 0.9 * y } else { y }, 2),
    ("0.6f - y * y", |y| 0.6 - y * y, 2),
    ("y / (2 + abs(y))", |y| y / (2.0 + y.abs()), 3),
    ("y * -1.5f + 0.375f", |y| y * -1.5 + 0.375, 2),
    ("min(y, 0.45f)", |y| y.min(0.45), 1),
    ("y * (1 + 0.2f * y)", |y| y * (1.0 + 0.2 * y), 3),
    ("y / (1.25f + abs(y))", |y| y / (1.25 + y.abs()), 3),
];
const LENGTHS: [usize; 5] = [1, 2, 4, 8, 16];

/// One kernel for some of the steps. The system remembers kernels it has compiled, even for the next program: a name
/// that was never used before makes every compilation a first one.
fn source(steps: &[Step], name: &str) -> String {
    let lines: String = steps.iter().map(|step| format!("    y = {};\n", step.0)).collect();
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\nkernel void {name}(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],\n                 uint i [[thread_position_in_grid]]) {{\n    float y = x[i];\n{lines}    out[i] = y;\n}}\n"
    )
}

thread_local! { static NUMBER: Cell<u64> = const { Cell::new(0) }; }

fn new_name() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    NUMBER.set(NUMBER.get() + 1);
    format!("chain_{now}_{}", NUMBER.get())
}

fn kernels(lab: &Lab, steps: usize, fused: bool) -> Vec<Kernel> {
    let pieces = STEPS[..steps].chunks(if fused { steps } else { 1 });
    let build = |piece: &[Step]| {
        let name = new_name();
        lab.chip.kernel(&source(piece, &name), &name, &[]).unwrap()
    };
    pieces.map(build).collect()
}

/// Two blocks of memory take turns, as if every result had memory of its own.
fn commands<'a>(kernels: &[Kernel], x: &'a Memory, turns: [&'a Memory; 2], n: usize) -> Vec<Command<'a>> {
    let mut from = x;
    let mut all = vec![];
    for (i, kernel) in kernels.iter().enumerate() {
        let to = turns[i % 2];
        all.push(Command {
            kernel: kernel.clone(),
            memory: vec![from, to],
            params: vec![0],
            grid: [n, 1, 1],
            group: [32, 1, 1],
            shared: [0; 2],
        });
        from = to;
    }
    all
}

fn first(i: usize) -> f32 {
    (i * 7919 % 2003) as f32 / 1001.5 - 1.0
}

fn right(result: &[f32], steps: usize) -> bool {
    let some = (0..1000).map(|s| s * 1_000_003 % result.len());
    some.into_iter().all(|i| {
        let y = STEPS[..steps].iter().fold(first(i), |y, step| step.1(y));
        (result[i] - y).abs() <= 1e-5
    })
}

/// Another size: other rows of the ladder, the same words.
pub fn ladder(bench: &Bench, limits: &Limits) -> String {
    let lab = Lab::new(bench.chip);
    let mut rows = vec![format!(
        "{{\"what\":\"generated source for 4 steps\",\"source\":{:?}}}",
        source(&STEPS[..4], "fused")
    )];
    for n in [1usize << 20, 1 << 24, 1 << 28] {
        let mut x = bench.chip.memory(4 * n);
        numbers_mut::<f32>(&mut x).iter_mut().enumerate().for_each(|(i, x)| *x = first(i));
        let turns = [bench.chip.memory(4 * n), bench.chip.memory(4 * n)];
        let times = ((1usize << 26) / n).max(1);
        for steps in LENGTHS {
            let mut medians = [0.0; 2];
            for fused in [false, true] {
                let way = if fused { "fused" } else { "step by step" };
                let built = kernels(&lab, steps, fused);
                let once = commands(&built, &x, [&turns[0], &turns[1]], n);
                let all: Vec<&Command> = (0..times).flat_map(|_| &once).collect();
                let time =
                    bench.time(&format!("{n} {steps} {way}"), || send(&lab.queue, &all) * 1e3 / times as f64);
                send(&lab.queue, &once.iter().collect::<Vec<_>>());
                assert!(right(numbers(&turns[(built.len() - 1) % 2]), steps), "{way}, {steps} steps");
                medians[usize::from(fused)] = time.ms;
                let mut compile = vec![];
                for _ in 0..11 {
                    let clock = Instant::now();
                    kernels(&lab, steps, fused);
                    compile.push(clock.elapsed().as_secs_f64() * 1e3);
                }
                compile.sort_by(f64::total_cmp);
                let moved = 8 * n * built.len();
                let operations: usize = STEPS[..steps].iter().map(|step| step.2).sum();
                let least = [8.0 * n as f64 / limits.read, (operations * n) as f64 / limits.compute]
                    .map(|ns| ns / 1e6);
                let saved = medians[0] - medians[1];
                // Only where the difference is more than the scatter of the runs.
                let pays = if fused && saved > 0.05 * medians[0] {
                    format!("\"runs_until_compiling_pays\":{:.1},", compile[5] / saved)
                } else {
                    String::new()
                };
                println!(
                    "  {n:>9} 个数,{steps:>2} 步,{way:<12} {:>9.4} 毫秒,每秒搬 {:>5.1} GB,编译 {:.1} 毫秒 {pays}",
                    time.ms,
                    moved as f64 / time.ms / 1e6,
                    compile[5]
                );
                rows.push(format!(
                    "{{\"what\":\"chain\",\"way\":{way:?},\"steps\":{steps},\"numbers\":{n},\"moved_bytes\":{moved},\"gb_per_s\":{:.1},\"moving_once_at_least_ms\":{:.5},\"computing_at_least_ms\":{:.5},\"median_compile_ms\":{:.3},\"compile_ms\":{compile:.3?},{pays}{}}}",
                    moved as f64 / time.ms / 1e6, least[0], least[1], compile[5], time.json
                ));
            }
        }
    }
    rows.join(",\n")
}

/// The same four steps on fewer and fewer numbers: what is left is the start and the end of a command.
pub fn tiny(bench: &Bench, _: &Limits) -> String {
    let lab = Lab::new(bench.chip);
    let nothing = lab.kernel("kernel void nothing(uint i [[thread_position_in_grid]]) {}\n", "nothing", &[]);
    let memory: Vec<Memory> = (0..3).map(|_| bench.chip.memory(4 << 20)).collect();
    let rounds = 200;
    let mut rows = vec![];
    let mut row = |name: &str, n: usize, all: &[Command]| {
        let all: Vec<&Command> = (0..rounds).flat_map(|_| all).collect();
        let time = bench.time(&format!("{name} {n}"), || send(&lab.queue, &all) * 1e3);
        let [round, each] = [rounds, all.len()].map(|count| time.ms * 1e3 / count as f64);
        println!("  {n:>8} 个数  {name:<14} 四步 {round:>8.2} 微秒,一条命令 {each:.2} 微秒");
        rows.push(format!("{{\"way\":{name:?},\"numbers\":{n},\"commands\":{},\"microseconds_for_all_steps\":{round:.3},\"microseconds_for_a_command\":{each:.3},{}}}", all.len(), time.json));
    };
    let empty = || Command {
        kernel: nothing.clone(),
        memory: vec![],
        params: vec![0],
        grid: [1, 1, 1],
        group: [1, 1, 1],
        shared: [0; 2],
    };
    row("nothing", 1, &[empty(), empty(), empty(), empty()]);
    for n in [1, 32, 1024, 4096, 16_384, 65_536, 262_144, 1 << 20] {
        for (name, fused) in [("step by step", false), ("fused", true)] {
            row(name, n, &commands(&kernels(&lab, 4, fused), &memory[0], [&memory[1], &memory[2]], n));
        }
    }
    rows.join(",\n")
}
