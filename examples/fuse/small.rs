//! Where a kernel by hand may be better: a norm shared by more threads, a question normed and turned in one go, and the
//! gate of the feed-forward step together with its two products. All with the sizes of Qwen3-0.6B while it writes.

use crate::Limits;
use crate::bench::Bench;
use crate::chip::{Kernel, Memory};
use crate::send::{Command, Lab, send};

const LAYERS: usize = 28;
const SMALL: &str = include_str!("small.metal");
const KERNELS: &str = concat!(include_str!("../../src/kernels.metal"), include_str!("../../src/four.metal"));
const BY_HAND: &str =
    concat!(include_str!("../../src/kernels.metal"), include_str!("../../src/by_hand.metal"));

fn command<'a>(
    kernel: &Kernel,
    memory: &[&'a Memory],
    params: &[u32],
    threads: usize,
    group: usize,
) -> Command<'a> {
    let (grid, group) = ([threads, 1, 1], [group, 1, 1]);
    Command {
        kernel: kernel.clone(),
        memory: memory.to_vec(),
        params: params.to_vec(),
        grid,
        group,
        shared: [128, 0],
    }
}

pub fn small(bench: &Bench, _: &Limits) -> String {
    let lab = Lab::new(bench.chip);
    let mut rows = vec![];
    let mut row = |what: &str, way: &str, commands: &[Command]| {
        let all: Vec<&Command> = (0..4).flat_map(|_| commands).collect();
        let time = bench.time(&format!("{what} {way}"), || send(&lab.queue, &all) * 1e3 / 4.0);
        println!("  {what:<14} {way:<44} {:>3} 条 {:>8.4} 毫秒", commands.len(), time.ms);
        rows.push(format!(
            "{{\"what\":{what:?},\"way\":{way:?},\"commands\":{},{}}}",
            commands.len(),
            time.json
        ));
    };
    let memory = |numbers: usize| bench.chip.memory(4 * numbers);

    // add, norm, weigh: two for every layer and one at the end, each needs the result of the one before.
    let x: Vec<Memory> = (0..58).map(|_| memory(1024)).collect();
    let (other, weight, even, h) = (memory(1024), memory(1024), memory(1024), memory(1024));
    let engine = |name: &str| lab.kernel(KERNELS, name, &[]);
    let (add, norm, multiply) = (engine("add"), engine("rmsnorm"), engine("multiply"));
    let three: Vec<Command> = (0..57)
        .flat_map(|i| {
            [
                command(&add, &[&x[i], &other, &x[i + 1]], &[0], 1024, 32),
                command(&norm, &[&x[i + 1], &even], &[1024, 1e-6f32.to_bits()], 1, 32),
                command(&multiply, &[&even, &weight, &h], &[1024], 1024, 32),
            ]
        })
        .collect();
    row("add norm weigh", "three commands, one thread for the norm", &three);
    for groups in [1, 2, 4, 8, 16, 32] {
        let kernel = lab.kernel(SMALL, "norm_groups", &[("GROUPS", groups.to_string())]);
        let one: Vec<Command> = (0..57)
            .map(|i| {
                command(&kernel, &[&x[i], &other, &weight, &x[i + 1], &h], &[1024], 32 * groups, 32 * groups)
            })
            .collect();
        row("add norm weigh", &format!("one command, {} threads", 32 * groups), &one);
    }

    // The questions, 16 rows of 128 numbers.
    let (q, turned) = (memory(2048), memory(2048));
    let rotate = engine("rotate");
    let norm_weigh = lab.kernel(SMALL, "norm_weigh", &[("GROUPS", "2".to_string())]);
    let by_hand = lab.kernel(BY_HAND, "norm_turn", &[]);
    let two: Vec<Command> = (0..LAYERS)
        .flat_map(|_| {
            [
                command(&norm_weigh, &[&q, &weight, &even], &[128], 16 * 64, 64),
                command(&rotate, &[&even, &weight, &turned], &[1, 128, 1.0f32.to_bits()], 2048, 32),
            ]
        })
        .collect();
    row("norm and turn", "the compiler's kernel, then rotate", &two);
    let one: Vec<Command> = (0..LAYERS)
        .map(|_| command(&by_hand, &[&q, &weight, &weight, &turned], &[1, 128], 16 * 32, 32))
        .collect();
    row("norm and turn", "one kernel by hand", &one);

    // The gate: 4-bit weights, 3,072 x 1,024, fresh ones for every layer.
    let weights: Vec<Memory> =
        (0..2 * LAYERS).map(|_| bench.chip.memory(nano_tensa::four::bytes(3072, 1024))).collect();
    let (gate, up, y) = (memory(3072), memory(3072), memory(3072));
    let product = engine("matmul_four");
    let weigh = lab.kernel(SMALL, "gate_weigh", &[("GROUPS", "1".to_string())]);
    let both = lab.kernel(SMALL, "gate_four", &[("GROUPS", "1".to_string())]);
    let sizes = [1, 3072, 1024, 1024, 1, 1024, 1, 1024, 3072 * 1024];
    let three: Vec<Command> = (0..LAYERS)
        .flat_map(|i| {
            [
                command(&product, &[&h, &weights[2 * i], &gate], &sizes, 32 * 3072, 32),
                command(&product, &[&h, &weights[2 * i + 1], &up], &sizes, 32 * 3072, 32),
                command(&weigh, &[&gate, &up, &y], &[0], 3072, 32),
            ]
        })
        .collect();
    row("gate", "two products, then silu and multiply", &three);
    let one: Vec<Command> = (0..LAYERS)
        .map(|i| {
            command(&both, &[&h, &weights[2 * i], &weights[2 * i + 1], &y], &[3072, 1024], 32 * 3072, 32)
        })
        .collect();
    row("gate", "one kernel by hand", &one);
    rows.join(",\n")
}
