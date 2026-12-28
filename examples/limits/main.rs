//! The two limits of this chip: how fast it can multiply and add, and how fast it can move bytes.
//! Also who does the work (threads, SIMD groups, threadgroups), and which limit stops which kernel.
//!
//!   cargo run --release --example limits            # everything
//!   cargo run --release --example limits -- both    # only the blocks named here
//!
//! What is measured goes to out/limits/; film/limits.json is all of it together. Starting the program again
//! repeats only the measurements that have not had a good moment yet. After a change of the kernels, delete
//! out/limits/ first.
//!
//! Every measurement waits for a moment when other programs leave the GPU alone and the chip runs at its
//! usual pace. If that moment does not come, the measurement is taken anyway and marked, and the block it
//! is in is provisional.

mod chip;
mod idle;

use chip::{Chip, Kernel, Memory, Spread, numbers, numbers_mut};
use idle::{Note, Quiet};
use objc2_metal::{MTLComputePipelineState, MTLDevice};
use std::process::Command;
use std::time::Duration;

const SHADERS: &str = include_str!("limits.metal");
const MATRIX: &str = include_str!("matrix.metal");
const WARM_UP: usize = 5;
const RUNS: usize = 15;
/// How long to wait for a good moment: for one measurement, and for all of them together. After that a
/// measurement is taken as it is.
const PATIENCE: [Duration; 2] = [Duration::from_secs(5), Duration::from_secs(8 * 60)];

const KB: usize = 1 << 10;
const GB: usize = 1 << 30;
/// Every walk along the memory reads (or writes) this much, however small the memory is.
const TRAFFIC: usize = 8 * GB;
const WALKERS: usize = 1 << 17;
/// A SIMD group takes 4 KB in one step: 32 threads, 8 times 16 bytes each.
const STEP: usize = 4 * KB;
/// From Apple's technical specifications: https://www.apple.com/macbook-pro/specs/
const PUBLISHED_GBS: f64 = 307.0;

/// The parameters of a walk, as the shader sees them.
#[repr(C)]
struct Walk {
    size: u32,
    steps: u32,
    apart: u32,
    seed: f32,
}

type Work<'a> = &'a dyn Fn(&Chip) -> String;

fn main() -> std::io::Result<()> {
    let wanted: Vec<String> = std::env::args().skip(1).collect();
    let chip = Chip::new(Quiet::new(PATIENCE[0], PATIENCE[1], &[]));
    let blocks: [(&str, Work); 11] = [
        ("chip", &describe),
        ("engine_ceiling", &engine_ceiling),
        ("shader_fp32", &|chip| shader_cores(chip, "float")),
        ("shader_fp16", &|chip| shader_cores(chip, "half")),
        ("matrix_units", &matrix_units),
        ("read", &|chip| moving(chip, "read")),
        ("write", &|chip| moving(chip, "write")),
        ("copy", &|chip| moving(chip, "copy")),
        ("threads", &threads),
        ("near_and_far", &near_and_far),
        ("both", &both),
    ];
    let path = |name| format!("out/limits/{name}/block.json");
    for (name, work) in &blocks {
        if wanted.is_empty() || wanted.iter().any(|w| w == name) {
            println!("\n{name}");
            std::fs::create_dir_all(format!("out/limits/{name}"))?;
            chip.start_block(name);
            std::fs::write(path(name), format!("\"{name}\":{}", block(&chip, *work)))?;
        }
    }
    let parts: std::io::Result<Vec<String>> =
        blocks.iter().map(|(name, _)| std::fs::read_to_string(path(name))).collect();
    let Ok(parts) = parts else {
        println!("\nsome blocks are still missing: film/limits.json is not written");
        return Ok(());
    };
    let head = format!(
        "\"machine\":{:?},\"macos\":{:?},\"power\":{:?},\"warm_up_runs\":{WARM_UP},\n\
         \"published_gigabytes_per_second\":{PUBLISHED_GBS},\"published_at\":\"https://www.apple.com/macbook-pro/specs/\"",
        chip.device.name().to_string(),
        shell("sw_vers -productVersion"),
        shell("pmset -g batt | head -1"),
    );
    std::fs::write("film/limits.json", format!("{{{head},\n{}\n}}\n", parts.join(",\n")))
}

fn shell(command: &str) -> String {
    let out = Command::new("sh").args(["-c", command]).output().unwrap();
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

/// One block of the file. It is provisional if any measurement in it is.
fn block(chip: &Chip, work: Work) -> String {
    let (before, pace) = (idle::processor(), chip.pace());
    let result = work(chip);
    let failed = ["\"disturbed\":true", "\"full_pace\":false"];
    let provisional = failed.iter().any(|check| result.contains(check));
    let after = idle::processor();
    format!(
        "{{\"date\":{:?},\"provisional\":{provisional},\"others_allowed_percent\":{},\"pace_before_after\":[{pace:.0},{:.0}],\"processor_busy_percent_before_after\":[{before:.0},{after:.0}],\n{result}}}",
        shell("date '+%Y-%m-%d %H:%M'"),
        idle::ALLOWED,
        chip.pace()
    )
}

// ---------- numbers from several runs ----------

struct Runs {
    speeds: Vec<f64>,
    note: Note,
    /// Measured just now, so that the memory still holds the results; not taken from an earlier try.
    fresh: bool,
}

/// What `Chip::pace` says when this chip runs freely, in GFLOPS: the same digits every time, while the
/// ruler of episode 1 gives 7,322. A chip that is hot or saving power is slower than that, and what it
/// does then is not its limit.
const USUAL_PACE: f64 = 6970.0;

fn fit(chip: &Chip) -> bool {
    chip.pace() > 0.95 * USUAL_PACE
}

/// Do the runs agree? The middle one must be within 2 % of the best.
fn agree(speeds: &[f64]) -> bool {
    let mut sorted = speeds.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2] > 0.98 * sorted[sorted.len() - 1]
}

/// One measurement: several runs, sorted from slow to fast. The best conditions so far are kept in
/// out/limits/, so starting the program again repeats only what has not had a good moment yet. Which try
/// is kept depends on the conditions alone, never on the speeds.
fn measure(chip: &Chip, work: impl FnMut() -> Vec<f64>) -> Runs {
    let path = chip.next_place();
    let old = std::fs::read_to_string(&path).ok().map(|text| read_runs(&text));
    if let Some(old) = &old
        && old.note.badness() == 0.0
    {
        return Runs { speeds: old.speeds.clone(), note: old.note.clone(), fresh: false };
    }
    let (mut speeds, note) = chip.quiet.moment(|| fit(chip), work, |speeds| agree(speeds));
    speeds.sort_by(f64::total_cmp);
    match old {
        Some(old) if old.note.badness() <= note.badness() => old,
        _ => {
            let Note { others: [before, during, after], attempts, disturbed, fit, steady } = &note;
            let runs: Vec<String> = speeds.iter().map(f64::to_string).collect();
            let text = format!(
                "{before} {during} {after} {attempts} {disturbed} {fit} {steady}\n{}\n",
                runs.join(" ")
            );
            std::fs::write(path, text).unwrap();
            Runs { speeds, note, fresh: true }
        }
    }
}

fn read_runs(text: &str) -> Runs {
    let (first, second) = text.trim().split_once('\n').unwrap();
    let words: Vec<&str> = first.split(' ').collect();
    let number = |word: &str| word.parse::<f64>().unwrap();
    let note = Note {
        others: [0, 1, 2].map(|i| number(words[i])),
        attempts: words[3].parse().unwrap(),
        disturbed: words[4] == "true",
        fit: words[5] == "true",
        steady: words[6] == "true",
    };
    Runs { speeds: second.split(' ').map(number).collect(), note, fresh: false }
}

/// Warm up and run, all in one good moment. `once` returns a speed.
fn runs(chip: &Chip, warm_up: usize, count: usize, mut once: impl FnMut() -> f64) -> Runs {
    measure(chip, || (0..warm_up + count).map(|_| once()).skip(warm_up).collect())
}

impl Runs {
    fn median(&self) -> f64 {
        self.speeds[self.speeds.len() / 2]
    }

    fn best(&self) -> f64 {
        self.speeds[self.speeds.len() - 1]
    }

    fn json(&self) -> String {
        let all: Vec<String> = self.speeds.iter().map(|speed| format!("{speed:.1}")).collect();
        let Note { others: [before, during, after], attempts, disturbed, fit, steady } = self.note;
        format!(
            "\"median\":{:.1},\"best\":{:.1},\"runs\":[{}],\"others_percent\":[{before:.2},{during:.2},{after:.2}],\"attempts\":{attempts},\"disturbed\":{disturbed},\"full_pace\":{fit},\"steady\":{steady}",
            self.median(),
            self.best(),
            all.join(",")
        )
    }
}

fn near_enough(gpu: f64, cpu: f64, tolerance: f64) {
    assert!((gpu - cpu).abs() <= tolerance * cpu.abs(), "the GPU says {gpu}, the CPU {cpu}");
}

// ---------- the chip ----------

fn describe(chip: &Chip) -> String {
    let kernel = chip.kernel(SHADERS, "whoami", &[]).unwrap();
    let out = chip.memory(4096 * 16);
    chip.run(&kernel, &[&out], &0u32, &Spread { threads: 4096, group: 1024, shared: 0 });
    let seen = numbers::<[u32; 4]>(&out).to_vec();
    assert!(seen.iter().enumerate().all(|(i, t)| t[2] as usize == i % 32 && t[3] as usize == i / 1024));
    // Threadgroups of one thread: what does the thread say then?
    chip.run(&kernel, &[&out], &0u32, &Spread { threads: 4096, group: 1, shared: 0 });
    let alone = numbers::<[u32; 4]>(&out)[1];
    let (group, simd) = (kernel.maxTotalThreadsPerThreadgroup(), kernel.threadExecutionWidth());
    let memory = chip.device.maxThreadgroupMemoryLength();
    println!(
        "  {simd} threads a SIMD group, at most {group} a threadgroup, {memory} bytes of threadgroup memory"
    );
    format!(
        "\"threads_per_simd_group\":{simd},\"seen_by_the_shader\":[{},{}],\"seen_in_a_threadgroup_of_one\":{alone:?},\"most_threads_per_threadgroup\":{group},\"most_threadgroup_memory_bytes\":{memory}",
        seen[0][0], seen[0][1]
    )
}

// ---------- compute ----------

/// The ruler of episode 1, unchanged: src/bench.rs measures it.
fn engine_ceiling(chip: &Chip) -> String {
    let gpu = nano_tensa::gpu::Gpu::new();
    let runs = measure(chip, || nano_tensa::bench::ceiling(&gpu).gflops);
    println!("  {:.0} GFLOPS, best {:.0}", runs.median(), runs.best());
    format!("\"unit\":\"GFLOPS\",{}", runs.json())
}

/// Round to the nearest number that 16 bits can hold (big enough not to be subnormal).
fn to_half(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let step = (x.abs().log2().floor() - 10.0).exp2();
    (x / step).round_ties_even() * step
}

/// What one thread of `chains` must return: the sum over its chains.
fn chains_on_cpu(real: &str, chains: usize, rounds: u32, i: usize) -> f64 {
    let m = 0.999f32 + 1e-9f32 * i as f32;
    let one = |j: usize| {
        let start = (i % 64 + j) as f32;
        if real == "half" {
            let m = to_half(m as f64);
            (0..rounds).fold(start as f64, |x, _| to_half(x * m + m))
        } else {
            (0..rounds).fold(start, |x, _| x.mul_add(m, m)) as f64
        }
    };
    (0..chains).map(one).sum()
}

/// Ordinary shader cores: multiply-adds on registers, with 1 to 32 independent chains a thread.
fn shader_cores(chip: &Chip, real: &str) -> String {
    let threads = 1 << 20;
    let out = chip.memory(threads * 16);
    let spread = Spread { threads, group: 32, shared: 0 };
    let mut rows = vec![];
    for chains in [1, 2, 3, 4, 6, 8, 16, 32] {
        let kernel =
            chip.kernel(SHADERS, "chains", &[("REAL", real), ("CHAINS", &chains.to_string())]).unwrap();
        let rounds = 16384 / chains as u32;
        let seconds = |rounds: u32| chip.run(&kernel, &[&out], &rounds, &spread);
        let operations = |rounds: u32| threads as f64 * rounds as f64 * chains as f64 * 4.0 * 2.0;
        let speeds = runs(chip, WARM_UP, RUNS, || operations(rounds) / seconds(rounds) / 1e9);
        let tolerance = if real == "half" { 5e-3 } else { 1e-3 };
        for i in [0, 1, 77, 500_000, threads - 1].into_iter().filter(|_| speeds.fresh) {
            let gpu = numbers::<[f32; 4]>(&out)[i];
            let cpu = chains_on_cpu(real, chains, rounds, i);
            gpu.iter().for_each(|&x| near_enough(x as f64, cpu, tolerance));
        }
        // If the compiler had found a shortcut, twice the work would not take twice the time.
        let twice = runs(chip, 0, 5, || operations(2 * rounds) / seconds(2 * rounds) / 1e9);
        let ratio = 2.0 * speeds.median() / twice.median();
        println!(
            "  {chains:>2} chains {:>7.0} GFLOPS, best {:.0}, twice the work takes {ratio:.2} times as long",
            speeds.median(),
            speeds.best()
        );
        rows.push(format!(
            "{{\"chains\":{chains},\"numbers_at_once_per_thread\":{},\"twice_the_work_takes\":{ratio:.3},{}}}",
            chains * 4,
            speeds.json()
        ));
    }
    format!("\"unit\":\"GFLOPS\",\"shapes\":[\n{}\n]", rows.join(",\n"))
}

/// The matrix units, through Metal 4's tensor operations, on matrices that stay in registers.
fn matrix_units(chip: &Chip) -> String {
    let simds = 1 << 12;
    let mut rows = vec![];
    for (name, number, sum) in [
        ("FP32", "float", "float"),
        ("FP16", "half", "float"),
        ("BF16", "bfloat", "float"),
        ("INT8", "int8_t", "int"),
    ] {
        // Matrices held in registers may only have sides of 16 or 32, at least one of them 32.
        for [m, n, k] in [[16, 32, 16], [32, 32, 16], [32, 32, 32]] {
            let [rows_, cols, inner] = [m, n, k].map(|n: usize| n.to_string());
            let settings =
                [("IN", number), ("OUT", sum), ("ROWS", &*rows_), ("COLS", &*cols), ("INNER", &*inner)];
            let kernel = chip.kernel(MATRIX, "products", &settings).unwrap();
            let speeds = products(chip, &kernel, [m, n, k], simds, sum == "int");
            println!(
                "  {name} {m}x{k} times {k}x{n}: {:>7.0} GFLOPS, best {:.0}",
                speeds.0.median(),
                speeds.0.best()
            );
            rows.push(format!(
                "{{\"numbers\":\"{name}\",\"sum\":\"{sum}\",\"rows\":{m},\"inner\":{k},\"cols\":{n},\"twice_the_work_takes\":{:.3},{}}}",
                speeds.1, speeds.0.json()
            ));
        }
    }
    format!("\"unit\":\"GFLOPS\",\"shapes\":[\n{}\n]", rows.join(",\n"))
}

fn products(chip: &Chip, kernel: &Kernel, [m, n, k]: [usize; 3], simds: usize, whole: bool) -> (Runs, f64) {
    let out = chip.memory(simds * m * n * 4);
    let rounds = (32 * 32 * 32 * 2048 / (m * n * k)) as u32;
    let spread = Spread { threads: simds * 32, group: 32, shared: 0 };
    let speed = |rounds: u32| {
        let operations = 2.0 * (simds * m * n * k) as f64 * rounds as f64;
        operations / chip.run(kernel, &[&out], &rounds, &spread) / 1e9
    };
    let speeds = runs(chip, WARM_UP, RUNS, || speed(rounds));
    // Every number of every result, against the plain definition.
    let cell = |group: usize, row: usize, col: usize| -> usize {
        (0..k).map(|i| ((i + 2 * row + group) % 3) * ((2 * col + i) % 3)).sum()
    };
    let right: Vec<usize> =
        (0..3 * m * n).map(|at| cell(at / (m * n), at / n % m, at % n) * rounds as usize).collect();
    for at in (0..simds * m * n).filter(|_| speeds.fresh) {
        let gpu = if whole { numbers::<i32>(&out)[at] as f64 } else { numbers::<f32>(&out)[at] as f64 };
        assert_eq!(gpu, right[at % right.len()] as f64, "number {at}");
    }
    let twice = runs(chip, 0, 5, || speed(2 * rounds));
    let ratio = 2.0 * speeds.median() / twice.median();
    (speeds, ratio)
}

// ---------- moving ----------

/// 0, 1, 2 ... 250, 0, 1 ... over 256: numbers below 1 with few digits, so that sums are exact.
fn fill(memory: &mut Memory) {
    numbers_mut::<f32>(memory).iter_mut().enumerate().for_each(|(i, x)| *x = (i % 251) as f32 / 256.0);
}

/// SIMD groups must not all walk the same places at the same time, or a small cache would serve them
/// all. Neighbours start a golden section of the memory apart, which spreads any number evenly.
fn apart(steps: usize) -> u32 {
    (steps as f64 * 0.618_033_988_75).round() as u32 % steps as u32
}

/// How often all SIMD groups together step on each 4 KB of the memory.
fn visits(walk: &Walk) -> Vec<u64> {
    let (count, steps) = (walk.size as usize * 16 / STEP, walk.steps as usize);
    let mut change = vec![0i64; count + 1];
    for group in 0..WALKERS / 32 {
        let from = group * walk.apart as usize % count;
        for (from, to) in [(from, from + steps % count), (0, (from + steps % count).saturating_sub(count))] {
            change[from] += 1;
            change[to.min(count)] -= 1;
        }
        change[0] += (steps / count) as i64;
    }
    let mut now = 0;
    change[..count]
        .iter()
        .map(|c| {
            now += c;
            now as u64
        })
        .collect()
}

/// Read, write or copy memory of every size from 4 KB to 2 GB, always the same number of bytes.
fn moving(chip: &Chip, what: &str) -> String {
    let kernel = chip.kernel(SHADERS, what, &[]).unwrap();
    let largest = 2 * GB;
    let (mut source, mut target) =
        (chip.memory(largest), chip.memory(if what == "read" { WALKERS * 16 } else { largest }));
    fill(&mut source);
    numbers_mut::<f32>(&mut target).fill(-1.0);
    let bytes = TRAFFIC * if what == "copy" { 2 } else { 1 };
    let mut sizes: Vec<usize> =
        (12..31).flat_map(|p| [1usize << p, 3 << (p - 1)]).filter(|s| s % STEP == 0).collect();
    sizes.push(largest);
    let mut rows = vec![];
    for (turn, &size) in sizes.iter().enumerate() {
        let walk = Walk {
            size: (size / 16) as u32,
            steps: (TRAFFIC / (WALKERS / 32) / STEP) as u32,
            apart: apart(size / STEP),
            seed: turn as f32,
        };
        let memory: Vec<&Memory> = if what == "write" { vec![&target] } else { vec![&source, &target] };
        let spread = Spread { threads: WALKERS, group: 32, shared: 0 };
        let speeds =
            runs(chip, WARM_UP, RUNS, || bytes as f64 / chip.run(&kernel, &memory, &walk, &spread) / 1e9);
        if speeds.fresh {
            verify_move(what, &source, &mut target, size, &walk);
        }
        println!("  {:>8} KB {:>7.0} GB/s, best {:.0}", size / KB, speeds.median(), speeds.best());
        rows.push(format!("{{\"bytes\":{size},{}}}", speeds.json()));
    }
    format!("\"unit\":\"GB/s\",\"bytes_moved_per_run\":{bytes},\"sizes\":[\n{}\n]", rows.join(",\n"))
}

fn verify_move(what: &str, source: &Memory, target: &mut Memory, size: usize, walk: &Walk) {
    let (x, y) = (numbers::<f32>(source), numbers_mut::<f32>(target));
    let count = size / 4;
    let visits = visits(walk);
    assert!(visits.iter().all(|&n| n > 0), "a part of the memory was never used");
    match what {
        "read" => {
            let sum = |part: &[f32]| part.iter().map(|&n| n as f64).sum::<f64>();
            let right =
                visits.iter().zip(x.chunks(STEP / 4)).map(|(&n, part)| n as f64 * sum(part)).sum::<f64>();
            assert_eq!(sum(y), right);
        }
        "write" => assert!((0..count).all(|i| y[i] == walk.seed + (i / 4 % 1024) as f32)),
        _ => {
            assert!(x[..count] == y[..count]);
            y[..count].fill(-1.0);
        }
    }
}

// ---------- who does the work ----------

/// The same work for 1, 2, 4 ... threads; then the same threads in smaller and larger threadgroups.
fn threads(chip: &Chip) -> String {
    let kernel = chip.kernel(SHADERS, "chains", &[]).unwrap();
    let out = chip.memory((1 << 20) * 16);
    let work = 1usize << 26; // rounds, all threads together
    let operations = work as f64 * 64.0;
    let measure = |threads: usize, group: usize| {
        let rounds = (work / threads) as u32;
        let spread = Spread { threads, group, shared: 0 };
        let few = threads < 64 || group < 4;
        let (warm_up, count) = if few { (1, 5) } else { (WARM_UP, RUNS) };
        let speeds =
            runs(chip, warm_up, count, || operations / chip.run(&kernel, &[&out], &rounds, &spread) / 1e9);
        if speeds.fresh {
            let cpu = chains_on_cpu("float", 8, rounds, threads - 1);
            near_enough(numbers::<[f32; 4]>(&out)[threads - 1][0] as f64, cpu, 2e-2);
        }
        let ms = operations / speeds.median() / 1e6;
        println!("  {threads:>7} threads, {group:>4} a group: {ms:>9.3} ms, {:>6.1} GFLOPS", speeds.median());
        format!(
            "{{\"threads\":{threads},\"threadgroup\":{group},\"median_ms\":{ms:.4},\"gflops\":{{{}}}}}",
            speeds.json()
        )
    };
    let counts = || (0..=20).map(|p| 1usize << p);
    let packed: Vec<String> = counts().map(|n| measure(n, n.min(1024))).collect();
    let spread: Vec<String> = counts().skip(5).map(|n| measure(n, 32)).collect();
    let groups: Vec<String> = (0..=10).map(|p| measure(1 << 17, 1 << p)).collect();
    format!(
        "\"multiply_adds\":{},\n\"full_threadgroups\":[\n{}\n],\n\"threadgroups_of_32\":[\n{}\n],\n\"threadgroup_size\":[\n{}\n]",
        work * 32,
        packed.join(",\n"),
        spread.join(",\n"),
        groups.join(",\n")
    )
}

/// The same small block read from threadgroup memory, from the group's own block of device memory,
/// and from one block of device memory that all groups share.
fn near_and_far(chip: &Chip) -> String {
    let (threads, group) = (1 << 17, 256);
    let out = chip.memory(threads * 16);
    let mut rows = vec![];
    for size in [4 * KB, 8 * KB, 16 * KB, 32 * KB] {
        let mut source = chip.memory(threads / group * size);
        fill(&mut source);
        for (from, name) in
            ["threadgroup memory", "own block of device memory", "shared block of device memory"]
                .iter()
                .enumerate()
        {
            let kernel = chip.kernel(SHADERS, "block", &[("FROM", &from.to_string())]).unwrap();
            let steps = 4096;
            let walk = Walk { size: (size / 16) as u32, steps, apart: 0, seed: 0.0 };
            let bytes = threads as f64 * steps as f64 * 128.0;
            let spread = Spread { threads, group, shared: size };
            let speeds = runs(chip, WARM_UP, RUNS, || {
                bytes / chip.run(&kernel, &[&source, &out], &walk, &spread) / 1e9
            });
            let x: &[[f32; 4]] = numbers(&source);
            for i in [0, 1, 300, threads - 1].into_iter().filter(|_| speeds.fresh) {
                let block = if from == 2 { 0 } else { i / group * size / 16 };
                let me = i % group;
                let at = |s: usize| block + (me / 32 * 256 + me % 32 + s * 32) % (size / 16);
                let cpu: f64 = (0..steps as usize * 8).map(|s| x[at(s)][0] as f64).sum();
                near_enough(numbers::<[f32; 4]>(&out)[i][0] as f64, cpu, 1e-4);
            }
            println!(
                "  {:>2} KB, {name}: {:>6.0} GB/s, best {:.0}",
                size / KB,
                speeds.median(),
                speeds.best()
            );
            rows.push(format!("{{\"from\":\"{name}\",\"block_bytes\":{size},{}}}", speeds.json()));
        }
    }
    format!("\"unit\":\"GB/s\",\"threadgroup\":{group},\"blocks\":[\n{}\n]", rows.join(",\n"))
}

// ---------- both limits ----------

/// Read 1 GB and do more and more multiplications with every byte.
fn both(chip: &Chip) -> String {
    let mut source = chip.memory(GB);
    let out = chip.memory(WALKERS * 16);
    fill(&mut source);
    let steps = GB / (WALKERS / 32) / STEP;
    let walk = Walk { size: (GB / 16) as u32, steps: steps as u32, apart: steps as u32, seed: 0.0 };
    let x: &[[f32; 4]] = numbers(&source);
    let mut rows = vec![];
    // (numbers out of 8 that are multiplied, how many times each)
    let mut points = vec![(0, 1), (2, 1), (4, 1)];
    points.extend([1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 96, 128, 256, 512, 1024].map(|times| (8, times)));
    for (chains, times) in points {
        let settings = [("BUSY", &*chains.to_string()), ("TIMES", &*times.to_string())];
        let kernel = chip.kernel(SHADERS, "both", &settings).unwrap();
        let spread = Spread { threads: WALKERS, group: 32, shared: 0 };
        let speeds = runs(chip, WARM_UP, RUNS, || {
            GB as f64 / chip.run(&kernel, &[&source, &out], &walk, &spread) / 1e9
        });
        for i in [0, 33, 70_000, WALKERS - 1].into_iter().filter(|_| speeds.fresh) {
            let mut y = [0f32; 8];
            for s in 0..steps {
                let at = i / 32 * steps * 256 + i % 32 + s * 256;
                for _ in 0..times {
                    for (j, y) in y.iter_mut().enumerate() {
                        let v = x[at + j * 32][0];
                        *y = if j < chains { y.mul_add(v, v) } else { *y + v };
                    }
                }
            }
            let cpu = y.iter().sum::<f32>() as f64;
            near_enough(numbers::<[f32; 4]>(&out)[i][0] as f64, cpu, 1e-4);
        }
        let density = (chains * times) as f64 / 32.0; // 8 numbers are 32 bytes
        let gflops = speeds.median() * density * 2.0;
        println!(
            "  {density:>8.4} multiplications a byte: {:>5.0} GB/s, {gflops:>6.0} GFLOPS",
            speeds.median()
        );
        rows.push(format!("{{\"multiplications_per_byte\":{density},\"gflops\":{gflops:.1},\"gigabytes_per_second\":{{{}}}}}", speeds.json()));
    }
    format!("\"bytes_read\":{GB},\"points\":[\n{}\n]", rows.join(",\n"))
}
