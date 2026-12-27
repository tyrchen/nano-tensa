//! One token of Qwen3-0.6B on every level of src/fuse.rs: how many commands, of which kind, and how long they take.

use crate::bench::Bench;
use crate::replay::Replay;
use crate::spy::{Seen, Spy};
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::model::{Cache, Model};
use nano_tensa::tape::Tape;
use std::collections::BTreeMap;
use std::error::Error;
use std::time::Instant;

pub const LEVELS: [Fuse; 4] = [Fuse::Off, Fuse::Alone, Fuse::Chains, Fuse::Best];
/// The commands that read weights or the cache. All others are small.
const BIG: [&str; 5] = ["matmul_one_row", "matmul_four", "attend_row", "put_rows", "matmul"];

/// A kernel that was written on the spot is called by its steps.
pub fn names(gpu: &Gpu, seen: &[Seen]) -> Vec<String> {
    let shelf = gpu.shelf();
    let name = |seen: &Seen| {
        let held = std::ptr::from_ref(&**seen.kernel_held.as_ref().expect("held")).cast::<()>();
        let made = shelf.iter().find(|(_, kernel)| std::ptr::from_ref(&**kernel).cast::<()>() == held);
        made.map_or(seen.kernel.to_string(), |(shape, _)| shape.name())
    };
    seen.iter().map(name).collect()
}

/// Every kind of command by itself, sent again several times.
pub fn kinds(
    bench: &Bench,
    replay: &Replay,
    label: &str,
    names: &[String],
    seen: &[Seen],
    times: usize,
) -> String {
    let mut count = BTreeMap::<&str, usize>::new();
    names.iter().for_each(|name| *count.entry(name).or_default() += 1);
    let one = |(kind, count): (&str, usize)| {
        let wanted: Vec<&Seen> =
            names.iter().zip(seen).filter(|(name, _)| *name == kind).map(|(_, s)| s).collect();
        let time = bench.time(&format!("{label} {kind}"), || {
            replay.run((0..times).flat_map(|_| wanted.iter().copied())) * 1e3 / times as f64
        });
        println!("    {kind:<40} {count:>5} 条 {:>9.4} 毫秒", time.ms);
        format!("{{\"kind\":{kind:?},\"commands\":{count},{}}}", time.json)
    };
    count.into_iter().map(one).collect::<Vec<_>>().join(",\n  ")
}

/// Returns what goes into film/fuse-token.json.
pub fn token(bench: &Bench, folders: &[(&str, &str)]) -> Result<String, Box<dyn Error>> {
    let replay = Replay::new(bench.chip);
    let mut rows = vec![];
    for (weights, folder) in folders {
        let gpu = Gpu::new();
        let spy = Spy::new(&gpu);
        let model = Model::open(&gpu, folder)?;
        for past in [64, 1024] {
            let ids: Vec<u32> = (0..past as u32).map(|i| 100 + i * 7 % 1000).collect();
            let mut cache: Cache = vec![None; model.config.layers];
            model.forward(&mut Tape::new(&gpu), &gpu.ids(&ids), 1, Some(&mut cache));
            // One token moves the cache to a place with room. Then forget that token.
            model.forward(&mut Tape::new(&gpu), &gpu.ids(&[7]), 1, Some(&mut cache));
            gpu.wait();
            for (k, v) in cache.iter_mut().flatten() {
                (k.shape[1], v.shape[1]) = (past, past);
            }
            for level in LEVELS {
                gpu.fuse.set(level);
                let next = || {
                    let mut tape = Tape::new(&gpu);
                    let scores = model.forward(&mut tape, &gpu.ids(&[7]), 1, Some(&mut cache.clone()));
                    tape.finish(scores)
                };
                let compiled = gpu.compiling.get();
                gpu.read(&next());
                let compiled = (gpu.compiling.get() - compiled) * 1e3;
                let label = format!("{weights} {past} {level:?}");
                let on_the_wall = bench.time(&format!("{label} wall"), || {
                    let clock = Instant::now();
                    gpu.read(&next());
                    clock.elapsed().as_secs_f64() * 1e3
                });
                let on_the_gpu = bench.time(&format!("{label} gpu"), || {
                    gpu.seconds.set(0.0);
                    gpu.read(&next());
                    gpu.seconds.get() * 1e3
                });
                let seen = spy.watch_and_hold(|| {
                    let scores = next();
                    gpu.wait();
                    drop(scores);
                });
                let names = names(&gpu, &seen);
                let small: Vec<&Seen> = names
                    .iter()
                    .zip(&seen)
                    .filter(|(name, _)| !BIG.contains(&&***name))
                    .map(|(_, s)| s)
                    .collect();
                println!(
                    "  {label:<24} {} 条命令,其中小命令 {},墙上 {:.2} 毫秒,GPU {:.2} 毫秒",
                    seen.len(),
                    small.len(),
                    on_the_wall.ms,
                    on_the_gpu.ms
                );
                let all_small = bench.time(&format!("{label} small"), || {
                    replay.run((0..4).flat_map(|_| small.iter().copied())) * 1e3 / 4.0
                });
                println!("    所有小命令,重放                                {:>9.4} 毫秒", all_small.ms);
                rows.push(format!(
                    "{{\"weights\":{weights:?},\"seen\":{past},\"level\":\"{level:?}\",\"commands\":{},\"small_commands\":{},\"kernels_on_the_shelf\":{},\"compiling_ms_the_first_time\":{compiled:.2},\n \"wall\":{{{}}},\n \"gpu\":{{{}}},\n \"small\":{{{}}},\n \"kinds\":[{}]}}",
                    seen.len(),
                    small.len(),
                    gpu.shelf().len(),
                    on_the_wall.json,
                    on_the_gpu.json,
                    all_small.json,
                    kinds(bench, &replay, &label, &names, &seen, 4)
                ));
            }
        }
    }
    Ok(rows.join(",\n"))
}
