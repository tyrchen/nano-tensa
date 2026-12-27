//! What a pass over the weights takes when it serves many people, on paper: the two ceilings of episode 6, and no engine.

use crate::Limits;
use nano_tensa::four;
use nano_tensa::limits::{Bits, Work, one_token};
use nano_tensa::model::Config;
use nano_tensa::serve::BLOCK;

pub const PEOPLE: [usize; 6] = [1, 2, 4, 8, 16, 32];

/// The work of one pass: everybody writes a token, and has `past` others behind them. The weights come in once. The
/// caches come in for everybody, and so do the multiplications.
pub fn pass(config: &Config, four: bool, people: usize, past: usize) -> Work {
    let bits = |cache| Bits { weights: 32, cache };
    let one = one_token(config, past, bits(32));
    let mut weights = one_token(config, past, bits(0)).bytes;
    let cache = one.bytes - weights;
    if four {
        let matrices = config.layout().into_iter().filter(|(_, [_, rows, _])| *rows > 1);
        weights -= matrices.map(|(_, [_, r, c])| 4 * r * c - four::bytes(r, c)).sum::<usize>();
    }
    Work { multiplications: people * one.multiplications, bytes: weights + people * cache }
}

/// Milliseconds: to move, to compute.
pub fn times(limits: &Limits, work: Work) -> [f64; 2] {
    [work.bytes as f64 / limits.read / 1e6, 2.0 * work.multiplications as f64 / limits.compute / 1e6]
}

/// What a person takes in the cache, by the length of their text: in blocks, and if everybody had a place for the
/// longest text that is allowed.
pub fn memory(block: usize) -> String {
    const LONGEST: usize = 2048;
    let whole = LONGEST / BLOCK * block;
    println!("\n一个人的缓存(MB) | 几块 | 给每个人都留 {LONGEST} 个位置");
    let row = |tokens: usize| {
        let bytes = tokens.div_ceil(BLOCK) * block;
        println!(
            "  {tokens:>5} 个 token {:>7.1} | {:>3} | {:>6.1}",
            bytes as f64 / 1e6,
            tokens.div_ceil(BLOCK),
            whole as f64 / 1e6
        );
        format!(
            "{{\"tokens\":{tokens},\"blocks\":{},\"bytes\":{bytes},\"bytes_with_room_for_{LONGEST}\":{whole}}}",
            tokens.div_ceil(BLOCK)
        )
    };
    [64, 100, 256, 1024, 2048].map(row).join(",\n")
}

pub fn ladder(limits: &Limits, config: &Config) -> String {
    let mut rows = vec![];
    for (weights, four) in [("FP32", false), ("4 bits", true)] {
        for past in [64, 1024] {
            println!(
                "\n{weights},每个人前面有 {past} 个 token\n  几个人   搬(毫秒)   算(毫秒)   一趟最快   每秒最多"
            );
            for people in PEOPLE {
                let work = pass(config, four, people, past);
                let [moving, computing] = times(limits, work);
                let ms = moving.max(computing);
                let most = people as f64 / ms * 1e3;
                println!("  {people:>4} {moving:>12.2} {computing:>10.2} {ms:>10.2} {most:>10.0}");
                rows.push(format!(
                    "{{\"weights\":{weights:?},\"past\":{past},\"people\":{people},\"bytes\":{},\"multiplications\":{},\"moving_ms\":{moving:.4},\"computing_ms\":{computing:.4},\"tokens_per_second\":{most:.1}}}",
                    work.bytes, work.multiplications
                ));
            }
            // Moving takes w + n c, computing n m. Where do the two lines meet, and where do the caches weigh as much as
            // the weights?
            let [one, two] = [1, 2].map(|people| times(limits, pass(config, four, people, past)));
            let (cache, compute) = (two[0] - one[0], one[1]);
            let weights_ms = one[0] - cache;
            let meet = if compute > cache {
                format!("{:.1}", weights_ms / (compute - cache))
            } else {
                "null".into()
            };
            let even = weights_ms / cache;
            println!("  搬和算一样久:{meet} 个人;缓存和权重一样重:{even:.1} 个人");
            rows.push(format!(
                "{{\"weights\":{weights:?},\"past\":{past},\"computing_catches_up_at_people\":{meet},\"caches_weigh_as_much_as_the_weights_at_people\":{even:.1}}}"
            ));
        }
    }
    rows.join(",\n")
}
