//! One group of tests per blank. A later blank needs the earlier ones, so go in order.

use crate::data::{END, Rng};
use crate::gpu::{Gpu, Tensor};
use crate::model::{Config, Model, Parts};
use crate::tape::Tape;
use crate::write::{probabilities, sample, write_poem};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

const SMALL: Config = Config { vocab: 12, context: 16, dim: 16, heads: 4, layers: 2, parts: Parts::Small };

fn close(what: &str, got: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(got.len(), expected.len(), "{what}:个数不对");
    for (i, (x, y)) in got.iter().zip(expected).enumerate() {
        assert!((x - y).abs() <= tolerance * (1.0 + y.abs()), "{what}:第 {i} 个数是 {x},应该是 {y}");
    }
}

/// Random weights, larger than those of a new model, so that every part has a say in the result.
fn lively(gpu: &Gpu, config: Config, seed: u64) -> Model {
    let mut model = Model::new(gpu, config, seed);
    for weight in &mut model.weights {
        let data: Vec<f32> = gpu.read(weight).iter().map(|x| 20.0 * x).collect();
        *weight = gpu.tensor(&data, weight.shape);
    }
    model
}

fn scores(gpu: &Gpu, model: &Model, tokens: &[u32], batch: usize) -> Vec<f32> {
    let mut tape = Tape::new(gpu);
    let out = model.forward(&mut tape, &gpu.ids(tokens), batch, None);
    gpu.read(&tape.value(out))
}

// ---------- 1: attention ----------

/// The numbers of film/derivation-03.md: three characters, one head, width 4, so the scale is 1/2.
#[test]
fn blank_1_matches_the_pencil() {
    let gpu = Gpu::as_filmed();
    // Character i becomes a row with a 2 at place i. Normalising leaves that row as it is, and a matrix
    // then picks out its own row i, doubled. So half of the wanted q, k and v goes into the matrices.
    let half = |rows: [[f32; 4]; 3]| -> Vec<f32> {
        rows.concat().iter().chain(&[0.0; 4]).map(|x| x / 2.0).collect()
    };
    let characters: Vec<f32> = (0..16).map(|i| if i % 5 == 0 { 2.0 } else { 0.0 }).collect();
    let query = half([[1., 1., 0., 0.], [0., 2., 0., 0.], [2., 0., 0., 0.]]);
    let key = half([[1., 1., 0., 0.], [2., 0., 0., 0.], [0., 1., 0., 0.]]);
    let value = half([[10., 0., 0., 0.], [0., 10., 0., 0.], [10., 10., 0., 0.]]);
    let square = |data: &[f32]| gpu.tensor(data, [1, 4, 4]);
    let zeros = |shape: [usize; 3]| gpu.tensor(&vec![0.0; shape.iter().product()], shape);
    let weights = vec![
        square(&characters),
        zeros([1, 4, 4]),
        square(&query),
        square(&key),
        square(&value),
        zeros([1, 4, 4]),
        zeros([1, 4, 16]),
        zeros([1, 16, 4]),
    ];
    let model = Model {
        config: Config { vocab: 4, context: 4, dim: 4, heads: 1, layers: 1, parts: Parts::Small },
        weights,
    };
    let mut tape = Tape::new(&gpu);
    // Blank 2 may still be empty and stop the program. What blank 1 did is on the tape by then:
    // the engine's own next step, merge_heads, has received it.
    let end = catch_unwind(AssertUnwindSafe(|| {
        model.forward(&mut tape, &gpu.ids(&[0, 1, 2]), 1, None);
    }));
    let Some(mixed) = tape.nodes.iter().find(|n| n.name == "merge_heads") else {
        resume_unwind(end.expect_err("the engine merges the heads after blank 1"));
    };
    let mixed = gpu.read(&mixed.value);
    let expected = [[10.0, 0.0], [7.3106, 2.6894], [3.3476, 7.5527]];
    for (i, expected) in expected.iter().enumerate() {
        close(&format!("第 {} 个字混出来的结果", i + 1), &mixed[4 * i..4 * i + 2], expected, 1e-4);
    }
}

// ---------- 2: the rest of the layer ----------

/// The same Transformer once more, in plain loops on the CPU, one text at a time.
fn plain(gpu: &Gpu, model: &Model, tokens: &[u32]) -> Vec<f32> {
    type Rows = Vec<Vec<f64>>;
    let Config { dim, heads, .. } = model.config;
    let w: Vec<Rows> = model
        .weights
        .iter()
        .map(|t| gpu.read(t).chunks(t.shape[2]).map(|r| r.iter().map(|&x| x as f64).collect()).collect())
        .collect();
    let times = |a: &Rows, b: &Rows| -> Rows {
        let cell = |row: &Vec<f64>, j: usize| row.iter().zip(b).map(|(x, line)| x * line[j]).sum();
        a.iter().map(|row| (0..b[0].len()).map(|j| cell(row, j)).collect()).collect()
    };
    let plus = |a: &Rows, b: &Rows| -> Rows {
        a.iter().zip(b).map(|(a, b)| a.iter().zip(b).map(|(x, y)| x + y).collect()).collect()
    };
    let norm = |a: &Rows| -> Rows {
        let size = |r: &Vec<f64>| (r.iter().map(|x| x * x).sum::<f64>() / r.len() as f64 + 1e-6).sqrt();
        a.iter().map(|r| r.iter().map(|x| x / size(r)).collect()).collect()
    };
    let mut x: Rows = tokens.iter().map(|&id| w[0][id as usize].clone()).collect();
    x = plus(&x, &w[1][..tokens.len()].to_vec());
    for w in w[2..].chunks(6) {
        let h = norm(&x);
        let [q, k, v] = [0, 1, 2].map(|i| times(&h, &w[i]));
        let width = dim / heads;
        let mut mixed = vec![vec![0.0; dim]; tokens.len()];
        for head in 0..heads {
            let part = head * width..(head + 1) * width;
            for i in 0..tokens.len() {
                let score = |j: usize| -> f64 {
                    let sum: f64 = part.clone().map(|c| q[i][c] * k[j][c]).sum();
                    (sum / (width as f64).sqrt()).exp()
                };
                let shares: Vec<f64> = (0..=i).map(score).collect();
                let sum: f64 = shares.iter().sum();
                for (j, share) in shares.iter().enumerate() {
                    part.clone().for_each(|c| mixed[i][c] += share / sum * v[j][c]);
                }
            }
        }
        x = plus(&x, &times(&mixed, &w[3]));
        let mut h = times(&norm(&x), &w[4]);
        h.iter_mut().flatten().for_each(|x| *x = x.max(0.0));
        x = plus(&x, &times(&h, &w[5]));
    }
    let x = norm(&x);
    let table = &w[0];
    let score =
        |row: &Vec<f64>, line: &Vec<f64>| row.iter().zip(line).map(|(a, b)| a * b).sum::<f64>() as f32;
    x.iter().flat_map(|row| table.iter().map(|line| score(row, line)).collect::<Vec<_>>()).collect()
}

#[test]
fn blank_2_the_model_matches_plain_loops() {
    let gpu = Gpu::as_filmed();
    let model = lively(&gpu, SMALL, 3);
    let texts = [[0, 3, 1, 4, 1, 5, 9, 2, 6], [0, 2, 7, 1, 8, 2, 8, 1, 11]];
    let got = scores(&gpu, &model, &texts.concat(), 2);
    for (i, (text, got)) in texts.iter().zip(got.chunks(got.len() / 2)).enumerate() {
        close(&format!("第 {} 段文字的分数", i + 1), got, &plain(&gpu, &model, text), 1e-3);
    }
}

// ---------- 3: choosing a character ----------

#[test]
fn blank_3_probabilities_match_the_pencil() {
    let scores = [1.0, 2.0, 0.0];
    let cases = [
        (1.0, [0.2447, 0.6652, 0.0900]),
        (0.5, [0.1173, 0.8668, 0.0159]),
        (2.0, [0.3072, 0.5065, 0.1863]),
        (0.0, [0.0, 1.0, 0.0]),
    ];
    for (temperature, expected) in cases {
        close(&format!("温度 {temperature} 的概率"), &probabilities(&scores, temperature), &expected, 1e-4);
    }
    // exp(1000) is too large for any float. Only the distance to the largest score matters.
    let large = probabilities(&[1001.0, 1002.0, 1000.0], 1.0);
    close("分数都很大时的概率", &large, &[0.2447, 0.6652, 0.0900], 1e-4);
}

/// Same luck, same character: the dart lands in the stretch where the sum passes it.
#[test]
fn blank_3_the_dart_lands_where_it_should() {
    let scores = [1.0, 2.0, 0.0, 1.5];
    for temperature in [0.0, 0.8, 3.0] {
        let shares = probabilities(&scores, temperature);
        let mut seen = [0; 4];
        for seed in 0..500 {
            let dart = Rng(seed).uniform();
            let mut edge = 0.0;
            let expected = shares.iter().position(|share| {
                edge += share;
                dart < edge
            });
            let got = sample(&scores, temperature, &mut Rng(seed));
            assert_eq!(got as usize, expected.unwrap(), "温度 {temperature},飞镖落在 {dart}");
            seen[got as usize] += 1;
        }
        assert!(temperature == 0.0 || seen.iter().all(|&n| n > 0), "有的字从来没有被挑中:{seen:?}");
    }
}

// ---------- 4: the KV cache ----------

/// Reading in pieces with the cache gives the same scores as reading everything at once.
#[test]
fn blank_4_the_cache_changes_nothing() {
    let gpu = Gpu::as_filmed();
    let model = lively(&gpu, SMALL, 4);
    let text = [0, 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
    let full = scores(&gpu, &model, &text, 1);
    let mut cache = vec![None; SMALL.layers];
    let mut at = 0;
    for length in [4, 1, 1, 3, 1, 2] {
        let mut tape = Tape::new(&gpu);
        let out = model.forward(&mut tape, &gpu.ids(&text[at..at + length]), 1, Some(&mut cache));
        let got = gpu.read(&tape.value(out));
        let expected = &full[at * SMALL.vocab..(at + length) * SMALL.vocab];
        close(&format!("用了缓存,从第 {} 个字起的分数", at + 1), &got, expected, 1e-3);
        at += length;
        for (layer, kept) in cache.iter().enumerate() {
            let (keys, values): &(Tensor, Tensor) = kept.as_ref().expect("这一层没有存下缓存");
            let shape = [SMALL.heads, at, SMALL.dim / SMALL.heads];
            assert_eq!((keys.shape, values.shape), (shape, shape), "第 {} 层的缓存大小不对", layer + 1);
        }
    }
}

// ---------- 5: the loop ----------

/// Against the slowest way there is: read the whole text again for every character.
#[test]
fn blank_5_writes_what_the_slow_way_writes() {
    let gpu = Gpu::as_filmed();
    let model = lively(&gpu, SMALL, 5);
    let (mut stopped, mut filled) = (0, 0);
    for seed in 0..40 {
        let opening: &[u32] = if seed % 4 == 0 { &[] } else { &[4, 2] };
        let mut shown = vec![];
        let got = write_poem(&gpu, &model, opening, 1.0, &mut Rng(seed), |id| shown.push(id));

        let (mut expected, mut rng) = (opening.to_vec(), Rng(seed));
        while expected.len() < SMALL.context {
            let all = scores(&gpu, &model, &[&[END], &expected[..]].concat(), 1);
            match sample(&all[all.len() - SMALL.vocab..], 1.0, &mut rng) {
                END => break,
                next => expected.push(next),
            }
        }
        assert_eq!(got, expected, "种子 {seed}:写出来的和一遍遍从头读的不一样");
        assert_eq!(shown, expected[opening.len()..], "种子 {seed}:每写一个新字,都要交给 show 一次");
        stopped += usize::from(expected.len() < SMALL.context);
        filled += usize::from(expected.len() == SMALL.context);
    }
    assert!(stopped > 0 && filled > 0, "the test needs poems of both kinds: {stopped} and {filled}");
}
