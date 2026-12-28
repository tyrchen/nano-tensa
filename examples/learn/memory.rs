//! What does the way back cost in memory? The tape keeps every result of the way forward,
//! because the way back needs them. Without a tape a result can go as soon as it was used.

use crate::Lab;
use crate::json::lines;
use nano_tensa::data::{PADDING, batch};
use nano_tensa::gpu::{Gpu, Tensor};
use nano_tensa::model::{CONFIG, Config, Model};
use nano_tensa::tape::Tape;
use nano_tensa::train::{AdamW, SEED};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use std::io;

/// GPU memory this process holds, as Metal counts it.
fn allocated() -> usize {
    MTLCreateSystemDefaultDevice().unwrap().currentAllocatedSize()
}

/// `Model::forward` without a tape: the same kernels in the same order, but every tensor
/// is dropped, and its memory used again, as soon as nothing needs it any more.
fn forward(gpu: &Gpu, model: &Model, tokens: &Tensor, places: &Tensor, batch: usize) -> Tensor {
    let Config { dim, heads, .. } = model.config;
    let chars = tokens.len() / batch;
    let embed = |table: &Tensor, ids: &Tensor| {
        let y = gpu.empty([1, ids.len(), dim]);
        gpu.run("embed", &[table, ids, &y], &[dim as u32], [dim, ids.len(), 1]);
        y
    };
    let add = |a: &Tensor, b: &Tensor| {
        let y = gpu.empty(a.shape);
        gpu.run("add", &[a, b, &y], &[], [a.len(), 1, 1]);
        y
    };
    let norm = |x: &Tensor| {
        let y = gpu.empty(x.shape);
        gpu.run("rmsnorm", &[x, &y], &[dim as u32, 1e-6f32.to_bits()], [x.shape[1], 1, 1]);
        y
    };
    let swap = |x: &Tensor, m: usize, n: usize, shape| {
        let y = gpu.empty(shape);
        gpu.run("swap_axes", &[x, &y], &[m as u32, n as u32, (dim / heads) as u32, 0], [x.len(), 1, 1]);
        y
    };
    let mut x = add(&embed(&model.weights[0], tokens), &embed(&model.weights[1], places));
    for w in model.weights[2..].chunks(6) {
        let mixed = {
            let h = norm(&x);
            let [q, k, v] = [0, 1, 2].map(|i| {
                let all = gpu.matmul(&h, false, &w[i], false);
                swap(&all, chars, heads, [batch * heads, chars, dim / heads])
            });
            drop(h);
            let scores = gpu.matmul(&q, false, &k, true);
            drop((q, k));
            let shares = gpu.empty(scores.shape);
            let scale = ((dim / heads) as f32).powf(-0.5);
            let params = [chars as u32, chars as u32, 0, scale.to_bits()];
            gpu.run("softmax", &[&scores, &shares], &params, [batch * heads * chars, 1, 1]);
            drop(scores);
            let mixed = gpu.matmul(&shares, false, &v, false);
            swap(&mixed, heads, chars, [1, batch * chars, dim])
        };
        let mixed = gpu.matmul(&mixed, false, &w[3], false);
        x = add(&x, &mixed);
        drop(mixed);
        let h = gpu.matmul(&norm(&x), false, &w[4], false);
        let bent = gpu.empty(h.shape);
        gpu.run("relu", &[&h, &bent], &[], [h.len(), 1, 1]);
        drop(h);
        let h = gpu.matmul(&bent, false, &w[5], false);
        drop(bent);
        x = add(&x, &h);
    }
    gpu.matmul(&norm(&x), false, &model.weights[0], true)
}

pub fn memory(lab: &Lab) -> io::Result<()> {
    let sizes: &[usize] = if lab.smoke { &[1, 2] } else { &[1, 2, 4, 8, 16, 32, 64, 128] };
    let mut rows = vec![];
    for &size in sizes {
        let poems: Vec<&Vec<u32>> = lab.poems[..size].iter().collect();
        let (inputs, targets) = batch(&poems, CONFIG.context);
        let counted = targets.iter().filter(|&&t| t != PADDING).count();
        let places: Vec<u32> = (0..inputs.len()).map(|i| (i % CONFIG.context) as u32).collect();

        // A fresh GPU has an empty pool, so growth is what this one pass needs.
        let gpu = Gpu::as_filmed();
        let model = Model::new(&gpu, CONFIG, SEED);
        let ids = [&inputs, &places].map(|ids| gpu.ids(ids));
        let before = allocated();
        let bare = forward(&gpu, &model, &ids[0], &ids[1], size);
        let without_tape = allocated() - before;
        let expected = gpu.read(&bare);

        let gpu = Gpu::as_filmed();
        let model = Model::new(&gpu, CONFIG, SEED);
        let mut optimizer = AdamW::new(&gpu, &model);
        let ids = [&inputs, &targets].map(|ids| gpu.ids(ids));
        let before = allocated();
        let mut tape = Tape::new(&gpu);
        let scores = model.forward(&mut tape, &ids[0], size, None);
        let loss = tape.cross_entropy(scores, &ids[1]);
        let with_tape = allocated() - before;
        assert_eq!(gpu.read(&tape.value(scores)), expected, "the two ways forward differ");

        // Count what hangs on the tape. The weights are there anyway. cross_entropy also keeps
        // the gradient it hands back, as large as the scores; places are one id per character.
        let mut kinds: Vec<(&str, usize, usize)> = vec![];
        for node in &tape.nodes[model.weights.len()..] {
            let bytes = node.value.len() * 4;
            match kinds.iter_mut().find(|k| k.0 == node.name) {
                Some(kind) => (kind.1, kind.2) = (kind.1 + 1, kind.2 + bytes),
                None => kinds.push((node.name, 1, bytes)),
            }
        }
        kinds.push(("gradient of the scores", 1, tape.value(scores).len() * 4));
        kinds.push(("places", 1, inputs.len() * 4));
        kinds.sort_by_key(|k| std::cmp::Reverse(k.2));
        let kept: usize = kinds.iter().map(|k| k.2).sum();
        let weights: usize = model.weights.iter().map(|w| w.len() * 4).sum();

        let seed = tape.value(loss);
        tape.backward(loss, seed);
        optimizer.step(&tape, &model, 1e-3, counted);
        gpu.wait();
        let whole_step = allocated() - before;
        println!(
            "{size:>4} poems: tape keeps {kept:>10} bytes (Metal: {with_tape:>10}), without a tape {without_tape:>10}, whole step {whole_step:>10}"
        );
        let kinds: Vec<String> = kinds.iter().map(|(n, c, b)| format!("[{n:?},{c},{b}]")).collect();
        rows.push(format!(
            "{{\"poems\":{size},\"characters\":{},\"kept_on_tape\":{kept},\"metal_forward_with_tape\":{with_tape},\
             \"metal_forward_without_tape\":{without_tape},\"metal_whole_step\":{whole_step},\"weights\":{weights},\
             \"adamw_memory\":{},\n\"kept_by_kind_name_count_bytes\":[{}]}}",
            inputs.len(),
            2 * weights,
            kinds.join(",")
        ));
    }
    lab.save("memory.json", &format!("{{\"unit\":\"bytes\",\"batches\":{}}}\n", lines(&rows)))
}
