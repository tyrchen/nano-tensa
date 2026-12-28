//! A small part that learns while the weights stay as they are.
//!
//! Beside a big matrix W hang two thin ones, A and B. Where the engine computes x × Wᵀ, it now computes
//! x × Wᵀ + scale × (x × Aᵀ) × Bᵀ. Only A and B learn. Together they can be folded into W when they are done.

use crate::data::Rng;
use crate::gpu::{Gpu, Tensor};
use crate::model::Model;
use crate::tape::{Tape, Var};
use crate::weights::Weights;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::rc::Rc;

/// Beside which weights of every layer a small part hangs, how many numbers the row in the middle has, and how
/// loudly the small part speaks.
pub const PLACES: [&str; 2] = ["q_proj", "v_proj"];
pub const RANK: usize = 8;
pub const SCALE: f32 = 2.0;

/// The two thin matrices beside a weight of the shape [out, in]. They lie on their side, as the weight does.
pub struct Pair {
    /// [rank, in]: takes a row down to a few numbers.
    pub a: Tensor,
    /// [out, rank]: brings them up to the full width again.
    pub b: Tensor,
    pub scale: f32,
    /// The scale once for every one of the few numbers: `multiply` wants a row.
    row: Tensor,
}

impl Pair {
    pub fn new(gpu: &Gpu, a: Tensor, b: Tensor, scale: f32) -> Pair {
        let rank = a.shape[1];
        assert_eq!(rank, b.shape[2], "A and B must have the same rank");
        Pair { a, b, scale, row: gpu.tensor(&vec![scale; rank], [1, 1, rank]) }
    }

    /// A starts at random and B at zero. So at first nothing is added, and the model is still the one we know. Both
    /// at zero would stay there for good: each of them gets its gradient through the other.
    pub fn start(gpu: &Gpu, [_, out, inner]: [usize; 3], rank: usize, scale: f32, rng: &mut Rng) -> Pair {
        let size = (inner as f32).powf(-0.5);
        let a: Vec<f32> = (0..rank * inner).map(|_| size * rng.normal()).collect();
        let b = vec![0.0; out * rank];
        Pair::new(gpu, gpu.tensor(&a, [1, rank, inner]), gpu.tensor(&b, [1, out, rank]), scale)
    }
}

/// The matrix product on a tape that has frozen weights: C = A × B, or A × Bᵀ. Back: nothing is computed for an input
/// that needs no gradient. For a frozen weight that is half of the work.
pub fn matmul(tape: &mut Tape, a: Var, b: Var, flip_b: bool) -> Var {
    let (x, y) = (tape.value(a), tape.value(b));
    // The small part may have to do without some of the numbers. The dice come first: then the kernel that makes a row
    // can drop some of it on the way to memory.
    let some = if y.beside.is_some() { tape.drop(a) } else { a };
    let c = tape.gpu.matmul(&x, false, &y, flip_b);
    let [a_needs, b_needs] = [a, b].map(|x| tape.nodes[x].needs);
    let backward = move |gpu: &Gpu, dc: &Tensor| {
        let mut grads = vec![];
        if a_needs {
            grads.push((a, gpu.matmul(dc, false, &y, !flip_b)));
        }
        if b_needs {
            assert!(!y.four, "4-bit weights cannot be trained");
            let db = if flip_b { gpu.matmul(dc, true, &x, false) } else { gpu.matmul(&x, true, dc, false) };
            grads.push((b, db));
        }
        grads
    };
    let c = tape.push("matmul", c, &[a, b], Some(Box::new(backward)));
    match tape.value(b).beside {
        Some(pair) => {
            assert!(flip_b, "a small part hangs only beside a weight that lies on its side");
            beside(tape, some, c, &pair)
        }
        None => c,
    }
}

/// `y` is x × Wᵀ. Add what the two thin matrices have to say.
pub fn beside(tape: &mut Tape, x: Var, y: Var, pair: &Pair) -> Var {
    let [a, b] = [&pair.a, &pair.b].map(|thin| tape.learn("thin", thin));
    let row = tape.input("scale", &pair.row);
    let few = tape.matmul(x, a, true);
    let few = tape.multiply(few, row);
    let wide = tape.matmul(few, b, true);
    tape.add(y, wide)
}

/// Hang a new pair beside every weight whose name ends in one of `places`.
pub fn attach(gpu: &Gpu, model: &mut Model, places: &[&str], rank: usize, scale: f32, seed: u64) {
    let mut rng = Rng(seed);
    for (weight, (name, shape)) in model.weights.iter_mut().zip(model.config.layout()) {
        let chosen = places.iter().any(|place| name.ends_with(&format!("{place}.weight")));
        weight.beside = chosen.then(|| Rc::new(Pair::start(gpu, shape, rank, scale, &mut rng)));
    }
}

/// The model as it was.
pub fn detach(model: &mut Model) {
    model.weights.iter_mut().for_each(|weight| weight.beside = None);
}

/// Every pair with the name of its weight, in the order in which `forward` uses them.
pub fn pairs(model: &Model) -> Vec<(String, Rc<Pair>)> {
    let names = model.config.layout().into_iter().map(|(name, _)| name);
    names.zip(&model.weights).filter_map(|(name, weight)| Some((name, weight.beside.clone()?))).collect()
}

/// Everything that learns: A and B of every pair, in the order of `Tape::learned`.
pub fn thin(model: &Model) -> Vec<Tensor> {
    pairs(model).iter().flat_map(|(_, pair)| [pair.a.clone(), pair.b.clone()]).collect()
}

/// W + scale × B × A. The old weight is not touched: another small part can be folded into it later.
pub fn fold(gpu: &Gpu, weight: &Tensor, pair: &Pair) -> Tensor {
    // The sum does not fall on the steps of 4 bits. The folded weight is FP32.
    let old = match weight.narrow {
        _ if weight.four => gpu.opened(weight),
        Some(_) => gpu.widened(weight),
        None => weight.clone(),
    };
    let scaled = gpu.empty(pair.b.shape);
    gpu.run("multiply", &[&pair.b, &pair.row, &scaled], &[pair.row.len() as u32], [scaled.len(), 1, 1]);
    let change = gpu.matmul(&scaled, false, &pair.a, false);
    let new = gpu.empty(weight.shape);
    gpu.run("add", &[&old, &change, &new], &[], [new.len(), 1, 1]);
    new
}

/// A plain model again, with everything the small part has learned.
pub fn fold_all(gpu: &Gpu, model: &Model) -> Model {
    let one = |weight: &Tensor| match &weight.beside {
        Some(pair) => fold(gpu, weight, pair),
        None => weight.clone(),
    };
    Model { config: model.config, weights: model.weights.iter().map(one).collect() }
}

/// The names in the file: a weight a.b.weight has its pair under a.b.lora_A.weight and a.b.lora_B.weight, as is usual.
fn thin_names(name: &str) -> [String; 2] {
    let stem = name.trim_end_matches(".weight");
    ["lora_A", "lora_B"].map(|thin| format!("{stem}.{thin}.weight"))
}

/// The small part as a list of named tensors. The scale is one of them, so that nobody can forget it.
pub fn list(gpu: &Gpu, model: &Model) -> Vec<(String, Tensor)> {
    let pairs = pairs(model);
    let mut list = vec![("scale".to_string(), gpu.tensor(&[pairs[0].1.scale], [1, 1, 1]))];
    for (name, pair) in &pairs {
        list.extend(thin_names(name).into_iter().zip([pair.a.clone(), pair.b.clone()]));
    }
    list
}

/// Hang the small part of a file beside the weights of a model. What hung there before is gone.
pub fn load(gpu: &Gpu, model: &mut Model, path: &str) -> Result<(), Box<dyn Error>> {
    let file = Weights::open(path)?;
    let scale = file.read("scale")?[0];
    let mut pairs = vec![];
    for (name, [_, out, inner]) in model.config.layout() {
        let [a, b] = thin_names(&name);
        if !file.has(&a) {
            pairs.push(None);
            continue;
        }
        let [a, b] = [file.read(&a)?, file.read(&b)?];
        let rank = a.len() / inner;
        if rank == 0 || [a.len(), b.len()] != [rank * inner, out * rank] {
            return Err(format!("{path}: {name} is a matrix of another size in this model").into());
        }
        let [a, b] = [gpu.tensor(&a, [1, rank, inner]), gpu.tensor(&b, [1, out, rank])];
        pairs.push(Some(Rc::new(Pair::new(gpu, a, b, scale))));
    }
    if pairs.iter().all(Option::is_none) {
        return Err(format!("{path}: nothing in it fits this model").into());
    }
    model.weights.iter_mut().zip(pairs).for_each(|(weight, pair)| weight.beside = pair);
    Ok(())
}

/// Write tensors to a `.safetensors` file: the length of the list, the list, then nothing but numbers. A matrix of
/// one row is written as a row, as open models do it. `half` keeps only 16 bits of every number, as BF16.
pub fn save(gpu: &Gpu, tensors: &[(String, Tensor)], half: bool, path: &str) -> std::io::Result<()> {
    let (kind, size) = if half { ("BF16", 2) } else { ("F32", 4) };
    let (mut entries, mut at) = (vec![], 0);
    for (name, tensor) in tensors {
        let [_, rows, cols] = tensor.shape;
        let shape = if rows == 1 { vec![cols] } else { vec![rows, cols] };
        let ends = [at, at + tensor.len() * size];
        at = ends[1];
        entries
            .push(format!("{name:?}:{{\"dtype\":{kind:?},\"shape\":{shape:?},\"data_offsets\":{ends:?}}}"));
    }
    let mut list = format!("{{{}}}", entries.join(","));
    list += &" ".repeat(list.len().next_multiple_of(8) - list.len());
    // Write beside the old file and swap at the end: stopped half way, the old one is still whole.
    let unfinished = format!("{path}.part");
    let mut out = BufWriter::new(File::create(&unfinished)?);
    out.write_all(&(list.len() as u64).to_le_bytes())?;
    out.write_all(list.as_bytes())?;
    for (_, tensor) in tensors {
        for x in gpu.read(tensor) {
            match half {
                true => out.write_all(&crate::four::bf16(x).to_le_bytes()[2..])?,
                false => out.write_all(&x.to_le_bytes())?,
            }
        }
    }
    out.into_inner()?.sync_all()?;
    std::fs::rename(unfinished, path)
}

/// Save a model without a small part as a folder that `chat` can open: the weights, and the two files from `from`
/// that do not change.
pub fn save_model(gpu: &Gpu, model: &Model, from: &str, to: &str, half: bool) -> Result<(), Box<dyn Error>> {
    assert!(pairs(model).is_empty(), "fold the small part first");
    std::fs::create_dir_all(to)?;
    if std::fs::canonicalize(from)? == std::fs::canonicalize(to)? {
        return Err("the new folder must be another one".into());
    }
    let names = model.config.layout().into_iter().map(|(name, _)| name);
    let tensors: Vec<_> = names.zip(model.weights.iter().cloned()).collect();
    save(gpu, &tensors, half, &format!("{to}/model.safetensors"))?;
    for name in ["config.json", "tokenizer.json"] {
        std::fs::write(format!("{to}/{name}"), std::fs::read(format!("{from}/{name}"))?)?;
    }
    Ok(())
}
