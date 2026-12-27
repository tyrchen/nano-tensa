//! Attention: every question is compared with the keys, and the values are mixed in proportion to how well they match.
//! The table of scores, as many as questions times keys, is never written to memory: attention.metal for a few rows,
//! attention_blocks.metal for many. Which way for which shape is decided here, and here the cache grows.

use crate::gpu::{Gpu, Tensor};
use crate::product::GROUP;

/// The first two ways are kept to check the last one and to compare with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Attention {
    /// Compare, softmax, mix, with two tables in between, as in the first nine episodes. The cache is copied for
    /// every token.
    Table,
    /// Never write a table.
    Stream,
    /// The fastest we have for the shape.
    Best,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    /// The table, with the products of product.rs.
    Table,
    /// `attend_row`: a threadgroup for every row.
    Row,
    /// `attend`: 16 rows at a time on the matrix units.
    Blocks,
}

/// Up to so many rows of a head go one by one.
pub const FEW: usize = 4;
/// Up to so many characters, training is faster with a table: it is small, and the way back finds it ready.
pub const SHORT: usize = 384;
/// The rows of a block, and the longest key; attention_blocks.metal has the same numbers.
const ROWS: usize = 16;
const WIDTH: usize = 128;
/// SIMD groups that share the keys of one row.
const GROUPS: usize = 16;
/// A cache grows by this many characters at a time.
const ROOM: usize = 256;

/// `chars` rows of a head look at `seen` keys of `width` numbers. `units`: the matrix units can be used.
pub fn choose(how: Attention, units: bool, [chars, seen, width]: [usize; 3]) -> Way {
    let training = chars == seen;
    match how {
        Attention::Table => Way::Table,
        _ if width > WIDTH || !width.is_multiple_of(4) => Way::Table,
        _ if chars <= FEW => Way::Row,
        _ if !units => Way::Table,
        Attention::Best if training && seen <= SHORT => Way::Table,
        _ => Way::Blocks,
    }
}

/// Row 0 of a head is character number `start` of the text, and a head has `chars` rows. After those the text starts
/// over: another head, asking the same keys.
#[derive(Clone, Copy)]
pub struct Place {
    pub start: usize,
    pub chars: usize,
}

fn params(q: &Tensor, k: &Tensor, Place { start, chars }: Place) -> [u32; 7] {
    let [_, seen, width] = k.shape;
    let scale = (width as f32).powf(-0.5);
    let sizes = [q.shape[1] / chars, chars, start, seen, k.stride(), width];
    let [heads, chars, start, seen, stride, width] = sizes.map(|n| n as u32);
    [heads, chars, start, seen, stride, width, scale.to_bits()]
}

/// The mixed values of every row, and the two numbers of every row that the way back needs.
pub fn forward(gpu: &Gpu, way: Way, [q, k, v]: [&Tensor; 3], place: Place) -> [Tensor; 2] {
    let ([stacks, rows, width], params) = (q.shape, params(q, k, place));
    let (y, kept) = (gpu.empty(q.shape), gpu.empty([stacks, rows, 2]));
    assert!(k.shape == v.shape && k.stride() == v.stride() && k.shape[0] == stacks && k.shape[2] == width);
    if way == Way::Row {
        let threads = GROUPS * GROUP;
        let shared = [threads * 16, GROUPS * 8];
        gpu.run_groups("attend_row", &[q, k, v, &y, &kept], &params, [stacks * rows, 1], threads, &shared);
    } else {
        let grid = [place.chars.div_ceil(ROWS), stacks * rows / place.chars];
        gpu.run_groups("attend", &[q, k, v, &y, &kept], &params, grid, GROUP, &[ROWS * 4]);
    }
    [y, kept]
}

/// The gradients of q, k and v, given `dy` and what `forward` returned.
pub fn backward(
    gpu: &Gpu,
    [q, k, v]: [&Tensor; 3],
    [y, kept]: [&Tensor; 2],
    dy: &Tensor,
    place: Place,
) -> [Tensor; 3] {
    let [stacks, rows, _] = q.shape;
    assert!(place.start == 0 && k.shape[1] == place.chars, "a cache has no way back");
    let (params, blocks) = (params(q, k, place), place.chars.div_ceil(ROWS));
    let [dq, dk, dv, dots] = [q.shape, k.shape, v.shape, [stacks, rows, 1]].map(|shape| gpu.empty(shape));
    let heads = stacks * rows / place.chars;
    gpu.run_groups(
        "attend_back_q",
        &[q, k, v, dy, y, kept, &dq, &dots],
        &params,
        [blocks, heads],
        GROUP,
        &[],
    );
    let tensors = [q, k, v, dy, &dots, kept, &dk, &dv];
    gpu.run_groups("attend_back_kv", &tensors, &params, [blocks, stacks], GROUP, &[]);
    [dq, dk, dv]
}

/// The rows of `new` after those of `old`. As long as there is room behind the old rows, nothing old is moved: the
/// result is the same memory, seen a little further. So a cache can go on in one way only. Whoever wants to continue
/// it twice has to copy it first.
pub fn append(gpu: &Gpu, old: &Tensor, new: &Tensor) -> Tensor {
    let ([stack, before, cols], added) = (old.shape, new.shape[1]);
    let after = before + added;
    let put = |x: &Tensor, y: &Tensor, first: usize| {
        let params = [x.stride(), y.stride(), first, cols].map(|n| n as u32);
        gpu.run("put_rows", &[x, y], &params, [cols, x.shape[1], stack]);
    };
    let mut all = old.clone();
    if old.stride() < after * cols {
        all = gpu.empty([stack, after.next_multiple_of(ROOM), cols]);
        put(old, &all, 0);
    }
    put(new, &all, before);
    all.shape[1] = after;
    all
}
