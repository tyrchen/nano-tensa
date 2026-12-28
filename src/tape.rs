//! The tape. Every operation computes its result and writes down how to undo itself:
//! given the gradient of its output, what are the gradients of its inputs?
//! Training plays the tape forward, then backward.

use crate::attention::{self, Attention, Place, Way};
use crate::dice::Dice;
use crate::fuse::Fuse;
use crate::gpu::{Gpu, Tensor};
use crate::product::GROUP;
use crate::small;

/// A value on the tape, named by its position.
pub type Var = usize;
type Backward = Box<dyn Fn(&Gpu, &Tensor) -> Vec<(Var, Tensor)>>;

pub struct Node {
    pub name: &'static str,
    pub value: Tensor,
    pub grad: Option<Tensor>,
    backward: Option<Backward>,
    /// Does anybody want its gradient? Nothing is computed for the others.
    pub needs: bool,
    /// For `embed`: the table and the ids. Only these rows of the table have a gradient.
    rows: Option<(Var, Tensor)>,
}

pub struct Tape<'a> {
    pub gpu: &'a Gpu,
    pub nodes: Vec<Node>,
    /// Forget every value and gradient as soon as the way back has used it. Then a fused kernel need not write it.
    forgets: bool,
    /// Weights get no gradient. Only what `learn` puts on the tape does, see small.rs.
    frozen: bool,
    /// What `learn` has put on the tape, in that order.
    pub learned: Vec<Var>,
    /// What a norm adds to the mean of the squares, so that it never divides by 0.
    pub floor: f32,
    /// What `drop` does; None: nothing.
    pub dice: Option<Dice>,
}

impl<'a> Tape<'a> {
    pub fn new(gpu: &'a Gpu) -> Tape<'a> {
        Tape { gpu, nodes: vec![], forgets: false, frozen: false, learned: vec![], floor: 1e-6, dice: None }
    }

    /// For training: after the way back, only the gradients of the inputs and the last value are still there.
    pub fn forgetful(gpu: &'a Gpu) -> Tape<'a> {
        Tape { forgets: true, ..Tape::new(gpu) }
    }

    /// For training a small part beside weights that stay as they are.
    pub fn tuning(gpu: &'a Gpu) -> Tape<'a> {
        Tape { frozen: true, ..Tape::forgetful(gpu) }
    }

    /// The end of a way without a way back: hand over one value and forget the rest.
    pub fn finish(self, x: Var) -> Tensor {
        self.value(x)
    }

    pub fn value(&self, x: Var) -> Tensor {
        self.nodes[x].value.clone()
    }

    /// `from`: what the value was made from. If none of it needs a gradient, neither does the value.
    pub fn push(
        &mut self,
        name: &'static str,
        value: Tensor,
        from: &[Var],
        backward: Option<Backward>,
    ) -> Var {
        let needs = from.iter().any(|&x| self.nodes[x].needs);
        let backward = backward.filter(|_| needs);
        self.nodes.push(Node { name, value, grad: None, backward, needs, rows: None });
        self.nodes.len() - 1
    }

    /// A value that comes from outside, such as a weight.
    pub fn input(&mut self, name: &'static str, value: &Tensor) -> Var {
        let var = self.push(name, value.clone(), &[], None);
        self.nodes[var].needs = !self.frozen;
        var
    }

    /// A value from outside that is to learn, even beside frozen weights.
    pub fn learn(&mut self, name: &'static str, value: &Tensor) -> Var {
        let var = self.input(name, value);
        self.nodes[var].needs = true;
        self.learned.push(var);
        var
    }

    /// Walk the tape from the end to the start, handing gradients back.
    pub fn backward(&mut self, from: Var, seed: Tensor) {
        self.nodes[from].grad = Some(seed);
        for i in (0..=from).rev() {
            let node = &self.nodes[i];
            if node.grad.is_none() {
                self.forget(i, from); // below everything that learns
                continue;
            }
            let (Some(grad), Some(backward)) = (&node.grad, &node.backward) else { continue };
            if self.add_rows(node, grad) {
                self.forget(i, from);
                continue;
            }
            for (input, new) in backward(self.gpu, grad) {
                if !self.nodes[input].needs {
                    continue;
                }
                // A value used twice receives two gradients: add them.
                let total = match &self.nodes[input].grad {
                    Some(old) => add(self.gpu, old, &new),
                    None => new,
                };
                self.nodes[input].grad = Some(total);
            }
            self.forget(i, from);
        }
    }

    /// Nobody will ask for this any more.
    fn forget(&mut self, i: Var, last: Var) {
        if self.forgets {
            let value = if i == last { self.value(i) } else { self.gpu.empty([0, 0, 0]) };
            let (name, needs) = (self.nodes[i].name, self.nodes[i].needs);
            self.nodes[i] = Node { name, value, grad: None, backward: None, needs, rows: None };
        }
    }

    /// The gradient of `embed` is 0 but for a few rows. If the table has a gradient already, add those rows in place.
    fn add_rows(&self, node: &Node, grad: &Tensor) -> bool {
        let Some((table, ids)) = &node.rows else { return false };
        let Some(total) = &self.nodes[*table].grad else { return false };
        // Another node may have been handed the same memory as its gradient.
        let ours =
            self.nodes.iter().filter_map(|node| node.grad.as_ref()).filter(|x| x.is(total)).count() == 1;
        if self.gpu.fuse.get() < Fuse::Best || !ours {
            return false;
        }
        let [_, count, cols] = grad.shape;
        self.gpu.run("embed_add", &[ids, grad, total], &[count as u32, cols as u32], [cols, count, 1]);
        true
    }

    /// C = A x B, or A x Bᵀ.  Back: dA = dC x Bᵀ and dB = Aᵀ x dC.
    pub fn matmul(&mut self, a: Var, b: Var, flip_b: bool) -> Var {
        let (x, y) = (self.value(a), self.value(b));
        if self.frozen || y.beside.is_some() {
            return small::matmul(self, a, b, flip_b);
        }
        let c = self.gpu.matmul(&x, false, &y, flip_b);
        let backward = move |gpu: &Gpu, dc: &Tensor| {
            assert!(!y.four, "4-bit weights cannot be trained");
            let da = gpu.matmul(dc, false, &y, !flip_b);
            let db = if flip_b { gpu.matmul(dc, true, &x, false) } else { gpu.matmul(&x, true, dc, false) };
            vec![(a, da), (b, db)]
        };
        self.push("matmul", c, &[a, b], Some(Box::new(backward)))
    }

    /// y = a + b.  Back: both receive the gradient unchanged.
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let y = add(self.gpu, &self.value(a), &self.value(b));
        self.push("add", y, &[a, b], Some(Box::new(move |_, dy| vec![(a, dy.clone()), (b, dy.clone())])))
    }

    /// y = a * b, number by number; a single row b is used for every row of a.
    /// Back: da = dy * b and db = dy * a, added up over the rows that used it.
    pub fn multiply(&mut self, a: Var, b: Var) -> Var {
        let (x, w) = (self.value(a), self.value(b));
        assert!(x.shape == w.shape || w.shape == [1, 1, x.shape[2]], "{:?} * {:?}", x.shape, w.shape);
        let times = |gpu: &Gpu, x: &Tensor, w: &Tensor| {
            let y = gpu.empty(x.shape);
            gpu.run("multiply", &[x, w, &y], &[w.len() as u32], [x.len(), 1, 1]);
            y
        };
        let y = times(self.gpu, &x, &w);
        let needed = self.nodes[b].needs;
        let backward = move |gpu: &Gpu, dy: &Tensor| {
            if !needed {
                return vec![(a, times(gpu, dy, &w))]; // b is a frozen weight
            }
            if gpu.fuse.get() > Fuse::Off && w.len() == x.len() {
                return vec![(a, times(gpu, dy, &w)), (b, times(gpu, dy, &x))]; // nothing to add up
            }
            let db = gpu.empty(w.shape);
            let params = [w.len() as u32, (x.len() / w.len()) as u32];
            if gpu.fuse.get() == Fuse::Best {
                gpu.run_groups("multiply_columns", &[&x, dy, &db], &params, [w.len(), 1], GROUP, &[]);
            } else {
                gpu.run("multiply_back", &[&x, dy, &db], &params, [w.len(), 1, 1]);
            }
            vec![(a, times(gpu, dy, &w)), (b, db)]
        };
        self.push("multiply", y, &[a, b], Some(Box::new(backward)))
    }

    /// Negative numbers become 0.  Back: the gradient passes only where x was positive.
    pub fn relu(&mut self, a: Var) -> Var {
        self.each("relu", "relu_back", a)
    }

    /// A relu without the corner.
    pub fn silu(&mut self, a: Var) -> Var {
        self.each("silu", "silu_back", a)
    }

    fn each(&mut self, name: &'static str, back: &'static str, a: Var) -> Var {
        let x = self.value(a);
        let y = self.gpu.empty(x.shape);
        self.gpu.run(name, &[&x, &y], &[], [x.len(), 1, 1]);
        let backward = move |gpu: &Gpu, dy: &Tensor| {
            let dx = gpu.empty(x.shape);
            gpu.run(back, &[&x, dy, &dx], &[], [x.len(), 1, 1]);
            vec![(a, dx)]
        };
        self.push(name, y, &[a], Some(Box::new(backward)))
    }

    /// Turn every row by the angles of its place: this is how a word knows where it stands.
    /// Back: turn the gradient the other way.
    pub fn rotate(&mut self, a: Var, turns: &Tensor) -> Var {
        self.turn(a, turns, false)
    }

    /// The same. A point is two numbers that are half a row apart, or two `neighbours`.
    pub fn turn(&mut self, a: Var, turns: &Tensor, neighbours: bool) -> Var {
        let kernel = if neighbours { "rotate_neighbours" } else { "rotate" };
        let (x, turns) = (self.value(a), turns.clone());
        let turn = move |gpu: &Gpu, x: &Tensor, way: f32| {
            let y = gpu.empty(x.shape);
            let params = [turns.shape[1] as u32, turns.shape[2] as u32, way.to_bits()];
            gpu.run(kernel, &[x, &turns, &y], &params, [x.len(), 1, 1]);
            y
        };
        let y = turn(self.gpu, &x, 1.0);
        self.push("rotate", y, &[a], Some(Box::new(move |gpu, dy| vec![(a, turn(gpu, dy, -1.0))])))
    }

    /// The same numbers under another shape.  Back: the old shape again.
    pub fn reshape(&mut self, a: Var, shape: [usize; 3]) -> Var {
        let x = self.value(a);
        let y = x.reshape(shape);
        self.push("reshape", y, &[a], Some(Box::new(move |_, dy| vec![(a, dy.reshape(x.shape))])))
    }

    /// Bring every row to the same length.
    pub fn rmsnorm(&mut self, a: Var) -> Var {
        let x = self.value(a);
        let y = self.gpu.empty(x.shape);
        let [batch, rows, cols] = x.shape;
        let params = [cols as u32, self.floor.to_bits()];
        self.gpu.run("rmsnorm", &[&x, &y], &params, [batch * rows, 1, 1]);
        let backward = move |gpu: &Gpu, dy: &Tensor| {
            let dx = gpu.empty(x.shape);
            gpu.run("rmsnorm_back", &[&x, dy, &dx], &params, [batch * rows, 1, 1]);
            vec![(a, dx)]
        };
        self.push("rmsnorm", y, &[a], Some(Box::new(backward)))
    }

    /// Scores to shares, one row at a time. Row 0 is character number `start` of the
    /// text, and no row may look at a later character. After `chars` rows the text starts
    /// over: another head, asking the same keys.
    pub fn softmax(&mut self, a: Var, scale: f32, start: usize, chars: usize) -> Var {
        let x = self.value(a);
        let y = self.gpu.empty(x.shape);
        let [batch, rows, cols] = x.shape;
        let params = [chars as u32, cols as u32, start as u32, scale.to_bits()];
        self.gpu.run("softmax", &[&x, &y], &params, [batch * rows, 1, 1]);
        let shares = y.clone();
        let backward = move |gpu: &Gpu, dy: &Tensor| {
            let dx = gpu.empty(shares.shape);
            gpu.run("softmax_back", &[&shares, dy, &dx], &params, [batch * rows, 1, 1]);
            vec![(a, dx)]
        };
        self.push("softmax", y, &[a], Some(Box::new(backward)))
    }

    /// matmul, softmax and matmul in one, without the table of scores between them.  Back: the shares are worked out
    /// again, from two numbers that were kept for every row.
    pub fn attention(&mut self, way: Way, q: Var, k: Var, v: Var, start: usize, chars: usize) -> Var {
        let (place, inputs) = (Place { start, chars }, [q, k, v].map(|x| self.value(x)));
        let [y, kept] = attention::forward(self.gpu, way, inputs.each_ref(), place);
        let mixed = y.clone();
        let backward = move |gpu: &Gpu, dy: &Tensor| {
            let [dq, dk, dv] = attention::backward(gpu, inputs.each_ref(), [&mixed, &kept], dy, place);
            vec![(q, dq), (k, dk), (v, dv)]
        };
        self.push("attention", y, &[q, k, v], Some(Box::new(backward)))
    }

    /// One row of the table per id.  Back: each table row adds up the places it was used.
    pub fn embed(&mut self, table: Var, ids: &Tensor) -> Var {
        let (t, all, ids) = (self.value(table), ids.clone(), ids.clone());
        let [_, rows, cols] = t.shape;
        let y = self.gpu.empty([1, ids.len(), cols]);
        if t.four {
            self.gpu.run("embed_four", &[&t, &ids, &y], &[cols as u32, rows as u32], [cols, ids.len(), 1]);
        } else {
            self.gpu.run("embed", &[&t, &ids, &y], &[cols as u32], [cols, ids.len(), 1]);
        }
        let backward = move |gpu: &Gpu, dy: &Tensor| {
            let dt = gpu.empty(t.shape);
            let params = [ids.len() as u32, cols as u32];
            gpu.run("embed_back", &[&ids, dy, &dt], &params, [cols, rows, 1]);
            vec![(table, dt)]
        };
        let var = self.push("embed", y, &[table], Some(Box::new(backward)));
        self.nodes[var].rows = Some((table, all));
        var
    }

    /// [1, batch * chars, dim] to [batch * heads, chars, dim / heads].
    pub fn split_heads(&mut self, a: Var, batch: usize, heads: usize) -> Var {
        let [_, rows, dim] = self.value(a).shape;
        let shape = [batch * heads, rows / batch, dim / heads];
        self.swap_axes("split_heads", a, [rows / batch, heads, dim / heads], shape)
    }

    /// The way back: [batch * heads, chars, width] to [1, batch * chars, heads * width].
    pub fn merge_heads(&mut self, a: Var, heads: usize) -> Var {
        let [stack, chars, width] = self.value(a).shape;
        let shape = [1, stack / heads * chars, heads * width];
        self.swap_axes("merge_heads", a, [heads, chars, width], shape)
    }

    fn swap_axes(&mut self, name: &'static str, a: Var, [m, n, width]: [usize; 3], shape: [usize; 3]) -> Var {
        let swap = move |gpu: &Gpu, x: &Tensor, m: usize, n: usize, shape| {
            if gpu.fuse.get() > Fuse::Off && (m == 1 || n == 1) {
                return x.reshape(shape); // every number is in its place already
            }
            let y = gpu.empty(shape);
            gpu.run("swap_axes", &[x, &y], &[m as u32, n as u32, width as u32, 0], [x.len(), 1, 1]);
            y
        };
        let x = self.value(a);
        let y = swap(self.gpu, &x, m, n, shape);
        let backward = move |gpu: &Gpu, dy: &Tensor| vec![(a, swap(gpu, dy, n, m, x.shape))];
        self.push(name, y, &[a], Some(Box::new(backward)))
    }

    /// The rows of `old`, then the rows of `a`. Only writing uses it, so it has no way back.
    pub fn append(&mut self, old: &Tensor, a: Var) -> Var {
        let x = self.value(a);
        if self.gpu.attention.get() != Attention::Table {
            let y = attention::append(self.gpu, old, &x);
            return self.push("append", y, &[a], None);
        }
        let ([stack, before, cols], new) = (old.shape, x.shape[1]);
        let y = self.gpu.empty([stack, before + new, cols]);
        let params = [before as u32, new as u32, cols as u32, 0];
        self.gpu.run("stack_rows", &[old, &x, &y], &params, [cols, before + new, stack]);
        self.push("append", y, &[a], None)
    }

    /// The loss of every row.  Back: probability minus the right answer. This is the end
    /// of the tape: the gradient is that of the sum of all rows, and AdamW divides it by
    /// their number.
    pub fn cross_entropy(&mut self, a: Var, targets: &Tensor) -> Var {
        let x = self.value(a);
        let [_, rows, cols] = x.shape;
        let (loss, dx) = (self.gpu.empty([1, rows, 1]), self.gpu.empty(x.shape));
        let tensors = [&x, targets, &loss, &dx];
        if self.gpu.fuse.get() == Fuse::Best {
            self.gpu.run_groups("cross_entropy_row", &tensors, &[cols as u32], [rows, 1], GROUP, &[]);
        } else {
            self.gpu.run("cross_entropy", &tensors, &[cols as u32], [rows, 1, 1]);
        }
        self.push("cross_entropy", loss, &[a], Some(Box::new(move |_, _| vec![(a, dx.clone())])))
    }
}

fn add(gpu: &Gpu, a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.shape, b.shape);
    let y = gpu.empty(a.shape);
    gpu.run("add", &[a, b, &y], &[], [a.len(), 1, 1]);
    y
}
