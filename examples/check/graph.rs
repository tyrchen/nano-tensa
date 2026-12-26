//! Automatic differentiation. Every operation computes its result and notes where it came
//! from; the way back visits the notes in reverse. Six mistakes can be switched on.

use crate::tensor::Tensor;

/// A mistake planted on purpose. Every one of them compiles, runs and returns numbers.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Bug {
    None,
    /// A second gradient replaces the first instead of being added to it.
    Overwrite,
    /// Transpose changes the shape and forgets to swap the strides.
    WrongStride,
    /// The gradient of a product uses B where it needs B transposed.
    ForgottenTranspose,
    /// The gradient of a stretched row takes one copy instead of adding up all of them.
    OneCopy,
    /// The gradient of relu passes everywhere.
    NoMask,
    /// The gradient of a mean is not divided by the count.
    NoDivision,
}

/// A value in the graph, named by its position.
pub type Var = usize;

#[derive(Clone, Copy, Debug)]
pub enum Op {
    Input,
    Matmul(Var, Var),
    Transpose(Var),
    Add(Var, Var),
    Sub(Var, Var),
    Mul(Var, Var),
    Relu(Var),
    Mean(Var),
}

pub struct Node {
    pub op: Op,
    pub value: Tensor,
    pub gradient: Option<Tensor>,
}

pub struct Graph {
    pub nodes: Vec<Node>,
    /// Every gradient handed over on the way back: from, to, and the numbers.
    pub handed: Vec<(Var, Var, Tensor)>,
    bug: Bug,
}

impl Graph {
    pub fn new(bug: Bug) -> Graph {
        Graph { nodes: vec![], handed: vec![], bug }
    }

    pub fn value(&self, x: Var) -> &Tensor {
        &self.nodes[x].value
    }

    fn push(&mut self, op: Op, value: Tensor) -> Var {
        self.nodes.push(Node { op, value, gradient: None });
        self.nodes.len() - 1
    }

    pub fn input(&mut self, value: &Tensor) -> Var {
        self.push(Op::Input, value.clone())
    }

    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        self.push(Op::Matmul(a, b), self.value(a).matmul(self.value(b)))
    }

    pub fn transpose(&mut self, x: Var) -> Var {
        self.push(Op::Transpose(x), self.turn(self.value(x)))
    }

    fn turn(&self, x: &Tensor) -> Tensor {
        let mut turned = x.transpose();
        if self.bug == Bug::WrongStride {
            turned.strides = [turned.shape[1], 1];
        }
        turned
    }

    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.pair(Op::Add(a, b), a, b, |x, y| x + y)
    }

    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.pair(Op::Sub(a, b), a, b, |x, y| x - y)
    }

    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        self.pair(Op::Mul(a, b), a, b, |x, y| x * y)
    }

    /// b may be a single row: it is stretched to the shape of a.
    fn pair(&mut self, op: Op, a: Var, b: Var, f: impl Fn(f32, f32) -> f32) -> Var {
        let (a, b) = (self.value(a), self.value(b));
        self.push(op, a.zip(&b.broadcast(a.shape), f))
    }

    pub fn relu(&mut self, x: Var) -> Var {
        self.push(Op::Relu(x), self.value(x).map(|x| x.max(0.0)))
    }

    pub fn mean(&mut self, x: Var) -> Var {
        let numbers = self.value(x).numbers();
        let mean = numbers.iter().sum::<f32>() / numbers.len() as f32;
        self.push(Op::Mean(x), Tensor::new(vec![mean], [1, 1]))
    }

    /// From the result back to the inputs, given the gradient of the result: 1 for a loss.
    pub fn backward(&mut self, from: Var, seed: Tensor) {
        self.nodes[from].gradient = Some(seed);
        for i in (0..=from).rev() {
            let Some(dy) = self.nodes[i].gradient.clone() else { continue };
            for (to, new) in self.back(i, &dy) {
                assert_eq!(new.shape, self.value(to).shape, "the gradient of {:?}", self.nodes[i].op);
                self.handed.push((i, to, new.clone()));
                let total = match &self.nodes[to].gradient {
                    Some(old) if self.bug != Bug::Overwrite => old.zip(&new, |a, b| a + b),
                    _ => new,
                };
                self.nodes[to].gradient = Some(total);
            }
        }
    }

    /// The gradient of the output of node i is dy. What are the gradients of its inputs?
    fn back(&self, i: Var, dy: &Tensor) -> Vec<(Var, Tensor)> {
        match self.nodes[i].op {
            Op::Input => vec![],
            Op::Matmul(a, b) => {
                let (x, y) = (self.value(a), self.value(b));
                let da = if self.bug == Bug::ForgottenTranspose {
                    dy.matmul(y)
                } else {
                    dy.matmul(&y.transpose())
                };
                vec![(a, da), (b, x.transpose().matmul(dy))]
            }
            Op::Transpose(x) => vec![(x, self.turn(dy))],
            Op::Add(a, b) => vec![(a, dy.clone()), (b, self.shrink(dy, b))],
            Op::Sub(a, b) => vec![(a, dy.clone()), (b, self.shrink(&dy.map(|g| -g), b))],
            Op::Mul(a, b) => {
                let (x, y) = (self.value(a), self.value(b));
                let da = dy.zip(&y.broadcast(x.shape), |g, y| g * y);
                vec![(a, da), (b, self.shrink(&dy.zip(x, |g, x| g * x), b))]
            }
            Op::Relu(x) => {
                let pass = |g, x| if x > 0.0 || self.bug == Bug::NoMask { g } else { 0.0 };
                vec![(x, dy.zip(self.value(x), pass))]
            }
            Op::Mean(x) => {
                let shape = self.value(x).shape;
                let count = if self.bug == Bug::NoDivision { 1 } else { shape[0] * shape[1] };
                vec![(x, dy.broadcast(shape).map(|g| g / count as f32))]
            }
        }
    }

    /// A row that was stretched over many rows collects the gradients of all of them.
    fn shrink(&self, dy: &Tensor, to: Var) -> Tensor {
        let shape = self.value(to).shape;
        if shape == dy.shape {
            return dy.clone();
        }
        let copies = if self.bug == Bug::OneCopy { 1 } else { dy.shape[0] };
        Tensor::from_fn(shape, |_, j| (0..copies).map(|i| dy.at(i, j)).sum())
    }
}
