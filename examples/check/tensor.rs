//! A matrix is a line of numbers in memory plus a rule for walking it.

use std::rc::Rc;

/// Number (i, j) lives at address `i * strides[0] + j * strides[1]`.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub memory: Rc<Vec<f32>>,
    pub shape: [usize; 2],
    pub strides: [usize; 2],
}

impl Tensor {
    /// Row by row: one step to the right is 1, one step down is a whole row.
    pub fn new(numbers: Vec<f32>, shape: [usize; 2]) -> Tensor {
        assert_eq!(numbers.len(), shape[0] * shape[1]);
        Tensor { memory: Rc::new(numbers), shape, strides: [shape[1], 1] }
    }

    pub fn from_fn(shape: [usize; 2], mut number: impl FnMut(usize, usize) -> f32) -> Tensor {
        let all = (0..shape[0] * shape[1]).map(|n| number(n / shape[1], n % shape[1])).collect();
        Tensor::new(all, shape)
    }

    pub fn address(&self, i: usize, j: usize) -> usize {
        assert!(i < self.shape[0] && j < self.shape[1]);
        i * self.strides[0] + j * self.strides[1]
    }

    pub fn at(&self, i: usize, j: usize) -> f32 {
        self.memory[self.address(i, j)]
    }

    /// Rows become columns. No number moves; only the rule changes.
    pub fn transpose(&self) -> Tensor {
        let ([rows, cols], [down, right]) = (self.shape, self.strides);
        Tensor { memory: self.memory.clone(), shape: [cols, rows], strides: [right, down] }
    }

    /// Pretend that one row is many, or one column: a stride of 0 stays on the spot.
    pub fn broadcast(&self, shape: [usize; 2]) -> Tensor {
        let stride = |axis: usize| match self.shape[axis] {
            n if n == shape[axis] => self.strides[axis],
            1 => 0,
            n => panic!("cannot stretch {n} to {}", shape[axis]),
        };
        Tensor { memory: self.memory.clone(), shape, strides: [stride(0), stride(1)] }
    }

    /// Every address in reading order.
    pub fn walk(&self) -> Vec<usize> {
        let [rows, cols] = self.shape;
        (0..rows * cols).map(|n| self.address(n / cols, n % cols)).collect()
    }

    pub fn numbers(&self) -> Vec<f32> {
        self.walk().into_iter().map(|address| self.memory[address]).collect()
    }

    /// One result per number.
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor::from_fn(self.shape, |i, j| f(self.at(i, j)))
    }

    /// One result per pair of numbers.
    pub fn zip(&self, other: &Tensor, f: impl Fn(f32, f32) -> f32) -> Tensor {
        assert_eq!(self.shape, other.shape);
        Tensor::from_fn(self.shape, |i, j| f(self.at(i, j), other.at(i, j)))
    }

    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape[1], other.shape[0], "{:?} x {:?}", self.shape, other.shape);
        Tensor::from_fn([self.shape[0], other.shape[1]], |i, j| {
            (0..self.shape[1]).map(|k| self.at(i, k) * other.at(k, j)).sum()
        })
    }
}
