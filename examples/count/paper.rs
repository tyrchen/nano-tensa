//! The engine on paper: the same tape as src/tape.rs, but a value here is only a shape.
//! Nothing is computed; every operation writes down the commands it would send to the GPU.

/// A stack of matrices of which only the size is known.
#[derive(Clone, Copy)]
pub struct Value {
    id: usize,
    pub shape: [usize; 3],
    /// Bytes per number.
    width: usize,
}

impl Value {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn bytes(&self) -> usize {
        self.len() * self.width
    }
}

#[derive(Default)]
pub struct Command {
    pub phase: &'static str,
    pub kernel: &'static str,
    /// The threads asked for, and the size of every block of memory handed over.
    pub grid: [usize; 3],
    pub buffers: Vec<usize>,
    pub multiplications: usize,
    /// Bytes that must come in and go out if every number is moved once.
    pub reads: usize,
    pub writes: usize,
    /// Work that is neither: ids compared one by one in embed_back.
    pub comparisons: usize,
}

type Back = Box<dyn Fn(&mut Paper) -> Vec<Value>>;

/// `commands` is what we are after. The rest is the bookkeeping of a tape.
#[derive(Default)]
pub struct Paper {
    width: usize,
    pub phase: &'static str,
    pub commands: Vec<Command>,
    pub weights: Vec<Value>,
    nodes: Vec<(Value, Back)>,
    values: usize,
}

impl Paper {
    pub fn new(width: usize) -> Paper {
        Paper { width, phase: "forward", ..Paper::default() }
    }

    pub fn value(&mut self, shape: [usize; 3]) -> Value {
        self.values += 1;
        Value { id: self.values, shape, width: self.width }
    }

    /// Ids of characters take 4 bytes each, whatever the width of the other numbers.
    pub fn ids(&mut self, count: usize) -> Value {
        Value { width: 4, ..self.value([1, 1, count]) }
    }

    pub fn weight(&mut self, shape: [usize; 3]) -> Value {
        let weight = self.value(shape);
        self.weights.push(weight);
        weight
    }

    pub fn parameters(&self) -> usize {
        self.weights.iter().map(Value::len).sum()
    }

    /// Write down one command that reads and writes each of its values in full.
    fn run(
        &mut self,
        kernel: &'static str,
        from: &[Value],
        to: &[Value],
        multiplications: usize,
        grid: [usize; 3],
    ) -> &mut Command {
        let bytes = |values: &[Value]| values.iter().map(Value::bytes).sum();
        let (phase, buffers) = (self.phase, from.iter().chain(to).map(Value::bytes).collect());
        let (reads, writes) = (bytes(from), bytes(to));
        self.commands.push(Command {
            phase,
            kernel,
            grid,
            buffers,
            multiplications,
            reads,
            writes,
            comparisons: 0,
        });
        self.commands.last_mut().unwrap()
    }

    fn push(&mut self, y: Value, back: impl Fn(&mut Paper) -> Vec<Value> + 'static) -> Value {
        self.nodes.push((y, Box::new(back)));
        y
    }

    /// From the end to the start. A value that receives a second gradient costs one more add.
    pub fn backward(&mut self, loss: Value) {
        let mut has_gradient = vec![false; self.values + 1];
        has_gradient[loss.id] = true;
        while let Some((y, back)) = self.nodes.pop() {
            if !has_gradient[y.id] {
                continue;
            }
            for x in back(self) {
                if std::mem::replace(&mut has_gradient[x.id], true) {
                    self.run("add", &[x, x], &[x], 0, [x.len(), 1, 1]);
                }
            }
        }
    }

    // ---------- the operations of the tiny engine ----------

    /// Every cell of C is a row times a column: `inner` multiplications.
    fn product(&mut self, a: Value, flip_a: bool, b: Value, flip_b: bool, c: Value) {
        let size = |x: Value, flip| if flip { [x.shape[2], x.shape[1]] } else { [x.shape[1], x.shape[2]] };
        let ([rows, inner], [inner_b, cols]) = (size(a, flip_a), size(b, flip_b));
        assert_eq!(inner, inner_b);
        // Models with fewer keys than queries let several heads share one matrix of keys.
        let batch = a.shape[0].max(b.shape[0]);
        let (kernel, grid) = if [rows, cols, inner].iter().all(|n| n % 4 == 0) {
            ("matmul_tiled", [cols / 4, rows / 4, batch])
        } else {
            ("matmul", [cols, rows, batch])
        };
        self.run(kernel, &[a, b], &[c], batch * rows * cols * inner, grid);
    }

    pub fn matmul(&mut self, a: Value, b: Value, flip_b: bool) -> Value {
        let cols = b.shape[if flip_b { 1 } else { 2 }];
        let c = self.value([a.shape[0].max(b.shape[0]), a.shape[1], cols]);
        self.product(a, false, b, flip_b, c);
        self.push(c, move |p| {
            p.product(c, false, b, !flip_b, a);
            if flip_b {
                p.product(c, true, a, false, b)
            } else {
                p.product(a, true, c, false, b)
            }
            vec![a, b]
        })
    }

    pub fn add(&mut self, a: Value, b: Value) -> Value {
        let y = self.value(a.shape);
        self.run("add", &[a, b], &[y], 0, [y.len(), 1, 1]);
        self.push(y, move |_| vec![a, b])
    }

    /// One thread per number, forward and back.
    fn each(&mut self, names: [&'static str; 2], x: Value, forward: usize, back: usize) -> Value {
        let y = self.value(x.shape);
        self.run(names[0], &[x], &[y], forward * x.len(), [x.len(), 1, 1]);
        self.push(y, move |p| {
            p.run(names[1], &[x, y], &[x], back * x.len(), [x.len(), 1, 1]);
            vec![x]
        })
    }

    pub fn relu(&mut self, x: Value) -> Value {
        self.each(["relu", "relu_back"], x, 0, 0)
    }

    pub fn rmsnorm(&mut self, x: Value) -> Value {
        let (y, rows) = (self.value(x.shape), [x.shape[0] * x.shape[1], 1, 1]);
        self.run("rmsnorm", &[x], &[y], 2 * x.len(), rows);
        self.push(y, move |p| {
            p.run("rmsnorm_back", &[x, y], &[x], 6 * x.len(), rows);
            vec![x]
        })
    }

    /// Row i sees only the first start + i + 1 scores, so only those are read.
    pub fn softmax(&mut self, x: Value, start: usize) -> Value {
        let (y, [stack, rows, cols]) = (self.value(x.shape), x.shape);
        let seen = stack * (0..rows).map(|i| (start + i + 1).min(cols)).sum::<usize>();
        let (grid, reads) = ([stack * rows, 1, 1], seen * x.width);
        self.run("softmax", &[x], &[y], 3 * seen, grid).reads = reads;
        self.push(y, move |p| {
            p.run("softmax_back", &[y, y], &[x], 3 * x.len(), grid);
            vec![x]
        })
    }

    /// Reads one row of the table per id, not the whole table.
    pub fn embed(&mut self, table: Value, ids: Value) -> Value {
        let ([_, rows, cols], count) = (table.shape, ids.len());
        let y = self.value([1, count, cols]);
        self.run("embed", &[table, ids], &[y], 0, [cols, count, 1]).reads = y.bytes() + ids.bytes();
        self.push(y, move |p| {
            let command = p.run("embed_back", &[ids, y], &[table], 0, [cols, rows, 1]);
            command.comparisons = count * rows * cols;
            vec![table]
        })
    }

    /// Cut rows into heads, or put them back: the same numbers in another order.
    pub fn swap_axes(&mut self, x: Value, shape: [usize; 3]) -> Value {
        let y = self.value(shape);
        self.run("swap_axes", &[x], &[y], 0, [x.len(), 1, 1]);
        self.push(y, move |p| {
            p.run("swap_axes", &[y], &[x], 0, [x.len(), 1, 1]);
            vec![x]
        })
    }

    /// The cache grows by copying: old rows, then new rows, into fresh memory.
    pub fn stack_rows(&mut self, before: usize, x: Value) -> Value {
        let [stack, new, cols] = x.shape;
        let (old, y) = (self.value([stack, before, cols]), self.value([stack, before + new, cols]));
        self.run("stack_rows", &[old, x], &[y], 0, [cols, before + new, stack]);
        y
    }

    pub fn cross_entropy(&mut self, x: Value) -> Value {
        let rows = x.shape[1];
        let (targets, loss) = (self.ids(rows), self.value([1, rows, 1]));
        self.run("cross_entropy", &[x, targets], &[loss, x], 0, [rows, 1, 1]);
        self.push(loss, move |_| vec![x])
    }

    /// One update of every weight; the two running averages are read and written as well.
    pub fn adamw(&mut self) {
        for w in self.weights.clone() {
            let command = self.run("adamw", &[w; 4], &[], 10 * w.len(), [w.len(), 1, 1]);
            command.writes = 3 * w.bytes();
        }
    }

    // ---------- what larger models need on top ----------

    pub fn silu(&mut self, x: Value) -> Value {
        self.each(["silu", "silu_back"], x, 1, 3)
    }

    /// Turn pairs of numbers by an angle that depends on the place. The table of cosines and
    /// sines has one number per place and column.
    pub fn rope(&mut self, x: Value) -> Value {
        let table = self.value([1, x.shape[1], x.shape[2]]);
        let y = self.value(x.shape);
        self.run("rope", &[x, table], &[y], 2 * x.len(), [x.len(), 1, 1]);
        self.push(y, move |p| {
            p.run("rope", &[y, table], &[x], 2 * x.len(), [x.len(), 1, 1]);
            vec![x]
        })
    }

    /// a x b, number by number.
    pub fn mul(&mut self, a: Value, b: Value) -> Value {
        let y = self.value(a.shape);
        self.run("mul", &[a, b], &[y], y.len(), [y.len(), 1, 1]);
        self.push(y, move |p| {
            for (x, other) in [(a, b), (b, a)] {
                p.run("mul", &[y, other], &[x], y.len(), [y.len(), 1, 1]);
            }
            vec![a, b]
        })
    }

    /// One weight per column, used by every row. Back: the rows are added up again.
    pub fn scale_columns(&mut self, x: Value) -> Value {
        let weight = self.weight([1, 1, x.shape[2]]);
        self.mul(x, weight)
    }

    pub fn shift_columns(&mut self, x: Value) -> Value {
        let (weight, y) = (self.weight([1, 1, x.shape[2]]), self.value(x.shape));
        self.run("add", &[x, weight], &[y], 0, [x.len(), 1, 1]);
        self.push(y, move |p| {
            p.run("sum_rows", &[y], &[weight], 0, [weight.len(), 1, 1]);
            vec![x, weight]
        })
    }
}
