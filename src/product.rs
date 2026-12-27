//! C = A x B: which kernel does it, and with how many threads? Everything is decided here, from the shape alone.

/// The first two ways are kept to check the last one and to compare with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    /// One thread per cell. Slow, but nobody can get it wrong: the reference.
    Plain,
    /// Tiles of 4 x 4 cells where the shape allows it, as in the first six episodes.
    Tiled,
    /// The fastest we have for the shape.
    Best,
}

/// A stack of products: C is rows x cols, every cell adds up `inner` products.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub batch: usize,
    pub rows: usize,
    pub cols: usize,
    pub inner: usize,
    /// B lies on its side: what the product needs as a column is a row in memory.
    pub flip_b: bool,
}

/// A SIMD group: threads that walk together.
pub const GROUP: usize = 32;
/// The cells one SIMD group computes with the matrix units; blocks.metal has the same two numbers.
pub const BLOCK: [usize; 2] = [16, 32];

impl Shape {
    /// The threads that cover all cells with blocks: a SIMD group for each. The last ones may stick out.
    pub fn blocks(&self) -> [usize; 3] {
        [GROUP * self.cols.div_ceil(BLOCK[1]), self.rows.div_ceil(BLOCK[0]), self.batch]
    }
}

/// The name of the kernel and its grid of threads. `units`: this Mac can use the matrix units.
pub fn choose(way: Way, units: bool, shape: Shape) -> (&'static str, [usize; 3]) {
    let Shape { batch, rows, cols, inner, flip_b } = shape;
    let plain = ("matmul", [cols, rows, batch]);
    let fits = [rows, cols, inner].iter().all(|n| n % 4 == 0);
    let tiled = if fits { ("matmul_tiled", [cols / 4, rows / 4, batch]) } else { plain };
    match way {
        Way::Plain => plain,
        Way::Tiled => tiled,
        // Many heads, each with a row or two: that is attention while writing. It gets a kernel of its own.
        Way::Best if batch > 1 && rows < 4 => plain,
        // One row: every number of B is used once, so moving decides. A whole SIMD group fetches each row of B.
        Way::Best if rows == 1 && flip_b => ("matmul_one_row", [GROUP * cols, 1, 1]),
        // Otherwise computing decides, and the matrix units compute fastest.
        Way::Best if units => ("matmul_blocks", shape.blocks()),
        Way::Best => tiled,
    }
}
