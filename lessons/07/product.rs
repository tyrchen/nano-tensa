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
        // >>> 第 4 处:要多少块才能盖住全部的格子,每一块一组线程
        todo!("第 4 处:横着多少个线程,竖着多少块,几个矩阵")
        // <<<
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
        // >>> 第 5 处:哪种形状用哪个内核。每个内核要多少线程,看它的注释
        Way::Best => todo!("第 5 处:按形状选内核"),
        // <<<
    }
}
