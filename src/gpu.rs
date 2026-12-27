//! The GPU: memory, tensors, and a queue of kernels to run.

use crate::attention::Attention;
use crate::four;
use crate::product::{GROUP, Shape, Way, choose};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::rc::Rc;

type Object<T> = Retained<ProtocolObject<T>>;
type Pool = Rc<RefCell<HashMap<usize, Vec<Object<dyn MTLBuffer>>>>>;
type Kernels = HashMap<String, Object<dyn MTLComputePipelineState>>;
type Open = (Object<dyn MTLCommandBuffer>, Object<dyn MTLComputeCommandEncoder>);

/// A block of memory that the CPU and the GPU share. Dropping it returns it to the pool.
struct Buffer {
    raw: Object<dyn MTLBuffer>,
    pool: Pool,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut pool = self.pool.borrow_mut();
        pool.entry(self.raw.length()).or_default().push(self.raw.clone());
    }
}

/// A stack of matrices: shape is [matrices, rows, columns], stored row by row.
#[derive(Clone)]
pub struct Tensor {
    buffer: Rc<Buffer>,
    pub shape: [usize; 3],
    /// Weights in 4 bits, see four.rs. Every other tensor has 4 bytes for a number.
    pub four: bool,
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes(&self) -> usize {
        self.buffer.raw.length()
    }

    /// Numbers from one matrix of the stack to the next. More than rows x columns in a cache with room to grow.
    pub fn stride(&self) -> usize {
        self.bytes() / 4 / self.shape[0]
    }

    /// The same numbers under another shape; nothing is copied.
    pub fn reshape(&self, shape: [usize; 3]) -> Tensor {
        assert_eq!(self.len(), shape.iter().product());
        Tensor { buffer: self.buffer.clone(), shape, four: self.four }
    }
}

pub struct Gpu {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    kernels: Kernels,
    open: RefCell<Option<Open>>,
    pool: Pool,
    /// Time the GPU itself has spent working, from its own clock.
    pub seconds: Cell<f64>,
    /// How to multiply matrices.
    pub way: Cell<Way>,
    /// How to compute attention.
    pub attention: Cell<Attention>,
    /// Why the matrix units cannot be used, if they cannot.
    pub no_units: Option<String>,
}

/// A panic can leave an encoder open, and Metal ends the whole program if nobody closes it.
impl Drop for Gpu {
    fn drop(&mut self) {
        if let Some((_, encoder)) = self.open.get_mut().take() {
            encoder.endEncoding();
        }
    }
}

impl Default for Gpu {
    fn default() -> Gpu {
        Gpu::new()
    }
}

impl Gpu {
    pub fn new() -> Gpu {
        Gpu::with_sources(include_str!("kernels.metal"), include_str!("blocks.metal"))
    }

    /// The engine as it was in episodes 1 to 6. The examples that made the numbers of those films use it,
    /// so that they still measure the same thing.
    pub fn as_filmed() -> Gpu {
        Gpu::with_kernels(include_str!("kernels.metal"))
    }

    /// The same for the lessons of those episodes: they put their own kernels in place of some of the engine's.
    pub fn with_kernels(source: &str) -> Gpu {
        let gpu = Gpu::with_sources(source, include_str!("blocks.metal"));
        gpu.way.set(Way::Tiled);
        gpu.attention.set(Attention::Table);
        gpu
    }

    pub fn with_sources(kernels: &str, blocks: &str) -> Gpu {
        Gpu::compiled(&[kernels, include_str!("four.metal")].concat(), blocks)
    }

    pub fn compiled(kernels: &str, blocks: &str) -> Gpu {
        let attention = [include_str!("attention.metal"), include_str!("attention_blocks.metal")];
        Gpu::with_attention(kernels, blocks, attention)
    }

    /// `blocks` and the second file for attention need Metal 4. Without them the engine still runs, only slower.
    pub fn with_attention(kernels: &str, blocks: &str, [rows, many_rows]: [&str; 2]) -> Gpu {
        let device = MTLCreateSystemDefaultDevice().expect("this program needs a Metal GPU");
        let compile = |source: &str| -> Result<Kernels, String> {
            let source = NSString::from_str(source);
            let library =
                device.newLibraryWithSource_options_error(&source, None).map_err(|e| e.to_string())?;
            let kernel = |name: Retained<NSString>| {
                let function = library.newFunctionWithName(&name).ok_or("no such kernel")?;
                let kernel = device.newComputePipelineStateWithFunction_error(&function);
                Ok((name.to_string(), kernel.map_err(|e| e.to_string())?))
            };
            library.functionNames().into_iter().map(kernel).collect()
        };
        let mut kernels = compile(&[kernels, rows].concat()).expect("kernels");
        let blocks = compile(blocks).and_then(|blocks| Ok((blocks, compile(many_rows)?)));
        let no_units = blocks.as_ref().err().cloned();
        let (blocks, many_rows) = blocks.unwrap_or_default();
        kernels.extend(blocks);
        kernels.extend(many_rows);
        let mut gpu = Gpu {
            kernels,
            queue: device.newCommandQueue().unwrap(),
            device,
            open: RefCell::default(),
            pool: Pool::default(),
            seconds: Cell::new(0.0),
            way: Cell::new(Way::Best),
            attention: Cell::new(Attention::Best),
            no_units,
        };
        if gpu.no_units.is_none() {
            let fits = gpu.empty([1, 1, 1]);
            gpu.run("attend_fits", &[&fits], &[], [32, 1, 1]);
            if gpu.read(&fits) != [1.0] {
                gpu.no_units = Some("a product cannot take the registers of another".into());
            }
            gpu.seconds.set(0.0);
        }
        gpu
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Bytes this program holds on the GPU, in use or waiting in the pool.
    pub fn memory(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    /// Give the memory in the pool back to the system. Writing needs this: the cache grows with
    /// every token, so the old pieces never have the right size again.
    pub fn tidy(&self) {
        self.pool.borrow_mut().clear();
    }

    /// Memory for a tensor. Its content is whatever was there before.
    pub fn empty(&self, shape: [usize; 3]) -> Tensor {
        Tensor { buffer: self.memory_of(shape.iter().product::<usize>() * 4), shape, four: false }
    }

    fn memory_of(&self, bytes: usize) -> Rc<Buffer> {
        let reused = self.pool.borrow_mut().get_mut(&bytes).and_then(Vec::pop);
        let raw = reused.unwrap_or_else(|| {
            let shared = MTLResourceOptions::StorageModeShared;
            self.device.newBufferWithLength_options(bytes, shared).expect("out of memory")
        });
        Rc::new(Buffer { raw, pool: self.pool.clone() })
    }

    fn upload<T: Copy>(&self, data: &[T], shape: [usize; 3]) -> Tensor {
        assert!(size_of::<T>() == 4 && data.len() == shape.iter().product());
        self.wait(); // the memory we get may still be in use by queued work
        let tensor = self.empty(shape);
        let memory = tensor.buffer.raw.contents().cast::<T>();
        unsafe { memory.copy_from_nonoverlapping(NonNull::from(data).cast(), data.len()) };
        tensor
    }

    pub fn tensor(&self, data: &[f32], shape: [usize; 3]) -> Tensor {
        self.upload(data, shape)
    }

    /// A matrix of 4-bit weights, as four.rs lays it out.
    pub fn four(&self, data: &[u8], shape: [usize; 3]) -> Tensor {
        assert_eq!(data.len(), four::bytes(shape[1], shape[2]));
        self.wait();
        let buffer = self.memory_of(data.len());
        let memory = buffer.raw.contents().cast::<u8>();
        unsafe { memory.copy_from_nonoverlapping(NonNull::from(data).cast(), data.len()) };
        Tensor { buffer, shape, four: true }
    }

    pub fn ids(&self, data: &[u32]) -> Tensor {
        self.upload(data, [1, 1, data.len()])
    }

    /// Wait for the GPU, then copy a tensor back.
    pub fn read(&self, tensor: &Tensor) -> Vec<f32> {
        assert!(!tensor.four, "4-bit weights are not a row of floats");
        assert_eq!(tensor.bytes(), 4 * tensor.len(), "a cache with room to grow is not one row of floats");
        self.wait();
        let memory = tensor.buffer.raw.contents().cast::<f32>();
        unsafe { std::slice::from_raw_parts(memory.as_ptr(), tensor.len()) }.to_vec()
    }

    /// Queue one kernel: its tensors, its parameters, and its grid of threads.
    pub fn run(&self, name: &str, tensors: &[&Tensor], params: &[u32], grid: [usize; 3]) {
        let tall = if grid[1] > 1 {
            self.kernels[name].maxTotalThreadsPerThreadgroup().min(1024) / GROUP
        } else {
            1
        };
        self.send(name, tensors, params, grid, [GROUP, tall, 1], &[]);
    }

    /// The same for a kernel whose threads work together: how many threadgroups, the threads in each, and the bytes
    /// they share.
    pub fn run_groups(
        &self,
        name: &str,
        tensors: &[&Tensor],
        params: &[u32],
        [wide, high]: [usize; 2],
        threads: usize,
        shared: &[usize],
    ) {
        self.send(name, tensors, params, [wide * threads, high, 1], [threads, 1, 1], shared);
    }

    fn send(
        &self,
        name: &str,
        tensors: &[&Tensor],
        params: &[u32],
        grid: [usize; 3],
        group: [usize; 3],
        shared: &[usize],
    ) {
        let mut open = self.open.borrow_mut();
        let (_, encoder) = open.get_or_insert_with(|| {
            let commands = self.queue.commandBuffer().unwrap();
            let encoder = commands.computeCommandEncoder().unwrap();
            (commands, encoder)
        });
        encoder.setComputePipelineState(&self.kernels[name]);
        unsafe {
            for (i, tensor) in tensors.iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(&tensor.buffer.raw), 0, i);
            }
            if !params.is_empty() {
                let bytes = NonNull::from(params).cast();
                encoder.setBytes_length_atIndex(bytes, size_of_val(params), tensors.len());
            }
            for (i, bytes) in shared.iter().enumerate() {
                encoder.setThreadgroupMemoryLength_atIndex(*bytes, i);
            }
        }
        let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
        encoder.dispatchThreads_threadsPerThreadgroup(size(grid), size(group));
    }

    /// Send the queued kernels to the GPU and wait until they are done.
    pub fn wait(&self) {
        let Some((commands, encoder)) = self.open.borrow_mut().take() else { return };
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        assert!(commands.error().is_none(), "GPU error: {:?}", commands.error());
        self.seconds.set(self.seconds.get() + commands.GPUEndTime() - commands.GPUStartTime());
    }

    /// C = A x B for every matrix in the stack; `flip` uses a matrix transposed.
    pub fn matmul(&self, a: &Tensor, flip_a: bool, b: &Tensor, flip_b: bool) -> Tensor {
        let ([batch, mut rows, mut inner], [_, mut inner_b, mut cols]) = (a.shape, b.shape);
        let (mut a_step, mut b_step) = ([inner, 1], [cols, 1]);
        if flip_a {
            (rows, inner) = (inner, rows);
            a_step.reverse();
        }
        if flip_b {
            (inner_b, cols) = (cols, inner_b);
            b_step.reverse();
        }
        assert!(inner == inner_b && batch == b.shape[0], "{:?} x {:?}", a.shape, b.shape);
        let c = self.empty([batch, rows, cols]);
        // The keys and values of a cache may have room behind them.
        let sizes = [rows * inner, if b.four { inner * cols } else { b.stride() }];
        let [[ar, ac], [br, bc], [a_size, b_size]] = [a_step, b_step, sizes];
        let params = [rows, cols, inner, ar, ac, a_size, br, bc, b_size].map(|n| n as u32);
        let shape = Shape { batch, rows, cols, inner, flip_b };
        if b.four {
            // Good for writing and reading. The way back needs weights that can change a little: FP32.
            assert!(batch == 1 && !flip_a && flip_b, "4-bit weights cannot be trained");
            if rows == 1 {
                self.run("matmul_four", &[a, b, &c], &params, [GROUP * cols, 1, 1]);
                return c;
            }
            let opened = self.empty(b.shape);
            self.run("open_four", &[b, &opened], &[b.len() as u32], [b.len(), 1, 1]);
            return self.matmul(a, flip_a, &opened, flip_b);
        }
        let (mut kernel, grid) = choose(self.way.get(), self.no_units.is_none(), shape);
        if kernel == "matmul_blocks" {
            // The matrix units want to know when they are compiled which matrix is flipped.
            kernel = [["matmul_blocks", "matmul_blocks_b"], ["matmul_blocks_a", "matmul_blocks_ab"]]
                [usize::from(flip_a)][usize::from(flip_b)];
        }
        self.run(kernel, &[a, b, &c], &params, grid);
        c
    }
}
