//! The GPU: memory, tensors, and a queue of kernels to run.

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
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The same numbers under another shape; nothing is copied.
    pub fn reshape(&self, shape: [usize; 3]) -> Tensor {
        assert_eq!(self.len(), shape.iter().product());
        Tensor { buffer: self.buffer.clone(), shape }
    }
}

pub struct Gpu {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    kernels: HashMap<String, Object<dyn MTLComputePipelineState>>,
    open: RefCell<Option<Open>>,
    pool: Pool,
    /// Time the GPU itself has spent working, from its own clock.
    pub seconds: Cell<f64>,
    /// Use the tiled matmul where the shape allows it.
    pub tiled: Cell<bool>,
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
        Gpu::with_kernels(include_str!("kernels.metal"))
    }

    /// The lessons put their own kernels in place of some of the engine's.
    pub fn with_kernels(source: &str) -> Gpu {
        let device = MTLCreateSystemDefaultDevice().expect("this program needs a Metal GPU");
        let source = NSString::from_str(source);
        let library = device.newLibraryWithSource_options_error(&source, None).expect("kernels");
        let compile = |name: Retained<NSString>| {
            let function = library.newFunctionWithName(&name).unwrap();
            let kernel = device.newComputePipelineStateWithFunction_error(&function).unwrap();
            (name.to_string(), kernel)
        };
        Gpu {
            kernels: library.functionNames().into_iter().map(compile).collect(),
            queue: device.newCommandQueue().unwrap(),
            device,
            open: RefCell::default(),
            pool: Pool::default(),
            seconds: Cell::new(0.0),
            tiled: Cell::new(true),
        }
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
        let bytes = shape.iter().product::<usize>() * 4;
        let reused = self.pool.borrow_mut().get_mut(&bytes).and_then(Vec::pop);
        let raw = reused.unwrap_or_else(|| {
            let shared = MTLResourceOptions::StorageModeShared;
            self.device.newBufferWithLength_options(bytes, shared).expect("out of memory")
        });
        Tensor { buffer: Rc::new(Buffer { raw, pool: self.pool.clone() }), shape }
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

    pub fn ids(&self, data: &[u32]) -> Tensor {
        self.upload(data, [1, 1, data.len()])
    }

    /// Wait for the GPU, then copy a tensor back.
    pub fn read(&self, tensor: &Tensor) -> Vec<f32> {
        self.wait();
        let memory = tensor.buffer.raw.contents().cast::<f32>();
        unsafe { std::slice::from_raw_parts(memory.as_ptr(), tensor.len()) }.to_vec()
    }

    /// Queue one kernel: its tensors, its parameters, and its grid of threads.
    pub fn run(&self, name: &str, tensors: &[&Tensor], params: &[u32], grid: [usize; 3]) {
        let mut open = self.open.borrow_mut();
        let (_, encoder) = open.get_or_insert_with(|| {
            let commands = self.queue.commandBuffer().unwrap();
            let encoder = commands.computeCommandEncoder().unwrap();
            (commands, encoder)
        });
        let kernel = &self.kernels[name];
        encoder.setComputePipelineState(kernel);
        unsafe {
            for (i, tensor) in tensors.iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(&tensor.buffer.raw), 0, i);
            }
            if !params.is_empty() {
                let bytes = NonNull::from(params).cast();
                encoder.setBytes_length_atIndex(bytes, size_of_val(params), tensors.len());
            }
        }
        let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
        let tall = if grid[1] > 1 { kernel.maxTotalThreadsPerThreadgroup().min(1024) / 32 } else { 1 };
        encoder.dispatchThreads_threadsPerThreadgroup(size(grid), size([32, tall, 1]));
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
        let sizes = [rows * inner, inner * cols];
        let [[ar, ac], [br, bc], [a_size, b_size]] = [a_step, b_step, sizes];
        let params = [rows, cols, inner, ar, ac, a_size, br, bc, b_size].map(|n| n as u32);
        if self.tiled.get() && [rows, cols, inner].iter().all(|n| n % 4 == 0) {
            self.run("matmul_tiled", &[a, b, &c], &params, [cols / 4, rows / 4, batch]);
        } else {
            self.run("matmul", &[a, b, &c], &params, [cols, rows, batch]);
        }
        c
    }
}
