//! The GPU, with everything open that the engine keeps closed: which version of a kernel, how many
//! threads, how large a threadgroup. Times come from the GPU's own clock, as in src/bench.rs.

use crate::idle::Quiet;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::cell::{OnceCell, RefCell};
use std::ptr::NonNull;

type Object<T> = Retained<ProtocolObject<T>>;
pub type Kernel = Object<dyn MTLComputePipelineState>;
pub type Memory = Object<dyn MTLBuffer>;

pub struct Chip {
    pub quiet: Quiet,
    pub device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    pace: OnceCell<(Kernel, Memory)>,
    /// The block being measured, and how many measurements it has had.
    place: RefCell<(String, usize)>,
}

/// How a kernel is spread out: all threads, threads per threadgroup, bytes of threadgroup memory.
pub struct Spread {
    pub threads: usize,
    pub group: usize,
    pub shared: usize,
}

impl Chip {
    pub fn new(quiet: Quiet) -> Chip {
        let device = MTLCreateSystemDefaultDevice().expect("this program needs a Metal GPU");
        Chip {
            quiet,
            queue: device.newCommandQueue().unwrap(),
            device,
            pace: OnceCell::new(),
            place: RefCell::default(),
        }
    }

    /// Compile one version of a kernel, with its settings written in front as #defines.
    pub fn kernel(&self, source: &str, name: &str, settings: &[(&str, &str)]) -> Result<Kernel, String> {
        let defines: String =
            settings.iter().map(|(key, value)| format!("#define {key} {value}\n")).collect();
        let source = NSString::from_str(&(defines + source));
        let library =
            self.device.newLibraryWithSource_options_error(&source, None).map_err(|e| e.to_string())?;
        let function = library.newFunctionWithName(&NSString::from_str(name)).ok_or("no such kernel")?;
        self.device.newComputePipelineStateWithFunction_error(&function).map_err(|e| e.to_string())
    }

    pub fn start_block(&self, name: &str) {
        self.place.replace((name.to_string(), 0));
    }

    /// Where the next measurement of this block is kept.
    pub fn next_place(&self) -> String {
        let mut place = self.place.borrow_mut();
        place.1 += 1;
        format!("out/limits/{}/{}.txt", place.0, place.1)
    }

    /// How fast the chip runs right now, in GFLOPS: a short version of the ruler of episode 1. A hot chip,
    /// or one that has to save power, runs slower although nobody disturbs it.
    pub fn pace(&self) -> f64 {
        let threads = 1 << 20;
        let (kernel, out) = self.pace.get_or_init(|| {
            (self.kernel(include_str!("limits.metal"), "chains", &[]).unwrap(), self.memory(threads * 16))
        });
        let spread = Spread { threads, group: 32, shared: 0 };
        let speed = || (threads * 512 * 64) as f64 / self.run(kernel, &[out], &512u32, &spread) / 1e9;
        (0..6).map(|_| speed()).fold(0.0, f64::max)
    }

    pub fn memory(&self, bytes: usize) -> Memory {
        let shared = MTLResourceOptions::StorageModeShared;
        self.device.newBufferWithLength_options(bytes, shared).expect("out of memory")
    }

    /// Run a kernel once and wait. Returns the seconds the GPU spent on it.
    pub fn run<P>(&self, kernel: &Kernel, memory: &[&Memory], params: &P, spread: &Spread) -> f64 {
        let commands = self.queue.commandBuffer().unwrap();
        let encoder = commands.computeCommandEncoder().unwrap();
        encoder.setComputePipelineState(kernel);
        unsafe {
            for (i, memory) in memory.iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(memory), 0, i);
            }
            let bytes = NonNull::from(params).cast();
            encoder.setBytes_length_atIndex(bytes, size_of::<P>(), memory.len());
            if spread.shared > 0 {
                encoder.setThreadgroupMemoryLength_atIndex(spread.shared, 0);
            }
        }
        let line = |width| MTLSize { width, height: 1, depth: 1 };
        encoder.dispatchThreads_threadsPerThreadgroup(line(spread.threads), line(spread.group));
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        assert!(commands.error().is_none(), "GPU error: {:?}", commands.error());
        commands.GPUEndTime() - commands.GPUStartTime()
    }
}

/// The content of a piece of memory, while the GPU is not using it.
pub fn numbers<T>(memory: &Memory) -> &[T] {
    let start = memory.contents().cast::<T>().as_ptr();
    unsafe { std::slice::from_raw_parts(start, memory.length() / size_of::<T>()) }
}

/// The same, to write into.
pub fn numbers_mut<T>(memory: &mut Memory) -> &mut [T] {
    let start = memory.contents().cast::<T>().as_ptr();
    unsafe { std::slice::from_raw_parts_mut(start, memory.length() / size_of::<T>()) }
}
