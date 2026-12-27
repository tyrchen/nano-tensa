//! What does the engine really send? The Metal encoder is an Objective-C object, and
//! Objective-C lets a program replace a method while it runs. We put our own function in front
//! of four methods, note what passes, and hand the call on. The engine itself is unchanged.

use crate::paper::Command;
use nano_tensa::fuse::Fuse;
use nano_tensa::gpu::Gpu;
use nano_tensa::replay::Line;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
use objc2::sel;
use objc2_metal::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::mem::{take, transmute};
use std::sync::OnceLock;

/// One command as the GPU driver receives it.
#[derive(Clone, Default)]
pub struct Seen {
    pub kernel: &'static str,
    pub grid: [usize; 3],
    /// Threads in a threadgroup.
    #[allow(dead_code)] // only examples/gap sends the command again
    pub group: [usize; 3],
    pub buffers: Vec<usize>,
    pub params: Vec<u32>,
    /// The blocks of memory themselves, if `watch_and_hold` asked for them.
    pub held: Vec<Retained<AnyObject>>,
    /// The kernel itself, if the memory is held too.
    #[allow(dead_code)] // only examples/fuse sends a command again without knowing the kernel's name
    pub kernel_held: Option<Retained<AnyObject>>,
    /// Bytes of threadgroup memory, place by place.
    #[allow(dead_code)]
    pub shared: Vec<usize>,
    pipeline: usize,
}

thread_local! {
    static NOW: RefCell<Seen> = RefCell::default();
    static LOG: RefCell<Vec<Seen>> = RefCell::default();
    static HOLD: Cell<bool> = Cell::default();
}
static ORIGINAL: OnceLock<[Imp; 5]> = OnceLock::new();

type Object = *mut AnyObject;
type SetPipeline = unsafe extern "C-unwind" fn(Object, Sel, Object);
type SetBuffer = unsafe extern "C-unwind" fn(Object, Sel, *mut AnyObject, usize, usize);
type SetBytes = unsafe extern "C-unwind" fn(Object, Sel, *const u32, usize, usize);
type SetShared = unsafe extern "C-unwind" fn(Object, Sel, usize, usize);
type Dispatch = unsafe extern "C-unwind" fn(Object, Sel, MTLSize, MTLSize);

unsafe extern "C-unwind" fn set_pipeline(this: Object, sel: Sel, pipeline: Object) {
    let kernel_held = if HOLD.get() { unsafe { Retained::retain(pipeline) } } else { None };
    NOW.set(Seen { pipeline: pipeline as usize, kernel_held, ..Seen::default() });
    unsafe { transmute::<Imp, SetPipeline>(ORIGINAL.get().unwrap()[0])(this, sel, pipeline) }
}

unsafe extern "C-unwind" fn set_buffer(this: Object, sel: Sel, buffer: Object, offset: usize, at: usize) {
    let length: usize = unsafe { objc2::msg_send![buffer, length] };
    let held = if HOLD.get() { unsafe { Retained::retain(buffer) } } else { None };
    NOW.with_borrow_mut(|now| {
        now.buffers.push(length);
        now.held.extend(held);
    });
    unsafe { transmute::<Imp, SetBuffer>(ORIGINAL.get().unwrap()[1])(this, sel, buffer, offset, at) }
}

unsafe extern "C-unwind" fn set_bytes(this: Object, sel: Sel, bytes: *const u32, length: usize, at: usize) {
    let params = unsafe { std::slice::from_raw_parts(bytes, length / 4) }.to_vec();
    NOW.with_borrow_mut(|now| now.params = params);
    unsafe { transmute::<Imp, SetBytes>(ORIGINAL.get().unwrap()[2])(this, sel, bytes, length, at) }
}

unsafe extern "C-unwind" fn set_shared(this: Object, sel: Sel, length: usize, at: usize) {
    NOW.with_borrow_mut(|now| now.shared.push(length));
    unsafe { transmute::<Imp, SetShared>(ORIGINAL.get().unwrap()[4])(this, sel, length, at) }
}

unsafe extern "C-unwind" fn dispatch(this: Object, sel: Sel, grid: MTLSize, group: MTLSize) {
    let sizes = |size: MTLSize| [size.width, size.height, size.depth];
    let seen = Seen { grid: sizes(grid), group: sizes(group), ..NOW.take() };
    LOG.with_borrow_mut(|log| log.push(seen));
    unsafe { transmute::<Imp, Dispatch>(ORIGINAL.get().unwrap()[3])(this, sel, grid, group) }
}

pub struct Spy {
    names: HashMap<usize, &'static str>,
}

impl Spy {
    /// Start listening. The driver does not tell the name of a kernel, so call each one once
    /// with a scrap of memory and remember which object stands for it.
    pub fn new(gpu: &Gpu) -> Spy {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let commands = device.newCommandQueue().unwrap().commandBuffer().unwrap();
        let encoder = commands.computeCommandEncoder().unwrap();
        let class: &AnyClass = AsRef::<AnyObject>::as_ref(&*encoder).class();
        encoder.endEncoding();
        ORIGINAL.get_or_init(|| unsafe {
            let swap = |sel, new| class.instance_method(sel).unwrap().set_implementation(new);
            [
                swap(sel!(setComputePipelineState:), transmute::<SetPipeline, Imp>(set_pipeline)),
                swap(sel!(setBuffer:offset:atIndex:), transmute::<SetBuffer, Imp>(set_buffer)),
                swap(sel!(setBytes:length:atIndex:), transmute::<SetBytes, Imp>(set_bytes)),
                swap(sel!(dispatchThreads:threadsPerThreadgroup:), transmute::<Dispatch, Imp>(dispatch)),
                swap(sel!(setThreadgroupMemoryLength:atIndex:), transmute::<SetShared, Imp>(set_shared)),
            ]
        });
        let kernels = [
            ("matmul", 3),
            ("matmul_tiled", 3),
            ("matmul_one_row", 3),
            ("add", 3),
            ("relu", 2),
            ("relu_back", 3),
            ("swap_axes", 2),
            ("stack_rows", 3),
            ("rmsnorm", 2),
            ("rmsnorm_back", 3),
            ("softmax", 2),
            ("softmax_back", 3),
            ("cross_entropy", 4),
            ("embed", 3),
            ("embed_back", 3),
            ("adamw", 4),
            ("silu", 2),
            ("silu_back", 3),
            ("multiply", 3),
            ("multiply_back", 3),
            ("rotate", 3),
            ("matmul_four", 3),
            ("embed_four", 3),
            ("open_four", 2),
            ("put_rows", 2),
            ("norm_turn", 4),
            ("multiply_columns", 3),
            ("embed_add", 3),
            ("cross_entropy_row", 4),
        ];
        let fuse = gpu.fuse.replace(Fuse::Off); // every command as it is, and at once
        // One after the other, as before episode 12: the spy does not note where in a block a result lies. Whoever only
        // wants to count commands may change this back.
        gpu.line.set(Line::Stops);
        LOG.take(); // a Gpu made after an earlier spy has already sent a command of its own
        let scraps: Vec<_> = (0..5).map(|_| gpu.tensor(&[0.0; 64], [1, 1, 64])).collect();
        // Without Metal 4 the engine has no matrix units, and never sends these.
        let blocks = ["matmul_blocks", "matmul_blocks_a", "matmul_blocks_b", "matmul_blocks_ab"];
        let blocks = blocks.map(|name| (name, 3)).into_iter().filter(|_| gpu.no_units.is_none());
        let kernels: Vec<(&str, usize)> = kernels.into_iter().chain(blocks).collect();
        for &(name, tensors) in &kernels {
            gpu.run(name, &scraps.iter().take(tensors).collect::<Vec<_>>(), &[1; 9], [1, 1, 1]);
        }
        // A kernel whose threads work together.
        gpu.run_groups("attend_row", &scraps.iter().collect::<Vec<_>>(), &[1; 9], [1, 1], 32, &[512, 16]);
        gpu.wait();
        gpu.fuse.set(fuse);
        let kernels = kernels.iter().chain(&[("attend_row", 5)]);
        let names = LOG.take().iter().zip(kernels).map(|(seen, (name, _))| (seen.pipeline, *name)).collect();
        Spy { names }
    }

    /// Do some work and return every command it sent.
    pub fn watch(&self, work: impl FnOnce()) -> Vec<Seen> {
        LOG.take();
        work();
        let mut log = LOG.with_borrow_mut(take);
        // A kernel that src/fuse.rs has written on the spot has no name here.
        let name = |seen: &Seen| self.names.get(&seen.pipeline).copied().unwrap_or("fused");
        log.iter_mut().for_each(|seen| seen.kernel = name(seen));
        log
    }

    /// The same, and keep hold of the memory, so that the commands can be sent again later.
    #[allow(dead_code)] // only examples/gap sends them again
    pub fn watch_and_hold(&self, work: impl FnOnce()) -> Vec<Seen> {
        HOLD.set(true);
        let seen = self.watch(work);
        HOLD.set(false);
        seen
    }
}

/// Same kernels in the same order, the same threads, the same blocks of memory; and for every
/// matmul the same multiplications, taken from the sizes the GPU was given. Returns their sum.
pub fn compare(paper: &[Command], seen: &[Seen]) -> usize {
    let mut products = 0;
    for (i, (p, s)) in paper.iter().zip(seen).enumerate() {
        assert_eq!((p.kernel, p.grid, &p.buffers), (s.kernel, s.grid, &s.buffers), "command {i}");
        if s.kernel.starts_with("matmul") {
            let [rows, cols, inner] = [0, 1, 2].map(|n| s.params[n] as usize);
            let batch = s.buffers[0] / 4 / s.params[5] as usize;
            assert_eq!(p.multiplications, batch * rows * cols * inner, "command {i}");
            products += p.multiplications;
        }
        if s.kernel == "attend_row" {
            let [seen, width] = [3, 5].map(|n| s.params[n] as usize);
            assert_eq!(
                p.multiplications,
                2 * s.buffers[0] / 4 * seen,
                "command {i}: {width} numbers in a key"
            );
            products += p.multiplications;
        }
    }
    assert_eq!(paper.len(), seen.len());
    products
}
