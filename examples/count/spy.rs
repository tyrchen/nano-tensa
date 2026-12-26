//! What does the engine really send? The Metal encoder is an Objective-C object, and
//! Objective-C lets a program replace a method while it runs. We put our own function in front
//! of four methods, note what passes, and hand the call on. The engine itself is unchanged.

use nano_tensa::gpu::Gpu;
use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
use objc2::sel;
use objc2_metal::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::mem::{take, transmute};
use std::sync::OnceLock;

/// One command as the GPU driver receives it.
#[derive(Clone, Default)]
pub struct Seen {
    pub kernel: &'static str,
    pub grid: [usize; 3],
    pub buffers: Vec<usize>,
    pub params: Vec<u32>,
    pipeline: usize,
}

thread_local! {
    static NOW: RefCell<Seen> = RefCell::default();
    static LOG: RefCell<Vec<Seen>> = RefCell::default();
}
static ORIGINAL: OnceLock<[Imp; 4]> = OnceLock::new();

type Object = *mut AnyObject;
type SetPipeline = unsafe extern "C-unwind" fn(Object, Sel, Object);
type SetBuffer = unsafe extern "C-unwind" fn(Object, Sel, *mut AnyObject, usize, usize);
type SetBytes = unsafe extern "C-unwind" fn(Object, Sel, *const u32, usize, usize);
type Dispatch = unsafe extern "C-unwind" fn(Object, Sel, MTLSize, MTLSize);

unsafe extern "C-unwind" fn set_pipeline(this: Object, sel: Sel, pipeline: Object) {
    NOW.set(Seen { pipeline: pipeline as usize, ..Seen::default() });
    unsafe { transmute::<Imp, SetPipeline>(ORIGINAL.get().unwrap()[0])(this, sel, pipeline) }
}

unsafe extern "C-unwind" fn set_buffer(this: Object, sel: Sel, buffer: Object, offset: usize, at: usize) {
    let length: usize = unsafe { objc2::msg_send![buffer, length] };
    NOW.with_borrow_mut(|now| now.buffers.push(length));
    unsafe { transmute::<Imp, SetBuffer>(ORIGINAL.get().unwrap()[1])(this, sel, buffer, offset, at) }
}

unsafe extern "C-unwind" fn set_bytes(this: Object, sel: Sel, bytes: *const u32, length: usize, at: usize) {
    let params = unsafe { std::slice::from_raw_parts(bytes, length / 4) }.to_vec();
    NOW.with_borrow_mut(|now| now.params = params);
    unsafe { transmute::<Imp, SetBytes>(ORIGINAL.get().unwrap()[2])(this, sel, bytes, length, at) }
}

unsafe extern "C-unwind" fn dispatch(this: Object, sel: Sel, grid: MTLSize, group: MTLSize) {
    let seen = Seen { grid: [grid.width, grid.height, grid.depth], ..NOW.take() };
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
            ]
        });
        let kernels = [
            ("matmul", 3),
            ("matmul_tiled", 3),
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
        ];
        let scraps: Vec<_> = (0..4).map(|_| gpu.tensor(&[0.0; 64], [1, 1, 64])).collect();
        for (name, tensors) in kernels {
            gpu.run(name, &scraps.iter().take(tensors).collect::<Vec<_>>(), &[1; 9], [1, 1, 1]);
        }
        gpu.wait();
        let names = LOG.take().iter().zip(kernels).map(|(seen, (name, _))| (seen.pipeline, name)).collect();
        Spy { names }
    }

    /// Do some work and return every command it sent.
    pub fn watch(&self, work: impl FnOnce()) -> Vec<Seen> {
        LOG.take();
        work();
        let mut log = LOG.with_borrow_mut(take);
        log.iter_mut().for_each(|seen| seen.kernel = self.names[&seen.pipeline]);
        log
    }
}
