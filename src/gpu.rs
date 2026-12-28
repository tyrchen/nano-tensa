//! The GPU: memory, tensors, and a queue of kernels to run.

use crate::attention::Attention;
use crate::dice::DROP;
use crate::four;
use crate::fuse::{self, Fuse, Shelf, Work};
use crate::product::{GROUP, Shape, Way, choose};
use crate::replay::{self, Change, Line, Ready, Recording, Touched};
use crate::small::Pair;
use crate::timeline::{Timeline, now};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::ptr::NonNull;
use std::rc::Rc;
use std::time::Instant;

type Object<T> = Retained<ProtocolObject<T>>;
pub type Kernel = Object<dyn MTLComputePipelineState>;
type Kernels = HashMap<String, Kernel>;

/// A block of memory, and the number of the last command buffer that may still need it.
type Piece = (Object<dyn MTLBuffer>, usize);

/// Memory that nobody holds any more, by its size.
#[derive(Default)]
struct Pool {
    pieces: RefCell<HashMap<usize, Vec<Piece>>>,
    /// How many command buffers were sent so far.
    sent: Cell<usize>,
}

/// The command buffer that is being written.
struct Open {
    commands: Object<dyn MTLCommandBuffer>,
    encoder: Object<dyn MTLComputeCommandEncoder>,
    /// Commands in it so far.
    count: usize,
    touched: Touched,
}

/// A block of memory that the CPU and the GPU share. It is only a size until somebody writes into it: a result
/// that stays inside a kernel never gets any memory. Dropping it returns it to the pool.
struct Buffer {
    raw: OnceCell<Object<dyn MTLBuffer>>,
    bytes: usize,
    device: Object<dyn MTLDevice>,
    pool: Rc<Pool>,
}

impl Buffer {
    fn raw(&self) -> &Object<dyn MTLBuffer> {
        self.raw.get_or_init(|| {
            let reused = self.pool.pieces.borrow_mut().get_mut(&self.bytes).and_then(Vec::pop);
            reused.map_or_else(|| self.fresh(), |(raw, _)| raw)
        })
    }

    fn fresh(&self) -> Object<dyn MTLBuffer> {
        let shared = MTLResourceOptions::StorageModeShared;
        self.device.newBufferWithLength_options(self.bytes, shared).expect("out of memory")
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            // The command buffer that is being written may still use it.
            let last = self.pool.sent.get() + 1;
            self.pool.pieces.borrow_mut().entry(self.bytes).or_default().push((raw, last));
        }
    }
}

/// The two ways to keep a number in 16 bits, see mixed.rs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Narrow {
    /// 8 bits for the exponent, 8 for the digits: the range of FP32, a third of the digits of FP16.
    Bf16,
    /// 5 bits for the exponent, 11 for the digits.
    Fp16,
}

impl Narrow {
    pub fn name(self) -> &'static str {
        match self {
            Narrow::Bf16 => "bf16",
            Narrow::Fp16 => "fp16",
        }
    }
}

/// A stack of matrices: shape is [matrices, rows, columns], stored row by row.
#[derive(Clone)]
pub struct Tensor {
    buffer: Rc<Buffer>,
    pub shape: [usize; 3],
    /// Weights in 4 bits, see four.rs.
    pub four: bool,
    /// 2 bytes for a number, see mixed.rs. Every other tensor has 4.
    pub narrow: Option<Narrow>,
    /// Two thin matrices that learn in place of these weights, see small.rs.
    pub beside: Option<Rc<Pair>>,
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes(&self) -> usize {
        self.buffer.bytes
    }

    /// Is this the same memory?
    pub fn is(&self, other: &Tensor) -> bool {
        Rc::ptr_eq(&self.buffer, &other.buffer)
    }

    /// How many tensors, wherever they are kept, stand for this memory.
    pub fn holders(&self) -> usize {
        Rc::strong_count(&self.buffer)
    }

    /// A name for its memory, as long as somebody holds it.
    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.buffer) as usize
    }

    /// Nothing was written into it yet: it is only a size.
    pub fn is_new(&self) -> bool {
        self.buffer.raw.get().is_none()
    }

    /// Numbers from one matrix of the stack to the next. More than rows x columns in a cache with room to grow.
    pub fn stride(&self) -> usize {
        self.bytes() / if self.narrow.is_some() { 2 } else { 4 } / self.shape[0]
    }

    /// The same numbers under another shape; nothing is copied.
    pub fn reshape(&self, shape: [usize; 3]) -> Tensor {
        assert_eq!(self.len(), shape.iter().product());
        Tensor { buffer: self.buffer.clone(), shape, beside: None, ..self.clone() }
    }
}

/// One kernel to run: its tensors, its parameters, all threads, the threads of a threadgroup, and the bytes they
/// share.
pub struct Command {
    pub kernel: String,
    /// Its place in fuse.rs, if it is one of the small steps. Those write their last tensor and read the others.
    pub step: Option<usize>,
    pub tensors: Vec<Tensor>,
    pub params: Vec<u32>,
    pub grid: [usize; 3],
    pub group: [usize; 3],
    pub shared: Vec<usize>,
}

impl Command {
    pub fn result(&self) -> &Tensor {
        &self.tensors[self.tensors.len() - 1]
    }

    pub fn inputs(&self) -> &[Tensor] {
        &self.tensors[..self.tensors.len() - 1]
    }
}

pub struct Gpu {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    kernels: Kernels,
    /// Commands that wait to be fused, and the kernels made for them.
    list: RefCell<Vec<Command>>,
    fused: RefCell<Shelf<Kernel>>,
    open: RefCell<Option<Open>>,
    /// Command buffers that the GPU has received and nobody has waited for.
    in_flight: RefCell<VecDeque<Object<dyn MTLCommandBuffer>>>,
    pool: Rc<Pool>,
    /// Time the GPU itself has spent working, from its own clock.
    pub seconds: Cell<f64>,
    /// Commands sent so far.
    pub sent: Cell<usize>,
    /// How to multiply matrices.
    pub way: Cell<Way>,
    /// How to compute attention.
    pub attention: Cell<Attention>,
    /// Whether to fuse small steps.
    pub fuse: Cell<Fuse>,
    /// How to hand commands to the GPU.
    pub line: Cell<Line>,
    /// After so many commands a command buffer is sent. From a planned list only the first piece goes ahead of the
    /// others, and only if the GPU has nothing to do.
    pub piece: Cell<usize>,
    /// While a recording is made: what the CPU has uploaded, and the recording.
    uploads: RefCell<Option<Vec<Tensor>>>,
    recorded: RefCell<Vec<Recording>>,
    pub timeline: Timeline,
    /// Time spent on compiling fused kernels.
    pub compiling: Cell<f64>,
    /// Why the matrix units cannot be used, if they cannot.
    pub no_units: Option<String>,
    /// Products on the matrix units read 16-bit copies of their inputs (mixed.rs). Off: everything FP32.
    pub narrow: Cell<Option<Narrow>>,
    /// Weights and the 16-bit copies that the optimizer keeps of them, and the copy made for the last product.
    pub copies: RefCell<Vec<(Tensor, Tensor)>>,
    last_narrowed: RefCell<Option<(Tensor, Tensor)>>,
}

/// See `Gpu::piece`.
const PIECE: usize = 32;

/// Compile every kernel in a piece of Metal.
fn compile(device: &ProtocolObject<dyn MTLDevice>, source: &str) -> Result<Kernels, String> {
    let source = NSString::from_str(source);
    let library = device.newLibraryWithSource_options_error(&source, None).map_err(|e| e.to_string())?;
    let kernel = |name: Retained<NSString>| {
        let function = library.newFunctionWithName(&name).ok_or("no such kernel")?;
        let kernel = device.newComputePipelineStateWithFunction_error(&function);
        Ok((name.to_string(), kernel.map_err(|e| e.to_string())?))
    };
    library.functionNames().into_iter().map(kernel).collect()
}

/// A panic can leave an encoder open, and Metal ends the whole program if nobody closes it.
impl Drop for Gpu {
    fn drop(&mut self) {
        if let Some(open) = self.open.get_mut().take() {
            open.encoder.endEncoding();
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
        gpu.fuse.set(Fuse::Off);
        gpu.line.set(Line::Stops);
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
        let compile = |source: &str| compile(&device, source);
        let mut kernels = compile(
            &[
                DROP,
                kernels,
                rows,
                include_str!("by_hand.metal"),
                include_str!("ahead.metal"),
                include_str!("crowd.metal"),
            ]
            .concat(),
        )
        .expect("kernels");
        let blocks = compile(blocks).and_then(|blocks| {
            let many_rows = compile(&[many_rows, include_str!("crowd_blocks.metal")].concat())?;
            Ok((blocks, many_rows, compile(include_str!("mixed.metal"))?))
        });
        let no_units = blocks.as_ref().err().cloned();
        let (blocks, many_rows, mixed) = blocks.unwrap_or_default();
        kernels.extend(blocks);
        kernels.extend(many_rows);
        kernels.extend(mixed);
        let mut gpu = Gpu {
            kernels,
            queue: device.newCommandQueue().unwrap(),
            device,
            list: RefCell::default(),
            fused: Shelf(HashMap::new()).into(),
            open: RefCell::default(),
            in_flight: RefCell::default(),
            pool: Rc::default(),
            seconds: Cell::new(0.0),
            sent: Cell::new(0),
            way: Cell::new(Way::Best),
            attention: Cell::new(Attention::Best),
            fuse: Cell::new(Fuse::Best),
            line: Cell::new(Line::Stops),
            piece: Cell::new(PIECE),
            uploads: RefCell::default(),
            recorded: RefCell::default(),
            timeline: Timeline::default(),
            compiling: Cell::new(0.0),
            no_units,
            narrow: Cell::new(None),
            copies: RefCell::default(),
            last_narrowed: RefCell::default(),
        };
        if gpu.no_units.is_none() {
            let fits = gpu.empty([1, 1, 1]);
            gpu.run("attend_fits", &[&fits], &[], [32, 1, 1]);
            if gpu.read(&fits) != [1.0] {
                gpu.no_units = Some("a product cannot take the registers of another".into());
            }
            gpu.seconds.set(0.0);
        }
        gpu.line.set(Line::Planned);
        gpu
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Put other kernels in place of some of the engine's. The examples plant mistakes this way.
    pub fn replace_kernels(&mut self, source: &str) -> Result<(), String> {
        self.kernels.extend(compile(&self.device, source)?);
        Ok(())
    }

    /// Bytes this program holds on the GPU, in use or waiting in the pool.
    pub fn memory(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    /// Give the memory in the pool back to the system. Writing needs this: the cache grows with
    /// every token, so the old pieces never have the right size again.
    pub fn tidy(&self) {
        self.pool.pieces.borrow_mut().clear();
    }

    /// Memory for a tensor. Its content is whatever was there before.
    pub fn empty(&self, shape: [usize; 3]) -> Tensor {
        Tensor {
            buffer: self.memory_of(shape.iter().product::<usize>() * 4),
            shape,
            four: false,
            narrow: None,
            beside: None,
        }
    }

    /// The same with 2 bytes for a number.
    pub fn empty_narrow(&self, shape: [usize; 3], kind: Narrow) -> Tensor {
        let buffer = self.memory_of(shape.iter().product::<usize>() * 2);
        Tensor { buffer, shape, four: false, narrow: Some(kind), beside: None }
    }

    /// A 16-bit copy, rounded to the nearest. `scale` multiplies every number first.
    pub fn narrow_copy(&self, x: &Tensor, kind: Narrow, scale: f32) -> Tensor {
        assert!(x.narrow.is_none() && !x.four && x.bytes() == 4 * x.len(), "only a plain row of floats");
        let y = self.empty_narrow(x.shape, kind);
        self.run(&format!("narrow_{}", kind.name()), &[x, &y], &[scale.to_bits()], [x.len(), 1, 1]);
        y
    }

    /// The 16-bit copy of an input of a product: the one the optimizer keeps of a weight, the one made for the last
    /// product (the three products of a question, a key and a value read the same row), or a new one.
    fn narrowed(&self, x: &Tensor, kind: Narrow) -> Tensor {
        if x.narrow.is_some() {
            assert_eq!(x.narrow, Some(kind), "a product of BF16 and FP16");
            return x.clone();
        }
        if let Some((_, copy)) = self.copies.borrow().iter().find(|(weight, _)| weight.is(x)) {
            return copy.clone();
        }
        if let Some((from, copy)) = &*self.last_narrowed.borrow()
            && from.is(x)
        {
            return copy.clone();
        }
        let copy = self.narrow_copy(x, kind, 1.0);
        self.last_narrowed.replace(Some((x.clone(), copy.clone())));
        copy
    }

    /// Let go of the copy made for the last product.
    pub fn forget_narrowed(&self) {
        self.last_narrowed.take();
    }

    fn memory_of(&self, bytes: usize) -> Rc<Buffer> {
        let (device, pool) = (self.device.clone(), self.pool.clone());
        Rc::new(Buffer { raw: OnceCell::new(), bytes, device, pool })
    }

    /// Memory that the CPU may write into at once. The pool may hold pieces that the GPU is still working with: the
    /// CPU stops and waits, or it takes one that the GPU has finished with.
    fn memory_to_fill(&self, bytes: usize) -> Rc<Buffer> {
        if self.line.get() == Line::Stops {
            self.wait();
        }
        let buffer = self.memory_of(bytes);
        if self.open.borrow().is_some() || !self.in_flight.borrow().is_empty() {
            let done = self.done();
            let finished = self.pool.pieces.borrow_mut().get_mut(&bytes).and_then(|pieces| {
                let at = pieces.iter().position(|(_, last)| *last <= done)?;
                Some(pieces.swap_remove(at).0)
            });
            buffer.raw.set(finished.unwrap_or_else(|| buffer.fresh())).unwrap();
        }
        buffer
    }

    fn upload<T: Copy>(&self, data: &[T], shape: [usize; 3]) -> Tensor {
        assert!(size_of::<T>() == 4 && data.len() == shape.iter().product());
        let tensor = Tensor {
            buffer: self.memory_to_fill(4 * data.len()),
            shape,
            four: false,
            narrow: None,
            beside: None,
        };
        let memory = tensor.buffer.raw().contents().cast::<T>();
        unsafe { memory.copy_from_nonoverlapping(NonNull::from(data).cast(), data.len()) };
        if let Some(uploads) = &mut *self.uploads.borrow_mut() {
            uploads.push(tensor.clone());
        }
        tensor
    }

    pub fn tensor(&self, data: &[f32], shape: [usize; 3]) -> Tensor {
        self.upload(data, shape)
    }

    /// A matrix of 4-bit weights, as four.rs lays it out.
    pub fn four(&self, data: &[u8], shape: [usize; 3]) -> Tensor {
        assert_eq!(data.len(), four::bytes(shape[1], shape[2]));
        let buffer = self.memory_to_fill(data.len());
        let memory = buffer.raw().contents().cast::<u8>();
        unsafe { memory.copy_from_nonoverlapping(NonNull::from(data).cast(), data.len()) };
        Tensor { buffer, shape, four: true, narrow: None, beside: None }
    }

    pub fn ids(&self, data: &[u32]) -> Tensor {
        self.upload(data, [1, 1, data.len()])
    }

    /// Wait for the GPU, then copy a tensor back.
    pub fn read(&self, tensor: &Tensor) -> Vec<f32> {
        assert!(!tensor.four && tensor.narrow.is_none(), "4-bit and 16-bit numbers are not a row of floats");
        assert_eq!(tensor.bytes(), 4 * tensor.len(), "a cache with room to grow is not one row of floats");
        self.wait();
        self.look(tensor)
    }

    /// Copy a tensor back without waiting. Only for one that the GPU has finished, see `finish`.
    pub fn look<T: Copy>(&self, tensor: &Tensor) -> Vec<T> {
        assert_eq!(size_of::<T>(), 4);
        let memory = tensor.buffer.raw().contents().cast::<T>();
        unsafe { std::slice::from_raw_parts(memory.as_ptr(), tensor.len()) }.to_vec()
    }

    /// Wait for the GPU, then copy the memory of a tensor as it is, whatever it holds.
    pub fn bytes(&self, tensor: &Tensor) -> Vec<u8> {
        self.wait();
        let memory = tensor.buffer.raw().contents().cast::<u8>();
        unsafe { std::slice::from_raw_parts(memory.as_ptr(), tensor.bytes()) }.to_vec()
    }

    /// Queue one kernel: its tensors, its parameters, and its grid of threads.
    pub fn run(&self, name: &str, tensors: &[&Tensor], params: &[u32], grid: [usize; 3]) {
        let tall = if grid[1] > 1 {
            self.kernels[name].maxTotalThreadsPerThreadgroup().min(1024) / GROUP
        } else {
            1
        };
        self.add(name, tensors, params, grid, [GROUP, tall, 1], &[]);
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
        self.add(name, tensors, params, [wide * threads, high, 1], [threads, 1, 1], shared);
    }

    /// Put a command on the list, or send it at once if nothing is to be fused.
    fn add(
        &self,
        name: &str,
        tensors: &[&Tensor],
        params: &[u32],
        grid: [usize; 3],
        group: [usize; 3],
        shared: &[usize],
    ) {
        let (kernel, step) = (name.to_string(), fuse::step(name));
        let tensors = tensors.iter().copied().cloned().collect();
        let (params, shared) = (params.to_vec(), shared.to_vec());
        self.list.borrow_mut().push(Command { kernel, step, tensors, params, grid, group, shared });
        if self.fuse.get() == Fuse::Off && self.line.get() < Line::Planned {
            self.send_list();
        }
    }

    /// Fuse what can be fused, and queue everything on the list. Memory that nobody holds any more is free again as
    /// soon as the last command that needs it is queued: the GPU works in the same order.
    pub fn send_list(&self) {
        let list = self.list.take();
        if list.is_empty() {
            return;
        }
        let start = now();
        let work = fuse::plan(list, self.fuse.get());
        if self.line.get() < Line::Planned {
            self.timeline.note("plan", start, now());
            let send = || work.into_iter().for_each(|work| self.send(&self.ready(work)));
            return self.timeline.time("write commands", send);
        }
        let list: Vec<Ready> = work.into_iter().map(|work| self.ready(work)).collect();
        if list.is_empty() {
            return; // nobody wants any of it
        }
        let recording = replay::arrange(list, |bytes| self.empty([1, 1, bytes / 4]));
        self.timeline.note("plan", start, now());
        self.play(&recording, &Change::default()).unwrap();
        if self.uploads.borrow().is_some() {
            self.recorded.borrow_mut().push(recording);
        }
    }

    /// Do some work, and keep the list of commands that it made, with all its places and barriers.
    pub fn record<T>(&self, work: impl FnOnce() -> T) -> (T, Recording) {
        assert_eq!(self.line.get(), Line::Planned, "only a planned list can be played again");
        self.send_list(); // what waited until now does not belong to it
        self.uploads.replace(Some(vec![]));
        let result = work();
        self.send_list();
        let (uploads, mut recorded) = (self.uploads.take().unwrap(), self.recorded.take());
        let recording = recorded.pop().expect("no commands to record");
        assert!(recorded.is_empty(), "somebody looked at a result halfway: that made two lists");
        (result, Recording { uploads, ..recording })
    }

    /// Queue the commands of a recording, with what is different this time.
    pub fn play(&self, recording: &Recording, change: &Change) -> Result<(), String> {
        recording.fits(change)?;
        let start = now();
        for (n, step) in recording.steps.iter().enumerate() {
            // The GPU has nothing to do: let it begin with what is there. Where a barrier is due, a new command buffer
            // costs the least.
            let count = self.open.borrow().as_ref().map_or(0, |open| open.count);
            // An older list may still be in the same command buffer: this one starts when that is done.
            let waits = step.waits || n == 0 && count > 0;
            if waits && count >= self.piece.get() && self.in_flight.borrow().is_empty() {
                self.commit();
            }
            let places = step.places.iter().map(|place| {
                let new = change.tensors.iter().find(|(old, _)| place.block.is(old));
                (new.map_or(&place.block, |(_, new)| new), place.offset)
            });
            let numbers = step.numbers(change);
            self.encode(&step.kernel, places, &numbers, [step.grid, step.group], &step.shared, waits);
        }
        self.timeline.note("write commands", start, now());
        Ok(())
    }

    /// Find the kernel for a piece of work, or make it.
    fn ready(&self, work: Work) -> Ready {
        match work {
            Work::One(command) => {
                Ready { kernel: self.kernels[&command.kernel].clone(), command, written: None }
            }
            Work::Fused { shape, memory, size } => self.ready_fused(shape, memory, size),
        }
    }

    /// A kernel that the compiler has written.
    fn ready_fused(&self, shape: fuse::Shape, tensors: Vec<Tensor>, [rows, cols]: [usize; 2]) -> Ready {
        let (sums, groups) = (shape.sums(), shape.groups());
        // A thread for every number; or, if there is a sum, a threadgroup for every row.
        let (threads, group) = if sums == 0 { (rows * cols, 1) } else { (rows * groups * GROUP, groups) };
        let shared = if sums == 0 { vec![] } else { vec![(sums * groups * 4).next_multiple_of(16)] };
        let (grid, group) = ([threads, 1, 1], [group * GROUP, 1, 1]);
        let command =
            Command { kernel: shape.name(), step: None, tensors, params: vec![], grid, group, shared };
        let kernel = self.fused.borrow_mut().get(&shape, |shape| self.make(shape));
        Ready { kernel, command, written: Some(shape.written.len()) }
    }

    /// Queue one.
    pub fn send_fused(&self, shape: fuse::Shape, tensors: Vec<Tensor>, size: [usize; 2]) {
        self.send(&self.ready_fused(shape, tensors, size));
    }

    /// Write a kernel for a shape and compile it.
    fn make(&self, shape: &fuse::Shape) -> Kernel {
        let clock = Instant::now();
        let source = fuse::source(shape);
        let mut kernels = compile(&self.device, &source).unwrap_or_else(|e| panic!("{e}\n{source}"));
        self.compiling.set(self.compiling.get() + clock.elapsed().as_secs_f64());
        kernels.remove("fused").unwrap()
    }

    /// The shapes that have a kernel by now, and their kernels.
    pub fn shelf(&self) -> Vec<(fuse::Shape, Kernel)> {
        self.fused.borrow().0.iter().map(|(shape, kernel)| (shape.clone(), kernel.clone())).collect()
    }

    /// Queue a command in the order of the list.
    fn send(&self, ready: &Ready) {
        let Command { tensors, params, grid, group, shared, .. } = &ready.command;
        let side_by_side = self.line.get() >= Line::SideBySide;
        let waits = side_by_side && {
            // Two tensors can be the same memory: one was forgotten, and the pool has handed its memory on.
            let uses = ready.uses(|tensor| Retained::as_ptr(tensor.buffer.raw()).addr());
            self.with_open(|open| open.touched.add(&uses))
        };
        self.encode(&ready.kernel, tensors.iter().map(|t| (t, 0)), params, [*grid, *group], shared, waits);
        if self.line.get() >= Line::Early && self.with_open(|open| open.count) >= self.piece.get() {
            self.commit();
        }
    }

    /// The command buffer that is being written; a new one if there is none.
    fn with_open<T>(&self, work: impl FnOnce(&mut Open) -> T) -> T {
        work(self.open.borrow_mut().get_or_insert_with(|| {
            let commands = self.queue.commandBuffer().unwrap();
            let concurrent = self.line.get() >= Line::SideBySide;
            let how = if concurrent { MTLDispatchType::Concurrent } else { MTLDispatchType::Serial };
            let encoder = commands.computeCommandEncoderWithDispatchType(how).unwrap();
            Open { commands, encoder, count: 0, touched: Touched::default() }
        }))
    }

    /// Write one command: its kernel, its memory, its numbers, and its threads.
    fn encode<'a>(
        &self,
        kernel: &Kernel,
        places: impl Iterator<Item = (&'a Tensor, usize)>,
        numbers: &[u32],
        [grid, group]: [[usize; 3]; 2],
        shared: &[usize],
        waits: bool,
    ) {
        self.with_open(|Open { encoder, count, .. }| {
            if waits {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            encoder.setComputePipelineState(kernel);
            let mut tensors = 0;
            unsafe {
                for (tensor, offset) in places {
                    encoder.setBuffer_offset_atIndex(Some(tensor.buffer.raw()), offset, tensors);
                    tensors += 1;
                }
                if !numbers.is_empty() {
                    let bytes = NonNull::from(numbers).cast();
                    encoder.setBytes_length_atIndex(bytes, 4 * numbers.len(), tensors);
                }
                for (i, bytes) in shared.iter().enumerate() {
                    encoder.setThreadgroupMemoryLength_atIndex(*bytes, i);
                }
            }
            let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
            encoder.dispatchThreads_threadsPerThreadgroup(size(grid), size(group));
            *count += 1;
        });
        self.sent.set(self.sent.get() + 1);
    }

    /// Send the open command buffer to the GPU and go on. Returns how many were sent so far: `finish` takes this number.
    pub fn commit(&self) -> usize {
        if let Some(open) = self.open.borrow_mut().take() {
            open.encoder.endEncoding();
            open.commands.commit();
            self.in_flight.borrow_mut().push_back(open.commands);
            self.pool.sent.set(self.pool.sent.get() + 1);
        }
        self.pool.sent.get()
    }

    /// How many command buffers are known to be done.
    fn done(&self) -> usize {
        self.pool.sent.get() - self.in_flight.borrow().len()
    }

    /// Wait until the first `number` command buffers are done.
    pub fn finish(&self, number: usize) {
        while self.done() < number {
            let commands = self.in_flight.borrow_mut().pop_front().unwrap();
            self.timeline.time("wait", || commands.waitUntilCompleted());
            assert!(commands.error().is_none(), "GPU error: {:?}", commands.error());
            let (start, end) = (commands.GPUStartTime(), commands.GPUEndTime());
            self.timeline.note("GPU", start, end);
            self.seconds.set(self.seconds.get() + end - start);
        }
    }

    /// Send the queued kernels to the GPU and wait until they are done.
    pub fn wait(&self) {
        self.send_list();
        self.finish(self.commit());
    }

    /// 4-bit weights as FP32.
    pub fn opened(&self, four: &Tensor) -> Tensor {
        let opened = self.empty(four.shape);
        self.run("open_four", &[four, &opened], &[four.len() as u32], [four.len(), 1, 1]);
        opened
    }

    /// A 16-bit tensor as FP32. Nothing is lost on this way.
    pub fn widened(&self, x: &Tensor) -> Tensor {
        let kind = x.narrow.expect("a 16-bit tensor");
        let y = self.empty(x.shape);
        self.run(&format!("widen_{}", kind.name()), &[x, &y], &[], [x.len(), 1, 1]);
        y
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
            assert!(batch == 1 && !flip_a);
            if rows == 1 && flip_b {
                self.run("matmul_four", &[a, b, &c], &params, [GROUP * cols, 1, 1]);
                return c;
            }
            return self.matmul(a, flip_a, &self.opened(b), flip_b);
        }
        let (mut kernel, grid) = choose(self.way.get(), self.no_units.is_none(), shape);
        // Two 16-bit inputs, a 32-bit sum: where a product goes to the matrix units anyway, or was handed 16 bits.
        let wanted = self.narrow.get().filter(|_| kernel == "matmul_blocks");
        if let Some(kind) = a.narrow.or(b.narrow).or(wanted) {
            assert!(self.no_units.is_none(), "16-bit products need the matrix units");
            let (a, b) = (self.narrowed(a, kind), self.narrowed(b, kind));
            let name = format!(
                "product_{}{}",
                kind.name(),
                ["", "_a", "_b", "_ab"][flip_a as usize + 2 * flip_b as usize]
            );
            self.run(&name, &[&a, &b, &c], &params, shape.blocks());
            return c;
        }
        if kernel == "matmul_blocks" {
            // The matrix units want to know when they are compiled which matrix is flipped.
            kernel = [["matmul_blocks", "matmul_blocks_b"], ["matmul_blocks_a", "matmul_blocks_ab"]]
                [usize::from(flip_a)][usize::from(flip_b)];
        }
        self.run(kernel, &[a, b, &c], &params, grid);
        c
    }
}
