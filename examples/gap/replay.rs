//! Send the commands of one token again, as recorded by the spy: all of them, only some, or with another
//! kernel in place of one. The memory is the engine's own, so nothing but the change is different.

use crate::chip::{Chip, Kernel};
use crate::spy::Seen;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::*;
use std::collections::HashMap;
use std::ptr::NonNull;

const ENGINE: &str = concat!(
    include_str!("../../src/kernels.metal"),
    include_str!("../../src/four.metal"),
    include_str!("../../src/attention.metal")
);
const CHANGED: &str = include_str!("gap.metal");
pub const CHANGES: [&str; 3] = ["only_read", "known_steps", "four_at_once"];

pub struct Replay {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: HashMap<&'static str, Kernel>,
}

/// One command to send: what was seen, the kernel to use, all threads, and the threads in a threadgroup.
#[derive(Clone, Copy)]
pub struct Send<'a> {
    pub seen: &'a Seen,
    pub kernel: &'static str,
    pub grid: [usize; 3],
    pub group: [usize; 3],
}

impl<'a> From<&'a Seen> for Send<'a> {
    fn from(seen: &'a Seen) -> Send<'a> {
        Send { seen, kernel: seen.kernel, grid: seen.grid, group: seen.group }
    }
}

fn memory(object: &AnyObject) -> &ProtocolObject<dyn MTLBuffer> {
    // The spy took it from setBuffer, so it is a buffer.
    unsafe { &*std::ptr::from_ref(object).cast() }
}

/// The numbers a command has written, while the GPU is not at work.
pub fn result(seen: &Seen) -> Vec<f32> {
    let buffer = memory(seen.held.last().expect("held"));
    let start = buffer.contents().cast::<f32>().as_ptr();
    unsafe { std::slice::from_raw_parts(start, buffer.length() / 4) }.to_vec()
}

impl Replay {
    pub fn new(chip: &Chip, commands: &[Seen]) -> Replay {
        let source = format!("{ENGINE}\n{CHANGED}");
        let mut kernels = HashMap::new();
        for name in commands.iter().map(|seen| seen.kernel).chain(CHANGES) {
            kernels.entry(name).or_insert_with(|| chip.kernel(&source, name, &[]).unwrap());
        }
        Replay { queue: chip.device.newCommandQueue().unwrap(), kernels }
    }

    /// Send them in one command buffer, one after the other like the engine, and wait. GPU seconds.
    pub fn run(&self, commands: &[Send]) -> f64 {
        let buffer = self.queue.commandBuffer().unwrap();
        let encoder = buffer.computeCommandEncoder().unwrap();
        for Send { seen, kernel, grid, group } in commands {
            encoder.setComputePipelineState(&self.kernels[kernel]);
            unsafe {
                for (i, held) in seen.held.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(memory(held)), 0, i);
                }
                if !seen.params.is_empty() {
                    let bytes = NonNull::from(&seen.params[..]).cast();
                    encoder.setBytes_length_atIndex(bytes, 4 * seen.params.len(), seen.held.len());
                }
            }
            if *kernel == "attend_row" {
                // The spy does not see the memory that threads share; src/attention.rs asks for this much.
                for (i, bytes) in [group[0] * 16, group[0] / 4].into_iter().enumerate() {
                    unsafe { encoder.setThreadgroupMemoryLength_atIndex(bytes, i) };
                }
            }
            let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
            encoder.dispatchThreads_threadsPerThreadgroup(size(*grid), size(*group));
        }
        encoder.endEncoding();
        buffer.commit();
        buffer.waitUntilCompleted();
        assert!(buffer.error().is_none(), "GPU error: {:?}", buffer.error());
        buffer.GPUEndTime() - buffer.GPUStartTime()
    }
}
