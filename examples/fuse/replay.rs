//! Send recorded commands again: all of them, or only some. The kernels and the memory are the engine's own.

use crate::chip::Chip;
use crate::spy::Seen;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::*;
use std::ptr::NonNull;

pub struct Replay {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

/// The spy took these from the encoder: a buffer from setBuffer, a kernel from setComputePipelineState.
fn buffer(object: &AnyObject) -> &ProtocolObject<dyn MTLBuffer> {
    unsafe { &*std::ptr::from_ref(object).cast() }
}

fn kernel(object: &AnyObject) -> &ProtocolObject<dyn MTLComputePipelineState> {
    unsafe { &*std::ptr::from_ref(object).cast() }
}

impl Replay {
    pub fn new(chip: &Chip) -> Replay {
        Replay { queue: chip.device.newCommandQueue().unwrap() }
    }

    /// Send them in one command buffer, one after the other like the engine, and wait. GPU seconds.
    pub fn run<'a>(&self, commands: impl IntoIterator<Item = &'a Seen>) -> f64 {
        let commands_buffer = self.queue.commandBuffer().unwrap();
        let encoder = commands_buffer.computeCommandEncoder().unwrap();
        let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
        for seen in commands {
            encoder.setComputePipelineState(kernel(seen.kernel_held.as_ref().expect("held")));
            unsafe {
                for (i, held) in seen.held.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(buffer(held)), 0, i);
                }
                if !seen.params.is_empty() {
                    let bytes = NonNull::from(&seen.params[..]).cast();
                    encoder.setBytes_length_atIndex(bytes, 4 * seen.params.len(), seen.held.len());
                }
                for (i, bytes) in seen.shared.iter().enumerate() {
                    encoder.setThreadgroupMemoryLength_atIndex(*bytes, i);
                }
            }
            encoder.dispatchThreads_threadsPerThreadgroup(size(seen.grid), size(seen.group));
        }
        encoder.endEncoding();
        commands_buffer.commit();
        commands_buffer.waitUntilCompleted();
        assert!(commands_buffer.error().is_none(), "GPU error: {:?}", commands_buffer.error());
        commands_buffer.GPUEndTime() - commands_buffer.GPUStartTime()
    }
}
