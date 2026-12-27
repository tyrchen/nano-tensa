//! Kernels by name, and commands sent one after the other as the engine does it.

use crate::chip::{Chip, Kernel, Memory};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr::NonNull;

type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

/// Kernels are compiled once. A planted mistake is a change of the source: `right` becomes `wrong`.
pub struct Lab<'a> {
    pub chip: &'a Chip,
    pub queue: Queue,
    kernels: RefCell<HashMap<String, Kernel>>,
    pub spoil: Option<[&'static str; 2]>,
}

impl Lab<'_> {
    pub fn new(chip: &Chip) -> Lab<'_> {
        Lab { chip, queue: chip.device.newCommandQueue().unwrap(), kernels: RefCell::default(), spoil: None }
    }

    pub fn kernel(&self, source: &str, name: &str, settings: &[(&str, String)]) -> Kernel {
        let key = format!("{name} {settings:?}");
        let compile = || {
            let settings: Vec<(&str, &str)> = settings.iter().map(|(key, value)| (*key, &**value)).collect();
            let mut source = source.to_string();
            if let Some([right, wrong]) = self.spoil
                && source.contains(right)
            {
                assert_eq!(source.matches(right).count(), 1, "{right}");
                source = source.replace(right, wrong);
            }
            self.chip.kernel(&source, name, &settings).unwrap_or_else(|e| panic!("{key}: {e}"))
        };
        self.kernels.borrow_mut().entry(key.clone()).or_insert_with(compile).clone()
    }
}

pub struct Command<'a> {
    pub kernel: Kernel,
    pub memory: Vec<&'a Memory>,
    pub params: Vec<u32>,
    /// All threads, and the threads of a threadgroup.
    pub grid: [usize; 3],
    pub group: [usize; 3],
    /// Bytes of threadgroup memory, for two places.
    pub shared: [usize; 2],
}

/// One command after the other, as in the engine, and wait. GPU seconds.
pub fn send(queue: &Queue, commands: &[&Command]) -> f64 {
    let buffer = queue.commandBuffer().unwrap();
    let encoder = buffer.computeCommandEncoder().unwrap();
    let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
    for command in commands {
        encoder.setComputePipelineState(&command.kernel);
        unsafe {
            for (i, memory) in command.memory.iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(memory), 0, i);
            }
            let bytes = NonNull::from(&command.params[..]).cast();
            encoder.setBytes_length_atIndex(bytes, 4 * command.params.len(), command.memory.len());
            for (i, &bytes) in command.shared.iter().enumerate().filter(|(_, bytes)| **bytes > 0) {
                encoder.setThreadgroupMemoryLength_atIndex(bytes, i);
            }
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size(command.grid), size(command.group));
    }
    encoder.endEncoding();
    buffer.commit();
    buffer.waitUntilCompleted();
    assert!(buffer.error().is_none(), "GPU error: {:?}", buffer.error());
    buffer.GPUEndTime() - buffer.GPUStartTime()
}
