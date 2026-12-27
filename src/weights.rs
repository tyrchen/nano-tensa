//! Weights from a `.safetensors` file: eight bytes that give the length of a list, the
//! list (names, types, shapes, places) as JSON, and then nothing but numbers.

use crate::json::Json;
use std::error::Error;
use std::fs::File;
use std::os::unix::fs::FileExt;

pub struct Weights {
    file: File,
    list: Json,
    /// Where the numbers begin.
    start: u64,
}

impl Weights {
    pub fn open(path: &str) -> Result<Weights, Box<dyn Error>> {
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut length = [0; 8];
        file.read_exact_at(&mut length, 0)?;
        let length = u64::from_le_bytes(length);
        if length > file.metadata()?.len() {
            return Err(format!("{path}: not a safetensors file").into());
        }
        let mut list = vec![0; length as usize];
        file.read_exact_at(&mut list, 8)?;
        Ok(Weights { file, list: Json::parse(str::from_utf8(&list)?)?, start: 8 + length })
    }

    pub fn has(&self, name: &str) -> bool {
        self.list[name] != Json::Null
    }

    pub fn shape(&self, name: &str) -> Vec<usize> {
        self.list[name]["shape"].list().iter().filter_map(Json::number).map(|n| n as usize).collect()
    }

    /// One tensor as it lies in the file.
    pub fn bytes(&self, name: &str) -> Result<Vec<u8>, Box<dyn Error>> {
        let ends = &self.list[name]["data_offsets"];
        let [from, to] = ends.list() else { return Err(format!("no tensor {name}").into()) };
        let [from, to] = [from, to].map(|n| n.number().unwrap_or(0.0) as u64);
        let mut bytes = vec![0; to.saturating_sub(from) as usize];
        self.file.read_exact_at(&mut bytes, self.start + from)?;
        Ok(bytes)
    }

    /// Read one tensor. Our kernels compute in 32 bits, so 16-bit numbers are widened.
    pub fn read(&self, name: &str) -> Result<Vec<f32>, Box<dyn Error>> {
        let bytes = self.bytes(name)?;
        let numbers: Vec<f32> = match self.list[name]["dtype"].text() {
            Some("F32") => bytes.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect(),
            Some("BF16") => bytes.as_chunks().0.iter().map(|&b| widen(b)).collect(),
            other => return Err(format!("{name}: cannot read {other:?}").into()),
        };
        if numbers.len() != self.shape(name).iter().product() {
            return Err(format!("{name}: the shape does not fit the data").into());
        }
        Ok(numbers)
    }
}

/// BF16 is the upper half of a 32-bit float: put the lower half back as zeros.
fn widen(half: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(half) as u32) << 16)
}
