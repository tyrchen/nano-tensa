//! A weight becomes one of a few steps. Which steps, that is what one scale (and perhaps an offset) for a group
//! of weights says. Everything here is on paper: weights go in, the weights that would come back come out.

use nano_tensa::four::bf16;

/// Who shares a scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Share {
    Matrix,
    Row,
    /// So many neighbours in a row.
    Group(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fit {
    /// Steps from -7 to 7 (in 4 bits), and the largest weight lands on 7 or -7. Step -8 is never used.
    Even,
    /// The largest weight lands on -8, whatever its sign: the scale may be negative.
    Signed,
    /// Like Signed, but try smaller scales too, and keep the one with the smallest error. A large weight may
    /// then be cut off, so that the others get finer steps.
    Search,
    /// Steps from 0 to 15, from the smallest weight to the largest: a scale and an offset.
    Offset,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    pub bits: u32,
    pub share: Share,
    pub fit: Fit,
}

/// The tried scales, as shares of the one that cuts nothing off.
fn tries() -> impl Iterator<Item = f32> {
    (0..=20).map(|i| 1.0 - i as f32 / 40.0)
}

impl Way {
    pub fn name(self) -> String {
        let share = match self.share {
            Share::Matrix => "matrix".into(),
            Share::Row => "row".into(),
            Share::Group(n) => format!("{n}"),
        };
        format!("{}bit_{share}_{}", self.bits, format!("{:?}", self.fit).to_lowercase())
    }

    /// Bits a weight takes, with its share of the 16-bit scale and offset.
    pub fn real_bits(self, rows: usize, cols: usize) -> f64 {
        let extra = if self.fit == Fit::Offset { 32.0 } else { 16.0 };
        let sharing = match self.share {
            Share::Matrix => rows * cols,
            Share::Row => cols,
            Share::Group(n) => n.min(cols),
        };
        self.bits as f64 + extra / sharing as f64
    }

    /// The steps of one group and what they stand for: (scale, offset, steps).
    pub fn steps(self, group: &[f32]) -> (f32, f32, Vec<i32>) {
        let half = 1i32 << (self.bits - 1);
        if self.fit == Fit::Offset {
            let low = group.iter().copied().fold(f32::INFINITY, f32::min);
            let high = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let (scale, low) = (bf16((high - low) / (2 * half - 1) as f32), bf16(low));
            let step = |x: f32| if scale == 0.0 { 0 } else { ((x - low) / scale).round() as i32 };
            return (scale, low, group.iter().map(|&x| step(x).clamp(0, 2 * half - 1)).collect());
        }
        let largest =
            group.iter().copied().fold(0.0f32, |most, x| if x.abs() > most.abs() { x } else { most });
        let step = |x: f32, scale: f32| {
            if scale == 0.0 { 0 } else { ((x / scale).round() as i32).clamp(-half, half - 1) }
        };
        let full =
            if self.fit == Fit::Even { largest.abs() / (half - 1) as f32 } else { -largest / half as f32 };
        let mut scale = bf16(full);
        if self.fit == Fit::Search {
            let error = |scale: f32| -> f32 {
                group.iter().map(|&x| (x - step(x, scale) as f32 * scale).powi(2)).sum()
            };
            let best = tries().map(|t| bf16(full * t)).map(|s| (error(s), s));
            scale = best.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
        }
        (scale, 0.0, group.iter().map(|&x| step(x, scale)).collect())
    }

    /// The matrix as it comes back.
    pub fn there_and_back(self, weights: &[f32], cols: usize) -> Vec<f32> {
        let mut back = vec![0.0; weights.len()];
        let one = |group: &[f32], back: &mut [f32]| {
            let (scale, offset, steps) = self.steps(group);
            back.iter_mut().zip(steps).for_each(|(y, step)| *y = step as f32 * scale + offset);
        };
        if self.share == Share::Matrix {
            one(weights, &mut back);
            return back;
        }
        let size = if let Share::Group(n) = self.share { n } else { cols };
        // Whole rows for every thread.
        let part = weights.len().div_ceil(cols).div_ceil(8) * cols;
        std::thread::scope(|scope| {
            for (weights, back) in weights.chunks(part).zip(back.chunks_mut(part)) {
                scope.spawn(move || {
                    for (row, back) in weights.chunks(cols).zip(back.chunks_mut(cols)) {
                        row.chunks(size)
                            .zip(back.chunks_mut(size))
                            .for_each(|(group, back)| one(group, back));
                    }
                });
            }
        });
        back
    }
}

/// The squared length of what is lost, and of the weights themselves.
pub fn lost(weights: &[f32], back: &[f32]) -> [f64; 2] {
    let square = |x: f32| x as f64 * x as f64;
    let lost = weights.iter().zip(back).map(|(a, b)| square(a - b)).sum();
    [lost, weights.iter().map(|&x| square(x)).sum()]
}
