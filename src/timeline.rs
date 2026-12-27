//! Who did what, and when? The CPU and the GPU on the same clock.

use std::cell::RefCell;

/// The clock that Metal uses for the start and the end of a command buffer, in seconds.
pub fn now() -> f64 {
    unsafe extern "C" {
        safe fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    const UPTIME: u32 = 8;
    clock_gettime_nsec_np(UPTIME) as f64 / 1e9
}

/// Something that took a while.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub what: &'static str,
    pub start: f64,
    pub end: f64,
}

/// Off until somebody wants to look.
#[derive(Default)]
pub struct Timeline(RefCell<Option<Vec<Span>>>);

impl Timeline {
    pub fn start(&self) {
        self.0.replace(Some(vec![]));
    }

    /// What was noted since the start.
    pub fn stop(&self) -> Vec<Span> {
        self.0.take().unwrap_or_default()
    }

    pub fn note(&self, what: &'static str, start: f64, end: f64) {
        if let Some(spans) = &mut *self.0.borrow_mut() {
            spans.push(Span { what, start, end });
        }
    }

    /// Do some work and note how long it took.
    pub fn time<T>(&self, what: &'static str, work: impl FnOnce() -> T) -> T {
        let start = now();
        let result = work();
        self.note(what, start, now());
        result
    }
}
