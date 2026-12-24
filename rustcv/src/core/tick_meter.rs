//! High-precision stopwatch mirroring OpenCV's `cv::TickMeter`.

use std::time::{Duration, Instant};

/// Cumulative stopwatch for measuring per-frame latency and average FPS.
///
/// Call [`start`](Self::start) and [`stop`](Self::stop) around a processing block to
/// accumulate elapsed wall-clock time and increment the sample counter.
pub struct TickMeter {
    start_time: Option<Instant>,
    total_time: Duration,
    counter: u64,
}

impl Default for TickMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl TickMeter {
    /// Create a zeroed, stopped `TickMeter`.
    pub fn new() -> Self {
        Self {
            start_time: None,
            total_time: Duration::new(0, 0),
            counter: 0,
        }
    }

    /// Start measuring an interval (no-op if already running).
    pub fn start(&mut self) {
        if self.start_time.is_none() {
            self.start_time = Some(Instant::now());
        }
    }

    /// Stop the active interval, adding its duration to the total and incrementing the counter.
    pub fn stop(&mut self) {
        if let Some(start) = self.start_time.take() {
            self.total_time += start.elapsed();
            self.counter += 1;
        }
    }

    /// Reset elapsed time, sample counter, and running state to zero.
    pub fn reset(&mut self) {
        self.start_time = None;
        self.total_time = Duration::new(0, 0);
        self.counter = 0;
    }

    /// Compute average frames per second (`counter / total_seconds`), or `0.0` if no time elapsed.
    pub fn get_fps(&self) -> f64 {
        let secs = self.total_time.as_secs_f64();
        if secs > 0.0 {
            self.counter as f64 / secs
        } else {
            0.0
        }
    }

    /// Return the total number of completed [`start`](Self::start)/[`stop`](Self::stop) intervals.
    pub fn get_counter(&self) -> u64 {
        self.counter
    }
}
