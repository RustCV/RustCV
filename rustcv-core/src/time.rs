use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Process-wide monotonic anchor used to convert `Instant` values into relative `Duration`s.
static PROCESS_START: OnceLock<Instant> = OnceLock::new();

/// 软件锁相环 (Software PLL) 与时间同步器
///
/// 解决两个问题：
/// 1. 硬件时钟 (Hardware Timestamp) 通常与系统时钟 (System Time) 不同步。
/// 2. 硬件时钟存在漂移 (Drift)，且 USB 传输导致到达时间 (Arrival Time) 有抖动 (Jitter)。
///
/// 算法：基于最小二乘法的线性回归 (Linear Regression on Sliding Window)
#[derive(Debug)]
pub struct ClockSynchronizer {
    /// 滑动窗口大小 (例如最近 30 帧)
    window_size: usize,
    /// 历史数据点 (HW_Timestamp_ns, System_Arrival_Time)
    history: VecDeque<(u64, Instant)>,
    /// 估算的斜率 (Drift Rate, 无量纲: sys_ns / hw_ns)
    estimated_slope: f64,
    /// 估算的截距 (Offset, 纳秒)
    estimated_offset: f64,
}

impl ClockSynchronizer {
    pub fn new(window_size: usize) -> Self {
        Self {
            window_size: window_size.max(2),
            history: VecDeque::with_capacity(window_size.max(2)),
            estimated_slope: 1.0,
            estimated_offset: 0.0,
        }
    }

    /// 输入一帧的原始硬件时间戳，返回矫正后的系统时间（相对于进程启动单调时钟）
    ///
    /// * `hw_ns`: 驱动提供的硬件时间戳 (纳秒)
    /// * `arrival_time`: 帧到达用户态的系统时刻
    pub fn correct(&mut self, hw_ns: u64, arrival_time: Instant) -> Duration {
        if self.history.len() >= self.window_size {
            self.history.pop_front();
        }
        self.history.push_back((hw_ns, arrival_time));

        // 样本不足时直接返回相对于启动锚点的到达时间
        if self.history.len() < 5 {
            return self.instant_to_duration(arrival_time);
        }

        // 线性回归 (y = k * x + b)，x 和 y 统一使用纳秒 (f64)
        self.recalculate_regression();

        let (base_hw, base_sys) = *self.history.front().unwrap();
        let dx_ns = (hw_ns as f64) - (base_hw as f64);
        let predicted_dy_ns = self.estimated_slope * dx_ns + self.estimated_offset;

        let base_sys_dur = self.instant_to_duration(base_sys);
        if predicted_dy_ns >= 0.0 {
            base_sys_dur + Duration::from_nanos(predicted_dy_ns.round() as u64)
        } else {
            base_sys_dur.saturating_sub(Duration::from_nanos((-predicted_dy_ns).round() as u64))
        }
    }

    /// 最小二乘法线性回归（x: hw_ns 相对偏移，y: sys_ns 相对偏移）
    fn recalculate_regression(&mut self) {
        let n = self.history.len() as f64;
        let (base_hw, base_sys) = *self.history.front().unwrap();
        let base_sys_ns = self.instant_to_ns_f64(base_sys);

        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        let mut sum_xy = 0.0;
        let mut sum_xx = 0.0;

        for &(hw, sys) in &self.history {
            let x = (hw as f64) - (base_hw as f64);
            let y = self.instant_to_ns_f64(sys) - base_sys_ns;

            sum_x += x;
            sum_y += y;
            sum_xy += x * y;
            sum_xx += x * x;
        }

        let denominator = n * sum_xx - sum_x * sum_x;
        if denominator.abs() < 1e-6 {
            self.estimated_slope = 1.0;
            self.estimated_offset = 0.0;
        } else {
            self.estimated_slope = (n * sum_xy - sum_x * sum_y) / denominator;
            self.estimated_offset = (sum_y * sum_xx - sum_x * sum_xy) / denominator;
        }
    }

    /// 将 Instant 转为相对于进程启动锚点的纳秒 (f64)
    fn instant_to_ns_f64(&self, t: Instant) -> f64 {
        let start_time = PROCESS_START.get_or_init(Instant::now);
        if t >= *start_time {
            t.duration_since(*start_time).as_nanos() as f64
        } else {
            -(start_time.duration_since(t).as_nanos() as f64)
        }
    }

    fn instant_to_duration(&self, t: Instant) -> Duration {
        let anchor = PROCESS_START.get_or_init(Instant::now);
        t.saturating_duration_since(*anchor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_sync_tracks_nanosecond_intervals_accurately() {
        let mut sync = ClockSynchronizer::new(10);
        let t0 = Instant::now();
        let frame_ns: u64 = 33_333_333; // ~30fps

        let mut prev = Duration::ZERO;
        for i in 0..8u64 {
            let hw_ns = 1_000_000_000 + i * frame_ns;
            let arrival = t0 + Duration::from_nanos(i * frame_ns);
            let synced = sync.correct(hw_ns, arrival);
            if i >= 5 {
                let delta = synced.saturating_sub(prev);
                let diff_ns = delta.as_nanos().abs_diff(frame_ns as u128);
                assert!(
                    diff_ns < 10_000, // within 10us
                    "frame {}: expected delta ~{}ns, got {}ns",
                    i,
                    frame_ns,
                    delta.as_nanos()
                );
            }
            prev = synced;
        }
    }
}
