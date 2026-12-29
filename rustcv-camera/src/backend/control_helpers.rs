//! Platform-agnostic hardware control clamping, step-snapping, and rollback helpers.
//!
//! Kept outside platform-only `#[cfg(target_os = ...)]` modules with zero OS dependencies
//! so unit tests run on every host platform via `cargo test -p rustcv-camera`.

use crate::error::{CameraError, Result};

/// Clamp `target` into `[min, max]` and snap to the nearest valid step `min + k * step.max(1)`
/// without exceeding `max`, using `i128` intermediate math to prevent overflow across full `i32` ranges.
///
/// When `min >= max`, returns `min`.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
pub(crate) fn snap_clamped_control_value(target: i64, min: i32, max: i32, step: i32) -> i32 {
    if min >= max {
        return min;
    }

    let min_i = i128::from(min);
    let max_i = i128::from(max);
    let step_i = i128::from(step).max(1);

    let clamped = i128::from(target).clamp(min_i, max_i);
    let offset = clamped - min_i;
    let max_steps = (max_i - min_i) / step_i;
    let k = ((offset + step_i / 2) / step_i).min(max_steps);

    (min_i + k * step_i) as i32
}

/// Map a normalized `[0.0, 1.0]` control value into `[min, max]` and snap to `step.max(1)`.
///
/// Out-of-range finite values are clamped to `[0.0, 1.0]`; non-finite (`NaN`, `±inf`) values
/// are treated as `0.0`.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
pub(crate) fn snap_normalized_control_value(norm: f32, min: i32, max: i32, step: i32) -> i32 {
    if min >= max {
        return min;
    }

    let n = if norm.is_finite() {
        f64::from(norm).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let span = f64::from(max) - f64::from(min);
    let target = (f64::from(min) + span * n).round() as i64;
    snap_clamped_control_value(target, min, max, step)
}

/// Convert exposure duration in microseconds to rounded V4L2 100-microsecond units.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const fn exposure_us_to_v4l2_units(exposure_us: u32) -> i64 {
    (exposure_us as i64 + 50) / 100
}

/// Safely apply a manual V4L2 control without clobbering auto mode on unsupported controls or
/// failed writes.
///
/// 1. Calls `query_fn()` first to obtain `(min, max, step, disabled)`. Returns
///    [`CameraError::ControlNotSupported`] immediately if `query_fn` fails or `disabled` is `true`,
///    without touching auto mode.
/// 2. Reads `prev_auto = get_auto_fn()`.
/// 3. Disables auto mode via `set_auto_fn(manual_mode_val)` (ignoring errors on cameras that lack
///    a separate auto-mode toggle).
/// 4. Calls `set_manual_fn(min, max, step)`. If it fails and `prev_auto` is `Some(prev)` with
///    `prev != manual_mode_val`, restores `set_auto_fn(prev)` before returning the error.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn set_v4l2_manual_control_safe<Q, G, SA, SM>(
    query_fn: Q,
    get_auto_fn: G,
    mut set_auto_fn: SA,
    set_manual_fn: SM,
    manual_mode_val: i32,
) -> Result<()>
where
    Q: FnOnce() -> Result<(i32, i32, i32, bool)>,
    G: FnOnce() -> Option<i32>,
    SA: FnMut(i32) -> Result<()>,
    SM: FnOnce(i32, i32, i32) -> Result<()>,
{
    let (min, max, step, disabled) = query_fn()?;
    if disabled {
        return Err(CameraError::ControlNotSupported(
            "V4L2 control is disabled".to_string(),
        ));
    }

    let prev_auto = get_auto_fn();
    let _ = set_auto_fn(manual_mode_val);

    if let Err(err) = set_manual_fn(min, max, step) {
        if let Some(prev) = prev_auto {
            if prev != manual_mode_val {
                let _ = set_auto_fn(prev);
            }
        }
        return Err(err);
    }

    Ok(())
}

/// Resolve the value argument to pass to DirectShow `IAMCameraControl::Set` /
/// `IAMVideoProcAmp::Set` when toggling auto mode.
///
/// Uses `get_fn()` when `Ok(cur)`; if `get_fn()` fails, falls back to `range_fn()`'s
/// `(min, max, step, def)` snapped via [`snap_clamped_control_value`]. Returns `Err` if both
/// `get_fn` and `range_fn` fail.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn resolve_windows_auto_control_value<G, R>(get_fn: G, range_fn: R) -> Result<i32>
where
    G: FnOnce() -> Result<i32>,
    R: FnOnce() -> Result<(i32, i32, i32, i32)>,
{
    if let Ok(cur) = get_fn() {
        return Ok(cur);
    }

    let (lo, hi, step, def) = range_fn()?;
    Ok(snap_clamped_control_value(i64::from(def), lo, hi, step))
}
