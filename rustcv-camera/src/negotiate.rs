//! Cross-platform camera format, resolution, and frame-rate negotiation.
//!
//! All native backends (Linux V4L2, Windows MSMF, and macOS AVFoundation via its
//! mirrored Objective-C comparator) follow the same lexicographic priority policy:
//!
//! 1. **Explicit pixel format**: When [`CameraConfig::pixel_format`] is set, only
//!    candidates matching that exact format are considered (otherwise
//!    [`CameraError::FormatNotSupported`] is returned). During automatic selection
//!    (`pixel_format == None`), undecodable [`PixelFormat::Other`] formats (e.g.,
//!    H.264, GREY, Y16) are skipped so they cannot win solely due to a higher FPS.
//! 2. **Closest resolution**: Minimize Manhattan distance `|w - target_w| + |h - target_h|`.
//!    Resolution accuracy always takes precedence over FPS and format penalties.
//! 3. **Closest achievable FPS (or highest FPS in `max_fps` mode)**:
//!    - Known frame-rate capabilities are preferred over [`FpsCapability::Unknown`].
//!    - Frame rates are compared in rounded milli-fps (`u64`, `30.0 fps = 30_000`) so
//!      NTSC/UVC fractional rates such as `30000/1001` (`29.97 fps`) are never truncated
//!      to `29`.
//!    - A `±0.5 fps` (`500` milli-fps) tolerance bucket treats `29.97 fps` and
//!      `30.00 fps` as equally satisfying a `30 fps` request so format tie-breaking can
//!      choose the lower-cost format without sacrificing frame rate.
//!    - On equidistant misses in exact-FPS mode (e.g., `15 fps` vs `45 fps` for target
//!      `30 fps`), the higher frame rate wins.
//! 4. **Format preference (tie-breaker only)**: Never overrides resolution or FPS.
//!    - Without `turbojpeg` (default) or at `>= 59.5 fps`: prefer uncompressed formats
//!      (`YUYV` / `NV12` > `BGR24` / `RGB24` > `BGRA32` > `MJPEG`).
//!    - With `turbojpeg` and `< 59.5 fps`: prefer `MJPEG` to conserve USB bandwidth
//!      while decoding quickly via SIMD.

// Invoked directly by Linux V4L2 and Windows MSMF backends and unit-tested on all platforms.
#![cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]

use std::cmp::Reverse;

use crate::config::CameraConfig;
use crate::error::{CameraError, Result};
use crate::pixel_format::PixelFormat;

/// Tolerance bucket (`±0.5 fps` = `500` milli-fps) so NTSC/UVC discrete clock rates
/// (e.g., `30000/1001 ≈ 29.97 fps` or `10000000/333333 ≈ 30.00003 fps`) are treated as
/// exact matches for integer targets like `30 fps`.
pub(crate) const FPS_TOLERANCE_MILLI: u64 = 500;

/// Threshold (`59.5 fps` in milli-fps) above which uncompressed formats are preferred
/// even when `turbojpeg` is enabled, covering both `60.0 fps` and NTSC `59.94 fps`.
const HIGH_FPS_UNCOMPRESSED_THRESHOLD_MILLI: u64 = 59_500;

/// Default target resolution width when `CameraConfig::width` is `None`.
pub(crate) const DEFAULT_WIDTH: u32 = 640;

/// Default target resolution height when `CameraConfig::height` is `None`.
pub(crate) const DEFAULT_HEIGHT: u32 = 480;

/// Default target frame rate when `CameraConfig::fps` is `None`.
pub(crate) const DEFAULT_FPS: u32 = 30;

/// Exact rational frame rate (`num / den` frames per second).
///
/// Preserves driver-advertised fractions such as `30000/1001` (NTSC 29.97 fps) and
/// `10000000/333333` (UVC 30.00003 fps) without integer truncation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameRate {
    /// Numerator in frames (MSMF `MF_MT_FRAME_RATE` high 32 bits; V4L2 `timeperframe.denominator`).
    num: u32,
    /// Denominator in seconds (MSMF `MF_MT_FRAME_RATE` low 32 bits; V4L2 `timeperframe.numerator`).
    den: u32,
}

impl FrameRate {
    /// Construct a rational frame rate (`num / den` fps), returning `None` if either term is `0`.
    pub(crate) fn new(num: u32, den: u32) -> Option<Self> {
        if num == 0 || den == 0 {
            return None;
        }
        Some(Self { num, den })
    }

    /// Construct a rational frame rate from a V4L2 `timeperframe` interval (`sec_num / sec_den`
    /// seconds per frame), inverting it into `sec_den / sec_num` frames per second.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn from_v4l2_interval(sec_num: u32, sec_den: u32) -> Option<Self> {
        Self::new(sec_den, sec_num)
    }

    /// Convert back to a V4L2 `timeperframe` `(numerator_sec, denominator_frames)` pair.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn to_v4l2_interval(self) -> (u32, u32) {
        (self.den, self.num)
    }

    /// Convert to rounded milli-fps (`1.0 fps = 1_000`) using overflow-free `u128` math.
    pub(crate) fn milli_fps(self) -> u64 {
        let num = u128::from(self.num);
        let den = u128::from(self.den);
        let milli = (num * 1_000 + den / 2) / den;
        milli.min(u128::from(u64::MAX)) as u64
    }

    /// Convert to the nearest positive integer FPS (`>= 1`).
    pub(crate) fn rounded_fps(self) -> u32 {
        let num = u128::from(self.num);
        let den = u128::from(self.den);
        let rounded = (num + den / 2) / den;
        rounded.clamp(1, u128::from(u32::MAX)) as u32
    }
}

/// Frame-rate capabilities advertised by a camera driver for a specific `(format, width, height)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FpsCapability {
    /// One or more discrete frame rates reported by the driver.
    Discrete(Vec<FrameRate>),
    /// Continuous or stepwise frame-rate range `[min_milli_fps, max_milli_fps]`.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Range {
        min_milli_fps: u64,
        max_milli_fps: u64,
    },
    /// Driver did not report frame-rate information (e.g., `ENOTTY` on virtual cameras).
    Unknown,
}

/// A single candidate capture mode enumerated from an OS backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModeCandidate {
    /// Opaque backend-owned index (e.g., index into a `Vec<IMFMediaType>` on Windows).
    pub index: usize,
    pub pixel_format: PixelFormat,
    pub width: u32,
    pub height: u32,
    pub fps_caps: FpsCapability,
}

/// The winning capture mode selected by [`select_best_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedMode {
    /// Backend index copied from the winning [`ModeCandidate`].
    pub index: usize,
    pub pixel_format: PixelFormat,
    pub width: u32,
    pub height: u32,
    /// Rounded integer FPS (`>= 1`) to apply or report when no discrete rational rate exists.
    pub target_fps: u32,
    /// Exact driver-advertised discrete rational frame rate, when selected from
    /// [`FpsCapability::Discrete`]. Backends like V4L2 can pass this verbatim to
    /// `VIDIOC_S_PARM` to avoid rounding mismatches.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub exact_rate: Option<FrameRate>,
}

#[derive(Debug, Clone, Copy)]
enum ResolvedFps {
    Known {
        achieved_milli: u64,
        exact_rate: Option<FrameRate>,
    },
    Unknown,
}

/// Lexicographic ranking key ordered from highest to lowest priority (smaller is better).
///
/// Field declaration order defines the exact `Ord` comparison order:
/// 1. `res_dist`: Manhattan resolution distance `|w - target_w| + |h - target_h|`
/// 2. `fps_known_rank`: `0` for known FPS capabilities, `1` for [`FpsCapability::Unknown`]
/// 3. `primary_fps_key`: `fps_bucket` in exact-FPS mode, or `u64::MAX - rounded_fps` in `max_fps`
/// 4. `below_target_on_miss`: `1` if missing target below in exact-FPS mode, else `0`
/// 5. `format_penalty`: decoding/bandwidth tie-breaker (never overrides resolution or FPS)
/// 6. `raw_fps_diff`: exact milli-fps delta within the `±0.5 fps` tolerance bucket
/// 7. `achieved_milli`: highest exact milli-fps micro tie-breaker (via [`Reverse`])
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ModeRankKey {
    res_dist: u64,
    fps_known_rank: u8,
    primary_fps_key: u64,
    below_target_on_miss: u8,
    format_penalty: u8,
    raw_fps_diff: u64,
    achieved_milli: Reverse<u64>,
}

fn resolve_candidate_fps(
    caps: &FpsCapability,
    max_fps_mode: bool,
    target_milli: u64,
) -> ResolvedFps {
    match caps {
        FpsCapability::Discrete(rates) if !rates.is_empty() => {
            let best = if max_fps_mode {
                *rates
                    .iter()
                    .max_by_key(|r| r.milli_fps())
                    .expect("non-empty discrete rates")
            } else {
                *rates
                    .iter()
                    .min_by_key(|r| {
                        let m = r.milli_fps();
                        (m.abs_diff(target_milli), Reverse(m))
                    })
                    .expect("non-empty discrete rates")
            };
            ResolvedFps::Known {
                achieved_milli: best.milli_fps(),
                exact_rate: Some(best),
            }
        }
        FpsCapability::Range {
            min_milli_fps,
            max_milli_fps,
        } => {
            let lo = (*min_milli_fps).min(*max_milli_fps);
            let hi = (*min_milli_fps).max(*max_milli_fps);
            let achieved = if max_fps_mode {
                hi
            } else {
                target_milli.clamp(lo, hi)
            };
            ResolvedFps::Known {
                achieved_milli: achieved,
                exact_rate: None,
            }
        }
        FpsCapability::Discrete(_) | FpsCapability::Unknown => ResolvedFps::Unknown,
    }
}

/// Format tie-breaker penalty used strictly after resolution and frame-rate matching.
fn format_penalty(pf: PixelFormat, effective_milli_fps: u64, turbojpeg_enabled: bool) -> u8 {
    let prefer_uncompressed =
        !turbojpeg_enabled || effective_milli_fps >= HIGH_FPS_UNCOMPRESSED_THRESHOLD_MILLI;
    if prefer_uncompressed {
        match pf {
            PixelFormat::Yuyv | PixelFormat::Nv12 => 0,
            PixelFormat::Bgr24 | PixelFormat::Rgb24 => 10,
            PixelFormat::Bgra32 => 20,
            PixelFormat::Mjpeg => 50,
            PixelFormat::Y16 | PixelFormat::P010 | PixelFormat::Other(_) => 200,
        }
    } else {
        match pf {
            PixelFormat::Mjpeg => 0,
            PixelFormat::Yuyv | PixelFormat::Nv12 => 50,
            PixelFormat::Bgr24 | PixelFormat::Rgb24 => 60,
            PixelFormat::Bgra32 => 70,
            PixelFormat::Y16 | PixelFormat::P010 | PixelFormat::Other(_) => 200,
        }
    }
}

/// Select the best capture mode from `candidates` using the unified cross-platform
/// lexicographic negotiation policy.
///
/// Ignore modes with a zero width or height. Returns [`CameraError::FormatNotSupported`]
/// if no remaining candidate satisfies the format filter.
pub(crate) fn select_best_mode(
    candidates: &[ModeCandidate],
    config: &CameraConfig,
    turbojpeg_enabled: bool,
) -> Result<SelectedMode> {
    let target_w = config.width.unwrap_or(DEFAULT_WIDTH);
    let target_h = config.height.unwrap_or(DEFAULT_HEIGHT);
    let max_fps_mode = config.is_max_fps();
    let requested_fps = config.target_fps().unwrap_or(DEFAULT_FPS).max(1);
    let target_milli = u64::from(requested_fps) * 1_000;

    let mut best: Option<(ModeRankKey, &ModeCandidate, ResolvedFps)> = None;

    for cand in candidates {
        if cand.width == 0 || cand.height == 0 {
            continue;
        }
        // Respect explicit pixel_format, or skip undecodable / reserved formats in auto mode.
        if let Some(req_pf) = config.pixel_format {
            if cand.pixel_format != req_pf {
                continue;
            }
        } else if matches!(
            cand.pixel_format,
            PixelFormat::Y16 | PixelFormat::P010 | PixelFormat::Other(_)
        ) {
            continue;
        }

        let res_dist =
            u64::from(cand.width.abs_diff(target_w)) + u64::from(cand.height.abs_diff(target_h));
        let resolved_fps = resolve_candidate_fps(&cand.fps_caps, max_fps_mode, target_milli);

        let key = if max_fps_mode {
            let (fps_known_rank, inv_rounded_fps, achieved_milli) = match resolved_fps {
                ResolvedFps::Known { achieved_milli, .. } => {
                    let rounded = achieved_milli.saturating_add(500) / 1_000;
                    (0u8, u64::MAX - rounded, achieved_milli)
                }
                ResolvedFps::Unknown => (1u8, u64::MAX, 0),
            };
            let effective_for_fmt = if fps_known_rank == 0 {
                achieved_milli
            } else {
                target_milli
            };
            let fmt_pen = format_penalty(cand.pixel_format, effective_for_fmt, turbojpeg_enabled);
            ModeRankKey {
                res_dist,
                fps_known_rank,
                primary_fps_key: inv_rounded_fps,
                below_target_on_miss: 0,
                format_penalty: fmt_pen,
                raw_fps_diff: 0,
                achieved_milli: Reverse(achieved_milli),
            }
        } else {
            let (fps_known_rank, fps_bucket, below_target_on_miss, raw_diff, achieved_milli) =
                match resolved_fps {
                    ResolvedFps::Known { achieved_milli, .. } => {
                        let raw_diff = achieved_milli.abs_diff(target_milli);
                        let bucket = if raw_diff <= FPS_TOLERANCE_MILLI {
                            0
                        } else {
                            raw_diff
                        };
                        let below = u8::from(bucket > 0 && achieved_milli < target_milli);
                        (0u8, bucket, below, raw_diff, achieved_milli)
                    }
                    ResolvedFps::Unknown => (1u8, u64::MAX, 1u8, u64::MAX, 0),
                };
            let effective_for_fmt = if fps_known_rank == 0 {
                achieved_milli
            } else {
                target_milli
            };
            let fmt_pen = format_penalty(cand.pixel_format, effective_for_fmt, turbojpeg_enabled);
            ModeRankKey {
                res_dist,
                fps_known_rank,
                primary_fps_key: fps_bucket,
                below_target_on_miss,
                format_penalty: fmt_pen,
                raw_fps_diff: raw_diff,
                achieved_milli: Reverse(achieved_milli),
            }
        };

        if best.as_ref().is_none_or(|(best_key, _, _)| key < *best_key) {
            best = Some((key, cand, resolved_fps));
        }
    }

    let (_, winner, resolved_fps) = best.ok_or(CameraError::FormatNotSupported)?;
    let (target_fps, exact_rate) = match resolved_fps {
        ResolvedFps::Known {
            achieved_milli,
            exact_rate,
        } => {
            let rounded = exact_rate.map_or_else(
                || {
                    (achieved_milli.saturating_add(500) / 1_000).clamp(1, u64::from(u32::MAX))
                        as u32
                },
                FrameRate::rounded_fps,
            );
            (rounded, exact_rate)
        }
        ResolvedFps::Unknown => (requested_fps, None),
    };

    Ok(SelectedMode {
        index: winner.index,
        pixel_format: winner.pixel_format,
        width: winner.width,
        height: winner.height,
        target_fps,
        exact_rate,
    })
}

/// Clamp a requested V4L2 `STEPWISE` or `CONTINUOUS` frame dimension to `[min, max]`
/// aligned to `step` (treating `step == 0` as `1`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn clamp_stepwise_dim(target: u32, min: u32, max: u32, step: u32) -> u32 {
    if min >= max {
        return min;
    }
    let clamped = target.clamp(min, max);
    let step = step.max(1);
    let offset = clamped - min;
    // Snap to nearest valid step within [min, max].
    let lower = min + (offset / step) * step;
    let upper = lower.saturating_add(step).min(max);
    if target.abs_diff(upper) < target.abs_diff(lower) && (upper - min).is_multiple_of(step) {
        upper
    } else {
        lower
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn discrete_mode(
        index: usize,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
        fps_list: &[u32],
    ) -> ModeCandidate {
        ModeCandidate {
            index,
            pixel_format,
            width,
            height,
            fps_caps: FpsCapability::Discrete(
                fps_list
                    .iter()
                    .map(|&f| FrameRate::new(f, 1).unwrap())
                    .collect(),
            ),
        }
    }

    /// Real Chicony HD Webcam (04f2:b78a) capability matrix from Issue #11.
    fn chicony_hd_webcam_modes() -> Vec<ModeCandidate> {
        vec![
            discrete_mode(0, PixelFormat::Yuyv, 640, 480, &[30]),
            discrete_mode(1, PixelFormat::Yuyv, 1280, 720, &[10]),
            discrete_mode(2, PixelFormat::Mjpeg, 640, 480, &[30]),
            discrete_mode(3, PixelFormat::Mjpeg, 1280, 720, &[30]),
        ]
    }

    /// Real Wed Camera (32e6:9221) capability matrix from Issue #11.
    fn wed_camera_modes() -> Vec<ModeCandidate> {
        vec![
            discrete_mode(0, PixelFormat::Yuyv, 640, 480, &[30]),
            discrete_mode(1, PixelFormat::Yuyv, 800, 600, &[20]),
            discrete_mode(2, PixelFormat::Yuyv, 1280, 720, &[10]),
            discrete_mode(3, PixelFormat::Yuyv, 1920, 1080, &[5]),
            discrete_mode(4, PixelFormat::Mjpeg, 640, 480, &[30]),
            discrete_mode(5, PixelFormat::Mjpeg, 800, 600, &[30]),
            discrete_mode(6, PixelFormat::Mjpeg, 1280, 720, &[30]),
            discrete_mode(7, PixelFormat::Mjpeg, 1920, 1080, &[30]),
        ]
    }

    #[test]
    fn issue_11_chicony_640x480_at_30_prefers_yuyv_without_turbojpeg() {
        let cfg = CameraConfig::new().resolution(640, 480).fps(30);
        let sel = select_best_mode(&chicony_hd_webcam_modes(), &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Yuyv);
        assert_eq!((sel.width, sel.height, sel.target_fps), (640, 480, 30));
    }

    #[test]
    fn issue_11_chicony_1280x720_at_30_selects_mjpeg_over_10fps_yuyv() {
        let cfg = CameraConfig::new().resolution(1280, 720).fps(30);
        let sel = select_best_mode(&chicony_hd_webcam_modes(), &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!((sel.width, sel.height, sel.target_fps), (1280, 720, 30));
    }

    #[test]
    fn issue_11_chicony_1280x720_at_60_selects_mjpeg_at_30() {
        let cfg = CameraConfig::new().resolution(1280, 720).fps(60);
        let sel = select_best_mode(&chicony_hd_webcam_modes(), &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!((sel.width, sel.height, sel.target_fps), (1280, 720, 30));
    }

    #[test]
    fn issue_11_chicony_1280x720_max_fps_selects_mjpeg_at_30() {
        let cfg = CameraConfig::new().resolution(1280, 720).max_fps();
        let sel = select_best_mode(&chicony_hd_webcam_modes(), &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!((sel.width, sel.height, sel.target_fps), (1280, 720, 30));
    }

    #[test]
    fn issue_11_explicit_yuyv_at_1280x720_is_strictly_respected() {
        let cfg = CameraConfig::new()
            .resolution(1280, 720)
            .fps(30)
            .pixel_format(PixelFormat::Yuyv);
        let sel = select_best_mode(&chicony_hd_webcam_modes(), &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Yuyv);
        assert_eq!((sel.width, sel.height, sel.target_fps), (1280, 720, 10));
    }

    #[test]
    fn issue_11_wed_camera_1920x1080_at_30_selects_mjpeg_over_5fps_yuyv() {
        let cfg = CameraConfig::new().resolution(1920, 1080).fps(30);
        let sel = select_best_mode(&wed_camera_modes(), &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!((sel.width, sel.height, sel.target_fps), (1920, 1080, 30));
    }

    #[test]
    fn turbojpeg_tie_breaks_toward_mjpeg_below_60fps_and_uncompressed_at_60fps() {
        let modes = vec![
            discrete_mode(0, PixelFormat::Yuyv, 640, 480, &[30, 60]),
            discrete_mode(1, PixelFormat::Mjpeg, 640, 480, &[30, 60]),
        ];

        let cfg_30 = CameraConfig::new().resolution(640, 480).fps(30);
        let sel_30 = select_best_mode(&modes, &cfg_30, true).unwrap();
        assert_eq!(sel_30.pixel_format, PixelFormat::Mjpeg);
        assert_eq!(sel_30.target_fps, 30);

        let cfg_60 = CameraConfig::new().resolution(640, 480).fps(60);
        let sel_60 = select_best_mode(&modes, &cfg_60, true).unwrap();
        assert_eq!(sel_60.pixel_format, PixelFormat::Yuyv);
        assert_eq!(sel_60.target_fps, 60);
    }

    #[test]
    fn auto_selection_skips_undecodable_other_formats_even_with_higher_fps() {
        let h264 = PixelFormat::Other(u32::from_le_bytes(*b"H264"));
        let modes = vec![
            discrete_mode(0, h264, 1280, 720, &[60]),
            discrete_mode(1, PixelFormat::Mjpeg, 1280, 720, &[30]),
            discrete_mode(2, PixelFormat::Yuyv, 1280, 720, &[10]),
        ];

        let auto_cfg = CameraConfig::new().resolution(1280, 720).fps(60);
        let sel = select_best_mode(&modes, &auto_cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!(sel.target_fps, 30);

        // Explicitly requesting H264 is still honored.
        let explicit_cfg = CameraConfig::new()
            .resolution(1280, 720)
            .fps(60)
            .pixel_format(h264);
        let sel_h264 = select_best_mode(&modes, &explicit_cfg, false).unwrap();
        assert_eq!(sel_h264.pixel_format, h264);
        assert_eq!(sel_h264.target_fps, 60);
    }

    #[test]
    fn ntsc_fractional_fps_is_not_truncated_and_ties_fairly_with_30fps() {
        let ntsc_30 = FrameRate::from_v4l2_interval(1001, 30_000).unwrap();
        assert_eq!(ntsc_30.milli_fps(), 29_970);
        assert_eq!(ntsc_30.rounded_fps(), 30);
        assert_eq!(ntsc_30.to_v4l2_interval(), (1001, 30_000));

        let modes = vec![
            ModeCandidate {
                index: 0,
                pixel_format: PixelFormat::Yuyv,
                width: 640,
                height: 480,
                fps_caps: FpsCapability::Discrete(vec![ntsc_30]),
            },
            discrete_mode(1, PixelFormat::Mjpeg, 640, 480, &[30]),
        ];

        // Exact 30fps mode: YUYV @ 29.97 is within ±0.5 fps tolerance, so YUYV wins tie-break.
        let cfg = CameraConfig::new().resolution(640, 480).fps(30);
        let sel = select_best_mode(&modes, &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Yuyv);
        assert_eq!(sel.target_fps, 30);
        assert_eq!(sel.exact_rate, Some(ntsc_30));

        // Max-FPS mode: both round to 30fps, so YUYV @ 29.97 still wins without turbojpeg.
        let cfg_max = CameraConfig::new().resolution(640, 480).max_fps();
        let sel_max = select_best_mode(&modes, &cfg_max, false).unwrap();
        assert_eq!(sel_max.pixel_format, PixelFormat::Yuyv);
        assert_eq!(sel_max.target_fps, 30);
    }

    #[test]
    fn skips_zero_dimensions_before_ranking_modes() {
        let modes = [
            discrete_mode(0, PixelFormat::Yuyv, 0, 0, &[30]),
            discrete_mode(1, PixelFormat::Yuyv, 0, 120, &[30]),
            discrete_mode(2, PixelFormat::Yuyv, 160, 0, &[30]),
            discrete_mode(3, PixelFormat::Mjpeg, 640, 480, &[30]),
        ];
        let cfg = CameraConfig::new().resolution(160, 120);
        let selected = select_best_mode(&modes, &cfg, false).unwrap();
        assert_eq!(selected.index, 3);
    }

    #[test]
    fn rejects_explicit_format_when_only_matching_modes_are_empty() {
        let modes = [
            discrete_mode(0, PixelFormat::Yuyv, 0, 480, &[30]),
            discrete_mode(1, PixelFormat::Mjpeg, 640, 480, &[30]),
        ];
        let cfg = CameraConfig::new().pixel_format(PixelFormat::Yuyv);
        let err = select_best_mode(&modes, &cfg, false).unwrap_err();
        assert!(matches!(err, CameraError::FormatNotSupported));
    }

    #[test]
    fn resolution_match_always_dominates_fps_and_format_penalty() {
        let modes = vec![
            discrete_mode(0, PixelFormat::Yuyv, 1280, 700, &[30]),
            discrete_mode(1, PixelFormat::Mjpeg, 1280, 720, &[30]),
        ];

        // Even though YUYV has 0 format penalty vs MJPEG's 50, exact 1280x720 must win.
        let cfg = CameraConfig::new().resolution(1280, 720).fps(30);
        let sel = select_best_mode(&modes, &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!((sel.width, sel.height), (1280, 720));
    }

    #[test]
    fn continuous_range_and_unknown_fps_fallback_work_cleanly() {
        let range_modes = vec![
            ModeCandidate {
                index: 0,
                pixel_format: PixelFormat::Yuyv,
                width: 1280,
                height: 720,
                fps_caps: FpsCapability::Range {
                    min_milli_fps: 5_000,
                    max_milli_fps: 15_000,
                },
            },
            ModeCandidate {
                index: 1,
                pixel_format: PixelFormat::Mjpeg,
                width: 1280,
                height: 720,
                fps_caps: FpsCapability::Range {
                    min_milli_fps: 10_000,
                    max_milli_fps: 60_000,
                },
            },
        ];

        let cfg = CameraConfig::new().resolution(1280, 720).fps(30);
        let sel = select_best_mode(&range_modes, &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!(sel.target_fps, 30);
        assert_eq!(sel.exact_rate, None);

        // All-unknown fallback (e.g. v4l2loopback) falls back to (res_dist, format_penalty).
        let unknown_modes = vec![
            ModeCandidate {
                index: 0,
                pixel_format: PixelFormat::Mjpeg,
                width: 1280,
                height: 720,
                fps_caps: FpsCapability::Unknown,
            },
            ModeCandidate {
                index: 1,
                pixel_format: PixelFormat::Yuyv,
                width: 1280,
                height: 720,
                fps_caps: FpsCapability::Unknown,
            },
        ];
        let sel_u = select_best_mode(&unknown_modes, &cfg, false).unwrap();
        assert_eq!(sel_u.pixel_format, PixelFormat::Yuyv);
        assert_eq!(sel_u.target_fps, 30);

        // Mixed known vs unknown: known mode matching target beats unverified unknown mode.
        let mixed = vec![
            ModeCandidate {
                index: 0,
                pixel_format: PixelFormat::Yuyv,
                width: 1280,
                height: 720,
                fps_caps: FpsCapability::Unknown,
            },
            discrete_mode(1, PixelFormat::Mjpeg, 1280, 720, &[30]),
        ];
        let sel_m = select_best_mode(&mixed, &cfg, false).unwrap();
        assert_eq!(sel_m.pixel_format, PixelFormat::Mjpeg);
    }

    #[test]
    fn equidistant_fps_miss_prefers_higher_fps_and_zero_fps_is_safe() {
        let modes = vec![
            discrete_mode(0, PixelFormat::Yuyv, 640, 480, &[15]),
            discrete_mode(1, PixelFormat::Mjpeg, 640, 480, &[45]),
        ];
        let cfg = CameraConfig::new().resolution(640, 480).fps(30);
        let sel = select_best_mode(&modes, &cfg, false).unwrap();
        assert_eq!(sel.pixel_format, PixelFormat::Mjpeg);
        assert_eq!(sel.target_fps, 45);

        // fps(0) is normalized to >= 1 and never panics or divides by zero.
        let cfg_zero = CameraConfig::new().resolution(640, 480).fps(0);
        let sel_zero = select_best_mode(&modes, &cfg_zero, false).unwrap();
        assert_eq!(sel_zero.target_fps, 15);
    }

    #[test]
    fn missing_explicit_format_returns_format_not_supported() {
        let cfg = CameraConfig::new()
            .resolution(640, 480)
            .pixel_format(PixelFormat::Nv12);
        let err = select_best_mode(&chicony_hd_webcam_modes(), &cfg, false).unwrap_err();
        assert!(matches!(err, CameraError::FormatNotSupported));
    }

    #[test]
    fn stepwise_dimension_clamping_aligns_to_step() {
        assert_eq!(clamp_stepwise_dim(1280, 320, 1920, 16), 1280);
        assert_eq!(clamp_stepwise_dim(1285, 320, 1920, 16), 1280);
        assert_eq!(clamp_stepwise_dim(1290, 320, 1920, 16), 1296);
        assert_eq!(clamp_stepwise_dim(100, 320, 1920, 16), 320);
        assert_eq!(clamp_stepwise_dim(4000, 320, 1920, 16), 1920);
        assert_eq!(clamp_stepwise_dim(640, 640, 640, 0), 640);
    }

    #[test]
    fn select_best_mode_handles_max_milli_fps_near_u64_max_without_overflow() {
        let cfg_max = CameraConfig::new().resolution(1280, 720).max_fps();
        let cfg_exact = CameraConfig::new().resolution(1280, 720).fps(u32::MAX);

        for &max_milli in &[u64::MAX, u64::MAX - 500, u64::MAX - 1] {
            let modes = vec![ModeCandidate {
                index: 0,
                pixel_format: PixelFormat::Yuyv,
                width: 1280,
                height: 720,
                fps_caps: FpsCapability::Range {
                    min_milli_fps: 0,
                    max_milli_fps: max_milli,
                },
            }];

            let sel_max = select_best_mode(&modes, &cfg_max, false).unwrap();
            assert_eq!(sel_max.target_fps, u32::MAX);

            let sel_exact = select_best_mode(&modes, &cfg_exact, false).unwrap();
            assert_eq!(sel_exact.target_fps, u32::MAX);

            let tight_modes = vec![ModeCandidate {
                index: 0,
                pixel_format: PixelFormat::Yuyv,
                width: 1280,
                height: 720,
                fps_caps: FpsCapability::Range {
                    min_milli_fps: max_milli,
                    max_milli_fps: u64::MAX,
                },
            }];
            let sel_tight_exact = select_best_mode(&tight_modes, &cfg_exact, false).unwrap();
            assert_eq!(sel_tight_exact.target_fps, u32::MAX);
        }

        // Normal discrete fractional rounding (30_000/1_001 -> 30 fps) remains unchanged.
        let ntsc = FrameRate::new(30_000, 1_001).unwrap();
        let ntsc_modes = vec![ModeCandidate {
            index: 0,
            pixel_format: PixelFormat::Yuyv,
            width: 640,
            height: 480,
            fps_caps: FpsCapability::Discrete(vec![ntsc]),
        }];
        let sel_ntsc = select_best_mode(
            &ntsc_modes,
            &CameraConfig::new().resolution(640, 480).max_fps(),
            false,
        )
        .unwrap();
        assert_eq!(sel_ntsc.target_fps, 30);
    }
}
