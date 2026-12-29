//! `rustcv-doctor` — One-command hardware diagnostic CLI for RustCV cameras.
//!
//! Prints host platform metadata, OS camera permission status, USB bus topology, native
//! capture modes, hardware control availability, and executes a configurable real-time
//! capture jitter and frame-drop soak probe.

#![warn(missing_docs)]

use std::num::NonZeroU32;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use rustcv_camera::{Camera, CameraConfig, CameraError, Mat, PermissionStatus};

/// Maximum allowed capture soak duration in seconds (1 hour).
const MAX_DURATION_SECS: u64 = 3600;

/// Parsed command-line options for `rustcv-doctor`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CliArgs {
    /// Device index or stable platform ID (`None` = auto-pick first discovered camera).
    device: Option<String>,
    /// Requested capture width.
    width: u32,
    /// Requested capture height.
    height: u32,
    /// Explicit target FPS (ignored when `max_fps` is set).
    fps: u32,
    /// Request maximum hardware FPS via `CameraConfig::max_fps()`.
    max_fps: bool,
    /// Live capture probe duration in seconds.
    duration_secs: u64,
    /// Skip opening a live capture stream (discovery & permission report only).
    no_capture: bool,
    /// Print usage help and exit cleanly.
    show_help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            device: None,
            width: 640,
            height: 480,
            fps: 30,
            max_fps: false,
            duration_secs: 3,
            no_capture: false,
            show_help: false,
        }
    }
}

fn parse_args<I, S>(iter: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut args = CliArgs::default();
    let mut it = iter.into_iter().skip(1);

    while let Some(arg) = it.next() {
        match arg.as_ref() {
            "-h" | "--help" => {
                args.show_help = true;
                return Ok(args);
            }
            "--no-capture" => args.no_capture = true,
            "--max-fps" => args.max_fps = true,
            "--device" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--device requires a value".to_string())?;
                args.device = Some(val.as_ref().to_owned());
            }
            "--width" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--width requires a positive integer".to_string())?;
                args.width = val
                    .as_ref()
                    .parse::<NonZeroU32>()
                    .map(NonZeroU32::get)
                    .map_err(|_| format!("invalid --width (must be > 0): {}", val.as_ref()))?;
            }
            "--height" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--height requires a positive integer".to_string())?;
                args.height = val
                    .as_ref()
                    .parse::<NonZeroU32>()
                    .map(NonZeroU32::get)
                    .map_err(|_| format!("invalid --height (must be > 0): {}", val.as_ref()))?;
            }
            "--fps" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--fps requires a positive integer".to_string())?;
                args.fps = val
                    .as_ref()
                    .parse::<NonZeroU32>()
                    .map(NonZeroU32::get)
                    .map_err(|_| format!("invalid --fps (must be > 0): {}", val.as_ref()))?;
            }
            "--duration" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--duration requires a non-negative integer".to_string())?;
                let secs: u64 = val
                    .as_ref()
                    .parse()
                    .map_err(|_| format!("invalid --duration: {}", val.as_ref()))?;
                if secs > MAX_DURATION_SECS {
                    return Err(format!(
                        "--duration exceeds maximum of {MAX_DURATION_SECS} seconds"
                    ));
                }
                args.duration_secs = secs;
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }
    Ok(args)
}

fn print_help() {
    println!(
        "rustcv-doctor {}\n\
         One-command hardware diagnostic and capture jitter/drop profiler for RustCV.\n\n\
         USAGE:\n\
           rustcv-doctor [OPTIONS]\n\n\
         OPTIONS:\n\
           --device <ID|INDEX>   Camera index or stable platform ID (default: first device)\n\
           --width <PX>          Requested width in pixels (default: 640)\n\
           --height <PX>         Requested height in pixels (default: 480)\n\
           --fps <FPS>           Requested target FPS (default: 30)\n\
           --max-fps             Negotiate highest hardware FPS at requested resolution\n\
           --duration <SECS>     Live capture probe duration in seconds (default: 3)\n\
           --no-capture          Only inspect platform, permissions, and device modes\n\
           -h, --help            Show this help message",
        env!("CARGO_PKG_VERSION")
    );
}

/// Summary statistics over inter-frame intervals in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct JitterSummary {
    min_ms: f64,
    avg_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
}

fn compute_jitter(samples_ms: &[f64]) -> Option<JitterSummary> {
    if samples_ms.is_empty() {
        return None;
    }
    let mut sorted = samples_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let sum: f64 = sorted.iter().sum();
    let p95_idx = (n * 95).div_ceil(100).saturating_sub(1).min(n - 1);
    let p99_idx = (n * 99).div_ceil(100).saturating_sub(1).min(n - 1);

    Some(JitterSummary {
        min_ms: sorted[0],
        avg_ms: sum / (n as f64),
        p95_ms: sorted[p95_idx],
        p99_ms: sorted[p99_idx],
        max_ms: sorted[n - 1],
    })
}

fn backend_name() -> &'static str {
    #[cfg(target_os = "linux")]
    {
        "Linux V4L2 (direct ioctl + mmap)"
    }
    #[cfg(target_os = "macos")]
    {
        "macOS AVFoundation (ObjC bridge + vImage)"
    }
    #[cfg(target_os = "windows")]
    {
        "Windows Media Foundation (MSMF)"
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        "Unsupported OS"
    }
}

fn main() -> ExitCode {
    let args = match parse_args(std::env::args()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\nRun `rustcv-doctor --help` for usage.");
            return ExitCode::FAILURE;
        }
    };

    if args.show_help {
        print_help();
        return ExitCode::SUCCESS;
    }

    println!("============================================================");
    println!("  RustCV Doctor v{}", env!("CARGO_PKG_VERSION"));
    println!("============================================================");
    println!(
        "OS / Arch:         {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("Capture Backend:   {}", backend_name());
    println!("SIMD Backend:      {}", rustcv_camera::simd_backend());
    println!(
        "MJPEG Decoder:     {}",
        if cfg!(feature = "turbojpeg") {
            "libjpeg-turbo"
        } else {
            "zune-jpeg (pure Rust, single-threaded JPEG decompression, automatic SIMD dispatch)"
        }
    );
    let perm = Camera::permission_status();
    println!("Permission Status: {perm:?}");
    println!();

    let devices = match Camera::list_devices() {
        Ok(list) => list,
        Err(e) => {
            eprintln!("Device enumeration failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    if devices.is_empty() {
        println!("Detected Cameras:  0");
        if args.device.is_none() {
            if perm == PermissionStatus::Denied {
                eprintln!(
                    "Camera permission is denied. Grant OS camera access (or add user to 'video' group on Linux)."
                );
                return ExitCode::FAILURE;
            }
            println!("No capture-capable cameras detected.");
            return ExitCode::SUCCESS;
        }
        println!("No cameras listed during discovery; probing explicit --device target anyway.");
    } else {
        println!("Detected Cameras:  {}", devices.len());
        for dev in &devices {
            println!("  [{}] {}", dev.index, dev.name);
            println!("      ID:       {}", dev.id);
            if let Some(ref bus) = dev.bus_info {
                println!("      Bus Info: {bus}");
            }
            println!("      Modes:    {} advertised", dev.supported_modes.len());
            for mode in dev.supported_modes.iter().take(8) {
                println!(
                    "        - {:>4}x{:<4} {:>4} ({}..={} fps)",
                    mode.width, mode.height, mode.pixel_format, mode.min_fps, mode.max_fps
                );
            }
            if dev.supported_modes.len() > 8 {
                println!("        ... ({} more)", dev.supported_modes.len() - 8);
            }
        }
    }
    println!();

    if args.no_capture || args.duration_secs == 0 {
        println!("Capture probe skipped (--no-capture or --duration 0).");
        return ExitCode::SUCCESS;
    }

    let target_id = args.device.clone().unwrap_or_else(|| devices[0].id.clone());

    let mut cfg = CameraConfig::new()
        .resolution(args.width, args.height)
        .timeout(Duration::from_secs(2));
    if args.max_fps {
        cfg = cfg.max_fps();
    } else {
        cfg = cfg.fps(args.fps);
    }

    println!(
        "--- Live Capture Probe ({}s) on '{}' ---",
        args.duration_secs, target_id
    );

    let mut cam = match Camera::open_by_id(&target_id, cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Failed to open camera '{target_id}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let resolved = cam.config().clone();
    println!(
        "Negotiated Mode:   {}x{} @ {} fps ({})",
        resolved.width, resolved.height, resolved.fps, resolved.pixel_format
    );

    if let Some(ctrl) = cam.controls() {
        println!("Controls Probe:");
        println!("  auto_exposure:   {:?}", ctrl.auto_exposure());
        println!("  exposure_us:     {:?}", ctrl.exposure_us());
        println!("  gain:            {:?}", ctrl.gain());
    } else {
        println!("Controls Probe:    not exposed by backend");
    }

    let mut mat = Mat::new();
    let probe_dur = Duration::from_secs(args.duration_secs);
    let start = Instant::now();
    let mut prev_frame_at: Option<Instant> = None;
    let init_cap = args.duration_secs.saturating_mul(60).min(65_536) as usize;
    let mut intervals_ms = Vec::with_capacity(init_cap);
    let mut timeouts: u64 = 0;
    let mut fatal_error = false;

    while start.elapsed() < probe_dur {
        match cam.read_decoded(&mut mat) {
            Ok(true) => {
                let now = Instant::now();
                if let Some(prev) = prev_frame_at {
                    intervals_ms.push(now.duration_since(prev).as_secs_f64() * 1000.0);
                }
                prev_frame_at = Some(now);
            }
            Ok(false) => break,
            Err(CameraError::Timeout) => {
                timeouts = timeouts.saturating_add(1);
                eprintln!("Transient frame timeout during probe (total timeouts={timeouts})");
            }
            Err(CameraError::DecodeError(msg)) => {
                eprintln!("Transient decode error during probe: {msg}");
            }
            Err(e) => {
                eprintln!("Fatal capture error during probe: {e}");
                fatal_error = true;
                break;
            }
        }
    }

    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    let stats = cam.stats();
    let eff_fps = (stats.frames_delivered as f64) / elapsed;
    println!();
    println!("Results:");
    println!("  Elapsed:         {elapsed:.2} s");
    println!("  Frames Delivered:{}", stats.frames_delivered);
    println!("  Frames Dropped:  {}", stats.frames_dropped);
    println!("  Decode Errors:   {}", stats.decode_errors);
    println!("  Timeouts:        {timeouts}");
    println!("  Effective FPS:   {eff_fps:.2}");
    if let Some(j) = compute_jitter(&intervals_ms) {
        println!(
            "  Frame Interval:  min={:.2}ms  avg={:.2}ms  p95={:.2}ms  p99={:.2}ms  max={:.2}ms",
            j.min_ms, j.avg_ms, j.p95_ms, j.p99_ms, j.max_ms
        );
    }

    if fatal_error || stats.frames_delivered == 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parser_handles_defaults_and_flags() {
        let def = parse_args(["rustcv-doctor"]).unwrap();
        assert_eq!(def, CliArgs::default());

        let parsed = parse_args([
            "rustcv-doctor",
            "--device",
            "/dev/video2",
            "--width",
            "1280",
            "--height",
            "720",
            "--max-fps",
            "--duration",
            "5",
            "--no-capture",
        ])
        .unwrap();
        assert_eq!(parsed.device.as_deref(), Some("/dev/video2"));
        assert_eq!((parsed.width, parsed.height), (1280, 720));
        assert!(parsed.max_fps);
        assert_eq!(parsed.duration_secs, 5);
        assert!(parsed.no_capture);

        assert!(parse_args(["rustcv-doctor", "--unknown"]).is_err());
    }

    #[test]
    fn jitter_summary_computes_percentiles_accurately() {
        assert!(compute_jitter(&[]).is_none());
        let samples: Vec<f64> = (1..=100).map(f64::from).collect();
        let j = compute_jitter(&samples).unwrap();
        assert_eq!(j.min_ms, 1.0);
        assert_eq!(j.max_ms, 100.0);
        assert!((j.avg_ms - 50.5).abs() < 1e-6);
        assert_eq!(j.p95_ms, 95.0);
        assert_eq!(j.p99_ms, 99.0);
    }
}
