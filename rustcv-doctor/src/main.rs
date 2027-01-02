//! `rustcv-doctor` — One-command hardware diagnostic CLI for RustCV cameras.
//!
//! Prints host platform metadata, OS camera permission status, active and compiled capture
//! backends, USB bus topology, native capture modes, hardware control availability, and
//! executes a configurable real-time capture jitter and frame-drop soak probe.

#![warn(missing_docs)]

use std::num::NonZeroU32;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use rustcv_camera::{
    Camera, CameraBackend, CameraConfig, CameraError, DeviceInfo, Mat, PermissionStatus,
    PlatformBackend,
};

/// Maximum allowed capture soak duration in seconds (1 hour).
const MAX_DURATION_SECS: u64 = 3600;

/// Capture backend selection (`--backend native|uvc|libcamera`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum BackendChoice {
    /// Native OS camera backend (`PlatformBackend`).
    #[default]
    Native,
    /// Pure-Rust userspace UVC 1.1/1.5 backend (`--features uvc`).
    Uvc,
    /// Experimental Linux `libcamera` HAL backend (`--features libcamera`).
    Libcamera,
}

impl BackendChoice {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "native" => Ok(Self::Native),
            "uvc" => Ok(Self::Uvc),
            "libcamera" => Ok(Self::Libcamera),
            other => Err(format!(
                "invalid --backend '{other}' (expected one of: native, uvc, libcamera)"
            )),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Uvc => "uvc",
            Self::Libcamera => "libcamera",
        }
    }

    const fn is_compiled_in(self) -> bool {
        match self {
            Self::Native => true,
            Self::Uvc => cfg!(all(feature = "uvc", not(target_arch = "wasm32"))),
            Self::Libcamera => cfg!(all(target_os = "linux", feature = "libcamera")),
        }
    }

    const fn compile_hint(self) -> Option<&'static str> {
        if self.is_compiled_in() {
            return None;
        }
        match self {
            Self::Native => None,
            Self::Uvc => Some(
                "UVC userspace backend is not enabled in this build. Rebuild with: \
                 cargo run -p rustcv-doctor --features uvc -- --backend uvc",
            ),
            Self::Libcamera => {
                if cfg!(target_os = "linux") {
                    Some(
                        "Linux libcamera backend is not enabled in this build. Rebuild with: \
                         cargo run -p rustcv-doctor --features libcamera -- --backend libcamera",
                    )
                } else {
                    Some(
                        "libcamera backend is only supported on Linux (rebuild on Linux with \
                         --features libcamera).",
                    )
                }
            }
        }
    }
}

/// Return the list of capture backend names compiled into this binary.
fn compiled_backends() -> Vec<&'static str> {
    let mut list = vec!["native"];
    if BackendChoice::Uvc.is_compiled_in() {
        list.push("uvc");
    }
    if BackendChoice::Libcamera.is_compiled_in() {
        list.push("libcamera");
    }
    list
}

/// Parsed command-line options for `rustcv-doctor`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CliArgs {
    /// Capture backend to probe.
    backend: BackendChoice,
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
            backend: BackendChoice::Native,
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
            "--backend" => {
                let val = it.next().ok_or_else(|| {
                    "--backend requires one of: native, uvc, libcamera".to_string()
                })?;
                args.backend = BackendChoice::parse(val.as_ref())?;
            }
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
           --backend <NAME>      Capture backend: native|uvc|libcamera (default: native)\n\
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

fn native_backend_name() -> &'static str {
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
    #[cfg(target_os = "android")]
    {
        "Android Camera2 NDK (libcamera2ndk + libmediandk)"
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "windows",
        target_os = "android"
    )))]
    {
        "Unsupported OS"
    }
}

fn active_backend_description(choice: BackendChoice) -> &'static str {
    match choice {
        BackendChoice::Native => native_backend_name(),
        BackendChoice::Uvc => "Userspace UVC 1.1/1.5 (nusb)",
        BackendChoice::Libcamera => "Linux libcamera HAL (experimental)",
    }
}

fn list_devices_for_backend(choice: BackendChoice) -> Result<Vec<DeviceInfo>, String> {
    if let Some(hint) = choice.compile_hint() {
        return Err(hint.to_string());
    }
    match choice {
        BackendChoice::Native => Camera::list_devices().map_err(|e| e.to_string()),
        BackendChoice::Uvc => {
            #[cfg(all(feature = "uvc", not(target_arch = "wasm32")))]
            {
                rustcv_camera::UvcBackend::list_devices().map_err(|e| e.to_string())
            }
            #[cfg(not(all(feature = "uvc", not(target_arch = "wasm32"))))]
            {
                unreachable!("guarded by compile_hint")
            }
        }
        BackendChoice::Libcamera => {
            #[cfg(all(target_os = "linux", feature = "libcamera"))]
            {
                rustcv_camera::LibcameraBackend::list_devices().map_err(|e| e.to_string())
            }
            #[cfg(not(all(target_os = "linux", feature = "libcamera")))]
            {
                unreachable!("guarded by compile_hint")
            }
        }
    }
}

fn open_camera_for_backend(
    choice: BackendChoice,
    target_id: &str,
    cfg: CameraConfig,
) -> Result<Camera<Box<dyn CameraBackend>>, String> {
    if let Some(hint) = choice.compile_hint() {
        return Err(hint.to_string());
    }
    let backend: Box<dyn CameraBackend> = match choice {
        BackendChoice::Native => Box::new(PlatformBackend::new()),
        BackendChoice::Uvc => {
            #[cfg(all(feature = "uvc", not(target_arch = "wasm32")))]
            {
                Box::new(rustcv_camera::UvcBackend::new())
            }
            #[cfg(not(all(feature = "uvc", not(target_arch = "wasm32"))))]
            {
                unreachable!("guarded by compile_hint")
            }
        }
        BackendChoice::Libcamera => {
            #[cfg(all(target_os = "linux", feature = "libcamera"))]
            {
                Box::new(rustcv_camera::LibcameraBackend::new())
            }
            #[cfg(not(all(target_os = "linux", feature = "libcamera")))]
            {
                unreachable!("guarded by compile_hint")
            }
        }
    };
    Camera::from_backend(backend, target_id, cfg).map_err(|e| e.to_string())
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

    let compiled = compiled_backends();
    println!("============================================================");
    println!("  RustCV Doctor v{}", env!("CARGO_PKG_VERSION"));
    println!("============================================================");
    println!(
        "OS / Arch:         {} / {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!(
        "Active Backend:    {} — {}",
        args.backend.as_str(),
        active_backend_description(args.backend)
    );
    println!("Compiled Backends: {}", compiled.join(", "));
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

    if let Some(hint) = args.backend.compile_hint() {
        eprintln!("error: {hint}");
        return ExitCode::FAILURE;
    }

    let devices = match list_devices_for_backend(args.backend) {
        Ok(list) => list,
        Err(e) => {
            eprintln!("Device enumeration failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    if devices.is_empty() {
        println!("Detected Cameras:  0");
        if args.device.is_none() {
            if args.backend == BackendChoice::Native && perm == PermissionStatus::Denied {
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
        "--- Live Capture Probe ({}s, backend={}) on '{}' ---",
        args.duration_secs,
        args.backend.as_str(),
        target_id
    );

    let mut cam = match open_camera_for_backend(args.backend, &target_id, cfg) {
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
            "--backend",
            "uvc",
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
        assert_eq!(parsed.backend, BackendChoice::Uvc);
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

    #[test]
    fn backend_flag_parses_valid_values_and_rejects_invalid() {
        assert_eq!(
            parse_args(["rustcv-doctor"]).unwrap().backend,
            BackendChoice::Native
        );
        assert_eq!(
            parse_args(["rustcv-doctor", "--backend", "native"])
                .unwrap()
                .backend,
            BackendChoice::Native
        );
        assert_eq!(
            parse_args(["rustcv-doctor", "--backend", "uvc"])
                .unwrap()
                .backend,
            BackendChoice::Uvc
        );
        assert_eq!(
            parse_args(["rustcv-doctor", "--backend", "UVC"])
                .unwrap()
                .backend,
            BackendChoice::Uvc
        );
        assert_eq!(
            parse_args(["rustcv-doctor", "--backend", "libcamera"])
                .unwrap()
                .backend,
            BackendChoice::Libcamera
        );

        assert!(parse_args(["rustcv-doctor", "--backend"]).is_err());
        assert!(parse_args(["rustcv-doctor", "--backend", "gstreamer"]).is_err());
    }

    #[test]
    fn backend_capability_reporting_and_compile_hints_match_features() {
        let compiled = compiled_backends();
        assert!(compiled.contains(&"native"));
        assert!(BackendChoice::Native.is_compiled_in());
        assert!(BackendChoice::Native.compile_hint().is_none());

        if cfg!(all(feature = "uvc", not(target_arch = "wasm32"))) {
            assert!(compiled.contains(&"uvc"));
            assert!(BackendChoice::Uvc.is_compiled_in());
            assert!(BackendChoice::Uvc.compile_hint().is_none());
        } else {
            assert!(!compiled.contains(&"uvc"));
            assert!(!BackendChoice::Uvc.is_compiled_in());
            let hint = BackendChoice::Uvc
                .compile_hint()
                .expect("uvc compile hint when disabled");
            assert!(hint.contains("--features uvc"), "unexpected hint: {hint}");
        }

        if cfg!(all(target_os = "linux", feature = "libcamera")) {
            assert!(compiled.contains(&"libcamera"));
            assert!(BackendChoice::Libcamera.is_compiled_in());
            assert!(BackendChoice::Libcamera.compile_hint().is_none());
        } else {
            assert!(!compiled.contains(&"libcamera"));
            assert!(!BackendChoice::Libcamera.is_compiled_in());
            let hint = BackendChoice::Libcamera
                .compile_hint()
                .expect("libcamera compile hint when disabled");
            assert!(
                hint.contains("--features libcamera"),
                "unexpected hint: {hint}"
            );
        }
    }
}
