//! Interactive live webcam preview with backend/device selection, FPS overlay,
//! and dynamic resolution hot-reload.
//!
//! Run with:
//! ```bash
//! # Default native backend (V4L2 on Linux, AVFoundation on macOS, MSMF on Windows)
//! cargo run --release -p rustcv --example camera_demo
//!
//! # Select a specific native device index or ID (e.g. V4L2 Orbbec RGB on /dev/video10)
//! cargo run --release -p rustcv --example camera_demo -- --backend native --device 10
//!
//! # Userspace pure-Rust UVC backend (bypasses kernel V4L2; bulk UVC cameras)
//! cargo run --release -p rustcv --features uvc --example camera_demo -- --backend uvc --device 1
//!
//! # Experimental Linux libcamera backend (requires libcamera-dev)
//! cargo run --release -p rustcv --features libcamera --example camera_demo -- --backend libcamera --device 0
//! ```

use rustcv::{
    highgui,    // Cross-platform GUI window display
    imgproc,    // 2D drawing and text overlay primitives
    prelude::*, // Imports VideoCapture, Mat, Result, RustCvError, etc.
    CameraConfig,
};
use std::time::{Duration, Instant};

/// Bounded per-frame capture timeout so a stalled camera never freezes the GUI window.
const CAPTURE_TIMEOUT: Duration = Duration::from_secs(3);

/// Minimum interval between resolution hot-reloads to prevent spacebar key-repeat storms.
const RELOAD_COOLDOWN: Duration = Duration::from_millis(500);

fn reload_cooldown_elapsed(last_reload: Option<Instant>, now: Instant) -> bool {
    last_reload.is_none_or(|prev| now.duration_since(prev) >= RELOAD_COOLDOWN)
}

/// Capture backend selectable from `--backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendChoice {
    Native,
    Uvc,
    Libcamera,
}

impl BackendChoice {
    fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw {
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
}

/// Parsed command-line options for `camera_demo`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DemoArgs {
    backend: BackendChoice,
    device: String,
    width: u32,
    height: u32,
    show_help: bool,
}

impl Default for DemoArgs {
    fn default() -> Self {
        Self {
            backend: BackendChoice::Native,
            device: "0".to_string(),
            width: 640,
            height: 480,
            show_help: false,
        }
    }
}

fn parse_positive_u32(flag: &str, raw: &str) -> std::result::Result<u32, String> {
    let value = raw
        .parse::<u32>()
        .map_err(|_| format!("invalid value '{raw}' for {flag} (expected positive integer)"))?;
    if value == 0 {
        return Err(format!("{flag} must be greater than 0"));
    }
    Ok(value)
}

fn parse_args<I, S>(args: I) -> std::result::Result<DemoArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut parsed = DemoArgs::default();
    let mut iter = args.into_iter();
    // Skip argv[0].
    let _ = iter.next();

    while let Some(arg) = iter.next() {
        let token = arg.as_ref();
        match token {
            "-h" | "--help" => {
                parsed.show_help = true;
                return Ok(parsed);
            }
            "--backend" => {
                let value = iter.next().ok_or_else(|| {
                    "--backend requires one of: native, uvc, libcamera".to_string()
                })?;
                parsed.backend = BackendChoice::parse(value.as_ref())?;
            }
            "--device" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "--device requires a camera index or ID".to_string())?;
                if value.as_ref().is_empty() {
                    return Err("--device value cannot be empty".to_string());
                }
                parsed.device = value.as_ref().to_string();
            }
            "--width" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "--width requires a positive integer".to_string())?;
                parsed.width = parse_positive_u32("--width", value.as_ref())?;
            }
            "--height" => {
                let value = iter
                    .next()
                    .ok_or_else(|| "--height requires a positive integer".to_string())?;
                parsed.height = parse_positive_u32("--height", value.as_ref())?;
            }
            other => {
                return Err(format!(
                    "unexpected argument '{other}' (run with --help for usage)"
                ));
            }
        }
    }

    Ok(parsed)
}

fn print_usage() {
    println!(
        "Usage: camera_demo [OPTIONS]\n\
         \n\
         Options:\n\
           --backend <NAME>      Capture backend: native|uvc|libcamera (default: native)\n\
           --device <INDEX|ID>   Device index or platform ID (default: 0)\n\
           --width <PX>          Requested frame width in pixels (default: 640)\n\
           --height <PX>         Requested frame height in pixels (default: 480)\n\
           -h, --help            Print this help message\n\
         \n\
         Keys:\n\
           SPACE                 Toggle between 640x480 and 1280x720\n\
           ESC / q               Exit"
    );
}

fn open_capture(args: &DemoArgs) -> Result<VideoCapture> {
    let config = CameraConfig::new()
        .resolution(args.width, args.height)
        .max_fps()
        .timeout(CAPTURE_TIMEOUT);

    match args.backend {
        BackendChoice::Native => {
            if let Ok(index) = args.device.parse::<u32>() {
                VideoCapture::with_config(index, config)
            } else {
                VideoCapture::open_by_id(&args.device, config)
            }
        }
        BackendChoice::Uvc => {
            #[cfg(feature = "uvc")]
            {
                VideoCapture::from_backend(rustcv::UvcBackend::new(), &args.device, config)
            }
            #[cfg(not(feature = "uvc"))]
            {
                let _ = config;
                Err(RustCvError::UnsupportedFormat(format!(
                    "UVC backend is not enabled in this build. Rebuild with: \
                     cargo run --release -p rustcv --features uvc --example camera_demo -- \
                     --backend uvc --device {}",
                    args.device
                )))
            }
        }
        BackendChoice::Libcamera => {
            #[cfg(all(target_os = "linux", feature = "libcamera"))]
            {
                VideoCapture::from_backend(rustcv::LibcameraBackend::new(), &args.device, config)
            }
            #[cfg(not(all(target_os = "linux", feature = "libcamera")))]
            {
                let _ = config;
                #[cfg(target_os = "linux")]
                {
                    Err(RustCvError::UnsupportedFormat(format!(
                        "Linux libcamera backend is not enabled in this build. Rebuild with: \
                         cargo run --release -p rustcv --features libcamera --example camera_demo -- \
                         --backend libcamera --device {}",
                        args.device
                    )))
                }
                #[cfg(not(target_os = "linux"))]
                {
                    Err(RustCvError::UnsupportedFormat(
                        "libcamera backend is only supported on Linux (rebuild on Linux with \
                         --features libcamera)."
                            .to_string(),
                    ))
                }
            }
        }
    }
}

fn overlay_rect(cols: i32, rows: i32) -> imgproc::Rect {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let w = (cols / 2).clamp(1, 240).min(cols);
    let h = (rows / 2).clamp(1, 240).min(rows);
    let x = (cols - w) / 2;
    let y = (rows - h) / 2;
    imgproc::Rect::new(x, y, w, h)
}

fn main() -> Result<()> {
    let args = match parse_args(std::env::args()) {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("error: {msg}");
            std::process::exit(2);
        }
    };
    if args.show_help {
        print_usage();
        return Ok(());
    }

    println!(
        "Opening camera '{}' via backend '{}' ({}x{} @ max FPS)...",
        args.device,
        args.backend.as_str(),
        args.width,
        args.height
    );
    let mut cap = open_capture(&args)?;
    println!("Camera opened: {}x{}", cap.get_width(), cap.get_height());

    let window_title = format!(
        "RustCV Camera [{} / {}]",
        args.backend.as_str(),
        args.device
    );

    // Pre-allocate an empty Mat (internal buffer is reused after the first frame).
    let mut frame = Mat::empty();
    let mut high_res_mode = cap.get_width() >= 1280;
    let mut last_reload: Option<Instant> = None;

    // Rolling FPS tracker.
    let mut last_time = Instant::now();
    let mut frame_count = 0;
    let mut fps = 0.0;

    println!("Start capturing... Press SPACE to toggle 480p/720p, ESC or Q to exit.");

    while cap.read(&mut frame)? {
        if frame.is_empty() {
            continue;
        }

        // --- Image processing (in-place) ---
        let rect = overlay_rect(frame.cols, frame.rows);
        imgproc::rectangle(
            &mut frame,
            rect,
            imgproc::Scalar::new(0, 255, 0), // Green (BGR)
            2,
        );

        // Update FPS every 10 frames.
        frame_count += 1;
        if frame_count % 10 == 0 {
            let now = Instant::now();
            let duration = now.duration_since(last_time).as_secs_f64();
            if duration > 0.0 {
                fps = 10.0 / duration;
            }
            last_time = now;
            frame_count = 0;
        }

        // Draw FPS HUD text (red).
        let fps_text = format!(
            "FPS: {:.1}  Res: {}x{}  [{}]",
            fps,
            frame.cols,
            frame.rows,
            args.backend.as_str()
        );
        imgproc::put_text(
            &mut frame,
            &fps_text,
            imgproc::Point::new(10, 30),
            1.0,                             // Font scale
            imgproc::Scalar::new(0, 0, 255), // Red
        );

        // --- Display (cross-platform GUI) ---
        highgui::imshow(&window_title, &frame)?;
        if !highgui::is_window_open(&window_title)? {
            println!("Window closed. Exiting...");
            break;
        }

        // --- Keyboard controls ---
        let key = highgui::wait_key(1)?;
        if key == 27 || key == 113 {
            // ESC or 'q'
            println!("Exiting...");
            break;
        }

        // Hot-reload demo (press SPACE to toggle between 640x480 and 1280x720).
        if key == 32 {
            if !reload_cooldown_elapsed(last_reload, Instant::now()) {
                continue;
            }
            let (w, h) = if high_res_mode {
                (640, 480)
            } else {
                (1280, 720)
            };

            println!("Hot reloading resolution to {}x{}...", w, h);
            if let Err(e) = cap.set_resolution(w, h) {
                println!("Failed to reload: {}", e);
            } else {
                println!("Reloaded to {}x{}!", cap.get_width(), cap.get_height());
            }
            high_res_mode = cap.get_width() >= 1280;
            last_reload = Some(Instant::now());
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_defaults_match_legacy_behavior() {
        let args = parse_args(["camera_demo"]).expect("defaults parse");
        assert_eq!(args.backend, BackendChoice::Native);
        assert_eq!(args.device, "0");
        assert_eq!((args.width, args.height), (640, 480));
        assert!(!args.show_help);
    }

    #[test]
    fn parse_args_accepts_backends_device_ids_and_dimensions() {
        let native = parse_args([
            "camera_demo",
            "--backend",
            "native",
            "--device",
            "/dev/video10",
            "--width",
            "1280",
            "--height",
            "720",
        ])
        .expect("native args parse");
        assert_eq!(native.backend, BackendChoice::Native);
        assert_eq!(native.device, "/dev/video10");
        assert_eq!((native.width, native.height), (1280, 720));

        let uvc = parse_args(["camera_demo", "--backend", "uvc", "--device", "1"])
            .expect("uvc args parse");
        assert_eq!(uvc.backend, BackendChoice::Uvc);
        assert_eq!(uvc.device, "1");

        let libcam = parse_args(["camera_demo", "--backend", "libcamera", "--device", "0"])
            .expect("libcamera args parse");
        assert_eq!(libcam.backend, BackendChoice::Libcamera);
        assert_eq!(libcam.device, "0");

        let help = parse_args(["camera_demo", "--help"]).expect("help parses");
        assert!(help.show_help);
    }

    #[test]
    fn parse_args_rejects_invalid_values_and_missing_arguments() {
        assert!(parse_args(["camera_demo", "--backend", "bogus"]).is_err());
        assert!(parse_args(["camera_demo", "--backend"]).is_err());
        assert!(parse_args(["camera_demo", "--device"]).is_err());
        assert!(parse_args(["camera_demo", "--device", ""]).is_err());
        assert!(parse_args(["camera_demo", "--width", "0"]).is_err());
        assert!(parse_args(["camera_demo", "--height", "abc"]).is_err());
        assert!(parse_args(["camera_demo", "--unknown"]).is_err());
    }

    #[test]
    fn overlay_rect_stays_within_frame_bounds() {
        assert_eq!(
            overlay_rect(640, 480),
            imgproc::Rect::new(200, 120, 240, 240)
        );
        assert_eq!(overlay_rect(320, 240), imgproc::Rect::new(80, 60, 160, 120));
        assert_eq!(
            overlay_rect(1280, 720),
            imgproc::Rect::new(520, 240, 240, 240)
        );
    }

    #[test]
    fn reload_cooldown_blocks_rapid_repeats() {
        let t0 = Instant::now();
        assert!(reload_cooldown_elapsed(None, t0));
        assert!(!reload_cooldown_elapsed(Some(t0), t0));
        assert!(!reload_cooldown_elapsed(
            Some(t0),
            t0 + Duration::from_millis(250)
        ));
        assert!(reload_cooldown_elapsed(Some(t0), t0 + RELOAD_COOLDOWN));
    }
}
