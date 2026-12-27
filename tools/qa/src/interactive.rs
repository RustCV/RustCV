//! Guided interactive & destructive hardware tests (preview, hot-reload, USB hot-unplug/replug,
//! multi-camera switching, and OS camera permission checks).
//!
//! All `highgui` (`minifb`) preview windows run inside short-lived child processes invoked via
//! `std::env::current_exe()`. When the user presses ESC / 'q' / closes the window, the child
//! process exits immediately so macOS AppKit, Linux X11/Wayland, and Windows Win32 reclaim the
//! native window instantaneously instead of freezing while the parent terminal blocks on `stdin`.

use crate::report::{CheckResult, CheckStatus};
use crate::runner::{prompt_line, prompt_verdict, prompt_yes_no};
use rustcv::prelude::*;
use rustcv::{highgui, imgproc, Camera, CameraConfig, DeviceInfo, VideoCapture};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ─────────────────────────────────────────────────────────────────────────────
// Parent-side orchestrators (spawn short-lived GUI child processes)
// ─────────────────────────────────────────────────────────────────────────────

/// Pick two distinct hardware-supported resolutions for hot-reload testing.
///
/// Prefers `640x480 <-> 1280x720` when both are advertised; otherwise selects two distinct
/// resolutions actually supported by the camera (preferring resolutions that fit comfortably
/// on desktop displays, e.g. `<= 1920` wide, before falling back to any two distinct modes).
fn pick_hotreload_pair(device: &DeviceInfo) -> ((u32, u32), (u32, u32)) {
    let mut dims: Vec<(u32, u32)> = Vec::new();
    for m in &device.supported_modes {
        if m.width > 0 && m.height > 0 && !dims.contains(&(m.width, m.height)) {
            dims.push((m.width, m.height));
        }
    }
    dims.sort_by_key(|&(w, h)| (u64::from(w) * u64::from(h), w, h));

    if dims.contains(&(640, 480)) && dims.contains(&(1280, 720)) {
        return ((640, 480), (1280, 720));
    }

    let desktop_dims: Vec<(u32, u32)> = dims
        .iter()
        .copied()
        .filter(|&(w, h)| w <= 1920 && h <= 1920)
        .collect();
    let pool = if desktop_dims.len() >= 2 {
        &desktop_dims
    } else {
        &dims
    };

    if pool.len() >= 2 {
        (pool[0], pool[pool.len() - 1])
    } else if pool.len() == 1 {
        (pool[0], pool[0])
    } else {
        ((640, 480), (1280, 720))
    }
}

/// Interactive live preview, dynamic resolution hot-reload, and window close verification.
pub fn run_preview_hotreload_test(device: &DeviceInfo) -> CheckResult {
    let stage = "Stage 3: Interactive Hardware";
    let ((w1, h1), (w2, h2)) = pick_hotreload_pair(device);
    let name = format!("Live preview & {w1}x{h1}<->{w2}x{h2} hot-reload ({})", device.name);
    println!("\n============================================================");
    println!("[INTERACTIVE] {name}");
    println!("Target camera: [{}] {} (id={})", device.index, device.name, device.id);
    println!("Instructions:");
    println!("  1. Verify colors, orientation, and absence of stride artifacts.");
    if (w1, h1) == (w2, h2) {
        println!("  2. Note: this camera only advertises a single resolution ({w1}x{h1}).");
    } else {
        println!("  2. Press SPACE at least 3 times to toggle {w1}x{h1} <-> {w2}x{h2}.");
    }
    println!("  3. Press ESC, 'q', or click the window close button (X) to finish.");
    println!("============================================================");
    let _ = prompt_line("Press Enter to open the preview window (or Ctrl+C to abort)... ");

    let start = Instant::now();
    let result_path = temp_result_path("preview");
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(err) => {
            return CheckResult {
                stage: stage.to_string(),
                name,
                command: "VideoCapture::open_by_id + highgui".to_string(),
                status: CheckStatus::Fail,
                duration_secs: 0.0,
                summary: format!("Failed to locate current executable: {err}"),
                log_excerpt: String::new(),
            };
        }
    };

    let res_spec = format!("{w1}x{h1},{w2}x{h2}");
    let child_status = Command::new(&exe)
        .args([
            "--internal-preview",
            &device.id,
            &res_spec,
            "--result-file",
            &result_path.to_string_lossy(),
        ])
        .status();

    let elapsed = start.elapsed().as_secs_f64();
    let kv = read_kv_file(&result_path);
    let _ = fs::remove_file(&result_path);

    let crashed = match child_status {
        Ok(st) if st.success() => None,
        Ok(st) => Some(format!("GUI subprocess exited with status {st}")),
        Err(err) => Some(format!("Failed to launch GUI subprocess: {err}")),
    };

    if let Some(ref crash_msg) = crashed {
        println!("  [ERROR] {crash_msg}");
    }

    let total_frames = kv.get("frames").cloned().unwrap_or_else(|| "0".to_string());
    let current_fps = kv.get("fps").cloned().unwrap_or_else(|| "0.0".to_string());
    let reload_ok = kv.get("reloads_ok").cloned().unwrap_or_else(|| "0".to_string());
    let reload_fail = kv.get("reloads_fail").cloned().unwrap_or_else(|| "0".to_string());
    let runtime_err = kv.get("error").cloned().unwrap_or_default();

    println!(
        "  Captured {total_frames} frames (~{current_fps} fps), hot-reloads ok={reload_ok}, fail={reload_fail}"
    );
    if !runtime_err.is_empty() {
        println!("  Runtime warning/error: {runtime_err}");
    }

    let (status, note) = prompt_verdict("Live preview & 480p<->720p hot-reload");
    let mut summary = format!(
        "{total_frames} frames, ~{current_fps} fps, hot-reloads ok={reload_ok}/fail={reload_fail}"
    );
    if let Some(ref crash_msg) = crashed {
        summary.push_str(&format!(" ({crash_msg})"));
    }
    if !note.is_empty() {
        summary.push_str(&format!(" — {note}"));
    }

    let log = format!(
        "device: {} (id={})\nframes: {total_frames}\nfps: {current_fps}\nreloads_ok: {reload_ok}\nreloads_fail: {reload_fail}\nsubprocess_error: {:?}\nruntime_error: {runtime_err}\noperator_note: {note}",
        device.name, device.id, crashed
    );

    CheckResult {
        stage: stage.to_string(),
        name,
        command: "VideoCapture::open_by_id + set_resolution + highgui".to_string(),
        status,
        duration_secs: elapsed,
        summary,
        log_excerpt: log,
    }
}

/// Interactive destructive test: unplug detachable USB camera while streaming (Phase 1 subprocess),
/// poll until replugged (parent process, zero GUI windows open), then reopen and resume live video
/// (Phase 2 subprocess).
pub fn run_usb_hotplug_recovery_test(usb_device: &DeviceInfo) -> CheckResult {
    let stage = "Stage 3: Interactive Hardware";
    let name = format!("USB hot-unplug & replug auto-recovery ({})", usb_device.name);

    println!("\n============================================================");
    println!("[DESTRUCTIVE INTERACTIVE] {name}");
    println!(
        "Target detachable USB camera: [{}] {} (id={}, bus={})",
        usb_device.index,
        usb_device.name,
        usb_device.id,
        usb_device.bus_info.as_deref().unwrap_or("n/a")
    );
    println!("Flow:");
    println!("  Phase 1: Live preview opens -> wait for prompt -> UNPLUG the USB camera.");
    println!("  Phase 2: Confirm clean disconnect -> PLUG the USB camera back in.");
    println!("           The harness auto-detects replug, reopens the camera, and resumes video.");
    println!("============================================================");
    if !prompt_yes_no("Ready to run USB hot-unplug & replug recovery test?", true) {
        return CheckResult {
            stage: stage.to_string(),
            name,
            command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
            status: CheckStatus::Skip,
            duration_secs: 0.0,
            summary: "Skipped by operator".to_string(),
            log_excerpt: String::new(),
        };
    }

    let total_start = Instant::now();
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(err) => {
            return CheckResult {
                stage: stage.to_string(),
                name,
                command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
                status: CheckStatus::Fail,
                duration_secs: 0.0,
                summary: format!("Failed to locate current executable: {err}"),
                log_excerpt: String::new(),
            };
        }
    };

    // ── Phase 1: Isolated GUI subprocess (Live -> Unplug -> Exit) ───────────
    let p1_path = temp_result_path("hotplug-p1");
    let p1_status = Command::new(&exe)
        .args([
            "--internal-hotplug-phase1",
            &usb_device.id,
            &usb_device.name,
            "--result-file",
            &p1_path.to_string_lossy(),
        ])
        .status();

    let p1_kv = read_kv_file(&p1_path);
    let _ = fs::remove_file(&p1_path);

    match p1_status {
        Ok(st) if st.success() => {}
        Ok(st) => {
            return CheckResult {
                stage: stage.to_string(),
                name,
                command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
                status: CheckStatus::Fail,
                duration_secs: total_start.elapsed().as_secs_f64(),
                summary: format!("Phase 1 subprocess crashed or exited abnormally ({st})"),
                log_excerpt: format!("phase1_exit: {st}\nphase1_kv: {p1_kv:?}"),
            };
        }
        Err(err) => {
            return CheckResult {
                stage: stage.to_string(),
                name,
                command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
                status: CheckStatus::Fail,
                duration_secs: total_start.elapsed().as_secs_f64(),
                summary: format!("Failed to launch Phase 1 subprocess: {err}"),
                log_excerpt: String::new(),
            };
        }
    }

    let p1_outcome = p1_kv.get("outcome").map(String::as_str).unwrap_or("error");
    if p1_outcome == "aborted" {
        return CheckResult {
            stage: stage.to_string(),
            name,
            command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
            status: CheckStatus::Skip,
            duration_secs: total_start.elapsed().as_secs_f64(),
            summary: "Aborted by operator before unplugging USB camera".to_string(),
            log_excerpt: String::new(),
        };
    }
    if p1_outcome != "disconnected" {
        let err = p1_kv.get("error").cloned().unwrap_or_else(|| "unknown error".to_string());
        return CheckResult {
            stage: stage.to_string(),
            name,
            command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
            status: CheckStatus::Fail,
            duration_secs: total_start.elapsed().as_secs_f64(),
            summary: format!("Phase 1 failed: {err}"),
            log_excerpt: format!("phase1_kv: {p1_kv:?}"),
        };
    }

    let pre_frames = p1_kv.get("pre_frames").cloned().unwrap_or_else(|| "0".to_string());
    let disconnect_detect_ms = p1_kv.get("disconnect_ms").cloned().unwrap_or_else(|| "0".to_string());
    let disconnect_reason = p1_kv
        .get("disconnect_reason")
        .cloned()
        .unwrap_or_else(|| "disconnected".to_string());

    println!(
        "  [Phase 1 OK] Clean disconnect detected in {disconnect_detect_ms} ms: {disconnect_reason}"
    );

    // Wait up to 5 seconds for the OS device tree to confirm the USB camera is no longer listed,
    // preventing a stale cache or slow USB teardown from falsely triggering a 0 ms replug.
    let disappear_start = Instant::now();
    let mut post_unplug_ids: Vec<String> = Vec::new();
    while disappear_start.elapsed() < Duration::from_secs(5) {
        let current = Camera::list_devices().unwrap_or_default();
        let still_present = current.iter().any(|d| d.id == usb_device.id);
        post_unplug_ids = current.into_iter().map(|d| d.id).collect();
        if !still_present {
            break;
        }
        thread::sleep(Duration::from_millis(250));
    }

    // ── Phase 2: Poll for Replug -> Isolated GUI Subprocess (Recovered) ─────
    println!(
        "\n  >>> ACTION REQUIRED: PLUG the USB camera '{}' BACK IN NOW! <<<",
        usb_device.name
    );
    println!("      (Auto-polling Camera::list_devices() for up to 60 seconds...)");

    let replug_wait_start = Instant::now();
    let replug_timeout = Duration::from_secs(60);
    let mut replugged_device: Option<DeviceInfo> = None;
    let mut next_progress_sec: u64 = 5;

    while replug_wait_start.elapsed() < replug_timeout {
        if let Ok(current_devices) = Camera::list_devices() {
            if let Some(found) = find_replugged_device(&current_devices, usb_device, &post_unplug_ids)
            {
                replugged_device = Some(found);
                break;
            }
        }
        let elapsed_secs = replug_wait_start.elapsed().as_secs();
        if elapsed_secs >= next_progress_sec {
            println!("      Waiting for USB camera replug... ({elapsed_secs}s / 60s)");
            next_progress_sec += 5;
        }
        thread::sleep(Duration::from_millis(300));
    }

    let Some(replugged) = replugged_device else {
        return CheckResult {
            stage: stage.to_string(),
            name,
            command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
            status: CheckStatus::Fail,
            duration_secs: total_start.elapsed().as_secs_f64(),
            summary: format!(
                "Phase 1 disconnect OK ({disconnect_detect_ms} ms), but USB camera did not reappear within 60s"
            ),
            log_excerpt: format!(
                "disconnect_ms: {disconnect_detect_ms}\ndisconnect_reason: {disconnect_reason}\nreplug: timed out after 60s"
            ),
        };
    };

    let replug_detect_ms = replug_wait_start.elapsed().as_millis();
    println!(
        "  [Phase 2] Camera re-detected in {replug_detect_ms} ms: [{}] {} (id={})",
        replugged.index, replugged.name, replugged.id
    );

    // Give the OS UVC driver a brief moment to finish endpoint initialization.
    thread::sleep(Duration::from_millis(500));

    let p2_path = temp_result_path("hotplug-p2");
    let p2_status = Command::new(&exe)
        .args([
            "--internal-hotplug-phase2",
            &replugged.id,
            "--result-file",
            &p2_path.to_string_lossy(),
        ])
        .status();

    let p2_kv = read_kv_file(&p2_path);
    let _ = fs::remove_file(&p2_path);

    let p2_crashed = match p2_status {
        Ok(st) if st.success() => None,
        Ok(st) => Some(format!("Phase 2 subprocess exited with status {st}")),
        Err(err) => Some(format!("Failed to launch Phase 2 subprocess: {err}")),
    };

    let recovered_frames = p2_kv.get("frames").cloned().unwrap_or_else(|| "0".to_string());
    let recovered_fps = p2_kv.get("fps").cloned().unwrap_or_else(|| "0.0".to_string());
    let recover_err = p2_kv.get("error").cloned().unwrap_or_default();

    if let Some(ref crash_msg) = p2_crashed {
        println!("  [ERROR] {crash_msg}");
    }
    if !recover_err.is_empty() {
        println!("  [Phase 2 warning/error] {recover_err}");
    }

    let (status, note) = prompt_verdict("USB hot-unplug & replug auto-recovery");

    let mut summary = format!(
        "Disconnect detected in {disconnect_detect_ms} ms; replug detected in {replug_detect_ms} ms; resumed {recovered_frames} frames ({recovered_fps} fps)"
    );
    if let Some(ref crash_msg) = p2_crashed {
        summary.push_str(&format!(" ({crash_msg})"));
    }
    if !note.is_empty() {
        summary.push_str(&format!(" — {note}"));
    }

    let log = format!(
        "usb_camera: {} (pre_id={}, post_id={})\npre_unplug_frames: {pre_frames}\ndisconnect_ms: {disconnect_detect_ms}\ndisconnect_reason: {disconnect_reason}\nreplug_detect_ms: {replug_detect_ms}\nrecovered_frames: {recovered_frames}\nrecovered_fps: {recovered_fps}\nphase2_subprocess_err: {:?}\nrecover_err: {recover_err}\noperator_note: {note}",
        usb_device.name, usb_device.id, replugged.id, p2_crashed
    );

    CheckResult {
        stage: stage.to_string(),
        name,
        command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
        status,
        duration_secs: total_start.elapsed().as_secs_f64(),
        summary,
        log_excerpt: log,
    }
}

/// Sequentially open every discovered camera by stable ID (e.g., built-in + external USB)
/// and verify clean capture without cross-device interference.
pub fn run_multi_camera_test(devices: &[DeviceInfo]) -> CheckResult {
    let stage = "Stage 3: Interactive Hardware";
    let name = "Multi-camera open_by_id switching (built-in + USB)".to_string();

    if devices.len() < 2 {
        return CheckResult {
            stage: stage.to_string(),
            name,
            command: "VideoCapture::open_by_id across all devices".to_string(),
            status: CheckStatus::Skip,
            duration_secs: 0.0,
            summary: format!("Only {} camera detected; requires >= 2 cameras", devices.len()),
            log_excerpt: String::new(),
        };
    }

    println!("\n[RUN] ({stage}) {name}");
    let start = Instant::now();
    let mut logs = Vec::new();
    let mut passed = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;

    for dev in devices {
        let cfg = CameraConfig::new()
            .resolution(640, 480)
            .timeout(Duration::from_secs(3));
        match VideoCapture::open_by_id(&dev.id, cfg) {
            Ok(mut cap) => {
                let mut frame = Mat::empty();
                let mut frames = 0u32;
                let mut warmup_decode_skips = 0u32;
                let t0 = Instant::now();
                let mut err_msg = None;
                while frames < 20 {
                    match cap.read(&mut frame) {
                        Ok(true) if !frame.is_empty() => frames += 1,
                        Ok(true) => {}
                        Ok(false) => {
                            err_msg = Some("unexpected EOF".to_string());
                            break;
                        }
                        Err(rustcv::RustCvError::Camera(rustcv::CameraError::DecodeError(_)))
                            if frames == 0 && warmup_decode_skips < 5 =>
                        {
                            // Some UVC MJPEG cameras (e.g. DJI Osmo / Logitech) emit 1-3 truncated
                            // warmup frames immediately after STREAMON before syncing to a full frame.
                            warmup_decode_skips += 1;
                        }
                        Err(e) => {
                            err_msg = Some(format!("{e}"));
                            break;
                        }
                    }
                }
                cap.release();
                let dt = t0.elapsed().as_secs_f64().max(0.001);
                if let Some(err) = err_msg {
                    failed += 1;
                    let line = format!("[FAIL] [{}] {} (id={}): {err}", dev.index, dev.name, dev.id);
                    println!("  {line}");
                    logs.push(line);
                } else {
                    passed += 1;
                    let note = if warmup_decode_skips > 0 {
                        format!(" (skipped {warmup_decode_skips} MJPEG warmup frame(s))")
                    } else {
                        String::new()
                    };
                    let line = format!(
                        "[PASS] [{}] {} (id={}): {}x{}, {} frames ({:.1} fps){note}",
                        dev.index,
                        dev.name,
                        dev.id,
                        frame.cols,
                        frame.rows,
                        frames,
                        frames as f64 / dt
                    );
                    println!("  {line}");
                    logs.push(line);
                }
            }
            Err(rustcv::RustCvError::Camera(rustcv::CameraError::FormatNotSupported)) => {
                skipped += 1;
                let line = format!(
                    "[SKIP] [{}] {} (id={}): non-RGB / IR capture format (FormatNotSupported)",
                    dev.index, dev.name, dev.id
                );
                println!("  {line}");
                logs.push(line);
            }
            Err(err) => {
                failed += 1;
                let line = format!(
                    "[FAIL] [{}] {} (id={}): open failed: {err}",
                    dev.index, dev.name, dev.id
                );
                println!("  {line}");
                logs.push(line);
            }
        }
    }

    let summary = if skipped > 0 {
        format!(
            "{passed} passed, {skipped} skipped (IR/non-RGB), {failed} failed out of {} devices",
            devices.len()
        )
    } else {
        format!(
            "{passed}/{} cameras opened and captured 20 frames cleanly",
            devices.len()
        )
    };

    CheckResult {
        stage: stage.to_string(),
        name,
        command: "VideoCapture::open_by_id across all devices".to_string(),
        status: if failed == 0 && passed > 0 {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        duration_secs: start.elapsed().as_secs_f64(),
        summary,
        log_excerpt: logs.join("\n"),
    }
}

/// Optional interactive check verifying `PermissionStatus` behavior on OS privacy toggles.
pub fn run_permission_interactive_check() -> CheckResult {
    let stage = "Stage 3: Interactive Hardware";
    let name = "OS camera permission pre-flight check".to_string();
    let initial = Camera::permission_status();

    println!("\n============================================================");
    println!("[INTERACTIVE] {name}");
    println!("Current Camera::permission_status(): {initial:?}");
    println!("Optional: if you want to verify Denied handling, toggle camera access OFF");
    println!("in OS Privacy Settings, press Enter to re-check, then toggle it back ON.");
    println!("============================================================");
    if !prompt_yes_no("Run interactive OS permission toggle verification?", false) {
        return CheckResult {
            stage: stage.to_string(),
            name,
            command: "Camera::permission_status()".to_string(),
            status: CheckStatus::Pass,
            duration_secs: 0.0,
            summary: format!("Pre-flight status verified as {initial:?} (toggle test not requested)"),
            log_excerpt: format!("initial_status: {initial:?}"),
        };
    }

    let start = Instant::now();
    let _ = prompt_line("Disable terminal camera permission in OS Settings, then press Enter... ");
    let after_deny = Camera::permission_status();
    println!("  Observed status after disabling: {after_deny:?}");
    let _ = prompt_line("Re-enable terminal camera permission in OS Settings, then press Enter... ");
    let after_restore = Camera::permission_status();
    println!("  Observed status after re-enabling: {after_restore:?}");

    let (status, note) = prompt_verdict("OS camera permission pre-flight check");
    let mut summary =
        format!("initial={initial:?}, denied={after_deny:?}, restored={after_restore:?}");
    if !note.is_empty() {
        summary.push_str(&format!(" — {note}"));
    }

    CheckResult {
        stage: stage.to_string(),
        name,
        command: "Camera::permission_status()".to_string(),
        status,
        duration_secs: start.elapsed().as_secs_f64(),
        summary,
        log_excerpt: format!(
            "initial: {initial:?}\nafter_deny: {after_deny:?}\nafter_restore: {after_restore:?}\nnote: {note}"
        ),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Child-process GUI entrypoints (exit immediately when window closes)
// ─────────────────────────────────────────────────────────────────────────────

/// Subprocess entrypoint: live preview + dynamic resolution hot-reload.
pub fn child_preview_hotreload(device_id: &str, res_spec: &str, result_file: &Path) -> ExitCode {
    let ((w1, h1), (w2, h2)) = parse_res_pair(res_spec);
    let cfg = CameraConfig::new()
        .resolution(w1, h1)
        .max_fps()
        .timeout(Duration::from_secs(3));

    let mut cap = match VideoCapture::open_by_id(device_id, cfg) {
        Ok(c) => c,
        Err(err) => {
            write_kv_file(result_file, &[("error", &format!("open_by_id failed: {err}"))]);
            return ExitCode::SUCCESS;
        }
    };
    println!(
        "  [preview] Opened requested {w1}x{h1} -> actual {}x{} (toggle target: {w2}x{h2})",
        cap.get_width(),
        cap.get_height()
    );

    let win = "RustCV QA - Preview & Hot-Reload";
    let mut frame = Mat::empty();
    let mut use_second = false;
    let mut total_frames: u64 = 0;
    let mut reload_ok: u32 = 0;
    let mut reload_fail: u32 = 0;
    let mut last_fps_tick = Instant::now();
    let mut fps_counter: u64 = 0;
    let mut current_fps: f64 = 0.0;
    let mut loop_error = String::new();

    loop {
        match cap.read(&mut frame) {
            Ok(true) => {
                if frame.is_empty() {
                    continue;
                }
                total_frames += 1;
                fps_counter += 1;
                if fps_counter >= 10 {
                    let dt = last_fps_tick.elapsed().as_secs_f64();
                    if dt > 0.0 {
                        current_fps = fps_counter as f64 / dt;
                    }
                    last_fps_tick = Instant::now();
                    fps_counter = 0;
                }

                let hud = format!(
                    "FPS:{:.1} Res:{}x{} Reloads:{} | SPACE:toggle ESC/q/X:done",
                    current_fps, frame.cols, frame.rows, reload_ok
                );
                imgproc::put_text(
                    &mut frame,
                    &hud,
                    imgproc::Point::new(10, 28),
                    1.0,
                    imgproc::Scalar::new(0, 255, 0),
                );

                if let Err(err) = highgui::imshow(win, &frame) {
                    loop_error = format!("imshow error: {err}");
                    break;
                }
                if !highgui::is_window_open(win).unwrap_or(false) {
                    break;
                }
                let key = highgui::wait_key(1).unwrap_or(-1);
                if key == 27 || key == 113 {
                    break;
                }
                if key == 32 {
                    let prev_w = cap.get_width();
                    let prev_h = cap.get_height();
                    use_second = !use_second;
                    let (w, h) = if use_second { (w2, h2) } else { (w1, h1) };
                    match cap.set_resolution(w, h) {
                        Ok(()) => {
                            let aw = cap.get_width();
                            let ah = cap.get_height();
                            reload_ok += 1;
                            if aw == prev_w && ah == prev_h {
                                println!(
                                    "  [hot-reload] Requested {w}x{h} -> actual {aw}x{ah} (unchanged; check supported modes)"
                                );
                            } else {
                                println!(
                                    "  [hot-reload] Requested {w}x{h} -> actual {aw}x{ah} OK"
                                );
                            }
                        }
                        Err(err) => {
                            reload_fail += 1;
                            use_second = !use_second;
                            println!("  [hot-reload] Switch to {w}x{h} returned error (rollback tested): {err}");
                        }
                    }
                }
            }
            Ok(false) => break,
            Err(err) => {
                loop_error = format!("read error: {err}");
                break;
            }
        }
    }

    let _ = highgui::destroy_all_windows();
    cap.release();

    write_kv_file(
        result_file,
        &[
            ("frames", &total_frames.to_string()),
            ("fps", &format!("{current_fps:.1}")),
            ("reloads_ok", &reload_ok.to_string()),
            ("reloads_fail", &reload_fail.to_string()),
            ("error", &loop_error),
        ],
    );
    ExitCode::SUCCESS
}

/// Subprocess entrypoint: USB hot-unplug Phase 1 (stream until physical unplug).
pub fn child_hotplug_phase1(device_id: &str, device_name: &str, result_file: &Path) -> ExitCode {
    let cfg = CameraConfig::new()
        .resolution(640, 480)
        .timeout(Duration::from_secs(3));

    let mut cap = match VideoCapture::open_by_id(device_id, cfg) {
        Ok(c) => c,
        Err(err) => {
            write_kv_file(
                result_file,
                &[
                    ("outcome", "error"),
                    ("error", &format!("open_by_id failed: {err}")),
                ],
            );
            return ExitCode::SUCCESS;
        }
    };

    let win = "RustCV QA - Phase 1: UNPLUG USB Camera";
    let mut frame = Mat::empty();
    let mut pre_frames: u64 = 0;
    let mut prompted_unplug = false;
    let mut last_frame_time = Instant::now();

    loop {
        match cap.read(&mut frame) {
            Ok(true) => {
                if frame.is_empty() {
                    continue;
                }
                pre_frames += 1;
                last_frame_time = Instant::now();

                if pre_frames == 15 && !prompted_unplug {
                    prompted_unplug = true;
                    println!("\n  >>> ACTION REQUIRED: UNPLUG the USB camera '{device_name}' NOW! <<<");
                    println!("      (Waiting for backend disconnect/timeout detection...)");
                }

                let hud = if prompted_unplug {
                    format!("PHASE 1/2: Live ({pre_frames}f) — UNPLUG USB CAMERA NOW")
                } else {
                    format!("PHASE 1/2: Warming up ({pre_frames}/15)...")
                };
                imgproc::put_text(
                    &mut frame,
                    &hud,
                    imgproc::Point::new(10, 28),
                    1.0,
                    imgproc::Scalar::new(0, 165, 255),
                );
                let _ = highgui::imshow(win, &frame);
                let key = highgui::wait_key(1).unwrap_or(-1);
                if key == 27 || key == 113 || !highgui::is_window_open(win).unwrap_or(false) {
                    let _ = highgui::destroy_all_windows();
                    cap.release();
                    write_kv_file(result_file, &[("outcome", "aborted")]);
                    return ExitCode::SUCCESS;
                }
            }
            Ok(false) => {
                let detect_ms = last_frame_time.elapsed().as_millis();
                let _ = highgui::destroy_all_windows();
                cap.release();
                write_kv_file(
                    result_file,
                    &[
                        ("outcome", "disconnected"),
                        ("pre_frames", &pre_frames.to_string()),
                        ("disconnect_ms", &detect_ms.to_string()),
                        ("disconnect_reason", "EndOfStream (Ok(false))"),
                    ],
                );
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                let detect_ms = last_frame_time.elapsed().as_millis();
                let _ = highgui::destroy_all_windows();
                cap.release();
                write_kv_file(
                    result_file,
                    &[
                        ("outcome", "disconnected"),
                        ("pre_frames", &pre_frames.to_string()),
                        ("disconnect_ms", &detect_ms.to_string()),
                        ("disconnect_reason", &format!("{err}")),
                    ],
                );
                return ExitCode::SUCCESS;
            }
        }
    }
}

/// Subprocess entrypoint: USB hot-replug Phase 2 (reopen with retries & resume live preview).
pub fn child_hotplug_phase2(device_id: &str, result_file: &Path) -> ExitCode {
    let cfg = CameraConfig::new()
        .resolution(640, 480)
        .timeout(Duration::from_secs(3));

    let mut recovered_cap: Option<VideoCapture> = None;
    let mut last_reopen_err = String::new();
    for attempt in 1..=4 {
        match VideoCapture::open_by_id(device_id, cfg.clone()) {
            Ok(c) => {
                recovered_cap = Some(c);
                break;
            }
            Err(err) => {
                last_reopen_err = format!("{err}");
                println!("  [Phase 2] Reopen attempt {attempt}/4 failed ({err}); retrying in 500ms...");
                thread::sleep(Duration::from_millis(500));
            }
        }
    }

    let mut cap = match recovered_cap {
        Some(c) => c,
        None => {
            write_kv_file(
                result_file,
                &[
                    ("frames", "0"),
                    ("fps", "0.0"),
                    ("error", &format!("reopen failed after 4 attempts: {last_reopen_err}")),
                ],
            );
            return ExitCode::SUCCESS;
        }
    };

    let win = "RustCV QA - Phase 2: RECOVERED! Press ESC/q/X";
    let mut frame = Mat::empty();
    let mut recovered_frames: u64 = 0;
    let start = Instant::now();
    let mut recover_err = String::new();

    println!("  [Phase 2] Reopened successfully! Verify live video in the window, then press ESC/q or close window.");
    loop {
        match cap.read(&mut frame) {
            Ok(true) => {
                if frame.is_empty() {
                    continue;
                }
                recovered_frames += 1;
                let fps = recovered_frames as f64 / start.elapsed().as_secs_f64().max(0.001);
                let hud = format!(
                    "PHASE 2/2: RECOVERED ({recovered_frames}f, {fps:.1} fps) | ESC/q/X: done"
                );
                imgproc::put_text(
                    &mut frame,
                    &hud,
                    imgproc::Point::new(10, 28),
                    1.0,
                    imgproc::Scalar::new(0, 255, 0),
                );
                let _ = highgui::imshow(win, &frame);
                let key = highgui::wait_key(1).unwrap_or(-1);
                if key == 27 || key == 113 || !highgui::is_window_open(win).unwrap_or(false) {
                    break;
                }
            }
            Ok(false) => break,
            Err(err) => {
                recover_err = format!("{err}");
                break;
            }
        }
    }

    let fps = recovered_frames as f64 / start.elapsed().as_secs_f64().max(0.001);
    let _ = highgui::destroy_all_windows();
    cap.release();

    write_kv_file(
        result_file,
        &[
            ("frames", &recovered_frames.to_string()),
            ("fps", &format!("{fps:.1}")),
            ("error", &recover_err),
        ],
    );
    ExitCode::SUCCESS
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Match a replugged USB camera by stable ID, physical USB `bus_info`, or newly appeared `name`.
fn find_replugged_device(
    current: &[DeviceInfo],
    target: &DeviceInfo,
    post_unplug_ids: &[String],
) -> Option<DeviceInfo> {
    if let Some(d) = current.iter().find(|d| d.id == target.id) {
        return Some(d.clone());
    }
    if let Some(ref bus) = target.bus_info {
        if let Some(d) = current
            .iter()
            .find(|d| d.bus_info.as_deref() == Some(bus.as_str()))
        {
            return Some(d.clone());
        }
    }
    current
        .iter()
        .find(|d| d.name == target.name && !post_unplug_ids.contains(&d.id))
        .cloned()
}

fn parse_res_pair(spec: &str) -> ((u32, u32), (u32, u32)) {
    let parse_one = |s: &str| -> Option<(u32, u32)> {
        let (w, h) = s.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?))
    };
    if let Some((a, b)) = spec.split_once(',') {
        if let (Some(p1), Some(p2)) = (parse_one(a), parse_one(b)) {
            return (p1, p2);
        }
    }
    ((640, 480), (1280, 720))
}

fn temp_result_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "rustcv-qa-{tag}-{}-{nanos}.kv",
        std::process::id()
    ))
}

fn write_kv_file(path: &Path, pairs: &[(&str, &str)]) {
    let mut out = String::new();
    for (k, v) in pairs {
        let clean = v.replace(['\r', '\n'], " ");
        out.push_str(&format!("{k}={clean}\n"));
    }
    let _ = fs::write(path, out);
}

fn read_kv_file(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    if let Ok(text) = fs::read_to_string(path) {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('=') {
                map.insert(k.to_string(), v.to_string());
            }
        }
    }
    map
}
