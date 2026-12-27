//! Guided interactive & destructive hardware tests (preview, hot-reload, USB hot-unplug/replug,
//! multi-camera switching, and OS camera permission checks).

use crate::report::{CheckResult, CheckStatus};
use crate::runner::{prompt_line, prompt_verdict, prompt_yes_no};
use rustcv::prelude::*;
use rustcv::{highgui, imgproc, Camera, CameraConfig, DeviceInfo, VideoCapture};
use std::thread;
use std::time::{Duration, Instant};

/// Interactive live preview, 480p <-> 720p resolution hot-reload, and window close verification.
pub fn run_preview_hotreload_test(device: &DeviceInfo) -> CheckResult {
    let stage = "Stage 3: Interactive Hardware";
    let name = format!("Live preview & 480p<->720p hot-reload ({})", device.name);
    println!("\n============================================================");
    println!("[INTERACTIVE] {name}");
    println!("Target camera: [{}] {} (id={})", device.index, device.name, device.id);
    println!("Instructions:");
    println!("  1. Verify colors, orientation, and absence of stride artifacts.");
    println!("  2. Press SPACE at least 3 times to toggle 640x480 <-> 1280x720.");
    println!("  3. Press ESC, 'q', or click the window close button (X) to finish.");
    println!("============================================================");
    let _ = prompt_line("Press Enter to open the preview window (or Ctrl+C to abort)... ");

    let start = Instant::now();
    let cfg = CameraConfig::new()
        .resolution(640, 480)
        .max_fps()
        .timeout(Duration::from_secs(3));

    let mut cap = match VideoCapture::open_by_id(&device.id, cfg) {
        Ok(c) => c,
        Err(err) => {
            return CheckResult {
                stage: stage.to_string(),
                name,
                command: "VideoCapture::open_by_id + highgui".to_string(),
                status: CheckStatus::Fail,
                duration_secs: start.elapsed().as_secs_f64(),
                summary: format!("Failed to open camera: {err}"),
                log_excerpt: format!("open_by_id({}) error: {err}", device.id),
            };
        }
    };

    let win = "RustCV QA - Preview & Hot-Reload";
    let mut frame = Mat::empty();
    let mut high_res = false;
    let mut total_frames: u64 = 0;
    let mut reload_ok: u32 = 0;
    let mut reload_fail: u32 = 0;
    let mut last_fps_tick = Instant::now();
    let mut fps_counter: u64 = 0;
    let mut current_fps: f64 = 0.0;
    let mut loop_error: Option<String> = None;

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
                    loop_error = Some(format!("imshow error: {err}"));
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
                    high_res = !high_res;
                    let (w, h) = if high_res { (1280, 720) } else { (640, 480) };
                    match cap.set_resolution(w, h) {
                        Ok(()) => {
                            reload_ok += 1;
                            println!("  [hot-reload] Switched to {w}x{h} OK");
                        }
                        Err(err) => {
                            reload_fail += 1;
                            high_res = !high_res;
                            println!("  [hot-reload] Switch to {w}x{h} returned error (rollback tested): {err}");
                        }
                    }
                }
            }
            Ok(false) => break,
            Err(err) => {
                loop_error = Some(format!("read error: {err}"));
                break;
            }
        }
    }

    cap.release();
    let _ = highgui::destroy_all_windows();
    let elapsed = start.elapsed().as_secs_f64();

    println!(
        "  Captured {total_frames} frames (~{current_fps:.1} fps), hot-reloads ok={reload_ok}, fail={reload_fail}"
    );
    if let Some(ref e) = loop_error {
        println!("  Runtime warning/error: {e}");
    }

    let (status, note) = prompt_verdict("Live preview & 480p<->720p hot-reload");
    let mut summary = format!(
        "{total_frames} frames, ~{current_fps:.1} fps, hot-reloads ok={reload_ok}/fail={reload_fail}"
    );
    if !note.is_empty() {
        summary.push_str(&format!(" — {note}"));
    }
    let log = format!(
        "device: {} (id={})\nframes: {total_frames}\nfps: {current_fps:.1}\nreloads_ok: {reload_ok}\nreloads_fail: {reload_fail}\nerror: {:?}\noperator_note: {note}",
        device.name, device.id, loop_error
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

/// Interactive destructive test: unplug detachable USB camera while streaming, verify clean
/// disconnect detection (no deadlock/crash), then replug and verify automatic video recovery.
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
    let cfg = CameraConfig::new()
        .resolution(640, 480)
        .timeout(Duration::from_secs(3));

    let mut cap = match VideoCapture::open_by_id(&usb_device.id, cfg.clone()) {
        Ok(c) => c,
        Err(err) => {
            return CheckResult {
                stage: stage.to_string(),
                name,
                command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
                status: CheckStatus::Fail,
                duration_secs: total_start.elapsed().as_secs_f64(),
                summary: format!("Failed to open USB camera in Phase 1: {err}"),
                log_excerpt: format!("Phase 1 open_by_id({}) failed: {err}", usb_device.id),
            };
        }
    };

    // ── Phase 1: Live stream -> Unplug ──────────────────────────────────────
    let win1 = "RustCV QA - Phase 1: UNPLUG USB Camera";
    let mut frame = Mat::empty();
    let mut pre_frames: u64 = 0;
    let mut prompted_unplug = false;
    let mut last_frame_time = Instant::now();
    let disconnect_reason: String;
    let disconnect_detect_ms: u128;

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
                    println!("\n  >>> ACTION REQUIRED: UNPLUG the USB camera '{}' NOW! <<<", usb_device.name);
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
                let _ = highgui::imshow(win1, &frame);
                let key = highgui::wait_key(1).unwrap_or(-1);
                if key == 27 || key == 113 || !highgui::is_window_open(win1).unwrap_or(false) {
                    cap.release();
                    let _ = highgui::destroy_all_windows();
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
            }
            Ok(false) => {
                disconnect_detect_ms = last_frame_time.elapsed().as_millis();
                disconnect_reason = "EndOfStream (Ok(false))".to_string();
                break;
            }
            Err(err) => {
                disconnect_detect_ms = last_frame_time.elapsed().as_millis();
                disconnect_reason = format!("{err}");
                break;
            }
        }
    }

    cap.release();
    drop(cap);
    let _ = highgui::destroy_all_windows();

    println!(
        "  [Phase 1 OK] Clean disconnect detected in {disconnect_detect_ms} ms: {disconnect_reason}"
    );

    // Wait briefly so OS device tree settles after physical unplug.
    thread::sleep(Duration::from_millis(800));
    let post_unplug_ids: Vec<String> = Camera::list_devices()
        .unwrap_or_default()
        .into_iter()
        .map(|d| d.id)
        .collect();

    // ── Phase 2: Replug -> Auto-Detect -> Resume Live Preview ───────────────
    println!(
        "\n  >>> ACTION REQUIRED: PLUG the USB camera '{}' BACK IN NOW! <<<",
        usb_device.name
    );
    println!("      (Auto-polling Camera::list_devices() for up to 60 seconds...)");

    let replug_wait_start = Instant::now();
    let replug_timeout = Duration::from_secs(60);
    let mut replugged_device: Option<DeviceInfo> = None;

    while replug_wait_start.elapsed() < replug_timeout {
        if let Ok(current_devices) = Camera::list_devices() {
            if let Some(found) = find_replugged_device(&current_devices, usb_device, &post_unplug_ids)
            {
                replugged_device = Some(found);
                break;
            }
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

    // Give the OS UVC driver a brief moment to finish endpoint initialization, then reopen with retries.
    thread::sleep(Duration::from_millis(500));
    let mut recovered_cap: Option<VideoCapture> = None;
    let mut last_reopen_err = String::new();
    for attempt in 1..=4 {
        match VideoCapture::open_by_id(&replugged.id, cfg.clone()) {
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

    let mut recovered_cap = match recovered_cap {
        Some(c) => c,
        None => {
            return CheckResult {
                stage: stage.to_string(),
                name,
                command: "VideoCapture hot-unplug + hot-replug recovery".to_string(),
                status: CheckStatus::Fail,
                duration_secs: total_start.elapsed().as_secs_f64(),
                summary: format!(
                    "Disconnect OK ({disconnect_detect_ms} ms), re-detected ({replug_detect_ms} ms), but reopen failed: {last_reopen_err}"
                ),
                log_excerpt: format!(
                    "disconnect_ms: {disconnect_detect_ms}\nreplug_detect_ms: {replug_detect_ms}\nreopen_error: {last_reopen_err}"
                ),
            };
        }
    };

    let win2 = "RustCV QA - Phase 2: RECOVERED! Press ESC/q/X";
    let mut recovered_frames: u64 = 0;
    let recover_stream_start = Instant::now();
    let mut recover_err: Option<String> = None;

    println!("  [Phase 2] Reopened successfully! Verify live video in the window, then press ESC/q or close window.");
    loop {
        match recovered_cap.read(&mut frame) {
            Ok(true) => {
                if frame.is_empty() {
                    continue;
                }
                recovered_frames += 1;
                let fps = recovered_frames as f64
                    / recover_stream_start.elapsed().as_secs_f64().max(0.001);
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
                let _ = highgui::imshow(win2, &frame);
                let key = highgui::wait_key(1).unwrap_or(-1);
                if key == 27 || key == 113 || !highgui::is_window_open(win2).unwrap_or(false) {
                    break;
                }
            }
            Ok(false) => break,
            Err(err) => {
                recover_err = Some(format!("{err}"));
                break;
            }
        }
    }

    recovered_cap.release();
    let _ = highgui::destroy_all_windows();

    let recovered_fps =
        recovered_frames as f64 / recover_stream_start.elapsed().as_secs_f64().max(0.001);
    let (status, note) = prompt_verdict("USB hot-unplug & replug auto-recovery");

    let mut summary = format!(
        "Disconnect detected in {disconnect_detect_ms} ms; replug detected in {replug_detect_ms} ms; resumed {recovered_frames} frames ({recovered_fps:.1} fps)"
    );
    if !note.is_empty() {
        summary.push_str(&format!(" — {note}"));
    }

    let log = format!(
        "usb_camera: {} (pre_id={}, post_id={})\npre_unplug_frames: {pre_frames}\ndisconnect_ms: {disconnect_detect_ms}\ndisconnect_reason: {disconnect_reason}\nreplug_detect_ms: {replug_detect_ms}\nrecovered_frames: {recovered_frames}\nrecovered_fps: {recovered_fps:.1}\nrecover_err: {:?}\noperator_note: {note}",
        usb_device.name, usb_device.id, replugged.id, recover_err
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
    let mut failed = 0usize;

    for dev in devices {
        let cfg = CameraConfig::new()
            .resolution(640, 480)
            .timeout(Duration::from_secs(3));
        match VideoCapture::open_by_id(&dev.id, cfg) {
            Ok(mut cap) => {
                let mut frame = Mat::empty();
                let mut frames = 0u32;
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
                    let line = format!(
                        "[PASS] [{}] {} (id={}): {}x{}, {} frames ({:.1} fps)",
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
            Err(err) => {
                failed += 1;
                let line = format!("[FAIL] [{}] {} (id={}): open failed: {err}", dev.index, dev.name, dev.id);
                println!("  {line}");
                logs.push(line);
            }
        }
    }

    CheckResult {
        stage: stage.to_string(),
        name,
        command: "VideoCapture::open_by_id across all devices".to_string(),
        status: if failed == 0 { CheckStatus::Pass } else { CheckStatus::Fail },
        duration_secs: start.elapsed().as_secs_f64(),
        summary: format!("{passed}/{} cameras opened and captured 20 frames cleanly", devices.len()),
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
    let mut summary = format!("initial={initial:?}, denied={after_deny:?}, restored={after_restore:?}");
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
        if let Some(d) = current.iter().find(|d| d.bus_info.as_deref() == Some(bus.as_str())) {
            return Some(d.clone());
        }
    }
    current
        .iter()
        .find(|d| d.name == target.name && !post_unplug_ids.contains(&d.id))
        .cloned()
}
