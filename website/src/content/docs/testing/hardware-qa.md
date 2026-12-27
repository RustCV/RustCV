---
title: Hardware QA & Compatibility
description: Cross-platform real-machine verification reports (Linux V4L2, macOS AVFoundation, Windows MSMF) and verified camera hardware compatibility list.
---

RustCV `v0.4.0` is verified on real physical hardware across **Linux (V4L2)**, **macOS (AVFoundation)**, and **Windows (MediaFoundation / MSMF)** using the guided `rustcv-qa` harness (`tools/qa`) and `rustcv-doctor`.

All 3 desktop platforms achieved **100% PASS (0 failures)** across automated baselines, 0-drop soak tests, dynamic resolution hot-reloading, multi-camera `open_by_id` switching, and destructive USB hot-unplug + auto-replug recovery.

---

## `v0.4.0` Cross-Platform Verification Summary

| Platform | Operating System | Backend | Verdict | Passed / Failed / Skipped | Full Raw Report |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`linux-x86_64`** | Ubuntu 22.04.5 LTS (kernel 6.8) | Linux V4L2 (`ioctl` + `mmap`) | **PASS** | 20 / 0 / 1 *(no cmake/nasm)* | [`linux-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/linux-x86_64.md) |
| **`macos-x86_64`** | macOS 13.7.8 (Darwin 22.6) | macOS AVFoundation | **PASS** | 20 / 0 / 0 | [`macos-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/macos-x86_64.md) |
| **`windows-x86_64`** | Windows 11 (Build 26200.9457) | Windows MediaFoundation | **PASS** | 20 / 0 / 0 | [`windows-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/windows-x86_64.md) |

> Full aggregated matrix on GitHub: [`docs/test-reports/v0.4.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/SUMMARY.md)

---

## Quantitative Hardware Telemetry (`v0.4.0`)

| Platform | Primary Camera (`720p --max-fps` 5s Soak) | Resolution Hot-Reload (Primary / USB) | USB Hot-Unplug Detection (`OsmoPocket4`) | USB Hot-Replug Auto-Recovery |
| :--- | :--- | :--- | :---: | :--- |
| **Linux (V4L2)** | `1280x720` MJPG · **28.56 fps** · **0 drops** · p99 `36.53ms` | 5/5 OK (`480p↔720p`) · 7/7 OK (`1080x1920↔1920x1080`) | **12 ms** (`V4L2 device hung up`) | Auto-reopened · 110 frames (**29.9 fps**) |
| **macOS (AVFoundation)** | `1280x720` BGRA32 · **26.07 fps** · **0 drops** · p99 `55.87ms` | 20/20 OK · 23/23 OK | **3001 ms** (clean timeout, zero crash/deadlock) | Auto-reopened · 154 frames (**22.9 fps**) |
| **Windows (MSMF)** | `1280x720` NV12 · **28.73 fps** · **0 drops** · p99 `48.56ms` | 20/20 OK · 19/19 OK | **6 ms** (`MSMF disconnect`) | Auto-reopened · 553 frames (**29.9 fps**) |

---

## Cross-Platform Check Matrix

| Verification Check | Linux | macOS | Windows |
| :--- | :---: | :---: | :---: |
| Workspace unit, Golden Reference & zero-alloc tests | `PASS` | `PASS` | `PASS` |
| Feature matrix (`--no-default-features`, headless `camera`, `ttf-font,tracing`) | `PASS` | `PASS` | `PASS` |
| Optional SIMD `turbojpeg` test | `SKIP` | `PASS` | `PASS` |
| Hardware-free `v0.4.0` examples (`custom_backend`, `cancel_timeout_rollback`, `colorimetry_and_limits`, `simulation`) | `PASS` | `PASS` | `PASS` |
| Rustdoc strict gate (`-D warnings`) | `PASS` | `PASS` | `PASS` |
| Real Linux V4L2 `vivid` kernel driver integration test | `PASS` | — | — |
| `Camera::list_devices()` & `rustcv-doctor` (`--no-capture`, 3s, 720p 5s soak) | `PASS` | `PASS` | `PASS` |
| Synchronous `CameraControls` hardware probe | `PASS` | `PASS` | `PASS` |
| Live preview & dynamic resolution hot-reload (Built-in + Detachable USB) | `PASS` | `PASS` | `PASS` |
| Destructive USB hot-unplug & replug auto-recovery | `PASS` | `PASS` | `PASS` |
| Multi-camera `open_by_id` switching (Built-in + USB + Virtual) | `PASS` | `PASS` | `PASS` |
| OS camera permission pre-flight check | `PASS` | `PASS` | `PASS` |

---

## Verified Hardware Compatibility List (HCL)

| Device / Model | OS & Backend | Verified Modes | Measured FPS & Drops | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **DJI Osmo Pocket 4** (USB UVC) | Linux (V4L2), macOS (AVFoundation), Windows 11 (MSMF) | `1920x1080`, `1080x1920` (MJPG / NV12 / BGRA32) | 29.6–30.7 FPS, 0% drops | Hot-reload + USB hot-unplug (6–12 ms Linux/Windows) & auto-replug recovery |
| **USB2.0 FHD UVC WebCam** (Built-in RGB + IR) | Linux (V4L2), Windows 11 (MSMF) | `640x480` YUYV/NV12, `1280x720` MJPG/NV12 | 28.0–31.3 FPS, 0% drops | `CameraControls`, 480p↔720p hot-reload, clean IR (`GREY`) node handling |
| **Orbbec Gemini 335** (RGB UVC) | Linux (V4L2), macOS (AVFoundation), Windows (MSMF) | `640x480`, `1280x720` (`max_fps`) | 60.0 FPS, 0% drops | Verified parity with OpenCV 5.1.0 |
| **Apple FaceTime HD Camera** (Built-in) | macOS (AVFoundation) | `640x480`, `1280x720` (`BGRA32`) | 26.1–30.1 FPS, 0% drops | Native `activeFormat` + `vImage` scaling, 20/20 hot-reloads OK |
| **OBS Virtual Camera** | macOS (AVFoundation) | Native virtual stream (`BGRA32`) | 20/20 frames clean | Multi-camera `open_by_id` switching verified |
| **Chicony USB2.0 HD / WED Camera** | Linux (Debian 13 V4L2) | `640x480` YUYV, `1280x720` / `1920x1080` MJPEG | 30.0 FPS, 0% drops | Verified via Issue #11 / PR #12 |
| **Linux `vivid` Virtual Driver** | Linux (Ubuntu 22.04 + CI, V4L2) | `640x480` → `320x240` (YUYV) | 31.5 FPS, 0% drops | Real kernel `ioctl` + `mmap` + `poll` + `CancelHandle` + controls |

---

## Test Your Own Camera

Run the standalone diagnostic CLI to benchmark your hardware and submit a report to the [Hardware Compatibility List](https://github.com/RustCV/RustCV/blob/main/docs/HCL.md):

```bash
cargo install rustcv-doctor && rustcv-doctor
# or from a local workspace checkout:
cargo run -p rustcv-doctor --release
```

Or run the full guided cross-platform QA suite:

```bash
# Linux
./scripts/qa-linux.sh

# macOS
./scripts/qa-macos.sh

# Windows (PowerShell)
.\scripts\qa-windows.ps1
```
