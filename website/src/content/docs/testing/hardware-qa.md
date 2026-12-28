---
title: Hardware QA & Compatibility
description: Cross-platform real-machine verification reports (Linux V4L2, macOS Apple Silicon & Intel AVFoundation, Windows MSMF) and verified camera hardware compatibility list.
---

RustCV `v0.5.0` is verified on real physical hardware across **4 desktop platform/ISA configurations** — **Linux `x86_64` (V4L2 + AVX2)**, **macOS `aarch64` Apple M4 (AVFoundation + NEON)**, **macOS `x86_64` (AVFoundation + AVX2)**, and **Windows `x86_64` (MediaFoundation / MSMF + AVX2)** — using the guided `rustcv-qa` harness (`tools/qa`) and `rustcv-doctor`.

All 4 platforms achieved **100% PASS (0 failures)** across 30+ automated SIMD/parallel/zero-alloc baselines, 0-drop soak tests, dynamic resolution hot-reloading, multi-camera `open_by_id` switching (including clean IR/Depth node filtering), and destructive USB hot-unplug + auto-replug recovery.

---

## `v0.5.0` Cross-Platform Verification Summary

| Platform | Operating System & CPU | Backend & SIMD | Verdict | Passed / Failed / Skipped | Full Raw Report |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`linux-x86_64`** | Ubuntu 22.04.5 LTS (kernel 6.8, Intel Ultra 9 275HX, 24T) | Linux V4L2 + `avx2` | **PASS** | 30 / 0 / 2 | [`linux-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/linux-x86_64.md) |
| **`macos-aarch64`** | macOS 26.5.2 (Darwin 25.5, Apple M4, 10T) | macOS AVFoundation + `neon` | **PASS** | 28 / 0 / 2 | [`macos-aarch64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/macos-aarch64.md) |
| **`macos-x86_64`** | macOS 13.7.8 (Darwin 22.6, Intel Core i7, 8T) | macOS AVFoundation + `avx2` | **PASS** | 30 / 0 / 1 | [`macos-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/macos-x86_64.md) |
| **`windows-x86_64`** | Windows 11 (Build 26300.10251, 24T) | Windows MediaFoundation + `avx2` | **PASS** | 30 / 0 / 1 | [`windows-x86_64.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/windows-x86_64.md) |

> Full aggregated matrix on GitHub: [`docs/test-reports/v0.5.0/SUMMARY.md`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.5.0/SUMMARY.md) · Previous release archive: [`v0.4.0`](https://github.com/RustCV/RustCV/blob/main/docs/test-reports/v0.4.0/SUMMARY.md)

---

## Quantitative Hardware Telemetry (`v0.5.0`)

| Platform | Primary Camera (`720p --max-fps` Parallel 5s Soak) | Resolution Hot-Reload (`480p↔720p`) | USB Hot-Unplug Detection (`Orbbec Gemini 335`) | USB Hot-Replug Auto-Recovery |
| :--- | :--- | :--- | :---: | :--- |
| **Linux `x86_64` (V4L2)** | `1280x720` MJPG · **28.76 fps** · **0 drops** · p99 `36.42ms` | Built-in 10/10 OK · Orbbec 11/11 OK | **47 ms** (`V4L2 device hung up`) | Auto-reopened · 73 frames (**24.5 fps**) |
| **macOS `aarch64` (AVF + NEON)** | `1280x720` @ 60fps BGRA32 · **54.95 fps** · p95 `19.81ms` | Orbbec 10/10 OK (**~60.0 fps**, 2,462 frames) | **3002 ms** (clean timeout, zero crash/deadlock) | Auto-reopened · 343 frames (**28.5 fps**) |
| **macOS `x86_64` (AVF + AVX2)** | `1280x720` BGRA32 · **26.07 fps** · **0 drops** · p95 `43.52ms` | FaceTime 11/11 OK · Orbbec 11/11 OK (**~60.4 fps**, 2,938 frames) | **3002 ms** (clean timeout, zero crash/deadlock) | Auto-reopened · 269 frames (**24.3 fps**) |
| **Windows `x86_64` (MSMF)** | `1280x720` NV12 · **28.72 fps** · **0 drops** · p99 `49.78ms` | Built-in 5/5 OK · Orbbec 10/10 OK (**~60.6 fps**, 1,497 frames) | **30 ms** (`MSMF disconnect`) | Auto-reopened · 219 frames (**27.9 fps**) |

---

## Cross-Platform Check Matrix (`v0.5.0`)

| Verification Check | Linux `x86_64` | macOS `aarch64` | macOS `x86_64` | Windows `x86_64` |
| :--- | :---: | :---: | :---: | :---: |
| Workspace unit, Golden Reference, SIMD & zero-alloc tests | `PASS` | `PASS` | `PASS` | `PASS` |
| Bit-exact SIMD parity (`rustcv::simd` & `rustcv_camera::simd`) | `PASS` | `PASS` | `PASS` | `PASS` |
| Parallel bit-exact parity & 0-alloc gate (`parallel,ndarray`) | `PASS` | `PASS` | `PASS` | `PASS` |
| Feature matrix (`--no-default-features`, headless `camera`, `ttf-font`, `tracing`) | `PASS` | `PASS` | `PASS` | `PASS` |
| Optional SIMD `turbojpeg` test | `SKIP` | `SKIP` | `PASS` | `PASS` |
| `v0.5.0` & `v0.4.0` hardware-free examples (`pyramid_hist`, `simd_parallel`, `dlpack_blob`, `custom_backend`, `cancel_timeout_rollback`, `colorimetry_and_limits`, `simulation`) | `PASS` | `PASS` | `PASS` | `PASS` |
| Rustdoc strict gate (`-D warnings`) & WASM (`+simd128`) `< 60 KiB` size gate | `PASS` | `PASS` | `PASS` | `PASS` |
| Supply-chain & license audit (`cargo deny`) | `SKIP` | `PASS` | `SKIP` | `SKIP` |
| Real Linux V4L2 `vivid` kernel driver integration test | `PASS` | — | — | — |
| `Camera::list_devices()` & `rustcv-doctor` (`--no-capture`, 3s, 720p parallel 5s soak) | `PASS` | `PASS` | `PASS` | `PASS` |
| Synchronous `CameraControls` hardware probe | `PASS` | `PASS` | `PASS` | `PASS` |
| Live preview & dynamic resolution hot-reload (Built-in + Orbbec Gemini 335) | `PASS` | `PASS` | `PASS` | `PASS` |
| Destructive USB hot-unplug & replug auto-recovery | `PASS` | `PASS` | `PASS` | `PASS` |
| Multi-camera `open_by_id` switching (with clean IR / Depth node filtering) | `PASS` | `SKIP` | `PASS` | `PASS` |
| OS camera permission pre-flight check | `PASS` | `PASS` | `PASS` | `PASS` |

---

## Verified Hardware Compatibility List (HCL)

| Device / Model | OS & Backend | Verified Modes | Measured FPS & Drops | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Orbbec Gemini 335** (3D RGB-D Multi-Node UVC) | Linux (V4L2), macOS M4 & Intel (AVFoundation), Windows 11 (MSMF) | `640x480`, `1280x720` (MJPG / YUYV / NV12 / BGRA32, `max_fps`) | 60.0–60.6 FPS, 0% drops | 42/42 hot-reloads OK, USB hot-unplug (30–47 ms Linux/Windows) & auto-replug recovery, clean IR/Depth node skip |
| **DJI Osmo Pocket 4** (USB UVC) | Linux (V4L2), macOS (AVFoundation), Windows 11 (MSMF) | `1920x1080`, `1080x1920` (MJPG / NV12 / BGRA32) | 29.6–30.7 FPS, 0% drops | Hot-reload + USB hot-unplug (6–12 ms Linux/Windows) & auto-replug recovery |
| **USB2.0 FHD UVC WebCam** (Built-in RGB + IR) | Linux (V4L2), Windows 11 (MSMF) | `640x480` YUYV/NV12, `1280x720` MJPG/NV12 | 28.0–31.3 FPS, 0% drops | `CameraControls`, 480p↔720p hot-reload, clean IR (`GREY`) node handling |
| **Apple FaceTime HD Camera** (Built-in) | macOS (AVFoundation) | `640x480`, `1280x720` (`BGRA32`) | 26.1–30.1 FPS, 0% drops | Native `activeFormat` + `vImage` scaling, hot-reloads OK |
| **OBS Virtual Camera** | macOS (AVFoundation) | Native virtual stream (`BGRA32`) | 20/20 frames clean | Multi-camera `open_by_id` switching verified |
| **Chicony USB2.0 HD / WED Camera** | Linux (Debian 13 V4L2) | `640x480` YUYV, `1280x720` / `1920x1080` MJPEG | 30.0 FPS, 0% drops | Verified via Issue #11 / PR #12 |
| **Linux `vivid` Virtual Driver** | Linux (Ubuntu 22.04 + CI, V4L2) | `640x480` → `320x240` (YUYV) | 30.6–31.5 FPS, 0% drops | Real kernel `ioctl` + `mmap` + `poll` + `CancelHandle` + controls |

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
