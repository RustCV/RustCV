# RustCV Hardware Compatibility List (HCL)

This living list tracks physical and virtual cameras verified with **RustCV** via [`rustcv-doctor`](../rustcv-doctor/README.md) and the cross-platform QA harness (`tools/qa`).

> 📊 **Full Cross-Platform Real-Machine QA Reports**: See [`docs/test-reports/v0.5.0/SUMMARY.md`](./test-reports/v0.5.0/SUMMARY.md) (4 platforms: Linux `x86_64`, macOS `aarch64` & `x86_64`, Windows `x86_64`; previous release archive: [`v0.4.0`](./test-reports/v0.4.0/SUMMARY.md)) for real-machine soak telemetry, hot-reload counts, and USB hot-unplug/replug recovery logs.
>
> Want to add your camera? Run `cargo install rustcv-doctor && rustcv-doctor` (or `cargo run -p rustcv-doctor --release`) and open a [Hardware Compatibility Report](https://github.com/RustCV/RustCV/issues/new?template=hardware_report.yml).

---

## Verified Cameras (`v0.3.1` – `v0.6.0`)

| Device / Model | OS & Backend | Verified Modes | Measured FPS & Drops | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Orbbec Gemini 335** (3D RGB-D Multi-Node UVC) | Linux (Ubuntu 22.04 V4L2 & **userspace `uvc`** via `nusb`), macOS (26.5 M4 + 13.7 Intel AVFoundation), Windows 11 (MSMF) | `640x480`, `1280x720` (MJPG / YUYV / NV12 / BGRA32, `max_fps`) | 27.2 FPS (`uvc` 640×480) · 60.0–60.6 FPS (native), 0% drops | Verified composite VC/VS + multi-transfer Bulk UVC capture (0 decode errors, 0 timeouts, `CameraControls` OK) on Ubuntu, 480p↔720p hot-reload across all 4 native platforms, and USB hot-unplug/replug recovery ([`v0.5.0` QA](./test-reports/v0.5.0/SUMMARY.md)) |
| **DJI Osmo Pocket 4** (USB UVC) | Linux (Ubuntu 22.04 V4L2), macOS (13.7 AVFoundation), Windows 11 (MSMF) | `1920x1080`, `1080x1920` (MJPG / NV12 / BGRA32) | 29.6–30.7 FPS, 0% drops | Verified resolution hot-reload + live USB hot-unplug (6–12 ms Linux/Windows) & auto-replug recovery ([`v0.4.0` QA](./test-reports/v0.4.0/SUMMARY.md)) |
| **USB2.0 FHD UVC WebCam** (Built-in RGB + IR) | Linux (Ubuntu 22.04 V4L2), Windows 11 (MSMF) | `640x480` YUYV/NV12, `1280x720` MJPG/NV12 (`max_fps`) | 28.0–31.3 FPS, 0% drops (p99 `36.4ms` Linux / `37.6ms` Win) | Verified `CameraControls`, 480p↔720p hot-reload, and clean IR (`GREY`) node skip ([`v0.5.0` QA](./test-reports/v0.5.0/SUMMARY.md)) |
| **Apple FaceTime HD Camera** (Built-in) | macOS (13.7 AVFoundation) | `640x480`, `1280x720` (`BGRA32`) | 26.1–30.1 FPS, 0% drops | Native `activeFormat` + `vImage` scaling, 11/11 hot-reloads OK ([`v0.5.0` QA](./test-reports/v0.5.0/macos-x86_64.md)) |
| **OBS Virtual Camera** (Camera Extension) | macOS (13.7 AVFoundation) | Native virtual stream (`BGRA32`) | 20/20 frames clean | Verified via multi-camera `open_by_id` switching ([`v0.5.0` QA](./test-reports/v0.5.0/macos-x86_64.md)) |
| **Chicony USB2.0 HD UVC WebCam** | Linux (Debian 13 V4L2) | `640x480` YUYV, `1280x720` MJPEG (`max_fps`) | 30.0 FPS, 0% drops | Verified via PR #12 (Issue #11) |
| **WED Camera** (USB UVC) | Linux (Debian 13 V4L2) | `640x480` YUYV, `1920x1080` MJPEG (`max_fps`) | 30.0 FPS, 0% drops | Verified via PR #12 (Issue #11) |
| **Linux `vivid` Virtual Video Driver** | Linux (Ubuntu 22.04 + GitHub Actions CI, V4L2) | `640x480` → `320x240` hot-reload (YUYV) | 30.6–31.5 FPS, 0% drops | Real kernel `ioctl` + `mmap` + `poll` + `CancelHandle` + controls probe ([`v0.5.0` QA](./test-reports/v0.5.0/linux-x86_64.md)) |
