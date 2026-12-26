# RustCV Hardware Compatibility List (HCL)

This living list tracks physical and virtual cameras verified with **RustCV** via [`rustcv-doctor`](../rustcv-doctor/README.md).

> Want to add your camera? Run `cargo run -p rustcv-doctor --release` and open a [Hardware Compatibility Report](https://github.com/RustCV/RustCV/issues/new?template=hardware_report.yml).

---

## Verified Cameras (`v0.3.1` – `v0.4.0`)

| Device / Model | OS & Backend | Verified Modes | Measured FPS & Drops | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Orbbec Gemini 335** (RGB UVC) | macOS (AVFoundation), Linux (V4L2), Windows (MSMF) | `640x480`, `1280x720` (`max_fps`) | 60.0 FPS, 0% drops | Verified parity with OpenCV 5.1.0 |
| **Apple FaceTime HD Camera** | macOS (AVFoundation) | `640x480`, `1280x720` (`BGRA32`) | 30.0 FPS, 0% drops | Native `activeFormat` + `vImage` scaling |
| **Chicony USB2.0 HD UVC WebCam** | Linux (Debian 13 V4L2) | `640x480` YUYV, `1280x720` MJPEG (`max_fps`) | 30.0 FPS, 0% drops | Verified via PR #12 (Issue #11) |
| **WED Camera** (USB UVC) | Linux (Debian 13 V4L2) | `640x480` YUYV, `1920x1080` MJPEG (`max_fps`) | 30.0 FPS, 0% drops | Verified via PR #12 (Issue #11) |
| **Linux `vivid` Virtual Video Driver** | Linux (GitHub Actions CI, V4L2) | `640x480` → `320x240` hot-reload | Best-effort CI test | Real kernel `ioctl` + `mmap` + `poll` + `CancelHandle` + controls probe |
