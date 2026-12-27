# RustCV `v0.4.0` Hardware & QA Verification Report — `linux-x86_64`

![Verdict](https://img.shields.io/badge/verdict-PASS-brightgreen) ![Passed](https://img.shields.io/badge/passed-20-brightgreen) ![Failed](https://img.shields.io/badge/failed-0-lightgrey) ![Skipped](https://img.shields.io/badge/skipped-1-lightgrey)

## 1. Environment Fingerprint

| Property | Value |
| :--- | :--- |
| **Release** | `v0.4.0` |
| **Git Commit** | `6700150` (dirty working tree) |
| **Operating System** | Ubuntu 22.04.5 LTS (kernel 6.8.0-163-generic) |
| **Architecture / CPU** | `x86_64` — Intel(R) Core(TM) Ultra 9 275HX |
| **Rust Toolchain** | `rustc 1.99.0 (b940084d7 2026-09-28)` |
| **Camera Permission** | `Granted` |
| **Run Timestamp** | 2026-12-27 09:58:20 UTC |
| **Total Duration** | 94.7s |

## 2. Discovered Camera Hardware

| Index | Name | Bus Info | Modes | QA Role |
| :---: | :--- | :--- | :---: | :--- |
| 0 | USB2.0 FHD UVC WebCam: USB2.0 F | `usb-0000:80:14.0-8` | 18 | Primary (Built-in / Default) |
| 2 | USB2.0 FHD UVC WebCam: USB2.0 I | `usb-0000:80:14.0-8` | 1 | Secondary |
| 4 | OsmoPocket4 | `usb-0000:80:14.0-4` | 8 | Detachable USB (Hot-Plug Target) |
| 6 | vivid | `platform:vivid-000` | 498 | Secondary |

## 3. Verification Results

| Stage | Check | Status | Duration | Summary |
| :--- | :--- | :---: | :---: | :--- |
| Stage 1: Automated Baseline | **Workspace unit, Golden Reference & zero-alloc tests** | `PASS` | 0.5s | Exited 0 in 0.5s |
| Stage 1: Automated Baseline | **Feature check: --no-default-features** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Feature check: headless --features camera** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Feature check: --features ttf-font,tracing** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Feature test: --features turbojpeg** | `SKIP` | 0.0s | cmake and/or nasm not installed in PATH |
| Stage 1: Automated Baseline | **Example: custom_backend_demo** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Example: cancel_timeout_rollback_demo** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Example: colorimetry_and_limits_demo** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Example: simulation_demo** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Rustdoc strict gate (-D warnings)** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Linux V4L2 vivid integration test** | `PASS` | 0.3s | Exited 0 in 0.3s |
| Stage 2: Hardware Probes | **Camera device enumeration (list_devices)** | `PASS` | 0.0s | Discovered 4 capture-capable camera(s) |
| Stage 2: Hardware Probes | **rustcv-doctor (--no-capture)** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 2: Hardware Probes | **rustcv-doctor 3s probe (USB2.0 FHD UVC WebCam: USB2.0 F)** | `PASS` | 3.1s | Negotiated Mode:   640x480 @ 30 fps (YUYV) ; Frames Dropped:  0 ; Effective FPS:   27.95 ; Frame Interval:  min=31.38ms  avg=33.34ms  p95=36.26ms  p99=36.37ms  max=36.37ms |
| Stage 2: Hardware Probes | **rustcv-doctor 720p --max-fps 5s soak (USB2.0 FHD UVC WebCam: USB2.0 F)** | `PASS` | 5.2s | Negotiated Mode:   1280x720 @ 30 fps (MJPG) ; Frames Dropped:  0 ; Effective FPS:   28.56 ; Frame Interval:  min=29.48ms  avg=33.31ms  p95=36.17ms  p99=36.53ms  max=37.59ms |
| Stage 2: Hardware Probes | **CameraControls synchronous probe** | `PASS` | 0.3s | Exited 0 in 0.3s |
| Stage 3: Interactive Hardware | **Live preview & 640x480<->1280x720 hot-reload (USB2.0 FHD UVC WebCam: USB2.0 F)** | `PASS` | 11.5s | 297 frames, ~30.2 fps, hot-reloads ok=5/fail=0 |
| Stage 3: Interactive Hardware | **Live preview & 1080x1920<->1920x1080 hot-reload (OsmoPocket4)** | `PASS` | 10.9s | 294 frames, ~30.7 fps, hot-reloads ok=7/fail=0 |
| Stage 3: Interactive Hardware | **USB hot-unplug & replug auto-recovery (OsmoPocket4)** | `PASS` | 21.9s | Disconnect detected in 12 ms; replug detected in 9979 ms; resumed 110 frames (29.9 fps) |
| Stage 3: Interactive Hardware | **Multi-camera open_by_id switching (built-in + USB)** | `PASS` | 2.2s | 3 passed, 1 skipped (IR/non-RGB), 0 failed out of 4 devices |
| Stage 3: Interactive Hardware | **OS camera permission pre-flight check** | `PASS` | 0.0s | Pre-flight status verified as Granted (toggle test not requested) |

## 4. Captured Command Logs & Telemetry

<details>
<summary>[PASS] Stage 1: Automated Baseline — Workspace unit, Golden Reference & zero-alloc tests (0.5s)</summary>

Command: `cargo test --workspace`

```text
... (157 earlier lines omitted) ...
test negotiate::tests::equidistant_fps_miss_prefers_higher_fps_and_zero_fps_is_safe ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok

test result: ok. 40 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 1 test
test vivid_real_v4l2_capture_controls_cancel_and_rollback ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.27s


running 2 tests
test tests::cli_parser_handles_defaults_and_flags ... ok
test tests::jitter_summary_computes_percentiles_accurately ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 3 tests
test tests::simulated_camera_works_as_camera_backend ... ok
test tests::simulated_camera_rejects_odd_yuv_width_and_unsupported_formats_and_isolates_clone_cancel ... ok
test tests::simulated_camera_generates_and_decodes_all_formats_with_padding ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera/src/config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.04s
     Running unittests src/lib.rs (target/debug/deps/rustcv-233210af5cbb4846)
     Running tests/golden_imgproc.rs (target/debug/deps/golden_imgproc-cb84d76130ef2789)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-87a1d7e4f26307e8)
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-fbf5f70d77902033)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-0846c975785961c8)
     Running unittests src/main.rs (target/debug/deps/rustcv_doctor-d2945b8a2d38a25e)
     Running unittests src/lib.rs (target/debug/deps/rustcv_simulation-154c9b7556e2f6ce)
   Doc-tests rustcv
   Doc-tests rustcv_camera
   Doc-tests rustcv_simulation
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --no-default-features (0.0s)</summary>

Command: `cargo check -p rustcv --no-default-features`

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.02s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: headless --features camera (0.0s)</summary>

Command: `cargo check -p rustcv --no-default-features --features camera`

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.02s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --features ttf-font,tracing (0.0s)</summary>

Command: `cargo check -p rustcv --features ttf-font,tracing`

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: custom_backend_demo (0.1s)</summary>

Command: `cargo run --example custom_backend_demo -p rustcv`

```text
=== RustCV: Custom CameraBackend HAL & Heterogeneous Multi-Camera Demo ===
[Static HAL]  64x48 Bgr24 seq=1 clock=HardwareSync sensor_ts=0us host_ts=1us exp=Some(8333)us gain=Some(1.5)
[Dynamic #0]  32x24 Bgr24 clock=HardwareSync bytes=2304
[Dynamic #1]  32x24 Yuyv clock=StreamRelative bytes=1536
All custom CameraBackend HAL checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running `target/debug/examples/custom_backend_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: cancel_timeout_rollback_demo (0.1s)</summary>

Command: `cargo run --example cancel_timeout_rollback_demo -p rustcv`

```text
=== RustCV: Timeout, CancelHandle, StreamStats & Atomic Rollback Demo ===
[1/4 Timeout]  Returned expected error: camera error: frame capture timed out
[2/4 Stats]    delivered=2, dropped=3, decode_errors=0, last_seq=Some(5)
[3/4 Rollback] Rejected 9999x9999 (camera error: resolution not supported: 9999x9999); active size rolled back to 64x48 (opened=true)
[4/4 Cancel]   Unblocked read() cleanly: camera error: capture cancelled
All timeout, cancellation, telemetry, and rollback checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running `target/debug/examples/cancel_timeout_rollback_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: colorimetry_and_limits_demo (0.0s)</summary>

Command: `cargo run --example colorimetry_and_limits_demo -p rustcv-camera`

```text
=== rustcv-camera: Colorimetry, FrameDecodeLimits & MJPEG DHT Repair Demo ===

1. Colorimetry-aware YUYV -> BGR24 decoding:
  BT.601 Limited -> BGR=[74, 147, 255] (output colorimetry=Srgb/Full)
  BT.601 Full    -> BGR=[77, 141, 255] (output colorimetry=Srgb/Full)
  BT.709 Full    -> BGR=[72, 152, 255] (output colorimetry=Srgb/Full)
  BT.2020 Full   -> BGR=[71, 143, 255] (output colorimetry=Srgb/Full)

2. FrameDecodeLimits pre-allocation protection:
  Rejected 4x4 frame under 2x2 limit: decode error: frame dimensions 4x4 exceed decode limit 2x2

3. MJPEG missing-DHT Annex K repair:
  Missing-DHT MJPEG: 15 bytes -> repaired 435 bytes (injected 420-byte Annex K DHT before SOS)
  Compliant MJPEG:   zero-copy borrow (0 bytes allocated)

All colorimetry, decode limits, and MJPEG DHT repair checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running `target/debug/examples/colorimetry_and_limits_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simulation_demo (0.1s)</summary>

Command: `cargo run --example simulation_demo -p rustcv`

```text
=== RustCV: Hardware-Free Simulation Demo ===
Frame 1: 320x240 (step=960, bytes=230400)
Frame 2: buffer reused cleanly (zero reallocation)
Frame 3 (after hot-reload): 640x480
Saved and verified output image: <WORKSPACE>/rustcv/../target/example_outputs/simulation_demo/simulated_frame.png
All simulation pipeline checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.04s
     Running `target/debug/examples/simulation_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Rustdoc strict gate (-D warnings) (0.0s)</summary>

Command: `cargo doc --workspace --no-deps`

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
   Generated <WORKSPACE>/target/doc/rustcv/index.html and 3 other files
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Linux V4L2 vivid integration test (0.3s)</summary>

Command: `cargo test -p rustcv-camera --test vivid_v4l2`

```text

running 1 test
test vivid_real_v4l2_capture_controls_cancel_and_rollback ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.27s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.04s
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-0846c975785961c8)
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — Camera device enumeration (list_devices) (0.0s)</summary>

Command: `Camera::list_devices()`

```text
[0] USB2.0 FHD UVC WebCam: USB2.0 F | id=/dev/video0 | bus=usb-0000:80:14.0-8 | modes=18 | resolutions=[160x120, 176x144, 320x240, 352x288, 640x480, 800x600, 1280x720, 1600x1200, 1920x1080]
[2] USB2.0 FHD UVC WebCam: USB2.0 I | id=/dev/video2 | bus=usb-0000:80:14.0-8 | modes=1 | resolutions=[640x360]
[4] OsmoPocket4 | id=/dev/video4 | bus=usb-0000:80:14.0-4 | modes=8 | resolutions=[1080x1920, 1920x1080, 1728x3072, 3840x2160]
[6] vivid | id=/dev/video6 | bus=platform:vivid-000 | modes=498 | resolutions=[320x180, 640x360, 640x480, 1280x720, 1920x1080, 3840x2160]
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor (--no-capture) (0.2s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --no-capture`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         linux / x86_64
Capture Backend:   Linux V4L2 (direct ioctl + mmap)
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  4
  [0] USB2.0 FHD UVC WebCam: USB2.0 F
      ID:       /dev/video0
      Bus Info: usb-0000:80:14.0-8
      Modes:    18 advertised
        - 1920x1080 MJPG (30..=30 fps)
        - 1600x1200 MJPG (30..=30 fps)
        - 1280x720  MJPG (30..=30 fps)
        -  800x600  MJPG (30..=30 fps)
        -  640x480  MJPG (30..=30 fps)
        -  352x288  MJPG (30..=30 fps)
        -  320x240  MJPG (30..=30 fps)
        -  176x144  MJPG (30..=30 fps)
        ... (10 more)
  [2] USB2.0 FHD UVC WebCam: USB2.0 I
      ID:       /dev/video2
      Bus Info: usb-0000:80:14.0-8
      Modes:    1 advertised
        -  640x360  GREY (30..=30 fps)
  [4] OsmoPocket4
      ID:       /dev/video4
      Bus Info: usb-0000:80:14.0-4
      Modes:    8 advertised
        - 1920x1080 MJPG (24..=30 fps)
        - 1080x1920 MJPG (24..=30 fps)
        - 3840x2160 MJPG (24..=30 fps)
        - 1728x3072 MJPG (24..=30 fps)
        - 1920x1080 HEVC (24..=30 fps)
        - 1080x1920 HEVC (24..=30 fps)
        - 3840x2160 HEVC (24..=30 fps)
        - 1728x3072 HEVC (24..=30 fps)
  [6] vivid
      ID:       /dev/video6
      Bus Info: platform:vivid-000
      Modes:    498 advertised
        -  320x180  YUYV (1..=120 fps)
        -  640x360  YUYV (1..=120 fps)
        -  640x480  YUYV (1..=120 fps)
        - 1280x720  YUYV (1..=60 fps)
        - 1920x1080 YUYV (1..=30 fps)
        - 3840x2160 YUYV (1..=15 fps)
        -  320x180  UYVY (1..=120 fps)
        -  640x360  UYVY (1..=120 fps)
        ... (490 more)

Capture probe skipped (--no-capture or --duration 0).
    Finished `release` profile [optimized] target(s) in 0.03s
     Running `target/release/rustcv-doctor --no-capture`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 3s probe (USB2.0 FHD UVC WebCam: USB2.0 F) (3.1s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device /dev/video0 --duration 3`

```text
... (10 earlier lines omitted) ...
      ID:       /dev/video0
      Bus Info: usb-0000:80:14.0-8
      Modes:    18 advertised
        - 1920x1080 MJPG (30..=30 fps)
        - 1600x1200 MJPG (30..=30 fps)
        - 1280x720  MJPG (30..=30 fps)
        -  800x600  MJPG (30..=30 fps)
        -  640x480  MJPG (30..=30 fps)
        -  352x288  MJPG (30..=30 fps)
        -  320x240  MJPG (30..=30 fps)
        -  176x144  MJPG (30..=30 fps)
        ... (10 more)
  [2] USB2.0 FHD UVC WebCam: USB2.0 I
      ID:       /dev/video2
      Bus Info: usb-0000:80:14.0-8
      Modes:    1 advertised
        -  640x360  GREY (30..=30 fps)
  [4] OsmoPocket4
      ID:       /dev/video4
      Bus Info: usb-0000:80:14.0-4
      Modes:    8 advertised
        - 1920x1080 MJPG (24..=30 fps)
        - 1080x1920 MJPG (24..=30 fps)
        - 3840x2160 MJPG (24..=30 fps)
        - 1728x3072 MJPG (24..=30 fps)
        - 1920x1080 HEVC (24..=30 fps)
        - 1080x1920 HEVC (24..=30 fps)
        - 3840x2160 HEVC (24..=30 fps)
        - 1728x3072 HEVC (24..=30 fps)
  [6] vivid
      ID:       /dev/video6
      Bus Info: platform:vivid-000
      Modes:    498 advertised
        -  320x180  YUYV (1..=120 fps)
        -  640x360  YUYV (1..=120 fps)
        -  640x480  YUYV (1..=120 fps)
        - 1280x720  YUYV (1..=60 fps)
        - 1920x1080 YUYV (1..=30 fps)
        - 3840x2160 YUYV (1..=15 fps)
        -  320x180  UYVY (1..=120 fps)
        -  640x360  UYVY (1..=120 fps)
        ... (490 more)

--- Live Capture Probe (3s) on '/dev/video0' ---
Negotiated Mode:   640x480 @ 30 fps (YUYV)
Controls Probe:
  auto_exposure:   Ok(true)
  exposure_us:     Ok(16600)
  gain:            Ok(0.5)

Results:
  Elapsed:         3.00 s
  Frames Delivered:84
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   27.95
  Frame Interval:  min=31.38ms  avg=33.34ms  p95=36.26ms  p99=36.37ms  max=36.37ms
    Finished `release` profile [optimized] target(s) in 0.02s
     Running `target/release/rustcv-doctor --device /dev/video0 --duration 3`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 720p --max-fps 5s soak (USB2.0 FHD UVC WebCam: USB2.0 F) (5.2s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device /dev/video0 --width 1280 --height 720 --max-fps --duration 5`

```text
... (10 earlier lines omitted) ...
      ID:       /dev/video0
      Bus Info: usb-0000:80:14.0-8
      Modes:    18 advertised
        - 1920x1080 MJPG (30..=30 fps)
        - 1600x1200 MJPG (30..=30 fps)
        - 1280x720  MJPG (30..=30 fps)
        -  800x600  MJPG (30..=30 fps)
        -  640x480  MJPG (30..=30 fps)
        -  352x288  MJPG (30..=30 fps)
        -  320x240  MJPG (30..=30 fps)
        -  176x144  MJPG (30..=30 fps)
        ... (10 more)
  [2] USB2.0 FHD UVC WebCam: USB2.0 I
      ID:       /dev/video2
      Bus Info: usb-0000:80:14.0-8
      Modes:    1 advertised
        -  640x360  GREY (30..=30 fps)
  [4] OsmoPocket4
      ID:       /dev/video4
      Bus Info: usb-0000:80:14.0-4
      Modes:    8 advertised
        - 1920x1080 MJPG (24..=30 fps)
        - 1080x1920 MJPG (24..=30 fps)
        - 3840x2160 MJPG (24..=30 fps)
        - 1728x3072 MJPG (24..=30 fps)
        - 1920x1080 HEVC (24..=30 fps)
        - 1080x1920 HEVC (24..=30 fps)
        - 3840x2160 HEVC (24..=30 fps)
        - 1728x3072 HEVC (24..=30 fps)
  [6] vivid
      ID:       /dev/video6
      Bus Info: platform:vivid-000
      Modes:    498 advertised
        -  320x180  YUYV (1..=120 fps)
        -  640x360  YUYV (1..=120 fps)
        -  640x480  YUYV (1..=120 fps)
        - 1280x720  YUYV (1..=60 fps)
        - 1920x1080 YUYV (1..=30 fps)
        - 3840x2160 YUYV (1..=15 fps)
        -  320x180  UYVY (1..=120 fps)
        -  640x360  UYVY (1..=120 fps)
        ... (490 more)

--- Live Capture Probe (5s) on '/dev/video0' ---
Negotiated Mode:   1280x720 @ 30 fps (MJPG)
Controls Probe:
  auto_exposure:   Ok(true)
  exposure_us:     Ok(16600)
  gain:            Ok(0.5)

Results:
  Elapsed:         5.01 s
  Frames Delivered:143
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   28.56
  Frame Interval:  min=29.48ms  avg=33.31ms  p95=36.17ms  p99=36.53ms  max=37.59ms
    Finished `release` profile [optimized] target(s) in 0.02s
     Running `target/release/rustcv-doctor --device /dev/video0 --width 1280 --height 720 --max-fps --duration 5`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — CameraControls synchronous probe (0.3s)</summary>

Command: `cargo run --example camera_controls_demo -p rustcv`

```text
=== RustCV: Synchronous CameraControls Demo ===
Permission status: Granted
Opening [0] USB2.0 FHD UVC WebCam: USB2.0 F (id=/dev/video0)

1. Reading current control values:
  auto_exposure()     : Ok(true)
  exposure_us()       : Ok(16600)
  gain()              : Ok(0.5)

2. Probing manual/auto control setters (non-destructive):
  set_auto_exposure(true): Ok(())
  set_auto_focus(true): Unsupported (V4L2 control 'auto_focus' unsupported: Invalid argument (os error 22))
  set_auto_white_balance(true): Ok(())

CameraControls probe completed cleanly.
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running `target/debug/examples/camera_controls_demo`
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 640x480<->1280x720 hot-reload (USB2.0 FHD UVC WebCam: USB2.0 F) (11.5s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: USB2.0 FHD UVC WebCam: USB2.0 F (id=/dev/video0)
frames: 297
fps: 30.2
reloads_ok: 5
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 1080x1920<->1920x1080 hot-reload (OsmoPocket4) (10.9s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: OsmoPocket4 (id=/dev/video4)
frames: 294
fps: 30.7
reloads_ok: 7
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — USB hot-unplug & replug auto-recovery (OsmoPocket4) (21.9s)</summary>

Command: `VideoCapture hot-unplug + hot-replug recovery`

```text
usb_camera: OsmoPocket4 (pre_id=/dev/video4, post_id=/dev/video4)
pre_unplug_frames: 172
disconnect_ms: 12
disconnect_reason: camera error: device disconnected: V4L2 device hung up or disconnected
replug_detect_ms: 9979
recovered_frames: 110
recovered_fps: 29.9
phase2_subprocess_err: None
recover_err: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Multi-camera open_by_id switching (built-in + USB) (2.2s)</summary>

Command: `VideoCapture::open_by_id across all devices`

```text
[PASS] [0] USB2.0 FHD UVC WebCam: USB2.0 F (id=/dev/video0): 640x480, 20 frames (22.0 fps)
[SKIP] [2] USB2.0 FHD UVC WebCam: USB2.0 I (id=/dev/video2): non-RGB / IR capture format (FormatNotSupported)
[PASS] [4] OsmoPocket4 (id=/dev/video4): 1920x1080, 20 frames (49.6 fps)
[PASS] [6] vivid (id=/dev/video6): 640x480, 20 frames (31.5 fps)
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — OS camera permission pre-flight check (0.0s)</summary>

Command: `Camera::permission_status()`

```text
initial_status: Granted
```

</details>

---

_Generated by `rustcv-qa` (`tools/qa`) — sanitized for public release._
