# RustCV `v0.4.0` Hardware & QA Verification Report — `windows-x86_64`

![Verdict](https://img.shields.io/badge/verdict-PASS-brightgreen) ![Passed](https://img.shields.io/badge/passed-20-brightgreen) ![Failed](https://img.shields.io/badge/failed-0-lightgrey) ![Skipped](https://img.shields.io/badge/skipped-0-lightgrey)

## 1. Environment Fingerprint

| Property | Value |
| :--- | :--- |
| **Release** | `v0.4.0` |
| **Git Commit** | `851895a` (clean) |
| **Operating System** | Microsoft Windows 11 (Build 26200.9457) |
| **Architecture / CPU** | `x86_64` — Intel64 Family 6 Model 198 Stepping 2, GenuineIntel |
| **Rust Toolchain** | `rustc 1.101.0 (4fe83d837 2026-12-22)` |
| **Camera Permission** | `Granted` |
| **Run Timestamp** | 2026-12-27 00:15:05 UTC |
| **Total Duration** | 274.0s |

## 2. Discovered Camera Hardware

| Index | Name | Bus Info | Modes | QA Role |
| :---: | :--- | :--- | :---: | :--- |
| 0 | USB2.0 FHD UVC WebCam | `n/a` | 27 | Primary (Built-in / Default) |
| 1 | OsmoPocket4 | `n/a` | 36 | Detachable USB (Hot-Plug Target) |

## 3. Verification Results

| Stage | Check | Status | Duration | Summary |
| :--- | :--- | :---: | :---: | :--- |
| Stage 1: Automated Baseline | **Workspace unit, Golden Reference & zero-alloc tests** | `PASS` | 19.3s | Exited 0 in 19.3s |
| Stage 1: Automated Baseline | **Feature check: --no-default-features** | `PASS` | 1.6s | Exited 0 in 1.6s |
| Stage 1: Automated Baseline | **Feature check: headless --features camera** | `PASS` | 5.7s | Exited 0 in 5.7s |
| Stage 1: Automated Baseline | **Feature check: --features ttf-font,tracing** | `PASS` | 11.0s | Exited 0 in 11.0s |
| Stage 1: Automated Baseline | **Feature test: --features turbojpeg** | `PASS` | 21.6s | Exited 0 in 21.6s |
| Stage 1: Automated Baseline | **Example: custom_backend_demo** | `PASS` | 2.0s | Exited 0 in 2.0s |
| Stage 1: Automated Baseline | **Example: cancel_timeout_rollback_demo** | `PASS` | 0.3s | Exited 0 in 0.3s |
| Stage 1: Automated Baseline | **Example: colorimetry_and_limits_demo** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 1: Automated Baseline | **Example: simulation_demo** | `PASS` | 0.5s | Exited 0 in 0.5s |
| Stage 1: Automated Baseline | **Rustdoc strict gate (-D warnings)** | `PASS` | 1.0s | Exited 0 in 1.0s |
| Stage 2: Hardware Probes | **Camera device enumeration (list_devices)** | `PASS` | 0.0s | Discovered 2 capture-capable camera(s) |
| Stage 2: Hardware Probes | **rustcv-doctor (--no-capture)** | `PASS` | 11.3s | Exited 0 in 11.3s |
| Stage 2: Hardware Probes | **rustcv-doctor 3s probe (USB2.0 FHD UVC WebCam)** | `PASS` | 3.7s | Negotiated Mode: 640x480 @ 30 fps (NV12) ; Frames Dropped: 0 ; Effective FPS: 29.61 ; Frame Interval: min=27.72ms avg=33.41ms p95=48.20ms p99=49.83ms max=49.83ms |
| Stage 2: Hardware Probes | **rustcv-doctor 720p --max-fps 5s soak (USB2.0 FHD UVC WebCam)** | `PASS` | 5.5s | Negotiated Mode: 1280x720 @ 30 fps (NV12) ; Frames Dropped: 0 ; Effective FPS: 28.73 ; Frame Interval: min=30.03ms avg=33.33ms p95=47.74ms p99=48.56ms max=48.60ms |
| Stage 2: Hardware Probes | **CameraControls synchronous probe** | `PASS` | 0.8s | Exited 0 in 0.8s |
| Stage 3: Interactive Hardware | **Live preview & 480p<->720p hot-reload (USB2.0 FHD UVC WebCam)** | `PASS` | 29.8s | 524 frames, ~31.3 fps, hot-reloads ok=20/fail=0 |
| Stage 3: Interactive Hardware | **Live preview & 480p<->720p hot-reload (OsmoPocket4)** | `PASS` | 63.3s | 1459 frames, ~30.1 fps, hot-reloads ok=19/fail=0 |
| Stage 3: Interactive Hardware | **USB hot-unplug & replug auto-recovery (OsmoPocket4)** | `PASS` | 62.8s | Disconnect detected in 6 ms; replug detected in 15297 ms; resumed 553 frames (29.9 fps) |
| Stage 3: Interactive Hardware | **Multi-camera open_by_id switching (built-in + USB)** | `PASS` | 2.2s | 2/2 cameras opened and captured 20 frames cleanly |
| Stage 3: Interactive Hardware | **OS camera permission pre-flight check** | `PASS` | 0.0s | Pre-flight status verified as Granted (toggle test not requested) |

## 4. Captured Command Logs & Telemetry

<details>
<summary>[PASS] Stage 1: Automated Baseline — Workspace unit, Golden Reference & zero-alloc tests (19.3s)</summary>

Command: `cargo test --workspace`

```text
... (245 earlier lines omitted) ...
   Compiling num-traits v0.2.19
   Compiling adler2 v2.0.1
   Compiling cc v1.2.54
   Compiling bitflags v2.10.0
   Compiling plotters-svg v0.3.7
   Compiling zune-core v0.5.6
   Compiling pxfm v0.2.3
   Compiling bytemuck v1.24.0
   Compiling byteorder-lite v0.1.0
   Compiling miniz_oxide v0.8.9
   Compiling fdeflate v0.3.7
   Compiling zune-jpeg v0.5.19
   Compiling winapi-util v0.1.11
   Compiling same-file v1.0.6
   Compiling walkdir v2.5.0
   Compiling regex-automata v0.4.13
   Compiling flate2 v1.1.8
   Compiling syn v2.0.114
   Compiling crossbeam-deque v0.8.6
   Compiling plotters v0.3.7
   Compiling png v0.18.1
   Compiling page_size v0.6.0
   Compiling minifb v0.28.0
   Compiling alloca v0.4.0
   Compiling rayon v1.11.0
   Compiling criterion-plot v0.8.2
   Compiling clap v4.6.0
   Compiling regex v1.12.2
   Compiling moxcms v0.8.2
   Compiling windows-interface v0.59.3
   Compiling windows-implement v0.60.2
   Compiling thiserror-impl v2.0.18
   Compiling zerocopy-derive v0.8.35
   Compiling serde_derive v1.0.228
   Compiling jpeg-decoder v0.3.2
   Compiling windows-core v0.62.2
   Compiling windows-future v0.3.2
   Compiling windows-collections v0.3.2
   Compiling windows-numerics v0.3.1
   Compiling windows v0.62.2
   Compiling image v0.25.10
   Compiling tinytemplate v1.2.1
   Compiling half v2.7.1
   Compiling ciborium-ll v0.2.2
   Compiling ciborium v0.2.2
   Compiling criterion v0.8.2
   Compiling rustcv-simulation v0.4.0 (<WORKSPACE>\rustcv-simulation)
   Compiling rustcv v0.4.0 (<WORKSPACE>\rustcv)
   Compiling rustcv-doctor v0.4.0 (<WORKSPACE>\rustcv-doctor)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 18.42s
     Running unittests src\lib.rs (target\debug\build\rustcv/eb806a1c568f6c92\out\rustcv-eb806a1c568f6c92.exe)
     Running tests\golden_imgproc.rs (target\debug\build\rustcv/5b5c136cb8877056\out\golden_imgproc-5b5c136cb8877056.exe)
     Running tests\zero_alloc.rs (target\debug\build\rustcv/135b12faf227c4bd\out\zero_alloc-135b12faf227c4bd.exe)
     Running unittests src\lib.rs (target\debug\build\rustcv-camera/865576eec2145dca\out\rustcv_camera-865576eec2145dca.exe)
     Running tests\vivid_v4l2.rs (target\debug\build\rustcv-camera/d973becc9844c507\out\vivid_v4l2-d973becc9844c507.exe)
     Running unittests src\main.rs (target\debug\build\rustcv-doctor/aee596d2c5f63a66\out\rustcv_doctor-aee596d2c5f63a66.exe)
     Running unittests src\lib.rs (target\debug\build\rustcv-simulation/0f582c937236c8c6\out\rustcv_simulation-0f582c937236c8c6.exe)
   Doc-tests rustcv
   Doc-tests rustcv_camera
   Doc-tests rustcv_simulation
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --no-default-features (1.6s)</summary>

Command: `cargo check -p rustcv --no-default-features`

```text
   Compiling syn v2.0.114
   Compiling thiserror-impl v2.0.18
    Checking thiserror v2.0.18
    Checking rustcv v0.4.0 (<WORKSPACE>\rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.61s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: headless --features camera (5.7s)</summary>

Command: `cargo check -p rustcv --no-default-features --features camera`

```text
    Checking windows-link v0.2.1
    Checking either v1.15.0
    Checking crossbeam-utils v0.8.21
    Checking thiserror v2.0.18
    Checking windows-result v0.4.1
    Checking windows-strings v0.5.1
    Checking windows-threading v0.2.1
    Checking windows-core v0.62.2
    Checking crossbeam-epoch v0.9.21
    Checking crossbeam-deque v0.8.6
    Checking windows-future v0.3.2
    Checking windows-numerics v0.3.1
    Checking windows-collections v0.3.2
    Checking rayon-core v1.13.0
    Checking windows v0.62.2
    Checking rayon v1.11.0
    Checking jpeg-decoder v0.3.2
    Checking rustcv-camera v0.4.0 (<WORKSPACE>\rustcv-camera)
    Checking rustcv v0.4.0 (<WORKSPACE>\rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 5.65s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --features ttf-font,tracing (11.0s)</summary>

Command: `cargo check -p rustcv --features ttf-font,tracing`

```text
 Downloading crates ...
  Downloaded ab_glyph v0.2.33
  Downloaded owned_ttf_parser v0.25.3
  Downloaded ab_glyph_rasterizer v0.1.10
  Downloaded pin-project-lite v0.2.19
  Downloaded tracing v0.1.45
  Downloaded tracing-core v0.1.37
  Downloaded tracing-attributes v0.1.32
  Downloaded ttf-parser v0.25.1
    Checking simd-adler32 v0.3.8
    Checking adler2 v2.0.1
    Checking cfg-if v1.0.4
   Compiling winapi v0.3.9
    Checking zune-core v0.5.6
    Checking pin-project-lite v0.2.19
   Compiling rustcv-camera v0.4.0 (<WORKSPACE>\rustcv-camera)
    Checking pxfm v0.2.3
    Checking bitflags v2.10.0
    Checking tracing-core v0.1.37
    Checking ttf-parser v0.25.1
    Checking bytemuck v1.24.0
    Checking byteorder-lite v0.1.0
    Checking ab_glyph_rasterizer v0.1.10
    Checking raw-window-handle v0.6.2
   Compiling syn v3.0.10
    Checking num-traits v0.2.19
    Checking crc32fast v1.5.0
    Checking miniz_oxide v0.8.9
    Checking fdeflate v0.3.7
    Checking zune-jpeg v0.5.19
    Checking flate2 v1.1.8
    Checking png v0.18.1
    Checking moxcms v0.8.2
    Checking owned_ttf_parser v0.25.3
    Checking minifb v0.28.0
    Checking ab_glyph v0.2.33
   Compiling tracing-attributes v0.1.32
    Checking image v0.25.10
    Checking tracing v0.1.45
    Checking rustcv v0.4.0 (<WORKSPACE>\rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 11.00s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --features turbojpeg (21.6s)</summary>

Command: `cargo test -p rustcv-camera --features turbojpeg`

```text
... (22 earlier lines omitted) ...
test hal::tests::cancel_handle_invokes_registered_wakers_and_resets ... ok
test mat::tests::try_resize_reuses_capacity_and_rejects_overflow_without_corrupting_state ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_60_selects_mjpeg_at_30 ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_30_selects_mjpeg_over_10fps_yuyv ... ok
test negotiate::tests::issue_11_chicony_640x480_at_30_prefers_yuyv_without_turbojpeg ... ok
test negotiate::tests::issue_11_chicony_1280x720_max_fps_selects_mjpeg_at_30 ... ok
test negotiate::tests::issue_11_explicit_yuyv_at_1280x720_is_strictly_respected ... ok
test negotiate::tests::ntsc_fractional_fps_is_not_truncated_and_ties_fairly_with_30fps ... ok
test negotiate::tests::missing_explicit_format_returns_format_not_supported ... ok
test negotiate::tests::issue_11_wed_camera_1920x1080_at_30_selects_mjpeg_over_5fps_yuyv ... ok
test negotiate::tests::resolution_match_always_dominates_fps_and_format_penalty ... ok
test negotiate::tests::stepwise_dimension_clamping_aligns_to_step ... ok
test negotiate::tests::turbojpeg_tie_breaks_toward_mjpeg_below_60fps_and_uncompressed_at_60fps ... ok
test pixel_format::tests::fourcc_roundtrip ... ok
test pixel_format::tests::unknown_fourcc_preserved ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok

test result: ok. 40 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera\src\config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera\src\lib.rs - (line 20) - compile ... ok
test rustcv-camera\src\lib.rs - (line 8) - compile ... ok
test rustcv-camera\src\camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s

   Compiling anyhow v1.0.105
   Compiling libc v0.2.192
   Compiling pkg-config v0.3.32
   Compiling thiserror v1.0.69
   Compiling cmake v0.1.57
   Compiling gcd v2.3.0
   Compiling rustcv-camera v0.4.0 (<WORKSPACE>\rustcv-camera)
   Compiling thiserror-impl v1.0.69
   Compiling turbojpeg-sys v1.1.1
   Compiling turbojpeg v1.4.0
warning: unused dependency `jpeg-decoder`
  --> rustcv-camera\Cargo.toml:22:1
   |
22 | jpeg-decoder = "0.3"
   | ^^^^^^^^^^^^
   |
   = note: `cargo::unused_dependencies` is set to `warn` by default
help: consider removing the dependency on `jpeg-decoder`
warning: `rustcv-camera` (manifest) generated 1 warning
    Finished `test` profile [unoptimized + debuginfo] target(s) in 21.26s
     Running unittests src\lib.rs (target\debug\build\rustcv-camera/1ca9b49b93c283af\out\rustcv_camera-1ca9b49b93c283af.exe)
     Running tests\vivid_v4l2.rs (target\debug\build\rustcv-camera/8178cbf9e9cef9a9\out\vivid_v4l2-8178cbf9e9cef9a9.exe)
   Doc-tests rustcv_camera
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: custom_backend_demo (2.0s)</summary>

Command: `cargo run --example custom_backend_demo -p rustcv`

```text
=== RustCV: Custom CameraBackend HAL & Heterogeneous Multi-Camera Demo ===
[Static HAL]  64x48 Bgr24 seq=1 clock=HardwareSync sensor_ts=0us host_ts=1us exp=Some(8333)us gain=Some(1.5)
[Dynamic #0]  32x24 Bgr24 clock=HardwareSync bytes=2304
[Dynamic #1]  32x24 Yuyv clock=StreamRelative bytes=1536
All custom CameraBackend HAL checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.89s
     Running `target\debug\examples\custom_backend_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: cancel_timeout_rollback_demo (0.3s)</summary>

Command: `cargo run --example cancel_timeout_rollback_demo -p rustcv`

```text
=== RustCV: Timeout, CancelHandle, StreamStats & Atomic Rollback Demo ===
[1/4 Timeout]  Returned expected error: camera error: frame capture timed out
[2/4 Stats]    delivered=2, dropped=3, decode_errors=0, last_seq=Some(5)
[3/4 Rollback] Rejected 9999x9999 (camera error: resolution not supported: 9999x9999); active size rolled back to 64x48 (opened=true)
[4/4 Cancel]   Unblocked read() cleanly: camera error: capture cancelled
All timeout, cancellation, telemetry, and rollback checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.16s
     Running `target\debug\examples\cancel_timeout_rollback_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: colorimetry_and_limits_demo (0.2s)</summary>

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
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.10s
     Running `target\debug\examples\colorimetry_and_limits_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simulation_demo (0.5s)</summary>

Command: `cargo run --example simulation_demo -p rustcv`

```text
=== RustCV: Hardware-Free Simulation Demo ===
Frame 1: 320x240 (step=960, bytes=230400)
Frame 2: buffer reused cleanly (zero reallocation)
Frame 3 (after hot-reload): 640x480
Saved and verified output image: <WORKSPACE>\rustcv\../target\example_outputs\simulation_demo\simulated_frame.png
All simulation pipeline checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.26s
     Running `target\debug\examples\simulation_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Rustdoc strict gate (-D warnings) (1.0s)</summary>

Command: `cargo doc --workspace --no-deps`

```text
 Documenting rustcv-camera v0.4.0 (<WORKSPACE>\rustcv-camera)
 Documenting rustcv-simulation v0.4.0 (<WORKSPACE>\rustcv-simulation)
 Documenting rustcv v0.4.0 (<WORKSPACE>\rustcv)
 Documenting rustcv-doctor v0.4.0 (<WORKSPACE>\rustcv-doctor)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.02s
   Generated <WORKSPACE>\target\doc\rustcv\index.html and 3 other files
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — Camera device enumeration (list_devices) (0.0s)</summary>

Command: `Camera::list_devices()`

```text
[0] USB2.0 FHD UVC WebCam | id=\\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global | bus=n/a | modes=27
[1] OsmoPocket4 | id=\\?\usb#vid_2ca3&pid_0023&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global | bus=n/a | modes=36
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor (--no-capture) (11.3s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --no-capture`

```text
... (3 earlier lines omitted) ...
OS / Arch:         windows / x86_64
Capture Backend:   Windows Media Foundation (MSMF)
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  2
  [0] USB2.0 FHD UVC WebCam
      ID:       \\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    27 advertised
        - 1920x1080 NV12 (30..=30 fps)
        - 1920x1080 MJPG (30..=30 fps)
        - 1600x1200 NV12 (30..=30 fps)
        - 1600x1200 MJPG (30..=30 fps)
        - 1280x720  NV12 (30..=30 fps)
        - 1280x720  MJPG (30..=30 fps)
        -  800x600  NV12 (30..=30 fps)
        -  800x600  MJPG (30..=30 fps)
        ... (19 more)
  [1] OsmoPocket4
      ID:       \\?\usb#vid_2ca3&pid_0023&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    36 advertised
        - 1920x1080 NV12 (30..=30 fps)
        - 1920x1080 MJPG (30..=30 fps)
        - 1920x1080 NV12 (25..=25 fps)
        - 1920x1080 MJPG (25..=25 fps)
        - 1920x1080 NV12 (24..=24 fps)
        - 1920x1080 MJPG (24..=24 fps)
        - 1080x1920 NV12 (30..=30 fps)
        - 1080x1920 MJPG (30..=30 fps)
        ... (28 more)

Capture probe skipped (--no-capture or --duration 0).
   Compiling proc-macro2 v1.0.106
   Compiling quote v1.0.44
   Compiling unicode-ident v1.0.22
   Compiling windows-link v0.2.1
   Compiling crossbeam-utils v0.8.21
   Compiling crossbeam-epoch v0.9.21
   Compiling rayon-core v1.13.0
   Compiling thiserror v2.0.18
   Compiling either v1.15.0
   Compiling rustcv-camera v0.4.0 (<WORKSPACE>\rustcv-camera)
   Compiling windows-result v0.4.1
   Compiling windows-strings v0.5.1
   Compiling windows-threading v0.2.1
   Compiling syn v2.0.114
   Compiling crossbeam-deque v0.8.6
   Compiling rayon v1.11.0
   Compiling windows-implement v0.60.2
   Compiling windows-interface v0.59.3
   Compiling thiserror-impl v2.0.18
   Compiling windows-core v0.62.2
   Compiling jpeg-decoder v0.3.2
   Compiling windows-collections v0.3.2
   Compiling windows-future v0.3.2
   Compiling windows-numerics v0.3.1
   Compiling windows v0.62.2
   Compiling rustcv-doctor v0.4.0 (<WORKSPACE>\rustcv-doctor)
    Finished `release` profile [optimized] target(s) in 11.07s
     Running `target\release\rustcv-doctor.exe --no-capture`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 3s probe (USB2.0 FHD UVC WebCam) (3.7s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device \\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global --duration 3`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         windows / x86_64
Capture Backend:   Windows Media Foundation (MSMF)
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  2
  [0] USB2.0 FHD UVC WebCam
      ID:       \\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    27 advertised
        - 1920x1080 NV12 (30..=30 fps)
        - 1920x1080 MJPG (30..=30 fps)
        - 1600x1200 NV12 (30..=30 fps)
        - 1600x1200 MJPG (30..=30 fps)
        - 1280x720  NV12 (30..=30 fps)
        - 1280x720  MJPG (30..=30 fps)
        -  800x600  NV12 (30..=30 fps)
        -  800x600  MJPG (30..=30 fps)
        ... (19 more)
  [1] OsmoPocket4
      ID:       \\?\usb#vid_2ca3&pid_0023&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    36 advertised
        - 1920x1080 NV12 (30..=30 fps)
        - 1920x1080 MJPG (30..=30 fps)
        - 1920x1080 NV12 (25..=25 fps)
        - 1920x1080 MJPG (25..=25 fps)
        - 1920x1080 NV12 (24..=24 fps)
        - 1920x1080 MJPG (24..=24 fps)
        - 1080x1920 NV12 (30..=30 fps)
        - 1080x1920 MJPG (30..=30 fps)
        ... (28 more)

--- Live Capture Probe (3s) on '\\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global' ---
Negotiated Mode:   640x480 @ 30 fps (NV12)
Controls Probe:
  auto_exposure:   Ok(true)
  exposure_us:     Ok(15625)
  gain:            Ok(0.5)

Results:
  Elapsed:         3.01 s
  Frames Delivered:89
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   29.61
  Frame Interval:  min=27.72ms  avg=33.41ms  p95=48.20ms  p99=49.83ms  max=49.83ms
    Finished `release` profile [optimized] target(s) in 0.07s
     Running `target\release\rustcv-doctor.exe --device \\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global --duration 3`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 720p --max-fps 5s soak (USB2.0 FHD UVC WebCam) (5.5s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device \\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global --width 1280 --height 720 --max-fps --duration 5`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         windows / x86_64
Capture Backend:   Windows Media Foundation (MSMF)
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  2
  [0] USB2.0 FHD UVC WebCam
      ID:       \\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    27 advertised
        - 1920x1080 NV12 (30..=30 fps)
        - 1920x1080 MJPG (30..=30 fps)
        - 1600x1200 NV12 (30..=30 fps)
        - 1600x1200 MJPG (30..=30 fps)
        - 1280x720  NV12 (30..=30 fps)
        - 1280x720  MJPG (30..=30 fps)
        -  800x600  NV12 (30..=30 fps)
        -  800x600  MJPG (30..=30 fps)
        ... (19 more)
  [1] OsmoPocket4
      ID:       \\?\usb#vid_2ca3&pid_0023&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    36 advertised
        - 1920x1080 NV12 (30..=30 fps)
        - 1920x1080 MJPG (30..=30 fps)
        - 1920x1080 NV12 (25..=25 fps)
        - 1920x1080 MJPG (25..=25 fps)
        - 1920x1080 NV12 (24..=24 fps)
        - 1920x1080 MJPG (24..=24 fps)
        - 1080x1920 NV12 (30..=30 fps)
        - 1080x1920 MJPG (30..=30 fps)
        ... (28 more)

--- Live Capture Probe (5s) on '\\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global' ---
Negotiated Mode:   1280x720 @ 30 fps (NV12)
Controls Probe:
  auto_exposure:   Ok(true)
  exposure_us:     Ok(15625)
  gain:            Ok(0.5)

Results:
  Elapsed:         5.01 s
  Frames Delivered:144
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   28.73
  Frame Interval:  min=30.03ms  avg=33.33ms  p95=47.74ms  p99=48.56ms  max=48.60ms
    Finished `release` profile [optimized] target(s) in 0.07s
     Running `target\release\rustcv-doctor.exe --device \\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global --width 1280 --height 720 --max-fps --duration 5`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — CameraControls synchronous probe (0.8s)</summary>

Command: `cargo run --example camera_controls_demo -p rustcv`

```text
=== RustCV: Synchronous CameraControls Demo ===
Permission status: Granted
Opening [0] USB2.0 FHD UVC WebCam (id=\\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global)

1. Reading current control values:
  auto_exposure()     : Ok(true)
  exposure_us()       : Ok(15625)
  gain()              : Ok(0.5)

2. Probing manual/auto control setters (non-destructive):
  set_auto_exposure(true): Ok(())
  set_auto_focus(true): Unsupported (auto_focus: 找不到元素。 (0x80070490))
  set_auto_white_balance(true): Ok(())

CameraControls probe completed cleanly.
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.14s
     Running `target\debug\examples\camera_controls_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 480p<->720p hot-reload (USB2.0 FHD UVC WebCam) (29.8s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: USB2.0 FHD UVC WebCam (id=\\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global)
frames: 524
fps: 31.3
reloads_ok: 20
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 480p<->720p hot-reload (OsmoPocket4) (63.3s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: OsmoPocket4 (id=\\?\usb#vid_2ca3&pid_0023&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global)
frames: 1459
fps: 30.1
reloads_ok: 19
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — USB hot-unplug & replug auto-recovery (OsmoPocket4) (62.8s)</summary>

Command: `VideoCapture hot-unplug + hot-replug recovery`

```text
usb_camera: OsmoPocket4 (pre_id=\\?\usb#vid_2ca3&pid_0023&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global, post_id=\\?\usb#vid_2ca3&pid_0023&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global)
pre_unplug_frames: 171
disconnect_ms: 6
disconnect_reason: camera error: device disconnected: MSMF OnReadSample failed (HRESULT 0xc00d3ea2)
replug_detect_ms: 15297
recovered_frames: 553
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
[PASS] [0] USB2.0 FHD UVC WebCam (id=\\?\usb#vid_2b7e&pid_c705&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global): 640x480, 20 frames (17.2 fps)
[PASS] [1] OsmoPocket4 (id=\\?\usb#vid_2ca3&pid_0023&mi_00#<INSTANCE>#{e5323777-f976-4f5b-9b55-b94699c46e44}\global): 1920x1080, 20 frames (20.8 fps)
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
