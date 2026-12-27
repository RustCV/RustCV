# RustCV `v0.4.0` Hardware & QA Verification Report — `macos-x86_64`

![Verdict](https://img.shields.io/badge/verdict-PASS-brightgreen) ![Passed](https://img.shields.io/badge/passed-20-brightgreen) ![Failed](https://img.shields.io/badge/failed-0-lightgrey) ![Skipped](https://img.shields.io/badge/skipped-0-lightgrey)

## 1. Environment Fingerprint

| Property | Value |
| :--- | :--- |
| **Release** | `v0.4.0` |
| **Git Commit** | `851895a` (dirty working tree) |
| **Operating System** | macOS 13.7.8 (22H730, Darwin 22.6.0) |
| **Architecture / CPU** | `x86_64` — Intel(R) Core(TM) i7-7820HQ CPU @ 2.90GHz |
| **Rust Toolchain** | `rustc 1.99.0 (b940084d7 2026-09-28)` |
| **Camera Permission** | `Granted` |
| **Run Timestamp** | 2026-12-27 07:59:24 UTC |
| **Total Duration** | 204.6s |

## 2. Discovered Camera Hardware

| Index | Name | Bus Info | Modes | QA Role |
| :---: | :--- | :--- | :---: | :--- |
| 0 | FaceTime HD Camera (Built-in) | `UVC Camera VendorID_1452 ProductID_34304` | 2 | Primary (Built-in / Default) |
| 1 | OsmoPocket4 | `UVC Camera VendorID_11427 ProductID_35` | 4 | Detachable USB (Hot-Plug Target) |
| 2 | OBS Virtual Camera | `OBS Camera Extension` | 1 | Secondary |

## 3. Verification Results

| Stage | Check | Status | Duration | Summary |
| :--- | :--- | :---: | :---: | :--- |
| Stage 1: Automated Baseline | **Workspace unit, Golden Reference & zero-alloc tests** | `PASS` | 12.8s | Exited 0 in 12.8s |
| Stage 1: Automated Baseline | **Feature check: --no-default-features** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 1: Automated Baseline | **Feature check: headless --features camera** | `PASS` | 0.6s | Exited 0 in 0.6s |
| Stage 1: Automated Baseline | **Feature check: --features ttf-font,tracing** | `PASS` | 1.8s | Exited 0 in 1.8s |
| Stage 1: Automated Baseline | **Feature test: --features turbojpeg** | `PASS` | 4.0s | Exited 0 in 4.0s |
| Stage 1: Automated Baseline | **Example: custom_backend_demo** | `PASS` | 0.8s | Exited 0 in 0.8s |
| Stage 1: Automated Baseline | **Example: cancel_timeout_rollback_demo** | `PASS` | 0.8s | Exited 0 in 0.8s |
| Stage 1: Automated Baseline | **Example: colorimetry_and_limits_demo** | `PASS` | 0.8s | Exited 0 in 0.8s |
| Stage 1: Automated Baseline | **Example: simulation_demo** | `PASS` | 1.0s | Exited 0 in 1.0s |
| Stage 1: Automated Baseline | **Rustdoc strict gate (-D warnings)** | `PASS` | 1.0s | Exited 0 in 1.0s |
| Stage 2: Hardware Probes | **Camera device enumeration (list_devices)** | `PASS` | 0.0s | Discovered 3 capture-capable camera(s) |
| Stage 2: Hardware Probes | **rustcv-doctor (--no-capture)** | `PASS` | 5.2s | Exited 0 in 5.2s |
| Stage 2: Hardware Probes | **rustcv-doctor 3s probe (FaceTime HD Camera (Built-in))** | `PASS` | 4.5s | Negotiated Mode: 640x480 @ 30 fps (BGR4) ; Frames Dropped: 0 ; Effective FPS: 23.75 ; Frame Interval: min=0.62ms avg=31.62ms p95=37.77ms p99=59.45ms max=59.45ms |
| Stage 2: Hardware Probes | **rustcv-doctor 720p --max-fps 5s soak (FaceTime HD Camera (Built-in))** | `PASS` | 6.5s | Negotiated Mode: 1280x720 @ 30 fps (BGR4) ; Frames Dropped: 0 ; Effective FPS: 26.07 ; Frame Interval: min=1.58ms avg=32.40ms p95=44.94ms p99=55.87ms max=85.48ms |
| Stage 2: Hardware Probes | **CameraControls synchronous probe** | `PASS` | 1.8s | Exited 0 in 1.8s |
| Stage 3: Interactive Hardware | **Live preview & 480p<->720p hot-reload (FaceTime HD Camera (Built-in))** | `PASS` | 43.4s | 402 frames, ~30.1 fps, hot-reloads ok=20/fail=0 |
| Stage 3: Interactive Hardware | **Live preview & 480p<->720p hot-reload (OsmoPocket4)** | `PASS` | 38.7s | 861 frames, ~29.6 fps, hot-reloads ok=23/fail=0 |
| Stage 3: Interactive Hardware | **USB hot-unplug & replug auto-recovery (OsmoPocket4)** | `PASS` | 35.5s | Disconnect detected in 3001 ms; replug detected in 10094 ms; resumed 154 frames (22.9 fps) |
| Stage 3: Interactive Hardware | **Multi-camera open_by_id switching (built-in + USB)** | `PASS` | 3.3s | 3/3 cameras opened and captured 20 frames cleanly |
| Stage 3: Interactive Hardware | **OS camera permission pre-flight check** | `PASS` | 0.0s | Pre-flight status verified as Granted (toggle test not requested) |

## 4. Captured Command Logs & Telemetry

<details>
<summary>[PASS] Stage 1: Automated Baseline — Workspace unit, Golden Reference & zero-alloc tests (12.8s)</summary>

Command: `cargo test --workspace`

```text
... (161 earlier lines omitted) ...
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok

test result: ok. 41 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 2 tests
test tests::cli_parser_handles_defaults_and_flags ... ok
test tests::jitter_summary_computes_percentiles_accurately ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 3 tests
test tests::simulated_camera_rejects_odd_yuv_width_and_unsupported_formats_and_isolates_clone_cancel ... ok
test tests::simulated_camera_works_as_camera_backend ... ok
test tests::simulated_camera_generates_and_decodes_all_formats_with_padding ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera/src/config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
   Compiling rustcv-simulation v0.4.0 (<WORKSPACE>/rustcv-simulation)
   Compiling rustcv v0.4.0 (<WORKSPACE>/rustcv)
   Compiling rustcv-doctor v0.4.0 (<WORKSPACE>/rustcv-doctor)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 7.39s
     Running unittests src/lib.rs (target/debug/deps/rustcv-7e4e20e31e439a85)
     Running tests/golden_imgproc.rs (target/debug/deps/golden_imgproc-11c309dc370913f0)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-80826a54f8d0ed68)
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-be3a4e40cd2e0c43)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-ddaf9f9a309087a5)
     Running unittests src/main.rs (target/debug/deps/rustcv_doctor-a920e25aa36e5542)
     Running unittests src/lib.rs (target/debug/deps/rustcv_simulation-551bce052ebbbdf9)
   Doc-tests rustcv
   Doc-tests rustcv_camera
   Doc-tests rustcv_simulation
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --no-default-features (0.2s)</summary>

Command: `cargo check -p rustcv --no-default-features`

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.14s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: headless --features camera (0.6s)</summary>

Command: `cargo check -p rustcv --no-default-features --features camera`

```text
    Checking rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
    Checking rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.56s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --features ttf-font,tracing (1.8s)</summary>

Command: `cargo check -p rustcv --features ttf-font,tracing`

```text
   Compiling rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
    Checking rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.76s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --features turbojpeg (4.0s)</summary>

Command: `cargo test -p rustcv-camera --features turbojpeg`

```text
... (5 earlier lines omitted) ...
test decode::tests::bgra32_to_bgr_with_stride ... ok
test decode::tests::decode_frame_bgr24_strided_via_frame_api ... ok
test decode::tests::decode_limits_reject_oversized_frames_before_mutating_mat ... ok
test camera::tests::stats_track_delivered_and_dropped_frames_and_dynamic_dispatch_works ... ok
test decode::tests::mjpeg_missing_dht_repair_injects_annex_k_before_sos ... ok
test decode::tests::decode_frame_rejects_truncated_corrupt_and_extreme_frames_without_corrupting_mat ... ok
test decode::tests::nv12_to_bgr_white_and_black_with_stride ... ok
test decode::tests::rgb_to_bgr_swap ... ok
test decode::tests::yuyv_colorimetry_full_vs_limited_and_bt709_differ_accurately ... ok
test decode::tests::yuyv_to_bgr_basic ... ok
test decode::tests::yuyv_to_bgr_black ... ok
test decode::tests::yuyv_to_bgr_with_stride_padding ... ok
test hal::frame_slot::tests::always_latest_overwrites_and_counts_drops ... ok
test hal::tests::cancel_handle_invokes_registered_wakers_and_resets ... ok
test hal::tests::monotonic_clock_is_non_decreasing ... ok
test hal::tests::prunable_wakers_never_leak_or_double_fire ... ok
test mat::tests::try_resize_reuses_capacity_and_rejects_overflow_without_corrupting_state ... ok
test negotiate::tests::auto_selection_skips_undecodable_other_formats_even_with_higher_fps ... ok
test negotiate::tests::continuous_range_and_unknown_fps_fallback_work_cleanly ... ok
test negotiate::tests::equidistant_fps_miss_prefers_higher_fps_and_zero_fps_is_safe ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_30_selects_mjpeg_over_10fps_yuyv ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_60_selects_mjpeg_at_30 ... ok
test negotiate::tests::issue_11_chicony_1280x720_max_fps_selects_mjpeg_at_30 ... ok
test negotiate::tests::issue_11_chicony_640x480_at_30_prefers_yuyv_without_turbojpeg ... ok
test negotiate::tests::issue_11_explicit_yuyv_at_1280x720_is_strictly_respected ... ok
test negotiate::tests::issue_11_wed_camera_1920x1080_at_30_selects_mjpeg_over_5fps_yuyv ... ok
test negotiate::tests::missing_explicit_format_returns_format_not_supported ... ok
test negotiate::tests::ntsc_fractional_fps_is_not_truncated_and_ties_fairly_with_30fps ... ok
test negotiate::tests::resolution_match_always_dominates_fps_and_format_penalty ... ok
test negotiate::tests::stepwise_dimension_clamping_aligns_to_step ... ok
test negotiate::tests::turbojpeg_tie_breaks_toward_mjpeg_below_60fps_and_uncompressed_at_60fps ... ok
test pixel_format::tests::fourcc_roundtrip ... ok
test pixel_format::tests::unknown_fourcc_preserved ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok

test result: ok. 41 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera/src/config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.09s

   Compiling rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 2.55s
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-a1d368d78a41aef6)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-5208a2275e0e5e51)
   Doc-tests rustcv_camera
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: custom_backend_demo (0.8s)</summary>

Command: `cargo run --example custom_backend_demo -p rustcv`

```text
=== RustCV: Custom CameraBackend HAL & Heterogeneous Multi-Camera Demo ===
[Static HAL]  64x48 Bgr24 seq=1 clock=HardwareSync sensor_ts=0us host_ts=1us exp=Some(8333)us gain=Some(1.5)
[Dynamic #0]  32x24 Bgr24 clock=HardwareSync bytes=2304
[Dynamic #1]  32x24 Yuyv clock=StreamRelative bytes=1536
All custom CameraBackend HAL checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.20s
     Running `target/debug/examples/custom_backend_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: cancel_timeout_rollback_demo (0.8s)</summary>

Command: `cargo run --example cancel_timeout_rollback_demo -p rustcv`

```text
=== RustCV: Timeout, CancelHandle, StreamStats & Atomic Rollback Demo ===
[1/4 Timeout]  Returned expected error: camera error: frame capture timed out
[2/4 Stats]    delivered=2, dropped=3, decode_errors=0, last_seq=Some(5)
[3/4 Rollback] Rejected 9999x9999 (camera error: resolution not supported: 9999x9999); active size rolled back to 64x48 (opened=true)
[4/4 Cancel]   Unblocked read() cleanly: camera error: capture cancelled
All timeout, cancellation, telemetry, and rollback checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.11s
     Running `target/debug/examples/cancel_timeout_rollback_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: colorimetry_and_limits_demo (0.8s)</summary>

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
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.14s
     Running `target/debug/examples/colorimetry_and_limits_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simulation_demo (1.0s)</summary>

Command: `cargo run --example simulation_demo -p rustcv`

```text
=== RustCV: Hardware-Free Simulation Demo ===
Frame 1: 320x240 (step=960, bytes=230400)
Frame 2: buffer reused cleanly (zero reallocation)
Frame 3 (after hot-reload): 640x480
Saved and verified output image: <WORKSPACE>/rustcv/../target/example_outputs/simulation_demo/simulated_frame.png
All simulation pipeline checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.12s
     Running `target/debug/examples/simulation_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Rustdoc strict gate (-D warnings) (1.0s)</summary>

Command: `cargo doc --workspace --no-deps`

```text
 Documenting rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
 Documenting rustcv-simulation v0.4.0 (<WORKSPACE>/rustcv-simulation)
 Documenting rustcv-doctor v0.4.0 (<WORKSPACE>/rustcv-doctor)
 Documenting rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.95s
   Generated <WORKSPACE>/target/doc/rustcv/index.html and 3 other files
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — Camera device enumeration (list_devices) (0.0s)</summary>

Command: `Camera::list_devices()`

```text
[0] FaceTime HD Camera (Built-in) | id=0x1420000005ac8600 | bus=UVC Camera VendorID_1452 ProductID_34304 | modes=2
[1] OsmoPocket4 | id=0x146000002ca30023 | bus=UVC Camera VendorID_11427 ProductID_35 | modes=4
[2] OBS Virtual Camera | id=7626645E-4425-469E-9D8B-97E0FA59AC75 | bus=OBS Camera Extension | modes=1
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor (--no-capture) (5.2s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --no-capture`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         macos / x86_64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] FaceTime HD Camera (Built-in)
      ID:       0x1420000005ac8600
      Bus Info: UVC Camera VendorID_1452 ProductID_34304
      Modes:    2 advertised
        -  640x480  BGR4 (1..=30 fps)
        - 1280x720  BGR4 (1..=30 fps)
  [1] OsmoPocket4
      ID:       0x146000002ca30023
      Bus Info: UVC Camera VendorID_11427 ProductID_35
      Modes:    4 advertised
        - 1080x1920 BGR4 (24..=30 fps)
        - 1728x3072 BGR4 (24..=30 fps)
        - 1920x1080 BGR4 (24..=30 fps)
        - 3840x2160 BGR4 (24..=30 fps)
  [2] OBS Virtual Camera
      ID:       7626645E-4425-469E-9D8B-97E0FA59AC75
      Bus Info: OBS Camera Extension
      Modes:    1 advertised
        - 1920x1080 BGR4 (60..=60 fps)

Capture probe skipped (--no-capture or --duration 0).
   Compiling rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
   Compiling rustcv-doctor v0.4.0 (<WORKSPACE>/rustcv-doctor)
    Finished `release` profile [optimized] target(s) in 4.35s
     Running `target/release/rustcv-doctor --no-capture`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 3s probe (FaceTime HD Camera (Built-in)) (4.5s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device 0x1420000005ac8600 --duration 3`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         macos / x86_64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] FaceTime HD Camera (Built-in)
      ID:       0x1420000005ac8600
      Bus Info: UVC Camera VendorID_1452 ProductID_34304
      Modes:    2 advertised
        -  640x480  BGR4 (1..=30 fps)
        - 1280x720  BGR4 (1..=30 fps)
  [1] OsmoPocket4
      ID:       0x146000002ca30023
      Bus Info: UVC Camera VendorID_11427 ProductID_35
      Modes:    4 advertised
        - 1080x1920 BGR4 (24..=30 fps)
        - 1728x3072 BGR4 (24..=30 fps)
        - 1920x1080 BGR4 (24..=30 fps)
        - 3840x2160 BGR4 (24..=30 fps)
  [2] OBS Virtual Camera
      ID:       7626645E-4425-469E-9D8B-97E0FA59AC75
      Bus Info: OBS Camera Extension
      Modes:    1 advertised
        - 1920x1080 BGR4 (60..=60 fps)

--- Live Capture Probe (3s) on '0x1420000005ac8600' ---
Negotiated Mode:   640x480 @ 30 fps (BGR4)
Controls Probe:
  auto_exposure:   Ok(false)
  exposure_us:     Err(ControlNotSupported("exposure_us is not supported by this AVFoundation device"))
  gain:            Err(ControlNotSupported("gain query is not supported by this backend"))

Results:
  Elapsed:         3.03 s
  Frames Delivered:72
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   23.75
  Frame Interval:  min=0.62ms  avg=31.62ms  p95=37.77ms  p99=59.45ms  max=59.45ms
    Finished `release` profile [optimized] target(s) in 0.07s
     Running `target/release/rustcv-doctor --device 0x1420000005ac8600 --duration 3`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 720p --max-fps 5s soak (FaceTime HD Camera (Built-in)) (6.5s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device 0x1420000005ac8600 --width 1280 --height 720 --max-fps --duration 5`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         macos / x86_64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] FaceTime HD Camera (Built-in)
      ID:       0x1420000005ac8600
      Bus Info: UVC Camera VendorID_1452 ProductID_34304
      Modes:    2 advertised
        -  640x480  BGR4 (1..=30 fps)
        - 1280x720  BGR4 (1..=30 fps)
  [1] OsmoPocket4
      ID:       0x146000002ca30023
      Bus Info: UVC Camera VendorID_11427 ProductID_35
      Modes:    4 advertised
        - 1080x1920 BGR4 (24..=30 fps)
        - 1728x3072 BGR4 (24..=30 fps)
        - 1920x1080 BGR4 (24..=30 fps)
        - 3840x2160 BGR4 (24..=30 fps)
  [2] OBS Virtual Camera
      ID:       7626645E-4425-469E-9D8B-97E0FA59AC75
      Bus Info: OBS Camera Extension
      Modes:    1 advertised
        - 1920x1080 BGR4 (60..=60 fps)

--- Live Capture Probe (5s) on '0x1420000005ac8600' ---
Negotiated Mode:   1280x720 @ 30 fps (BGR4)
Controls Probe:
  auto_exposure:   Ok(false)
  exposure_us:     Err(ControlNotSupported("exposure_us is not supported by this AVFoundation device"))
  gain:            Err(ControlNotSupported("gain query is not supported by this backend"))

Results:
  Elapsed:         5.02 s
  Frames Delivered:131
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   26.07
  Frame Interval:  min=1.58ms  avg=32.40ms  p95=44.94ms  p99=55.87ms  max=85.48ms
    Finished `release` profile [optimized] target(s) in 0.10s
     Running `target/release/rustcv-doctor --device 0x1420000005ac8600 --width 1280 --height 720 --max-fps --duration 5`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — CameraControls synchronous probe (1.8s)</summary>

Command: `cargo run --example camera_controls_demo -p rustcv`

```text
=== RustCV: Synchronous CameraControls Demo ===
Permission status: Granted
Opening [0] FaceTime HD Camera (Built-in) (id=0x1420000005ac8600)

1. Reading current control values:
  auto_exposure()     : Ok(false)
  exposure_us()       : Unsupported (exposure_us is not supported by this AVFoundation device)
  gain()              : Unsupported (gain query is not supported by this backend)

2. Probing manual/auto control setters (non-destructive):
  set_auto_exposure(true): Ok(())
  set_auto_focus(true): Unsupported (auto_focus is not supported by this AVFoundation device)
  set_auto_white_balance(true): Ok(())

CameraControls probe completed cleanly.
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.14s
     Running `target/debug/examples/camera_controls_demo`
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 480p<->720p hot-reload (FaceTime HD Camera (Built-in)) (43.4s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: FaceTime HD Camera (Built-in) (id=0x1420000005ac8600)
frames: 402
fps: 30.1
reloads_ok: 20
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 480p<->720p hot-reload (OsmoPocket4) (38.7s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: OsmoPocket4 (id=0x146000002ca30023)
frames: 861
fps: 29.6
reloads_ok: 23
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — USB hot-unplug & replug auto-recovery (OsmoPocket4) (35.5s)</summary>

Command: `VideoCapture hot-unplug + hot-replug recovery`

```text
usb_camera: OsmoPocket4 (pre_id=0x146000002ca30023, post_id=0x146000002ca30023)
pre_unplug_frames: 270
disconnect_ms: 3001
disconnect_reason: camera error: frame capture timed out
replug_detect_ms: 10094
recovered_frames: 154
recovered_fps: 22.9
phase2_subprocess_err: None
recover_err: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Multi-camera open_by_id switching (built-in + USB) (3.3s)</summary>

Command: `VideoCapture::open_by_id across all devices`

```text
[PASS] [0] FaceTime HD Camera (Built-in) (id=0x1420000005ac8600): 640x480, 20 frames (12.9 fps)
[PASS] [1] OsmoPocket4 (id=0x146000002ca30023): 640x480, 20 frames (32.3 fps)
[PASS] [2] OBS Virtual Camera (id=7626645E-4425-469E-9D8B-97E0FA59AC75): 640x480, 20 frames (47.6 fps)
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
