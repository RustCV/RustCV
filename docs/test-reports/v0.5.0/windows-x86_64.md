# RustCV `v0.5.0` Hardware & QA Verification Report — `windows-x86_64`

![Verdict](https://img.shields.io/badge/verdict-PASS-brightgreen) ![Passed](https://img.shields.io/badge/passed-30-brightgreen) ![Failed](https://img.shields.io/badge/failed-0-lightgrey) ![Skipped](https://img.shields.io/badge/skipped-1-lightgrey)

## 1. Environment Fingerprint

| Property | Value |
| :--- | :--- |
| **Release** | `v0.5.0` |
| **Git Commit** | `ab27d3c` (clean) |
| **Operating System** | Microsoft Windows [Version 10.0.26300.10251] |
| **Architecture / CPU** | `x86_64` — Intel64 Family 6 Model 198 Stepping 2, GenuineIntel |
| **SIMD Backend / Threads** | `avx2` (24 logical CPUs) |
| **Rust Toolchain** | `rustc 1.101.0 (4fe83d837 2026-12-22)` |
| **Camera Permission** | `Granted` |
| **Run Timestamp** | 2026-12-28 05:01:46 UTC |
| **Total Duration** | 230.1s |

## 2. Discovered Camera Hardware

| Index | Name | Bus Info | Modes | QA Role |
| :---: | :--- | :--- | :---: | :--- |
| 0 | USB2.0 FHD UVC WebCam | `n/a` | 27 | Primary (Built-in / Default) |
| 1 | Orbbec Gemini 335 Depth Camera | `n/a` | 54 | Secondary |
| 2 | Orbbec Gemini 335 RGB Camera | `n/a` | 99 | Detachable USB (Hot-Plug Target) |

## 3. Verification Results

| Stage | Check | Status | Duration | Summary |
| :--- | :--- | :---: | :---: | :--- |
| Stage 1: Automated Baseline | **Workspace unit, Golden Reference, SIMD & zero-alloc tests** | `PASS` | 13.0s | Exited 0 in 13.0s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features (pure core)** | `PASS` | 6.4s | Exited 0 in 6.4s |
| Stage 1: Automated Baseline | **Feature check: headless --features camera** | `PASS` | 0.9s | Exited 0 in 0.9s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features --features parallel,ndarray** | `PASS` | 8.7s | Exited 0 in 8.7s |
| Stage 1: Automated Baseline | **SIMD bit-exact parity (rustcv::simd)** | `PASS` | 0.4s | Exited 0 in 0.4s |
| Stage 1: Automated Baseline | **SIMD bit-exact parity (rustcv_camera::simd)** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Parallel bit-exact parity & 0-alloc gate (parallel,ndarray)** | `PASS` | 7.1s | Exited 0 in 7.1s |
| Stage 1: Automated Baseline | **Feature test: rustcv-camera --features parallel** | `PASS` | 2.0s | Exited 0 in 2.0s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features --features ttf-font** | `PASS` | 4.0s | Exited 0 in 4.0s |
| Stage 1: Automated Baseline | **Feature check: --features ttf-font,tracing,parallel,ndarray** | `PASS` | 3.0s | Exited 0 in 3.0s |
| Stage 1: Automated Baseline | **Feature test: --features turbojpeg** | `PASS` | 2.4s | Exited 0 in 2.4s |
| Stage 1: Automated Baseline | **Example: pyramid_hist_demo** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 1: Automated Baseline | **Example: simd_parallel_demo (--features parallel)** | `PASS` | 2.5s | Exited 0 in 2.5s |
| Stage 1: Automated Baseline | **Example: dlpack_blob_demo (--features parallel,ndarray)** | `PASS` | 0.3s | Exited 0 in 0.3s |
| Stage 1: Automated Baseline | **Example: custom_backend_demo** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Example: cancel_timeout_rollback_demo** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 1: Automated Baseline | **Example: colorimetry_and_limits_demo** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Example: simulation_demo** | `PASS` | 0.4s | Exited 0 in 0.4s |
| Stage 1: Automated Baseline | **Rustdoc strict gate (-D warnings)** | `PASS` | 1.3s | Exited 0 in 1.3s |
| Stage 1: Automated Baseline | **Website WASM (+simd128) size gate (< 60 KiB)** | `PASS` | 0.0s | 46182 B (45.10 KiB) < 61,440 B |
| Stage 1: Automated Baseline | **Supply-chain & license audit (cargo deny)** | `SKIP` | 0.0s | cargo-deny not installed in PATH |
| Stage 2: Hardware Probes | **Camera device enumeration (list_devices)** | `PASS` | 0.0s | Discovered 3 capture-capable camera(s) |
| Stage 2: Hardware Probes | **rustcv-doctor (--no-capture)** | `PASS` | 2.1s | Exited 0 in 2.1s |
| Stage 2: Hardware Probes | **rustcv-doctor 3s probe (USB2.0 FHD UVC WebCam)** | `PASS` | 3.7s | Negotiated Mode:   640x480 @ 30 fps (NV12) ; Frames Dropped:  0 ; Effective FPS:   29.58 ; Frame Interval:  min=20.44ms  avg=33.34ms  p95=47.92ms  p99=48.82ms  max=48.82ms |
| Stage 2: Hardware Probes | **rustcv-doctor 720p --max-fps parallel 5s soak (USB2.0 FHD UVC WebCam)** | `PASS` | 7.1s | Negotiated Mode:   1280x720 @ 30 fps (NV12) ; Frames Dropped:  0 ; Effective FPS:   28.72 ; Frame Interval:  min=28.25ms  avg=33.33ms  p95=48.48ms  p99=49.78ms  max=50.01ms |
| Stage 2: Hardware Probes | **CameraControls synchronous probe** | `PASS` | 0.6s | Exited 0 in 0.6s |
| Stage 3: Interactive Hardware | **Live preview & 640x480<->1280x720 hot-reload (USB2.0 FHD UVC WebCam)** | `PASS` | 54.2s | 1517 frames, ~29.8 fps, hot-reloads ok=5/fail=0 |
| Stage 3: Interactive Hardware | **Live preview & 640x480<->1280x720 hot-reload (Orbbec Gemini 335 RGB Camera)** | `PASS` | 31.7s | 1497 frames, ~60.6 fps, hot-reloads ok=10/fail=0 |
| Stage 3: Interactive Hardware | **USB hot-unplug & replug auto-recovery (Orbbec Gemini 335 RGB Camera)** | `PASS` | 45.2s | Disconnect detected in 30 ms; replug detected in 10977 ms; resumed 219 frames (27.9 fps) |
| Stage 3: Interactive Hardware | **Multi-camera open_by_id switching (built-in + USB)** | `PASS` | 2.5s | 2 passed, 1 skipped (IR/non-RGB), 0 failed out of 3 devices |
| Stage 3: Interactive Hardware | **OS camera permission pre-flight check** | `PASS` | 0.0s | Pre-flight status verified as Granted (toggle test not requested) |

## 4. Captured Command Logs & Telemetry

<details>
<summary>[PASS] Stage 1: Automated Baseline — Workspace unit, Golden Reference, SIMD & zero-alloc tests (13.0s)</summary>

Command: `cargo test --workspace`

```text
... (238 earlier lines omitted) ...

running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 2 tests
test tests::jitter_summary_computes_percentiles_accurately ... ok
test tests::cli_parser_handles_defaults_and_flags ... ok

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 3 tests
test tests::simulated_camera_rejects_odd_yuv_width_and_unsupported_formats_and_isolates_clone_cancel ... ok
test tests::simulated_camera_generates_and_decodes_all_formats_with_padding ... ok
test tests::simulated_camera_works_as_camera_backend ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera\src\config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera\src\lib.rs - (line 20) - compile ... ok
test rustcv-camera\src\lib.rs - (line 8) - compile ... ok
test rustcv-camera\src\camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Updating crates.io index
   Compiling rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
   Compiling rustcv-simulation v0.5.0 (<WORKSPACE>\rustcv-simulation)
   Compiling rustcv v0.5.0 (<WORKSPACE>\rustcv)
   Compiling rustcv-doctor v0.5.0 (<WORKSPACE>\rustcv-doctor)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 10.97s
     Running unittests src\lib.rs (target\debug\build\rustcv/ce15d9fcd8bf1e92\out\rustcv-ce15d9fcd8bf1e92.exe)
     Running tests\drawing_unit.rs (target\debug\build\rustcv/8e51f92f2e17fd0d\out\drawing_unit-8e51f92f2e17fd0d.exe)
     Running tests\golden_imgproc.rs (target\debug\build\rustcv/77dd3a8b5ecab5f0\out\golden_imgproc-77dd3a8b5ecab5f0.exe)
     Running tests\parallel_parity.rs (target\debug\build\rustcv/fcf13a9033f661dd\out\parallel_parity-fcf13a9033f661dd.exe)
     Running tests\resize_unit.rs (target\debug\build\rustcv/e6e4b0b73eee030b\out\resize_unit-e6e4b0b73eee030b.exe)
     Running tests\simd_parity.rs (target\debug\build\rustcv/a683dcddfe76bf8a\out\simd_parity-a683dcddfe76bf8a.exe)
     Running tests\warp_unit.rs (target\debug\build\rustcv/2447406ffef21a69\out\warp_unit-2447406ffef21a69.exe)
     Running tests\zero_alloc.rs (target\debug\build\rustcv/e492c1d02d168f34\out\zero_alloc-e492c1d02d168f34.exe)
     Running unittests src\lib.rs (target\debug\build\rustcv-camera/ae22eb9e8860911c\out\rustcv_camera-ae22eb9e8860911c.exe)
     Running tests\vivid_v4l2.rs (target\debug\build\rustcv-camera/78e892391f85dc45\out\vivid_v4l2-78e892391f85dc45.exe)
     Running unittests src\main.rs (target\debug\build\rustcv-doctor/a3a452d92dad6801\out\rustcv_doctor-a3a452d92dad6801.exe)
     Running unittests src\lib.rs (target\debug\build\rustcv-simulation/3f735a7bc64783fd\out\rustcv_simulation-3f735a7bc64783fd.exe)
   Doc-tests rustcv
   Doc-tests rustcv_camera
   Doc-tests rustcv_simulation
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features (pure core) (6.4s)</summary>

Command: `cargo test -p rustcv --no-default-features`

```text
... (119 earlier lines omitted) ...


running 8 tests
test identity_resize_strips_stride_and_preserves_colorimetry ... ok
test letterbox_info_inverse_mapping_and_clipping ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test into_variants_reuse_capacity_and_overwrite_stale_buffer_contents ... ok
test bilinear_preserves_uniform_images_exactly ... ok
test letterbox_landscape_portrait_square_odd_margins_and_all_channels ... ok
test nearest_matches_exact_reference_across_channels_dims_and_tiles ... ok
test bilinear_matches_f64_reference_across_channels_dims_and_tiles ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s


running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.31s


running 7 tests
test rotation_matrix_2d_conventions_and_fixed_point ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test warp_affine_subpixel_bilinear_and_1x1_boundary ... ok
test into_variants_reuse_allocation_and_propagate_color_metadata ... ok
test remap_padded_maps_non_finite_and_extreme_coords ... ok
test remap_fractional_bilinear_matches_f64_reference ... ok
test warp_affine_all_channels_strided_identity_translation_and_rotation ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling winapi v0.3.9
   Compiling rustcv v0.5.0 (<WORKSPACE>\rustcv)
   Compiling page_size v0.6.0
   Compiling criterion v0.8.2
    Finished `test` profile [unoptimized + debuginfo] target(s) in 5.02s
     Running unittests src\lib.rs (target\debug\build\rustcv/ad85d6a239104c7d\out\rustcv-ad85d6a239104c7d.exe)
     Running tests\drawing_unit.rs (target\debug\build\rustcv/4d4db574f0230b9c\out\drawing_unit-4d4db574f0230b9c.exe)
     Running tests\golden_imgproc.rs (target\debug\build\rustcv/2fd7e0945ad7a53c\out\golden_imgproc-2fd7e0945ad7a53c.exe)
     Running tests\parallel_parity.rs (target\debug\build\rustcv/c5f9fe824d840162\out\parallel_parity-c5f9fe824d840162.exe)
     Running tests\resize_unit.rs (target\debug\build\rustcv/90c4a5a4c55d2af5\out\resize_unit-90c4a5a4c55d2af5.exe)
     Running tests\simd_parity.rs (target\debug\build\rustcv/b024f13976af377b\out\simd_parity-b024f13976af377b.exe)
     Running tests\warp_unit.rs (target\debug\build\rustcv/5c0d60a5f5456e9a\out\warp_unit-5c0d60a5f5456e9a.exe)
     Running tests\zero_alloc.rs (target\debug\build\rustcv/7b4d170161eac117\out\zero_alloc-7b4d170161eac117.exe)
   Doc-tests rustcv
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: headless --features camera (0.9s)</summary>

Command: `cargo check -p rustcv --no-default-features --features camera`

```text
    Checking rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
    Checking rustcv v0.5.0 (<WORKSPACE>\rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.89s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features --features parallel,ndarray (8.7s)</summary>

Command: `cargo test -p rustcv --no-default-features --features parallel,ndarray`

```text
... (132 earlier lines omitted) ...

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s


running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.31s


running 7 tests
test rotation_matrix_2d_conventions_and_fixed_point ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test warp_affine_subpixel_bilinear_and_1x1_boundary ... ok
test into_variants_reuse_allocation_and_propagate_color_metadata ... ok
test remap_padded_maps_non_finite_and_extreme_coords ... ok
test remap_fractional_bilinear_matches_f64_reference ... ok
test warp_affine_all_channels_strided_identity_translation_and_rotation ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

 Downloading crates ...
  Downloaded rawpointer v0.2.1
  Downloaded matrixmultiply v0.3.11
  Downloaded num-complex v0.4.6
  Downloaded num-integer v0.1.47
  Downloaded ndarray v0.16.1
   Compiling num-traits v0.2.19
   Compiling matrixmultiply v0.3.11
   Compiling rawpointer v0.2.1
   Compiling num-integer v0.1.47
   Compiling num-complex v0.4.6
   Compiling plotters v0.3.7
   Compiling ndarray v0.16.1
   Compiling criterion v0.8.2
   Compiling rustcv v0.5.0 (<WORKSPACE>\rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 7.22s
     Running unittests src\lib.rs (target\debug\build\rustcv/b251394ced3c0880\out\rustcv-b251394ced3c0880.exe)
     Running tests\drawing_unit.rs (target\debug\build\rustcv/55b7c0246bcc6a21\out\drawing_unit-55b7c0246bcc6a21.exe)
     Running tests\golden_imgproc.rs (target\debug\build\rustcv/cac4028e10949c4e\out\golden_imgproc-cac4028e10949c4e.exe)
     Running tests\parallel_parity.rs (target\debug\build\rustcv/1722fa55e8be2de7\out\parallel_parity-1722fa55e8be2de7.exe)
     Running tests\resize_unit.rs (target\debug\build\rustcv/90f5c653a9371c56\out\resize_unit-90f5c653a9371c56.exe)
     Running tests\simd_parity.rs (target\debug\build\rustcv/ce03cd2cd2a12240\out\simd_parity-ce03cd2cd2a12240.exe)
     Running tests\warp_unit.rs (target\debug\build\rustcv/d82e589f5e46b843\out\warp_unit-d82e589f5e46b843.exe)
     Running tests\zero_alloc.rs (target\debug\build\rustcv/753a0d5f74a4562c\out\zero_alloc-753a0d5f74a4562c.exe)
   Doc-tests rustcv
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — SIMD bit-exact parity (rustcv::simd) (0.4s)</summary>

Command: `cargo test -p rustcv --test simd_parity`

```text

running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.30s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.07s
     Running tests\simd_parity.rs (target\debug\build\rustcv/a683dcddfe76bf8a\out\simd_parity-a683dcddfe76bf8a.exe)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — SIMD bit-exact parity (rustcv_camera::simd) (0.1s)</summary>

Command: `cargo test -p rustcv-camera simd::tests`

```text

running 3 tests
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.00s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.06s
     Running unittests src\lib.rs (target\debug\build\rustcv-camera/ae22eb9e8860911c\out\rustcv_camera-ae22eb9e8860911c.exe)
     Running tests\vivid_v4l2.rs (target\debug\build\rustcv-camera/78e892391f85dc45\out\vivid_v4l2-78e892391f85dc45.exe)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Parallel bit-exact parity & 0-alloc gate (parallel,ndarray) (7.1s)</summary>

Command: `cargo test -p rustcv --features parallel,ndarray --test parallel_parity --test zero_alloc`

```text

running 1 test
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.16s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s

   Compiling rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
   Compiling moxcms v0.8.2
   Compiling criterion v0.8.2
   Compiling rustcv-simulation v0.5.0 (<WORKSPACE>\rustcv-simulation)
   Compiling image v0.25.10
   Compiling rustcv v0.5.0 (<WORKSPACE>\rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 6.66s
     Running tests\parallel_parity.rs (target\debug\build\rustcv/663bd8b205bf8db8\out\parallel_parity-663bd8b205bf8db8.exe)
     Running tests\zero_alloc.rs (target\debug\build\rustcv/17ff536987adcef5\out\zero_alloc-17ff536987adcef5.exe)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: rustcv-camera --features parallel (2.0s)</summary>

Command: `cargo test -p rustcv-camera --features parallel`

```text
... (9 earlier lines omitted) ...
test decode::tests::rgb_to_bgr_swap ... ok
test hal::frame_slot::tests::always_latest_overwrites_and_counts_drops ... ok
test decode::tests::nv12_to_bgr_white_and_black_with_stride ... ok
test decode::tests::yuyv_to_bgr_basic ... ok
test decode::tests::yuyv_to_bgr_with_stride_padding ... ok
test decode::tests::decode_frame_rejects_truncated_corrupt_and_extreme_frames_without_corrupting_mat ... ok
test hal::tests::cancel_handle_invokes_registered_wakers_and_resets ... ok
test hal::tests::monotonic_clock_is_non_decreasing ... ok
test decode::tests::yuyv_to_bgr_black ... ok
test decode::tests::yuyv_colorimetry_full_vs_limited_and_bt709_differ_accurately ... ok
test negotiate::tests::continuous_range_and_unknown_fps_fallback_work_cleanly ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_30_selects_mjpeg_over_10fps_yuyv ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_60_selects_mjpeg_at_30 ... ok
test negotiate::tests::issue_11_chicony_1280x720_max_fps_selects_mjpeg_at_30 ... ok
test negotiate::tests::auto_selection_skips_undecodable_other_formats_even_with_higher_fps ... ok
test negotiate::tests::equidistant_fps_miss_prefers_higher_fps_and_zero_fps_is_safe ... ok
test negotiate::tests::issue_11_wed_camera_1920x1080_at_30_selects_mjpeg_over_5fps_yuyv ... ok
test mat::tests::try_resize_reuses_capacity_and_rejects_overflow_without_corrupting_state ... ok
test negotiate::tests::ntsc_fractional_fps_is_not_truncated_and_ties_fairly_with_30fps ... ok
test negotiate::tests::issue_11_chicony_640x480_at_30_prefers_yuyv_without_turbojpeg ... ok
test negotiate::tests::resolution_match_always_dominates_fps_and_format_penalty ... ok
test negotiate::tests::turbojpeg_tie_breaks_toward_mjpeg_below_60fps_and_uncompressed_at_60fps ... ok
test hal::tests::prunable_wakers_never_leak_or_double_fire ... ok
test negotiate::tests::issue_11_explicit_yuyv_at_1280x720_is_strictly_respected ... ok
test negotiate::tests::stepwise_dimension_clamping_aligns_to_step ... ok
test pixel_format::tests::fourcc_roundtrip ... ok
test negotiate::tests::missing_explicit_format_returns_format_not_supported ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test pixel_format::tests::unknown_fourcc_preserved ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test decode::tests::large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact ... ok
test decode::tests::odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy ... ok

test result: ok. 45 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera\src\config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera\src\lib.rs - (line 20) - compile ... ok
test rustcv-camera\src\lib.rs - (line 8) - compile ... ok
test rustcv-camera\src\camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s

   Compiling rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 1.67s
     Running unittests src\lib.rs (target\debug\build\rustcv-camera/8181d7b021dd2ae4\out\rustcv_camera-8181d7b021dd2ae4.exe)
     Running tests\vivid_v4l2.rs (target\debug\build\rustcv-camera/e937b9473aa4e381\out\vivid_v4l2-e937b9473aa4e381.exe)
   Doc-tests rustcv_camera
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features --features ttf-font (4.0s)</summary>

Command: `cargo test -p rustcv --no-default-features --features ttf-font --lib --test drawing_unit`

```text
... (42 earlier lines omitted) ...
test core::f16::tests::exhaustive_all_65536_f16_bit_patterns_roundtrip_via_f32 ... ok
test imgproc::filter::tests::box_blur_ksize_1_oversized_and_validation ... ok
test imgproc::filter::tests::rejects_empty_non_u8_and_wrong_channels ... ok
test imgproc::transform::tests::edge_case_dimensions_1x1_and_thin_strips ... ok
test imgproc::color::tests::dense_rgb_cube_bt601_and_hsv_match_f64_reference ... ok
test imgproc::hist::tests::validation_errors_preserve_hist_and_dst_and_reject_overflow ... ok
test imgproc::hist::tests::equalize_hist_matches_exact_cdf_reference_and_handles_edge_cases ... ok
test imgproc::filter::tests::gaussian_blur_all_channels_strided_and_tiny_dims ... ok
test imgproc::transform::tests::flip_rectangular_all_codes ... ok
test imgproc::filter::tests::threshold_otsu_constant_adjacent_and_symmetric_multimodal ... ok
test imgproc::filter::tests::canny_all_orientations_hysteresis_and_small_images ... ok
test imgproc::transform::tests::into_variants_reuse_dst_allocation ... ok
test imgproc::filter::tests::clahe_standard_zuiderveld_bounded_noise_no_outlier_flicker_and_expansion ... ok
test imgproc::transform::tests::rejects_empty_source ... ok
test imgproc::transform::tests::rotate_180_matches_flip_both_on_strided_input ... ok
test imgproc::transform::tests::rotate_rectangular_all_codes_and_four_rotations_identity ... ok
test imgproc::pyramid::tests::pyr_down_matches_exact_2d_reference_across_dims_channels_and_strides ... ok
test imgproc::warp::tests::warp_perspective_accepts_large_translation_and_4k_small_scale_homographies ... ok
test imgproc::pyramid::tests::pyr_down_and_pyr_up_preserve_constant_images_exactly ... ok
test imgproc::warp::tests::warp_perspective_all_channels_general_homography_and_horizon_guard ... ok
test imgproc::transform::tests::respects_padded_strides ... ok
test imgproc::warp::tests::warp_perspective_projective_scale_invariance_and_4k_unit_frobenius ... ok
test imgproc::hist::tests::calc_hist_counts_exact_bins_on_packed_strided_multichannel_and_roi ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test simd::tests::color_simd_kernels_match_scalar_bit_exact ... ok
test imgproc::transform::tests::supports_all_channels_and_element_types ... ok
test imgproc::pyramid::tests::pyr_into_reuses_buffers_and_preserves_dst_on_validation_errors ... ok
test imgproc::warp::tests::warp_perspective_bilinear_matches_f64_reference ... ok
test simd::tests::resize_gaussian_box_and_sobel_simd_kernels_match_scalar_bit_exact ... ok
test imgproc::pyramid::tests::pyr_up_matches_exact_2d_reference_across_dims_channels_and_strides ... ok
test core::tick_meter::tests::tick_meter_accumulates_intervals_and_resets_cleanly ... ok
test simd::tests::box_blur_u32_recip_is_exact_for_all_odd_k_up_to_255 ... ok
test imgproc::blob::tests::fused_blob_matches_reference_4pass_bit_exact_across_presets_layouts_and_types ... ok

test result: ok. 73 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.15s


running 11 tests
test circle_filled_and_stroked_gray_and_bgr ... ok
test drawing_ignores_chw_matrices_without_mutation ... ok
test drawing_on_strided_mats_preserves_trailing_padding_bytes ... ok
test polylines_open_and_closed ... ok
test out_of_bounds_huge_thickness_and_non_drawable_never_panic ... ok
test circle_small_radii_and_symmetry ... ok
test line_steep_reverse_and_1x1_canvas ... ok
test rectangle_stroked_and_filled_bgr_and_gray ... ok
test put_text_renders_mixed_ascii_on_bgr_and_gray ... ok
test ttf_font_rejects_invalid_bytes_and_missing_file ... ok
test line_horizontal_vertical_diagonal_and_thick ... ok

test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling ttf-parser v0.25.1
   Compiling ab_glyph_rasterizer v0.1.10
   Compiling owned_ttf_parser v0.25.3
   Compiling ab_glyph v0.2.33
   Compiling rustcv v0.5.0 (<WORKSPACE>\rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 3.65s
     Running unittests src\lib.rs (target\debug\build\rustcv/fb8c54f2432d2070\out\rustcv-fb8c54f2432d2070.exe)
     Running tests\drawing_unit.rs (target\debug\build\rustcv/1f6647f73ed2cef7\out\drawing_unit-1f6647f73ed2cef7.exe)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --features ttf-font,tracing,parallel,ndarray (3.0s)</summary>

Command: `cargo check -p rustcv --features ttf-font,tracing,parallel,ndarray`

```text
   Compiling rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
    Checking rawpointer v0.2.1
    Checking num-traits v0.2.19
    Checking matrixmultiply v0.3.11
    Checking num-complex v0.4.6
    Checking moxcms v0.8.2
    Checking num-integer v0.1.47
    Checking ndarray v0.16.1
    Checking image v0.25.10
    Checking rustcv v0.5.0 (<WORKSPACE>\rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 2.95s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --features turbojpeg (2.4s)</summary>

Command: `cargo test -p rustcv-camera --features turbojpeg`

```text
... (18 earlier lines omitted) ...
test decode::tests::yuyv_to_bgr_basic ... ok
test hal::frame_slot::tests::always_latest_overwrites_and_counts_drops ... ok
test mat::tests::try_resize_reuses_capacity_and_rejects_overflow_without_corrupting_state ... ok
test negotiate::tests::auto_selection_skips_undecodable_other_formats_even_with_higher_fps ... ok
test negotiate::tests::continuous_range_and_unknown_fps_fallback_work_cleanly ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_30_selects_mjpeg_over_10fps_yuyv ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_60_selects_mjpeg_at_30 ... ok
test negotiate::tests::equidistant_fps_miss_prefers_higher_fps_and_zero_fps_is_safe ... ok
test negotiate::tests::issue_11_wed_camera_1920x1080_at_30_selects_mjpeg_over_5fps_yuyv ... ok
test negotiate::tests::issue_11_chicony_1280x720_max_fps_selects_mjpeg_at_30 ... ok
test negotiate::tests::issue_11_chicony_640x480_at_30_prefers_yuyv_without_turbojpeg ... ok
test negotiate::tests::issue_11_explicit_yuyv_at_1280x720_is_strictly_respected ... ok
test negotiate::tests::missing_explicit_format_returns_format_not_supported ... ok
test negotiate::tests::ntsc_fractional_fps_is_not_truncated_and_ties_fairly_with_30fps ... ok
test negotiate::tests::resolution_match_always_dominates_fps_and_format_penalty ... ok
test negotiate::tests::stepwise_dimension_clamping_aligns_to_step ... ok
test negotiate::tests::turbojpeg_tie_breaks_toward_mjpeg_below_60fps_and_uncompressed_at_60fps ... ok
test pixel_format::tests::unknown_fourcc_preserved ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test pixel_format::tests::fourcc_roundtrip ... ok
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test decode::tests::large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact ... ok
test decode::tests::odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy ... ok

test result: ok. 45 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera\src\config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera\src\lib.rs - (line 20) - compile ... ok
test rustcv-camera\src\lib.rs - (line 8) - compile ... ok
test rustcv-camera\src\camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s

   Compiling rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
warning: unused dependency `jpeg-decoder`
  --> rustcv-camera\Cargo.toml:23:1
   |
23 | jpeg-decoder = "0.3"
   | ^^^^^^^^^^^^
   |
   = note: `cargo::unused_dependencies` is set to `warn` by default
help: consider removing the dependency on `jpeg-decoder`
warning: `rustcv-camera` (manifest) generated 1 warning
    Finished `test` profile [unoptimized + debuginfo] target(s) in 2.03s
     Running unittests src\lib.rs (target\debug\build\rustcv-camera/81102af723e62bc3\out\rustcv_camera-81102af723e62bc3.exe)
     Running tests\vivid_v4l2.rs (target\debug\build\rustcv-camera/5c16ac7ac0740a47\out\vivid_v4l2-5c16ac7ac0740a47.exe)
   Doc-tests rustcv_camera
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: pyramid_hist_demo (0.2s)</summary>

Command: `cargo run -p rustcv --no-default-features --example pyramid_hist_demo`

```text
=== RustCV: Pyramids, Histograms, AlignedBuf & MatPool Demo ===
[1/4 AlignedBuf] ptr=0x23dc72aaf00 align=64B len=4096B (try_resize reused capacity)
[2/4 Pyramid]    160x120 -> 80x60 -> 40x30 -> pyr_up 80x60 (step=512B aligned)
[3/4 Hist]       dynamic range [96, 143] -> equalized [0, 255]; ROI count=768
[4/4 MatPool]    recycled backing buffer pointer=0x23dc72abf30 (0 allocations)
All pyramid, histogram, aligned buffer, and MatPool checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.06s
     Running `target\debug\examples\pyramid_hist_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simd_parallel_demo (--features parallel) (2.5s)</summary>

Command: `cargo run -p rustcv --no-default-features --features parallel --example simd_parallel_demo`

```text
=== RustCV: Cross-Arch SIMD & Controllable ParallelPool Demo ===
[1/3 Backend]  simd_backend='avx2', parallel_enabled=true
[2/3 Global]   active config: ParallelConfig { num_threads: 2, min_pixels: 307200, min_rows_per_chunk: 16 }
[3/3 Parity]   1-thread vs 4-thread outputs matched bit-exact across 4 operators
All SIMD and controllable ParallelPool checks passed!
   Compiling rustcv v0.5.0 (<WORKSPACE>\rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 2.25s
     Running `target\debug\examples\simd_parallel_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: dlpack_blob_demo (--features parallel,ndarray) (0.3s)</summary>

Command: `cargo run -p rustcv --no-default-features --features parallel,ndarray --example dlpack_blob_demo`

```text
=== RustCV: Fused AI/VLA Blob, CPU DLPack v1.0 & ndarray Demo ===
[1/4 YOLOv8]   tensor=[1, 3, 640, 640] F32, pad=(0, 140), mapped box=Rect { x: 320, y: 120, width: 640, height: 480 }
[2/4 Borrow]   zero-alloc DlPackView shape=[1, 3, 640, 640], strides=[1228800, 409600, 640, 1]
[2b ndarray]   zero-copy ArrayView4 dim=(1, 3, 640, 640), center RGB=(0.863, 0.502, 0.157)
[3/4 DLPack]   versioned v1.0 shape=[1, 3, 224, 224] dtype=F16
[4/4 Import]   round-trip CHW F16 Mat verified bit-exact (301056 bytes)
All fused blob, CPU DLPack v1.0, and ndarray checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.06s
     Running `target\debug\examples\dlpack_blob_demo.exe`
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
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.07s
     Running `target\debug\examples\custom_backend_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: cancel_timeout_rollback_demo (0.2s)</summary>

Command: `cargo run --example cancel_timeout_rollback_demo -p rustcv`

```text
=== RustCV: Timeout, CancelHandle, StreamStats & Atomic Rollback Demo ===
[1/4 Timeout]  Returned expected error: camera error: frame capture timed out
[2/4 Stats]    delivered=2, dropped=3, decode_errors=0, last_seq=Some(5)
[3/4 Rollback] Rejected 9999x9999 (camera error: resolution not supported: 9999x9999); active size rolled back to 64x48 (opened=true)
[4/4 Cancel]   Unblocked read() cleanly: camera error: capture cancelled
All timeout, cancellation, telemetry, and rollback checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.06s
     Running `target\debug\examples\cancel_timeout_rollback_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: colorimetry_and_limits_demo (0.1s)</summary>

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
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.06s
     Running `target\debug\examples\colorimetry_and_limits_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simulation_demo (0.4s)</summary>

Command: `cargo run --example simulation_demo -p rustcv`

```text
=== RustCV: Hardware-Free Simulation Demo ===
Frame 1: 320x240 (step=960, bytes=230400)
Frame 2: buffer reused cleanly (zero reallocation)
Frame 3 (after hot-reload): 640x480
Saved and verified output image: <WORKSPACE>\rustcv\../target\example_outputs\simulation_demo\simulated_frame.png
All simulation pipeline checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.06s
     Running `target\debug\examples\simulation_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Rustdoc strict gate (-D warnings) (1.3s)</summary>

Command: `cargo doc --workspace --no-deps`

```text
 Documenting rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
 Documenting rustcv v0.5.0 (<WORKSPACE>\rustcv)
 Documenting rustcv-simulation v0.5.0 (<WORKSPACE>\rustcv-simulation)
 Documenting rustcv-doctor v0.5.0 (<WORKSPACE>\rustcv-doctor)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.32s
   Generated <WORKSPACE>\target\doc\rustcv\index.html and 3 other files
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Website WASM (+simd128) size gate (< 60 KiB) (0.0s)</summary>

Command: `stat website/public/wasm/rustcv_wasm_demo_bg.wasm`

```text
path: website/public/wasm/rustcv_wasm_demo_bg.wasm
size_bytes: 46182
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — Camera device enumeration (list_devices) (0.0s)</summary>

Command: `Camera::list_devices()`

```text
[0] USB2.0 FHD UVC WebCam | id=\\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global | bus=n/a | modes=27 | resolutions=[160x120, 176x144, 320x240, 352x288, 640x480, 800x600, 1280x720, 1600x1200, 1920x1080]
[1] Orbbec Gemini 335 Depth Camera | id=\\?\usb#vid_2bc5&pid_0800&mi_00#6&1dfee9db&0&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global | bus=n/a | modes=54 | resolutions=[848x100, 424x240, 480x270, 640x360, 640x400, 640x480, 848x480, 1280x720, 1280x800]
[2] Orbbec Gemini 335 RGB Camera | id=\\?\usb#vid_2bc5&pid_0800&mi_04#6&1dfee9db&0&0004#{e5323777-f976-4f5b-9b55-b94699c46e44}\global | bus=n/a | modes=99 | resolutions=[320x180, 320x240, 424x240, 640x360, 640x480, 848x480, 960x540, 1280x720, 1920x1080]
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor (--no-capture) (2.1s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --no-capture`

```text
============================================================
  RustCV Doctor v0.5.0
============================================================
OS / Arch:         windows / x86_64
Capture Backend:   Windows Media Foundation (MSMF)
SIMD Backend:      avx2
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] USB2.0 FHD UVC WebCam
      ID:       \\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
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
  [1] Orbbec Gemini 335 Depth Camera
      ID:       \\?\usb#vid_2bc5&pid_0800&mi_00#6&1dfee9db&0&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    54 advertised
        -  424x240  Z16  (30..=30 fps)
        -  424x240  Z16  (60..=60 fps)
        -  424x240  Z16  (15..=15 fps)
        -  424x240  Z16  (6..=6 fps)
        -  480x270  Z16  (30..=30 fps)
        -  480x270  Z16  (60..=60 fps)
        -  480x270  Z16  (15..=15 fps)
        -  480x270  Z16  (6..=6 fps)
        ... (46 more)
  [2] Orbbec Gemini 335 RGB Camera
      ID:       \\?\usb#vid_2bc5&pid_0800&mi_04#6&1dfee9db&0&0004#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    99 advertised
        -  320x180  YUYV (30..=30 fps)
        -  320x180  YUYV (60..=60 fps)
        -  320x180  YUYV (6..=6 fps)
        -  320x240  YUYV (30..=30 fps)
        -  320x240  YUYV (60..=60 fps)
        -  320x240  YUYV (6..=6 fps)
        -  424x240  YUYV (30..=30 fps)
        -  424x240  YUYV (60..=60 fps)
        ... (91 more)

Capture probe skipped (--no-capture or --duration 0).
   Compiling rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
   Compiling rustcv-doctor v0.5.0 (<WORKSPACE>\rustcv-doctor)
    Finished `release` profile [optimized] target(s) in 1.84s
     Running `target\release\rustcv-doctor.exe --no-capture`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 3s probe (USB2.0 FHD UVC WebCam) (3.7s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device \\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global --duration 3`

```text
... (4 earlier lines omitted) ...
Capture Backend:   Windows Media Foundation (MSMF)
SIMD Backend:      avx2
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] USB2.0 FHD UVC WebCam
      ID:       \\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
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
  [1] Orbbec Gemini 335 Depth Camera
      ID:       \\?\usb#vid_2bc5&pid_0800&mi_00#6&1dfee9db&0&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    54 advertised
        -  424x240  Z16  (30..=30 fps)
        -  424x240  Z16  (60..=60 fps)
        -  424x240  Z16  (15..=15 fps)
        -  424x240  Z16  (6..=6 fps)
        -  480x270  Z16  (30..=30 fps)
        -  480x270  Z16  (60..=60 fps)
        -  480x270  Z16  (15..=15 fps)
        -  480x270  Z16  (6..=6 fps)
        ... (46 more)
  [2] Orbbec Gemini 335 RGB Camera
      ID:       \\?\usb#vid_2bc5&pid_0800&mi_04#6&1dfee9db&0&0004#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    99 advertised
        -  320x180  YUYV (30..=30 fps)
        -  320x180  YUYV (60..=60 fps)
        -  320x180  YUYV (6..=6 fps)
        -  320x240  YUYV (30..=30 fps)
        -  320x240  YUYV (60..=60 fps)
        -  320x240  YUYV (6..=6 fps)
        -  424x240  YUYV (30..=30 fps)
        -  424x240  YUYV (60..=60 fps)
        ... (91 more)

--- Live Capture Probe (3s) on '\\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global' ---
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
  Effective FPS:   29.58
  Frame Interval:  min=20.44ms  avg=33.34ms  p95=47.92ms  p99=48.82ms  max=48.82ms
    Finished `release` profile [optimized] target(s) in 0.04s
     Running `target\release\rustcv-doctor.exe --device \\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global --duration 3`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 720p --max-fps parallel 5s soak (USB2.0 FHD UVC WebCam) (7.1s)</summary>

Command: `cargo run -p rustcv-doctor --release --features rustcv-camera/parallel -- --device \\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global --width 1280 --height 720 --max-fps --duration 5`

```text
... (6 earlier lines omitted) ...
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] USB2.0 FHD UVC WebCam
      ID:       \\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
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
  [1] Orbbec Gemini 335 Depth Camera
      ID:       \\?\usb#vid_2bc5&pid_0800&mi_00#6&1dfee9db&0&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    54 advertised
        -  424x240  Z16  (30..=30 fps)
        -  424x240  Z16  (60..=60 fps)
        -  424x240  Z16  (15..=15 fps)
        -  424x240  Z16  (6..=6 fps)
        -  480x270  Z16  (30..=30 fps)
        -  480x270  Z16  (60..=60 fps)
        -  480x270  Z16  (15..=15 fps)
        -  480x270  Z16  (6..=6 fps)
        ... (46 more)
  [2] Orbbec Gemini 335 RGB Camera
      ID:       \\?\usb#vid_2bc5&pid_0800&mi_04#6&1dfee9db&0&0004#{e5323777-f976-4f5b-9b55-b94699c46e44}\global
      Modes:    99 advertised
        -  320x180  YUYV (30..=30 fps)
        -  320x180  YUYV (60..=60 fps)
        -  320x180  YUYV (6..=6 fps)
        -  320x240  YUYV (30..=30 fps)
        -  320x240  YUYV (60..=60 fps)
        -  320x240  YUYV (6..=6 fps)
        -  424x240  YUYV (30..=30 fps)
        -  424x240  YUYV (60..=60 fps)
        ... (91 more)

--- Live Capture Probe (5s) on '\\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global' ---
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
  Effective FPS:   28.72
  Frame Interval:  min=28.25ms  avg=33.33ms  p95=48.48ms  p99=49.78ms  max=50.01ms
   Compiling rustcv-camera v0.5.0 (<WORKSPACE>\rustcv-camera)
   Compiling rustcv-doctor v0.5.0 (<WORKSPACE>\rustcv-doctor)
    Finished `release` profile [optimized] target(s) in 1.55s
     Running `target\release\rustcv-doctor.exe --device \\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global --width 1280 --height 720 --max-fps --duration 5`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — CameraControls synchronous probe (0.6s)</summary>

Command: `cargo run --example camera_controls_demo -p rustcv`

```text
=== RustCV: Synchronous CameraControls Demo ===
Permission status: Granted
Opening [0] USB2.0 FHD UVC WebCam (id=\\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global)

1. Reading current control values:
  auto_exposure()     : Ok(true)
  exposure_us()       : Ok(15625)
  gain()              : Ok(0.5)

2. Probing manual/auto control setters (non-destructive):
  set_auto_exposure(true): Ok(())
  set_auto_focus(true): Unsupported (auto_focus: Element not found. (0x80070490))
  set_auto_white_balance(true): Ok(())

CameraControls probe completed cleanly.
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.07s
     Running `target\debug\examples\camera_controls_demo.exe`
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 640x480<->1280x720 hot-reload (USB2.0 FHD UVC WebCam) (54.2s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: USB2.0 FHD UVC WebCam (id=\\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global)
frames: 1517
fps: 29.8
reloads_ok: 5
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 640x480<->1280x720 hot-reload (Orbbec Gemini 335 RGB Camera) (31.7s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: Orbbec Gemini 335 RGB Camera (id=\\?\usb#vid_2bc5&pid_0800&mi_04#6&1dfee9db&0&0004#{e5323777-f976-4f5b-9b55-b94699c46e44}\global)
frames: 1497
fps: 60.6
reloads_ok: 10
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — USB hot-unplug & replug auto-recovery (Orbbec Gemini 335 RGB Camera) (45.2s)</summary>

Command: `VideoCapture hot-unplug + hot-replug recovery`

```text
usb_camera: Orbbec Gemini 335 RGB Camera (pre_id=\\?\usb#vid_2bc5&pid_0800&mi_04#6&1dfee9db&0&0004#{e5323777-f976-4f5b-9b55-b94699c46e44}\global, post_id=\\?\usb#vid_2bc5&pid_0800&mi_04#6&1dfee9db&0&0004#{e5323777-f976-4f5b-9b55-b94699c46e44}\global)
pre_unplug_frames: 595
disconnect_ms: 30
disconnect_reason: camera error: device disconnected: MSMF OnReadSample failed (HRESULT 0xc00d3ea2)
replug_detect_ms: 10977
recovered_frames: 219
recovered_fps: 27.9
phase2_subprocess_err: None
recover_err: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Multi-camera open_by_id switching (built-in + USB) (2.5s)</summary>

Command: `VideoCapture::open_by_id across all devices`

```text
[PASS] [0] USB2.0 FHD UVC WebCam (id=\\?\usb#vid_2b7e&pid_c705&mi_00#6&1a8b6c69&1&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global): 640x480, 20 frames (17.2 fps)
[SKIP] [1] Orbbec Gemini 335 Depth Camera (id=\\?\usb#vid_2bc5&pid_0800&mi_00#6&1dfee9db&0&0000#{e5323777-f976-4f5b-9b55-b94699c46e44}\global): non-RGB / IR capture format (FormatNotSupported)
[PASS] [2] Orbbec Gemini 335 RGB Camera (id=\\?\usb#vid_2bc5&pid_0800&mi_04#6&1dfee9db&0&0004#{e5323777-f976-4f5b-9b55-b94699c46e44}\global): 640x480, 20 frames (17.0 fps)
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
