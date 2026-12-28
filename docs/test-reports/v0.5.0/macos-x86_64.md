# RustCV `v0.5.0` Hardware & QA Verification Report — `macos-x86_64`

![Verdict](https://img.shields.io/badge/verdict-PASS-brightgreen) ![Passed](https://img.shields.io/badge/passed-30-brightgreen) ![Failed](https://img.shields.io/badge/failed-0-lightgrey) ![Skipped](https://img.shields.io/badge/skipped-1-lightgrey)

## 1. Environment Fingerprint

| Property | Value |
| :--- | :--- |
| **Release** | `v0.5.0` |
| **Git Commit** | `ab27d3c` (clean) |
| **Operating System** | macOS 13.7.8 (22H730, Darwin 22.6.0) |
| **Architecture / CPU** | `x86_64` — Intel(R) Core(TM) i7-7820HQ CPU @ 2.90GHz |
| **SIMD Backend / Threads** | `avx2` (8 logical CPUs) |
| **Rust Toolchain** | `rustc 1.99.0 (b940084d7 2026-09-28)` |
| **Camera Permission** | `Granted` |
| **Run Timestamp** | 2026-12-28 13:15:18 UTC |
| **Total Duration** | 581.0s |

## 2. Discovered Camera Hardware

| Index | Name | Bus Info | Modes | QA Role |
| :---: | :--- | :--- | :---: | :--- |
| 0 | Orbbec Gemini 335 RGB Camera | `UVC Camera VendorID_11205 ProductID_2048` | 9 | Detachable USB (Hot-Plug Target) |
| 1 | FaceTime HD Camera (Built-in) | `UVC Camera VendorID_1452 ProductID_34304` | 2 | Primary (Built-in / Default) |
| 2 | OBS Virtual Camera | `OBS Camera Extension` | 1 | Secondary |

## 3. Verification Results

| Stage | Check | Status | Duration | Summary |
| :--- | :--- | :---: | :---: | :--- |
| Stage 1: Automated Baseline | **Workspace unit, Golden Reference, SIMD & zero-alloc tests** | `PASS` | 27.7s | Exited 0 in 27.7s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features (pure core)** | `PASS` | 13.5s | Exited 0 in 13.5s |
| Stage 1: Automated Baseline | **Feature check: headless --features camera** | `PASS` | 1.8s | Exited 0 in 1.8s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features --features parallel,ndarray** | `PASS` | 25.2s | Exited 0 in 25.2s |
| Stage 1: Automated Baseline | **SIMD bit-exact parity (rustcv::simd)** | `PASS` | 1.1s | Exited 0 in 1.1s |
| Stage 1: Automated Baseline | **SIMD bit-exact parity (rustcv_camera::simd)** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 1: Automated Baseline | **Parallel bit-exact parity & 0-alloc gate (parallel,ndarray)** | `PASS` | 16.7s | Exited 0 in 16.7s |
| Stage 1: Automated Baseline | **Feature test: rustcv-camera --features parallel** | `PASS` | 5.0s | Exited 0 in 5.0s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features --features ttf-font** | `PASS` | 9.3s | Exited 0 in 9.3s |
| Stage 1: Automated Baseline | **Feature check: --features ttf-font,tracing,parallel,ndarray** | `PASS` | 8.2s | Exited 0 in 8.2s |
| Stage 1: Automated Baseline | **Feature test: --features turbojpeg** | `PASS` | 6.3s | Exited 0 in 6.3s |
| Stage 1: Automated Baseline | **Example: pyramid_hist_demo** | `PASS` | 0.7s | Exited 0 in 0.7s |
| Stage 1: Automated Baseline | **Example: simd_parallel_demo (--features parallel)** | `PASS` | 5.2s | Exited 0 in 5.2s |
| Stage 1: Automated Baseline | **Example: dlpack_blob_demo (--features parallel,ndarray)** | `PASS` | 0.9s | Exited 0 in 0.9s |
| Stage 1: Automated Baseline | **Example: custom_backend_demo** | `PASS` | 0.7s | Exited 0 in 0.7s |
| Stage 1: Automated Baseline | **Example: cancel_timeout_rollback_demo** | `PASS` | 1.1s | Exited 0 in 1.1s |
| Stage 1: Automated Baseline | **Example: colorimetry_and_limits_demo** | `PASS` | 1.3s | Exited 0 in 1.3s |
| Stage 1: Automated Baseline | **Example: simulation_demo** | `PASS` | 1.2s | Exited 0 in 1.2s |
| Stage 1: Automated Baseline | **Rustdoc strict gate (-D warnings)** | `PASS` | 1.1s | Exited 0 in 1.1s |
| Stage 1: Automated Baseline | **Website WASM (+simd128) size gate (< 60 KiB)** | `PASS` | 0.0s | 46182 B (45.10 KiB) < 61,440 B |
| Stage 1: Automated Baseline | **Supply-chain & license audit (cargo deny)** | `SKIP` | 0.0s | cargo-deny not installed in PATH |
| Stage 2: Hardware Probes | **Camera device enumeration (list_devices)** | `PASS` | 0.0s | Discovered 3 capture-capable camera(s) |
| Stage 2: Hardware Probes | **rustcv-doctor (--no-capture)** | `PASS` | 5.7s | Exited 0 in 5.7s |
| Stage 2: Hardware Probes | **rustcv-doctor 3s probe (FaceTime HD Camera (Built-in))** | `PASS` | 4.5s | Negotiated Mode:   640x480 @ 30 fps (BGR4) ; Frames Dropped:  0 ; Effective FPS:   23.75 ; Frame Interval:  min=0.50ms  avg=31.44ms  p95=38.35ms  p99=71.16ms  max=71.16ms |
| Stage 2: Hardware Probes | **rustcv-doctor 720p --max-fps parallel 5s soak (FaceTime HD Camera (Built-in))** | `PASS` | 11.3s | Negotiated Mode:   1280x720 @ 30 fps (BGR4) ; Frames Dropped:  0 ; Effective FPS:   26.07 ; Frame Interval:  min=2.18ms  avg=32.42ms  p95=43.52ms  p99=66.25ms  max=73.23ms |
| Stage 2: Hardware Probes | **CameraControls synchronous probe** | `PASS` | 1.4s | Exited 0 in 1.4s |
| Stage 3: Interactive Hardware | **Live preview & 640x480<->1280x720 hot-reload (FaceTime HD Camera (Built-in))** | `PASS` | 59.3s | 1213 frames, ~30.1 fps, hot-reloads ok=11/fail=0 |
| Stage 3: Interactive Hardware | **Live preview & 640x480<->1280x720 hot-reload (Orbbec Gemini 335 RGB Camera)** | `PASS` | 58.5s | 2938 frames, ~60.4 fps, hot-reloads ok=11/fail=0 |
| Stage 3: Interactive Hardware | **USB hot-unplug & replug auto-recovery (Orbbec Gemini 335 RGB Camera)** | `PASS` | 39.2s | Disconnect detected in 3002 ms; replug detected in 8227 ms; resumed 269 frames (24.3 fps) |
| Stage 3: Interactive Hardware | **Multi-camera open_by_id switching (built-in + USB)** | `PASS` | 4.1s | 3/3 cameras opened and captured 20 frames cleanly |
| Stage 3: Interactive Hardware | **OS camera permission pre-flight check** | `PASS` | 0.0s | Pre-flight status verified as Granted (toggle test not requested) |

## 4. Captured Command Logs & Telemetry

<details>
<summary>[PASS] Stage 1: Automated Baseline — Workspace unit, Golden Reference, SIMD & zero-alloc tests (27.7s)</summary>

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
test rustcv-camera/src/config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.09s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
   Compiling rustcv-simulation v0.5.0 (<WORKSPACE>/rustcv-simulation)
   Compiling rustcv v0.5.0 (<WORKSPACE>/rustcv)
   Compiling rustcv-doctor v0.5.0 (<WORKSPACE>/rustcv-doctor)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 16.79s
     Running unittests src/lib.rs (target/debug/deps/rustcv-85274276f2e22b16)
     Running tests/drawing_unit.rs (target/debug/deps/drawing_unit-4676a90a0287202c)
     Running tests/golden_imgproc.rs (target/debug/deps/golden_imgproc-68f47fed623c6327)
     Running tests/parallel_parity.rs (target/debug/deps/parallel_parity-3ca6859a79fb99d7)
     Running tests/resize_unit.rs (target/debug/deps/resize_unit-c470bde5255ed515)
     Running tests/simd_parity.rs (target/debug/deps/simd_parity-d24ed5478328cdae)
     Running tests/warp_unit.rs (target/debug/deps/warp_unit-bb323ab5062a83f1)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-684d5b27b00ae0ce)
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-0b370ee72d2301d3)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-aec002cfc9a8ef0b)
     Running unittests src/main.rs (target/debug/deps/rustcv_doctor-ff14398fbca53d46)
     Running unittests src/lib.rs (target/debug/deps/rustcv_simulation-1d381d86781e8722)
   Doc-tests rustcv
   Doc-tests rustcv_camera
   Doc-tests rustcv_simulation
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features (pure core) (13.5s)</summary>

Command: `cargo test -p rustcv --no-default-features`

```text
... (116 earlier lines omitted) ...
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.41s


running 8 tests
test validation_errors_preserve_dst_strong_exception_safety ... ok
test letterbox_info_inverse_mapping_and_clipping ... ok
test identity_resize_strips_stride_and_preserves_colorimetry ... ok
test into_variants_reuse_capacity_and_overwrite_stale_buffer_contents ... ok
test bilinear_preserves_uniform_images_exactly ... ok
test nearest_matches_exact_reference_across_channels_dims_and_tiles ... ok
test letterbox_landscape_portrait_square_odd_margins_and_all_channels ... ok
test bilinear_matches_f64_reference_across_channels_dims_and_tiles ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.06s


running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.96s


running 7 tests
test rotation_matrix_2d_conventions_and_fixed_point ... ok
test warp_affine_subpixel_bilinear_and_1x1_boundary ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test into_variants_reuse_allocation_and_propagate_color_metadata ... ok
test remap_padded_maps_non_finite_and_extreme_coords ... ok
test remap_fractional_bilinear_matches_f64_reference ... ok
test warp_affine_all_channels_strided_identity_translation_and_rotation ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.09s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling rustcv v0.5.0 (<WORKSPACE>/rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 5.97s
     Running unittests src/lib.rs (target/debug/deps/rustcv-c2d0e3397dc79895)
     Running tests/drawing_unit.rs (target/debug/deps/drawing_unit-c680c2536f640dff)
     Running tests/golden_imgproc.rs (target/debug/deps/golden_imgproc-0d13b7792af47731)
     Running tests/parallel_parity.rs (target/debug/deps/parallel_parity-71c7c1730aec47fe)
     Running tests/resize_unit.rs (target/debug/deps/resize_unit-d0fde40f3f8f10fe)
     Running tests/simd_parity.rs (target/debug/deps/simd_parity-ffb16bf0f4d2c120)
     Running tests/warp_unit.rs (target/debug/deps/warp_unit-fd654f5fc732f0bb)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-29b3381f14b585b3)
   Doc-tests rustcv
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: headless --features camera (1.8s)</summary>

Command: `cargo check -p rustcv --no-default-features --features camera`

```text
    Checking rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
    Checking rustcv v0.5.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.76s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features --features parallel,ndarray (25.2s)</summary>

Command: `cargo test -p rustcv --no-default-features --features parallel,ndarray`

```text
... (130 earlier lines omitted) ...
test letterbox_landscape_portrait_square_odd_margins_and_all_channels ... ok
test bilinear_matches_f64_reference_across_channels_dims_and_tiles ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.06s


running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.92s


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

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.14s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

 Downloading crates ...
  Downloaded rawpointer v0.2.1
  Downloaded matrixmultiply v0.3.11
  Downloaded ndarray v0.16.1
   Compiling num-traits v0.2.19
   Compiling matrixmultiply v0.3.11
   Compiling rawpointer v0.2.1
   Compiling num-integer v0.1.47
   Compiling num-complex v0.4.6
   Compiling plotters v0.3.7
   Compiling ndarray v0.16.1
   Compiling criterion v0.8.2
   Compiling rustcv v0.5.0 (<WORKSPACE>/rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 17.37s
     Running unittests src/lib.rs (target/debug/deps/rustcv-64bd928c911c78f3)
     Running tests/drawing_unit.rs (target/debug/deps/drawing_unit-0deedbee6cdb00d3)
     Running tests/golden_imgproc.rs (target/debug/deps/golden_imgproc-778d7ded7634f0f4)
     Running tests/parallel_parity.rs (target/debug/deps/parallel_parity-2aeb74ce4db907ec)
     Running tests/resize_unit.rs (target/debug/deps/resize_unit-7892c0fb9da19718)
     Running tests/simd_parity.rs (target/debug/deps/simd_parity-22083d27f28e22d1)
     Running tests/warp_unit.rs (target/debug/deps/warp_unit-498a7ce8c99eb785)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-111072c38d47fb12)
   Doc-tests rustcv
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — SIMD bit-exact parity (rustcv::simd) (1.1s)</summary>

Command: `cargo test -p rustcv --test simd_parity`

```text

running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.87s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.14s
     Running tests/simd_parity.rs (target/debug/deps/simd_parity-d24ed5478328cdae)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — SIMD bit-exact parity (rustcv_camera::simd) (0.2s)</summary>

Command: `cargo test -p rustcv-camera simd::tests`

```text

running 3 tests
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 43 filtered out; finished in 0.00s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.12s
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-0b370ee72d2301d3)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-aec002cfc9a8ef0b)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Parallel bit-exact parity & 0-alloc gate (parallel,ndarray) (16.7s)</summary>

Command: `cargo test -p rustcv --features parallel,ndarray --test parallel_parity --test zero_alloc`

```text

running 1 test
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.27s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.14s

   Compiling rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
   Compiling moxcms v0.8.2
   Compiling rustcv-simulation v0.5.0 (<WORKSPACE>/rustcv-simulation)
   Compiling image v0.25.10
   Compiling rustcv v0.5.0 (<WORKSPACE>/rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 14.67s
     Running tests/parallel_parity.rs (target/debug/deps/parallel_parity-2286a467f9f2fcde)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-483395223e5e3f3d)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: rustcv-camera --features parallel (5.0s)</summary>

Command: `cargo test -p rustcv-camera --features parallel`

```text
... (10 earlier lines omitted) ...
test decode::tests::mjpeg_missing_dht_repair_injects_annex_k_before_sos ... ok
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
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test decode::tests::large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact ... ok
test decode::tests::odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy ... ok

test result: ok. 46 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.14s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera/src/config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.14s

   Compiling rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 3.14s
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-f1265f96f4e40553)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-5604d0ae402f6cde)
   Doc-tests rustcv_camera
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features --features ttf-font (9.3s)</summary>

Command: `cargo test -p rustcv --no-default-features --features ttf-font --lib --test drawing_unit`

```text
... (42 earlier lines omitted) ...
test imgproc::filter::tests::sharpen_clamping_multichannel_and_1x1 ... ok
test imgproc::filter::tests::sobel_horizontal_vertical_and_strided_edges ... ok
test imgproc::color::tests::dense_rgb_cube_bt601_and_hsv_match_f64_reference ... ok
test imgproc::filter::tests::threshold_otsu_constant_adjacent_and_symmetric_multimodal ... ok
test imgproc::filter::tests::box_blur_ksize_1_oversized_and_validation ... ok
test imgproc::hist::tests::calc_hist_counts_exact_bins_on_packed_strided_multichannel_and_roi ... ok
test imgproc::filter::tests::into_variants_reuse_dst_and_scratch_allocations ... ok
test imgproc::hist::tests::equalize_hist_matches_exact_cdf_reference_and_handles_edge_cases ... ok
test imgproc::hist::tests::validation_errors_preserve_hist_and_dst_and_reject_overflow ... ok
test imgproc::pyramid::tests::pyr_down_and_pyr_up_preserve_constant_images_exactly ... ok
test imgproc::transform::tests::edge_case_dimensions_1x1_and_thin_strips ... ok
test imgproc::transform::tests::flip_rectangular_all_codes ... ok
test imgproc::transform::tests::into_variants_reuse_dst_allocation ... ok
test imgproc::transform::tests::rejects_empty_source ... ok
test imgproc::transform::tests::respects_padded_strides ... ok
test imgproc::transform::tests::rotate_180_matches_flip_both_on_strided_input ... ok
test imgproc::transform::tests::rotate_rectangular_all_codes_and_four_rotations_identity ... ok
test imgproc::filter::tests::gaussian_blur_all_channels_strided_and_tiny_dims ... ok
test imgproc::filter::tests::clahe_standard_zuiderveld_bounded_noise_no_outlier_flicker_and_expansion ... ok
test imgproc::transform::tests::supports_all_channels_and_element_types ... ok
test imgproc::warp::tests::warp_perspective_accepts_large_translation_and_4k_small_scale_homographies ... ok
test imgproc::warp::tests::warp_perspective_all_channels_general_homography_and_horizon_guard ... ok
test imgproc::warp::tests::warp_perspective_projective_scale_invariance_and_4k_unit_frobenius ... ok
test simd::tests::color_simd_kernels_match_scalar_bit_exact ... ok
test core::tick_meter::tests::tick_meter_accumulates_intervals_and_resets_cleanly ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test imgproc::pyramid::tests::pyr_down_matches_exact_2d_reference_across_dims_channels_and_strides ... ok
test simd::tests::resize_gaussian_box_and_sobel_simd_kernels_match_scalar_bit_exact ... ok
test imgproc::pyramid::tests::pyr_into_reuses_buffers_and_preserves_dst_on_validation_errors ... ok
test imgproc::warp::tests::warp_perspective_bilinear_matches_f64_reference ... ok
test imgproc::pyramid::tests::pyr_up_matches_exact_2d_reference_across_dims_channels_and_strides ... ok
test simd::tests::box_blur_u32_recip_is_exact_for_all_odd_k_up_to_255 ... ok
test imgproc::blob::tests::fused_blob_matches_reference_4pass_bit_exact_across_presets_layouts_and_types ... ok

test result: ok. 73 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.27s


running 11 tests
test drawing_ignores_chw_matrices_without_mutation ... ok
test circle_filled_and_stroked_gray_and_bgr ... ok
test drawing_on_strided_mats_preserves_trailing_padding_bytes ... ok
test polylines_open_and_closed ... ok
test out_of_bounds_huge_thickness_and_non_drawable_never_panic ... ok
test rectangle_stroked_and_filled_bgr_and_gray ... ok
test circle_small_radii_and_symmetry ... ok
test ttf_font_rejects_invalid_bytes_and_missing_file ... ok
test line_steep_reverse_and_1x1_canvas ... ok
test put_text_renders_mixed_ascii_on_bgr_and_gray ... ok
test line_horizontal_vertical_diagonal_and_thick ... ok

test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling ttf-parser v0.25.1
   Compiling ab_glyph_rasterizer v0.1.10
   Compiling owned_ttf_parser v0.25.3
   Compiling ab_glyph v0.2.33
   Compiling rustcv v0.5.0 (<WORKSPACE>/rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 7.74s
     Running unittests src/lib.rs (target/debug/deps/rustcv-05871433c0db84e7)
     Running tests/drawing_unit.rs (target/debug/deps/drawing_unit-5afd870caec35535)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --features ttf-font,tracing,parallel,ndarray (8.2s)</summary>

Command: `cargo check -p rustcv --features ttf-font,tracing,parallel,ndarray`

```text
    Checking num-traits v0.2.19
   Compiling rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
    Checking rawpointer v0.2.1
    Checking matrixmultiply v0.3.11
    Checking moxcms v0.8.2
    Checking num-integer v0.1.47
    Checking num-complex v0.4.6
    Checking ndarray v0.16.1
    Checking image v0.25.10
    Checking rustcv v0.5.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 8.16s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --features turbojpeg (6.3s)</summary>

Command: `cargo test -p rustcv-camera --features turbojpeg`

```text
... (10 earlier lines omitted) ...
test decode::tests::mjpeg_missing_dht_repair_injects_annex_k_before_sos ... ok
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
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok
test decode::tests::large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact ... ok
test decode::tests::odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy ... ok

test result: ok. 46 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.19s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera/src/config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s

   Compiling rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 4.57s
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-555ae909b1364841)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-385ed81d4bda0572)
   Doc-tests rustcv_camera
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: pyramid_hist_demo (0.7s)</summary>

Command: `cargo run -p rustcv --no-default-features --example pyramid_hist_demo`

```text
=== RustCV: Pyramids, Histograms, AlignedBuf & MatPool Demo ===
[1/4 AlignedBuf] ptr=0x7fbe01008c00 align=64B len=4096B (try_resize reused capacity)
[2/4 Pyramid]    160x120 -> 80x60 -> 40x30 -> pyr_up 80x60 (step=512B aligned)
[3/4 Hist]       dynamic range [96, 143] -> equalized [0, 255]; ROI count=768
[4/4 MatPool]    recycled backing buffer pointer=0x7fbe01800000 (0 allocations)
All pyramid, histogram, aligned buffer, and MatPool checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.11s
     Running `target/debug/examples/pyramid_hist_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simd_parallel_demo (--features parallel) (5.2s)</summary>

Command: `cargo run -p rustcv --no-default-features --features parallel --example simd_parallel_demo`

```text
=== RustCV: Cross-Arch SIMD & Controllable ParallelPool Demo ===
[1/3 Backend]  simd_backend='avx2', parallel_enabled=true
[2/3 Global]   active config: ParallelConfig { num_threads: 2, min_pixels: 307200, min_rows_per_chunk: 16 }
[3/3 Parity]   1-thread vs 4-thread outputs matched bit-exact across 4 operators
All SIMD and controllable ParallelPool checks passed!
   Compiling rustcv v0.5.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 4.41s
     Running `target/debug/examples/simd_parallel_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: dlpack_blob_demo (--features parallel,ndarray) (0.9s)</summary>

Command: `cargo run -p rustcv --no-default-features --features parallel,ndarray --example dlpack_blob_demo`

```text
=== RustCV: Fused AI/VLA Blob, CPU DLPack v1.0 & ndarray Demo ===
[1/4 YOLOv8]   tensor=[1, 3, 640, 640] F32, pad=(0, 140), mapped box=Rect { x: 320, y: 120, width: 640, height: 480 }
[2/4 Borrow]   zero-alloc DlPackView shape=[1, 3, 640, 640], strides=[1228800, 409600, 640, 1]
[2b ndarray]   zero-copy ArrayView4 dim=(1, 3, 640, 640), center RGB=(0.863, 0.502, 0.157)
[3/4 DLPack]   versioned v1.0 shape=[1, 3, 224, 224] dtype=F16
[4/4 Import]   round-trip CHW F16 Mat verified bit-exact (301056 bytes)
All fused blob, CPU DLPack v1.0, and ndarray checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.15s
     Running `target/debug/examples/dlpack_blob_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: custom_backend_demo (0.7s)</summary>

Command: `cargo run --example custom_backend_demo -p rustcv`

```text
=== RustCV: Custom CameraBackend HAL & Heterogeneous Multi-Camera Demo ===
[Static HAL]  64x48 Bgr24 seq=1 clock=HardwareSync sensor_ts=0us host_ts=1us exp=Some(8333)us gain=Some(1.5)
[Dynamic #0]  32x24 Bgr24 clock=HardwareSync bytes=2304
[Dynamic #1]  32x24 Yuyv clock=StreamRelative bytes=1536
All custom CameraBackend HAL checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.14s
     Running `target/debug/examples/custom_backend_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: cancel_timeout_rollback_demo (1.1s)</summary>

Command: `cargo run --example cancel_timeout_rollback_demo -p rustcv`

```text
=== RustCV: Timeout, CancelHandle, StreamStats & Atomic Rollback Demo ===
[1/4 Timeout]  Returned expected error: camera error: frame capture timed out
[2/4 Stats]    delivered=2, dropped=3, decode_errors=0, last_seq=Some(5)
[3/4 Rollback] Rejected 9999x9999 (camera error: resolution not supported: 9999x9999); active size rolled back to 64x48 (opened=true)
[4/4 Cancel]   Unblocked read() cleanly: camera error: capture cancelled
All timeout, cancellation, telemetry, and rollback checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.14s
     Running `target/debug/examples/cancel_timeout_rollback_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: colorimetry_and_limits_demo (1.3s)</summary>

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
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.15s
     Running `target/debug/examples/colorimetry_and_limits_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simulation_demo (1.2s)</summary>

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
<summary>[PASS] Stage 1: Automated Baseline — Rustdoc strict gate (-D warnings) (1.1s)</summary>

Command: `cargo doc --workspace --no-deps`

```text
 Documenting rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
 Documenting rustcv-simulation v0.5.0 (<WORKSPACE>/rustcv-simulation)
 Documenting rustcv-doctor v0.5.0 (<WORKSPACE>/rustcv-doctor)
 Documenting rustcv v0.5.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.10s
   Generated <WORKSPACE>/target/doc/rustcv/index.html and 3 other files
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
[0] Orbbec Gemini 335 RGB Camera | id=0x11340002bc50800 | bus=UVC Camera VendorID_11205 ProductID_2048 | modes=9 | resolutions=[320x180, 320x240, 424x240, 640x360, 640x480, 848x480, 960x540, 1280x720, 1920x1080]
[1] FaceTime HD Camera (Built-in) | id=0x1420000005ac8600 | bus=UVC Camera VendorID_1452 ProductID_34304 | modes=2 | resolutions=[640x480, 1280x720]
[2] OBS Virtual Camera | id=7626645E-4425-469E-9D8B-97E0FA59AC75 | bus=OBS Camera Extension | modes=1 | resolutions=[1920x1080]
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor (--no-capture) (5.7s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --no-capture`

```text
============================================================
  RustCV Doctor v0.5.0
============================================================
OS / Arch:         macos / x86_64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
SIMD Backend:      avx2
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] Orbbec Gemini 335 RGB Camera
      ID:       0x11340002bc50800
      Bus Info: UVC Camera VendorID_11205 ProductID_2048
      Modes:    9 advertised
        -  320x180  BGR4 (6..=60 fps)
        -  320x240  BGR4 (6..=60 fps)
        -  424x240  BGR4 (6..=60 fps)
        -  640x360  BGR4 (6..=60 fps)
        -  640x480  BGR4 (6..=60 fps)
        -  848x480  BGR4 (6..=60 fps)
        -  960x540  BGR4 (6..=60 fps)
        - 1280x720  BGR4 (6..=60 fps)
        ... (1 more)
  [1] FaceTime HD Camera (Built-in)
      ID:       0x1420000005ac8600
      Bus Info: UVC Camera VendorID_1452 ProductID_34304
      Modes:    2 advertised
        -  640x480  BGR4 (1..=30 fps)
        - 1280x720  BGR4 (1..=30 fps)
  [2] OBS Virtual Camera
      ID:       7626645E-4425-469E-9D8B-97E0FA59AC75
      Bus Info: OBS Camera Extension
      Modes:    1 advertised
        - 1920x1080 BGR4 (60..=60 fps)

Capture probe skipped (--no-capture or --duration 0).
   Compiling rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
   Compiling rustcv-doctor v0.5.0 (<WORKSPACE>/rustcv-doctor)
    Finished `release` profile [optimized] target(s) in 4.32s
     Running `target/release/rustcv-doctor --no-capture`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 3s probe (FaceTime HD Camera (Built-in)) (4.5s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device 0x1420000005ac8600 --duration 3`

```text
============================================================
  RustCV Doctor v0.5.0
============================================================
OS / Arch:         macos / x86_64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
SIMD Backend:      avx2
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] Orbbec Gemini 335 RGB Camera
      ID:       0x11340002bc50800
      Bus Info: UVC Camera VendorID_11205 ProductID_2048
      Modes:    9 advertised
        -  320x180  BGR4 (6..=60 fps)
        -  320x240  BGR4 (6..=60 fps)
        -  424x240  BGR4 (6..=60 fps)
        -  640x360  BGR4 (6..=60 fps)
        -  640x480  BGR4 (6..=60 fps)
        -  848x480  BGR4 (6..=60 fps)
        -  960x540  BGR4 (6..=60 fps)
        - 1280x720  BGR4 (6..=60 fps)
        ... (1 more)
  [1] FaceTime HD Camera (Built-in)
      ID:       0x1420000005ac8600
      Bus Info: UVC Camera VendorID_1452 ProductID_34304
      Modes:    2 advertised
        -  640x480  BGR4 (1..=30 fps)
        - 1280x720  BGR4 (1..=30 fps)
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
  Frame Interval:  min=0.50ms  avg=31.44ms  p95=38.35ms  p99=71.16ms  max=71.16ms
    Finished `release` profile [optimized] target(s) in 0.08s
     Running `target/release/rustcv-doctor --device 0x1420000005ac8600 --duration 3`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 720p --max-fps parallel 5s soak (FaceTime HD Camera (Built-in)) (11.3s)</summary>

Command: `cargo run -p rustcv-doctor --release --features rustcv-camera/parallel -- --device 0x1420000005ac8600 --width 1280 --height 720 --max-fps --duration 5`

```text
============================================================
  RustCV Doctor v0.5.0
============================================================
OS / Arch:         macos / x86_64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
SIMD Backend:      avx2
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  3
  [0] Orbbec Gemini 335 RGB Camera
      ID:       0x11340002bc50800
      Bus Info: UVC Camera VendorID_11205 ProductID_2048
      Modes:    9 advertised
        -  320x180  BGR4 (6..=60 fps)
        -  320x240  BGR4 (6..=60 fps)
        -  424x240  BGR4 (6..=60 fps)
        -  640x360  BGR4 (6..=60 fps)
        -  640x480  BGR4 (6..=60 fps)
        -  848x480  BGR4 (6..=60 fps)
        -  960x540  BGR4 (6..=60 fps)
        - 1280x720  BGR4 (6..=60 fps)
        ... (1 more)
  [1] FaceTime HD Camera (Built-in)
      ID:       0x1420000005ac8600
      Bus Info: UVC Camera VendorID_1452 ProductID_34304
      Modes:    2 advertised
        -  640x480  BGR4 (1..=30 fps)
        - 1280x720  BGR4 (1..=30 fps)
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
  Elapsed:         5.03 s
  Frames Delivered:131
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   26.07
  Frame Interval:  min=2.18ms  avg=32.42ms  p95=43.52ms  p99=66.25ms  max=73.23ms
   Compiling rustcv-camera v0.5.0 (<WORKSPACE>/rustcv-camera)
   Compiling rustcv-doctor v0.5.0 (<WORKSPACE>/rustcv-doctor)
    Finished `release` profile [optimized] target(s) in 4.77s
     Running `target/release/rustcv-doctor --device 0x1420000005ac8600 --width 1280 --height 720 --max-fps --duration 5`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — CameraControls synchronous probe (1.4s)</summary>

Command: `cargo run --example camera_controls_demo -p rustcv`

```text
=== RustCV: Synchronous CameraControls Demo ===
Permission status: Granted
Opening [0] Orbbec Gemini 335 RGB Camera (id=0x11340002bc50800)

1. Reading current control values:
  auto_exposure()     : Ok(false)
  exposure_us()       : Unsupported (exposure_us is not supported by this AVFoundation device)
  gain()              : Unsupported (gain query is not supported by this backend)

2. Probing manual/auto control setters (non-destructive):
  set_auto_exposure(true): Ok(())
  set_auto_focus(true): Unsupported (auto_focus is not supported by this AVFoundation device)
  set_auto_white_balance(true): Unsupported (auto_white_balance is not supported by this AVFoundation device)

CameraControls probe completed cleanly.
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.13s
     Running `target/debug/examples/camera_controls_demo`
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 640x480<->1280x720 hot-reload (FaceTime HD Camera (Built-in)) (59.3s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: FaceTime HD Camera (Built-in) (id=0x1420000005ac8600)
frames: 1213
fps: 30.1
reloads_ok: 11
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 640x480<->1280x720 hot-reload (Orbbec Gemini 335 RGB Camera) (58.5s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: Orbbec Gemini 335 RGB Camera (id=0x11340002bc50800)
frames: 2938
fps: 60.4
reloads_ok: 11
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — USB hot-unplug & replug auto-recovery (Orbbec Gemini 335 RGB Camera) (39.2s)</summary>

Command: `VideoCapture hot-unplug + hot-replug recovery`

```text
usb_camera: Orbbec Gemini 335 RGB Camera (pre_id=0x11340002bc50800, post_id=0x11340002bc50800)
pre_unplug_frames: 294
disconnect_ms: 3002
disconnect_reason: camera error: frame capture timed out
replug_detect_ms: 8227
recovered_frames: 269
recovered_fps: 24.3
phase2_subprocess_err: None
recover_err: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Multi-camera open_by_id switching (built-in + USB) (4.1s)</summary>

Command: `VideoCapture::open_by_id across all devices`

```text
[PASS] [0] Orbbec Gemini 335 RGB Camera (id=0x11340002bc50800): 640x480, 20 frames (17.6 fps)
[PASS] [1] FaceTime HD Camera (Built-in) (id=0x1420000005ac8600): 640x480, 20 frames (12.9 fps)
[PASS] [2] OBS Virtual Camera (id=7626645E-4425-469E-9D8B-97E0FA59AC75): 640x480, 20 frames (44.6 fps)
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
