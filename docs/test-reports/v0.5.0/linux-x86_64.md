# RustCV `v0.5.0` Hardware & QA Verification Report — `linux-x86_64`

![Verdict](https://img.shields.io/badge/verdict-PASS-brightgreen) ![Passed](https://img.shields.io/badge/passed-30-brightgreen) ![Failed](https://img.shields.io/badge/failed-0-lightgrey) ![Skipped](https://img.shields.io/badge/skipped-2-lightgrey)

## 1. Environment Fingerprint

| Property | Value |
| :--- | :--- |
| **Release** | `v0.5.0` |
| **Git Commit** | `ab27d3c` (dirty working tree) |
| **Operating System** | Ubuntu 22.04.5 LTS (kernel 6.8.0-163-generic) |
| **Architecture / CPU** | `x86_64` — Intel(R) Core(TM) Ultra 9 275HX |
| **SIMD Backend / Threads** | `avx2` (24 logical CPUs) |
| **Rust Toolchain** | `rustc 1.99.0 (b940084d7 2026-09-28)` |
| **Camera Permission** | `Granted` |
| **Run Timestamp** | 2026-12-28 12:49:34 UTC |
| **Total Duration** | 94.2s |

## 2. Discovered Camera Hardware

| Index | Name | Bus Info | Modes | QA Role |
| :---: | :--- | :--- | :---: | :--- |
| 0 | USB2.0 FHD UVC WebCam: USB2.0 F | `usb-0000:80:14.0-8` | 18 | Primary (Built-in / Default) |
| 2 | USB2.0 FHD UVC WebCam: USB2.0 I | `usb-0000:80:14.0-8` | 1 | Secondary |
| 4 | Orbbec Gemini 335: Orbbec Gemin | `usb-0000:80:14.0-5` | 9 | Secondary |
| 6 | Orbbec Gemini 335: Orbbec Gemin | `usb-0000:80:14.0-5` | 11 | Detachable USB (Hot-Plug Target) |
| 8 | Orbbec Gemini 335: Orbbec Gemin | `usb-0000:80:14.0-5` | 11 | Secondary |
| 10 | Orbbec Gemini 335: Orbbec Gemin | `usb-0000:80:14.0-5` | 18 | Secondary |

## 3. Verification Results

| Stage | Check | Status | Duration | Summary |
| :--- | :--- | :---: | :---: | :--- |
| Stage 1: Automated Baseline | **Workspace unit, Golden Reference, SIMD & zero-alloc tests** | `PASS` | 1.1s | Exited 0 in 1.1s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features (pure core)** | `PASS` | 0.8s | Exited 0 in 0.8s |
| Stage 1: Automated Baseline | **Feature check: headless --features camera** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features --features parallel,ndarray** | `PASS` | 0.8s | Exited 0 in 0.8s |
| Stage 1: Automated Baseline | **SIMD bit-exact parity (rustcv::simd)** | `PASS` | 0.4s | Exited 0 in 0.4s |
| Stage 1: Automated Baseline | **SIMD bit-exact parity (rustcv_camera::simd)** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Parallel bit-exact parity & 0-alloc gate (parallel,ndarray)** | `PASS` | 0.3s | Exited 0 in 0.3s |
| Stage 1: Automated Baseline | **Feature test: rustcv-camera --features parallel** | `PASS` | 0.4s | Exited 0 in 0.4s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features --features ttf-font** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 1: Automated Baseline | **Feature check: --features ttf-font,tracing,parallel,ndarray** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Feature test: --features turbojpeg** | `SKIP` | 0.0s | cmake and/or nasm not installed in PATH |
| Stage 1: Automated Baseline | **Example: pyramid_hist_demo** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Example: simd_parallel_demo (--features parallel)** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Example: dlpack_blob_demo (--features parallel,ndarray)** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Example: custom_backend_demo** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Example: cancel_timeout_rollback_demo** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Example: colorimetry_and_limits_demo** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Example: simulation_demo** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Rustdoc strict gate (-D warnings)** | `PASS` | 0.0s | Exited 0 in 0.0s |
| Stage 1: Automated Baseline | **Website WASM (+simd128) size gate (< 60 KiB)** | `PASS` | 0.0s | 46182 B (45.10 KiB) < 61,440 B |
| Stage 1: Automated Baseline | **Supply-chain & license audit (cargo deny)** | `SKIP` | 0.0s | cargo-deny not installed in PATH |
| Stage 1: Automated Baseline | **Linux V4L2 vivid integration test** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 2: Hardware Probes | **Camera device enumeration (list_devices)** | `PASS` | 0.0s | Discovered 6 capture-capable camera(s) |
| Stage 2: Hardware Probes | **rustcv-doctor (--no-capture)** | `PASS` | 0.2s | Exited 0 in 0.2s |
| Stage 2: Hardware Probes | **rustcv-doctor 3s probe (USB2.0 FHD UVC WebCam: USB2.0 F)** | `PASS` | 3.1s | Negotiated Mode:   640x480 @ 30 fps (YUYV) ; Frames Dropped:  0 ; Effective FPS:   27.62 ; Frame Interval:  min=31.56ms  avg=33.31ms  p95=36.04ms  p99=36.31ms  max=36.31ms |
| Stage 2: Hardware Probes | **rustcv-doctor 720p --max-fps parallel 5s soak (USB2.0 FHD UVC WebCam: USB2.0 F)** | `PASS` | 5.2s | Negotiated Mode:   1280x720 @ 30 fps (MJPG) ; Frames Dropped:  0 ; Effective FPS:   28.76 ; Frame Interval:  min=31.07ms  avg=33.33ms  p95=36.15ms  p99=36.42ms  max=36.50ms |
| Stage 2: Hardware Probes | **CameraControls synchronous probe** | `PASS` | 0.3s | Exited 0 in 0.3s |
| Stage 3: Interactive Hardware | **Live preview & 640x480<->1280x720 hot-reload (USB2.0 FHD UVC WebCam: USB2.0 F)** | `PASS` | 12.3s | 286 frames, ~29.7 fps, hot-reloads ok=10/fail=0 |
| Stage 3: Interactive Hardware | **Live preview & 640x480<->1280x720 hot-reload (Orbbec Gemini 335: Orbbec Gemin)** | `PASS` | 19.2s | 430 frames, ~25.0 fps, hot-reloads ok=11/fail=0 |
| Stage 3: Interactive Hardware | **USB hot-unplug & replug auto-recovery (Orbbec Gemini 335: Orbbec Gemin)** | `PASS` | 17.2s | Disconnect detected in 47 ms; replug detected in 5419 ms; resumed 73 frames (24.5 fps) |
| Stage 3: Interactive Hardware | **Multi-camera open_by_id switching (built-in + USB)** | `PASS` | 3.1s | 3 passed, 3 skipped (IR/non-RGB), 0 failed out of 6 devices |
| Stage 3: Interactive Hardware | **OS camera permission pre-flight check** | `PASS` | 0.0s | Pre-flight status verified as Granted (toggle test not requested) |

## 4. Captured Command Logs & Telemetry

<details>
<summary>[PASS] Stage 1: Automated Baseline — Workspace unit, Golden Reference, SIMD & zero-alloc tests (1.1s)</summary>

Command: `cargo test --workspace`

```text
... (234 earlier lines omitted) ...
test decode::tests::odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy ... ok

test result: ok. 45 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s


running 1 test
test vivid_real_v4l2_capture_controls_cancel_and_rollback ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.18s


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
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running unittests src/lib.rs (target/debug/deps/rustcv-dbeff3924c70a104)
     Running tests/drawing_unit.rs (target/debug/deps/drawing_unit-a5dd5016d334b79b)
     Running tests/golden_imgproc.rs (target/debug/deps/golden_imgproc-055bea24c98b9033)
     Running tests/parallel_parity.rs (target/debug/deps/parallel_parity-666ef1be17e1f235)
     Running tests/resize_unit.rs (target/debug/deps/resize_unit-1762b57a3247a814)
     Running tests/simd_parity.rs (target/debug/deps/simd_parity-106b0c47f637b02d)
     Running tests/warp_unit.rs (target/debug/deps/warp_unit-b148b30376c3d462)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-7686e0b54534f9d6)
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-dcc1eff1a83f616d)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-b135f5d03ec4b1b2)
     Running unittests src/main.rs (target/debug/deps/rustcv_doctor-dc87c0705f47e8fc)
     Running unittests src/lib.rs (target/debug/deps/rustcv_simulation-f1254bffd129c1e0)
   Doc-tests rustcv
   Doc-tests rustcv_camera
   Doc-tests rustcv_simulation
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features (pure core) (0.8s)</summary>

Command: `cargo test -p rustcv --no-default-features`

```text
... (115 earlier lines omitted) ...
running 1 test
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.16s


running 8 tests
test letterbox_info_inverse_mapping_and_clipping ... ok
test identity_resize_strips_stride_and_preserves_colorimetry ... ok
test into_variants_reuse_capacity_and_overwrite_stale_buffer_contents ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test bilinear_preserves_uniform_images_exactly ... ok
test nearest_matches_exact_reference_across_channels_dims_and_tiles ... ok
test letterbox_landscape_portrait_square_odd_margins_and_all_channels ... ok
test bilinear_matches_f64_reference_across_channels_dims_and_tiles ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s


running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.30s


running 7 tests
test rotation_matrix_2d_conventions_and_fixed_point ... ok
test into_variants_reuse_allocation_and_propagate_color_metadata ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test warp_affine_subpixel_bilinear_and_1x1_boundary ... ok
test remap_padded_maps_non_finite_and_extreme_coords ... ok
test warp_affine_all_channels_strided_identity_translation_and_rotation ... ok
test remap_fractional_bilinear_matches_f64_reference ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running unittests src/lib.rs (target/debug/deps/rustcv-a70f4c734f319b5a)
     Running tests/drawing_unit.rs (target/debug/deps/drawing_unit-cf4dfdefd74b8716)
     Running tests/golden_imgproc.rs (target/debug/deps/golden_imgproc-60b28cb488905874)
     Running tests/parallel_parity.rs (target/debug/deps/parallel_parity-4cab425155776f20)
     Running tests/resize_unit.rs (target/debug/deps/resize_unit-ea4e3c1c8b7c2b8c)
     Running tests/simd_parity.rs (target/debug/deps/simd_parity-13aa16f5b77e3adf)
     Running tests/warp_unit.rs (target/debug/deps/warp_unit-81867c7a2c4b28db)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-913d07f87e14da5d)
   Doc-tests rustcv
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
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features --features parallel,ndarray (0.8s)</summary>

Command: `cargo test -p rustcv --no-default-features --features parallel,ndarray`

```text
... (117 earlier lines omitted) ...
running 1 test
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.14s


running 8 tests
test letterbox_info_inverse_mapping_and_clipping ... ok
test identity_resize_strips_stride_and_preserves_colorimetry ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test into_variants_reuse_capacity_and_overwrite_stale_buffer_contents ... ok
test bilinear_preserves_uniform_images_exactly ... ok
test nearest_matches_exact_reference_across_channels_dims_and_tiles ... ok
test letterbox_landscape_portrait_square_odd_margins_and_all_channels ... ok
test bilinear_matches_f64_reference_across_channels_dims_and_tiles ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s


running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.30s


running 7 tests
test into_variants_reuse_allocation_and_propagate_color_metadata ... ok
test rotation_matrix_2d_conventions_and_fixed_point ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test warp_affine_subpixel_bilinear_and_1x1_boundary ... ok
test remap_fractional_bilinear_matches_f64_reference ... ok
test remap_padded_maps_non_finite_and_extreme_coords ... ok
test warp_affine_all_channels_strided_identity_translation_and_rotation ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running unittests src/lib.rs (target/debug/deps/rustcv-a8bd27191b718903)
     Running tests/drawing_unit.rs (target/debug/deps/drawing_unit-4ee21d7196422c60)
     Running tests/golden_imgproc.rs (target/debug/deps/golden_imgproc-73d9ff1e9ba31a5d)
     Running tests/parallel_parity.rs (target/debug/deps/parallel_parity-1b48756125223aea)
     Running tests/resize_unit.rs (target/debug/deps/resize_unit-4d93f4b05835ef51)
     Running tests/simd_parity.rs (target/debug/deps/simd_parity-54201cbf22ae4653)
     Running tests/warp_unit.rs (target/debug/deps/warp_unit-9e1a77ba1882e62a)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-115787521a2fcd9a)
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

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.31s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running tests/simd_parity.rs (target/debug/deps/simd_parity-106b0c47f637b02d)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — SIMD bit-exact parity (rustcv_camera::simd) (0.1s)</summary>

Command: `cargo test -p rustcv-camera simd::tests`

```text

running 3 tests
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out; finished in 0.00s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-dcc1eff1a83f616d)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-b135f5d03ec4b1b2)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Parallel bit-exact parity & 0-alloc gate (parallel,ndarray) (0.3s)</summary>

Command: `cargo test -p rustcv --features parallel,ndarray --test parallel_parity --test zero_alloc`

```text

running 1 test
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.14s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running tests/parallel_parity.rs (target/debug/deps/parallel_parity-5ad9e2d9f248f680)
     Running tests/zero_alloc.rs (target/debug/deps/zero_alloc-7870ce55941ee593)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: rustcv-camera --features parallel (0.4s)</summary>

Command: `cargo test -p rustcv-camera --features parallel`

```text
... (9 earlier lines omitted) ...
test hal::frame_slot::tests::always_latest_overwrites_and_counts_drops ... ok
test decode::tests::yuyv_to_bgr_basic ... ok
test decode::tests::nv12_to_bgr_white_and_black_with_stride ... ok
test decode::tests::rgb_to_bgr_swap ... ok
test decode::tests::yuyv_colorimetry_full_vs_limited_and_bt709_differ_accurately ... ok
test hal::tests::cancel_handle_invokes_registered_wakers_and_resets ... ok
test negotiate::tests::auto_selection_skips_undecodable_other_formats_even_with_higher_fps ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_30_selects_mjpeg_over_10fps_yuyv ... ok
test negotiate::tests::issue_11_chicony_1280x720_max_fps_selects_mjpeg_at_30 ... ok
test negotiate::tests::issue_11_chicony_1280x720_at_60_selects_mjpeg_at_30 ... ok
test negotiate::tests::issue_11_explicit_yuyv_at_1280x720_is_strictly_respected ... ok
test negotiate::tests::missing_explicit_format_returns_format_not_supported ... ok
test negotiate::tests::ntsc_fractional_fps_is_not_truncated_and_ties_fairly_with_30fps ... ok
test negotiate::tests::resolution_match_always_dominates_fps_and_format_penalty ... ok
test mat::tests::try_resize_reuses_capacity_and_rejects_overflow_without_corrupting_state ... ok
test hal::tests::prunable_wakers_never_leak_or_double_fire ... ok
test negotiate::tests::issue_11_wed_camera_1920x1080_at_30_selects_mjpeg_over_5fps_yuyv ... ok
test decode::tests::mjpeg_missing_dht_repair_injects_annex_k_before_sos ... ok
test decode::tests::yuyv_to_bgr_with_stride_padding ... ok
test negotiate::tests::stepwise_dimension_clamping_aligns_to_step ... ok
test hal::tests::monotonic_clock_is_non_decreasing ... ok
test negotiate::tests::equidistant_fps_miss_prefers_higher_fps_and_zero_fps_is_safe ... ok
test decode::tests::yuyv_to_bgr_black ... ok
test negotiate::tests::turbojpeg_tie_breaks_toward_mjpeg_below_60fps_and_uncompressed_at_60fps ... ok
test pixel_format::tests::fourcc_roundtrip ... ok
test pixel_format::tests::unknown_fourcc_preserved ... ok
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test negotiate::tests::continuous_range_and_unknown_fps_fallback_work_cleanly ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test negotiate::tests::issue_11_chicony_640x480_at_30_prefers_yuyv_without_turbojpeg ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test decode::tests::large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact ... ok
test decode::tests::odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy ... ok

test result: ok. 45 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.07s


running 1 test
test vivid_real_v4l2_capture_controls_cancel_and_rollback ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.18s


running 4 tests
test rustcv-camera/src/config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running unittests src/lib.rs (target/debug/deps/rustcv_camera-39835c89fe161c08)
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-da5f2fa95e407810)
   Doc-tests rustcv_camera
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features --features ttf-font (0.2s)</summary>

Command: `cargo test -p rustcv --no-default-features --features ttf-font --lib --test drawing_unit`

```text
... (37 earlier lines omitted) ...
test imgproc::filter::tests::into_variants_reuse_dst_and_scratch_allocations ... ok
test imgproc::color::tests::bgr_to_hsv_opencv_convention ... ok
test imgproc::filter::tests::canny_all_orientations_hysteresis_and_small_images ... ok
test imgproc::color::tests::rejects_empty_wrong_channels_and_non_u8 ... ok
test imgproc::color::tests::cvt_color_into_reuses_dst_allocation ... ok
test imgproc::color::tests::edge_case_dimensions_1x1_and_thin_strips ... ok
test imgproc::drawing::tests::bitmap_5x7_covers_printable_ascii ... ok
test core::pool::tests::mat_pool_selects_smallest_fitting_buffer ... ok
test imgproc::filter::tests::box_blur_ksize_1_oversized_and_validation ... ok
test imgproc::filter::tests::clahe_standard_zuiderveld_bounded_noise_no_outlier_flicker_and_expansion ... ok
test imgproc::hist::tests::calc_hist_counts_exact_bins_on_packed_strided_multichannel_and_roi ... ok
test imgproc::filter::tests::threshold_otsu_constant_adjacent_and_symmetric_multimodal ... ok
test imgproc::hist::tests::validation_errors_preserve_hist_and_dst_and_reject_overflow ... ok
test imgproc::transform::tests::respects_padded_strides ... ok
test imgproc::transform::tests::rejects_empty_source ... ok
test imgproc::filter::tests::gaussian_blur_all_channels_strided_and_tiny_dims ... ok
test imgproc::transform::tests::edge_case_dimensions_1x1_and_thin_strips ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test imgproc::transform::tests::supports_all_channels_and_element_types ... ok
test imgproc::hist::tests::equalize_hist_matches_exact_cdf_reference_and_handles_edge_cases ... ok
test imgproc::warp::tests::warp_perspective_projective_scale_invariance_and_4k_unit_frobenius ... ok
test imgproc::pyramid::tests::pyr_down_and_pyr_up_preserve_constant_images_exactly ... ok
test imgproc::warp::tests::warp_perspective_all_channels_general_homography_and_horizon_guard ... ok
test imgproc::transform::tests::flip_rectangular_all_codes ... ok
test imgproc::transform::tests::into_variants_reuse_dst_allocation ... ok
test imgproc::transform::tests::rotate_rectangular_all_codes_and_four_rotations_identity ... ok
test simd::tests::resize_gaussian_box_and_sobel_simd_kernels_match_scalar_bit_exact ... ok
test imgproc::warp::tests::warp_perspective_bilinear_matches_f64_reference ... ok
test imgproc::color::tests::dense_rgb_cube_bt601_and_hsv_match_f64_reference ... ok
test imgproc::pyramid::tests::pyr_down_matches_exact_2d_reference_across_dims_channels_and_strides ... ok
test simd::tests::color_simd_kernels_match_scalar_bit_exact ... ok
test imgproc::transform::tests::rotate_180_matches_flip_both_on_strided_input ... ok
test imgproc::warp::tests::warp_perspective_accepts_large_translation_and_4k_small_scale_homographies ... ok
test imgproc::pyramid::tests::pyr_into_reuses_buffers_and_preserves_dst_on_validation_errors ... ok
test imgproc::pyramid::tests::pyr_up_matches_exact_2d_reference_across_dims_channels_and_strides ... ok
test core::tick_meter::tests::tick_meter_accumulates_intervals_and_resets_cleanly ... ok
test simd::tests::box_blur_u32_recip_is_exact_for_all_odd_k_up_to_255 ... ok
test imgproc::blob::tests::fused_blob_matches_reference_4pass_bit_exact_across_presets_layouts_and_types ... ok

test result: ok. 73 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.11s


running 11 tests
test circle_filled_and_stroked_gray_and_bgr ... ok
test drawing_ignores_chw_matrices_without_mutation ... ok
test drawing_on_strided_mats_preserves_trailing_padding_bytes ... ok
test circle_small_radii_and_symmetry ... ok
test put_text_renders_mixed_ascii_on_bgr_and_gray ... ok
test line_steep_reverse_and_1x1_canvas ... ok
test rectangle_stroked_and_filled_bgr_and_gray ... ok
test polylines_open_and_closed ... ok
test line_horizontal_vertical_diagonal_and_thick ... ok
test ttf_font_rejects_invalid_bytes_and_missing_file ... ok
test out_of_bounds_huge_thickness_and_non_drawable_never_panic ... ok

test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running unittests src/lib.rs (target/debug/deps/rustcv-641bc5011ba0d6d0)
     Running tests/drawing_unit.rs (target/debug/deps/drawing_unit-5122ded35f1c92fb)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --features ttf-font,tracing,parallel,ndarray (0.0s)</summary>

Command: `cargo check -p rustcv --features ttf-font,tracing,parallel,ndarray`

```text
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: pyramid_hist_demo (0.0s)</summary>

Command: `cargo run -p rustcv --no-default-features --example pyramid_hist_demo`

```text
=== RustCV: Pyramids, Histograms, AlignedBuf & MatPool Demo ===
[1/4 AlignedBuf] ptr=0x5fc0f5f26d80 align=64B len=4096B (try_resize reused capacity)
[2/4 Pyramid]    160x120 -> 80x60 -> 40x30 -> pyr_up 80x60 (step=512B aligned)
[3/4 Hist]       dynamic range [96, 143] -> equalized [0, 255]; ROI count=768
[4/4 MatPool]    recycled backing buffer pointer=0x5fc0f5f27ef0 (0 allocations)
All pyramid, histogram, aligned buffer, and MatPool checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running `target/debug/examples/pyramid_hist_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simd_parallel_demo (--features parallel) (0.1s)</summary>

Command: `cargo run -p rustcv --no-default-features --features parallel --example simd_parallel_demo`

```text
=== RustCV: Cross-Arch SIMD & Controllable ParallelPool Demo ===
[1/3 Backend]  simd_backend='avx2', parallel_enabled=true
[2/3 Global]   active config: ParallelConfig { num_threads: 2, min_pixels: 307200, min_rows_per_chunk: 16 }
[3/3 Parity]   1-thread vs 4-thread outputs matched bit-exact across 4 operators
All SIMD and controllable ParallelPool checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.02s
     Running `target/debug/examples/simd_parallel_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: dlpack_blob_demo (--features parallel,ndarray) (0.1s)</summary>

Command: `cargo run -p rustcv --no-default-features --features parallel,ndarray --example dlpack_blob_demo`

```text
=== RustCV: Fused AI/VLA Blob, CPU DLPack v1.0 & ndarray Demo ===
[1/4 YOLOv8]   tensor=[1, 3, 640, 640] F32, pad=(0, 140), mapped box=Rect { x: 320, y: 120, width: 640, height: 480 }
[2/4 Borrow]   zero-alloc DlPackView shape=[1, 3, 640, 640], strides=[1228800, 409600, 640, 1]
[2b ndarray]   zero-copy ArrayView4 dim=(1, 3, 640, 640), center RGB=(0.863, 0.502, 0.157)
[3/4 DLPack]   versioned v1.0 shape=[1, 3, 224, 224] dtype=F16
[4/4 Import]   round-trip CHW F16 Mat verified bit-exact (301056 bytes)
All fused blob, CPU DLPack v1.0, and ndarray checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running `target/debug/examples/dlpack_blob_demo`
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
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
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
<summary>[PASS] Stage 1: Automated Baseline — Website WASM (+simd128) size gate (< 60 KiB) (0.0s)</summary>

Command: `stat website/public/wasm/rustcv_wasm_demo_bg.wasm`

```text
path: website/public/wasm/rustcv_wasm_demo_bg.wasm
size_bytes: 46182
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Linux V4L2 vivid integration test (0.2s)</summary>

Command: `cargo test -p rustcv-camera --test vivid_v4l2`

```text

running 1 test
test vivid_real_v4l2_capture_controls_cancel_and_rollback ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.18s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running tests/vivid_v4l2.rs (target/debug/deps/vivid_v4l2-b135f5d03ec4b1b2)
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — Camera device enumeration (list_devices) (0.0s)</summary>

Command: `Camera::list_devices()`

```text
[0] USB2.0 FHD UVC WebCam: USB2.0 F | id=/dev/video0 | bus=usb-0000:80:14.0-8 | modes=18 | resolutions=[160x120, 176x144, 320x240, 352x288, 640x480, 800x600, 1280x720, 1600x1200, 1920x1080]
[2] USB2.0 FHD UVC WebCam: USB2.0 I | id=/dev/video2 | bus=usb-0000:80:14.0-8 | modes=1 | resolutions=[640x360]
[4] Orbbec Gemini 335: Orbbec Gemin | id=/dev/video4 | bus=usb-0000:80:14.0-5 | modes=9 | resolutions=[848x100, 424x240, 480x270, 640x360, 640x400, 640x480, 848x480, 1280x720, 1280x800]
[6] Orbbec Gemini 335: Orbbec Gemin | id=/dev/video6 | bus=usb-0000:80:14.0-5 | modes=11 | resolutions=[848x100, 424x240, 480x270, 640x360, 640x400, 640x480, 848x480, 1280x720, 1280x800]
[8] Orbbec Gemini 335: Orbbec Gemin | id=/dev/video8 | bus=usb-0000:80:14.0-5 | modes=11 | resolutions=[848x100, 424x240, 480x270, 640x360, 640x400, 640x480, 848x480, 1280x720, 1280x800]
[10] Orbbec Gemini 335: Orbbec Gemin | id=/dev/video10 | bus=usb-0000:80:14.0-5 | modes=18 | resolutions=[320x180, 320x240, 424x240, 640x360, 640x480, 848x480, 960x540, 1280x720, 1920x1080]
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor (--no-capture) (0.2s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --no-capture`

```text
... (24 earlier lines omitted) ...
      ID:       /dev/video2
      Bus Info: usb-0000:80:14.0-8
      Modes:    1 advertised
        -  640x360  GREY (30..=30 fps)
  [4] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video4
      Bus Info: usb-0000:80:14.0-5
      Modes:    9 advertised
        -  424x240  Z16  (6..=60 fps)
        -  480x270  Z16  (6..=60 fps)
        -  640x360  Z16  (6..=60 fps)
        -  640x480  Z16  (6..=60 fps)
        -  848x100  Z16  (100..=100 fps)
        -  848x480  Z16  (6..=60 fps)
        - 1280x720  Z16  (6..=30 fps)
        - 1280x800  Z16  (6..=30 fps)
        ... (1 more)
  [6] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video6
      Bus Info: usb-0000:80:14.0-5
      Modes:    11 advertised
        -  424x240  GREY (6..=60 fps)
        -  480x270  GREY (6..=60 fps)
        -  640x360  GREY (6..=60 fps)
        -  640x480  GREY (6..=60 fps)
        -  848x100  GREY (100..=100 fps)
        -  848x480  GREY (6..=60 fps)
        - 1280x720  GREY (6..=30 fps)
        - 1280x800  GREY (6..=30 fps)
        ... (3 more)
  [8] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video8
      Bus Info: usb-0000:80:14.0-5
      Modes:    11 advertised
        -  424x240  BA81 (6..=60 fps)
        -  480x270  BA81 (6..=60 fps)
        -  640x360  BA81 (6..=60 fps)
        -  640x480  BA81 (6..=60 fps)
        -  848x100  BA81 (100..=100 fps)
        -  848x480  BA81 (6..=60 fps)
        - 1280x720  BA81 (6..=30 fps)
        - 1280x800  BA81 (6..=30 fps)
        ... (3 more)
  [10] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video10
      Bus Info: usb-0000:80:14.0-5
      Modes:    18 advertised
        -  320x180  YUYV (6..=60 fps)
        -  320x240  YUYV (6..=60 fps)
        -  424x240  YUYV (6..=60 fps)
        -  640x360  YUYV (6..=60 fps)
        -  640x480  YUYV (6..=60 fps)
        -  848x480  YUYV (6..=60 fps)
        -  960x540  YUYV (6..=60 fps)
        - 1280x720  YUYV (6..=60 fps)
        ... (10 more)

Capture probe skipped (--no-capture or --duration 0).
    Finished `release` profile [optimized] target(s) in 0.03s
     Running `target/release/rustcv-doctor --no-capture`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 3s probe (USB2.0 FHD UVC WebCam: USB2.0 F) (3.1s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device /dev/video0 --duration 3`

```text
... (38 earlier lines omitted) ...
        - 1280x720  Z16  (6..=30 fps)
        - 1280x800  Z16  (6..=30 fps)
        ... (1 more)
  [6] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video6
      Bus Info: usb-0000:80:14.0-5
      Modes:    11 advertised
        -  424x240  GREY (6..=60 fps)
        -  480x270  GREY (6..=60 fps)
        -  640x360  GREY (6..=60 fps)
        -  640x480  GREY (6..=60 fps)
        -  848x100  GREY (100..=100 fps)
        -  848x480  GREY (6..=60 fps)
        - 1280x720  GREY (6..=30 fps)
        - 1280x800  GREY (6..=30 fps)
        ... (3 more)
  [8] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video8
      Bus Info: usb-0000:80:14.0-5
      Modes:    11 advertised
        -  424x240  BA81 (6..=60 fps)
        -  480x270  BA81 (6..=60 fps)
        -  640x360  BA81 (6..=60 fps)
        -  640x480  BA81 (6..=60 fps)
        -  848x100  BA81 (100..=100 fps)
        -  848x480  BA81 (6..=60 fps)
        - 1280x720  BA81 (6..=30 fps)
        - 1280x800  BA81 (6..=30 fps)
        ... (3 more)
  [10] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video10
      Bus Info: usb-0000:80:14.0-5
      Modes:    18 advertised
        -  320x180  YUYV (6..=60 fps)
        -  320x240  YUYV (6..=60 fps)
        -  424x240  YUYV (6..=60 fps)
        -  640x360  YUYV (6..=60 fps)
        -  640x480  YUYV (6..=60 fps)
        -  848x480  YUYV (6..=60 fps)
        -  960x540  YUYV (6..=60 fps)
        - 1280x720  YUYV (6..=60 fps)
        ... (10 more)

--- Live Capture Probe (3s) on '/dev/video0' ---
Negotiated Mode:   640x480 @ 30 fps (YUYV)
Controls Probe:
  auto_exposure:   Ok(true)
  exposure_us:     Ok(16600)
  gain:            Ok(0.5)

Results:
  Elapsed:         3.00 s
  Frames Delivered:83
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   27.62
  Frame Interval:  min=31.56ms  avg=33.31ms  p95=36.04ms  p99=36.31ms  max=36.31ms
    Finished `release` profile [optimized] target(s) in 0.02s
     Running `target/release/rustcv-doctor --device /dev/video0 --duration 3`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 720p --max-fps parallel 5s soak (USB2.0 FHD UVC WebCam: USB2.0 F) (5.2s)</summary>

Command: `cargo run -p rustcv-doctor --release --features rustcv-camera/parallel -- --device /dev/video0 --width 1280 --height 720 --max-fps --duration 5`

```text
... (38 earlier lines omitted) ...
        - 1280x720  Z16  (6..=30 fps)
        - 1280x800  Z16  (6..=30 fps)
        ... (1 more)
  [6] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video6
      Bus Info: usb-0000:80:14.0-5
      Modes:    11 advertised
        -  424x240  GREY (6..=60 fps)
        -  480x270  GREY (6..=60 fps)
        -  640x360  GREY (6..=60 fps)
        -  640x480  GREY (6..=60 fps)
        -  848x100  GREY (100..=100 fps)
        -  848x480  GREY (6..=60 fps)
        - 1280x720  GREY (6..=30 fps)
        - 1280x800  GREY (6..=30 fps)
        ... (3 more)
  [8] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video8
      Bus Info: usb-0000:80:14.0-5
      Modes:    11 advertised
        -  424x240  BA81 (6..=60 fps)
        -  480x270  BA81 (6..=60 fps)
        -  640x360  BA81 (6..=60 fps)
        -  640x480  BA81 (6..=60 fps)
        -  848x100  BA81 (100..=100 fps)
        -  848x480  BA81 (6..=60 fps)
        - 1280x720  BA81 (6..=30 fps)
        - 1280x800  BA81 (6..=30 fps)
        ... (3 more)
  [10] Orbbec Gemini 335: Orbbec Gemin
      ID:       /dev/video10
      Bus Info: usb-0000:80:14.0-5
      Modes:    18 advertised
        -  320x180  YUYV (6..=60 fps)
        -  320x240  YUYV (6..=60 fps)
        -  424x240  YUYV (6..=60 fps)
        -  640x360  YUYV (6..=60 fps)
        -  640x480  YUYV (6..=60 fps)
        -  848x480  YUYV (6..=60 fps)
        -  960x540  YUYV (6..=60 fps)
        - 1280x720  YUYV (6..=60 fps)
        ... (10 more)

--- Live Capture Probe (5s) on '/dev/video0' ---
Negotiated Mode:   1280x720 @ 30 fps (MJPG)
Controls Probe:
  auto_exposure:   Ok(true)
  exposure_us:     Ok(16600)
  gain:            Ok(0.5)

Results:
  Elapsed:         5.01 s
  Frames Delivered:144
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   28.76
  Frame Interval:  min=31.07ms  avg=33.33ms  p95=36.15ms  p99=36.42ms  max=36.50ms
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
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 640x480<->1280x720 hot-reload (USB2.0 FHD UVC WebCam: USB2.0 F) (12.3s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: USB2.0 FHD UVC WebCam: USB2.0 F (id=/dev/video0)
frames: 286
fps: 29.7
reloads_ok: 10
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 640x480<->1280x720 hot-reload (Orbbec Gemini 335: Orbbec Gemin) (19.2s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: Orbbec Gemini 335: Orbbec Gemin (id=/dev/video6)
frames: 430
fps: 25.0
reloads_ok: 11
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — USB hot-unplug & replug auto-recovery (Orbbec Gemini 335: Orbbec Gemin) (17.2s)</summary>

Command: `VideoCapture hot-unplug + hot-replug recovery`

```text
usb_camera: Orbbec Gemini 335: Orbbec Gemin (pre_id=/dev/video6, post_id=/dev/video6)
pre_unplug_frames: 131
disconnect_ms: 47
disconnect_reason: camera error: device disconnected: V4L2 device hung up or disconnected
replug_detect_ms: 5419
recovered_frames: 73
recovered_fps: 24.5
phase2_subprocess_err: None
recover_err: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Multi-camera open_by_id switching (built-in + USB) (3.1s)</summary>

Command: `VideoCapture::open_by_id across all devices`

```text
[PASS] [0] USB2.0 FHD UVC WebCam: USB2.0 F (id=/dev/video0): 640x480, 20 frames (22.8 fps)
[SKIP] [2] USB2.0 FHD UVC WebCam: USB2.0 I (id=/dev/video2): non-RGB / IR capture format (FormatNotSupported)
[SKIP] [4] Orbbec Gemini 335: Orbbec Gemin (id=/dev/video4): non-RGB / IR capture format (FormatNotSupported)
[PASS] [6] Orbbec Gemini 335: Orbbec Gemin (id=/dev/video6): 640x400, 20 frames (21.9 fps)
[SKIP] [8] Orbbec Gemini 335: Orbbec Gemin (id=/dev/video8): non-RGB / IR capture format (FormatNotSupported)
[PASS] [10] Orbbec Gemini 335: Orbbec Gemin (id=/dev/video10): 640x480, 20 frames (18.0 fps)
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
