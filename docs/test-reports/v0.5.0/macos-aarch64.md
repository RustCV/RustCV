# RustCV `v0.5.0` Hardware & QA Verification Report — `macos-aarch64`

![Verdict](https://img.shields.io/badge/verdict-PASS-brightgreen) ![Passed](https://img.shields.io/badge/passed-28-brightgreen) ![Failed](https://img.shields.io/badge/failed-0-lightgrey) ![Skipped](https://img.shields.io/badge/skipped-2-lightgrey)

## 1. Environment Fingerprint

| Property | Value |
| :--- | :--- |
| **Release** | `v0.5.0` |
| **Git Commit** | `2c9c6da` (clean) |
| **Operating System** | macOS 26.5.2 (25F84, Darwin 25.5.0) |
| **Architecture / CPU** | `aarch64` — Apple M4 |
| **SIMD Backend / Threads** | `neon` (10 logical CPUs) |
| **Rust Toolchain** | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| **Camera Permission** | `Granted` |
| **Run Timestamp** | 2026-12-28 06:29:36 UTC |
| **Total Duration** | 250.6s |

## 2. Discovered Camera Hardware

| Index | Name | Bus Info | Modes | QA Role |
| :---: | :--- | :--- | :---: | :--- |
| 0 | Orbbec Gemini 335 RGB Camera | `UVC Camera VendorID_11205 ProductID_2048` | 9 | Primary + Detachable USB |

## 3. Verification Results

| Stage | Check | Status | Duration | Summary |
| :--- | :--- | :---: | :---: | :--- |
| Stage 1: Automated Baseline | **Workspace unit, Golden Reference, SIMD & zero-alloc tests** | `PASS` | 1.4s | Exited 0 in 1.4s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features (pure core)** | `PASS` | 6.0s | Exited 0 in 6.0s |
| Stage 1: Automated Baseline | **Feature check: headless --features camera** | `PASS` | 0.3s | Exited 0 in 0.3s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features --features parallel,ndarray** | `PASS` | 6.8s | Exited 0 in 6.8s |
| Stage 1: Automated Baseline | **SIMD bit-exact parity (rustcv::simd)** | `PASS` | 0.5s | Exited 0 in 0.5s |
| Stage 1: Automated Baseline | **SIMD bit-exact parity (rustcv_camera::simd)** | `PASS` | 0.1s | Exited 0 in 0.1s |
| Stage 1: Automated Baseline | **Parallel bit-exact parity & 0-alloc gate (parallel,ndarray)** | `PASS` | 0.3s | Exited 0 in 0.3s |
| Stage 1: Automated Baseline | **Feature test: rustcv-camera --features parallel** | `PASS` | 2.0s | Exited 0 in 2.0s |
| Stage 1: Automated Baseline | **Feature test: --no-default-features --features ttf-font** | `PASS` | 2.1s | Exited 0 in 2.1s |
| Stage 1: Automated Baseline | **Feature check: --features ttf-font,tracing,parallel,ndarray** | `PASS` | 0.7s | Exited 0 in 0.7s |
| Stage 1: Automated Baseline | **Feature test: --features turbojpeg** | `SKIP` | 0.0s | cmake and/or nasm not installed in PATH |
| Stage 1: Automated Baseline | **Example: pyramid_hist_demo** | `PASS` | 0.5s | Exited 0 in 0.5s |
| Stage 1: Automated Baseline | **Example: simd_parallel_demo (--features parallel)** | `PASS` | 1.7s | Exited 0 in 1.7s |
| Stage 1: Automated Baseline | **Example: dlpack_blob_demo (--features parallel,ndarray)** | `PASS` | 0.5s | Exited 0 in 0.5s |
| Stage 1: Automated Baseline | **Example: custom_backend_demo** | `PASS` | 0.5s | Exited 0 in 0.5s |
| Stage 1: Automated Baseline | **Example: cancel_timeout_rollback_demo** | `PASS` | 0.6s | Exited 0 in 0.6s |
| Stage 1: Automated Baseline | **Example: colorimetry_and_limits_demo** | `PASS` | 0.5s | Exited 0 in 0.5s |
| Stage 1: Automated Baseline | **Example: simulation_demo** | `PASS` | 0.8s | Exited 0 in 0.8s |
| Stage 1: Automated Baseline | **Rustdoc strict gate (-D warnings)** | `PASS` | 0.6s | Exited 0 in 0.6s |
| Stage 1: Automated Baseline | **Website WASM (+simd128) size gate (< 60 KiB)** | `PASS` | 0.0s | 46182 B (45.10 KiB) < 61,440 B |
| Stage 1: Automated Baseline | **Supply-chain & license audit (cargo deny)** | `PASS` | 1.3s | Exited 0 in 1.3s |
| Stage 2: Hardware Probes | **Camera device enumeration (list_devices)** | `PASS` | 0.0s | Discovered 1 capture-capable camera(s) |
| Stage 2: Hardware Probes | **rustcv-doctor (--no-capture)** | `PASS` | 1.7s | Exited 0 in 1.7s |
| Stage 2: Hardware Probes | **rustcv-doctor 3s probe (Orbbec Gemini 335 RGB Camera)** | `PASS` | 4.1s | Negotiated Mode:   640x480 @ 30 fps (BGR4) ; Frames Dropped:  0 ; Effective FPS:   17.81 ; Frame Interval:  min=0.14ms  avg=41.47ms  p95=33.58ms  p99=844.50ms  max=844.50ms |
| Stage 2: Hardware Probes | **rustcv-doctor 720p --max-fps parallel 5s soak (Orbbec Gemini 335 RGB Camera)** | `PASS` | 5.8s | Negotiated Mode:   1280x720 @ 60 fps (BGR4) ; Frames Dropped:  2 ; Effective FPS:   54.95 ; Frame Interval:  min=0.33ms  avg=16.57ms  p95=19.81ms  p99=39.32ms  max=62.85ms |
| Stage 2: Hardware Probes | **CameraControls synchronous probe** | `PASS` | 0.9s | Exited 0 in 0.9s |
| Stage 3: Interactive Hardware | **Live preview & 640x480<->1280x720 hot-reload (Orbbec Gemini 335 RGB Camera)** | `PASS` | 48.4s | 2462 frames, ~60.0 fps, hot-reloads ok=10/fail=0 |
| Stage 3: Interactive Hardware | **USB hot-unplug & replug auto-recovery (Orbbec Gemini 335 RGB Camera)** | `PASS` | 41.0s | Disconnect detected in 3002 ms; replug detected in 6926 ms; resumed 343 frames (28.5 fps) |
| Stage 3: Interactive Hardware | **Multi-camera open_by_id switching (built-in + USB)** | `SKIP` | 0.0s | Only 1 camera detected; requires >= 2 cameras |
| Stage 3: Interactive Hardware | **OS camera permission pre-flight check** | `PASS` | 0.0s | Pre-flight status verified as Granted (toggle test not requested) |

## 4. Captured Command Logs & Telemetry

<details>
<summary>[PASS] Stage 1: Automated Baseline — Workspace unit, Golden Reference, SIMD & zero-alloc tests (1.4s)</summary>

Command: `cargo test --workspace`

```text
... (234 earlier lines omitted) ...
test decode::tests::large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact ... ok
test decode::tests::odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy ... ok

test result: ok. 46 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.07s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 2 tests
test tests::cli_parser_handles_defaults_and_flags ... ok
test tests::jitter_summary_computes_percentiles_accurately ... ok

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
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.15s
     Running unittests src/lib.rs (target/debug/build/rustcv/9a900c8ab70cf0cf/out/rustcv-9a900c8ab70cf0cf)
     Running tests/drawing_unit.rs (target/debug/build/rustcv/434f60ea33bc625a/out/drawing_unit-434f60ea33bc625a)
     Running tests/golden_imgproc.rs (target/debug/build/rustcv/ed9f7d1869de7f03/out/golden_imgproc-ed9f7d1869de7f03)
     Running tests/parallel_parity.rs (target/debug/build/rustcv/d9cde1645426cf16/out/parallel_parity-d9cde1645426cf16)
     Running tests/resize_unit.rs (target/debug/build/rustcv/377cbc8302116e38/out/resize_unit-377cbc8302116e38)
     Running tests/simd_parity.rs (target/debug/build/rustcv/3eae8cec83a88916/out/simd_parity-3eae8cec83a88916)
     Running tests/warp_unit.rs (target/debug/build/rustcv/a9eb6c0826c0ec3e/out/warp_unit-a9eb6c0826c0ec3e)
     Running tests/zero_alloc.rs (target/debug/build/rustcv/9961b99b48b8578e/out/zero_alloc-9961b99b48b8578e)
     Running unittests src/lib.rs (target/debug/build/rustcv-camera/2ce960ca707c3813/out/rustcv_camera-2ce960ca707c3813)
     Running tests/vivid_v4l2.rs (target/debug/build/rustcv-camera/fe5d521d9357e429/out/vivid_v4l2-fe5d521d9357e429)
     Running unittests src/main.rs (target/debug/build/rustcv-doctor/ff7100af2be43d7d/out/rustcv_doctor-ff7100af2be43d7d)
     Running unittests src/lib.rs (target/debug/build/rustcv-simulation/f8e22d3c5537233f/out/rustcv_simulation-f8e22d3c5537233f)
   Doc-tests rustcv
   Doc-tests rustcv_camera
   Doc-tests rustcv_simulation
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features (pure core) (6.0s)</summary>

Command: `cargo test -p rustcv --no-default-features`

```text
... (116 earlier lines omitted) ...
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.17s


running 8 tests
test letterbox_info_inverse_mapping_and_clipping ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test identity_resize_strips_stride_and_preserves_colorimetry ... ok
test into_variants_reuse_capacity_and_overwrite_stale_buffer_contents ... ok
test bilinear_preserves_uniform_images_exactly ... ok
test nearest_matches_exact_reference_across_channels_dims_and_tiles ... ok
test letterbox_landscape_portrait_square_odd_margins_and_all_channels ... ok
test bilinear_matches_f64_reference_across_channels_dims_and_tiles ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s


running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.48s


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

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.06s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 1.61s
     Running unittests src/lib.rs (target/debug/build/rustcv/59584a09ab70b5c9/out/rustcv-59584a09ab70b5c9)
     Running tests/drawing_unit.rs (target/debug/build/rustcv/ca4940e3d83c95e6/out/drawing_unit-ca4940e3d83c95e6)
     Running tests/golden_imgproc.rs (target/debug/build/rustcv/a7076f39caecda24/out/golden_imgproc-a7076f39caecda24)
     Running tests/parallel_parity.rs (target/debug/build/rustcv/9487c503efea9bd2/out/parallel_parity-9487c503efea9bd2)
     Running tests/resize_unit.rs (target/debug/build/rustcv/b1314090facf047e/out/resize_unit-b1314090facf047e)
     Running tests/simd_parity.rs (target/debug/build/rustcv/9b2b82bcd1967b13/out/simd_parity-9b2b82bcd1967b13)
     Running tests/warp_unit.rs (target/debug/build/rustcv/169e0e9ba898fe7a/out/warp_unit-169e0e9ba898fe7a)
     Running tests/zero_alloc.rs (target/debug/build/rustcv/c6dfe670b117648e/out/zero_alloc-c6dfe670b117648e)
   Doc-tests rustcv
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: headless --features camera (0.3s)</summary>

Command: `cargo check -p rustcv --no-default-features --features camera`

```text
    Checking rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.27s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features --features parallel,ndarray (6.8s)</summary>

Command: `cargo test -p rustcv --no-default-features --features parallel,ndarray`

```text
... (118 earlier lines omitted) ...
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.13s


running 8 tests
test letterbox_info_inverse_mapping_and_clipping ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test into_variants_reuse_capacity_and_overwrite_stale_buffer_contents ... ok
test identity_resize_strips_stride_and_preserves_colorimetry ... ok
test bilinear_preserves_uniform_images_exactly ... ok
test nearest_matches_exact_reference_across_channels_dims_and_tiles ... ok
test letterbox_landscape_portrait_square_odd_margins_and_all_channels ... ok
test bilinear_matches_f64_reference_across_channels_dims_and_tiles ... ok

test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s


running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.45s


running 7 tests
test rotation_matrix_2d_conventions_and_fixed_point ... ok
test warp_affine_subpixel_bilinear_and_1x1_boundary ... ok
test into_variants_reuse_allocation_and_propagate_color_metadata ... ok
test validation_errors_preserve_dst_strong_exception_safety ... ok
test remap_padded_maps_non_finite_and_extreme_coords ... ok
test warp_affine_all_channels_strided_identity_translation_and_rotation ... ok
test remap_fractional_bilinear_matches_f64_reference ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 2.18s
     Running unittests src/lib.rs (target/debug/build/rustcv/0674af89e295d2f0/out/rustcv-0674af89e295d2f0)
     Running tests/drawing_unit.rs (target/debug/build/rustcv/5f89a749e36402bd/out/drawing_unit-5f89a749e36402bd)
     Running tests/golden_imgproc.rs (target/debug/build/rustcv/af7b11f0412b96a9/out/golden_imgproc-af7b11f0412b96a9)
     Running tests/parallel_parity.rs (target/debug/build/rustcv/0aa3aa95dafe2406/out/parallel_parity-0aa3aa95dafe2406)
     Running tests/resize_unit.rs (target/debug/build/rustcv/4ee521f782141963/out/resize_unit-4ee521f782141963)
     Running tests/simd_parity.rs (target/debug/build/rustcv/298b005dedabb8d1/out/simd_parity-298b005dedabb8d1)
     Running tests/warp_unit.rs (target/debug/build/rustcv/1b6333922b15a42f/out/warp_unit-1b6333922b15a42f)
     Running tests/zero_alloc.rs (target/debug/build/rustcv/97c89b0e5d55d490/out/zero_alloc-97c89b0e5d55d490)
   Doc-tests rustcv
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — SIMD bit-exact parity (rustcv::simd) (0.5s)</summary>

Command: `cargo test -p rustcv --test simd_parity`

```text

running 4 tests
test simd_backend_is_well_formed ... ok
test simd_parity_cvt_color_across_lane_boundaries_and_strides ... ok
test simd_parity_resize_bilinear_within_1_lsb_of_f64_reference ... ok
test simd_parity_gaussian_box_and_sobel_exact_against_scalar_reference ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.44s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.04s
     Running tests/simd_parity.rs (target/debug/build/rustcv/3eae8cec83a88916/out/simd_parity-3eae8cec83a88916)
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

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 43 filtered out; finished in 0.00s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running unittests src/lib.rs (target/debug/build/rustcv-camera/2ce960ca707c3813/out/rustcv_camera-2ce960ca707c3813)
     Running tests/vivid_v4l2.rs (target/debug/build/rustcv-camera/fe5d521d9357e429/out/vivid_v4l2-fe5d521d9357e429)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Parallel bit-exact parity & 0-alloc gate (parallel,ndarray) (0.3s)</summary>

Command: `cargo test -p rustcv --features parallel,ndarray --test parallel_parity --test zero_alloc`

```text

running 1 test
test multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.11s


running 1 test
test steady_state_into_operators_and_drawing_perform_zero_heap_allocations ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s

    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.04s
     Running tests/parallel_parity.rs (target/debug/build/rustcv/b0985904fe07eace/out/parallel_parity-b0985904fe07eace)
     Running tests/zero_alloc.rs (target/debug/build/rustcv/22f930037612b589/out/zero_alloc-22f930037612b589)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: rustcv-camera --features parallel (2.0s)</summary>

Command: `cargo test -p rustcv-camera --features parallel`

```text
... (10 earlier lines omitted) ...
test camera::tests::set_resolution_rolls_back_cleanly_on_failure ... ok
test decode::tests::decode_frame_rejects_truncated_corrupt_and_extreme_frames_without_corrupting_mat ... ok
test decode::tests::rgb_to_bgr_swap ... ok
test decode::tests::yuyv_colorimetry_full_vs_limited_and_bt709_differ_accurately ... ok
test decode::tests::yuyv_to_bgr_basic ... ok
test decode::tests::yuyv_to_bgr_with_stride_padding ... ok
test decode::tests::yuyv_to_bgr_black ... ok
test hal::frame_slot::tests::always_latest_overwrites_and_counts_drops ... ok
test hal::tests::cancel_handle_invokes_registered_wakers_and_resets ... ok
test hal::tests::monotonic_clock_is_non_decreasing ... ok
test mat::tests::try_resize_reuses_capacity_and_rejects_overflow_without_corrupting_state ... ok
test hal::tests::prunable_wakers_never_leak_or_double_fire ... ok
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
test negotiate::tests::resolution_match_always_dominates_fps_and_format_penalty ... ok
test negotiate::tests::ntsc_fractional_fps_is_not_truncated_and_ties_fairly_with_30fps ... ok
test negotiate::tests::stepwise_dimension_clamping_aligns_to_step ... ok
test negotiate::tests::turbojpeg_tie_breaks_toward_mjpeg_below_60fps_and_uncompressed_at_60fps ... ok
test pixel_format::tests::fourcc_roundtrip ... ok
test pixel_format::tests::unknown_fourcc_preserved ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test simd::tests::nv12_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test simd::tests::yuyv_simd_matches_scalar_exact_across_all_colorimetries_and_widths ... ok
test hal::frame_slot::tests::take_timeout_handles_duration_max_without_panicking ... ok
test hal::frame_slot::tests::take_timeout_expires_cleanly ... ok
test hal::frame_slot::tests::cancel_handle_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::disconnect_error_unblocks_waiting_consumer ... ok
test hal::frame_slot::tests::cancel_handle_never_misses_wakeup_under_concurrent_stress ... ok
test decode::tests::large_frame_yuyv_and_nv12_strided_decode_matches_scalar_exact ... ok
test decode::tests::odd_height_odd_chunk_and_odd_width_strided_decode_respects_policy ... ok

test result: ok. 46 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.09s


running 0 tests

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s


running 4 tests
test rustcv-camera/src/config.rs - config::CameraConfig (line 58) - compile ... ok
test rustcv-camera/src/camera.rs - camera::Camera (line 21) - compile ... ok
test rustcv-camera/src/lib.rs - (line 20) - compile ... ok
test rustcv-camera/src/lib.rs - (line 8) - compile ... ok

test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s

   Compiling rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.82s
     Running unittests src/lib.rs (target/debug/build/rustcv-camera/1030fedfb8fec54b/out/rustcv_camera-1030fedfb8fec54b)
     Running tests/vivid_v4l2.rs (target/debug/build/rustcv-camera/f09f8956820df7d1/out/vivid_v4l2-f09f8956820df7d1)
   Doc-tests rustcv_camera
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature test: --no-default-features --features ttf-font (2.1s)</summary>

Command: `cargo test -p rustcv --no-default-features --features ttf-font --lib --test drawing_unit`

```text
... (38 earlier lines omitted) ...
test imgproc::color::tests::dense_rgb_cube_bt601_and_hsv_match_f64_reference ... ok
test imgproc::filter::tests::box_blur_ksize_1_oversized_and_validation ... ok
test imgproc::filter::tests::canny_all_orientations_hysteresis_and_small_images ... ok
test imgproc::filter::tests::into_variants_preserve_dst_strong_exception_safety_on_error ... ok
test imgproc::filter::tests::rejects_empty_non_u8_and_wrong_channels ... ok
test imgproc::filter::tests::sharpen_clamping_multichannel_and_1x1 ... ok
test imgproc::filter::tests::clahe_edge_cases_constant_oversized_grid_and_no_clip ... ok
test imgproc::filter::tests::sobel_horizontal_vertical_and_strided_edges ... ok
test imgproc::filter::tests::threshold_otsu_constant_adjacent_and_symmetric_multimodal ... ok
test imgproc::filter::tests::into_variants_reuse_dst_and_scratch_allocations ... ok
test imgproc::hist::tests::calc_hist_counts_exact_bins_on_packed_strided_multichannel_and_roi ... ok
test imgproc::hist::tests::equalize_hist_matches_exact_cdf_reference_and_handles_edge_cases ... ok
test imgproc::hist::tests::validation_errors_preserve_hist_and_dst_and_reject_overflow ... ok
test imgproc::pyramid::tests::pyr_down_and_pyr_up_preserve_constant_images_exactly ... ok
test imgproc::transform::tests::edge_case_dimensions_1x1_and_thin_strips ... ok
test imgproc::transform::tests::flip_rectangular_all_codes ... ok
test imgproc::transform::tests::into_variants_reuse_dst_allocation ... ok
test imgproc::transform::tests::rejects_empty_source ... ok
test imgproc::transform::tests::rotate_180_matches_flip_both_on_strided_input ... ok
test imgproc::transform::tests::respects_padded_strides ... ok
test imgproc::transform::tests::supports_all_channels_and_element_types ... ok
test imgproc::transform::tests::rotate_rectangular_all_codes_and_four_rotations_identity ... ok
test imgproc::filter::tests::gaussian_blur_all_channels_strided_and_tiny_dims ... ok
test imgproc::warp::tests::warp_perspective_accepts_large_translation_and_4k_small_scale_homographies ... ok
test imgproc::warp::tests::warp_perspective_all_channels_general_homography_and_horizon_guard ... ok
test imgproc::warp::tests::warp_perspective_projective_scale_invariance_and_4k_unit_frobenius ... ok
test imgproc::pyramid::tests::pyr_down_matches_exact_2d_reference_across_dims_channels_and_strides ... ok
test imgproc::filter::tests::clahe_standard_zuiderveld_bounded_noise_no_outlier_flicker_and_expansion ... ok
test simd::tests::simd_backend_reports_valid_identifier_for_current_arch ... ok
test simd::tests::color_simd_kernels_match_scalar_bit_exact ... ok
test simd::tests::resize_gaussian_box_and_sobel_simd_kernels_match_scalar_bit_exact ... ok
test imgproc::warp::tests::warp_perspective_bilinear_matches_f64_reference ... ok
test core::tick_meter::tests::tick_meter_accumulates_intervals_and_resets_cleanly ... ok
test imgproc::pyramid::tests::pyr_into_reuses_buffers_and_preserves_dst_on_validation_errors ... ok
test imgproc::pyramid::tests::pyr_up_matches_exact_2d_reference_across_dims_channels_and_strides ... ok
test simd::tests::box_blur_u32_recip_is_exact_for_all_odd_k_up_to_255 ... ok
test imgproc::blob::tests::fused_blob_matches_reference_4pass_bit_exact_across_presets_layouts_and_types ... ok

test result: ok. 73 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.17s


running 11 tests
test polylines_open_and_closed ... ok
test drawing_ignores_chw_matrices_without_mutation ... ok
test circle_filled_and_stroked_gray_and_bgr ... ok
test out_of_bounds_huge_thickness_and_non_drawable_never_panic ... ok
test rectangle_stroked_and_filled_bgr_and_gray ... ok
test drawing_on_strided_mats_preserves_trailing_padding_bytes ... ok
test put_text_renders_mixed_ascii_on_bgr_and_gray ... ok
test ttf_font_rejects_invalid_bytes_and_missing_file ... ok
test circle_small_radii_and_symmetry ... ok
test line_steep_reverse_and_1x1_canvas ... ok
test line_horizontal_vertical_diagonal_and_thick ... ok

test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s

   Compiling rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `test` profile [unoptimized + debuginfo] target(s) in 1.00s
     Running unittests src/lib.rs (target/debug/build/rustcv/ce6deca73ccb2b7b/out/rustcv-ce6deca73ccb2b7b)
     Running tests/drawing_unit.rs (target/debug/build/rustcv/858430297f269b94/out/drawing_unit-858430297f269b94)
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Feature check: --features ttf-font,tracing,parallel,ndarray (0.7s)</summary>

Command: `cargo check -p rustcv --features ttf-font,tracing,parallel,ndarray`

```text
    Checking rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
    Checking rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.69s
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: pyramid_hist_demo (0.5s)</summary>

Command: `cargo run -p rustcv --no-default-features --example pyramid_hist_demo`

```text
=== RustCV: Pyramids, Histograms, AlignedBuf & MatPool Demo ===
[1/4 AlignedBuf] ptr=0xc2cc08000 align=64B len=4096B (try_resize reused capacity)
[2/4 Pyramid]    160x120 -> 80x60 -> 40x30 -> pyr_up 80x60 (step=512B aligned)
[3/4 Hist]       dynamic range [96, 143] -> equalized [0, 255]; ROI count=768
[4/4 MatPool]    recycled backing buffer pointer=0xc2d000000 (0 allocations)
All pyramid, histogram, aligned buffer, and MatPool checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.03s
     Running `target/debug/examples/pyramid_hist_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simd_parallel_demo (--features parallel) (1.7s)</summary>

Command: `cargo run -p rustcv --no-default-features --features parallel --example simd_parallel_demo`

```text
=== RustCV: Cross-Arch SIMD & Controllable ParallelPool Demo ===
[1/3 Backend]  simd_backend='neon', parallel_enabled=true
[2/3 Global]   active config: ParallelConfig { num_threads: 2, min_pixels: 307200, min_rows_per_chunk: 16 }
[3/3 Parity]   1-thread vs 4-thread outputs matched bit-exact across 4 operators
All SIMD and controllable ParallelPool checks passed!
   Compiling rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 1.12s
     Running `target/debug/examples/simd_parallel_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: dlpack_blob_demo (--features parallel,ndarray) (0.5s)</summary>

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
<summary>[PASS] Stage 1: Automated Baseline — Example: custom_backend_demo (0.5s)</summary>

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
<summary>[PASS] Stage 1: Automated Baseline — Example: cancel_timeout_rollback_demo (0.6s)</summary>

Command: `cargo run --example cancel_timeout_rollback_demo -p rustcv`

```text
=== RustCV: Timeout, CancelHandle, StreamStats & Atomic Rollback Demo ===
[1/4 Timeout]  Returned expected error: camera error: frame capture timed out
[2/4 Stats]    delivered=2, dropped=3, decode_errors=0, last_seq=Some(5)
[3/4 Rollback] Rejected 9999x9999 (camera error: resolution not supported: 9999x9999); active size rolled back to 64x48 (opened=true)
[4/4 Cancel]   Unblocked read() cleanly: camera error: capture cancelled
All timeout, cancellation, telemetry, and rollback checks passed!
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.04s
     Running `target/debug/examples/cancel_timeout_rollback_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: colorimetry_and_limits_demo (0.5s)</summary>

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
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.05s
     Running `target/debug/examples/colorimetry_and_limits_demo`
```

</details>

<details>
<summary>[PASS] Stage 1: Automated Baseline — Example: simulation_demo (0.8s)</summary>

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
<summary>[PASS] Stage 1: Automated Baseline — Rustdoc strict gate (-D warnings) (0.6s)</summary>

Command: `cargo doc --workspace --no-deps`

```text
 Documenting rustcv v0.4.0 (<WORKSPACE>/rustcv)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.53s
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
<summary>[PASS] Stage 1: Automated Baseline — Supply-chain & license audit (cargo deny) (1.3s)</summary>

Command: `cargo deny check`

```text
... (95 earlier lines omitted) ...
                  └── rustcv-camera v0.4.0
                      ├── rustcv v0.4.0
                      ├── rustcv-doctor v0.4.0
                      └── rustcv-simulation v0.4.0
                          └── (dev) rustcv v0.4.0 (*)
    ├ rustix v1.1.7
      └── tempfile v3.24.0
          └── minifb v0.28.0
              ├── rustcv v0.4.0
              └── (dev) rustcv-camera v0.4.0
                  ├── rustcv v0.4.0 (*)
                  ├── rustcv-doctor v0.4.0
                  └── rustcv-simulation v0.4.0
                      └── (dev) rustcv v0.4.0 (*)

warning[duplicate]: found 2 duplicate entries for crate 'windows-sys'
    ┌─ <WORKSPACE>/Cargo.lock:145:1
    │  
145 │ ╭ windows-sys 0.59.0 registry+https://github.com/rust-lang/crates.io-index
146 │ │ windows-sys 0.61.2 registry+https://github.com/rust-lang/crates.io-index
    │ ╰────────────────────────────────────────────────────────────────────────┘ lock entries
    │  
    ├ windows-sys v0.59.0
      └── rustix v0.38.44
          └── which v4.4.2
              └── bindgen v0.65.1
                  └── (build) v4l2-sys-mit v0.3.0
                      └── rustcv-camera v0.4.0
                          ├── rustcv v0.4.0
                          ├── rustcv-doctor v0.4.0
                          └── rustcv-simulation v0.4.0
                              └── (dev) rustcv v0.4.0 (*)
    ├ windows-sys v0.61.2
      ├── errno v0.3.14
      │   ├── rustix v0.38.44
      │   │   └── which v4.4.2
      │   │       └── bindgen v0.65.1
      │   │           └── (build) v4l2-sys-mit v0.3.0
      │   │               └── rustcv-camera v0.4.0
      │   │                   ├── rustcv v0.4.0
      │   │                   ├── rustcv-doctor v0.4.0
      │   │                   └── rustcv-simulation v0.4.0
      │   │                       └── (dev) rustcv v0.4.0 (*)
      │   └── rustix v1.1.7
      │       └── tempfile v3.24.0
      │           └── minifb v0.28.0
      │               ├── rustcv v0.4.0 (*)
      │               └── (dev) rustcv-camera v0.4.0 (*)
      ├── home v0.5.12
      │   └── which v4.4.2 (*)
      ├── rustix v1.1.7 (*)
      ├── tempfile v3.24.0 (*)
      └── winapi-util v0.1.11
          ├── same-file v1.0.6
          │   └── walkdir v2.5.0
          │       └── criterion v0.8.2
          │           ├── (dev) rustcv v0.4.0 (*)
          │           └── (dev) rustcv-camera v0.4.0 (*)
          └── walkdir v2.5.0 (*)
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — Camera device enumeration (list_devices) (0.0s)</summary>

Command: `Camera::list_devices()`

```text
[0] Orbbec Gemini 335 RGB Camera | id=0x22130002bc50800 | bus=UVC Camera VendorID_11205 ProductID_2048 | modes=9 | resolutions=[320x180, 320x240, 424x240, 640x360, 640x480, 848x480, 960x540, 1280x720, 1920x1080]
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor (--no-capture) (1.7s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --no-capture`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         macos / aarch64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
SIMD Backend:      neon
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  1
  [0] Orbbec Gemini 335 RGB Camera
      ID:       0x22130002bc50800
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

Capture probe skipped (--no-capture or --duration 0).
   Compiling rustcv-camera v0.4.0 (<WORKSPACE>/rustcv-camera)
   Compiling rustcv-doctor v0.4.0 (<WORKSPACE>/rustcv-doctor)
    Finished `release` profile [optimized] target(s) in 1.08s
     Running `target/release/rustcv-doctor --no-capture`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 3s probe (Orbbec Gemini 335 RGB Camera) (4.1s)</summary>

Command: `cargo run -p rustcv-doctor --release -- --device 0x22130002bc50800 --duration 3`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         macos / aarch64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
SIMD Backend:      neon
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  1
  [0] Orbbec Gemini 335 RGB Camera
      ID:       0x22130002bc50800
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

--- Live Capture Probe (3s) on '0x22130002bc50800' ---
Negotiated Mode:   640x480 @ 30 fps (BGR4)
Controls Probe:
  auto_exposure:   Ok(false)
  exposure_us:     Err(ControlNotSupported("exposure_us is not supported by this AVFoundation device"))
  gain:            Err(ControlNotSupported("gain query is not supported by this backend"))

Results:
  Elapsed:         3.03 s
  Frames Delivered:54
  Frames Dropped:  0
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   17.81
  Frame Interval:  min=0.14ms  avg=41.47ms  p95=33.58ms  p99=844.50ms  max=844.50ms
    Finished `release` profile [optimized] target(s) in 0.02s
     Running `target/release/rustcv-doctor --device 0x22130002bc50800 --duration 3`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — rustcv-doctor 720p --max-fps parallel 5s soak (Orbbec Gemini 335 RGB Camera) (5.8s)</summary>

Command: `cargo run -p rustcv-doctor --release --features rustcv-camera/parallel -- --device 0x22130002bc50800 --width 1280 --height 720 --max-fps --duration 5`

```text
============================================================
  RustCV Doctor v0.4.0
============================================================
OS / Arch:         macos / aarch64
Capture Backend:   macOS AVFoundation (ObjC bridge + vImage)
SIMD Backend:      neon
TurboJPEG SIMD:    disabled (pure-Rust jpeg-decoder)
Permission Status: Granted

Detected Cameras:  1
  [0] Orbbec Gemini 335 RGB Camera
      ID:       0x22130002bc50800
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

--- Live Capture Probe (5s) on '0x22130002bc50800' ---
Negotiated Mode:   1280x720 @ 60 fps (BGR4)
Controls Probe:
  auto_exposure:   Ok(false)
  exposure_us:     Err(ControlNotSupported("exposure_us is not supported by this AVFoundation device"))
  gain:            Err(ControlNotSupported("gain query is not supported by this backend"))

Results:
  Elapsed:         5.00 s
  Frames Delivered:275
  Frames Dropped:  2
  Decode Errors:   0
  Timeouts:        0
  Effective FPS:   54.95
  Frame Interval:  min=0.33ms  avg=16.57ms  p95=19.81ms  p99=39.32ms  max=62.85ms
    Finished `release` profile [optimized] target(s) in 0.02s
     Running `target/release/rustcv-doctor --device 0x22130002bc50800 --width 1280 --height 720 --max-fps --duration 5`
```

</details>

<details>
<summary>[PASS] Stage 2: Hardware Probes — CameraControls synchronous probe (0.9s)</summary>

Command: `cargo run --example camera_controls_demo -p rustcv`

```text
=== RustCV: Synchronous CameraControls Demo ===
Permission status: Granted
Opening [0] Orbbec Gemini 335 RGB Camera (id=0x22130002bc50800)

1. Reading current control values:
  auto_exposure()     : Ok(false)
  exposure_us()       : Unsupported (exposure_us is not supported by this AVFoundation device)
  gain()              : Unsupported (gain query is not supported by this backend)

2. Probing manual/auto control setters (non-destructive):
  set_auto_exposure(true): Ok(())
  set_auto_focus(true): Unsupported (auto_focus is not supported by this AVFoundation device)
  set_auto_white_balance(true): Unsupported (auto_white_balance is not supported by this AVFoundation device)

CameraControls probe completed cleanly.
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.09s
     Running `target/debug/examples/camera_controls_demo`
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — Live preview & 640x480<->1280x720 hot-reload (Orbbec Gemini 335 RGB Camera) (48.4s)</summary>

Command: `VideoCapture::open_by_id + set_resolution + highgui`

```text
device: Orbbec Gemini 335 RGB Camera (id=0x22130002bc50800)
frames: 2462
fps: 60.0
reloads_ok: 10
reloads_fail: 0
subprocess_error: None
runtime_error: 
operator_note:
```

</details>

<details>
<summary>[PASS] Stage 3: Interactive Hardware — USB hot-unplug & replug auto-recovery (Orbbec Gemini 335 RGB Camera) (41.0s)</summary>

Command: `VideoCapture hot-unplug + hot-replug recovery`

```text
usb_camera: Orbbec Gemini 335 RGB Camera (pre_id=0x22130002bc50800, post_id=0x22130002bc50800)
pre_unplug_frames: 299
disconnect_ms: 3002
disconnect_reason: camera error: frame capture timed out
replug_detect_ms: 6926
recovered_frames: 343
recovered_fps: 28.5
phase2_subprocess_err: None
recover_err: 
operator_note:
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
