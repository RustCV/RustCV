# Changelog

All notable changes to RustCV are documented in this file.

## [Unreleased]

## [0.6.0] - 2027-01-02

### Added
- **Core `imgproc` Expansion & 16-Bit PNG (`rustcv::imgproc`, `rustcv::imgcodecs`)**:
  - **Morphology (`imgproc::morphology`)**: Added `get_structuring_element` (`Rect`, `Cross`, `Ellipse`), `erode`/`erode_into`, `dilate`/`dilate_into`, and `morphology_ex`/`morphology_ex_into` (`Open`, `Close`, `Gradient`, `TopHat`, `BlackHat`) with separable SIMD fast paths and 0 steady-state heap allocations.
  - **Binary Analysis (`imgproc::binary`)**: Added 4/8-connected `connected_components` / `connected_components_with_stats_into` (bounding boxes, areas, centroids) and exact linear-time `distance_transform` / `distance_transform_into` (`L1`, Felzenszwalb-Huttenlocher `L2`, `C`).
  - **Contours & Shape Geometry (`imgproc::contours`)**: Added Suzuki-Abe topological `find_contours` / `find_contours_into` (`External`, `List`, `CComp`, `Tree`; `None`/`Simple`) plus `contour_area`, `contour_area_signed`, `arc_length`, `bounding_rect`, `convex_hull`, `approx_poly_dp`, and `draw_contours`.
  - **Template Matching & Calibration (`imgproc::match_template`, `imgproc::calib`)**: Added summed-area-table `match_template` / `match_template_into` (all 6 OpenCV methods) + `min_max_loc`, deterministic SplitMix64 RANSAC `find_homography`, and Brown-Conrady `init_undistort_rectify_map_into` / `undistort_into`.
  - **16-Bit PNG (`imgcodecs`)**: Added native `ElementType::U16` PNG read (`ImreadMode::Unchanged`) and atomic write (`imwrite`/`imencode`) enforcing `ImageDecodeLimits`.
- **Pure-Rust `video-io` Containers, `EncodedPacket` Passthrough & `Y16` Direct Decode (`rustcv::videoio`, `rustcv-camera`)**:
  - Added opt-in `video-io` feature with pure-Rust RIFF/AVI (`AviDemuxer`/`AviMuxer`), ISO BMFF/MP4 (`Mp4Demuxer`/`Mp4Muxer`), and numbered image-sequence readers/writers powering `VideoCapture::from_file` (with `seek_frame`, `seek_timestamp_us`, `VideoDecodeLimits`) and `VideoWriter`, plus zero-decode `EncodedPacket` / `OwnedEncodedPacket` passthrough (`Mjpeg`, `H264`, `H265`).
  - Added `fcc::{H264, HEVC, H265}`, `PixelFormat::is_compressed()`, and direct `PixelFormat::Y16` decoding into `ElementType::U16` `Mat` (`FrameDecodeExt::decode_into_u16_mat{,_with_limits}`).
  - Added 3 hardware-free examples (`morphology_contours_demo`, `homography_undistort_demo`, `video_io_demo`) smoke-tested in CI.
- **Non-V4L2 Capture Backends & `rustcv-doctor --backend` (`rustcv-camera`, `rustcv-doctor`)**:
  - **Pure-Rust Userspace UVC Backend (`feature = "uvc"`)**: Added `UvcBackend` via `nusb` with pure-Rust UVC 1.1/1.5 VC/VS descriptor parser (`YUY2`/`NV12`/`Y16`/`MJPEG`), 26/34/48-byte `ProbeCommitControl` codec, bounded `UvcPayloadAssembler` (`FID`/`EOF`/`PTS`/`SCR`/`ERR`), `UvcControls` (`CameraControls`), and `FrameSlot` + `CancelHandle`.
  - **Android Camera2 NDK Backend (`target_os = "android"`)**: Added zero-bindgen `AndroidNdkBackend` (`libcamera2ndk` + `libmediandk`, API >= 24) wired as `PlatformBackend` on Android, plus pure-Rust 0-`unsafe` `pack_yuv420_888_to_nv12` (planar/semi-planar/arbitrary strides, odd dimensions, steady-state capacity reuse).
  - **Experimental Linux `libcamera` HAL Backend (`feature = "libcamera"`)**: Added zero-extra-crate `LibcameraBackend` with pure-Rust DRM FourCC/colorimetry/metadata/bounds validation (`format.rs`) and page-aligned DMABUF C++17 bridge (`bridge.h`/`bridge.cpp`).
  - **`rustcv-doctor --backend`**: Added `--backend native|uvc|libcamera` selection, compiled backend capability summary, and actionable rebuild hints (`--features uvc` / `--features libcamera`).

### Performance (`rustcv::core::parallel`, `rustcv::simd`, `rustcv::imgproc`)
- **Caller-Participating Adaptive Spin-Then-Park Pool (`core::parallel::inline_pool::InlineWorkPool`)**:
  - Replaced external Rayon caller-thread `Condvar` parking and the interim macOS `dispatch_apply_f` bridge with a pure-Rust, zero-dependency, cross-platform `InlineWorkPool` (`N - 1` persistent background workers + calling thread participating inline as `worker_id = 0`, `2 ms` user-space spin keep-alive, targeted `parked_mask` wakeups avoiding idle E-core wakeups, `200_000`-spin guard before yielding, pre-allocated 48 KiB `u64`-aligned per-worker scratch buffers eliminating per-frame stack zero-fill and macOS 16 KiB stack probes, strict-provenance Miri-verified, zero C FFI).
- **Lock-Free Parallel Dispatch & Coarse Uniform Row Stripes (`core::parallel`)**:
  - Added a lock-free seqlock global configuration mirror (`GLOBAL_CONFIG_SEQ`, `GLOBAL_NUM_THREADS`, `GLOBAL_MIN_PIXELS`, `GLOBAL_MIN_ROWS_PER_CHUNK`) eliminating `RwLock` contention on hot `parallel_config()` / dispatch paths, plus coarse uniform stripe helpers (`chunk_rows_uniform`, `for_each_uniform_row_stripe_mut`, `for_each_uniform_row_range`, `for_each_uniform_row_stripe_pair_mut`, `for_each_tile_chunk_mut`) with 0 steady-state heap allocations.
- **SIMD `cvt_color` (`BGR → HSV` LUT & 2× Unrolled `BGR → Gray`)**:
  - Replaced all per-pixel HSV integer divisions with compile-time `.rodata` Q17 reciprocal LUTs (`HSV_SDIV_LUT` / `HSV_HDIV_LUT`, exhaustively verified `0 LSB` exact) across scalar, ARM64 NEON, x86_64 AVX2, and WASM SIMD128, and unrolled `bgr_to_gray_row_{neon,avx2}` to 32 px/iter (`1.95×–2.68×` faster HSV vs `v0.5.0` Peak; `4.57×–5.35×` vs `v0.3.0` scalar; `3.33×` / `1.68×` faster than OpenCV `5.1.0` C++ at 480p / 720p 10T).
- **Fused 16-Bit SIMD Pyramids (`pyr_down_into`, `pyr_up_into`) & 2-Row Fused Vertical NEON `gaussian_blur_into`**:
  - Added 16-bit `u16` horizontal/vertical pyramid SIMD kernels across NEON/AVX2/WASM, rolling `vld*q_u8` / `vmlal_u8` / `vmlaq_u16` 5-tap NEON kernels, and 2-row fused vertical `gaussian_5tap_2rows_neon` (40% fewer vertical L1 loads, `0 LSB` exact). Moved `pyr_down_into` (5-row `u16` ring), `pyr_up_into` (3-row `u16` ring), and `gaussian_blur_into` (3-row / 6-row `u8` ring) onto `InlineWorkPool`'s persistent 48 KiB worker scratch buffers with zero new `unsafe` in `imgproc/` (`1.42×` / `1.03×` `pyr_down` and `1.36×` / `1.15×` `gaussian_blur` vs OpenCV `5.1.0` C++ at 480p / 720p 10T).
- **16-Bit Q15→Q7 SIMD `resize_into` & Fused `blob_from_image_into` (1:1 & 2:1 Fast Paths)**:
  - Added pure 16-bit `q15mulr` (`vqrdmulhq_s16` / `_mm256_mulhrs_epi16` / `i16x8_q15mulr_sat`) bilinear kernels (`resize_bilinear_vert_u8_row`, `resize_bilinear_horiz_2x_ch{1,3,4}`, `resize_bilinear_horiz_row_ch{1,3,4}`, `resize_bilinear_vert_u16_row`) shared between `resize` and `blob` (`4.83×–4.94×` faster `resize → 640×640` vs `v0.5.0` Peak / `18.70×–22.39×` vs `v0.3.0`, overtaking OpenCV `5.1.0` C++ at **1.40×–1.43×** 1T and **1.76×–2.20×** 10T; AI YOLOv8 `F32`/`F16` now **4.70×–7.14×** and `dnn::blobFromImage` `F32` **6.70×–8.22×** faster than OpenCV `5.1.0` C++ at 10T).
- **Analytical Scanline Clipping & Q16 Fixed-Point SIMD `warp_affine` / Integer `warp_perspective` & `remap`**:
  - Added `O(1)` exact analytical scanline interior clipping (`clip_linear_span`), pure-outside `fill_pixel_span`, 256-pixel re-anchored Q16 fixed-point SIMD bilinear kernels (`warp_affine_bilinear_interior_ch{1,3,4}`) across NEON/AVX2/WASM/scalar, pure-integer Q16 `u64` interior sampling for `warp_perspective`/`remap`, and parallel `remap_into` (`3.14×–3.51×` faster `warp_affine` vs `v0.5.0` Peak / `9.58×–12.74×` vs `v0.3.0`, overtaking OpenCV `5.1.0` C++ at **1.39×–1.46×** 1T and **1.06×–1.11×** 10T).
- **4-Bank Unrolled Histograms & Parallel NEON `vqtbl4q_u8` LUT Remap (`calc_hist`, `equalize_hist`)**:
  - Replaced single-bank histogram loops with 4-bank stack unrolling (`[[u32; 256]; 4]`, periodic `u64` flush), zero-alloc parallel `[AtomicU64; 256]` reduction, and ARM64 NEON in-register 4×64B `vqtbl4q_u8` LUT remap (`3.95×–5.80×` faster `equalize_hist` vs `v0.5.0` Peak, overtaking OpenCV `5.1.0` C++ at **1.84×–2.03×** 1T and **7.22×–11.29×** 10T).
- **Parallelized `clahe_into` & `canny_into` Interior Stages**:
  - Parallelized CLAHE tile histogram/CDF generation across all `eff_tx * eff_ty` tiles (4-bank histograms) and bilinear interpolation via run-length grouped Q12 `u32` LUT spans (`5.23×–6.21×` faster vs `v0.5.0` Peak / `5.37×–6.42×` vs `v0.3.0`), and parallelized Canny Stages 2 (Sobel/orientation), 3 (NMS + `u64` zero-skip deterministic seed collection), and 4 (binarization; `1.86×` faster vs `v0.5.0` Peak / `1.99×` vs `v0.3.0` at 720p) with `0 LSB` parallel parity and 0 steady-state heap allocations.
- **Updated Benchmarks ([`docs/BENCHMARKS.md`](docs/BENCHMARKS.md))**:
  - Recorded fresh Apple M4 dual-track OpenCV `5.1.0` (`oneTBB + KleidiCV 26.09` C++ + Python `cv2 5.1.0`) results showing a **`22 / 22` 10T clean sweep** on both Track 1 (`21/22` ≥ `1.05×`, `pyr_down` `720p` `1.03×` parity) and Track 2 (`1.17×–14.11×`), plus **`16 / 22` Track 1 1T wins**. Verified WASM `+simd128` bundle passes the `< 60 KiB` CI gate and `fuzz_imgproc_ops` (`197,641` runs / 16 s, 0 crashes).

### Fixed
- **Linux V4L2 Queue & Cancellation Recovery ([#155](https://github.com/RustCV/RustCV/pull/155))**:
  - Bounded buffer allocation and validated driver responses before mapping, preserved malformed frame indices for requeue, stopped the kernel queue on disconnect, and handled stale `eventfd` wakeups and long finite timeouts.
- **Scale-Invariant Affine Inversion (Refs [#133](https://github.com/RustCV/RustCV/issues/133), [#156](https://github.com/RustCV/RustCV/pull/156))**:
  - Made `warp_affine` matrix inversion scale invariant across extreme scales.
- **Undersized Stride Validation in Standalone BGR Converters ([#157](https://github.com/RustCV/RustCV/pull/157))**:
  - Rejected nonzero strides smaller than packed row width in standalone `yuyv_to_bgr_strided`, `nv12_to_bgr_strided`, and `bgra32_to_bgr_strided` converters without mutating destination buffers.
- **Preserve Stopped State Across Resolution Changes ([#158](https://github.com/RustCV/RustCV/pull/158))**:
  - Preserved stopped capture state across `set_resolution()` calls instead of spuriously restarting streams.
- **Aligned Pool Alignment Retention ([#160](https://github.com/RustCV/RustCV/pull/160))**:
  - Retained higher-alignment buffer upgrades in full `AlignedMatPool` instances instead of repeatedly re-allocating on `F32`/`SIMD_ALIGN` checkouts.
- **Odd-Width `YUYV` Row Bounds in Simulation ([#169](https://github.com/RustCV/RustCV/pull/169))**:
  - Bounded odd-width `YUYV` frame generation in `rustcv-simulation` strictly within each row stride.
- **Composite Multi-Stream & Bulk UVC Hardware Fixes (`rustcv-camera`)**:
  - Grouped composite UVC `VideoControl` / `VideoStreaming` interfaces via `VC_HEADER.baInterfaceNr` (fixing cross-talk on multi-node devices such as Orbbec Gemini 335).
  - Added `push_bulk_transfer` multi-transfer Bulk payload continuation, deferred `EOF`, ZLP termination, coalesced `dwMaxPayloadTransferSize` splitting, corrupt-header resync, and `max_output_bytes` enforcement.
  - Added bounded `drain_cancelled_queue`, `clear_halt()` on idle Bulk teardown, and automatic `VS_COMMIT SET_CUR` re-transmission after `clear_halt()` recovery during `Stall`/`Fault` and hot-reload.
- **`camera_demo` Backend Selection & Hardening (`rustcv`)**:
  - Added `--backend native|uvc|libcamera`, `--device <INDEX|ID>`, `--width`, `--height`, and `--help` flags, plus a `3s` capture timeout and `500ms` spacebar reload debounce.
- **Miri Scalar Fallback Routing**:
  - Routed `cfg(miri)` builds to pure-Rust scalar fallback kernels in `rustcv::simd` and `rustcv_camera::simd` (updating `simd_backend()` unit assertions cleanly).

### Changed & Architecture
- **Modular Refactoring of Large Source Files (100% SemVer-Compatible with `v0.5.1`)**:
  - Split `rustcv-camera/src/decode.rs` into `decode/{mod,parallel,dht,mjpeg,yuv_rgb,tests}.rs` (syncing `.github/workflows/macos-ci.yml` and `rustcv/tests/ci_workflow_contract.rs`).
  - Split `rustcv/src/imgproc/filter.rs` into `filter/{mod,blur,edges,contrast,tests}.rs`.
  - Split `rustcv/src/core/mat.rs` into `mat/{mod,types,scratch,view,tests}.rs`.
  - Split `rustcv/src/imgcodecs/mod.rs` into `imgcodecs/{mod,decode,encode,tests}.rs`.
  - Split `rustcv-camera/src/backend/macos/bridge.m` into `bridge_internal.h` + focused Objective-C translation units (`bridge.m`, `bridge_pixel.m`, `bridge_discovery.m`, `bridge_controls.m`), updating `build.rs`, `ci.yml`, and `camera_lifecycle_and_metadata.rs`.
- **Dual `Mat` Boundary Contract ([ADR-0001](docs/adr/0001-camera-mat-vs-core-mat-boundary.md))**:
  - Documented the Pre-1.0 contract scoping `rustcv_camera::Mat` to 8-bit `BGR24` capture decode buffers, `Frame<'_>`/`RawFrame<'_>`/`OwnedFrame` as the universal raw transport (`Y16`, `P010`, future `Z16`/RAW/encoded passthrough), and `rustcv::Mat` as the universal multi-type/multi-layout compute & tensor container.

### Security & Verification
- **Isolated `cargo-fuzz` Harness (`tools/fuzz/`)**:
  - Added 6 libFuzzer targets (`fuzz_mjpeg_dht_and_decode`, `fuzz_imgcodecs_imdecode`, `fuzz_dlpack_import`, `fuzz_imgproc_ops`, `fuzz_video_container_demux`, `fuzz_uvc_descriptor_and_payload`) under `tools/fuzz/`, excluded from the root workspace so `libfuzzer-sys` never affects `Cargo.lock` or published crates.
- **VI v2.0 SVG Brand Identity & Product-Grade Documentation**:
  - Added adaptive dark/light Optical Field-of-View C·V SVG assets (`assets/images/*.svg`), updated all 5 READMEs to adaptive `<picture>` SVGs with plain-language product docs, and upgraded `rustcv.org` with adaptive `favicon.svg` and hover-triggered FOV ray-surge inline SVGs.
- **Dedicated Miri & Fuzz CI Workflow (`.github/workflows/security-verify.yml`)**:
  - Added strict `paths`-whitelisted, weekly-scheduled CI running Miri (`-Zmiri-strict-provenance`) across `core`, Wave 2 `imgproc`, `videoio::container`, and pure-Rust `rustcv-camera` (`hal`, `decode`, `uvc`, `android::yuv`, `libcamera::format`) modules, and smoke-fuzzing all 6 libFuzzer targets (covered by `ci_workflow_contract.rs`).

## [0.5.1] - 2026-12-31

Patch release focusing on cross-platform soundness, memory/resource-limit hardening, zero-allocation MJPEG decoding, and release workflow security. Fully SemVer-compatible with `v0.5.0`.

### Performance & Camera Decoding (`rustcv-camera`)
- **Zero-Allocation Direct YCbCr → BGR MJPEG Decode ([#15](https://github.com/RustCV/RustCV/pull/15), [#16](https://github.com/RustCV/RustCV/issues/16))**:
  - Enabled direct `YCbCr → BGR` decoding into reusable `Mat` backing storage on the default `zune-jpeg` backend with strict UVC parity (`strict_mode(true)`), eliminating intermediate RGB buffers and steady-state heap allocations.
- **MJPEG Resource-Limit & Pre-Decode Hardening ([#78](https://github.com/RustCV/RustCV/issues/78), [#79](https://github.com/RustCV/RustCV/issues/79), [#87](https://github.com/RustCV/RustCV/issues/87), [#145](https://github.com/RustCV/RustCV/issues/145))**:
  - Enforced pre-decode EOI validation (`has_eoi_after_sos`), `SOF` + `FrameDecodeLimits` checks before Annex K Huffman table repair allocation, and exact MCU-rounded progressive/multi-scan working-set accounting across both `zune-jpeg` and `turbojpeg` (including 4-bpp CMYK staging and `JBLOCK` caps), plus RAII `ScratchStageGuard` rollback.
- **Stream Metadata & Statistics Atomicity ([#88](https://github.com/RustCV/RustCV/issues/88))**:
  - Guarded `Camera::read_decoded()` so malformed frame headers (`0x0`, `PixelFormat::Other(_)`, or `seq == u64::MAX`) never overwrite resolved camera geometry/format or saturate `frames_dropped`.

### Platform Backend Soundness & Safety
- **Windows Media Foundation / MSMF ([#66](https://github.com/RustCV/RustCV/issues/66), [#72](https://github.com/RustCV/RustCV/issues/72), [#73](https://github.com/RustCV/RustCV/issues/73), [#74](https://github.com/RustCV/RustCV/issues/74), [#75](https://github.com/RustCV/RustCV/issues/75), [#82](https://github.com/RustCV/RustCV/issues/82), [#83](https://github.com/RustCV/RustCV/issues/83), [#109](https://github.com/RustCV/RustCV/issues/109), [#112](https://github.com/RustCV/RustCV/issues/112))**:
  - Replaced `MfRuntime` with a `Mutex + Condvar` state machine and off-callback MTA shutdown thread (`release_mf_deferred`), and switched all `ACTIVE_SCOPED_COM` accesses to `try_with`.
  - Deferred `IMFSourceReader` / `IMFMediaSource::Shutdown()` teardown when callbacks exceed the drain timeout (`defer_teardown_until_idle`), retained `stopping` on drain timeout, and fenced `OnReadSample` callbacks with a monotonic stream `generation`.
  - Hardened COM UTF-16 string decoding with `CoTaskMemGuard` + alignment/length checks, removed unbounded `IMF2DBuffer::Lock2D`, added `#[must_use]` RAII `BufferLockGuard` for `Unlock2D()`/`Unlock()`, and replaced saturating buffer math with `checked_calculate_buffer_size`, `FrameDecodeLimits`, and fallible `try_reserve_exact`.
- **macOS AVFoundation ([#58](https://github.com/RustCV/RustCV/issues/58), [#85](https://github.com/RustCV/RustCV/issues/85), [#103](https://github.com/RustCV/RustCV/issues/103), [#104](https://github.com/RustCV/RustCV/issues/104), [#105](https://github.com/RustCV/RustCV/issues/105), [#107](https://github.com/RustCV/RustCV/issues/107), [#142](https://github.com/RustCV/RustCV/pull/142))**:
  - Enforced `FrameDecodeLimits` across requested/native capture formats, preset fallback, source stride, vImage scratch, and fallible Rust staging (`PR #142`, thanks `@onenewcode`!).
  - Released `lockForConfiguration:` immediately after `[session commitConfiguration]` (eliminating cross-thread `Send` unlock hazards and indefinite lock retention) and guarded hardware control setters against nested locking.
  - Added pre-lock `CVPixelBufferIsPlanar` and post-lock overflow-checked `CVPixelBufferGetDataSize` span validation, bounded all float-to-integer casts and filtered `NaN`/`INFINITY` FPS ranges, and checked `pthread_mutex_init`/`pthread_cond_init`, `clock_gettime`, and fatal condvar wait errors.
- **Linux V4L2 ([#80](https://github.com/RustCV/RustCV/issues/80), [#81](https://github.com/RustCV/RustCV/issues/81), [#102](https://github.com/RustCV/RustCV/issues/102))**:
  - Opened device nodes with `O_NONBLOCK` + `fstat(S_IFCHR)` validation and prevented relative path traversal on non-absolute device identifiers (`resolve_v4l2_device_path` / `parse_canonical_u32`).
  - Bounded all `VIDIOC_ENUM_*` driver enumeration loops via `bounded_v4l2_enum` with `checked_add(1)` and handled transient `EAGAIN` on `VIDIOC_DQBUF` under a shared deadline.

### Core Library Hardening (`rustcv`)
- **Image Codecs (`rustcv::imgcodecs`) ([#76](https://github.com/RustCV/RustCV/issues/76), [#148](https://github.com/RustCV/RustCV/issues/148), [#149](https://github.com/RustCV/RustCV/issues/149))**:
  - Made `imwrite()` atomic via unique sibling temporary files (`create_new(true)` + `TempFileGuard` + Windows-safe close-before-rename) with pre-filesystem JPEG/BMP dimension validation so failed encodes never truncate existing files.
  - Hardened `imread_with_limits` / `imdecode_with_limits` with regular-file checks, TOCTOU-safe `File::take`, JPEG progressive/multi-scan working-set caps, and PNG `eXIf` chunk pre-decode caps.
- **VideoIO, DLPack, Drawing & Filters ([#48](https://github.com/RustCV/RustCV/issues/48), [#57](https://github.com/RustCV/RustCV/pull/57), [#77](https://github.com/RustCV/RustCV/issues/77), [#95](https://github.com/RustCV/RustCV/issues/95), [#96](https://github.com/RustCV/RustCV/issues/96), [#97](https://github.com/RustCV/RustCV/issues/97))**:
  - Added panic-safe RAII `MatDecodeGuard` and full `Mat` layout validation across `videoio` decode entry points.
  - Added default `512 MiB` broadcast-stride materialization cap and explicit `*_with_max_bytes` APIs in `core::dlpack`.
  - Bounded `clahe_into()` to `MAX_CLAHE_TILES = 65_536` (`16 MiB` LUT cap), validated `Font::from_bytes` metrics and glyph raster bounds in `imgproc::drawing`, and returned early for `< 3×3` images in `canny_into`.

### Release Workflow Security
- Hardened `.github/workflows/release.yml` ([#59](https://github.com/RustCV/RustCV/issues/59), [#60](https://github.com/RustCV/RustCV/issues/60), [#144](https://github.com/RustCV/RustCV/issues/144)) with `env:`-isolated inputs, strict full-string SemVer regex validation, detached tag checkout, and `--` option terminators for `git describe`.

## [0.5.0] - 2026-12-28

### Added
- **Core Data Model Extensions, 64-Byte Alignment & `MatPool` (`rustcv::core`)**:
  - Added zero-dependency IEEE-754 half-precision `F16` (`#[repr(transparent)]` over `u16` with exact round-to-nearest-ties-to-even `f32` conversion), `ElementType::{I16, F16}`, and explicit `TensorLayout::{Hwc, Chw}` planar channel-first layout on `Mat` (with strict HWC guards across `drawing`, `highgui`, `imgcodecs`, and `videoio`).
  - Added `AlignedBuf` (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`), `Mat::try_new_aligned` / `ensure_size_aligned`, and best-fit recycling `MatPool` / `PooledMat` verified to perform 0 steady-state heap allocations.
- **Image Pyramids & Histograms (`rustcv::imgproc::{pyramid, hist}`)**:
  - Added separable 5×5 Gaussian pyramids (`pyr_down`/`pyr_down_into`, `pyr_up`/`pyr_up_into`) and zero-allocation stack histograms / equalization (`calc_hist*`, `calc_hist_view*`, `equalize_hist*`) with Golden Reference and zero-alloc verification.
- **Cross-Architecture SIMD Engine & RISC-V 64 Support (`rustcv::simd_backend`, `rustcv_camera::simd_backend`)**:
  - Added unified `simd_backend() -> &'static str` (`"neon"`, `"avx2"`, `"wasm-simd128"`, or `"scalar"`) across `rustcv`, `rustcv-camera`, and `rustcv-doctor`.
  - Added bit-exact (`0 LSB`) ARM64 NEON, x86_64 AVX2, WASM SIMD128, and branchless `as_chunks` RISC-V-friendly scalar kernels for YUYV/NV12 decoding, color conversion, bilinear resize vertical blending, Gaussian blur, exact Q24 reciprocal box blur, and Sobel gradients (`tests/simd_parity.rs`).
  - Rebuilt the website WASM demo with `-C target-feature=+simd128` + `wasm-opt --enable-simd` at **46,182 bytes (~45.1 KiB; ~20.2 KiB gzip)** (`< 60 KiB` gate).
  - Added official **RISC-V 64 (`riscv64gc-unknown-linux-gnu`)** support in `deny.toml` and CI (`riscv64-cross` cross-compile + real `qemu-riscv64` runtime test suite).
- **Controllable Multi-Core Parallelism (`parallel` Feature)**:
  - Added opt-in `parallel = ["dep:rayon", "rustcv-camera?/parallel"]` with `ParallelConfig`, `set_parallel_config`, and scoped `ParallelPool::install` (sharing one bounded `Arc<rayon::ThreadPool>` across `rustcv` and `rustcv-camera` with zero duplicate threads and worker priming).
  - Parallelized YUYV/NV12 decoding, `cvt_color_into`, `resize_into`, `letterbox_into`, `warp_affine_into`, `warp_perspective_into`, `gaussian_blur_into`, `sobel_into`, and `blob_from_image_into` with bit-exact parity (`tests/parallel_parity.rs`) and **0 steady-state heap allocations** (`tests/zero_alloc.rs --features parallel`).
- **AI / VLA Zero-Copy Inference Bridge**:
  - Added single-pass fused `blob_from_image` / `blob_from_image_into` (`BlobConfig::{yolov8, imagenet, vla_clip}`) fusing Letterbox/Resize + `BGR→RGB` + `(px * scale - mean) / std` + `HWC→CHW` (`F32`/`F16`) via stack-resident 256-entry LUTs (**~326 µs / 3,067 FPS** for `1280×720 → [1,3,640,640] F32` on Apple M4; **38.5 µs / 44.2× faster** than Python `cv2 5.1.0` + NumPy `F16` on 24-thread AVX2 Linux).
  - Added pure-Rust zero-dependency CPU **DLPack v1.0** C ABI (`DLTensor`, `DLManagedTensor`, `DLManagedTensorVersioned`, `DlPackView`, `DlPackTensor`, `DlPackTensorVersioned`) with sound `deleter` lifecycle, zero-copy borrowed views, and validated CPU import (`as_mat_view`, `to_mat`).
  - Added opt-in `ndarray` feature (`Mat::as_array_view3`, `as_array_view_mut3`, `as_array_view4`, `as_array_view_mut4`, `from_array_view3`, plus `MatView`/`MatViewMut` ROI views).
- **Examples, Dual-Track OpenCV Benchmarks, Hardware QA & `rustcv-simulation` Publishing**:
  - Added hardware-free `pyramid_hist_demo`, `simd_parallel_demo`, and `dlpack_blob_demo` examples smoke-tested in CI.
  - Added the reproducible dual-track OpenCV `5.1.0` benchmark harness (`tools/bench-opencv`), published `v0.5.0` NEON/AVX2 & parallel benchmarks in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), and added the OpenCV migration cheat sheet in [`docs/OPENCV_MIGRATION.md`](docs/OPENCV_MIGRATION.md).
  - Published sanitized 4-platform real-machine `v0.5.0` hardware QA reports (`linux-x86_64`, `macos-aarch64`, `macos-x86_64`, `windows-x86_64`) in [`docs/test-reports/v0.5.0/SUMMARY.md`](docs/test-reports/v0.5.0/SUMMARY.md) and enabled crates.io publishing for `rustcv-simulation`.

### Migration Guide (`v0.4` → `v0.5`)
1. **`Mat.layout` field (`TensorLayout::{Hwc, Chw}`)**:
   - `Mat` now carries an explicit `pub layout: TensorLayout` field (`TensorLayout::Hwc` by default; `TensorLayout::Chw` for planar AI/VLA tensors produced by `blob_from_image*` or imported via DLPack).
   - All existing constructors (`Mat::empty`, `Mat::try_new*`, `Mat::from_raw_parts*`) default to `TensorLayout::Hwc` with **zero code changes required**. Only downstream code matching `Mat` via exhaustive struct patterns without `..` should add `layout` or `..`.
2. **New `ElementType::{I16, F16}` variants**:
   - `ElementType` (`#[non_exhaustive]` since `v0.3.0`) adds `I16` and `F16` while preserving existing `U8`, `U16`, and `F32` discriminants.

## [0.4.0] - 2026-12-27

### Added
- **Pluggable Camera HAL (`rustcv_camera::hal`)**:
  - Introduced the public zero-cost `CameraBackend` trait (`open`, `start`, `stop`, `dequeue`, `cancel_handle`, `controls`) and `impl CameraBackend for Box<dyn CameraBackend>`, powering generic `Camera<B: CameraBackend = PlatformBackend>` and `VideoCapture::from_backend(...)` with zero overhead on default native backends.
  - Added dual timestamps (`sensor_timestamp_us` + `host_arrival_timestamp_us`), `ClockDomain`, `ColorSpace`/`ColorRange`, and optional physical `FrameMetadata` on `RawFrame`, `Frame`, and `OwnedFrame`.
  - Added `DeviceInfo` (with `id`, USB `bus_info`, and `supported_modes`), `CameraMode`, `PermissionStatus`, `StreamStats` (delivered/dropped/decode error telemetry), thread-safe `CancelHandle`, reusable Always-Latest `FrameSlot`, and `FrameDecodeLimits`.
  - Reserved high-bit-depth `PixelFormat::{Y16, P010}` and added structured `CameraError::{Timeout, Disconnected, PermissionDenied, Cancelled, ControlNotSupported}`.
  - Implemented `CameraBackend` directly for `rustcv-simulation::SimulatedCamera` and deprecated legacy `videoio::FrameSource` (kept via compatibility adapter).
- **Device Discovery, Pre-Flight Permissions & Hardware Controls**:
  - Added `Camera::list_devices()`, `Camera::open_by_id()`, `Camera::permission_status()`, and `Camera::request_permission()` (and mirrored helpers on `rustcv::VideoCapture`).
  - Added the synchronous `CameraControls` trait (`set_auto_exposure`, `auto_exposure`, `set_exposure_us`, `exposure_us`, `set_gain`, `gain`, `set_auto_focus`, `set_focus`, `set_auto_white_balance`, `set_white_balance_kelvin`) across Linux V4L2 (`VIDIOC_G_CTRL`/`S_CTRL`/`QUERYCTRL`), Windows MSMF (`IAMCameraControl`/`IAMVideoProcAmp`), and macOS AVFoundation (`AVCaptureDevice`).
  - Added optional `tracing` feature in `rustcv-camera`.
- **Diagnostics CLI, Examples, Dual License & Production CI Gates**:
  - Added standalone workspace CLI crate `rustcv-doctor` (`cargo install rustcv-doctor` / `cargo run -p rustcv-doctor --release`) reporting OS backend, camera permissions, USB bus topology, native modes, control availability, and a 3-second real capture jitter/drop soak probe, plus initial Hardware Compatibility List (`docs/HCL.md`).
  - Added guided cross-platform QA harness (`tools/qa` + `scripts/qa-{linux,macos,windows}.*`) and published sanitized real-machine verification reports across Linux (V4L2), macOS (AVFoundation), and Windows (MSMF) in [`docs/test-reports/v0.4.0/SUMMARY.md`](docs/test-reports/v0.4.0/SUMMARY.md).
  - Added 5 standalone `v0.4.0` examples (`list_cameras`, `custom_backend_demo`, `cancel_timeout_rollback_demo`, `camera_controls_demo`, and `rustcv-camera/examples/colorimetry_and_limits_demo`) and enabled `#![warn(missing_docs)]` on `rustcv-camera` and `rustcv-doctor`.
  - Adopted Rust-standard **`MIT OR Apache-2.0`** dual licensing with `LICENSE-MIT`, `LICENSE-APACHE`, and Apache-2.0 `NOTICE`.
  - Upgraded CI with ARM64 Linux (`aarch64-unknown-linux-gnu`) cross-compile verification, real Linux V4L2 `vivid` kernel driver integration testing (`rustcv-camera/tests/vivid_v4l2.rs`), and `cargo-semver-checks`.

### Changed & Hardened
- **Atomic `set_resolution` Rollback**: If hot-reloading a new resolution fails to open or start, `Camera::set_resolution` automatically rolls back to the previous working configuration instead of leaving the camera handle broken.
- **Strict Colorimetry-Aware Decoders & MJPEG DHT Repair (`rustcv-camera/src/decode.rs`)**:
  - Added `BT.601`/`BT.709`/`BT.2020` + `Limited`/`Full` YUV→BGR conversion matrices for `YUYV`/`NV12`, propagating output colorimetry all the way through `rustcv_camera::Mat` to `rustcv::Mat`.
  - Added automatic ISO/IEC 10918-1 Annex K Huffman table (`DHT`) injection (`ensure_mjpeg_huffman_tables`) for UVC MJPEG streams omitting standard Huffman tables, plus pre-allocation `FrameDecodeLimits` enforcement.
- **Linux V4L2 (`rustcv-camera/src/backend/linux/`)**: `EINTR`-safe `ioctl` retries, `O_RDWR | O_CLOEXEC`, `EACCES` → `PermissionDenied`, `poll()` timeout + `eventfd` cancellation before `VIDIOC_DQBUF`, strict `index`/`bytesused` bounds checks, V4L2 colorimetry read-back, and `// SAFETY:` invariants on all `unsafe` blocks.
- **macOS AVFoundation (`rustcv-camera/src/backend/macos/`)**: `pthread_cond_timedwait` timeout & `avf_camera_cancel` wakeups, `AVF_ERR_PERMISSION` → `PermissionDenied`, modern deterministic `AVCaptureDeviceDiscoverySession` sorted by `uniqueID`, `avf_list_devices` FFI, and strict `kCVPixelFormatType_32BGRA` callback format validation.
- **Windows MSMF (`rustcv-camera/src/backend/windows/`)**: Fixed negative-pitch (`pitch < 0`) bottom-up scanline copy order in `copy_from_2d_buffer`, serialized `MFStartup`/`MFShutdown` with per-thread COM ownership (no cross-thread `CoUninitialize`), switched to `FrameSlot` with timeout/cancel/`hrstatus` USB disconnect propagation, mapped `E_ACCESSDENIED` → `PermissionDenied`, and normalized `lltimestamp` to the host monotonic epoch.

## [0.3.1] - 2026-12-26

### Fixed
- **Unified cross-platform lexicographic camera format negotiation ([#11](https://github.com/RustCV/RustCV/issues/11), [#12](https://github.com/RustCV/RustCV/pull/12))**:
  - Fixed Linux (V4L2) and Windows (MSMF) format negotiation selecting bandwidth-throttled uncompressed `YUYV` (`10 fps` at 720p, `5 fps` at 1080p) over `MJPEG` (`30 fps`) when requesting explicit frame rates such as `.resolution(1280, 720).fps(30)` with default features (`turbojpeg` disabled).
  - Extracted a shared, platform-independent negotiation engine (`rustcv-camera/src/negotiate.rs`) enforcing strict lexicographic priority (`explicit pixel_format` → `resolution_distance` → `achievable/max FPS` with `±0.5 fps` NTSC fractional tolerance → `format_penalty` tie-breaker), backed by 13 hardware-free unit tests.
  - **Linux (V4L2)**: Always enumerates frame intervals (`DISCRETE`, `CONTINUOUS`/`STEPWISE`, with graceful `Unknown` fallback for virtual/ISP drivers), supports `CONTINUOUS`/`STEPWISE` frame sizes, skips undecodable `PixelFormat::Other(_)` during auto-selection, applies exact rational `timeperframe` via `VIDIOC_S_PARM`, and reads back rounded FPS (`VIDIOC_G_PARM` fallback).
  - **Windows (MSMF)**: Uses exact rational `MF_MT_FRAME_RATE` values (avoiding integer truncation of `30000/1001 ≈ 29.97 fps`) and reads back the driver's actual applied `IMFMediaType` via `GetCurrentMediaType`.
  - **macOS (AVFoundation)**: Aligned `bridge.m` to strict lexicographic tuple comparison (`AvfModeKey`), added active frame-duration read-back, and strictly enforces explicit `pixel_format` requests (`Bgra32` only; other raw formats return `CameraError::FormatNotSupported`).
  - Thanks to `@onenewcode` for the detailed real-hardware report and Debian 13 verification!

## [0.3.0] - 2026-12-25

### Breaking Changes
- **Structured error API (`anyhow::Result` → `rustcv::Result<T>`)**: Public fallible functions across `rustcv` now return `rustcv::Result<T>` backed by the strongly typed `RustCvError` (`thiserror`) enum (`Camera`, `InvalidDimensions`, `InvalidRoi`, `UnsupportedFormat`, `UnsupportedChannels`, `MemoryLimitExceeded`, `ImageCodec`, `Window`, `Io`) instead of `anyhow::Result`. `RustCvError`, `ElementType`, `ColorSpace`, `ImreadMode`, and `ImageFormat` are marked `#[non_exhaustive]` for forward-compatible additions.
- **Expanded `Mat` public fields (`elem_type`, `color_space`, `color_range`)**: `Mat` now carries explicit element-type and colorimetry metadata. Callers constructing `v0.2` struct literals (`Mat { data, rows, cols, step, channels }`) should switch to `Mat::from_raw_parts` or `Mat::try_new`.
- **OpenCV-compatible blocking `highgui::wait_key(0)`**: `highgui::wait_key(0)` now blocks indefinitely until a key is pressed or the last open window closes (matching OpenCV's `cv::waitKey(0)`). Use `wait_key(1)` for live polling loops.
- **Removed 8.2 MB bundled `font.ttf` & `embedded-font` feature**: Deleted `rustcv/src/assets/font.ttf` and removed the `embedded-font` feature, shrinking the packaged `rustcv` `.crate` tarball from **8.3 MB → ~152 KiB** (`< 200 KiB` CI gate). The built-in 95-character printable ASCII 5×7 bitmap font is now the zero-payload default for `imgproc::put_text`. For arbitrary TrueType/Unicode/CJK rendering, enable the optional `ttf-font` feature and load your own font via `Font::from_file` or `Font::from_bytes` with `put_text_with_font`.
- **Fine-grained Cargo feature gates**: Replaced `default = ["embedded-font"]` with `default = ["camera", "highgui", "imgcodecs"]` plus optional `ttf-font` (`ab_glyph`) and `turbojpeg`. With `default-features = false`, `rustcv` pulls **zero** `image`, `minifb`, `ab_glyph`, or `rustcv-camera` dependencies.
- **Explicit MSRV (`1.88`)**: Locked `rust-version = "1.88"` across the workspace (verified in CI against Rust `1.88.0`).
- **Renamed low-level `rustcv-camera` example**: Renamed `rustcv-camera/examples/camera_demo.rs` to `raw_camera_demo.rs` to eliminate the Cargo output filename collision warning with `rustcv/examples/camera_demo.rs`.

### Added
- **Multi-Type `Mat`, Colorimetry & Zero-Copy ROI (`rustcv::core::mat`)**:
  - Added `ElementType::{U8, U16, F32}`, `ColorSpace::{Srgb, Bt601, Bt709}`, and `ColorRange::{Full, Limited}` metadata.
  - Added fallible `Mat::try_new`, `Mat::try_new_with_type`, `Mat::from_raw_parts`, `Mat::ensure_size`, `row_bytes_mut`, `at_bgr`, `at_bgr_mut`, `at_u16`, `at_f32`, `clone_packed`, and reusable `ScratchBuf` for zero-allocation pipelines.
  - Guarded all allocation & stride math against integer overflow and `isize::MAX` slice-length limits via `checked_mul` and `Vec::try_reserve_exact`.
  - Added bounds-checked zero-copy ROI views (`MatView`, `MatViewMut`) via `Mat::roi(rect)` and `Mat::roi_mut(rect)`.
- **Pure-Rust `imgproc` Suite (15+ Operators with Zero-Alloc `*_into` Counterparts)**:
  - **Color & Transforms**: `cvt_color`/`cvt_color_into` (`BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`, `BgrToHsv`, `BgraToBgr`, `BgrToBgra`), `flip`/`flip_into` (`Horizontal`, `Vertical`, `Both`), `rotate`/`rotate_into` (`Rotate90Cw`, `Rotate180`, `Rotate90Ccw`).
  - **Resize & Geometry**: `resize`/`resize_into` (`Interpolation::{Nearest, Bilinear}`), `letterbox`/`letterbox_into` returning `LetterboxInfo` (with `map_point_to_src` and `map_rect_to_src` for YOLO/VLA bounding-box projection), `get_rotation_matrix_2d`, `BorderMode::{Constant, Replicate}`, `warp_affine`/`warp_affine_into`, `warp_perspective`/`warp_perspective_into`, and general `F32` lookup-table `remap`/`remap_into`.
  - **Filtering, Edges, Thresholding, CLAHE & Colormaps**: `gaussian_blur`/`gaussian_blur_into` (`BlurKernel::{Size3, Size5}`), `box_blur`/`box_blur_into`, `sharpen`/`sharpen_into`, `sobel`/`sobel_into`, full 4-stage `canny`/`canny_into`, `threshold`/`threshold_into` (`ThresholdType::{Binary, Mean, Otsu}` returning the applied threshold), `clahe`/`clahe_into`, and `apply_color_map`/`apply_color_map_into` (`ColorMap::{Jet, Inferno}`) — implemented in 100% safe Rust.
  - **2D Drawing**: Expanded `drawing` with `line`, `circle`, `polylines`, filled primitives (`thickness < 0`), full 95-char ASCII 5×7 `put_text`, optional `ttf-font` (`Font` + `put_text_with_font`), and 1-channel/3-channel strided safety.
- **Hardened `imgcodecs`, `highgui` & `videoio` ergonomics**:
  - Upgraded `image` `0.24` → `0.25` (`>= 0.25.4`); added in-memory `imdecode`/`imencode`, `ImreadMode`, 1/3/4-channel strided encoding, automatic **EXIF Orientation (`1`–`8`)** handling, and `ImageDecodeLimits` decompression-bomb defense.
  - Hardened `highgui` (`minifb 0.28`, `thread_local!` + `std::sync::OnceLock` (zero `unsafe`) replacing `once_cell`): OpenCV-compatible blocking `wait_key(0)`, window close detection, `is_window_open`, `destroy_window`, expanded key mapping, 1/3/4ch stride support, and `set_target_fps(0)`.
  - Re-exported `VideoCapture` directly at the crate root (`rustcv::VideoCapture`, in addition to `rustcv::videoio::VideoCapture` and `rustcv::prelude::*`).
- **Verification, Benchmarks, Examples & Governance**:
  - Added Golden Reference tests (`rustcv/tests/golden_imgproc.rs`, `max_abs_diff <= 1`) and a custom `#[global_allocator]` test (`rustcv/tests/zero_alloc.rs`) proving **0 steady-state heap allocations** across every `*_into` operator and drawing primitive.
  - Added Criterion benchmarks (`rustcv/benches/imgproc.rs`) and published scalar baseline numbers in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
  - Added 7 hardware-free per-feature examples (`mat_roi_demo`, `imgcodecs_demo`, `color_transform_demo`, `drawing_demo`, `resize_letterbox_demo`, `warp_remap_demo`, `filter_edges_demo`) smoke-tested in CI alongside `simulation_demo` (8 hardware-free / 9 total).
  - Unified `website/wasm/src/lib.rs` to call `rustcv::imgproc::*_into` directly (deleting all hand-rolled WASM CV loops) while shrinking the website `.wasm` bundle to **43,549 bytes (~42.5 KiB; ~19.0 KiB gzip)** (`lol_alloc`, `panic = "abort"`, LTO, and `wasm-opt -Oz`).
  - Added `SECURITY.md`, `deny.toml` (`cargo-deny` CI audit), GitHub Issue Templates, `#![warn(missing_docs)]` + Rustdoc `-D warnings` CI gate, MSRV `1.88.0` CI gate, and automated crate (`< 200 KiB`) / WASM (`< 60 KiB`) size gates.

### Migration Guide (`v0.2` → `v0.3`)
1. **Replace `anyhow::Result` with `rustcv::Result` & handle `#[non_exhaustive]` enums**:
   ```rust
   // Before (v0.2)
   // use anyhow::Result;
   // fn main() -> Result<()> { ... }

   // After (v0.3)
   use rustcv::Result;
   fn main() -> Result<()> { ... }
   ```
   (`RustCvError` implements `std::error::Error + Send + Sync + 'static`, so `?` still integrates seamlessly if your application uses `anyhow::Result` internally. Because `RustCvError`, `ElementType`, `ColorSpace`, `ImreadMode`, and `ImageFormat` are `#[non_exhaustive]`, include a `_ => ...` wildcard arm when matching them in downstream crates.)
2. **Replace `v0.2` `Mat` struct literals with safe constructors**:
   - `Mat` now has public `elem_type`, `color_space`, and `color_range` fields. Replace direct `Mat { data, rows, cols, step, channels }` struct literals with `Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8)` or `Mat::try_new(rows, cols, channels)`.
3. **Update `highgui::wait_key(0)` & optional `VideoCapture` imports**:
   - `highgui::wait_key(0)` now blocks until a key is pressed or the last window closes (matching OpenCV `waitKey(0)`). Keep using `wait_key(1)` for continuous preview loops.
   - `VideoCapture` is now also re-exported at `rustcv::VideoCapture` (in addition to `rustcv::prelude::*` and `rustcv::videoio::VideoCapture`).
4. **TrueType fonts (`embedded-font` → `ttf-font`)**:
   - If you only need ASCII HUD telemetry (`put_text`), no changes are required—the 5×7 bitmap renderer is now built in by default with zero font payload.
   - If you require custom TrueType / Unicode / CJK glyphs:
     ```toml
     rustcv = { version = "0.3", features = ["ttf-font"] }
     ```
     ```rust
     use rustcv::imgproc::{put_text_with_font, Font, Point, Scalar};
     let font = Font::from_file("path/to/font.ttf")?;
     // ~28 px tall; font_scale * 20 px
     put_text_with_font(&mut mat, "你好 RustCV", Point::new(16, 40), 1.4, Scalar::all(255), &font);
     ```
5. **Minimal Edge / WASM Feature Configuration**:
   ```toml
   # Headless Linux/macOS/Windows edge camera without GUI or image codecs:
   rustcv = { version = "0.3", default-features = false, features = ["camera"] }

   # Pure-Rust core + imgproc (including wasm32-unknown-unknown):
   rustcv = { version = "0.3", default-features = false }
   ```

---

## [0.2.1] - 2026-12-24

### Added
- **Cross-platform `CameraConfig::max_fps()`**: Opt-in API to select the highest hardware frame rate supported at the negotiated resolution across Linux V4L2 (`VIDIOC_ENUM_FRAMEINTERVALS`), macOS AVFoundation, and Windows MSMF, while keeping `Camera::open(0)` on a safe `640x480 @ 30fps` default.
- **Project Planning & Production Standards (`docs/`)**: Added [`ROADMAP.md`](docs/ROADMAP.md), [`PRODUCTION_STANDARDS.md`](docs/PRODUCTION_STANDARDS.md) (38-point commercial-grade checklist), and [`IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).

### Fixed
- **macOS AVFoundation native `activeFormat` & UVC discrete FPS negotiation (`bridge.m`)**: Fixed exact-float mismatch against UVC discrete frame-rate ranges (e.g. `30.000030` / `60.000240`) that previously left high-FPS UVC cameras (such as Orbbec Gemini 335) stuck at 15fps; now selects native `AVCaptureDeviceFormat` directly (zero `vImage` scaling when native resolution matches), reports actual negotiated FPS in `ResolvedConfig.fps`, and guards against buffer-size overflow and `NULL` allocations.
- **Examples**: Updated all hardware camera examples (`rustcv/examples/camera_demo.rs`, `rustcv-camera/examples/{camera_demo,zero_copy_demo,resolution_bench}.rs`) to use `.max_fps()` and disable `minifb` frame-rate throttling (`set_target_fps(0)`).

## [0.2.0] - 2026-12-24

### Architecture & Breaking Changes
- **Unified capture engine (`rustcv` → `rustcv-camera`)**: Replaced the legacy Tokio-based `rustcv-core` + `rustcv-backend-{v4l2, avf, msmf}` pipeline with `rustcv-camera` as the single synchronous, zero-copy capture engine (#8).
- **Removed legacy crates**: Archived `rustcv-core`, `rustcv-backend-v4l2`, `rustcv-backend-avf`, and `rustcv-backend-msmf` at Git tag `archive/legacy-async-backends` and removed them from the workspace (#9).
- **Removed `rustcv::videoio::backend` & hidden Tokio runtime**: `rustcv` no longer depends on `tokio`, `crossbeam-channel`, or `imageproc`.
- **Re-exported native zero-copy types**: `rustcv` now re-exports `Camera`, `CameraConfig`, `Frame`, `OwnedFrame`, and `PixelFormat` from `rustcv-camera`.

### Added
- **Windows Media Foundation backend in `rustcv-camera`**: Pure-synchronous MSMF implementation (`IMFSourceReaderCallback` + `Mutex`/`Condvar`) supporting `YUYV`, `NV12`, `BGRA32`, `BGR24`, and `MJPEG` with 2D stride handling (#8).
- **Dynamic resolution hot-reloading**: Added `Camera::set_resolution` and `VideoCapture::set_resolution` in `rustcv-camera` (#8).
- **Pure-Rust MJPEG fallback**: Added `jpeg-decoder` fallback in `rustcv-camera` when the `turbojpeg` feature is not enabled, and updated Linux/Windows format negotiation to prefer uncompressed formats without `turbojpeg` (#8).
- **`rustcv-simulation` & hardware-free E2E tests**: Implemented `SimulatedCamera` supporting `BGR24`, `RGB24`, `BGRA32`, `YUYV`, `NV12` with configurable row padding, plus `rustcv::videoio::FrameSource` / `VideoCapture::from_source` for CI end-to-end testing (#8).

### Fixed
- **macOS `bridge.m` heap buffer overflow**: Fixed row-padded `CVPixelBuffer` copies (`row_bytes > out_w * 4`) to copy row-by-row instead of overflowing `cam->frame_data` (#8).
- **Full stride/padding awareness**: Propagated `stride` across `RawFrame`, `Frame`, and `OwnedFrame`; updated all pixel decoders (`YUYV`, `NV12`, `BGRA32`, `RGB24`, `BGR24`) and `highgui::mat_to_u32_buffer` to respect row stride (#8).
- **TurboJPEG decompressor reuse**: Cached and reused `turbojpeg::Decompressor` across frames in `Camera` instead of re-initializing on every frame (#8).
- **Zero-copy `Mat` buffer reuse in `rustcv::VideoCapture::read`**: Eliminated intermediate per-frame `Vec<u8>` allocations by swapping the caller's `Mat` buffer directly into `rustcv-camera` (#8).
