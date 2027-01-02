# RustCV Architecture & Engineering Design

This document describes the internal architecture, memory invariants, fixed-point SIMD arithmetic, parallel execution model, pure-Rust video containers, multi-backend camera HAL, and AI/VLA zero-copy interoperability of **RustCV** (`v0.6.0` architecture baseline).

---

## 1. Workspace Structure & Dependency Boundaries

RustCV is organized as a **4-crate pure-Rust workspace** using the **Facade Pattern** so applications pull only the layers they actually need:

```mermaid
flowchart TD
    subgraph Workspace["RustCV Workspace (Pure Rust, MSRV 1.88, MIT OR Apache-2.0)"]
        RC["rustcv\n(Facade: Mat, AlignedBuf, MatPool, imgproc,\nSIMD, Parallel, DLPack v1.0, ndarray, imgcodecs, highgui)"]
        CAM["rustcv-camera\n(Synchronous Zero-Copy Capture Engine +\nCameraBackend HAL + YUV/MJPEG SIMD Decode)"]
        DOC["rustcv-doctor\n(Standalone Diagnostics & Capture Soak CLI)"]
        SIM["rustcv-simulation\n(Hardware-Free Synthetic CameraBackend for CI)"]
    end

    RC -->|"optional feature: camera"| CAM
    RC -.->|"dev-dependency"| SIM
    DOC --> CAM
    SIM --> CAM
```

### Feature Isolation Principles
- **`default = ["camera", "highgui", "imgcodecs"]`**: Out-of-the-box OpenCV ergonomics for desktop applications.
- **`--no-default-features`**: Compiles `core` (`Mat`, `AlignedBuf`, `MatPool`, `F16`, CPU **DLPack v1.0**, `ScratchBuf`) and all `25+` `imgproc` operators (including `morphology`, `binary`, `contours`, `match_template`, and `calib`) with **only `thiserror`** — zero GUI, codec, camera, or async runtime dependencies, enabling compact `wasm32-unknown-unknown` builds (`~47.6 KiB` `+simd128` live demo on `rustcv.org`).
- **Additive Opt-In Features**:
  - `video-io`: enables pure-Rust video file reading/writing (`VideoCapture::from_file`, `VideoWriter`, RIFF/AVI, ISO BMFF/MP4, image sequences, and zero-decode `EncodedPacket` passthrough; enables `camera` + `imgcodecs`).
  - `uvc`: enables the pure-Rust userspace USB Video Class 1.1/1.5 backend (`UvcBackend` via `nusb`, forwarded to `rustcv-camera/uvc`).
  - `libcamera`: enables the experimental Linux `libcamera` HAL backend (`LibcameraBackend`, zero extra Rust crates, forwarded to `rustcv-camera/libcamera`).
  - `parallel`: enables `dep:rayon` and forwards `rustcv-camera?/parallel` so image processing and camera decoding share a single bounded thread pool.
  - `ndarray`: enables zero-copy 3D/4D `ndarray::ArrayView` / `ArrayViewMut` interop.
  - `ttf-font`: enables user-supplied TrueType/OpenType rendering via `ab_glyph` (the default `put_text` uses a zero-payload 95-char printable ASCII 5×7 bitmap renderer).
  - `turbojpeg` / `tracing`: forwarded cleanly to `rustcv-camera`.
- **Zero Bundled Binary Assets**: CI verifies that `cargo package --list -p rustcv` contains **0 binary assets** (no `.ttf`, `.png`, `.jpg`, `.onnx`, `.mp4`, `.wasm`), while imposing **no artificial size cap** on pure-Rust source code or detailed engineering documentation.

---

## 2. Core Data Model, Alignment & Zero-Allocation Contract

### 2.1 `Mat`, Stride Invariants & `TensorLayout`
`rustcv::Mat` owns a single contiguous `Vec<u8>` buffer paired with explicit metadata:
- **`ElementType`**: `U8` (1 B), `U16` (2 B), `I16` (2 B), `F16` (2 B), `F32` (4 B).
- **`channels`**: `1`, `3`, or `4`.
- **`TensorLayout`**:
  - `TensorLayout::Hwc` (default): interleaved row-major `[rows, cols, channels]`. Each scanline starts at `r * step` with active width `cols * channels * elem_bytes <= step`.
  - `TensorLayout::Chw`: planar channel-first `[channels, rows, cols]`. Channel plane `c` starts at `c * rows * step`, with active row width `cols * elem_bytes <= step`.
- **`ColorSpace` / `ColorRange`**: `Srgb`, `Bt601`, `Bt709`, `Bt2020` × `Full`, `Limited` propagated automatically from camera decoders through `imgproc` operators.
- **Safety & OOM Guards**: Every fallible constructor (`try_new`, `try_new_with_type`, `try_new_chw`, `try_new_aligned`, `ensure_size*`) uses checked integer arithmetic, enforces `total_bytes <= isize::MAX`, allocates via `Vec::try_reserve_exact`, and validates **before** mutating `dst` (**strong exception safety**).
- **HWC Guards**: Image-domain subsystems (`drawing`, `highgui`, `imgcodecs`, `videoio`, and 2D spatial filters) explicitly validate `TensorLayout::Hwc` so planar neural tensors can never be silently misread as interleaved pixels.

### 2.2 Zero-Dependency IEEE-754 `F16` (`rustcv/src/core/f16.rs`)
Because Rust's primitive `f16` is not yet stabilized on `MSRV 1.88`, `F16` wraps `u16` (`#[repr(transparent)]`) using exact pure-integer IEEE-754-2008 binary16 bit arithmetic:
- Layout: `[sign: 1 | exponent: 5 (bias 15) | mantissa: 10]`.
- `from_f32` implements exact **round-to-nearest-ties-to-even (RNTE)** across normals, subnormals (`2^-24 .. 2^-14`), signed zeros, quiet NaNs (setting the quiet bit `0x0200` so signaling NaNs never collapse to Infinity), and overflow (`|x| >= 65520.0 -> ±Infinity`).
- `to_f32` converts every `F16` bit pattern losslessly (normalizing binary16 subnormals via `leading_zeros() - 21` into exact normal `f32` values).
- Determinism is verified exhaustively across all `65,536` bit patterns across `x86_64`, `aarch64`, `riscv64gc`, and `wasm32`.

### 2.3 `AlignedBuf`, `MatPool` & `ScratchBuf`
- **`AlignedBuf`** (`rustcv/src/core/aligned.rs`): Guarantees power-of-two **base-pointer alignment** (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`) via `std::alloc::{alloc_zeroed, dealloc}`. Zero-capacity buffers store a strict-provenance dangling pointer (`without_provenance_mut(align)`) without touching the heap. `try_resize` reuses existing capacity without reallocation and zeroes newly exposed tail bytes.
- **`MatPool` / `PooledMat`** (`rustcv/src/core/pool.rs`): Bounded (`max_pooled`), thread-safe recycling pool. `acquire*` performs a **best-fit scan** selecting the smallest cached buffer with `capacity >= needed_bytes` (avoiding memory fragmentation across resolution hot-reloads while preserving larger buffers for high-resolution frames). Pre-warming allocates outside the mutex and `clear()` drops outside the mutex to minimize lock contention.
- **`ScratchBuf` & `*_into` Contract**: Every core `imgproc` operator pairs an ergonomic allocating wrapper with a `*_into` counterpart accepting `&mut Mat` (and `&mut ScratchBuf` when multi-pass workspace is required). `rustcv/tests/zero_alloc.rs` installs a `#[global_allocator]` (`CountingAllocator`) and asserts **0 steady-state heap allocations** across all `*_into` operators, `MatPool`, `AlignedBuf`, `DlPackView`, and `ndarray` views (both sequentially and under `--features parallel,ndarray`).

---

## 3. Synchronous Zero-Copy Camera HAL (`rustcv-camera`)

```mermaid
flowchart LR
    OS["OS Driver / Sensor\n(V4L2 mmap / AVF CVPixelBuffer / MSMF IMF2DBuffer / Custom HAL)"]
    HAL["CameraBackend Trait\n(Static PlatformBackend or Box<dyn CameraBackend>)"]
    NEG["Unified Lexicographic Negotiator\n(format -> resolution -> FPS -> tie-break)"]
    DEC["Stride- & Colorimetry-Aware SIMD/Parallel Decoder\n(YUYV / NV12 / BGRA32 / RGB24 / BGR24 / MJPEG+DHT)"]
    OUT["Frame<'_> (Zero-Copy Borrow)\nor Mat (Steady-State Reuse)"]

    OS --> HAL
    NEG --> HAL
    HAL --> DEC
    DEC --> OUT
```

- **Zero-Cost Static by Default, Dynamic When Needed**: `Camera<B: CameraBackend = PlatformBackend>` monomorphizes directly to the native OS backend (`V4l2Backend`, `AvfBackend`, `MsmfBackend`, or `AndroidNdkBackend`) with zero vtable overhead, while `impl CameraBackend for Box<dyn CameraBackend>` enables runtime polymorphism (`VideoCapture::from_backend(...)`, `UvcBackend`, `LibcameraBackend`, `SimulatedCamera`, vendor GigE/GMSL2/RGB-D plugins).
- **Non-V4L2 Capture Backends & `rustcv-doctor --backend`**:
  - **Userspace UVC (`backend/uvc/`, `feature = "uvc"`)**: Pure-Rust USB VideoControl/VideoStreaming descriptor parser (`VC_HEADER`, `ITT_CAMERA`, `VC_PROCESSING_UNIT`, `VS_FORMAT_UNCOMPRESSED` YUY2/NV12/Y16, `VS_FORMAT_MJPEG`), UVC 1.0/1.1/1.5 `ProbeCommitControl` (26/34/48 B) wire codec, and bounded `UvcPayloadAssembler` (`FID`/`EOF`/`PTS`/`SCR`/`ERR` + `FrameDecodeLimits`) paired with `nusb` transport and `UvcControls`.
  - **Android Camera2 NDK (`backend/android/`, `target_os = "android"`)**: Zero-bindgen `extern "C"` bindings over `libcamera2ndk` + `libmediandk` (API >= 24) and a pure-Rust `pack_yuv420_888_to_nv12` packer (planar/semi-planar/arbitrary pixel strides, row padding, odd dimensions, steady-state buffer reuse).
  - **Experimental Linux `libcamera` (`backend/libcamera/`, `feature = "libcamera"`)**: Zero-extra-crate C++17 bridge (`bridge.h`/`bridge.cpp`, page-aligned DMABUF `mmap`, `ExposureTime`/`AnalogueGain` -> `FrameMetadata`) with pure-Rust DRM FourCC/colorimetry/bounds validation (`format.rs`) for modern ISP/MIPI CSI-2 pipelines.
  - **`rustcv-doctor --backend native|uvc|libcamera`**: Reports active and compiled backends and routes discovery + live jitter/drop soak probing across backends.
- **Pure-Rust `video-io` Container Layer (`rustcv/src/videoio/container/`, `feature = "video-io"`)**:
  - Zero-C/FFmpeg in-memory & file RIFF/AVI (`AviDemuxer`/`AviMuxer`), ISO BMFF/MP4 (`Mp4Demuxer`/`Mp4Muxer`), and numbered image-sequence (`frame_%04d.png`) readers/writers powering `VideoCapture::from_file` and `VideoWriter`, enforcing `VideoDecodeLimits` and supporting zero-decode `EncodedPacket` (`Mjpeg`, `H264`, `H265`) passthrough alongside direct `PixelFormat::Y16` -> `ElementType::U16` decoding.
- **Core `imgproc` Expansion (`rustcv/src/imgproc/`)**:
  - Added `morphology.rs` (separable SIMD `erode`/`dilate`/`morphology_ex`), `binary.rs` (Union-Find `connected_components_with_stats`, exact Felzenszwalb-Huttenlocher L2 / L1 / Chebyshev `distance_transform`), `contours.rs` (Suzuki-Abe hierarchical `find_contours` + geometry metrics), `match_template.rs` (summed-area-table `match_template` + `min_max_loc`), and `calib.rs` (SplitMix64 RANSAC `find_homography` + Brown-Conrady `init_undistort_rectify_map`/`undistort`), plus 16-bit `ElementType::U16` PNG read/write in `imgcodecs`.
- **Compile-Time Zero-Copy Safety**: `Camera::next_frame(&mut self) -> Result<Frame<'_>>` ties the borrowed frame slice directly to `&mut self`, preventing driver ring-buffer reuse (e.g., V4L2 `VIDIOC_QBUF`) while user code holds the slice.
- **Dual `Mat` Boundary ([ADR-0001](./adr/0001-camera-mat-vs-core-mat-boundary.md))**: `rustcv_camera::Mat` is intentionally scoped to 8-bit `BGR24` decoded capture buffers (with zero-copy `Vec<u8>` handoff to `rustcv::Mat`). High-bit-depth and raw streams (`Y16`, `P010`, future `Z16`/Bayer/encoded passthrough) travel via `Frame<'_>` / `RawFrame<'_>` and decode directly into `rustcv::Mat`.
- **Deterministic Cancellation & Atomic Rollback**: `FrameSlot` (Always-Latest ring slot) + `CancelHandle` (plus Linux `eventfd` / macOS `pthread_cond_timedwait`) unblock waiting reads cleanly on timeout, USB disconnect, or shutdown. `set_resolution()` rolls back atomically to the previous working configuration if hardware rejects a hot-reload.
- **Dirty-Hardware Defenses**: Pre-allocation `FrameDecodeLimits`, automatic ISO/IEC 10918-1 Annex K Huffman table (`DHT`) injection for UVC MJPEG cameras omitting standard tables, and strict negative-pitch bottom-up scanline handling on Windows MSMF.

---

## 4. Cross-Architecture SIMD Engine & RISC-V 64 Strategy

### 4.1 Architecture Dispatch (`simd_backend()`)
Both `rustcv` and `rustcv-camera` expose `simd_backend() -> &'static str`:

| Target ISA | Dispatch Strategy | Backend ID | Portable Binary Safety |
| :--- | :--- | :---: | :--- |
| **`x86_64`** | Runtime `is_x86_feature_detected!("avx2")` + `#[target_feature(enable = "avx2")]` | `"avx2"` / `"scalar"` | Safe on pre-AVX2 CPUs without `-C target-cpu=native` |
| **`aarch64`** | Compile-time baseline `target_feature = "neon"` | `"neon"` | Always available on ARM64 (Apple Silicon, RK3588, Jetson) |
| **`wasm32`** | Compile-time `target_feature = "simd128"` | `"wasm-simd128"` / `"scalar"` | Enabled via `-C target-feature=+simd128` (`~47.6 KiB` demo) |
| **`riscv64gc`** | Branchless fixed-width `slice::as_chunks` scalar loops | `"scalar"` (`"rvv"` reserved) | Auto-vectorizable under LLVM `-C target-feature=+v` while preserving `MSRV 1.88`; runtime-verified on `qemu-riscv64` in CI |

### 4.2 Fixed-Point Arithmetic & 0-LSB Bit-Exact Parity
All integer SIMD kernels in `rustcv::simd` and `rustcv_camera::simd` preserve **exact (`0 LSB`) integer parity** with the scalar reference implementations (enforced by `rustcv/tests/simd_parity.rs` and `rustcv_camera::simd::tests`):

1. **BT.601 Luma (`BGR -> Gray`)**:
   - Formula: `((29 * B + 150 * G + 77 * R + 128) >> 8)`.
   - Peak weighted sum is `256 * 255 = 65_280` (`+ 128 = 65_408 <= u16::MAX`), enabling 16-bit accumulation without overflow: NEON uses 17-bit rounding shift `vrshrn_n_u16::<8>`, AVX2 adds `+ 128` and shifts via `_mm256_srli_epi16::<8>`, and WASM SIMD128 adds `+ 128` and shifts via `u16x8_shr(..., 8)`.
2. **YUV → BGR24 Decode (`BT.601`/`BT.709`/`BT.2020` × `Limited`/`Full`)**:
   - Formula (Q8): `B = clamp(((Y - y_off) * y_scale + (U - 128) * u_to_b + 128) >> 8, 0, 255)`.
   - Because limited-range `y_scale = 298` yields `(255 - 16) * 298 = 71,222 > i16::MAX`, both NEON (`int32x4_t`) and AVX2 (`__m256i` 32-bit lanes) intentionally widen to 32-bit signed integers before shifting right by 8 and saturating to `u8`.
3. **Bilinear Resize Vertical Blend (Q12 × Q12 → Q24)**:
   - Formula: `((top * (4096 - wy) + bot * wy + (1 << 23)) >> 24)`.
   - Peak value `255 * 4096^2 + 2^23 = 4,286,578,688 <= u32::MAX (4,294,967,295)`, so every backend runs pure 32-bit unsigned multiply-add + logical `>> 24` (`wrapping_mul` in scalar, `vmulq_u32`/`vmlaq_u32` + `vshrq_n_u32::<24>` in NEON, `_mm256_mullo_epi32` + `_mm256_srli_epi32::<24>` in AVX2, and `i32x4_mul` + `u32x4_shr(..., 24)` in WASM SIMD128) with exact `0 LSB` parity.
4. **Exact Q24 Reciprocal Box Blur (`3 <= k <= 255`)**:
   - Replaces slow SIMD integer division `((sum + k / 2) / k)` with 32-bit `u32` multiplication by `m = ceil(2^24 / k)` followed by logical `>> 24` (`vmulq_u32` / `_mm256_mullo_epi32` / `i32x4_mul`).
   - Since `m * k = 2^24 + r` (`0 <= r < k`), `n = sum + k / 2 <= 65_152`, and `n * m <= 4,286,610,688 <= u32::MAX`, the relative error `n * r / (k * 2^24) < 0.0039 < 1 / k` for all `k <= 255`, proving `(n * m) >> 24 == floor(n / k)` identically across all 4 ISAs (exhaustively tested in unit tests).

---

## 5. Controllable Multi-Core Parallelism (`parallel` Feature)

Real-time robotics and edge systems cannot allow an unbounded global vision thread pool to starve control loops or allocate heap memory mid-frame. RustCV solves this in `rustcv/src/core/parallel.rs` and `rustcv-camera/src/decode/parallel.rs`:

- **Single Shared Bounded Pool**: `rustcv` and `rustcv-camera` share **one** `Arc<rayon::ThreadPool>` managed behind a linearized `RwLock<GlobalParallelState>`. Calling `set_parallel_config(...)` atomically updates both `imgproc` and camera decoding with zero duplicate thread pools.
- **Scoped Per-Pipeline Isolation**: `ParallelPool::new(cfg)?.install(|| { ... })` runs a closure inside an isolated bounded worker pool without mutating global configuration.
- **Adaptive Dispatch Thresholds**: Operations below `min_pixels` (default `640 × 480 = 307,200 px`) or with fewer rows than `min_rows_per_chunk * 2` automatically execute sequentially, avoiding thread-wakeup overhead on small frames and ROIs.
- **Worker Priming & Zero Steady-State Allocations**:
  - Newly built Rayon pools run a deadlock-free barrier prime (`prime_workers` in `parallel.rs`) that boots every worker thread and initializes per-worker `crossbeam_epoch` TLS upfront.
  - On macOS, `rayon_core::sleep::Sleep::sleep` lazily heap-boxes `pthread_mutex_t` / `pthread_cond_t` on a worker's first idle park; `tests/zero_alloc.rs` therefore waits briefly (`25 ms`) after priming before arming `CountingAllocator`, confirming **0 heap allocations** during steady-state parallel loops (`cargo test -p rustcv --features parallel,ndarray --test zero_alloc`).
- **Bit-Exact Determinism**: Every parallelized kernel (`YUYV/NV12` decode, `cvt_color`, `resize`, `letterbox`, `warp_affine`, `warp_perspective`, `gaussian_blur`, `sobel`, `blob_from_image`) partitions destination rows into disjoint mutable stripes with zero cross-stripe data races and is verified to match 1-thread output **bit-for-bit (`0 LSB`)** in `tests/parallel_parity.rs`.

---

## 6. AI / VLA Zero-Copy Inference Bridge

### 6.1 Single-Pass Fused `blob_from_image_into` (`rustcv/src/imgproc/blob.rs`)
Traditional preprocessing chains four separate passes (`letterbox` → `BGR→RGB` → normalize → `HWC→CHW`), reading and writing multi-megabyte buffers repeatedly. `blob_from_image_into` fuses all four stages into **one L1-cache-resident pass**:

```mermaid
flowchart LR
    SRC["Source U8 HWC Mat\n(e.g. 1280x720 BGR)"]
    LUT["Stack NormLut\n(256 x 3 pre-encoded F32/F16 bytes)"]
    TILE["L1 Horizontal Tile (X_TILE = 128 px)\n2-slot Q12 row cache + SIMD Q24 vertical blend"]
    STRIPE["for_each_planar3_row_chunk_mut\n(3 disjoint CHW plane slices via split_at_mut)"]
    DST["Output F32/F16 CHW Mat\n(e.g. [1, 3, 640, 640], 0 allocs)"]

    SRC --> TILE
    LUT --> STRIPE
    TILE --> STRIPE
    STRIPE --> DST
```

- **Stack `NormLut`**: Precomputes `((v * scale - mean[c]) / std[c])` into native-endian `F32` (3 KiB) or `F16` (1.5 KiB) byte arrays on the stack before resizing `dst` (validating `half.is_finite()` against binary16 overflow). `F16::from_f32` runs only **768 times per frame** instead of `1.23M` times, making `F16` preprocessing slightly faster than `F32` while cutting output memory bandwidth in half.
- **Safe Planar Parallelism**: Splits `dst.data` into 3 disjoint mutable channel slices `(p0, p1, p2)` via `split_at_mut` and dispatches row stripes through `for_each_planar3_row_chunk_mut` with **zero `unsafe`** inside `blob.rs`.
- **Identity Fast Path**: When `src` dimensions match the active letterbox region (e.g., `640×480 → 640×640`), resampling is skipped and source rows scatter directly through `NormLut`.

### 6.2 Pure-Rust Zero-Dependency CPU DLPack v1.0 (`rustcv/src/core/dlpack.rs`)
Implements the official C ABI (`DLPackVersion::V1_0`, `DLDevice`, `DLDataType`, `DLTensor`, `DLManagedTensor`, `DLManagedTensorVersioned`) directly in Rust with zero external crates:
- **Zero-Allocation Borrowed Export (`Mat::as_dlpack_view`)**: Stack-resident `DlPackView<'a>` carrying shape `[1, C, H, W]`, `[C, H, W]`, or `[H, W, C]` and element strides derived directly from `Mat::step`.
- **Owning C-ABI Export (`Mat::into_dlpack` / `into_dlpack_versioned`)**: Moves `Mat` into a heap-boxed `DLManagedTensor*` with a sound `extern "C" fn deleter(...)` that reclaims both the `Mat` and its shape/stride metadata cleanly when the downstream consumer (PyTorch, ONNX Runtime, JAX, C/C++ FFI) finishes with the tensor.
- **Validated CPU Import (`as_mat_view` / `to_mat`)**: Strictly checks `kDLCPU`, `dtype`, `ndim` (`2`, `3`, or `4` with `N == 1`), `byte_offset`, non-negative element strides, alignment, and `isize::MAX` bounds before constructing a borrowed `MatView` or owned `Mat`.

### 6.3 Opt-In `ndarray` Interop (`rustcv/src/core/ndarray_interop.rs`)
Under `features = ["ndarray"]`, `MatElement` (`u8`, `u16`, `i16`, `F16`, `f32`) exposes zero-copy 3D (`[H, W, C]` or `[C, H, W]`) and 4D (`[1, ...]`) `ArrayView` / `ArrayViewMut` on owned `Mat`, plus 3D `ArrayView3` / `ArrayViewMut3` on borrowed `MatView` / `MatViewMut` ROIs. Every view validates element alignment, `step % size_of::<T>() == 0`, and `<= isize::MAX` stride bounds before reinterpreting the slice via `std::slice::from_raw_parts(_mut)` and constructing the view through safe `ArrayView{3,4}::from_shape` / `ArrayViewMut{3,4}::from_shape`.

---

## 7. Verification & CI Architecture

- **Strict `paths` Whitelist CI (`.github/workflows/ci.yml`)**: Never uses `paths-ignore`; docs/tools/scripts changes never trigger redundant Rust CI runs, and `macos-ci.yml` remains cleanly decoupled for scarce macOS runner quotas.
- **Multi-Target Verification Matrix**:
  - Native Linux (`x86_64` AVX2) & Windows (`x86_64` AVX2) unit/integration/doc/clippy/semver/deny gates.
  - Real Linux kernel V4L2 `vivid` driver integration testing (`rustcv-camera/tests/vivid_v4l2.rs`).
  - ARM64 Linux (`aarch64-unknown-linux-gnu`) cross-compile verification.
  - **RISC-V 64 (`riscv64gc-unknown-linux-gnu`)** cross-compile + real **`qemu-riscv64`** runtime test execution.
  - **Android (`aarch64-linux-android`)** Camera2 NDK cross-compile & Rustdoc verification.
  - **Dynamic Safety (`.github/workflows/security-verify.yml`)**: Miri (`-Zmiri-strict-provenance`) across `core`, Wave 2 `imgproc`, `videoio::container`, and pure-Rust `uvc`/`android::yuv`/`libcamera::format` modules, plus 6 ASAN libFuzzer targets (`fuzz_mjpeg_dht_and_decode`, `fuzz_imgcodecs_imdecode`, `fuzz_dlpack_import`, `fuzz_imgproc_ops`, `fuzz_video_container_demux`, `fuzz_uvc_descriptor_and_payload`).
  - WebAssembly (`wasm32-unknown-unknown` scalar & `+simd128`) check + `< 60 KiB` bundle gate.
  - Guided 3-platform physical hardware QA harness (`tools/qa` + `scripts/qa-{linux,macos,windows}.*`).
