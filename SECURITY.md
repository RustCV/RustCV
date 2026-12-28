# Security Policy

The RustCV maintainers take the security and memory safety of `rustcv`, `rustcv-camera`, `rustcv-doctor`, `rustcv-simulation`, and associated workspace crates seriously. We appreciate responsible disclosure from security researchers and community members.

## Supported Versions

| Version | Status | Security Fixes |
| :--- | :--- | :--- |
| `0.5.x` | Current release (supported) | Yes |
| `0.4.x` | Maintenance | Yes (critical security fixes) |
| `< 0.4.0` | End of life | No |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Instead, please report suspected vulnerabilities privately through one of the following channels:

1. **GitHub Security Advisories (preferred):** [https://github.com/RustCV/RustCV/security/advisories/new](https://github.com/RustCV/RustCV/security/advisories/new)
2. **Email:** [leon@leonrust.com](mailto:leon@leonrust.com)

To help us triage and reproduce the issue quickly, please include as much of the following as possible:

- Affected crate(s) (`rustcv`, `rustcv-camera`, `rustcv-doctor`, etc.) and exact version or commit SHA
- Operating system, CPU architecture, Rust toolchain version, and enabled Cargo features
- Minimal reproduction steps, proof-of-concept code, or crafted input file/frame
- Description of the security impact (e.g., memory corruption, panic/DoS, unbounded allocation)

## Response SLA & Coordinated Disclosure Timeline

We follow a coordinated vulnerability disclosure process:

- **Initial acknowledgement:** Within **72 hours** of receiving your report, we will confirm receipt and open a private discussion thread (via GitHub Security Advisories or email).
- **Triage & assessment:** Within **7 days**, we will verify the reproduction, assess severity and affected versions, and share our remediation plan.
- **Fix & coordinated disclosure:** We aim to develop a fix, publish patched crate releases on crates.io, and publish a GitHub Security Advisory (requesting a CVE when appropriate) within **90 days** of the initial report—or sooner once a fix is available and coordinated with the reporter.
- **Credit:** With your permission, we will credit you in the security advisory and release notes.

If you have not received an acknowledgement within 72 hours, please follow up via email at [leon@leonrust.com](mailto:leon@leonrust.com) to ensure your report was received.

## Scope

Security reports covering any of the following areas are explicitly in scope:

- **Memory safety, `unsafe` FFI & hardware lifecycle in `rustcv-camera`:**
  - Linux V4L2 `ioctl` / `mmap` ring-buffer management, buffer bounds validation (`bytesused`, buffer index), `poll`/`eventfd` cancellation, `CameraControls` ioctls, and file descriptor lifecycle safety
  - macOS AVFoundation Objective-C/C FFI bridge (`CVPixelBuffer` locking, pixel format assumptions, `vImage` conversions, ARC synchronization during USB disconnect notifications, and cross-thread buffer handoff)
  - Windows Media Foundation (MSMF) COM/FFI lifecycle, 2D stride buffer copies (including negative-pitch buffers), `IAMCameraControl`/`IAMVideoProcAmp` calls, and `FrameSlot` callback synchronization
  - Unsound lifetimes, use-after-free, data races, or out-of-bounds writes when handling malformed hardware frames or USB hot-unplug events
- **Image & MJPEG decoder DoS / decompression bombs:**
  - Crafted JPEG, PNG, BMP, or MJPEG inputs in `rustcv::imgcodecs` (`ImageDecodeLimits`) or `rustcv-camera` (`FrameDecodeLimits`, `ensure_mjpeg_huffman_tables`) that bypass decode limits or trigger excessive memory allocation, CPU exhaustion, or panics
- **`Mat` bounds checks, SIMD kernels, 64-byte alignment & CPU DLPack v1.0 ABI:**
  - Out-of-bounds indexing or slice panics in `Mat`, `MatView` / ROI slicing, or `imgproc` operators
  - Integer overflows in dimension, channel, or stride arithmetic (`width * height * channels`, row byte offset calculation)
  - Unsafe handling of negative, zero, or extreme image dimensions
  - Unsoundness or out-of-bounds vector loads/stores in ARM64 NEON, x86_64 AVX2, or WASM SIMD128 `unsafe` intrinsics (`rustcv::simd`, `rustcv_camera::simd`), `AlignedBuf` (`std::alloc::Layout`) allocation/deallocation invariants, or CPU DLPack v1.0 (`DLManagedTensor` / `DLManagedTensorVersioned`) deleter lifecycle and shape/stride validation

## Supply-Chain Security

RustCV enforces continuous supply-chain auditing in CI via `cargo-deny` (`deny.toml`), verifying all direct and transitive dependencies against the RustSec Advisory Database and permissive license compliance (`MIT OR Apache-2.0`), alongside an explicit `MSRV 1.88` compiler gate.

### Out of Scope

- Bugs that require physical access to an already-compromised machine without privilege escalation
- Vulnerabilities exclusively inside third-party upstream crates (please report those upstream as well, though we welcome a private heads-up if RustCV exposes an unsafe interaction or needs an urgent dependency bump)
- Non-security functional bugs or hardware quirks (please use the standard [Bug Report](https://github.com/RustCV/RustCV/issues/new?template=bug_report.yml) or [Hardware & Camera Report](https://github.com/RustCV/RustCV/issues/new?template=hardware_report.yml) templates)
