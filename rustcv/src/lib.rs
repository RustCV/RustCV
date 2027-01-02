//! # RustCV
//!
//! A modern, pure-Rust, zero-copy computer vision framework offering OpenCV-familiar
//! ergonomics (`VideoCapture`, `Mat`, `imgproc`, `imgcodecs`, `highgui`) backed by
//! native cross-platform camera capture (`rustcv-camera`) and WebAssembly (`wasm32`) support.
//!
//! ## Cargo Feature Flags
//!
//! | Feature | Default | Description |
//! | :--- | :---: | :--- |
//! | `camera` | Yes | Synchronous zero-copy hardware capture (`videoio`, re-exports from `rustcv-camera`). |
//! | `highgui` | Yes | Cross-platform desktop preview windows (`minifb`). |
//! | `imgcodecs` | Yes | Image file and memory codecs (`imread`, `imwrite`, `imdecode`, `imencode`) with EXIF orientation and decode limits. |
//! | `video-io` | No | Pure-Rust video container reading/writing (`VideoCapture::from_file`, `VideoWriter`, AVI/MP4/image-sequence, `H264`/`H265`/`Mjpeg` `EncodedPacket` passthrough; enables `camera` + `imgcodecs`). |
//! | `ttf-font` | No | Optional TrueType/OpenType font loading (`Font::from_file` / `Font::from_bytes`) via `ab_glyph`. |
//! | `parallel` | No | Optional bounded multi-core CPU acceleration (`InlineWorkPool`) for `imgproc` kernels and camera decode (forwarded to `rustcv-camera` when `camera` is also enabled). |
//! | `ndarray` | No | Optional zero-copy `ndarray` 3D/4D views (`as_array_view3`, `as_array_view4`, mutable & ROI views) respecting `step` and `TensorLayout`. |
//! | `uvc` | No | Pure-Rust userspace USB/UVC 1.1/1.5 camera backend via `nusb` (enables `camera`). |
//! | `libcamera` | No | Experimental Linux `libcamera` backend for ISP and MIPI CSI-2 cameras (enables `camera`). |
//! | `turbojpeg` | No | Optional SIMD-accelerated MJPEG decoding via `libjpeg-turbo` (enables `camera`). |
//! | `tracing` | No | Optional structured `tracing` diagnostics forwarded to `rustcv-camera` (enables `camera`). |
//!
//! For minimal headless edge builds, disable defaults and pick only what you need:
//!
//! ```toml
//! rustcv = { version = "0.5", default-features = false, features = ["camera"] }
//! ```
//!
//! For compact WebAssembly (`wasm32-unknown-unknown`) builds (`core` + `imgproc` only):
//!
//! ```toml
//! rustcv = { version = "0.5", default-features = false }
//! ```

#![warn(missing_docs)]

pub mod core;
pub mod error;
#[cfg(all(feature = "highgui", not(target_arch = "wasm32")))]
pub mod highgui;
#[cfg(feature = "imgcodecs")]
pub mod imgcodecs;
pub mod imgproc;
pub(crate) mod simd;
#[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
pub mod videoio;

// Re-export core types and structured error API.
pub use core::aligned::{AlignedBuf, AlignedMat, PAGE_ALIGN, SIMD_ALIGN};
pub use core::dlpack::{
    DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLManagedTensor, DLManagedTensorVersioned,
    DLPackVersion, DLTensor, DlPackTensor, DlPackTensorVersioned, DlPackView,
};
pub use core::f16::F16;
pub use core::mat::{
    ColorRange, ColorSpace, ElementType, Mat, MatView, MatViewMut, ScratchBuf, TensorLayout,
};
#[cfg(feature = "ndarray")]
pub use core::ndarray_interop::MatElement;
pub use core::parallel::{
    parallel_config, parallel_enabled, set_parallel_config, ParallelConfig, ParallelPool,
    DEFAULT_MIN_PARALLEL_PIXELS, DEFAULT_MIN_ROWS_PER_CHUNK,
};
pub use core::pool::{AlignedMatPool, MatPool, PooledAlignedMat, PooledMat};
pub use core::simd_backend;
pub use core::types::{Point, Rect, Scalar};
pub use error::{Result, RustCvError};
#[cfg(all(target_os = "linux", feature = "libcamera"))]
pub use rustcv_camera::LibcameraBackend;
#[cfg(all(feature = "uvc", not(target_arch = "wasm32")))]
pub use rustcv_camera::UvcBackend;
#[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
pub use rustcv_camera::{
    Camera, CameraBackend, CameraConfig, CameraControls, CameraError, CameraMode, CancelHandle,
    CancelWakerGuard, ClockDomain, ColorRange as CameraColorRange, ColorSpace as CameraColorSpace,
    DeviceInfo, Frame, FrameDecodeLimits, FrameMetadata, FrameSlot, Mat as CameraMat, OwnedFrame,
    PermissionStatus, PixelFormat, PlatformBackend, RawFrame, ResolvedConfig, StreamStats,
};
#[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
pub use videoio::{CameraExt, FrameDecodeExt, VideoCapture};
#[cfg(all(feature = "video-io", not(target_arch = "wasm32")))]
pub use videoio::{
    EncodedPacket, OwnedEncodedPacket, VideoCodec, VideoDecodeLimits, VideoStreamInfo, VideoWriter,
};

/// Convenience prelude (`use rustcv::prelude::*;`).
pub mod prelude {
    pub use crate::core::aligned::{AlignedBuf, AlignedMat, PAGE_ALIGN, SIMD_ALIGN};
    pub use crate::core::dlpack::{DlPackTensor, DlPackTensorVersioned, DlPackView};
    pub use crate::core::f16::F16;
    pub use crate::core::mat::{
        ColorRange, ColorSpace, ElementType, Mat, MatView, MatViewMut, ScratchBuf, TensorLayout,
    };
    pub use crate::core::parallel::{
        parallel_config, parallel_enabled, set_parallel_config, ParallelConfig, ParallelPool,
    };
    pub use crate::core::pool::{AlignedMatPool, MatPool, PooledAlignedMat, PooledMat};
    pub use crate::core::simd_backend;
    #[cfg(not(target_arch = "wasm32"))]
    pub use crate::core::tick_meter::TickMeter;
    pub use crate::core::types::{Point, Rect, Scalar};
    pub use crate::error::{Result, RustCvError};
    #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
    pub use crate::videoio::{CameraExt, FrameDecodeExt, VideoCapture};
    #[cfg(all(feature = "video-io", not(target_arch = "wasm32")))]
    pub use crate::videoio::{
        EncodedPacket, OwnedEncodedPacket, VideoCodec, VideoDecodeLimits, VideoStreamInfo,
        VideoWriter,
    };
    #[cfg(all(feature = "camera", not(target_arch = "wasm32")))]
    pub use rustcv_camera::{
        ColorRange as CameraColorRange, ColorSpace as CameraColorSpace, Mat as CameraMat,
    };
}
