//! OpenCV-compatible synchronous video capture backed by `rustcv-camera` and its pluggable
//! [`CameraBackend`] HAL.
//!
//! Unlike async-channel wrappers, [`VideoCapture`] runs directly on the caller's thread
//! with zero hidden background threads and reuses the caller's [`Mat`] allocation across
//! frames after the first decode.
//!
//! ## `Mat` Boundary (`ADR-0001`)
//!
//! For 8-bit `BGR24` capture, [`VideoCapture`] decodes into `rustcv_camera::Mat` and transfers
//! ownership of the backing `Vec<u8>` into [`Mat`] with zero pixel copies (guarded by an RAII
//! decode guard). High-bit-depth and raw streams (`Y16`, `P010`, future `Z16`/Bayer/encoded
//! passthrough) travel via [`Frame`] / [`rustcv_camera::RawFrame`] and target [`Mat`] directly,
//! bypassing `rustcv_camera::Mat`.

#[cfg(feature = "video-io")]
pub mod container;
#[cfg(feature = "video-io")]
pub mod packet;
#[cfg(feature = "video-io")]
pub mod writer;

#[cfg(feature = "video-io")]
pub use packet::{
    EncodedPacket, OwnedEncodedPacket, VideoCodec, VideoDecodeLimits, VideoStreamInfo,
};
#[cfg(feature = "video-io")]
pub use writer::VideoWriter;

use crate::core::mat::{ColorRange, ColorSpace, ElementType, Mat, TensorLayout};
use crate::error::{Result, RustCvError};
use rustcv_camera::{
    Camera, CameraBackend, CameraConfig, CameraControls, CancelHandle, ColorRange as CamColorRange,
    ColorSpace as CamColorSpace, DeviceInfo, Frame, FrameDecodeLimits, OwnedFrame,
    PermissionStatus, PixelFormat, StreamStats,
};

/// Legacy frame producer trait retained for backward compatibility with `v0.3`.
///
/// New code should implement [`rustcv_camera::CameraBackend`] and construct
/// [`VideoCapture::from_backend`] instead.
#[deprecated(
    since = "0.4.0",
    note = "Implement rustcv_camera::CameraBackend and use VideoCapture::from_backend instead"
)]
pub trait FrameSource {
    /// Produce the next encoded/raw frame, or `Ok(None)` at end-of-stream.
    fn next_frame(&mut self) -> Result<Option<OwnedFrame>>;

    /// Optionally reconfigure capture resolution (hot-reloading).
    fn set_resolution(&mut self, _width: u32, _height: u32) -> Result<()> {
        Err(RustCvError::UnsupportedFormat(
            "set_resolution is not supported by this frame source".to_string(),
        ))
    }

    /// Return the current frame width in pixels.
    fn width(&self) -> u32;

    /// Return the current frame height in pixels.
    fn height(&self) -> u32;
}

#[cfg(feature = "video-io")]
enum FileContainer {
    Avi(container::AviDemuxer<std::io::BufReader<std::fs::File>>),
    Mp4(container::Mp4Demuxer<std::io::BufReader<std::fs::File>>),
    Sequence(container::ImageSequenceReader),
}

#[cfg(feature = "video-io")]
struct FileCaptureSource {
    container: FileContainer,
    packet_buf: Vec<u8>,
    limits: VideoDecodeLimits,
}

#[allow(deprecated)]
enum CaptureSource {
    Hardware(Camera),
    Backend(Camera<Box<dyn CameraBackend>>),
    LegacyCustom(Box<dyn FrameSource>),
    #[cfg(feature = "video-io")]
    File(Box<FileCaptureSource>),
}

/// Map `rustcv_camera` colorimetry onto `rustcv::core::mat` colorimetry.
fn map_color_space(cs: CamColorSpace) -> ColorSpace {
    match cs {
        CamColorSpace::Bt601 => ColorSpace::Bt601,
        CamColorSpace::Bt709 => ColorSpace::Bt709,
        CamColorSpace::Bt2020 => ColorSpace::Bt2020,
        _ => ColorSpace::Srgb,
    }
}

fn map_color_range(cr: CamColorRange) -> ColorRange {
    match cr {
        CamColorRange::Limited => ColorRange::Limited,
        _ => ColorRange::Full,
    }
}

impl From<CamColorSpace> for ColorSpace {
    fn from(cs: CamColorSpace) -> Self {
        map_color_space(cs)
    }
}

impl From<CamColorRange> for ColorRange {
    fn from(cr: CamColorRange) -> Self {
        map_color_range(cr)
    }
}

impl TryFrom<rustcv_camera::Mat> for Mat {
    type Error = RustCvError;

    /// Convert a decoded [`rustcv_camera::Mat`] into a [`Mat`] with zero pixel copies.
    ///
    /// Preserves colorimetry metadata (`color_space` and `color_range`) for both empty and
    /// non-empty matrices, validates dimensions/stride/channel counts, and transfers ownership
    /// of the underlying `Vec<u8>` buffer via [`rustcv_camera::Mat::into_vec`].
    fn try_from(cam_mat: rustcv_camera::Mat) -> Result<Self> {
        let color_space = ColorSpace::from(cam_mat.color_space());
        let color_range = ColorRange::from(cam_mat.color_range());

        if cam_mat.is_empty() {
            let mut data = cam_mat.into_vec();
            data.clear();
            return Ok(Mat {
                data,
                rows: 0,
                cols: 0,
                step: 0,
                channels: 0,
                elem_type: ElementType::U8,
                color_space,
                color_range,
                layout: TensorLayout::Hwc,
            });
        }

        let (rows, cols, channels) =
            validate_cam_mat_dims(cam_mat.rows(), cam_mat.cols(), cam_mat.channels())?;
        let step = cam_mat.step();
        let data = cam_mat.into_vec();
        let mut mat = Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8)?;
        mat.color_space = color_space;
        mat.color_range = color_range;
        Ok(mat)
    }
}

/// Safely convert a `u32` pixel dimension to OpenCV's signed `i32` representation.
fn dim_to_i32(value: u32, label: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        RustCvError::InvalidDimensions(format!("capture {label} ({value}) exceeds i32::MAX"))
    })
}

/// Validate `rustcv_camera::Mat` dimensions and channel count for conversion to [`Mat`].
fn validate_cam_mat_dims(
    cam_rows: u32,
    cam_cols: u32,
    cam_channels: u32,
) -> Result<(i32, i32, u8)> {
    let rows = dim_to_i32(cam_rows, "height")?;
    let cols = dim_to_i32(cam_cols, "width")?;
    let channels = u8::try_from(cam_channels).map_err(|_| {
        RustCvError::InvalidDimensions(format!(
            "capture channel count ({cam_channels}) exceeds u8::MAX"
        ))
    })?;
    Ok((rows, cols, channels))
}

/// Validate `rustcv_camera::Mat` dimensions, channel count (`1 | 3 | 4`), row stride, and
/// backing byte length before committing into a `rustcv::Mat`, matching `Mat::from_raw_parts`.
fn validate_cam_mat_layout(
    cam_rows: u32,
    cam_cols: u32,
    cam_channels: u32,
    cam_step: usize,
    data_len: usize,
) -> Result<(i32, i32, u8)> {
    let (rows, cols, channels) = validate_cam_mat_dims(cam_rows, cam_cols, cam_channels)?;
    if !matches!(channels, 1 | 3 | 4) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1, 3, or 4".to_string(),
            actual: channels,
        });
    }
    if rows <= 0 || cols <= 0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "capture frame dimensions must be positive, got {cols}x{rows}"
        )));
    }
    let row_bytes = (cols as usize)
        .checked_mul(usize::from(channels))
        .ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "capture row byte width overflow for {cols}x{rows}x{channels}"
            ))
        })?;
    if cam_step < row_bytes {
        return Err(RustCvError::InvalidDimensions(format!(
            "capture row step ({cam_step}) smaller than packed row width ({row_bytes})"
        )));
    }
    let min_bytes = (rows as usize - 1)
        .checked_mul(cam_step)
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or_else(|| {
            RustCvError::InvalidDimensions(format!(
                "capture frame byte span overflow for {cols}x{rows} step={cam_step}"
            ))
        })?;
    if data_len < min_bytes {
        return Err(RustCvError::InvalidDimensions(format!(
            "capture buffer too small: got {data_len} bytes, need at least {min_bytes} bytes"
        )));
    }
    Ok((rows, cols, channels))
}

/// Reset a matrix's geometric metadata and byte length to empty while keeping its backing
/// `Vec<u8>` capacity intact for zero-allocation reuse.
fn clear_mat_metadata(mat: &mut Mat) {
    mat.data.clear();
    mat.rows = 0;
    mat.cols = 0;
    mat.channels = 0;
    mat.step = 0;
    mat.layout = TensorLayout::Hwc;
}

/// RAII guard lending `dst.data` to a temporary `rustcv_camera::Mat` while guaranteeing
/// that:
/// 1. On panic/unwind, `dst.data` is restored (preserving heap capacity) and `dst`'s
///    metadata is cleared so `dst` never retains non-zero dimensions with an empty buffer.
/// 2. On commit, `rows`/`cols`/`channels`/`step`/`data.len()` are validated via
///    [`validate_cam_mat_layout`] before mutating metadata; if validation fails after
///    `dst.data` was overwritten, `clear_mat_metadata(dst)` prevents buffer/metadata desync.
struct MatDecodeGuard<'a> {
    dst: &'a mut Mat,
    cam_mat: Option<rustcv_camera::Mat>,
}

impl<'a> MatDecodeGuard<'a> {
    fn new(dst: &'a mut Mat) -> Self {
        let buf = std::mem::take(&mut dst.data);
        Self {
            dst,
            cam_mat: Some(rustcv_camera::Mat::from_buf(buf)),
        }
    }

    fn cam_mat_mut(&mut self) -> &mut rustcv_camera::Mat {
        self.cam_mat
            .as_mut()
            .expect("MatDecodeGuard cam_mat present before finish")
    }

    /// Restore `dst.data` without committing a new frame. When `clear_on_error` is `true`,
    /// also clears `dst` metadata (preserving `dst.data` capacity).
    fn restore(mut self, clear_on_error: bool) {
        if let Some(cam_mat) = self.cam_mat.take() {
            self.dst.data = cam_mat.into_vec();
        }
        if clear_on_error {
            clear_mat_metadata(self.dst);
        }
    }

    /// Restore `dst.data`, validate the decoded frame layout, and commit metadata into `dst`.
    /// Returns `(rows, cols)` on success; on layout validation error, clears `dst` metadata
    /// so `dst` never pairs newly written bytes with stale dimensions.
    fn commit(mut self) -> Result<(i32, i32)> {
        let cam_mat = self
            .cam_mat
            .take()
            .expect("MatDecodeGuard cam_mat present on commit");
        let cam_rows = cam_mat.rows();
        let cam_cols = cam_mat.cols();
        let cam_channels = cam_mat.channels();
        let cam_step = cam_mat.step();
        let cam_cs = cam_mat.color_space();
        let cam_cr = cam_mat.color_range();
        self.dst.data = cam_mat.into_vec();

        let (rows, cols, channels) = match validate_cam_mat_layout(
            cam_rows,
            cam_cols,
            cam_channels,
            cam_step,
            self.dst.data.len(),
        ) {
            Ok(v) => v,
            Err(err) => {
                clear_mat_metadata(self.dst);
                return Err(err);
            }
        };

        self.dst.rows = rows;
        self.dst.cols = cols;
        self.dst.channels = channels;
        self.dst.step = cam_step;
        self.dst.elem_type = ElementType::U8;
        self.dst.layout = TensorLayout::Hwc;
        self.dst.color_space = cam_cs.into();
        self.dst.color_range = cam_cr.into();
        Ok((rows, cols))
    }
}

impl Drop for MatDecodeGuard<'_> {
    fn drop(&mut self) {
        if let Some(cam_mat) = self.cam_mat.take() {
            // Unwinding out of backend/decoder: restore buffer capacity and clear stale dims.
            self.dst.data = cam_mat.into_vec();
            clear_mat_metadata(self.dst);
        }
    }
}

/// Extension trait adapting [`Camera`] to decode directly into [`Mat`] buffers.
pub trait CameraExt {
    /// Capture and decode the next frame into `dst` (packed BGR24), reusing `dst.data`
    /// without extra copies or steady-state heap allocations.
    ///
    /// Returns `Ok(false)` when the backend signals end-of-stream, leaving `dst` untouched.
    /// On capture or decode errors, `dst`'s backing buffer capacity and previous valid frame
    /// metadata remain intact.
    fn read_decoded_mat(&mut self, dst: &mut Mat) -> Result<bool>;
}

impl<B: CameraBackend> CameraExt for Camera<B> {
    fn read_decoded_mat(&mut self, dst: &mut Mat) -> Result<bool> {
        let mut guard = MatDecodeGuard::new(dst);
        let read_res = self.read_decoded(guard.cam_mat_mut());

        match read_res {
            Ok(true) => {
                guard.commit()?;
                Ok(true)
            }
            Ok(false) => {
                guard.restore(false);
                Ok(false)
            }
            Err(err) => {
                guard.restore(false);
                Err(err.into())
            }
        }
    }
}

/// Extension trait enabling [`Frame`] and [`OwnedFrame`] to decode directly into [`Mat`]
/// and expose colorimetry as `rustcv` [`ColorSpace`] / [`ColorRange`].
pub trait FrameDecodeExt {
    /// Decode this frame into an existing reusable BGR24 [`Mat`] using default
    /// [`FrameDecodeLimits`].
    ///
    /// Reuses `dst.data` in steady state without extra heap allocations. On decode failure,
    /// `dst`'s backing buffer capacity and previous valid frame metadata remain intact.
    fn decode_into_mat(&self, dst: &mut Mat) -> Result<()>;

    /// Decode this frame into an existing reusable BGR24 [`Mat`] while enforcing explicit
    /// [`FrameDecodeLimits`].
    ///
    /// Reuses `dst.data` in steady state without extra heap allocations. On decode or limit
    /// failure, `dst`'s backing buffer capacity and previous valid frame metadata remain intact.
    fn decode_into_mat_with_limits(&self, dst: &mut Mat, limits: FrameDecodeLimits) -> Result<()>;

    /// Decode this frame into a newly allocated BGR24 [`Mat`].
    fn decode_bgr_mat(&self) -> Result<Mat>;

    /// Decode a 16-bit monochrome / depth / thermal [`PixelFormat::Y16`] frame directly into an
    /// existing reusable 1-channel [`ElementType::U16`] [`Mat`] using default
    /// [`FrameDecodeLimits`], bypassing `rustcv_camera::Mat` per ADR-0001.
    ///
    /// Preserves exact 16-bit little-endian sample values without 8-bit truncation and performs
    /// zero steady-state heap allocations once `dst` capacity suffices. On error, `dst` is left
    /// completely untouched (strong exception safety).
    fn decode_into_u16_mat(&self, dst: &mut Mat) -> Result<()>;

    /// Decode a [`PixelFormat::Y16`] frame directly into an existing reusable 1-channel
    /// [`ElementType::U16`] [`Mat`] while enforcing explicit [`FrameDecodeLimits`].
    ///
    /// Validates pixel format, dimensions, `limits`, row stride, and source buffer length before
    /// mutating `dst`, preserving strong exception safety on every failure path.
    fn decode_into_u16_mat_with_limits(
        &self,
        dst: &mut Mat,
        limits: FrameDecodeLimits,
    ) -> Result<()>;

    /// Return the frame's capture driver color space mapped to [`ColorSpace`].
    fn rustcv_color_space(&self) -> ColorSpace;

    /// Return the frame's capture driver quantization range mapped to [`ColorRange`].
    fn rustcv_color_range(&self) -> ColorRange;
}

impl FrameDecodeExt for Frame<'_> {
    fn decode_into_mat(&self, dst: &mut Mat) -> Result<()> {
        self.decode_into_mat_with_limits(dst, FrameDecodeLimits::default())
    }

    fn decode_into_mat_with_limits(&self, dst: &mut Mat, limits: FrameDecodeLimits) -> Result<()> {
        let mut guard = MatDecodeGuard::new(dst);
        let decode_res = self.decode_into_with_limits(guard.cam_mat_mut(), limits);

        match decode_res {
            Ok(()) => {
                guard.commit()?;
                Ok(())
            }
            Err(err) => {
                guard.restore(false);
                Err(err.into())
            }
        }
    }

    fn decode_bgr_mat(&self) -> Result<Mat> {
        let mut dst = Mat::empty();
        self.decode_into_mat(&mut dst)?;
        Ok(dst)
    }

    fn decode_into_u16_mat(&self, dst: &mut Mat) -> Result<()> {
        self.decode_into_u16_mat_with_limits(dst, FrameDecodeLimits::default())
    }

    fn decode_into_u16_mat_with_limits(
        &self,
        dst: &mut Mat,
        limits: FrameDecodeLimits,
    ) -> Result<()> {
        if self.pixel_format() != PixelFormat::Y16 {
            return Err(RustCvError::UnsupportedFormat(format!(
                "decode_into_u16_mat requires PixelFormat::Y16, got {}",
                self.pixel_format()
            )));
        }

        let w = self.width();
        let h = self.height();
        if w == 0 || h == 0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "Y16 frame dimensions must be positive, got {w}x{h}"
            )));
        }
        if w > limits.max_width || h > limits.max_height {
            return Err(RustCvError::InvalidDimensions(format!(
                "Y16 frame dimensions ({w}x{h}) exceed FrameDecodeLimits ({}x{})",
                limits.max_width, limits.max_height
            )));
        }

        let rows = dim_to_i32(h, "height")?;
        let cols = dim_to_i32(w, "width")?;
        let rows_u = rows as usize;
        let cols_u = cols as usize;
        let row_bytes = cols_u.checked_mul(2).ok_or_else(|| {
            RustCvError::InvalidDimensions("Y16 row byte width overflow".to_string())
        })?;
        let total_bytes = rows_u.checked_mul(row_bytes).ok_or_else(|| {
            RustCvError::MemoryLimitExceeded("Y16 frame byte size overflow".to_string())
        })?;
        if total_bytes > limits.max_output_bytes {
            return Err(RustCvError::MemoryLimitExceeded(format!(
                "Y16 output size ({total_bytes} bytes) exceeds FrameDecodeLimits::max_output_bytes ({} bytes)",
                limits.max_output_bytes
            )));
        }

        let src_stride = if self.stride() == 0 {
            row_bytes
        } else {
            self.stride()
        };
        if src_stride < row_bytes {
            return Err(RustCvError::InvalidDimensions(format!(
                "Y16 source stride ({src_stride}) is smaller than packed row width ({row_bytes})"
            )));
        }
        let min_src_bytes = (rows_u - 1)
            .checked_mul(src_stride)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or_else(|| {
                RustCvError::InvalidDimensions("Y16 source buffer span overflow".to_string())
            })?;
        let src_data = self.data();
        if src_data.len() < min_src_bytes {
            return Err(RustCvError::InvalidDimensions(format!(
                "Y16 source buffer too small: got {} bytes, need at least {min_src_bytes} bytes",
                src_data.len()
            )));
        }

        // All preconditions verified — safe to resize `dst` and copy scanlines.
        dst.ensure_size(rows, cols, 1, ElementType::U16)?;
        dst.color_space = self.rustcv_color_space();
        dst.color_range = self.rustcv_color_range();

        #[cfg(target_endian = "little")]
        {
            if src_stride == row_bytes {
                dst.data.copy_from_slice(&src_data[..total_bytes]);
            } else {
                for (r, dst_row) in dst.data.chunks_exact_mut(row_bytes).enumerate() {
                    let s_off = r * src_stride;
                    dst_row.copy_from_slice(&src_data[s_off..s_off + row_bytes]);
                }
            }
        }
        #[cfg(target_endian = "big")]
        {
            for (r, dst_row) in dst.data.chunks_exact_mut(row_bytes).enumerate() {
                let s_off = r * src_stride;
                let src_row = &src_data[s_off..s_off + row_bytes];
                let (s_pairs, _) = src_row.as_chunks::<2>();
                let (d_pairs, _) = dst_row.as_chunks_mut::<2>();
                for (d_px, &s_px) in d_pairs.iter_mut().zip(s_pairs) {
                    *d_px = u16::from_le_bytes(s_px).to_ne_bytes();
                }
            }
        }

        Ok(())
    }

    fn rustcv_color_space(&self) -> ColorSpace {
        self.color_space().into()
    }

    fn rustcv_color_range(&self) -> ColorRange {
        self.color_range().into()
    }
}

impl FrameDecodeExt for OwnedFrame {
    fn decode_into_mat(&self, dst: &mut Mat) -> Result<()> {
        self.as_frame().decode_into_mat(dst)
    }

    fn decode_into_mat_with_limits(&self, dst: &mut Mat, limits: FrameDecodeLimits) -> Result<()> {
        self.as_frame().decode_into_mat_with_limits(dst, limits)
    }

    fn decode_bgr_mat(&self) -> Result<Mat> {
        self.as_frame().decode_bgr_mat()
    }

    fn decode_into_u16_mat(&self, dst: &mut Mat) -> Result<()> {
        self.as_frame().decode_into_u16_mat(dst)
    }

    fn decode_into_u16_mat_with_limits(
        &self,
        dst: &mut Mat,
        limits: FrameDecodeLimits,
    ) -> Result<()> {
        self.as_frame().decode_into_u16_mat_with_limits(dst, limits)
    }

    fn rustcv_color_space(&self) -> ColorSpace {
        self.color_space().into()
    }

    fn rustcv_color_range(&self) -> ColorRange {
        self.color_range().into()
    }
}

/// OpenCV-style synchronous video capture device.
pub struct VideoCapture {
    source: Option<CaptureSource>,
    width: i32,
    height: i32,
}

impl VideoCapture {
    /// Enumerate all capture-capable cameras attached to the host system.
    pub fn list_devices() -> Result<Vec<DeviceInfo>> {
        Camera::list_devices().map_err(Into::into)
    }

    /// Query the OS camera privacy permission status without prompting the user.
    pub fn permission_status() -> PermissionStatus {
        Camera::permission_status()
    }

    /// Request OS camera privacy permission if currently undetermined.
    pub fn request_permission() -> PermissionStatus {
        Camera::request_permission()
    }

    /// Open a hardware camera by device index (`0` = first camera) using safe defaults
    /// (`640x480 @ 30fps`).
    pub fn new(index: u32) -> Result<Self> {
        let camera = Camera::open(index)?;
        let width = dim_to_i32(camera.width(), "width")?;
        let height = dim_to_i32(camera.height(), "height")?;
        Ok(Self {
            source: Some(CaptureSource::Hardware(camera)),
            width,
            height,
        })
    }

    /// Open a hardware camera by device index (`0` = first camera) using safe defaults
    /// (`640x480 @ 30fps`). Alias for [`Self::new`] matching [`rustcv_camera::VideoCapture::open`].
    pub fn open(index: u32) -> Result<Self> {
        Self::new(index)
    }

    /// Open a hardware camera with an explicit [`CameraConfig`] (e.g., custom resolution,
    /// fixed FPS, [`CameraConfig::max_fps`], or [`CameraConfig::timeout`]).
    pub fn with_config(index: u32, config: CameraConfig) -> Result<Self> {
        let camera = Camera::open_with(index, config)?;
        let width = dim_to_i32(camera.width(), "width")?;
        let height = dim_to_i32(camera.height(), "height")?;
        Ok(Self {
            source: Some(CaptureSource::Hardware(camera)),
            width,
            height,
        })
    }

    /// Open a hardware camera with an explicit [`CameraConfig`]. Alias for [`Self::with_config`]
    /// matching [`rustcv_camera::VideoCapture::open_with`].
    pub fn open_with(index: u32, config: CameraConfig) -> Result<Self> {
        Self::with_config(index, config)
    }

    /// Open a hardware camera by its stable platform identifier ([`DeviceInfo::id`]).
    pub fn open_by_id(id: &str, config: CameraConfig) -> Result<Self> {
        let camera = Camera::open_by_id(id, config)?;
        let width = dim_to_i32(camera.width(), "width")?;
        let height = dim_to_i32(camera.height(), "height")?;
        Ok(Self {
            source: Some(CaptureSource::Hardware(camera)),
            width,
            height,
        })
    }

    /// Create a `VideoCapture` backed by any pluggable [`CameraBackend`] implementation
    /// (such as `rustcv-simulation::SimulatedCamera` or external vendor HAL crates).
    pub fn from_backend<B: CameraBackend + 'static>(
        backend: B,
        device: &str,
        config: CameraConfig,
    ) -> Result<Self> {
        let boxed: Box<dyn CameraBackend> = Box::new(backend);
        let camera = Camera::from_backend(boxed, device, config)?;
        let width = dim_to_i32(camera.width(), "width")?;
        let height = dim_to_i32(camera.height(), "height")?;
        Ok(Self {
            source: Some(CaptureSource::Backend(camera)),
            width,
            height,
        })
    }

    /// Create a `VideoCapture` backed by a legacy [`FrameSource`].
    #[deprecated(
        since = "0.4.0",
        note = "Implement rustcv_camera::CameraBackend and use VideoCapture::from_backend instead"
    )]
    #[allow(deprecated)]
    pub fn from_source(source: Box<dyn FrameSource>) -> Self {
        let width = i32::try_from(source.width()).unwrap_or(i32::MAX);
        let height = i32::try_from(source.height()).unwrap_or(i32::MAX);
        Self {
            source: Some(CaptureSource::LegacyCustom(source)),
            width,
            height,
        }
    }

    /// Open a video file (`.avi`, `.mp4`), numbered image sequence (`frame_%04d.png`), or image
    /// directory using [`VideoDecodeLimits::default()`].
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be opened, the container format is unsupported or
    /// malformed, or stream parameters violate [`VideoDecodeLimits::default()`].
    #[cfg(feature = "video-io")]
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::from_file_with_limits(path, VideoDecodeLimits::default())
    }

    /// Open a video file or image sequence while enforcing explicit [`VideoDecodeLimits`].
    ///
    /// Automatically detects image sequences (directory or printf `%d`/`%0Nd` pattern),
    /// RIFF/AVI (`MJPG`, `RawBgr24`), and ISO BMFF/MP4 (`Mjpeg`, `H264`, `H265`) via magic-byte
    /// probing with extension fallback.
    #[cfg(feature = "video-io")]
    pub fn from_file_with_limits(
        path: impl AsRef<std::path::Path>,
        limits: VideoDecodeLimits,
    ) -> Result<Self> {
        use std::io::{BufReader, Read, Seek, SeekFrom};

        let path = path.as_ref();
        let container = if path.is_dir()
            || path
                .to_str()
                .and_then(container::sequence::parse_printf_pattern)
                .is_some()
        {
            FileContainer::Sequence(container::ImageSequenceReader::open_with_limits(
                path, limits,
            )?)
        } else {
            let mut file = std::fs::File::open(path)?;
            let mut magic = [0u8; 12];
            let n = file.read(&mut magic)?;
            file.seek(SeekFrom::Start(0))?;
            let reader = BufReader::new(file);

            if n >= 12 && &magic[0..4] == b"RIFF" && &magic[8..12] == b"AVI " {
                FileContainer::Avi(container::AviDemuxer::open_with_limits(reader, limits)?)
            } else if n >= 8
                && matches!(
                    &magic[4..8],
                    b"ftyp" | b"moov" | b"mdat" | b"free" | b"wide" | b"skip"
                )
            {
                FileContainer::Mp4(container::Mp4Demuxer::open_with_limits(reader, limits)?)
            } else {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                match ext.as_str() {
                    "avi" => {
                        FileContainer::Avi(container::AviDemuxer::open_with_limits(reader, limits)?)
                    }
                    "mp4" | "m4v" | "mov" => {
                        FileContainer::Mp4(container::Mp4Demuxer::open_with_limits(reader, limits)?)
                    }
                    _ => {
                        return Err(RustCvError::UnsupportedFormat(format!(
                            "unrecognized video container format: {}",
                            path.display()
                        )));
                    }
                }
            }
        };

        let (raw_w, raw_h) = match &container {
            FileContainer::Avi(d) => (d.stream_info().width, d.stream_info().height),
            FileContainer::Mp4(d) => (d.stream_info().width, d.stream_info().height),
            FileContainer::Sequence(s) => (s.stream_info().width, s.stream_info().height),
        };
        let width = dim_to_i32(raw_w, "width")?;
        let height = dim_to_i32(raw_h, "height")?;

        Ok(Self {
            source: Some(CaptureSource::File(Box::new(FileCaptureSource {
                container,
                packet_buf: Vec::new(),
                limits,
            }))),
            width,
            height,
        })
    }

    /// Return parsed [`VideoStreamInfo`] when this `VideoCapture` was opened from a video file
    /// or image sequence (`None` for live hardware/backend cameras).
    #[cfg(feature = "video-io")]
    pub fn stream_info(&self) -> Option<&VideoStreamInfo> {
        match self.source.as_ref()? {
            CaptureSource::File(f) => match &f.container {
                FileContainer::Avi(d) => Some(d.stream_info()),
                FileContainer::Mp4(d) => Some(d.stream_info()),
                FileContainer::Sequence(s) => Some(s.stream_info()),
            },
            _ => None,
        }
    }

    /// Seek a file-backed `VideoCapture` to an exact 0-based frame index (`0..=frame_count`).
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::UnsupportedFormat`] for live camera sources or
    /// [`RustCvError::InvalidDimensions`] when `frame_index` is out of range.
    #[cfg(feature = "video-io")]
    pub fn seek_frame(&mut self, frame_index: u64) -> Result<()> {
        match self.source.as_mut() {
            Some(CaptureSource::File(f)) => match &mut f.container {
                FileContainer::Avi(d) => d.seek_frame(frame_index),
                FileContainer::Mp4(d) => d.seek_frame(frame_index),
                FileContainer::Sequence(s) => s.seek_frame(frame_index),
            },
            Some(_) => Err(RustCvError::UnsupportedFormat(
                "seek_frame is only supported for file-backed VideoCapture".to_string(),
            )),
            None => Err(RustCvError::Camera(
                rustcv_camera::CameraError::StreamNotStarted,
            )),
        }
    }

    /// Seek a file-backed `VideoCapture` to the frame at or immediately preceding `timestamp_us`.
    ///
    /// # Errors
    ///
    /// Returns [`RustCvError::UnsupportedFormat`] for live camera sources.
    #[cfg(feature = "video-io")]
    pub fn seek_timestamp_us(&mut self, timestamp_us: u64) -> Result<()> {
        match self.source.as_mut() {
            Some(CaptureSource::File(f)) => match &mut f.container {
                FileContainer::Avi(d) => d.seek_timestamp_us(timestamp_us),
                FileContainer::Mp4(d) => d.seek_timestamp_us(timestamp_us),
                FileContainer::Sequence(s) => s.seek_timestamp_us(timestamp_us),
            },
            Some(_) => Err(RustCvError::UnsupportedFormat(
                "seek_timestamp_us is only supported for file-backed VideoCapture".to_string(),
            )),
            None => Err(RustCvError::Camera(
                rustcv_camera::CameraError::StreamNotStarted,
            )),
        }
    }

    /// Read the next encoded packet from a container file (`AVI` / `MP4`) directly into `buf`
    /// with zero steady-state heap allocations and zero re-encoding.
    ///
    /// Returns `Ok(None)` at end-of-stream or after [`Self::release`]. Use this method for
    /// zero-reencode [`VideoCodec::H264`], [`VideoCodec::H265`], and [`VideoCodec::Mjpeg`]
    /// packet passthrough pipelines.
    #[cfg(feature = "video-io")]
    pub fn read_packet_into<'a>(
        &mut self,
        buf: &'a mut Vec<u8>,
    ) -> Result<Option<EncodedPacket<'a>>> {
        let Some(source) = self.source.as_mut() else {
            return Ok(None);
        };
        match source {
            CaptureSource::File(f) => match &mut f.container {
                FileContainer::Avi(d) => d.read_packet_into(buf),
                FileContainer::Mp4(d) => d.read_packet_into(buf),
                FileContainer::Sequence(_) => Err(RustCvError::UnsupportedFormat(
                    "read_packet_into is not supported for image sequences; use read(&mut Mat)"
                        .to_string(),
                )),
            },
            _ => Err(RustCvError::UnsupportedFormat(
                "read_packet_into is only supported for container-backed VideoCapture".to_string(),
            )),
        }
    }

    /// Close and release the underlying capture source immediately.
    pub fn release(&mut self) {
        self.source = None;
        self.width = 0;
        self.height = 0;
    }

    /// Read and decode the next frame into `mat` (packed BGR24), reusing `mat.data` without
    /// extra copies or per-frame heap allocations.
    ///
    /// Returns `Ok(false)` at end-of-stream or after [`Self::release`].
    ///
    /// On capture or decode errors, `mat`'s geometric metadata and `mat.data` length are cleared
    /// (`mat.is_empty()` and `mat.data.is_empty()` both become `true`) while preserving its heap
    /// buffer capacity for zero-allocation reuse on subsequent calls. By contrast,
    /// [`CameraExt::read_decoded_mat`] and [`rustcv_camera::VideoCapture::read`] leave the
    /// previous valid frame in `mat` intact on transient errors.
    pub fn read(&mut self, mat: &mut Mat) -> Result<bool> {
        let Some(source) = self.source.as_mut() else {
            return Ok(false);
        };

        #[cfg(feature = "video-io")]
        if let CaptureSource::File(file_src) = source {
            let res = read_file_frame(file_src, mat);
            match res {
                Ok(true) => {
                    self.width = mat.cols;
                    self.height = mat.rows;
                    return Ok(true);
                }
                Ok(false) => return Ok(false),
                Err(err) => {
                    clear_mat_metadata(mat);
                    return Err(err);
                }
            }
        }

        let mut guard = MatDecodeGuard::new(mat);

        let read_res: Result<bool> = match source {
            CaptureSource::Hardware(cam) => {
                let res = cam.read_decoded(guard.cam_mat_mut()).map_err(Into::into);
                if let (Ok(w), Ok(h)) = (
                    dim_to_i32(cam.width(), "width"),
                    dim_to_i32(cam.height(), "height"),
                ) {
                    self.width = w;
                    self.height = h;
                }
                res
            }
            CaptureSource::Backend(cam) => {
                let res = cam.read_decoded(guard.cam_mat_mut()).map_err(Into::into);
                if let (Ok(w), Ok(h)) = (
                    dim_to_i32(cam.width(), "width"),
                    dim_to_i32(cam.height(), "height"),
                ) {
                    self.width = w;
                    self.height = h;
                }
                res
            }
            #[allow(deprecated)]
            CaptureSource::LegacyCustom(src) => match src.next_frame() {
                Ok(Some(owned)) => match owned.as_frame().decode_into(guard.cam_mat_mut()) {
                    Ok(()) => Ok(true),
                    Err(e) => Err(e.into()),
                },
                Ok(None) => Ok(false),
                Err(e) => Err(e),
            },
            #[cfg(feature = "video-io")]
            CaptureSource::File(_) => unreachable!("handled above"),
        };

        match read_res {
            Ok(true) => {
                let (rows, cols) = guard.commit()?;
                self.width = cols;
                self.height = rows;
                Ok(true)
            }
            Ok(false) => {
                guard.restore(false);
                Ok(false)
            }
            Err(err) => {
                guard.restore(true);
                Err(err)
            }
        }
    }

    /// Dynamically change the capture resolution (hot-reloading) with rollback on failure.
    ///
    /// Always refreshes cached dimensions from the underlying source, even when resolution
    /// change fails and rolls back to a different resolved mode.
    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        let Some(source) = self.source.as_mut() else {
            return Err(RustCvError::Camera(
                rustcv_camera::CameraError::StreamNotStarted,
            ));
        };

        let (res, raw_w, raw_h) = match source {
            CaptureSource::Hardware(cam) => (
                cam.set_resolution(width, height).map_err(RustCvError::from),
                cam.width(),
                cam.height(),
            ),
            CaptureSource::Backend(cam) => (
                cam.set_resolution(width, height).map_err(RustCvError::from),
                cam.width(),
                cam.height(),
            ),
            #[allow(deprecated)]
            CaptureSource::LegacyCustom(src) => {
                (src.set_resolution(width, height), src.width(), src.height())
            }
            #[cfg(feature = "video-io")]
            CaptureSource::File(_) => {
                return Err(RustCvError::UnsupportedFormat(
                    "set_resolution is not supported for file-backed VideoCapture".to_string(),
                ));
            }
        };

        let w_res = dim_to_i32(raw_w, "width");
        let h_res = dim_to_i32(raw_h, "height");
        if let Ok(w) = &w_res {
            self.width = *w;
        }
        if let Ok(h) = &h_res {
            self.height = *h;
        }
        res?;
        w_res?;
        h_res?;
        Ok(())
    }

    /// Return a cloneable [`CancelHandle`] to unblock [`Self::read`] from another thread,
    /// if supported by the underlying backend.
    pub fn cancel_handle(&self) -> Option<CancelHandle> {
        match self.source.as_ref()? {
            CaptureSource::Hardware(cam) => cam.cancel_handle(),
            CaptureSource::Backend(cam) => cam.cancel_handle(),
            CaptureSource::LegacyCustom(_) => None,
            #[cfg(feature = "video-io")]
            CaptureSource::File(_) => None,
        }
    }

    /// Access synchronous hardware camera controls if supported by the underlying backend.
    pub fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        match self.source.as_mut()? {
            CaptureSource::Hardware(cam) => cam.controls(),
            CaptureSource::Backend(cam) => cam.controls(),
            CaptureSource::LegacyCustom(_) => None,
            #[cfg(feature = "video-io")]
            CaptureSource::File(_) => None,
        }
    }

    /// Return cumulative stream health statistics for the underlying camera backend.
    pub fn stats(&self) -> Option<StreamStats> {
        match self.source.as_ref()? {
            CaptureSource::Hardware(cam) => Some(cam.stats()),
            CaptureSource::Backend(cam) => Some(cam.stats()),
            CaptureSource::LegacyCustom(_) => None,
            #[cfg(feature = "video-io")]
            CaptureSource::File(_) => None,
        }
    }

    /// Returns `true` if the underlying capture source is currently open and actively streaming.
    ///
    /// Transitions to `false` after [`Self::release`], end-of-stream, fatal stream errors
    /// (`Disconnected`, `StreamNotStarted`), or a failed [`Self::set_resolution`] rollback.
    pub fn is_opened(&self) -> bool {
        match self.source.as_ref() {
            Some(CaptureSource::Hardware(cam)) => cam.is_streaming(),
            Some(CaptureSource::Backend(cam)) => cam.is_streaming(),
            #[allow(deprecated)]
            Some(CaptureSource::LegacyCustom(_)) => true,
            #[cfg(feature = "video-io")]
            Some(CaptureSource::File(_)) => true,
            None => false,
        }
    }

    /// Return the negotiated capture width in pixels.
    pub fn get_width(&self) -> i32 {
        self.width
    }

    /// Return the negotiated capture height in pixels.
    pub fn get_height(&self) -> i32 {
        self.height
    }

    /// Return the negotiated capture width in pixels (`u32` parity with
    /// [`rustcv_camera::VideoCapture::width`]).
    pub fn width(&self) -> u32 {
        u32::try_from(self.width).unwrap_or(0)
    }

    /// Return the negotiated capture height in pixels (`u32` parity with
    /// [`rustcv_camera::VideoCapture::height`]).
    pub fn height(&self) -> u32 {
        u32::try_from(self.height).unwrap_or(0)
    }
}

/// Decode the next frame from a file-backed [`FileCaptureSource`] into `mat`, reusing both
/// `file_src.packet_buf` and `mat.data`.
#[cfg(feature = "video-io")]
fn read_file_frame(file_src: &mut FileCaptureSource, mat: &mut Mat) -> Result<bool> {
    if let FileContainer::Sequence(ref mut s) = file_src.container {
        return s.read_frame_into(mat);
    }
    let (codec, width, height, bottom_up) = match &file_src.container {
        FileContainer::Avi(d) => (
            d.stream_info().codec,
            d.stream_info().width,
            d.stream_info().height,
            d.is_bottom_up(),
        ),
        FileContainer::Mp4(d) => (
            d.stream_info().codec,
            d.stream_info().width,
            d.stream_info().height,
            false,
        ),
        FileContainer::Sequence(_) => unreachable!(),
    };

    if matches!(codec, VideoCodec::H264 | VideoCodec::H265) {
        return Err(RustCvError::UnsupportedFormat(format!(
            "{codec:?} streams are zero-reencode passthrough-only; call VideoCapture::read_packet_into() instead"
        )));
    }

    let pkt_pts = match &mut file_src.container {
        FileContainer::Avi(d) => match d.read_packet_into(&mut file_src.packet_buf)? {
            Some(pkt) => pkt.pts_us,
            None => return Ok(false),
        },
        FileContainer::Mp4(d) => match d.read_packet_into(&mut file_src.packet_buf)? {
            Some(pkt) => pkt.pts_us,
            None => return Ok(false),
        },
        FileContainer::Sequence(_) => unreachable!(),
    };

    match codec {
        VideoCodec::RawBgr24 => {
            let rows = dim_to_i32(height, "height")? as usize;
            let cols = dim_to_i32(width, "width")? as usize;
            let row_bytes = cols.checked_mul(3).ok_or_else(|| {
                RustCvError::InvalidDimensions("RawBgr24 row byte width overflow".to_string())
            })?;
            let dib_stride = row_bytes.div_ceil(4) * 4;
            let need_bytes = rows.checked_mul(dib_stride).ok_or_else(|| {
                RustCvError::InvalidDimensions("RawBgr24 frame size overflow".to_string())
            })?;
            if file_src.packet_buf.len() < need_bytes {
                return Err(RustCvError::InvalidDimensions(format!(
                    "RawBgr24 AVI packet truncated: got {} bytes, need {need_bytes} bytes",
                    file_src.packet_buf.len()
                )));
            }

            mat.ensure_size(rows as i32, cols as i32, 3, ElementType::U8)?;
            mat.color_space = ColorSpace::Srgb;
            mat.color_range = ColorRange::Full;

            for dst_r in 0..rows {
                let src_r = if bottom_up { rows - 1 - dst_r } else { dst_r };
                let s_off = src_r * dib_stride;
                let d_off = dst_r * row_bytes;
                mat.data[d_off..d_off + row_bytes]
                    .copy_from_slice(&file_src.packet_buf[s_off..s_off + row_bytes]);
            }
            Ok(true)
        }
        VideoCodec::Mjpeg => {
            let max_out = (file_src.limits.max_width as usize)
                .saturating_mul(file_src.limits.max_height as usize)
                .saturating_mul(3);
            let frame_limits = FrameDecodeLimits {
                max_width: file_src.limits.max_width,
                max_height: file_src.limits.max_height,
                max_output_bytes: max_out.max(file_src.limits.max_packet_bytes),
            };
            let frame = Frame::from_slice(
                &file_src.packet_buf,
                width,
                height,
                0,
                PixelFormat::Mjpeg,
                0,
                pkt_pts,
            );
            frame.decode_into_mat_with_limits(mat, frame_limits)?;
            Ok(true)
        }
        VideoCodec::H264 | VideoCodec::H265 => unreachable!(),
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;
    use crate::imgproc;
    use rustcv_camera::PixelFormat;
    use rustcv_simulation::{Pattern, SimulatedCamera};

    struct SimFrameSource(SimulatedCamera);

    impl FrameSource for SimFrameSource {
        fn next_frame(&mut self) -> Result<Option<OwnedFrame>> {
            Ok(self.0.next_frame())
        }

        fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
            self.0.set_resolution(width, height);
            Ok(())
        }

        fn width(&self) -> u32 {
            self.0.width()
        }

        fn height(&self) -> u32 {
            self.0.height()
        }
    }

    #[test]
    fn videocapture_from_backend_end_to_end_with_stats_and_cancel() {
        let sim = SimulatedCamera::new(64, 48)
            .with_pixel_format(PixelFormat::Yuyv)
            .with_row_padding(16)
            .with_pattern(Pattern::SolidBgr(10, 200, 30))
            .with_max_frames(5);

        let mut cap =
            VideoCapture::from_backend(sim, "sim0", CameraConfig::new().resolution(64, 48).fps(30))
                .unwrap();
        assert!(cap.is_opened());
        assert_eq!((cap.get_width(), cap.get_height()), (64, 48));

        let cancel = cap
            .cancel_handle()
            .expect("SimulatedCamera provides CancelHandle");
        let mut mat = Mat::empty();

        assert!(cap.read(&mut mat).unwrap());
        assert_eq!((mat.cols, mat.rows, mat.channels), (64, 48, 3));
        assert_eq!(mat.color_space, ColorSpace::Srgb);
        assert_eq!(mat.color_range, ColorRange::Full);
        assert_eq!(cap.stats().unwrap().frames_delivered, 1);

        // Hot-reload resolution through unified HAL path
        cap.set_resolution(128, 96).unwrap();
        assert_eq!((cap.get_width(), cap.get_height()), (128, 96));
        assert!(cap.read(&mut mat).unwrap());
        assert_eq!((mat.cols, mat.rows), (128, 96));

        // Cancellation returns CameraError::Cancelled cleanly
        cancel.cancel();
        assert!(matches!(
            cap.read(&mut mat),
            Err(RustCvError::Camera(rustcv_camera::CameraError::Cancelled))
        ));
    }

    #[test]
    fn videocapture_end_to_end_pipeline_and_hot_reload() {
        let sim = SimulatedCamera::new(64, 48)
            .with_pixel_format(PixelFormat::Yuyv)
            .with_row_padding(16)
            .with_pattern(Pattern::SolidBgr(10, 200, 30))
            .with_max_frames(4);

        let mut cap = VideoCapture::from_source(Box::new(SimFrameSource(sim)));
        assert!(cap.is_opened());
        assert_eq!(cap.get_width(), 64);
        assert_eq!(cap.get_height(), 48);

        let mut mat = Mat::empty();

        // Frame 1: initial decode
        assert!(cap.read(&mut mat).unwrap());
        assert_eq!(mat.cols, 64);
        assert_eq!(mat.rows, 48);
        assert_eq!(mat.channels, 3);
        let first_ptr = mat.data.as_ptr();

        // Frame 2: buffer reuse (no reallocation)
        assert!(cap.read(&mut mat).unwrap());
        assert_eq!(mat.data.as_ptr(), first_ptr);

        imgproc::rectangle(
            &mut mat,
            imgproc::Rect::new(4, 4, 20, 20),
            imgproc::Scalar::new(0, 0, 255),
            2,
        );
        let rect_idx = (4 * mat.step) + (4 * 3);
        assert_eq!(&mat.data[rect_idx..rect_idx + 3], &[0, 0, 255]);

        imgproc::put_text(
            &mut mat,
            "OK",
            imgproc::Point::new(2, 20),
            0.8,
            imgproc::Scalar::new(255, 255, 255),
        );

        #[cfg(feature = "highgui")]
        {
            let u32_buf = crate::highgui::mat_to_u32_buffer(&mat).unwrap();
            assert_eq!(u32_buf.len(), 64 * 48);
        }

        #[cfg(feature = "imgcodecs")]
        {
            let tmp_path = std::env::temp_dir().join("rustcv_e2e_test.png");
            crate::imgcodecs::imwrite(&tmp_path, &mat).unwrap();
            let reloaded = crate::imgcodecs::imread(&tmp_path).unwrap();
            let _ = std::fs::remove_file(&tmp_path);
            assert_eq!(reloaded.cols, 64);
            assert_eq!(reloaded.rows, 48);
            assert_eq!(reloaded.data, mat.data);
        }

        cap.set_resolution(128, 96).unwrap();
        assert_eq!(cap.get_width(), 128);
        assert_eq!(cap.get_height(), 96);
        assert!(cap.read(&mut mat).unwrap());
        assert_eq!(mat.cols, 128);
        assert_eq!(mat.rows, 96);

        assert!(cap.read(&mut mat).unwrap());
        assert!(!cap.read(&mut mat).unwrap());
    }

    #[cfg(feature = "highgui")]
    #[test]
    fn highgui_mat_to_u32_respects_stride_padding() {
        let mat = Mat::from_raw_parts(
            vec![
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0xFF, 0xFF, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC,
                0xEE, 0xEE,
            ],
            2,
            2,
            8,
            3,
            ElementType::U8,
        )
        .unwrap();
        let packed = crate::highgui::mat_to_u32_buffer(&mat).unwrap();
        assert_eq!(packed, vec![0x00332211, 0x00665544, 0x00998877, 0x00CCBBAA]);
    }

    struct FaultyFrameSource {
        sim: SimulatedCamera,
        step_idx: usize,
    }

    impl FrameSource for FaultyFrameSource {
        fn next_frame(&mut self) -> Result<Option<OwnedFrame>> {
            let idx = self.step_idx;
            self.step_idx += 1;
            match idx {
                0 => Ok(self.sim.next_frame()),
                1 => Err(RustCvError::Io(std::io::Error::other(
                    "transient device error",
                ))),
                2 => {
                    let bad = rustcv_camera::Frame::from_slice(
                        &[0x00, 0x11, 0x22, 0x33],
                        64,
                        48,
                        0,
                        PixelFormat::Mjpeg,
                        2,
                        2000,
                    )
                    .to_owned();
                    Ok(Some(bad))
                }
                3 => Ok(self.sim.next_frame()),
                _ => Ok(None),
            }
        }

        fn width(&self) -> u32 {
            self.sim.width()
        }

        fn height(&self) -> u32 {
            self.sim.height()
        }
    }

    #[test]
    fn videocapture_read_preserves_buffer_and_consistency_on_errors_and_release() {
        let sim = SimulatedCamera::new(64, 48)
            .with_pixel_format(PixelFormat::Bgr24)
            .with_pattern(Pattern::SolidBgr(15, 120, 240))
            .with_max_frames(4);
        let mut cap = VideoCapture::from_source(Box::new(FaultyFrameSource { sim, step_idx: 0 }));

        let mut mat = Mat::empty();

        assert!(cap.read(&mut mat).unwrap());
        assert_eq!((mat.rows, mat.cols, mat.channels), (48, 64, 3));
        let orig_ptr = mat.data.as_ptr();
        let orig_cap = mat.data.capacity();
        assert!(orig_cap >= 64 * 48 * 3);

        assert!(matches!(cap.read(&mut mat), Err(RustCvError::Io(_))));
        assert_eq!(mat.data.as_ptr(), orig_ptr);
        assert_eq!(mat.data.capacity(), orig_cap);
        assert!(mat.is_empty());
        assert_eq!((mat.rows, mat.cols, mat.channels, mat.step), (0, 0, 0, 0));

        assert!(matches!(
            cap.read(&mut mat),
            Err(RustCvError::Camera(
                rustcv_camera::CameraError::DecodeError(_)
            ))
        ));
        assert_eq!(mat.data.as_ptr(), orig_ptr);
        assert_eq!(mat.data.capacity(), orig_cap);
        assert!(mat.is_empty());
        assert_eq!((mat.rows, mat.cols, mat.channels, mat.step), (0, 0, 0, 0));

        assert!(cap.read(&mut mat).unwrap());
        assert_eq!(mat.data.as_ptr(), orig_ptr);
        assert_eq!((mat.rows, mat.cols, mat.channels), (48, 64, 3));

        cap.release();
        assert!(!cap.is_opened());
        assert_eq!((cap.get_width(), cap.get_height()), (0, 0));
        assert!(!cap.read(&mut mat).unwrap());
        assert!(matches!(
            cap.set_resolution(32, 24),
            Err(RustCvError::Camera(
                rustcv_camera::CameraError::StreamNotStarted
            ))
        ));
    }

    #[test]
    fn videocapture_read_resets_chw_mat_layout_to_hwc() {
        let sim = SimulatedCamera::new(32, 24)
            .with_pixel_format(PixelFormat::Bgr24)
            .with_pattern(Pattern::SolidBgr(10, 20, 30))
            .with_max_frames(2);
        let mut cap =
            VideoCapture::from_backend(sim, "sim-chw", CameraConfig::new().resolution(32, 24))
                .unwrap();

        let mut mat =
            Mat::try_new_with_layout(16, 16, 3, ElementType::F32, TensorLayout::Chw).unwrap();
        assert_eq!(mat.layout, TensorLayout::Chw);

        assert!(cap.read(&mut mat).unwrap());
        assert_eq!(mat.layout, TensorLayout::Hwc);
        assert_eq!(mat.elem_type, ElementType::U8);
        assert_eq!((mat.rows, mat.cols, mat.channels), (24, 32, 3));
        assert_eq!(mat.at_bgr(0, 0), Some([10, 20, 30]));

        // Error path (`clear_mat_metadata`) must also reset layout back to HWC.
        mat.layout = TensorLayout::Chw;
        clear_mat_metadata(&mut mat);
        assert_eq!(mat.layout, TensorLayout::Hwc);
        assert!(mat.is_empty());
    }

    #[test]
    fn validate_cam_mat_layout_enforces_channels_stride_and_buffer_length() {
        assert_eq!(
            validate_cam_mat_layout(4, 8, 3, 24, 4 * 24).unwrap(),
            (4, 8, 3)
        );
        // Unsupported channel count (2).
        assert!(matches!(
            validate_cam_mat_layout(4, 8, 2, 16, 4 * 16),
            Err(RustCvError::UnsupportedChannels { actual: 2, .. })
        ));
        // Step smaller than packed row width.
        assert!(matches!(
            validate_cam_mat_layout(4, 8, 3, 20, 4 * 24),
            Err(RustCvError::InvalidDimensions(_))
        ));
        // Truncated data buffer.
        assert!(matches!(
            validate_cam_mat_layout(4, 8, 3, 24, 4 * 24 - 1),
            Err(RustCvError::InvalidDimensions(_))
        ));
        // Dimension exceeding i32::MAX.
        assert!(matches!(
            validate_cam_mat_layout(1, u32::MAX, 3, usize::MAX, usize::MAX),
            Err(RustCvError::InvalidDimensions(_))
        ));
    }

    #[test]
    fn decode_guard_restores_buffer_capacity_and_clears_metadata_on_panic() {
        struct PanickingBackend;
        impl CameraBackend for PanickingBackend {
            fn open(
                &mut self,
                _device: &str,
                _config: &CameraConfig,
            ) -> rustcv_camera::Result<rustcv_camera::ResolvedConfig> {
                Ok(rustcv_camera::ResolvedConfig {
                    width: 8,
                    height: 8,
                    fps: 30,
                    pixel_format: PixelFormat::Bgr24,
                    buffer_count: 1,
                })
            }
            fn start(&mut self) -> rustcv_camera::Result<()> {
                Ok(())
            }
            fn stop(&mut self) -> rustcv_camera::Result<()> {
                Ok(())
            }
            fn dequeue(&mut self) -> rustcv_camera::Result<rustcv_camera::hal::RawFrame<'_>> {
                panic!("simulated backend dequeue panic");
            }
        }

        // 1. CameraExt::read_decoded_mat panic safety.
        let mut cam = Camera::from_backend(PanickingBackend, "panic-cam", CameraConfig::new())
            .expect("open panicking mock");
        let mut dst = Mat::new(8, 8, 3);
        let initial_cap = dst.data.capacity();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = cam.read_decoded_mat(&mut dst);
        }));
        assert!(caught.is_err());
        assert!(
            dst.is_empty() && dst.data.is_empty(),
            "dst metadata must be cleared on panic"
        );
        assert!(
            dst.data.capacity() >= initial_cap,
            "dst backing capacity must be restored on panic"
        );

        // 2. VideoCapture::read panic safety.
        let mut cap =
            VideoCapture::from_backend(PanickingBackend, "panic-cap", CameraConfig::new())
                .expect("open panicking VideoCapture");
        let mut dst2 = Mat::new(8, 8, 3);
        let initial_cap2 = dst2.data.capacity();
        let caught2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = cap.read(&mut dst2);
        }));
        assert!(caught2.is_err());
        assert!(dst2.is_empty() && dst2.data.is_empty());
        assert!(dst2.data.capacity() >= initial_cap2);
    }

    #[test]
    fn y16_direct_decode_into_u16_mat_packed_strided_limits_and_exception_safety() {
        // 1. Packed 4x6 Y16 frame (little-endian 16-bit samples)
        let (w, h) = (6u32, 4u32);
        let mut packed_bytes = Vec::with_capacity((w * h * 2) as usize);
        for r in 0..h {
            for c in 0..w {
                let sample = ((r * 1000 + c * 137 + 500) % 65535) as u16;
                packed_bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
        let packed_frame = Frame::from_slice(&packed_bytes, w, h, 0, PixelFormat::Y16, 1, 1000)
            .with_colorimetry(CamColorSpace::Bt709, CamColorRange::Limited);

        let mut dst = Mat::empty();
        packed_frame.decode_into_u16_mat(&mut dst).unwrap();
        assert_eq!(dst.rows, h as i32);
        assert_eq!(dst.cols, w as i32);
        assert_eq!(dst.channels, 1);
        assert_eq!(dst.elem_type, ElementType::U16);
        assert_eq!(dst.layout, TensorLayout::Hwc);
        assert_eq!(dst.color_space, ColorSpace::Bt709);
        assert_eq!(dst.color_range, ColorRange::Limited);
        for r in 0..h {
            for c in 0..w {
                let expected = ((r * 1000 + c * 137 + 500) % 65535) as u16;
                assert_eq!(dst.at_u16(r as i32, c as i32), Some(expected));
            }
        }

        // 2. Strided OwnedFrame (stride = w*2 + 6 pad bytes filled with 0xA5)
        let stride = (w as usize) * 2 + 6;
        let mut strided_bytes = vec![0xA5u8; (h as usize) * stride];
        for r in 0..h as usize {
            for c in 0..w as usize {
                let sample = (40000 - r * 300 + c * 71) as u16;
                let off = r * stride + c * 2;
                strided_bytes[off..off + 2].copy_from_slice(&sample.to_le_bytes());
            }
        }
        let owned =
            Frame::from_slice(&strided_bytes, w, h, stride, PixelFormat::Y16, 2, 2000).to_owned();
        let ptr_before = dst.data.as_ptr();
        owned.decode_into_u16_mat(&mut dst).unwrap();
        assert_eq!(dst.data.as_ptr(), ptr_before, "buffer must be reused");
        for r in 0..h as usize {
            for c in 0..w as usize {
                let expected = (40000 - r * 300 + c * 71) as u16;
                assert_eq!(dst.at_u16(r as i32, c as i32), Some(expected));
            }
        }

        // 3. Strong exception safety on FrameDecodeLimits, non-Y16, and truncated buffer
        let snap_data = dst.data.clone();
        let snap_meta = (dst.rows, dst.cols, dst.channels, dst.elem_type);

        let tight_dims = FrameDecodeLimits {
            max_width: 4,
            max_height: 4,
            max_output_bytes: 1024,
        };
        assert!(owned
            .decode_into_u16_mat_with_limits(&mut dst, tight_dims)
            .is_err());

        let tight_bytes = FrameDecodeLimits {
            max_width: 64,
            max_height: 64,
            max_output_bytes: 16,
        };
        assert!(matches!(
            owned.decode_into_u16_mat_with_limits(&mut dst, tight_bytes),
            Err(RustCvError::MemoryLimitExceeded(_))
        ));

        let bgr_frame = Frame::from_slice(&[0u8; 6 * 4 * 3], w, h, 0, PixelFormat::Bgr24, 3, 3000);
        assert!(matches!(
            bgr_frame.decode_into_u16_mat(&mut dst),
            Err(RustCvError::UnsupportedFormat(_))
        ));

        let trunc = Frame::from_slice(&packed_bytes[..10], w, h, 0, PixelFormat::Y16, 4, 4000);
        assert!(matches!(
            trunc.decode_into_u16_mat(&mut dst),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // dst must remain completely untouched after every rejected call!
        assert_eq!(dst.data, snap_data);
        assert_eq!((dst.rows, dst.cols, dst.channels, dst.elem_type), snap_meta);
    }
}
