//! OpenCV-compatible synchronous video capture backed by `rustcv-camera` and its pluggable
//! [`CameraBackend`] HAL.
//!
//! Unlike async-channel wrappers, [`VideoCapture`] runs directly on the caller's thread
//! with zero hidden background threads and reuses the caller's [`Mat`] allocation across
//! frames after the first decode.

use crate::core::mat::{ColorRange, ColorSpace, ElementType, Mat, TensorLayout};
use crate::error::{Result, RustCvError};
use rustcv_camera::{
    Camera, CameraBackend, CameraConfig, CameraControls, CancelHandle, ColorRange as CamColorRange,
    ColorSpace as CamColorSpace, DeviceInfo, OwnedFrame, PermissionStatus, StreamStats,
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

#[allow(deprecated)]
enum CaptureSource {
    Hardware(Camera),
    Backend(Camera<Box<dyn CameraBackend>>),
    LegacyCustom(Box<dyn FrameSource>),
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

/// Safely convert a `u32` pixel dimension to OpenCV's signed `i32` representation.
fn dim_to_i32(value: u32, label: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        RustCvError::InvalidDimensions(format!("capture {label} ({value}) exceeds i32::MAX"))
    })
}

/// Reset a matrix's geometric metadata to empty while keeping its backing `Vec<u8>` capacity intact.
fn clear_mat_metadata(mat: &mut Mat) {
    mat.rows = 0;
    mat.cols = 0;
    mat.channels = 0;
    mat.step = 0;
    mat.layout = TensorLayout::Hwc;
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

    /// Close and release the underlying capture source immediately.
    pub fn release(&mut self) {
        self.source = None;
        self.width = 0;
        self.height = 0;
    }

    /// Read and decode the next frame into `mat` (packed BGR24), reusing `mat.data` without
    /// extra copies or per-frame heap allocations.
    pub fn read(&mut self, mat: &mut Mat) -> Result<bool> {
        let Some(source) = self.source.as_mut() else {
            return Ok(false);
        };

        let mut cam_mat = rustcv_camera::Mat::from_buf(std::mem::take(&mut mat.data));

        let read_res: Result<bool> = match source {
            CaptureSource::Hardware(cam) => cam.read_decoded(&mut cam_mat).map_err(Into::into),
            CaptureSource::Backend(cam) => cam.read_decoded(&mut cam_mat).map_err(Into::into),
            #[allow(deprecated)]
            CaptureSource::LegacyCustom(src) => match src.next_frame() {
                Ok(Some(owned)) => match owned.as_frame().decode_into(&mut cam_mat) {
                    Ok(()) => Ok(true),
                    Err(e) => Err(e.into()),
                },
                Ok(None) => Ok(false),
                Err(e) => Err(e),
            },
        };

        // Unconditionally restore backing buffer before propagating any error.
        let cam_rows = cam_mat.rows();
        let cam_cols = cam_mat.cols();
        let cam_channels = cam_mat.channels();
        let cam_step = cam_mat.step();
        let cam_cs = cam_mat.color_space();
        let cam_cr = cam_mat.color_range();
        mat.data = cam_mat.into_vec();

        let has_frame = match read_res {
            Ok(has_frame) => has_frame,
            Err(err) => {
                clear_mat_metadata(mat);
                return Err(err);
            }
        };

        if has_frame {
            let rows = match dim_to_i32(cam_rows, "height") {
                Ok(v) => v,
                Err(err) => {
                    clear_mat_metadata(mat);
                    return Err(err);
                }
            };
            let cols = match dim_to_i32(cam_cols, "width") {
                Ok(v) => v,
                Err(err) => {
                    clear_mat_metadata(mat);
                    return Err(err);
                }
            };
            let channels = match u8::try_from(cam_channels) {
                Ok(v) => v,
                Err(_) => {
                    clear_mat_metadata(mat);
                    return Err(RustCvError::InvalidDimensions(format!(
                        "capture channel count ({cam_channels}) exceeds u8::MAX"
                    )));
                }
            };

            mat.rows = rows;
            mat.cols = cols;
            mat.channels = channels;
            mat.step = cam_step;
            mat.elem_type = ElementType::U8;
            mat.layout = TensorLayout::Hwc;
            mat.color_space = map_color_space(cam_cs);
            mat.color_range = map_color_range(cam_cr);
            self.width = cols;
            self.height = rows;
        }
        Ok(has_frame)
    }

    /// Dynamically change the capture resolution (hot-reloading) with rollback on failure.
    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<()> {
        let Some(source) = self.source.as_mut() else {
            return Err(RustCvError::Camera(
                rustcv_camera::CameraError::StreamNotStarted,
            ));
        };

        match source {
            CaptureSource::Hardware(cam) => {
                cam.set_resolution(width, height)?;
                self.width = dim_to_i32(cam.width(), "width")?;
                self.height = dim_to_i32(cam.height(), "height")?;
            }
            CaptureSource::Backend(cam) => {
                cam.set_resolution(width, height)?;
                self.width = dim_to_i32(cam.width(), "width")?;
                self.height = dim_to_i32(cam.height(), "height")?;
            }
            #[allow(deprecated)]
            CaptureSource::LegacyCustom(src) => {
                src.set_resolution(width, height)?;
                self.width = dim_to_i32(src.width(), "width")?;
                self.height = dim_to_i32(src.height(), "height")?;
            }
        }
        Ok(())
    }

    /// Return a cloneable [`CancelHandle`] to unblock [`Self::read`] from another thread,
    /// if supported by the underlying backend.
    pub fn cancel_handle(&self) -> Option<CancelHandle> {
        match self.source.as_ref()? {
            CaptureSource::Hardware(cam) => cam.cancel_handle(),
            CaptureSource::Backend(cam) => cam.cancel_handle(),
            CaptureSource::LegacyCustom(_) => None,
        }
    }

    /// Access synchronous hardware camera controls if supported by the underlying backend.
    pub fn controls(&mut self) -> Option<&mut dyn CameraControls> {
        match self.source.as_mut()? {
            CaptureSource::Hardware(cam) => cam.controls(),
            CaptureSource::Backend(cam) => cam.controls(),
            CaptureSource::LegacyCustom(_) => None,
        }
    }

    /// Return cumulative stream health statistics for the underlying camera backend.
    pub fn stats(&self) -> Option<StreamStats> {
        match self.source.as_ref()? {
            CaptureSource::Hardware(cam) => Some(cam.stats()),
            CaptureSource::Backend(cam) => Some(cam.stats()),
            CaptureSource::LegacyCustom(_) => None,
        }
    }

    /// Returns `true` if the underlying capture source is currently open.
    pub fn is_opened(&self) -> bool {
        self.source.is_some()
    }

    /// Return the negotiated capture width in pixels.
    pub fn get_width(&self) -> i32 {
        self.width
    }

    /// Return the negotiated capture height in pixels.
    pub fn get_height(&self) -> i32 {
        self.height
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
}
