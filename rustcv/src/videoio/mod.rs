//! OpenCV-compatible synchronous video capture backed by `rustcv-camera`.
//!
//! Unlike async-channel wrappers, [`VideoCapture`] runs directly on the caller's thread
//! with zero hidden background threads and reuses the caller's [`Mat`] allocation across
//! frames after the first decode.

use crate::core::mat::{ColorRange, ColorSpace, ElementType, Mat};
use crate::error::{Result, RustCvError};
use rustcv_camera::{Camera, CameraConfig, OwnedFrame};

/// Pluggable frame producer trait used by `rustcv-simulation` and custom capture pipelines.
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

enum CaptureSource {
    Hardware(Camera),
    Custom(Box<dyn FrameSource>),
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
}

/// OpenCV-style synchronous video capture device.
pub struct VideoCapture {
    source: Option<CaptureSource>,
    width: i32,
    height: i32,
}

impl VideoCapture {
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
    /// fixed FPS, or [`CameraConfig::max_fps`]).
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

    /// Create a `VideoCapture` backed by a custom [`FrameSource`] (e.g. `rustcv-simulation`).
    pub fn from_source(source: Box<dyn FrameSource>) -> Self {
        let width = i32::try_from(source.width()).unwrap_or(i32::MAX);
        let height = i32::try_from(source.height()).unwrap_or(i32::MAX);
        Self {
            source: Some(CaptureSource::Custom(source)),
            width,
            height,
        }
    }

    /// Close and release the underlying capture source immediately.
    ///
    /// Matches OpenCV's `VideoCapture::release()`. Calling `release` drops any owned hardware
    /// camera handle, marks [`Self::is_opened`] as `false`, and resets negotiated dimensions to
    /// `0`. Subsequent [`Self::read`] calls return `Ok(false)` and [`Self::set_resolution`]
    /// returns [`rustcv_camera::CameraError::StreamNotStarted`].
    pub fn release(&mut self) {
        self.source = None;
        self.width = 0;
        self.height = 0;
    }

    /// Read and decode the next frame into `mat` (packed BGR24), reusing `mat.data` without
    /// extra copies or per-frame heap allocations.
    ///
    /// ## Buffer-Reuse Principle
    ///
    /// Because `rustcv::Mat` and `rustcv_camera::Mat` are distinct structs across crate
    /// boundaries, we temporarily transfer ownership of `mat.data` via `std::mem::take` into
    /// a `rustcv_camera::Mat` wrapper (`Mat::from_buf`), decode straight into that buffer,
    /// and unconditionally move the `Vec<u8>` back via `into_vec()` before propagating any
    /// capture or decode error so the caller never loses their pre-allocated capacity or
    /// observes stale dimensions disagreeing with `mat.data`.
    pub fn read(&mut self, mat: &mut Mat) -> Result<bool> {
        let Some(source) = self.source.as_mut() else {
            return Ok(false);
        };

        // Move `mat.data` into a temporary `rustcv_camera::Mat` so decoding writes directly
        // into the caller's allocation, without ever returning early before restoring it.
        let mut cam_mat = rustcv_camera::Mat::from_buf(std::mem::take(&mut mat.data));

        let read_res: Result<bool> = match source {
            CaptureSource::Hardware(cam) => cam.read_decoded(&mut cam_mat).map_err(Into::into),
            CaptureSource::Custom(src) => match src.next_frame() {
                Ok(Some(owned)) => match owned.as_frame().decode_into(&mut cam_mat) {
                    Ok(()) => Ok(true),
                    Err(e) => Err(e.into()),
                },
                Ok(None) => Ok(false),
                Err(e) => Err(e),
            },
        };

        // Always restore the backing buffer before propagating any error.
        let cam_rows = cam_mat.rows();
        let cam_cols = cam_mat.cols();
        let cam_channels = cam_mat.channels();
        let cam_step = cam_mat.step();
        mat.data = cam_mat.into_vec();

        let has_frame = match read_res {
            Ok(has_frame) => has_frame,
            Err(err) => {
                // Synchronize metadata with `cam_mat` if it was resized during decoding, or
                // clear dimensions to zero if uninitialized, so `mat` is always self-consistent.
                if cam_rows > 0 && cam_cols > 0 {
                    if let (Ok(r), Ok(c), Ok(ch)) = (
                        i32::try_from(cam_rows),
                        i32::try_from(cam_cols),
                        u8::try_from(cam_channels),
                    ) {
                        mat.rows = r;
                        mat.cols = c;
                        mat.channels = ch;
                        mat.step = cam_step;
                        mat.elem_type = ElementType::U8;
                    } else {
                        clear_mat_metadata(mat);
                    }
                } else {
                    clear_mat_metadata(mat);
                }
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
            mat.color_space = ColorSpace::Srgb;
            mat.color_range = ColorRange::Full;
            self.width = cols;
            self.height = rows;
        }
        Ok(has_frame)
    }

    /// Dynamically change the capture resolution (hot-reloading) while preserving the
    /// existing FPS, format, and buffer-count policy.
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
            CaptureSource::Custom(src) => {
                src.set_resolution(width, height)?;
                self.width = dim_to_i32(src.width(), "width")?;
                self.height = dim_to_i32(src.height(), "height")?;
            }
        }
        Ok(())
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

        // Drawing (imgproc)
        imgproc::rectangle(
            &mut mat,
            imgproc::Rect::new(4, 4, 20, 20),
            imgproc::Scalar::new(0, 0, 255),
            2,
        );
        // Top-left border pixel of rectangle should be pure red (BGR: 0, 0, 255)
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

        // Hot-reload resolution
        cap.set_resolution(128, 96).unwrap();
        assert_eq!(cap.get_width(), 128);
        assert_eq!(cap.get_height(), 96);
        assert!(cap.read(&mut mat).unwrap());
        assert_eq!(mat.cols, 128);
        assert_eq!(mat.rows, 96);

        // Consume last frame, then expect EOF (false)
        assert!(cap.read(&mut mat).unwrap());
        assert!(!cap.read(&mut mat).unwrap());
    }

    #[cfg(feature = "highgui")]
    #[test]
    fn highgui_mat_to_u32_respects_stride_padding() {
        // 2x2 BGR24 with 2 bytes of row padding (step = 8 instead of 6)
        let mat = Mat::from_raw_parts(
            vec![
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0xFF, 0xFF, // row 0 + pad
                0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xEE, 0xEE, // row 1 + pad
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
                // Step 0: valid frame
                0 => Ok(self.sim.next_frame()),
                // Step 1: source I/O failure before decode
                1 => Err(RustCvError::Io(std::io::Error::other(
                    "transient device error",
                ))),
                // Step 2: corrupt MJPEG frame that fails inside `decode_into`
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
                // Step 3: valid recovery frame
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

        // Frame 0: valid decode establishes buffer allocation.
        assert!(cap.read(&mut mat).unwrap());
        assert_eq!((mat.rows, mat.cols, mat.channels), (48, 64, 3));
        let orig_ptr = mat.data.as_ptr();
        let orig_cap = mat.data.capacity();
        assert!(orig_cap >= 64 * 48 * 3);

        // Frame 1: `next_frame()` fails -> buffer capacity preserved, metadata reset to empty.
        assert!(matches!(cap.read(&mut mat), Err(RustCvError::Io(_))));
        assert_eq!(mat.data.as_ptr(), orig_ptr);
        assert_eq!(mat.data.capacity(), orig_cap);
        assert!(mat.is_empty());
        assert_eq!((mat.rows, mat.cols, mat.channels, mat.step), (0, 0, 0, 0));

        // Frame 2: `decode_into()` fails -> buffer capacity still preserved, metadata consistent.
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

        // Frame 3: subsequent valid read reuses the exact same heap allocation with zero realloc.
        assert!(cap.read(&mut mat).unwrap());
        assert_eq!(mat.data.as_ptr(), orig_ptr);
        assert_eq!((mat.rows, mat.cols, mat.channels), (48, 64, 3));

        // Explicit release closes capture cleanly and transitions to `StreamNotStarted`.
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
}
