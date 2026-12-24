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

/// OpenCV-style synchronous video capture device.
pub struct VideoCapture {
    source: CaptureSource,
    width: i32,
    height: i32,
    is_opened: bool,
}

impl VideoCapture {
    /// Open a hardware camera by device index (`0` = first camera) using safe defaults
    /// (`640x480 @ 30fps`).
    pub fn new(index: u32) -> Result<Self> {
        let camera = Camera::open(index)?;
        let width = camera.width() as i32;
        let height = camera.height() as i32;
        Ok(Self {
            source: CaptureSource::Hardware(camera),
            width,
            height,
            is_opened: true,
        })
    }

    /// Open a hardware camera with an explicit [`CameraConfig`] (e.g., custom resolution,
    /// fixed FPS, or [`CameraConfig::max_fps`]).
    pub fn with_config(index: u32, config: CameraConfig) -> Result<Self> {
        let camera = Camera::open_with(index, config)?;
        let width = camera.width() as i32;
        let height = camera.height() as i32;
        Ok(Self {
            source: CaptureSource::Hardware(camera),
            width,
            height,
            is_opened: true,
        })
    }

    /// Create a `VideoCapture` backed by a custom [`FrameSource`] (e.g. `rustcv-simulation`).
    pub fn from_source(source: Box<dyn FrameSource>) -> Self {
        let width = source.width() as i32;
        let height = source.height() as i32;
        Self {
            source: CaptureSource::Custom(source),
            width,
            height,
            is_opened: true,
        }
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
    /// decode error so the caller never loses their pre-allocated capacity.
    pub fn read(&mut self, mat: &mut Mat) -> Result<bool> {
        if !self.is_opened {
            return Ok(false);
        }

        // Move `mat.data` into a temporary `rustcv_camera::Mat` so decoding writes
        // directly into the caller's allocation, then move the buffer back.
        let mut cam_mat = rustcv_camera::Mat::from_buf(std::mem::take(&mut mat.data));

        let read_res: Result<bool> = match &mut self.source {
            CaptureSource::Hardware(cam) => cam.read_decoded(&mut cam_mat).map_err(Into::into),
            CaptureSource::Custom(src) => match src.next_frame()? {
                Some(owned) => {
                    owned.as_frame().decode_into(&mut cam_mat)?;
                    Ok(true)
                }
                None => Ok(false),
            },
        };

        // Always restore the backing buffer even if decoding failed.
        let rows = cam_mat.rows() as i32;
        let cols = cam_mat.cols() as i32;
        let channels = cam_mat.channels() as u8;
        let step = cam_mat.step();
        mat.data = cam_mat.into_vec();

        let has_frame = read_res?;
        if has_frame {
            mat.rows = rows;
            mat.cols = cols;
            mat.channels = channels;
            mat.step = step;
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
        if !self.is_opened {
            return Err(RustCvError::Camera(
                rustcv_camera::CameraError::StreamNotStarted,
            ));
        }

        match &mut self.source {
            CaptureSource::Hardware(cam) => {
                cam.set_resolution(width, height)?;
                self.width = cam.width() as i32;
                self.height = cam.height() as i32;
            }
            CaptureSource::Custom(src) => {
                src.set_resolution(width, height)?;
                self.width = src.width() as i32;
                self.height = src.height() as i32;
            }
        }
        Ok(())
    }

    /// Returns `true` if the underlying capture source is currently open.
    pub fn is_opened(&self) -> bool {
        self.is_opened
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
}
