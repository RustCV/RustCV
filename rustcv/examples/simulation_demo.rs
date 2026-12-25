//! Hardware-free end-to-end demo using `rustcv-simulation`.
//!
//! Exercises the full pipeline without camera hardware: simulated frame source ->
//! `VideoCapture` decoding -> `imgproc` drawing -> `imgcodecs` save & reload.
//! Output PNG is saved under `target/example_outputs/simulation_demo/`.
//!
//! Run with:
//! ```bash
//! cargo run --example simulation_demo -p rustcv
//! ```

use std::fs;
use std::path::{Path, PathBuf};

use rustcv::{imgcodecs, imgproc, prelude::*, videoio::FrameSource, OwnedFrame, PixelFormat};
use rustcv_simulation::{Pattern, SimulatedCamera};

fn example_output_dir(demo_name: &str) -> PathBuf {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../target"));
    target_dir.join("example_outputs").join(demo_name)
}

struct SimSource(SimulatedCamera);

impl FrameSource for SimSource {
    fn next_frame(&mut self) -> rustcv::Result<Option<OwnedFrame>> {
        Ok(self.0.next_frame())
    }

    fn set_resolution(&mut self, width: u32, height: u32) -> rustcv::Result<()> {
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

fn main() -> Result<()> {
    println!("=== RustCV: Hardware-Free Simulation Demo ===");

    // 1. Create a simulated camera: YUYV format + 16-byte row alignment padding + color bars.
    let sim = SimulatedCamera::new(320, 240)
        .with_pixel_format(PixelFormat::Yuyv)
        .with_row_padding(16)
        .with_pattern(Pattern::ColorBars)
        .with_max_frames(5);

    let mut cap = VideoCapture::from_source(Box::new(SimSource(sim)));
    let mut frame = Mat::empty();

    // 2. Read the first 2 frames and verify Mat buffer reuse (zero extra heap allocations).
    assert!(cap.read(&mut frame)?);
    let buf_ptr = frame.data.as_ptr();
    println!(
        "Frame 1: {}x{} (step={}, bytes={})",
        frame.cols,
        frame.rows,
        frame.step,
        frame.data.len()
    );

    assert!(cap.read(&mut frame)?);
    assert_eq!(frame.data.as_ptr(), buf_ptr, "Mat buffer should be reused");
    println!("Frame 2: buffer reused cleanly (zero reallocation)");

    // 3. Dynamically hot-reload resolution to 640x480.
    cap.set_resolution(640, 480)?;
    assert!(cap.read(&mut frame)?);
    println!("Frame 3 (after hot-reload): {}x{}", frame.cols, frame.rows);

    // 4. Draw a green tracking rectangle and HUD text on the frame.
    imgproc::rectangle(
        &mut frame,
        imgproc::Rect::new(160, 100, 320, 280),
        imgproc::Scalar::new(0, 255, 0),
        3,
    );
    imgproc::put_text(
        &mut frame,
        "RustCV Simulation 640x480",
        imgproc::Point::new(20, 40),
        1.2,
        imgproc::Scalar::new(0, 0, 255),
    );

    // 5. Save to PNG under target/example_outputs/simulation_demo/ and reload to verify.
    let out_dir = example_output_dir("simulation_demo");
    fs::create_dir_all(&out_dir)?;
    let out_path = out_dir.join("simulated_frame.png");
    imgcodecs::imwrite(&out_path, &frame)?;
    let reloaded = imgcodecs::imread(&out_path)?;
    assert_eq!((reloaded.cols, reloaded.rows), (640, 480));
    assert_eq!(reloaded.data, frame.data);

    println!("Saved and verified output image: {}", out_path.display());
    println!("All simulation pipeline checks passed!");
    Ok(())
}
