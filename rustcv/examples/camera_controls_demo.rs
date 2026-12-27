//! Synchronous hardware camera controls (`CameraControls`) & `open_by_id` demo.
//!
//! Queries and exercises exposure, gain, focus, and white balance controls on the first
//! discovered physical camera, handling [`CameraError::ControlNotSupported`] gracefully.
//! Hardware-free safe: exits cleanly with status 0 if no physical camera is attached.
//!
//! Run with:
//! ```bash
//! cargo run --example camera_controls_demo -p rustcv
//! ```

use std::time::Duration;

use rustcv::prelude::*;
use rustcv::{Camera, CameraConfig, CameraError, PermissionStatus};

fn report_control<T: std::fmt::Debug>(name: &str, res: rustcv_camera::Result<T>) {
    match res {
        Ok(val) => println!("  {name:<20}: Ok({val:?})"),
        Err(CameraError::ControlNotSupported(reason)) => {
            println!("  {name:<20}: Unsupported ({reason})");
        }
        Err(err) => println!("  {name:<20}: Error ({err})"),
    }
}

fn main() -> Result<()> {
    println!("=== RustCV: Synchronous CameraControls Demo ===");

    let perm = Camera::permission_status();
    println!("Permission status: {perm:?}");
    if perm == PermissionStatus::Denied {
        println!("Camera permission denied; grant OS camera access to probe hardware controls.");
        return Ok(());
    }

    let devices = Camera::list_devices()?;
    let Some(first) = devices.first() else {
        println!("No physical cameras detected; skipping live control probe.");
        return Ok(());
    };

    println!("Opening [{}] {} (id={})", first.index, first.name, first.id);
    let cfg = CameraConfig::new()
        .resolution(640, 480)
        .fps(30)
        .timeout(Duration::from_secs(2));
    let mut cam = Camera::open_by_id(&first.id, cfg)?;

    let Some(ctrl) = cam.controls() else {
        println!("Backend does not expose CameraControls.");
        return Ok(());
    };

    println!("\n1. Reading current control values:");
    let orig_ae = ctrl.auto_exposure().ok();
    report_control("auto_exposure()", ctrl.auto_exposure());
    report_control("exposure_us()", ctrl.exposure_us());
    report_control("gain()", ctrl.gain());

    println!("\n2. Probing manual/auto control setters (non-destructive):");
    report_control("set_auto_exposure(true)", ctrl.set_auto_exposure(true));
    report_control("set_auto_focus(true)", ctrl.set_auto_focus(true));
    report_control(
        "set_auto_white_balance(true)",
        ctrl.set_auto_white_balance(true),
    );

    if let Some(was_ae) = orig_ae {
        let _ = ctrl.set_auto_exposure(was_ae);
    }

    println!("\nCameraControls probe completed cleanly.");
    Ok(())
}
