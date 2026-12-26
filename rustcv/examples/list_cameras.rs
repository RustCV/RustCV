//! Enumerate all capture-capable cameras, USB bus topology, and native modes.
//!
//! Hardware-free safe: prints a clean message and exits with status 0 if no camera is attached.
//!
//! Run with:
//! ```bash
//! cargo run --example list_cameras -p rustcv
//! ```

use rustcv::prelude::*;
use rustcv::VideoCapture;

fn main() -> Result<()> {
    println!("=== RustCV: Camera Discovery & Permissions ===");
    println!("Permission status: {:?}", VideoCapture::permission_status());

    let devices = VideoCapture::list_devices()?;
    if devices.is_empty() {
        println!("No capture-capable cameras detected.");
        return Ok(());
    }

    println!("Found {} capture device(s):\n", devices.len());
    for dev in &devices {
        println!("[{}] {}", dev.index, dev.name);
        println!("    ID:       {}", dev.id);
        if let Some(ref bus) = dev.bus_info {
            println!("    Bus Info: {bus}");
        }
        println!("    Modes:    {} advertised", dev.supported_modes.len());
        for mode in dev.supported_modes.iter().take(12) {
            println!(
                "      - {:>4}x{:<4} {:>4} ({}..={} fps)",
                mode.width, mode.height, mode.pixel_format, mode.min_fps, mode.max_fps
            );
        }
        if dev.supported_modes.len() > 12 {
            println!("      ... ({} more)", dev.supported_modes.len() - 12);
        }
        println!();
    }

    Ok(())
}
