//! Real Linux V4L2 integration test against the kernel `vivid` virtual camera driver.
//!
//! Run locally after loading the kernel module:
//! ```bash
//! sudo modprobe vivid n_devs=1 node_types=0x1
//! RUSTCV_REQUIRE_VIVID=1 cargo test -p rustcv-camera --test vivid_v4l2 -- --nocapture
//! ```
//!
//! If no `vivid` device is present on the host, the test skips cleanly unless
//! `RUSTCV_REQUIRE_VIVID=1` is set in the environment.

#![cfg(target_os = "linux")]

use std::time::Duration;

use rustcv_camera::{Camera, CameraConfig, CameraError, Mat};

#[test]
fn vivid_real_v4l2_capture_controls_cancel_and_rollback() {
    let require_vivid = std::env::var("RUSTCV_REQUIRE_VIVID").is_ok_and(|v| v == "1");
    let devices = Camera::list_devices().expect("list_devices should succeed on Linux");

    let Some(vivid_dev) = devices
        .iter()
        .find(|d| d.name.to_ascii_lowercase().contains("vivid"))
    else {
        if require_vivid {
            panic!("RUSTCV_REQUIRE_VIVID=1 set, but no V4L2 vivid device was found in {devices:?}");
        }
        eprintln!("Skipping vivid_v4l2 test: no kernel vivid device loaded.");
        return;
    };

    assert!(!vivid_dev.id.is_empty());
    assert!(
        !vivid_dev.supported_modes.is_empty(),
        "vivid should advertise capture modes"
    );

    let cfg = CameraConfig::new()
        .resolution(640, 480)
        .fps(30)
        .timeout(Duration::from_secs(3));
    let mut cam = Camera::open_by_id(&vivid_dev.id, cfg).expect("open vivid by id");

    let mut mat = Mat::new();
    for _ in 0..3 {
        let frame = cam.next_frame().expect("dequeue frame from vivid");
        assert!(frame.width() > 0 && frame.height() > 0);
        assert!(frame.host_arrival_timestamp_us() > 0);
        frame.decode_into(&mut mat).expect("decode vivid frame");
        assert!(!mat.is_empty());
    }

    assert_eq!(cam.stats().frames_delivered, 3);
    assert_eq!(cam.stats().decode_errors, 0);

    // Exercise dynamic resolution hot-reload on the live vivid stream.
    cam.set_resolution(320, 240)
        .expect("hot-reload vivid resolution to 320x240");
    let reloaded_frame = cam
        .next_frame()
        .expect("dequeue frame after vivid hot-reload");
    assert!(reloaded_frame.width() > 0 && reloaded_frame.height() > 0);
    reloaded_frame
        .decode_into(&mut mat)
        .expect("decode vivid frame after hot-reload");

    // Probe controls without failing if vivid disables specific CIDs.
    if let Some(ctrl) = cam.controls() {
        let _ = ctrl.auto_exposure();
        let _ = ctrl.gain();
    }

    // Verify CancelHandle unblocks next_frame cleanly.
    let cancel = cam
        .cancel_handle()
        .expect("V4l2Backend provides CancelHandle");
    cancel.cancel();
    let err = cam.next_frame().unwrap_err();
    assert!(
        matches!(err, CameraError::Cancelled),
        "expected Cancelled, got {err:?}"
    );

    // The early cancellation check can leave a wakeup pending in the eventfd.
    cancel.reset();
    assert!(cam.read_decoded(&mut mat).expect("resume after reset"));
    assert!(!mat.is_empty());
}
