//! Single-pass fused AI/VLA preprocessing, zero-dependency CPU DLPack v1.0 export/import,
//! and optional zero-copy `ndarray` tensor interop demo (hardware-free).
//!
//! Run with core features or with optional `parallel,ndarray`:
//! ```bash
//! cargo run -p rustcv --example dlpack_blob_demo
//! cargo run -p rustcv --no-default-features --features parallel,ndarray --example dlpack_blob_demo
//! ```

use rustcv::core::dlpack::DLPackVersion;
use rustcv::imgproc::{blob_from_image_into, BlobConfig};
use rustcv::prelude::*;

fn main() -> Result<()> {
    println!("=== RustCV: Fused AI/VLA Blob, CPU DLPack v1.0 & ndarray Demo ===");

    // 1. Synthesize a 1280x720 BGR camera frame.
    let mut frame = Mat::try_new(720, 1280, 3)?;
    let (rows, cols) = (frame.rows, frame.cols as usize);
    for r in 0..rows {
        let row = frame.row_bytes_mut(r);
        for c in 0..cols {
            row[c * 3] = 40; // B
            row[c * 3 + 1] = 128; // G
            row[c * 3 + 2] = 220; // R
        }
    }

    // 2. Single-pass fused YOLOv8 preprocessing: Letterbox(640x640, pad=114) + BGR->RGB + /255 + CHW F32.
    let mut tensor = Mat::empty();
    let yolo_cfg = BlobConfig::yolov8(640, 640);
    let lb_info = blob_from_image_into(&frame, &mut tensor, &yolo_cfg)?
        .expect("YOLOv8 preset uses Letterbox");
    assert_eq!(tensor.layout, TensorLayout::Chw);
    assert_eq!(tensor.elem_type, ElementType::F32);

    // Map a model-space detection box back to original 1280x720 coordinates.
    let model_box = Rect::new(160, 200, 320, 240);
    let src_box = lb_info.map_rect_to_src(model_box);
    println!(
        "[1/4 YOLOv8]   tensor=[1, {}, {}, {}] {:?}, pad=({}, {}), mapped box={:?}",
        tensor.channels,
        tensor.rows,
        tensor.cols,
        tensor.elem_type,
        lb_info.pad_x,
        lb_info.pad_y,
        src_box
    );

    // 3. Zero-allocation stack-borrowed DLPack view + optional zero-copy `ndarray` 4D view.
    {
        let dl_view = tensor.as_dlpack_view(true)?;
        assert_eq!(dl_view.shape(), &[1, 3, 640, 640]);
        let dl_t = dl_view.as_dl_tensor();
        assert_eq!(dl_t.ndim, 4);
        assert_eq!(dl_t.data as *const u8, tensor.data.as_ptr());
        println!(
            "[2/4 Borrow]   zero-alloc DlPackView shape={:?}, strides={:?}",
            dl_view.shape(),
            dl_view.strides()
        );
    }

    #[cfg(feature = "ndarray")]
    {
        let arr4 = tensor.as_array_view4::<f32>()?;
        assert_eq!(arr4.dim(), (1, 3, 640, 640));
        // Active center pixel: RGB = (220, 128, 40) / 255.0
        assert!((arr4[[0, 0, 320, 320]] - 220.0 / 255.0).abs() < 1e-6);
        assert!((arr4[[0, 2, 320, 320]] - 40.0 / 255.0).abs() < 1e-6);
        println!(
            "[2b ndarray]   zero-copy ArrayView4 dim={:?}, center RGB=({:.3}, {:.3}, {:.3})",
            arr4.dim(),
            arr4[[0, 0, 320, 320]],
            arr4[[0, 1, 320, 320]],
            arr4[[0, 2, 320, 320]]
        );
    }

    // 4. Owned DLPack v1.0 export (`DLManagedTensorVersioned`) and F16 CLIP/VLA preset round-trip.
    let mut vla_f16 = Mat::empty();
    let clip_cfg = BlobConfig::vla_clip(224, 224).with_elem_type(ElementType::F16);
    assert!(blob_from_image_into(&frame, &mut vla_f16, &clip_cfg)?.is_none());

    let ver = vla_f16.clone().into_dlpack_versioned(true)?;
    assert_eq!(ver.version(), DLPackVersion::V1_0);
    assert_eq!(ver.shape(), &[1, 3, 224, 224]);
    assert_eq!(ver.elem_type()?, ElementType::F16);
    println!(
        "[3/4 DLPack]   versioned v{}.{} shape={:?} dtype={:?}",
        ver.version().major,
        ver.version().minor,
        ver.shape(),
        ver.elem_type()?
    );

    let roundtrip = ver.to_mat(TensorLayout::Chw)?;
    assert_eq!(roundtrip.data, vla_f16.data);
    println!(
        "[4/4 Import]   round-trip CHW F16 Mat verified bit-exact ({} bytes)",
        roundtrip.data.len()
    );

    println!("All fused blob, CPU DLPack v1.0, and ndarray checks passed!");
    Ok(())
}
