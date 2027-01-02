# Migrating from OpenCV (`cv::` / `cv2`) to RustCV

This cheat sheet maps common C++ (`cv::`) and Python (`cv2`) OpenCV workflows to their idiomatic, pure-Rust, zero-copy RustCV equivalents.

---

## 1. Core Data Model (`Mat`, ROI, Memory Alignment & Pooling)

| OpenCV (C++ / Python) | RustCV Equivalent | Notes |
| :--- | :--- | :--- |
| `cv::Mat(h, w, CV_8UC3)` | `Mat::try_new(h, w, 3)?` | Fallible, overflow-checked (`RustCvError`), zero-initialized `U8` HWC. |
| `CV_16UC1` / `CV_16SC1` / `CV_16FC1` / `CV_32FC3` | `ElementType::{U16, I16, F16, F32}` via `Mat::try_new_with_type(h, w, c, ty)?` | Zero-dependency IEEE-754 `F16` included. |
| `cv::Mat` CHW tensor (`blobFromImage` output) | `Mat::try_new_chw(h, w, c, ElementType::F32)?` | Explicit `TensorLayout::{Hwc, Chw}` metadata on `Mat`. |
| 64-byte SIMD / DMA aligned rows | `Mat::try_new_aligned(h, w, c, ty, layout, SIMD_ALIGN)?` | Rounds `step` up to power-of-two alignment (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`). |
| `mat(cv::Rect(x, y, w, h))` (zero-copy ROI) | `mat.roi(Rect::new(x, y, w, h))?` / `mat.roi_mut(...)?` | Lifetime-checked `MatView` / `MatViewMut`, bounds-checked, zero-copy. |
| `mat.clone()` (strip stride padding) | `mat.clone_packed()` | Copies active bytes into a tightly packed `Mat`. |
| Reusing frame buffers (`dst.create(...)`) | `dst.ensure_size(...)` + `*_into` operators + `ScratchBuf` | Verified **0 steady-state heap allocations** (`tests/zero_alloc.rs`). |
| Custom frame buffer pool | `MatPool::new(cap)` -> `pool.acquire(...)` | Best-fit RAII `PooledMat` auto-recycles back on drop. |
| `cv::TickMeter` | `TickMeter::new()` (`start`, `stop`, `reset`, `get_fps`, `get_counter`) | Monotonic `Instant` timer (`rustcv::prelude::TickMeter`). |

---

## 2. Camera Capture (`VideoCapture` & Zero-Copy `Camera` HAL)

| OpenCV (C++ / Python) | RustCV Equivalent | Notes |
| :--- | :--- | :--- |
| `cv::VideoCapture cap(0);` | `VideoCapture::new(0)?` | Native Linux V4L2, macOS AVFoundation, Windows MSMF (zero C++/FFmpeg deps). |
| `cap.set(CAP_PROP_FRAME_WIDTH / HEIGHT / FPS)` | `CameraConfig::new().resolution(1280, 720).fps(30)` + `VideoCapture::with_config(0, cfg)?` | Unified lexicographic format negotiation across all 3 OS backends. |
| Enumerate cameras by stable ID | `VideoCapture::list_devices()?` -> `VideoCapture::open_by_id(&dev.id, cfg)?` | Stable OS IDs (`/dev/videoN`, AVFoundation `uniqueID`, MSMF symbolic link). |
| Check OS camera permissions | `VideoCapture::permission_status()` / `request_permission()` | Pre-flight permission detection without opaque open failures. |
| `cap.read(frame)` | `cap.read(&mut frame)?` | Reuses `frame`'s buffer; returns `Ok(true)` on frame, `Ok(false)` on EOS. |
| Hot-reload resolution | `cap.set_resolution(1920, 1080)?` | Atomic rollback to previous working mode if hardware rejects the switch. |
| Hardware exposure / gain / focus / WB | `cap.controls()` (`CameraControls` trait) | Synchronous V4L2 / AVFoundation / MSMF controls. |
| Zero-copy raw YUYV/NV12/MJPEG buffer | `Camera::open(0)?` -> `cam.next_frame()?` | Direct zero-copy `Frame<'_>` with dual sensor/host timestamps & `CancelHandle`. |
| 16-bit thermal / depth `Y16` frame | `frame.decode_into_u16_mat_with_limits(&mut u16_mat, limits)?` | Direct `PixelFormat::Y16` decode into `ElementType::U16` single-channel `Mat` (or `decode_into_u16_mat(&mut u16_mat)?`). |
| `cv::VideoCapture("clip.mp4")` / image sequence | `VideoCapture::from_file("clip.mp4")?` (feature `video-io`) | Pure-Rust AVI / MP4 / `frame_%04d.png` reader with `seek_frame` & `seek_timestamp_us` (zero FFmpeg). |
| `cv::VideoWriter("out.mp4", ...)` | `VideoWriter::new("out.mp4", VideoCodec::Mjpeg, fps, w, h)?` (feature `video-io`) | Pure-Rust AVI (`RawBgr24`/`Mjpeg`) & MP4 (`Mjpeg`/`H264`/`H265` passthrough) writer + zero-decode `EncodedPacket`. |
| Userspace UVC / Android / Linux `libcamera` | `UvcBackend` (`uvc`), `LibcameraBackend` (`libcamera`), Android `PlatformBackend` | Android uses `PlatformBackend` automatically via `Camera::open` / `VideoCapture::new`; `UvcBackend` & `LibcameraBackend` plug into `Camera::from_backend(...)` / `VideoCapture::from_backend(...)` or `rustcv-doctor --backend`. |
| Mock / CI hardware-free camera | `VideoCapture::from_backend(SimulatedCamera::new(...), "sim0", cfg)?` | Plugs any custom `CameraBackend` HAL (GMSL2, GigE, RealSense, ROS2) seamlessly. |

---

## 3. Image Processing (`cv::` -> `rustcv::imgproc::`)

Every allocating function has a zero-allocation `*_into` counterpart (`&mut Mat`, plus `&mut ScratchBuf` when separable/multi-stage workspace is required).

| OpenCV | RustCV (Allocating) | RustCV (Zero-Alloc `*_into`) |
| :--- | :--- | :--- |
| `cv::cvtColor(src, dst, COLOR_BGR2GRAY)` | `cvt_color(&src, ColorConversionCode::BgrToGray)?` | `cvt_color_into(&src, &mut dst, ...)?` |
| `cv::flip(src, dst, code)` | `flip(&src, FlipCode::{Horizontal, Vertical, Both})?` | `flip_into(&src, &mut dst, code)?` |
| `cv::rotate(src, dst, code)` | `rotate(&src, RotateCode::{Rotate90Cw, Rotate180, Rotate90Ccw})?` | `rotate_into(&src, &mut dst, code)?` |
| `cv::resize(src, dst, Size(w, h), INTER_LINEAR)` | `resize(&src, w, h, Interpolation::Bilinear)?` | `resize_into(&src, &mut dst, w, h, interp)?` |
| YOLOv8 aspect-preserving letterbox | `letterbox(&src, 640, 640, Scalar::all(114), Interpolation::Bilinear)?` | `letterbox_into(&src, &mut dst, ...)?` -> `LetterboxInfo` |
| `cv::getRotationMatrix2D` + `cv::warpAffine` | `get_rotation_matrix_2d(...)` + `warp_affine(...)?` | `warp_affine_into(&src, &mut dst, ...)?` |
| `cv::warpPerspective` | `warp_perspective(&src, &homography, w, h, interp, border)?` | `warp_perspective_into(&src, &mut dst, ...)?` |
| `cv::remap(src, dst, map_x, map_y, ...)` | `remap(&src, &map_x, &map_y, interp, border)?` | `remap_into(&src, &mut dst, ...)?` |
| `cv::GaussianBlur(src, dst, Size(5,5), 0)` | `gaussian_blur(&src, BlurKernel::Size5)?` | `gaussian_blur_into(&src, &mut dst, BlurKernel::Size5, &mut scratch)?` |
| `cv::blur` / `cv::boxFilter` | `box_blur(&src, ksize)?` | `box_blur_into(&src, &mut dst, ksize, &mut scratch)?` |
| Unsharp / 3×3 sharpening | `sharpen(&src)?` | `sharpen_into(&src, &mut dst)?` |
| `cv::Sobel` gradient magnitude | `sobel(&gray)?` | `sobel_into(&gray, &mut dst)?` |
| `cv::Canny(gray, edges, t1, t2)` | `canny(&gray, low, high)?` | `canny_into(&gray, &mut dst, low, high, &mut scratch)?` |
| `cv::threshold` (`THRESH_BINARY` / `THRESH_OTSU`) | `threshold(&gray, ThresholdType::Otsu)?` | `threshold_into(&gray, &mut dst, ThresholdType::Otsu)?` |
| `cv::createCLAHE()->apply(...)` | `clahe(&gray, clip_limit, (8, 8))?` | `clahe_into(&gray, &mut dst, clip_limit, (8, 8), &mut scratch)?` |
| `cv::applyColorMap(gray, dst, COLORMAP_JET)` | `apply_color_map(&gray, ColorMap::{Jet, Inferno})?` | `apply_color_map_into(&gray, &mut dst, map)?` |
| `cv::pyrDown` / `cv::pyrUp` | `pyr_down(&src)?` / `pyr_up(&src)?` | `pyr_down_into(&src, &mut dst, &mut scratch)?` / `pyr_up_into(...)` |
| `cv::calcHist` / `cv::equalizeHist` | `calc_hist(&gray)?` / `equalize_hist(&gray)?` | `calc_hist_into(&gray, &mut hist)?` / `equalize_hist_into(&gray, &mut dst)?` |
| `cv::getStructuringElement` + `erode` / `dilate` | `get_structuring_element(MorphShape::Rect, 3, 3)?` + `erode`/`dilate` | `erode_into(&src, &mut dst, &k, iters, &mut scratch)?` / `dilate_into(...)` |
| `cv::morphologyEx` (`OPEN`/`CLOSE`/`GRADIENT`/`TOPHAT`/`BLACKHAT`) | `morphology_ex(&src, MorphOp::Open, &k, 1)?` | `morphology_ex_into(&src, &mut dst, op, &k, 1, &mut scratch)?` |
| `cv::connectedComponentsWithStats` | `connected_components_with_stats(&mask, Connectivity::Eight)?` | `connected_components_with_stats_into(&mask, conn, &mut labels, &mut stats, &mut scratch)?` |
| `cv::distanceTransform` (`DIST_L1`/`DIST_L2`/`DIST_C`) | `distance_transform(&mask, DistanceType::L2)?` | `distance_transform_into(&mask, &mut dist, dist_type, &mut scratch)?` |
| `cv::findContours` + `contourArea` / `arcLength` / `boundingRect` / `convexHull` / `approxPolyDP` / `drawContours` | `find_contours(&mask, RetrievalMode::Tree, ContourApprox::Simple)?` + geometry helpers | `find_contours_into(&mask, mode, approx, &mut contours, &mut hierarchy, &mut scratch)?` |
| `cv::matchTemplate` + `cv::minMaxLoc` | `match_template(&img, &tmpl, TemplateMatchMethod::CCoeffNormed)?` + `min_max_loc(&scores)?` | `match_template_into(&img, &tmpl, &mut scores, method, &mut scratch)?` |
| `cv::findHomography` (RANSAC) | `find_homography(&src_pts, &dst_pts, Some(HomographyConfig::default()))?` | Deterministic SplitMix64 RANSAC + DLT refit -> `HomographyResult` (`warp_perspective_into`). |
| `cv::initUndistortRectifyMap` / `cv::undistort` | `init_undistort_rectify_map(...)` / `undistort(&src, k, dist, ...)?` | `init_undistort_rectify_map_into(...)` / `undistort_into(..., &mut map_x, &mut map_y)?` |
| `cv::rectangle` / `line` / `circle` / `polylines` / `putText` | `rectangle`, `line`, `circle`, `polylines`, `put_text` | Mutate `&mut Mat` in place (0 allocs; `ttf-font` feature adds `put_text_with_font`). |

---

## 4. AI / VLA Preprocessing, DLPack & `ndarray` Bridge

| OpenCV / Python Pattern | RustCV Equivalent | Notes |
| :--- | :--- | :--- |
| `cv::dnn::blobFromImage` (4 separate passes in Python/NumPy) | `blob_from_image_into(&frame, &mut tensor, &BlobConfig::yolov8(640, 640))?` | Single-pass fused `Letterbox/Resize + BGR→RGB + Normalize + HWC→CHW` (`F32` or `F16`), 0 steady-state allocs. |
| ImageNet / OpenAI CLIP / OpenVLA normalization | `BlobConfig::imagenet(224, 224)` / `BlobConfig::vla_clip(224, 224)` | Built-in presets with `.with_elem_type(ElementType::F16)` option. |
| Reverse-map YOLO boxes from `640×640` to original frame | `let src_rect = lb_info.map_rect_to_src(det_rect);` | Exact per-axis scale inversion with boundary clamping. |
| `torch.from_dlpack(...)` / C ABI zero-copy tensor export | `tensor.as_dlpack_view(true)?` / `tensor.into_dlpack(true)?` / `tensor.into_dlpack_versioned(true)?` | Zero-dependency CPU **DLPack v1.0** (`[1, C, H, W]`, `[C, H, W]`, `[H, W, C]`). |
| Zero-copy `numpy.ndarray` / `ort` `ArrayView` | `tensor.as_array_view4::<f32>()?` (opt-in `features = ["ndarray"]`) | Stride- and `TensorLayout`-aware 3D/4D views (`u8`, `u16`, `i16`, `F16`, `f32`). |

---

## 5. Threading Control (`cv::setNumThreads`) & SIMD Introspection

| OpenCV | RustCV Equivalent | Notes |
| :--- | :--- | :--- |
| `cv::setNumThreads(n)` | `set_parallel_config(ParallelConfig::new().with_num_threads(n))?` (with `features = ["parallel"]`) | Bounded Rayon pool (`1` = sequential, `N >= 2` = bounded `N`-thread pool shared with `rustcv-camera` decode). |
| Per-pipeline thread budget isolation | `ParallelPool::new(cfg)?.install(\|\| { ... })` | Prevents vision tasks from starving real-time robotics control loops. |
| `cv::getCPUFeaturesLine()` | `rustcv::simd_backend()` | Returns `"neon"`, `"avx2"`, `"wasm-simd128"`, or `"scalar"`. |

---

## 6. Image Codecs (`imgcodecs`) & Desktop Windows (`highgui`)

| OpenCV | RustCV Equivalent | Notes |
| :--- | :--- | :--- |
| `cv::imread(path, IMREAD_COLOR)` | `imgcodecs::imread(path)?` / `imgcodecs::imread_with_mode(path, ImreadMode::Color)?` | Auto-applies EXIF Orientation (`1`–`8`) & decompression-bomb `ImageDecodeLimits`. |
| `cv::imdecode(buf, mode)` / `cv::imencode(".jpg", mat, ...)` | `imgcodecs::imdecode(bytes, mode)?` / `imgcodecs::imencode(ImageFormat::Jpeg, &mat)?` | Pure-Rust PNG/JPEG/BMP, works natively and on `wasm32`. |
| `cv::imwrite(path, mat)` | `imgcodecs::imwrite(path, &mat)?` | Atomic write; supports 8-bit 1/3/4ch (`U8`) and 16-bit PNG (`ElementType::U16`, 1/3/4ch). |
| `cv::imread(path, IMREAD_UNCHANGED)` (16-bit depth/thermal PNG) | `imgcodecs::imread_with_mode(path, ImreadMode::Unchanged)?` | Preserves 16-bit PNG samples natively as `ElementType::U16` `Mat` (enforcing `ImageDecodeLimits`). |
| `cv::imshow("win", mat)` + `cv::waitKey(1)` | `highgui::imshow("win", &mat)?` + `highgui::wait_key(1)?` | Blocking `wait_key(0)` matches OpenCV; `is_window_open("win")?` detects close button cleanly. |

---

## 7. Complete Side-by-Side Example: Zero-Alloc Camera → YOLOv8 Tensor

```rust
use rustcv::imgproc::{blob_from_image_into, BlobConfig};
use rustcv::prelude::*;
use rustcv::CameraConfig;

fn main() -> Result<()> {
    // Cap vision workers to 2 threads so control loops stay deterministic.
    set_parallel_config(ParallelConfig::new().with_num_threads(2))?;

    let mut cap =
        VideoCapture::with_config(0, CameraConfig::new().resolution(1280, 720).fps(30))?;
    let mut frame = Mat::empty();
    let mut tensor = Mat::empty();
    let yolo_cfg = BlobConfig::yolov8(640, 640);

    while cap.read(&mut frame)? {
        // Single-pass Letterbox(640x640, pad=114) + BGR->RGB + /255 + CHW F32 (0 allocs)
        let lb_info = blob_from_image_into(&frame, &mut tensor, &yolo_cfg)?.unwrap();

        // Zero-copy DLPack view (`[1, 3, 640, 640]`) or `tensor.as_array_view4::<f32>()?` for `ort`
        let dl_view = tensor.as_dlpack_view(true)?;
        let _dl_tensor = dl_view.as_dl_tensor();
        let _src_box = lb_info.map_rect_to_src(Rect::new(160, 200, 320, 240));
    }
    Ok(())
}
```
