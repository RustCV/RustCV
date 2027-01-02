#![no_main]

use libfuzzer_sys::fuzz_target;
use rustcv::core::mat::{ElementType, Mat, ScratchBuf};
use rustcv::core::types::Scalar;
use rustcv::imgproc::{
    blob_from_image_into, box_blur_into, canny_into, clahe_into, gaussian_blur_into,
    get_rotation_matrix_2d, letterbox_into, resize_into, sobel_into, warp_affine_into, BlobConfig,
    BlurKernel, BorderMode, Interpolation,
};

fuzz_target!(|data: &[u8]| {
    if data.len() < 12 {
        return;
    }

    let rows = (i32::from(data[0]) % 32) + 1;
    let cols = (i32::from(data[1]) % 32) + 1;
    let channels = match data[2] % 3 {
        0 => 1u8,
        1 => 3u8,
        _ => 4u8,
    };
    let pad = usize::from(data[3] % 16);
    let dst_w = (i32::from(data[4]) % 48) + 1;
    let dst_h = (i32::from(data[5]) % 48) + 1;
    let interp = if (data[6] & 1) == 0 {
        Interpolation::Nearest
    } else {
        Interpolation::Bilinear
    };
    let ksize = (i32::from(data[7] % 5) * 2) + 1; // 1, 3, 5, 7, 9
    let low = data[8];
    let high = data[9];
    let angle = f64::from(data[10]) - 128.0;
    let tiles = (i32::from(data[11] % 6) + 1, i32::from((data[11] >> 3) % 6) + 1);
    let pixels_in = &data[12..];

    let step = (cols as usize) * usize::from(channels) + pad;
    let mut raw = vec![0xA5u8; (rows as usize) * step];
    for r in 0..rows as usize {
        for x in 0..(cols as usize * usize::from(channels)) {
            if !pixels_in.is_empty() {
                raw[r * step + x] = pixels_in[(r * cols as usize + x) % pixels_in.len()];
            }
        }
    }

    let Ok(src) = Mat::from_raw_parts(raw, rows, cols, step, channels, ElementType::U8) else {
        return;
    };

    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    let _ = resize_into(&src, &mut dst, dst_w, dst_h, interp);
    let _ = letterbox_into(&src, &mut dst, dst_w, dst_h, Scalar::all(114), interp);

    let mat = get_rotation_matrix_2d(f64::from(cols) * 0.5, f64::from(rows) * 0.5, angle, 1.0);
    let _ = warp_affine_into(
        &src,
        &mut dst,
        &mat,
        dst_w,
        dst_h,
        interp,
        BorderMode::Replicate,
    );

    let _ = gaussian_blur_into(&src, &mut dst, BlurKernel::Size3, &mut scratch);
    let _ = gaussian_blur_into(&src, &mut dst, BlurKernel::Size5, &mut scratch);
    let _ = box_blur_into(&src, &mut dst, ksize, &mut scratch);

    if channels == 1 {
        let _ = sobel_into(&src, &mut dst);
        let _ = canny_into(&src, &mut dst, low, high, &mut scratch);
        let _ = clahe_into(&src, &mut dst, 2.0, tiles, &mut scratch);
    }

    let cfg = BlobConfig::yolov8(dst_w, dst_h);
    let _ = blob_from_image_into(&src, &mut dst, &cfg);
});
