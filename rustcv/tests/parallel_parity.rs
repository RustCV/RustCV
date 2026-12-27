//! Bit-exact parity verification between single-threaded (`num_threads = 1`) and multi-core
//! row-striped (`num_threads = 4`) execution across all parallelized `rustcv::imgproc` operators.

use rustcv::core::mat::{ElementType, Mat, ScratchBuf};
use rustcv::core::parallel::{ParallelConfig, ParallelPool};
use rustcv::core::types::Scalar;
use rustcv::imgproc::{
    cvt_color_into, gaussian_blur_into, get_rotation_matrix_2d, letterbox_into, resize_into,
    sobel_into, warp_affine_into, warp_perspective_into, BlurKernel, BorderMode,
    ColorConversionCode, Interpolation,
};

fn make_strided(rows: i32, cols: i32, channels: u8, pad: usize) -> Mat {
    let ch = usize::from(channels);
    let step = (cols as usize) * ch + pad;
    let mut data = vec![0xA5u8; (rows as usize) * step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            for k in 0..ch {
                data[r * step + c * ch + k] =
                    ((r * 37 + c * 19 + k * 71 + (r ^ c) * 13) & 0xFF) as u8;
            }
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
}

#[test]
fn multi_thread_matches_single_thread_bit_exact_across_all_parallel_operators() {
    let seq_pool = ParallelPool::new(ParallelConfig::new().with_num_threads(1)).unwrap();
    let par_pool = ParallelPool::new(
        ParallelConfig::new()
            .with_num_threads(4)
            .with_min_pixels(1)
            .with_min_rows_per_chunk(7),
    )
    .unwrap();

    // Non-multiple-of-chunk dimensions (131 x 163) with padded row strides.
    let bgr = make_strided(131, 163, 3, 19);
    let bgra = make_strided(131, 163, 4, 15);
    let gray = make_strided(131, 163, 1, 17);

    let mut d_seq = Mat::empty();
    let mut d_par = Mat::empty();
    let mut s_seq = ScratchBuf::new();
    let mut s_par = ScratchBuf::new();

    // 1. cvt_color_into (all conversion codes)
    for (src, code) in [
        (&bgr, ColorConversionCode::BgrToRgb),
        (&bgr, ColorConversionCode::RgbToBgr),
        (&bgr, ColorConversionCode::BgrToGray),
        (&gray, ColorConversionCode::GrayToBgr),
        (&bgr, ColorConversionCode::BgrToHsv),
        (&bgra, ColorConversionCode::BgraToBgr),
        (&bgr, ColorConversionCode::BgrToBgra),
    ] {
        seq_pool.install(|| cvt_color_into(src, &mut d_seq, code).unwrap());
        par_pool.install(|| cvt_color_into(src, &mut d_par, code).unwrap());
        assert_eq!(d_par.data, d_seq.data, "cvt_color {code:?} mismatch");
    }

    // 2. resize_into (Nearest & Bilinear, upscale & downscale, > X_TILE=128) & letterbox_into
    for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
        for &(w, h) in &[(73, 59), (263, 197)] {
            for src in [&gray, &bgr, &bgra] {
                seq_pool.install(|| resize_into(src, &mut d_seq, w, h, interp).unwrap());
                par_pool.install(|| resize_into(src, &mut d_par, w, h, interp).unwrap());
                assert_eq!(
                    d_par.data, d_seq.data,
                    "resize {interp:?} {}ch -> {w}x{h} mismatch",
                    src.channels
                );
            }
        }
        let info_seq = seq_pool.install(|| {
            letterbox_into(&bgr, &mut d_seq, 224, 224, Scalar::all(114), interp).unwrap()
        });
        let info_par = par_pool.install(|| {
            letterbox_into(&bgr, &mut d_par, 224, 224, Scalar::all(114), interp).unwrap()
        });
        assert_eq!(info_par, info_seq);
        assert_eq!(d_par.data, d_seq.data, "letterbox {interp:?} mismatch");
    }

    // 3. warp_affine_into & warp_perspective_into
    let affine = get_rotation_matrix_2d(81.5, 65.5, 23.0, 1.15);
    let homography = [1.02, 0.03, -4.0, -0.02, 0.98, 3.0, 0.0002, -0.0001, 1.0];
    for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
        for border in [BorderMode::Replicate, BorderMode::Constant(Scalar::all(33))] {
            seq_pool.install(|| {
                warp_affine_into(&bgr, &mut d_seq, &affine, 173, 139, interp, border).unwrap()
            });
            par_pool.install(|| {
                warp_affine_into(&bgr, &mut d_par, &affine, 173, 139, interp, border).unwrap()
            });
            assert_eq!(
                d_par.data, d_seq.data,
                "warp_affine {interp:?} {border:?} mismatch"
            );

            seq_pool.install(|| {
                warp_perspective_into(&bgr, &mut d_seq, &homography, 173, 139, interp, border)
                    .unwrap()
            });
            par_pool.install(|| {
                warp_perspective_into(&bgr, &mut d_par, &homography, 173, 139, interp, border)
                    .unwrap()
            });
            assert_eq!(
                d_par.data, d_seq.data,
                "warp_perspective {interp:?} {border:?} mismatch"
            );
        }
    }

    // 4. gaussian_blur_into (Size3 & Size5 across 1/3/4ch)
    for kernel in [BlurKernel::Size3, BlurKernel::Size5] {
        for src in [&gray, &bgr, &bgra] {
            seq_pool.install(|| gaussian_blur_into(src, &mut d_seq, kernel, &mut s_seq).unwrap());
            par_pool.install(|| gaussian_blur_into(src, &mut d_par, kernel, &mut s_par).unwrap());
            assert_eq!(
                d_par.data, d_seq.data,
                "gaussian {kernel:?} {}ch mismatch",
                src.channels
            );
        }
    }

    // 5. sobel_into
    seq_pool.install(|| sobel_into(&gray, &mut d_seq).unwrap());
    par_pool.install(|| sobel_into(&gray, &mut d_par).unwrap());
    assert_eq!(d_par.data, d_seq.data, "sobel_into mismatch");
}
