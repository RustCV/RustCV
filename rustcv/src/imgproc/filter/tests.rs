use crate::core::mat::ScratchBuf;

use super::*;

const PAD_SENTINEL: u8 = 0xA5;

fn make_strided_u8(rows: i32, cols: i32, channels: u8, extra_pad: usize) -> Mat {
    let packed = (cols as usize) * usize::from(channels);
    let step = packed + extra_pad;
    let mut data = vec![PAD_SENTINEL; (rows as usize) * step];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            for ch in 0..usize::from(channels) {
                data[r * step + c * usize::from(channels) + ch] =
                    ((r * 19 + c * 11 + ch * 67 + 5) % 256) as u8;
            }
        }
    }
    Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
}

fn max_abs_diff(a: &Mat, b: &Mat) -> u8 {
    assert_eq!((a.rows, a.cols, a.channels), (b.rows, b.cols, b.channels));
    let mut max_d = 0u8;
    for r in 0..a.rows {
        for (&pa, &pb) in a.row_bytes(r).iter().zip(b.row_bytes(r).iter()) {
            max_d = max_d.max(pa.abs_diff(pb));
        }
    }
    max_d
}

#[test]
fn gaussian_blur_all_channels_strided_and_tiny_dims() {
    for &ch in &[1u8, 3, 4] {
        for &(rows, cols) in &[(1, 1), (2, 2), (1, 7), (7, 1), (11, 13)] {
            let src = make_strided_u8(rows, cols, ch, 7);
            for (kernel, weights) in [
                (BlurKernel::Size3, &[1.0_f64, 2.0, 1.0][..]),
                (BlurKernel::Size5, &[1.0_f64, 4.0, 6.0, 4.0, 1.0][..]),
            ] {
                let actual = gaussian_blur(&src, kernel).unwrap();
                let rad = (weights.len() / 2) as i32;
                let wsum: f64 = weights.iter().sum();
                let norm = wsum * wsum;

                let mut expected = Mat::try_new(rows, cols, ch).unwrap();
                for r in 0..rows {
                    for c in 0..cols {
                        for k in 0..usize::from(ch) {
                            let mut acc = 0.0;
                            for ky in -rad..=rad {
                                let sy = (r + ky).clamp(0, rows - 1);
                                let wy = weights[(ky + rad) as usize];
                                let srow = src.row_bytes(sy);
                                for kx in -rad..=rad {
                                    let sx = (c + kx).clamp(0, cols - 1);
                                    let wx = weights[(kx + rad) as usize];
                                    acc += f64::from(srow[sx as usize * usize::from(ch) + k])
                                        * wy
                                        * wx;
                                }
                            }
                            expected.row_bytes_mut(r)[c as usize * usize::from(ch) + k] =
                                (acc / norm).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }

                let diff = max_abs_diff(&actual, &expected);
                assert!(
                    diff <= 1,
                    "gaussian {kernel:?} {rows}x{cols} {ch}ch: diff={diff}"
                );
            }
        }
    }
}

#[test]
fn box_blur_ksize_1_oversized_and_validation() {
    let src = make_strided_u8(9, 11, 3, 5);

    // ksize == 1 returns exact packed copy.
    let id = box_blur(&src, 1).unwrap();
    assert_eq!(max_abs_diff(&id, &src.clone_packed()), 0);

    // ksize larger than image dimensions (e.g. 15 on 9x11) matches 2D reference.
    for &ksize in &[3i32, 5, 15] {
        let actual = box_blur(&src, ksize).unwrap();
        let rad = ksize / 2;
        let norm = f64::from(ksize * ksize);
        let mut expected = Mat::try_new(src.rows, src.cols, 3).unwrap();
        for r in 0..src.rows {
            for c in 0..src.cols {
                for k in 0..3 {
                    let mut acc = 0.0;
                    for ky in -rad..=rad {
                        let sy = (r + ky).clamp(0, src.rows - 1);
                        let srow = src.row_bytes(sy);
                        for kx in -rad..=rad {
                            let sx = (c + kx).clamp(0, src.cols - 1);
                            acc += f64::from(srow[sx as usize * 3 + k]);
                        }
                    }
                    expected.row_bytes_mut(r)[c as usize * 3 + k] =
                        (acc / norm).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        assert!(
            max_abs_diff(&actual, &expected) <= 1,
            "box_blur ksize={ksize} exceeded 1 LSB tolerance"
        );
    }

    // 1x1 edge case with large ksize preserves value.
    let one = make_strided_u8(1, 1, 4, 3);
    let one_blur = box_blur(&one, 7).unwrap();
    assert_eq!(one_blur.row_bytes(0), one.row_bytes(0));

    // Rejects even, zero, and negative kernel sizes.
    for &bad in &[-3, 0, 2, 4] {
        assert!(matches!(
            box_blur(&src, bad),
            Err(RustCvError::InvalidDimensions(_))
        ));
    }
}

#[test]
fn sharpen_clamping_multichannel_and_1x1() {
    // Impulse saturates to 255 and neighbors clamp to 0 without wrap-around.
    let mut img = Mat::try_new(5, 5, 3).unwrap();
    img.at_bgr_mut(2, 2)
        .unwrap()
        .copy_from_slice(&[200, 100, 60]);
    let out = sharpen(&img).unwrap();
    assert_eq!(out.at_bgr(2, 2), Some([255, 255, 255]));
    assert_eq!(out.at_bgr(2, 1), Some([0, 0, 0]));

    // 1x1 preserves pixel identically.
    let one = make_strided_u8(1, 1, 4, 2);
    assert_eq!(sharpen(&one).unwrap().row_bytes(0), one.row_bytes(0));
}

#[test]
fn sobel_horizontal_vertical_and_strided_edges() {
    // Horizontal step edge at y = 8 (top = 10, bottom = 210).
    let mut raw = vec![PAD_SENTINEL; 16 * 20];
    for r in 0..16usize {
        for c in 0..16usize {
            raw[r * 20 + c] = if r < 8 { 10 } else { 210 };
        }
    }
    let step = Mat::from_raw_parts(raw, 16, 16, 20, 1, ElementType::U8).unwrap();
    let grad = sobel(&step).unwrap();
    assert_eq!(grad.row_bytes(2)[8], 0);
    assert_eq!(grad.row_bytes(14)[8], 0);
    assert_eq!(grad.row_bytes(7)[8], 255);
    assert_eq!(grad.row_bytes(8)[8], 255);

    // 1x1 has zero gradient.
    let one = make_strided_u8(1, 1, 1, 3);
    assert_eq!(sobel(&one).unwrap().row_bytes(0)[0], 0);
}

#[test]
fn canny_all_orientations_hysteresis_and_small_images() {
    // 1. Horizontal step edge (90° gradient direction).
    let mut horiz = Mat::try_new(32, 32, 1).unwrap();
    for r in 0..32 {
        horiz.row_bytes_mut(r).fill(if r < 16 { 20 } else { 220 });
    }
    let eh = canny(&horiz, 40, 120).unwrap();
    assert!(eh.data.iter().all(|&v| v == 0 || v == 255));
    let h_hits = (4..28)
        .filter(|&c| eh.row_bytes(15)[c] == 255 || eh.row_bytes(16)[c] == 255)
        .count();
    assert_eq!(h_hits, 24);

    // 2. Diagonal 45° step edge (r + c >= 32).
    let mut diag1 = Mat::try_new(32, 32, 1).unwrap();
    for r in 0..32 {
        for (c, px) in diag1.row_bytes_mut(r).iter_mut().enumerate() {
            *px = if r as usize + c >= 32 { 220 } else { 20 };
        }
    }
    let ed1 = canny(&diag1, 40, 120).unwrap();
    assert!(ed1.data.iter().all(|&v| v == 0 || v == 255));
    let d1_hits = (6..26)
        .filter(|&r| {
            let c = 32 - r as usize;
            ed1.row_bytes(r)[c - 1] == 255
                || ed1.row_bytes(r)[c] == 255
                || ed1.row_bytes(r)[c + 1] == 255
        })
        .count();
    assert_eq!(d1_hits, 20);

    // 3. Anti-diagonal 135° step edge (c >= r).
    let mut diag2 = Mat::try_new(32, 32, 1).unwrap();
    for r in 0..32 {
        for (c, px) in diag2.row_bytes_mut(r).iter_mut().enumerate() {
            *px = if c >= r as usize { 220 } else { 20 };
        }
    }
    let ed2 = canny(&diag2, 40, 120).unwrap();
    let d2_hits = (6..26)
        .filter(|&r| {
            let c = r as usize;
            ed2.row_bytes(r)[c - 1] == 255
                || ed2.row_bytes(r)[c] == 255
                || ed2.row_bytes(r)[c + 1] == 255
        })
        .count();
    assert_eq!(d2_hits, 20);

    // 4. Hysteresis test: smoothly fading vertical edge whose top is strong (mag ~500 >= 200)
    //    and whose connected bottom tail is weak (80 <= mag ~150 < 200) must be promoted,
    //    while an identical weak edge without any strong seed must be suppressed to 0.
    let mut hyst = Mat::try_new(32, 32, 1).unwrap();
    let mut weak_only = Mat::try_new(32, 32, 1).unwrap();
    for r in 0..32 {
        let right_fade = (220 - (r * 140) / 31) as u8;
        let row = hyst.row_bytes_mut(r);
        let wrow = weak_only.row_bytes_mut(r);
        for c in 0..32 {
            row[c] = if c >= 16 { right_fade } else { 20 };
            wrow[c] = if c >= 16 { 80 } else { 20 };
        }
    }
    let ehyst = canny(&hyst, 80, 200).unwrap();
    assert!(
        ehyst.row_bytes(28)[15] == 255 || ehyst.row_bytes(28)[16] == 255,
        "connected weak tail must be promoted by hysteresis"
    );
    let eweak = canny(&weak_only, 80, 200).unwrap();
    assert!(
        eweak.data.iter().all(|&v| v == 0),
        "disconnected weak edge without strong seeds must be suppressed"
    );

    // 5. Small images (< 3x3) return all zeros without panicking.
    for &(r, c) in &[(1, 1), (2, 2), (2, 10), (10, 2)] {
        let tiny = make_strided_u8(r, c, 1, 3);
        let out = canny(&tiny, 20, 60).unwrap();
        assert_eq!((out.rows, out.cols, out.channels), (r, c, 1));
        assert!(out.data.iter().all(|&v| v == 0));
    }

    // 6. Reusing dirty `dst` buffer clears border pixels properly.
    let mut dirty_dst = Mat::try_new(32, 32, 1).unwrap();
    dirty_dst.data.fill(255);
    let mut scratch = ScratchBuf::new();
    canny_into(&horiz, &mut dirty_dst, 40, 120, &mut scratch).unwrap();
    assert!(dirty_dst.row_bytes(0).iter().all(|&v| v == 0));
    assert!(dirty_dst.row_bytes(31).iter().all(|&v| v == 0));
}

#[test]
fn threshold_otsu_constant_adjacent_and_symmetric_multimodal() {
    // Constant image does not divide by zero or panic; inclusive `>=` maps all pixels to 255.
    for &val in &[0u8, 128, 255] {
        let mut flat = Mat::try_new(8, 8, 1).unwrap();
        flat.data.fill(val);
        let (out, t) = threshold(&flat, ThresholdType::Otsu).unwrap();
        assert_eq!(t, val);
        assert!(out.data.iter().all(|&v| v == 255));
    }

    // Adjacent bimodal peaks {100, 101} split cleanly at 101.
    let mut adj = Mat::try_new(4, 8, 1).unwrap();
    for r in 0..4 {
        for c in 0..8 {
            adj.row_bytes_mut(r)[c] = if c < 4 { 100 } else { 101 };
        }
    }
    let (out, t) = threshold(&adj, ThresholdType::Otsu).unwrap();
    assert_eq!(t, 101);
    assert_eq!(out.row_bytes(0)[0], 0);
    assert_eq!(out.row_bytes(0)[7], 255);

    // Symmetric multimodal histogram `{0: 64, 96: 64, 100: 128, 104: 64, 200: 64}` has two
    // disjoint globally optimal plateaus (`t in 0..=95` and `t in 104..=199`). Contiguous
    // plateau tie-breaking must choose a genuinely optimal split rather than averaging across
    // disjoint optima into `100` (which slices the suboptimal center peak).
    let mut multi = Mat::try_new(1, 384, 1).unwrap();
    let row = multi.row_bytes_mut(0);
    row[0..64].fill(0);
    row[64..128].fill(96);
    row[128..256].fill(100);
    row[256..320].fill(104);
    row[320..384].fill(200);

    let (_, t_multi) = threshold(&multi, ThresholdType::Otsu).unwrap();
    assert_ne!(
        t_multi, 100,
        "Otsu must not average disjoint global optima into middle peak 100"
    );
    assert!(
        (1..=96).contains(&t_multi) || (105..=200).contains(&t_multi),
        "Otsu threshold {t_multi} must lie inside one of the optimal valleys (1..=96 or 105..=200)"
    );
}

fn make_histogram_mat(bins: &[(u8, usize)]) -> Mat {
    let total: usize = bins.iter().map(|&(_, n)| n).sum();
    let mut mat = Mat::try_new(1, total as i32, 1).unwrap();
    let row = mat.row_bytes_mut(0);
    let mut offset = 0;
    for &(val, count) in bins {
        row[offset..offset + count].fill(val);
        offset += count;
    }
    mat
}

#[test]
fn otsu_symmetric_trimodal_preserves_first_empty_valley_midpoint() {
    // Table-driven symmetric equal-weight trimodal histograms `{a: 100, m: 100, b: 100}`
    // where `m = (a + b) / 2`: two optimal valleys `[a, m - 1]` and `[m, b - 1]` tie on
    // between-class variance and touch at populated bin `m`. Plateau extension must stop
    // before populated `m`, selecting the first valley midpoint `(a + m) / 2` (or `+ 1` when
    // odd, matching `(a + (m - 1)) / 2 + 1`).
    for (label, bins, expected_thresh) in [
        ("zero-based", [(0, 100), (100, 100), (200, 100)], 50u8),
        ("non-zero-offset", [(20, 100), (120, 100), (220, 100)], 70u8),
        ("narrow", [(10, 100), (12, 100), (14, 100)], 11u8),
    ] {
        let src = make_histogram_mat(&bins);
        let (mask, thresh) = threshold(&src, ThresholdType::Otsu).unwrap();
        assert_eq!(
            thresh, expected_thresh,
            "{label} trimodal Otsu expected {expected_thresh}, got {thresh}"
        );

        let low_val = bins[0].0;
        let row = mask.row_bytes(0);
        for (&s, &m) in src.row_bytes(0).iter().zip(row.iter()) {
            let expected_px = if s == low_val { 0 } else { 255 };
            assert_eq!(
                m, expected_px,
                "{label} trimodal mask mismatch for src={s} at thresh={thresh}"
            );
        }
    }
}

#[test]
fn otsu_symmetric_trimodal_strided_mat_parity() {
    // 3 rows x 100 cols with 7 padding sentinel bytes per row (`0xA5 = 165`), verifying
    // padding bytes are excluded from the histogram and threshold/mask match packed input.
    let cols = 100usize;
    let step = cols + 7;
    let mut raw = vec![PAD_SENTINEL; 3 * step];
    for (r, &val) in [0u8, 100u8, 200u8].iter().enumerate() {
        raw[r * step..r * step + cols].fill(val);
    }
    let strided = Mat::from_raw_parts(raw, 3, cols as i32, step, 1, ElementType::U8).unwrap();

    let (mask, thresh) = threshold(&strided, ThresholdType::Otsu).unwrap();
    assert_eq!(thresh, 50);
    assert!(mask.is_continuous());
    assert!(mask.row_bytes(0).iter().all(|&v| v == 0));
    assert!(mask.row_bytes(1).iter().all(|&v| v == 255));
    assert!(mask.row_bytes(2).iter().all(|&v| v == 255));
}

#[test]
fn otsu_bimodal_uniform_and_error_paths() {
    // Standard bimodal valley midpoint `{10: 100, 200: 100}` -> `(10 + 199) / 2 + 1 = 105`.
    let bimodal = make_histogram_mat(&[(10, 100), (200, 100)]);
    let (mask, thresh) = threshold(&bimodal, ThresholdType::Otsu).unwrap();
    assert_eq!(thresh, 105);
    assert!(mask.row_bytes(0)[..100].iter().all(|&v| v == 0));
    assert!(mask.row_bytes(0)[100..].iter().all(|&v| v == 255));

    // Uniform all-0 and all-255 images.
    for &val in &[0u8, 255u8] {
        let mut uniform = Mat::try_new(4, 8, 1).unwrap();
        uniform.data.fill(val);
        let (out, t) = threshold(&uniform, ThresholdType::Otsu).unwrap();
        assert_eq!(t, val);
        assert!(out.data.iter().all(|&v| v == 255));
    }

    // Error paths: empty Mat, non-U8 (U16), and multi-channel (channels == 3).
    let empty = Mat::empty();
    assert!(matches!(
        threshold(&empty, ThresholdType::Otsu),
        Err(RustCvError::InvalidDimensions(_))
    ));

    let u16_img = Mat::try_new_with_type(4, 4, 1, ElementType::U16).unwrap();
    assert!(matches!(
        threshold(&u16_img, ThresholdType::Otsu),
        Err(RustCvError::UnsupportedFormat(_))
    ));

    let bgr = Mat::try_new(4, 4, 3).unwrap();
    assert!(matches!(
        threshold(&bgr, ThresholdType::Otsu),
        Err(RustCvError::UnsupportedChannels { actual: 3, .. })
    ));
}

#[test]
fn clahe_edge_cases_constant_oversized_grid_and_no_clip() {
    // Constant image produces uniform output with zero seams across tiles, and at
    // clip_limit = 1.0 with 256-pixel tiles stays within 1 LSB of the input intensity.
    let mut flat = Mat::try_new(64, 64, 1).unwrap();
    flat.data.fill(77);
    let out_flat = clahe(&flat, 1.0, (4, 4)).unwrap();
    let first = out_flat.data[0];
    assert!(out_flat.data.iter().all(|&v| v == first));
    assert!(
        first.abs_diff(77) <= 1,
        "constant 77 at clip_limit=1.0 drifted to {first}"
    );

    // Tile grid larger than image dimensions clamps gracefully without panicking.
    let tiny = make_strided_u8(3, 3, 1, 5);
    let out_tiny = clahe(&tiny, 2.0, (8, 8)).unwrap();
    assert_eq!((out_tiny.rows, out_tiny.cols, out_tiny.channels), (3, 3, 1));

    // clip_limit == 0.0 (unclipped AHE) works cleanly.
    let grad = make_strided_u8(32, 32, 1, 4);
    let out_unclipped = clahe(&grad, 0.0, (4, 4)).unwrap();
    assert_eq!((out_unclipped.rows, out_unclipped.cols), (32, 32));

    // Non-finite clip_limit rejected.
    assert!(matches!(
        clahe(&grad, f32::NAN, (4, 4)),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        clahe(&grad, f32::INFINITY, (4, 4)),
        Err(RustCvError::InvalidDimensions(_))
    ));
}

#[test]
fn clahe_rejects_excessive_tile_grid_size_without_allocating_scratch() {
    let src = make_strided_u8(16, 16, 1, 0);
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    for bad_grid in [(1024, 1024), (257, 256), (i32::MAX, i32::MAX)] {
        let err = clahe_into(&src, &mut dst, 2.0, bad_grid, &mut scratch);
        assert!(
            matches!(err, Err(RustCvError::MemoryLimitExceeded(_))),
            "expected MemoryLimitExceeded for {bad_grid:?}, got {err:?}"
        );
        assert_eq!(
            scratch.capacity(),
            0,
            "rejected tile_grid_size {bad_grid:?} must not allocate scratch memory"
        );
        assert!(dst.is_empty());
    }

    // Boundary 256x256 (= 65_536 == MAX_CLAHE_TILES) is accepted cleanly.
    clahe_into(&src, &mut dst, 2.0, (256, 256), &mut scratch).unwrap();
    assert_eq!((dst.rows, dst.cols, dst.channels), (16, 16, 1));
}

#[test]
fn clahe_standard_zuiderveld_bounded_noise_no_outlier_flicker_and_expansion() {
    // (a) Flat noisy scene `[127, 129]` at `clip_limit = 1.0` stays tightly bounded
    //     (fixed 256-bin domain prevents 128x noise explosion).
    let mut noisy = Mat::try_new(64, 64, 1).unwrap();
    for r in 0..64usize {
        let row = noisy.row_bytes_mut(r as i32);
        for (c, px) in row.iter_mut().enumerate() {
            *px = 127 + ((r * 7 + c * 13) % 3) as u8;
        }
    }
    let noisy_out = clahe(&noisy, 1.0, (4, 4)).unwrap();
    let noisy_min = *noisy_out.data.iter().min().unwrap();
    let noisy_max = *noisy_out.data.iter().max().unwrap();
    assert!(
        noisy_max - noisy_min <= 4,
        "noisy [127, 129] at clip_limit=1.0 exploded to {noisy_min}..={noisy_max}"
    );
    assert!(
        noisy_min >= 120 && noisy_max <= 136,
        "noisy [127, 129] shifted unexpectedly to {noisy_min}..={noisy_max}"
    );

    // (b) Adding a single `0` and `255` outlier pixel does NOT collapse or violently shift
    //     interior pixels (zero single-outlier flicker in video streams).
    let mut ramp = Mat::try_new(64, 64, 1).unwrap();
    for r in 0..64 {
        let row = ramp.row_bytes_mut(r);
        for (c, px) in row.iter_mut().enumerate() {
            *px = 100 + ((c * 30) / 63) as u8;
        }
    }
    let mut ramp_with_outliers = ramp.clone();
    ramp_with_outliers.row_bytes_mut(0)[0] = 0;
    ramp_with_outliers.row_bytes_mut(63)[63] = 255;

    let base_out = clahe(&ramp, 4.0, (4, 4)).unwrap();
    let outlier_out = clahe(&ramp_with_outliers, 4.0, (4, 4)).unwrap();

    // Strictly interior pixels (between inner tile centers 23.5..40.5) have zero bilinear
    // weight from the corner tiles (0, 0) and (3, 3), so they must be bit-for-bit identical.
    for r in 24..40 {
        assert_eq!(
            &base_out.row_bytes(r)[24..40],
            &outlier_out.row_bytes(r)[24..40],
            "interior row {r} shifted due to distant corner outliers"
        );
    }
    // Even non-outlier pixels inside the corner tiles must shift negligibly.
    let mut max_non_outlier_diff = 0u8;
    for r in 0..64 {
        for c in 0..64usize {
            if (r == 0 && c == 0) || (r == 63 && c == 63) {
                continue;
            }
            let d = base_out.row_bytes(r)[c].abs_diff(outlier_out.row_bytes(r)[c]);
            max_non_outlier_diff = max_non_outlier_diff.max(d);
        }
    }
    assert!(
        max_non_outlier_diff <= 2,
        "single outliers caused excessive shift ({max_non_outlier_diff}) on non-outlier pixels"
    );

    // (c) Low-contrast `[100, 130]` expands cleanly with higher `clip_limit` while staying
    //     bounded: clip_limit = 4.0 expands notably beyond input span 30 and clip_limit = 1.0.
    let low_clip = clahe(&ramp, 1.0, (4, 4)).unwrap();
    let low_span = low_clip.data.iter().max().unwrap() - low_clip.data.iter().min().unwrap();
    let high_span = base_out.data.iter().max().unwrap() - base_out.data.iter().min().unwrap();
    assert!(
        high_span > 45 && high_span < 140,
        "clip_limit=4.0 span should expand cleanly while staying bounded, got {high_span}"
    );
    assert!(
        high_span > low_span + 15,
        "higher clip_limit (span={high_span}) must expand more than clip_limit=1.0 (span={low_span})"
    );
}

#[test]
fn apply_color_map_jet_inferno_and_strided_input() {
    let mut raw = vec![PAD_SENTINEL; 2 * 10];
    raw[0..4].copy_from_slice(&[0, 64, 128, 255]);
    raw[10..14].copy_from_slice(&[255, 192, 32, 0]);
    let strided = Mat::from_raw_parts(raw, 2, 4, 10, 1, ElementType::U8).unwrap();

    let jet = apply_color_map(&strided, ColorMap::Jet).unwrap();
    assert_eq!((jet.rows, jet.cols, jet.channels), (2, 4, 3));
    assert!(jet.is_continuous());
    assert_eq!(jet.at_bgr(0, 0), Some([128, 0, 0]));
    assert_eq!(jet.at_bgr(0, 3), Some([0, 0, 128]));
    assert_eq!(jet.at_bgr(1, 0), Some([0, 0, 128]));
    assert_eq!(jet.at_bgr(1, 3), Some([128, 0, 0]));

    let inferno = apply_color_map(&strided, ColorMap::Inferno).unwrap();
    assert_eq!(inferno.at_bgr(0, 0), Some([4, 0, 0]));
    assert_eq!(inferno.at_bgr(0, 3), Some([164, 255, 252]));
}

#[test]
fn rejects_empty_non_u8_and_wrong_channels() {
    let empty = Mat::empty();
    let u16_1ch = Mat::try_new_with_type(4, 4, 1, ElementType::U16).unwrap();
    let bgr = Mat::try_new(4, 4, 3).unwrap();

    assert!(matches!(
        gaussian_blur(&empty, BlurKernel::Size3),
        Err(RustCvError::InvalidDimensions(_))
    ));
    assert!(matches!(
        gaussian_blur(&u16_1ch, BlurKernel::Size3),
        Err(RustCvError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        box_blur(&u16_1ch, 3),
        Err(RustCvError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        sharpen(&u16_1ch),
        Err(RustCvError::UnsupportedFormat(_))
    ));
    assert!(matches!(
        sobel(&bgr),
        Err(RustCvError::UnsupportedChannels { actual: 3, .. })
    ));
    assert!(matches!(
        canny(&bgr, 20, 60),
        Err(RustCvError::UnsupportedChannels { actual: 3, .. })
    ));
    assert!(matches!(
        threshold(&bgr, ThresholdType::Otsu),
        Err(RustCvError::UnsupportedChannels { actual: 3, .. })
    ));
    assert!(matches!(
        clahe(&bgr, 2.0, (4, 4)),
        Err(RustCvError::UnsupportedChannels { actual: 3, .. })
    ));
    assert!(matches!(
        apply_color_map(&bgr, ColorMap::Jet),
        Err(RustCvError::UnsupportedChannels { actual: 3, .. })
    ));
}

#[test]
fn into_variants_reuse_dst_and_scratch_allocations() {
    let bgr = make_strided_u8(16, 24, 3, 5);
    let gray = make_strided_u8(16, 24, 1, 5);
    let mut dst = Mat::try_new(16, 24, 4).unwrap();
    let mut scratch = ScratchBuf::with_capacity(16 * 24 * 12);

    let dst_ptr = dst.data.as_ptr();
    let dst_cap = dst.data.capacity();
    let scratch_cap = scratch.capacity();

    gaussian_blur_into(&bgr, &mut dst, BlurKernel::Size3, &mut scratch).unwrap();
    gaussian_blur_into(&bgr, &mut dst, BlurKernel::Size5, &mut scratch).unwrap();
    box_blur_into(&bgr, &mut dst, 5, &mut scratch).unwrap();
    sharpen_into(&bgr, &mut dst).unwrap();
    sobel_into(&gray, &mut dst).unwrap();
    canny_into(&gray, &mut dst, 30, 90, &mut scratch).unwrap();
    threshold_into(&gray, &mut dst, ThresholdType::Binary(100)).unwrap();
    threshold_into(&gray, &mut dst, ThresholdType::Mean).unwrap();
    threshold_into(&gray, &mut dst, ThresholdType::Otsu).unwrap();
    clahe_into(&gray, &mut dst, 2.5, (4, 4), &mut scratch).unwrap();
    apply_color_map_into(&gray, &mut dst, ColorMap::Jet).unwrap();
    apply_color_map_into(&gray, &mut dst, ColorMap::Inferno).unwrap();

    assert_eq!(dst.data.as_ptr(), dst_ptr);
    assert_eq!(dst.data.capacity(), dst_cap);
    assert_eq!(scratch.capacity(), scratch_cap);
}

#[test]
fn into_variants_preserve_dst_strong_exception_safety_on_error() {
    use crate::core::mat::{ColorRange, ColorSpace};

    let mut dst = Mat::try_new(4, 5, 3).unwrap();
    dst.data.fill(0x5C);
    dst.color_space = ColorSpace::Bt709;
    dst.color_range = ColorRange::Limited;
    let snapshot = dst.data.clone();
    let mut scratch = ScratchBuf::new();

    let assert_dst_untouched = |d: &Mat| {
        assert_eq!(
            (d.rows, d.cols, d.channels, d.elem_type),
            (4, 5, 3, ElementType::U8)
        );
        assert_eq!(d.color_space, ColorSpace::Bt709);
        assert_eq!(d.color_range, ColorRange::Limited);
        assert_eq!(d.data, snapshot);
    };

    let empty = Mat::empty();
    let bgr = Mat::try_new(8, 8, 3).unwrap();
    let gray = Mat::try_new(8, 8, 1).unwrap();
    let f32_img = Mat::try_new_with_type(8, 8, 1, ElementType::F32).unwrap();
    let mut truncated = Mat::try_new(8, 8, 1).unwrap();
    truncated.data.truncate(10);

    assert!(gaussian_blur_into(&empty, &mut dst, BlurKernel::Size5, &mut scratch).is_err());
    assert!(gaussian_blur_into(&f32_img, &mut dst, BlurKernel::Size3, &mut scratch).is_err());
    assert!(gaussian_blur_into(&truncated, &mut dst, BlurKernel::Size3, &mut scratch).is_err());
    assert_dst_untouched(&dst);

    assert!(box_blur_into(&bgr, &mut dst, 4, &mut scratch).is_err());
    assert!(box_blur_into(&bgr, &mut dst, 0, &mut scratch).is_err());
    assert!(box_blur_into(&truncated, &mut dst, 3, &mut scratch).is_err());
    assert_dst_untouched(&dst);

    assert!(sharpen_into(&empty, &mut dst).is_err());
    assert!(sharpen_into(&f32_img, &mut dst).is_err());
    assert_dst_untouched(&dst);

    assert!(sobel_into(&bgr, &mut dst).is_err());
    assert!(sobel_into(&truncated, &mut dst).is_err());
    assert_dst_untouched(&dst);

    assert!(canny_into(&gray, &mut dst, 120, 40, &mut scratch).is_err());
    assert!(canny_into(&bgr, &mut dst, 20, 60, &mut scratch).is_err());
    assert!(canny_into(&truncated, &mut dst, 20, 60, &mut scratch).is_err());
    assert_dst_untouched(&dst);

    assert!(threshold_into(&bgr, &mut dst, ThresholdType::Otsu).is_err());
    assert!(threshold_into(&truncated, &mut dst, ThresholdType::Mean).is_err());
    assert_dst_untouched(&dst);

    assert!(clahe_into(&gray, &mut dst, -1.0, (4, 4), &mut scratch).is_err());
    assert!(clahe_into(&gray, &mut dst, 2.0, (0, 4), &mut scratch).is_err());
    assert!(clahe_into(&bgr, &mut dst, 2.0, (4, 4), &mut scratch).is_err());
    assert!(clahe_into(&truncated, &mut dst, 2.0, (4, 4), &mut scratch).is_err());
    assert_dst_untouched(&dst);

    assert!(apply_color_map_into(&bgr, &mut dst, ColorMap::Jet).is_err());
    assert!(apply_color_map_into(&truncated, &mut dst, ColorMap::Inferno).is_err());
    assert_dst_untouched(&dst);
}

#[test]
fn clahe_q12_matches_f64_reference_across_grids_and_wide_rows() {
    fn ref_clahe_f64(src: &Mat, clip_limit: f32, grid: (i32, i32)) -> Mat {
        let rows = src.rows as usize;
        let cols = src.cols as usize;
        let eff_tx = (grid.0 as usize).min(cols);
        let eff_ty = (grid.1 as usize).min(rows);
        let mut luts = vec![0u8; eff_tx * eff_ty * 256];

        for gy in 0..eff_ty {
            let y0 = ((gy as u64 * rows as u64) / eff_ty as u64) as usize;
            let y1 = (((gy as u64 + 1) * rows as u64) / eff_ty as u64) as usize;
            for gx in 0..eff_tx {
                let x0 = ((gx as u64 * cols as u64) / eff_tx as u64) as usize;
                let x1 = (((gx as u64 + 1) * cols as u64) / eff_tx as u64) as usize;
                let mut hist = [0u64; 256];
                for y in y0..y1 {
                    let row = src.row_bytes(y as i32);
                    for &px in &row[x0..x1] {
                        hist[usize::from(px)] += 1;
                    }
                }
                let tile_pixels = ((x1 - x0) as u64) * ((y1 - y0) as u64);
                if clip_limit > 0.0 {
                    let min_limit = tile_pixels.div_ceil(256);
                    let raw_limit =
                        (f64::from(clip_limit) * (tile_pixels as f64) / 256.0).round() as u64;
                    let limit = raw_limit.max(min_limit);
                    let mut excess = 0u64;
                    for b in &mut hist {
                        if *b > limit {
                            excess += *b - limit;
                            *b = limit;
                        }
                    }
                    while excess > 0 {
                        let avg = excess / 256;
                        if avg > 0 {
                            let mut rem = excess % 256;
                            for b in &mut hist {
                                let room = limit - *b;
                                if avg <= room {
                                    *b += avg;
                                } else {
                                    *b = limit;
                                    rem += avg - room;
                                }
                            }
                            excess = rem;
                        } else {
                            let step = (256 / excess).max(1) as usize;
                            let mut offset = 0usize;
                            while excess > 0 {
                                let mut i = offset;
                                while i < 256 && excess > 0 {
                                    if hist[i] < limit {
                                        hist[i] += 1;
                                        excess -= 1;
                                    }
                                    i += step;
                                }
                                offset = (offset + 1) % step;
                            }
                        }
                    }
                }
                let denom = u128::from(tile_pixels);
                let half = denom / 2;
                let mut cdf = 0u64;
                let off = (gy * eff_tx + gx) * 256;
                for v in 0..256 {
                    cdf += hist[v];
                    luts[off + v] = ((u128::from(cdf) * 255 + half) / denom).min(255) as u8;
                }
            }
        }

        let mut out = Mat::try_new(src.rows, src.cols, 1).unwrap();
        let max_gx = (eff_tx - 1) as f64;
        let max_gy = (eff_ty - 1) as f64;
        for y in 0..rows {
            let gy_f =
                (((y as f64) + 0.5) * (eff_ty as f64) / (rows as f64) - 0.5).clamp(0.0, max_gy);
            let gy0 = gy_f.floor() as usize;
            let gy1 = (gy0 + 1).min(eff_ty - 1);
            let wy = gy_f - gy0 as f64;
            let srow = src.row_bytes(y as i32);
            let drow = out.row_bytes_mut(y as i32);
            for x in 0..cols {
                let gx_f =
                    (((x as f64) + 0.5) * (eff_tx as f64) / (cols as f64) - 0.5).clamp(0.0, max_gx);
                let gx0 = gx_f.floor() as usize;
                let gx1 = (gx0 + 1).min(eff_tx - 1);
                let wx = gx_f - gx0 as f64;
                let v = usize::from(srow[x]);
                let c00 = f64::from(luts[(gy0 * eff_tx + gx0) * 256 + v]);
                let c01 = f64::from(luts[(gy0 * eff_tx + gx1) * 256 + v]);
                let c10 = f64::from(luts[(gy1 * eff_tx + gx0) * 256 + v]);
                let c11 = f64::from(luts[(gy1 * eff_tx + gx1) * 256 + v]);
                let top = c00 * (1.0 - wx) + c01 * wx;
                let bot = c10 * (1.0 - wx) + c11 * wx;
                drow[x] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    let strided = make_strided_u8(53, 71, 1, 13);
    for grid in [(1, 1), (3, 5), (8, 8), (1, 7), (7, 1)] {
        for clip in [0.0f32, 2.5, 4.0] {
            clahe_into(&strided, &mut dst, clip, grid, &mut scratch).unwrap();
            let expected = ref_clahe_f64(&strided, clip, grid);
            let diff = max_abs_diff(&dst, &expected);
            if grid == (1, 1) {
                assert_eq!(diff, 0, "CLAHE (1,1) clip={clip} must be 0 LSB exact");
            } else {
                assert!(
                    diff <= 1,
                    "CLAHE grid={grid:?} clip={clip} exceeded 1 LSB: max_abs_diff={diff}"
                );
            }
        }
    }

    // Wide image (`cols = 2100 > 2048`) exercises multi-block stack horizontal table path.
    let wide = make_strided_u8(17, 2100, 1, 9);
    clahe_into(&wide, &mut dst, 2.5, (8, 4), &mut scratch).unwrap();
    let expected_wide = ref_clahe_f64(&wide, 2.5, (8, 4));
    assert!(
        max_abs_diff(&dst, &expected_wide) <= 1,
        "CLAHE wide 2100px row exceeded 1 LSB"
    );
}

#[test]
fn gaussian_blur_tiered_ring_boundaries_and_sliding_window_exact() {
    let mut dst = Mat::empty();
    let mut scratch = ScratchBuf::new();

    // Cover every ring-buffer tier boundary (1024, 2048, 4096, 8192) and tiny heights (1..=7)
    // for both Size3 and Size5 against exact two-pass integer binomial reference.
    for &(rows, cols) in &[
        (1, 1024),
        (2, 1025),
        (3, 2048),
        (4, 2049),
        (5, 4096),
        (6, 4097),
        (7, 8192),
        (5, 8193),
    ] {
        let src = make_strided_u8(rows, cols, 1, 7);
        for (kernel, weights, bias, shift) in [
            (BlurKernel::Size3, &[1u32, 2, 1][..], 2u32, 2u32),
            (BlurKernel::Size5, &[1u32, 4, 6, 4, 1][..], 8u32, 4u32),
        ] {
            let rad = (weights.len() / 2) as i32;
            gaussian_blur_into(&src, &mut dst, kernel, &mut scratch).unwrap();
            let mut tmp = vec![vec![0u8; cols as usize]; rows as usize];
            for r in 0..rows {
                let srow = src.row_bytes(r);
                for c in 0..cols {
                    let mut acc = 0u32;
                    for (wi, &w) in weights.iter().enumerate() {
                        let sc = (c + wi as i32 - rad).clamp(0, cols - 1) as usize;
                        acc += w * u32::from(srow[sc]);
                    }
                    tmp[r as usize][c as usize] = ((acc + bias) >> shift) as u8;
                }
            }
            for r in 0..rows {
                let drow = dst.row_bytes(r);
                for c in [
                    0usize,
                    1,
                    2,
                    (cols as usize) / 2,
                    cols as usize - 2,
                    cols as usize - 1,
                ] {
                    let mut acc = 0u32;
                    for (wi, &w) in weights.iter().enumerate() {
                        let sr = (r + wi as i32 - rad).clamp(0, rows - 1) as usize;
                        acc += w * u32::from(tmp[sr][c]);
                    }
                    assert_eq!(
                        drow[c],
                        ((acc + bias) >> shift) as u8,
                        "gaussian {kernel:?} tier mismatch {rows}x{cols} at ({r},{c})"
                    );
                }
            }
        }
    }
}
