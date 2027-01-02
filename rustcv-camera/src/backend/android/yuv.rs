//! Pure-Rust Android `YUV_420_888` to packed `NV12` converter.
//!
//! Compiled under `#[cfg(any(target_os = "android", test))]` so unit tests and Miri
//! strict-provenance checks verify every plane layout (planar, semi-planar, arbitrary
//! pixel stride, row padding, odd dimensions, error safety, and capacity reuse) on all hosts.

use crate::config::FrameDecodeLimits;
use crate::error::{CameraError, Result};

/// Return the canonical packed NV12 row stride in bytes for `width` pixels.
///
/// Even widths use `width`; odd widths round up to the next even byte count (`width + 1`)
/// so every interleaved `(U, V)` chroma row fits within `nv12_row_stride(width)` bytes,
/// matching [`crate::decode`]'s NV12 validator.
#[inline]
pub const fn nv12_row_stride(width: u32) -> usize {
    (width as usize).div_ceil(2) * 2
}

/// Pack an Android `AIMAGE_FORMAT_YUV_420_888` three-plane image into canonical `NV12` bytes.
///
/// - Handles planar (`pixel_stride == 1`), semi-planar (`pixel_stride == 2`, both NV12 and NV21
///   plane orderings), and arbitrary `pixel_stride >= 1`.
/// - Handles padded row strides and odd frame dimensions (`uv_w = ceil(w / 2)`,
///   `uv_h = ceil(h / 2)`, output row stride `nv12_row_stride(width)`).
/// - Validates all plane bounds, integer overflow, and [`FrameDecodeLimits`] **before**
///   mutating `dst` (strong exception safety: on `Err`, `dst` is left completely untouched).
/// - Reuses `dst`'s existing heap capacity with zero allocations in steady state.
#[allow(clippy::too_many_arguments)]
pub fn pack_yuv420_888_to_nv12(
    y_plane: &[u8],
    y_row_stride: usize,
    u_plane: &[u8],
    u_row_stride: usize,
    u_pixel_stride: usize,
    v_plane: &[u8],
    v_row_stride: usize,
    v_pixel_stride: usize,
    width: u32,
    height: u32,
    dst: &mut Vec<u8>,
    limits: FrameDecodeLimits,
) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(CameraError::DecodeError(format!(
            "YUV_420_888 frame has zero dimension ({width}x{height})"
        )));
    }
    if width > limits.max_width || height > limits.max_height {
        return Err(CameraError::DecodeError(format!(
            "YUV_420_888 dimensions {width}x{height} exceed FrameDecodeLimits ({}x{})",
            limits.max_width, limits.max_height
        )));
    }
    if u_pixel_stride == 0 || v_pixel_stride == 0 {
        return Err(CameraError::DecodeError(format!(
            "YUV_420_888 chroma pixel stride must be >= 1 (u={u_pixel_stride}, v={v_pixel_stride})"
        )));
    }

    let w = usize::try_from(width)
        .map_err(|_| CameraError::DecodeError("YUV_420_888 width overflow".to_string()))?;
    let h = usize::try_from(height)
        .map_err(|_| CameraError::DecodeError("YUV_420_888 height overflow".to_string()))?;

    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    let dst_stride = uv_w
        .checked_mul(2)
        .ok_or_else(|| CameraError::DecodeError("NV12 row stride overflow".to_string()))?;
    let y_dst_bytes = dst_stride
        .checked_mul(h)
        .ok_or_else(|| CameraError::DecodeError("NV12 Y plane size overflow".to_string()))?;
    let uv_dst_bytes = dst_stride
        .checked_mul(uv_h)
        .ok_or_else(|| CameraError::DecodeError("NV12 UV plane size overflow".to_string()))?;
    let total_bytes = y_dst_bytes
        .checked_add(uv_dst_bytes)
        .ok_or_else(|| CameraError::DecodeError("NV12 total buffer size overflow".to_string()))?;

    if total_bytes > limits.max_output_bytes {
        return Err(CameraError::DecodeError(format!(
            "NV12 output size {total_bytes} bytes exceeds FrameDecodeLimits max_output_bytes ({})",
            limits.max_output_bytes
        )));
    }

    // Validate Y plane stride and minimum length (allowing unpadded trailing row).
    if y_row_stride < w {
        return Err(CameraError::DecodeError(format!(
            "YUV_420_888 Y row stride {y_row_stride} < width {w}"
        )));
    }
    let y_min_len = (h - 1)
        .checked_mul(y_row_stride)
        .and_then(|v| v.checked_add(w))
        .ok_or_else(|| CameraError::DecodeError("YUV_420_888 Y stride overflow".to_string()))?;
    if y_plane.len() < y_min_len {
        return Err(CameraError::DecodeError(format!(
            "YUV_420_888 Y plane too short ({} < {y_min_len} bytes)",
            y_plane.len()
        )));
    }

    // Validate U and V plane strides and minimum lengths.
    validate_chroma_plane("U", u_plane.len(), uv_w, uv_h, u_row_stride, u_pixel_stride)?;
    validate_chroma_plane("V", v_plane.len(), uv_w, uv_h, v_row_stride, v_pixel_stride)?;

    // Strong exception safety: perform fallible reservation BEFORE clearing or mutating `dst`.
    if dst.capacity() < total_bytes {
        let additional = total_bytes - dst.len();
        dst.try_reserve_exact(additional)
            .map_err(|_| CameraError::BufferAllocationFailed)?;
    }

    dst.clear();
    dst.resize(total_bytes, 0);

    // 1. Copy Y luma rows (and zero any odd-width trailing pad byte).
    let (dst_y, dst_uv) = dst.split_at_mut(y_dst_bytes);
    if y_row_stride == dst_stride && w == dst_stride {
        dst_y.copy_from_slice(&y_plane[..y_dst_bytes]);
    } else {
        for row in 0..h {
            let src_start = row * y_row_stride;
            let dst_start = row * dst_stride;
            dst_y[dst_start..dst_start + w].copy_from_slice(&y_plane[src_start..src_start + w]);
            if dst_stride > w {
                dst_y[dst_start + w] = 0;
            }
        }
    }

    // 2. Pack U and V chroma samples into interleaved NV12 [U0, V0, U1, V1, ...] rows.
    if u_pixel_stride == 1 && v_pixel_stride == 1 {
        // Planar YUV420 (I420 / YV12) fast path.
        for row in 0..uv_h {
            let u_row = &u_plane[row * u_row_stride..row * u_row_stride + uv_w];
            let v_row = &v_plane[row * v_row_stride..row * v_row_stride + uv_w];
            let out_row = &mut dst_uv[row * dst_stride..row * dst_stride + dst_stride];
            for col in 0..uv_w {
                out_row[col * 2] = u_row[col];
                out_row[col * 2 + 1] = v_row[col];
            }
        }
    } else if u_pixel_stride == 2 && v_pixel_stride == 2 {
        // Semi-planar (NV12 / NV21) fast path: reads U at 2*c and V at 2*c regardless of
        // whether the hardware backing plane is UV (NV12) or VU (NV21).
        let span = (uv_w - 1) * 2 + 1;
        for row in 0..uv_h {
            let u_row = &u_plane[row * u_row_stride..row * u_row_stride + span];
            let v_row = &v_plane[row * v_row_stride..row * v_row_stride + span];
            let out_row = &mut dst_uv[row * dst_stride..row * dst_stride + dst_stride];
            for col in 0..uv_w {
                let idx = col * 2;
                out_row[idx] = u_row[idx];
                out_row[idx + 1] = v_row[idx];
            }
        }
    } else {
        // General arbitrary pixel-stride path.
        for row in 0..uv_h {
            let u_base = row * u_row_stride;
            let v_base = row * v_row_stride;
            let out_row = &mut dst_uv[row * dst_stride..row * dst_stride + dst_stride];
            for col in 0..uv_w {
                out_row[col * 2] = u_plane[u_base + col * u_pixel_stride];
                out_row[col * 2 + 1] = v_plane[v_base + col * v_pixel_stride];
            }
        }
    }

    Ok(())
}

/// Validate a chroma plane's row stride, pixel stride, and minimum required buffer length.
fn validate_chroma_plane(
    label: &str,
    plane_len: usize,
    uv_w: usize,
    uv_h: usize,
    row_stride: usize,
    pixel_stride: usize,
) -> Result<()> {
    let min_row_span = (uv_w - 1)
        .checked_mul(pixel_stride)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            CameraError::DecodeError(format!("YUV_420_888 {label} pixel stride overflow"))
        })?;
    if row_stride < min_row_span {
        return Err(CameraError::DecodeError(format!(
            "YUV_420_888 {label} row stride {row_stride} < required span {min_row_span}"
        )));
    }
    let min_len = (uv_h - 1)
        .checked_mul(row_stride)
        .and_then(|v| v.checked_add(min_row_span))
        .ok_or_else(|| {
            CameraError::DecodeError(format!("YUV_420_888 {label} plane size overflow"))
        })?;
    if plane_len < min_len {
        return Err(CameraError::DecodeError(format!(
            "YUV_420_888 {label} plane too short ({plane_len} < {min_len} bytes)"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode_frame_with_limits;
    use crate::frame::Frame;
    use crate::mat::Mat;
    use crate::pixel_format::PixelFormat;

    #[test]
    fn packs_planar_pixel_stride_1_with_row_padding() {
        let width = 4u32;
        let height = 4u32;
        let y_stride = 6usize; // 2 bytes padding per row
        let mut y = vec![0xFFu8; y_stride * height as usize];
        for r in 0..4 {
            for c in 0..4 {
                y[r * y_stride + c] = (r * 10 + c) as u8;
            }
        }
        let u_stride = 5usize;
        let mut u = vec![0xEEu8; u_stride * 2];
        let v_stride = 4usize;
        let mut v = vec![0xDDu8; v_stride * 2];
        for r in 0..2 {
            for c in 0..2 {
                u[r * u_stride + c] = (100 + r * 2 + c) as u8;
                v[r * v_stride + c] = (200 + r * 2 + c) as u8;
            }
        }

        let mut dst = Vec::new();
        pack_yuv420_888_to_nv12(
            &y,
            y_stride,
            &u,
            u_stride,
            1,
            &v,
            v_stride,
            1,
            width,
            height,
            &mut dst,
            FrameDecodeLimits::default(),
        )
        .expect("planar pack succeeds");

        assert_eq!(dst.len(), 4 * 4 + 4 * 2);
        // Verify Y plane
        for r in 0..4 {
            for c in 0..4 {
                assert_eq!(dst[r * 4 + c], (r * 10 + c) as u8);
            }
        }
        // Verify interleaved UV plane
        let uv = &dst[16..];
        assert_eq!(uv, &[100, 200, 101, 201, 102, 202, 103, 203]);
    }

    #[test]
    fn packs_semi_planar_pixel_stride_2_both_nv12_and_nv21_layouts() {
        let width = 4u32;
        let height = 2u32;
        let y = vec![16u8, 32, 48, 64, 80, 96, 112, 128];
        // Simulate Android NV21 backing buffer where V comes before U at pixel_stride=2
        // Row 0: [V0, U0, V1, U1, pad, pad]
        let shared = [210u8, 110, 211, 111, 0xAA, 0xBB];
        let v_plane = &shared[0..];
        let u_plane = &shared[1..]; // starts at U0, ends at U1 (only 3 bytes needed!)

        let mut dst = Vec::new();
        pack_yuv420_888_to_nv12(
            &y,
            4,
            u_plane,
            6,
            2,
            v_plane,
            6,
            2,
            width,
            height,
            &mut dst,
            FrameDecodeLimits::default(),
        )
        .expect("semi-planar NV21->NV12 pack succeeds");

        assert_eq!(&dst[..8], &y[..]);
        assert_eq!(&dst[8..], &[110, 210, 111, 211]);

        // Verify output decodes cleanly through rustcv-camera's NV12 decoder!
        let frame = Frame::from_slice(
            &dst,
            width,
            height,
            nv12_row_stride(width),
            PixelFormat::Nv12,
            1,
            0,
        );
        let mut mat = Mat::new();
        decode_frame_with_limits(&frame, &mut mat, FrameDecodeLimits::default(), None)
            .expect("packed NV12 decodes cleanly");
        assert_eq!((mat.cols(), mat.rows()), (4, 2));
    }

    #[test]
    fn packs_arbitrary_pixel_stride_3_and_odd_dimensions() {
        let width = 5u32;
        let height = 3u32;
        let stride = nv12_row_stride(width);
        assert_eq!(stride, 6);

        let y: Vec<u8> = (0u8..15).collect();
        // uv_w = 3, uv_h = 2; pixel_stride = 3 -> min row span = (3 - 1) * 3 + 1 = 7
        let u_row_stride = 8usize;
        let v_row_stride = 9usize;
        let mut u = vec![0u8; u_row_stride * 2];
        let mut v = vec![0u8; v_row_stride * 2];
        for r in 0..2 {
            for c in 0..3 {
                u[r * u_row_stride + c * 3] = (10 + r * 3 + c) as u8;
                v[r * v_row_stride + c * 3] = (50 + r * 3 + c) as u8;
            }
        }

        let mut dst = Vec::new();
        pack_yuv420_888_to_nv12(
            &y,
            5,
            &u,
            u_row_stride,
            3,
            &v,
            v_row_stride,
            3,
            width,
            height,
            &mut dst,
            FrameDecodeLimits::default(),
        )
        .expect("odd dimensions + pixel_stride=3 succeeds");

        // Total = stride * (height + uv_h) = 6 * (3 + 2) = 30
        assert_eq!(dst.len(), 30);
        assert_eq!(&dst[0..5], &[0, 1, 2, 3, 4]);
        assert_eq!(dst[5], 0); // trailing pad byte zeroed
        assert_eq!(&dst[6..11], &[5, 6, 7, 8, 9]);
        assert_eq!(&dst[12..17], &[10, 11, 12, 13, 14]);
        assert_eq!(&dst[18..24], &[10, 50, 11, 51, 12, 52]);
        assert_eq!(&dst[24..30], &[13, 53, 14, 54, 15, 55]);

        // Odd-dimension packed NV12 decodes cleanly with explicit stride!
        let frame = Frame::from_slice(&dst, width, height, stride, PixelFormat::Nv12, 2, 0);
        let mut mat = Mat::new();
        decode_frame_with_limits(&frame, &mut mat, FrameDecodeLimits::default(), None)
            .expect("odd-dimension NV12 decodes cleanly");
        assert_eq!((mat.cols(), mat.rows()), (5, 3));
    }

    #[test]
    fn rejects_invalid_inputs_and_preserves_dst_on_error() {
        let sentinel = vec![0xA5u8; 7];
        let mut dst = sentinel.clone();
        let limits = FrameDecodeLimits::default()
            .with_max_dimensions(64, 64)
            .with_max_output_bytes(1024);

        // Zero width / height
        assert!(pack_yuv420_888_to_nv12(
            &[0; 16], 4, &[0; 4], 2, 1, &[0; 4], 2, 1, 0, 4, &mut dst, limits
        )
        .is_err());
        assert_eq!(dst, sentinel);

        // Zero pixel stride
        assert!(pack_yuv420_888_to_nv12(
            &[0; 16], 4, &[0; 4], 2, 0, &[0; 4], 2, 1, 4, 4, &mut dst, limits
        )
        .is_err());
        assert_eq!(dst, sentinel);

        // Truncated Y / U / V planes
        assert!(pack_yuv420_888_to_nv12(
            &[0; 15], 4, &[0; 4], 2, 1, &[0; 4], 2, 1, 4, 4, &mut dst, limits
        )
        .is_err());
        assert_eq!(dst, sentinel);
        assert!(pack_yuv420_888_to_nv12(
            &[0; 16], 4, &[0; 3], 2, 1, &[0; 4], 2, 1, 4, 4, &mut dst, limits
        )
        .is_err());
        assert_eq!(dst, sentinel);
        assert!(pack_yuv420_888_to_nv12(
            &[0; 16], 4, &[0; 4], 2, 1, &[0; 3], 2, 1, 4, 4, &mut dst, limits
        )
        .is_err());
        assert_eq!(dst, sentinel);

        // Exceeds FrameDecodeLimits max_width / max_output_bytes
        let tight = FrameDecodeLimits::default()
            .with_max_dimensions(2, 2)
            .with_max_output_bytes(1024);
        assert!(pack_yuv420_888_to_nv12(
            &[0; 16], 4, &[0; 4], 2, 1, &[0; 4], 2, 1, 4, 4, &mut dst, tight
        )
        .is_err());
        assert_eq!(dst, sentinel);

        let tight_bytes = FrameDecodeLimits::default().with_max_output_bytes(23);
        assert!(pack_yuv420_888_to_nv12(
            &[0; 16],
            4,
            &[0; 4],
            2,
            1,
            &[0; 4],
            2,
            1,
            4,
            4,
            &mut dst,
            tight_bytes
        )
        .is_err());
        assert_eq!(dst, sentinel);
    }

    #[test]
    fn reuses_dst_capacity_without_reallocating_in_steady_state() {
        let y = vec![128u8; 8 * 8];
        let u = vec![64u8; 4 * 4];
        let v = vec![192u8; 4 * 4];
        let mut dst = Vec::with_capacity(8 * 8 * 3 / 2);
        let initial_ptr = dst.as_ptr();
        let initial_cap = dst.capacity();

        for _ in 0..5 {
            pack_yuv420_888_to_nv12(
                &y,
                8,
                &u,
                4,
                1,
                &v,
                4,
                1,
                8,
                8,
                &mut dst,
                FrameDecodeLimits::default(),
            )
            .expect("steady-state pack succeeds");
            assert_eq!(dst.as_ptr(), initial_ptr);
            assert_eq!(dst.capacity(), initial_cap);
            assert_eq!(dst.len(), 96);
        }
    }
}
