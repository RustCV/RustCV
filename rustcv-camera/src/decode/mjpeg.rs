//! MJPEG validation, working-set accounting, and `zune-jpeg` / `turbojpeg` decoding.

use crate::config::FrameDecodeLimits;
use crate::error::{CameraError, Result};
use crate::mat::Mat;

use super::validate_dims_and_limits;
#[cfg(not(feature = "turbojpeg"))]
use super::yuv_rgb::rgb_to_bgr;

/// Maximum progressive/multi-scan SOS segments allowed by the TurboJPEG path to prevent
/// scan-flood DoS and mirror `zune-jpeg` strictness.
#[cfg(feature = "turbojpeg")]
const MAX_TURBOJPEG_SCANS: usize = 64;

/// Validate JPEG framing (`SOI`, bounded `SOS` scans, `0xFF 0x00` stuffing, `RST0..=RST7`,
/// and `EOI`) before invoking `libjpeg-turbo`, which otherwise emits non-fatal warnings and
/// produces partial output on truncated scans or unbounded progressive streams.
/// Trailing UVC DMA padding or ring-buffer bytes after `EOI` are ignored.
#[cfg(feature = "turbojpeg")]
fn validate_jpeg_stream_for_turbojpeg(src: &[u8]) -> Result<()> {
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return Err(CameraError::DecodeError(
            "invalid JPEG stream: missing SOI marker".into(),
        ));
    }

    let mut pos = 2usize;
    let mut sos_count = 0usize;
    let mut pending_marker: Option<u8> = None;

    loop {
        let marker = if let Some(m) = pending_marker.take() {
            m
        } else {
            if pos >= src.len() || src[pos] != 0xFF {
                return Err(CameraError::DecodeError(
                    "invalid JPEG stream: expected marker prefix 0xFF".into(),
                ));
            }
            while pos < src.len() && src[pos] == 0xFF {
                pos += 1;
            }
            if pos >= src.len() {
                return Err(CameraError::DecodeError(
                    "truncated JPEG stream: trailing 0xFF marker prefix".into(),
                ));
            }
            let m = src[pos];
            pos += 1;
            m
        };

        match marker {
            // EOI: stream complete; ignore trailing UVC/DMA padding after EOI.
            0xD9 => {
                if sos_count == 0 {
                    return Err(CameraError::DecodeError(
                        "invalid JPEG stream: missing SOS scan".into(),
                    ));
                }
                return Ok(());
            }
            // Standalone markers without a length payload (TEM, RST0..=RST7).
            0x01 | 0xD0..=0xD7 => continue,
            // Stuffed byte or unexpected SOI outside offset 0.
            0x00 | 0xD8 => {
                return Err(CameraError::DecodeError(format!(
                    "invalid JPEG marker 0xFF{marker:02X} outside entropy scan"
                )));
            }
            // SOS: Start of Scan header followed by entropy-coded data.
            0xDA => {
                if pos + 2 > src.len() {
                    return Err(CameraError::DecodeError(
                        "truncated JPEG SOS marker segment".into(),
                    ));
                }
                let seg_len = u16::from_be_bytes([src[pos], src[pos + 1]]) as usize;
                if seg_len < 2 || pos + seg_len > src.len() {
                    return Err(CameraError::DecodeError(
                        "invalid JPEG SOS marker segment length".into(),
                    ));
                }
                pos += seg_len;

                sos_count += 1;
                if sos_count > MAX_TURBOJPEG_SCANS {
                    return Err(CameraError::DecodeError(format!(
                        "JPEG scan count exceeds maximum limit ({MAX_TURBOJPEG_SCANS})"
                    )));
                }

                // Scan entropy-coded data until the next non-stuffed, non-RST marker.
                while let Some(rel) = src[pos..].iter().position(|&b| b == 0xFF) {
                    pos += rel;
                    if pos + 1 >= src.len() {
                        return Err(CameraError::DecodeError(
                            "truncated JPEG stream: trailing 0xFF in scan data".into(),
                        ));
                    }
                    if src[pos + 1] == 0x00 {
                        // Byte-stuffed 0xFF inside entropy-coded data.
                        pos += 2;
                        continue;
                    }
                    while pos < src.len() && src[pos] == 0xFF {
                        pos += 1;
                    }
                    if pos >= src.len() {
                        return Err(CameraError::DecodeError(
                            "truncated JPEG stream: trailing 0xFF fill in scan data".into(),
                        ));
                    }
                    let next_marker = src[pos];
                    pos += 1;
                    if (0xD0..=0xD7).contains(&next_marker) {
                        // Restart marker inside entropy scan; scan continues.
                        continue;
                    }
                    pending_marker = Some(next_marker);
                    break;
                }
                if pending_marker.is_none() {
                    return Err(CameraError::DecodeError(
                        "truncated JPEG stream: missing EOI marker".into(),
                    ));
                }
            }
            // Variable-length marker segment.
            _ => {
                if pos + 2 > src.len() {
                    return Err(CameraError::DecodeError(
                        "truncated JPEG marker segment".into(),
                    ));
                }
                let seg_len = u16::from_be_bytes([src[pos], src[pos + 1]]) as usize;
                if seg_len < 2 || pos + seg_len > src.len() {
                    return Err(CameraError::DecodeError(
                        "invalid JPEG marker segment length".into(),
                    ));
                }
                pos += seg_len;
            }
        }
    }
}

/// Convert Adobe-inverted CMYK (`[C, M, Y, K]` from `libjpeg-turbo`) to packed BGR24 (`[B, G, R]`).
#[cfg(feature = "turbojpeg")]
fn cmyk_to_bgr(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        let k = u16::from(s[3]);
        d[0] = ((u16::from(s[2]) * k + 127) / 255) as u8;
        d[1] = ((u16::from(s[1]) * k + 127) / 255) as u8;
        d[2] = ((u16::from(s[0]) * k + 127) / 255) as u8;
    }
}

/// Decode MJPEG data to BGR using TurboJPEG (SIMD-accelerated).
///
/// Decompresses into a reusable staging buffer before touching `mat` so truncated/corrupt scans
/// or OOM errors leave `mat` (pixels, dimensions, channels, and backing capacity) completely
/// intact, and converts CMYK/YCCK JPEGs via `TJPixelFormat::CMYK` -> BGR24.
#[cfg(feature = "turbojpeg")]
pub(super) fn decode_mjpeg(
    src: &[u8],
    mat: &mut Mat,
    limits: FrameDecodeLimits,
    decompressor: Option<&mut turbojpeg::Decompressor>,
    scratch_opt: Option<&mut Vec<u8>>,
) -> Result<()> {
    use turbojpeg::{
        Colorspace as TJColorspace, Decompressor, Image, PixelFormat as TJPixelFormat,
    };

    validate_jpeg_stream_for_turbojpeg(src)?;

    if !has_eoi_after_sos(src) {
        return Err(CameraError::DecodeError(
            "JPEG stream missing EOI marker after SOS scan header".to_string(),
        ));
    }

    let mut owned_decompressor;
    let dec = match decompressor {
        Some(d) => d,
        None => {
            owned_decompressor = Decompressor::new()
                .map_err(|e| CameraError::DecodeError(format!("turbojpeg init: {}", e)))?;
            &mut owned_decompressor
        }
    };

    let header = dec
        .read_header(src)
        .map_err(|e| CameraError::DecodeError(format!("JPEG header: {}", e)))?;

    let w = u32::try_from(header.width).map_err(|_| {
        CameraError::DecodeError(format!("JPEG width exceeds u32::MAX: {}", header.width))
    })?;
    let h = u32::try_from(header.height).map_err(|_| {
        CameraError::DecodeError(format!("JPEG height exceeds u32::MAX: {}", header.height))
    })?;
    let (width, height) = validate_dims_and_limits(w, h, limits)?;

    let is_cmyk = matches!(header.colorspace, TJColorspace::CMYK | TJColorspace::YCCK);
    let (scratch_pitch, scratch_len) =
        validate_turbojpeg_working_set(src, width, height, is_cmyk, limits)?;
    let tj_format = if is_cmyk {
        TJPixelFormat::CMYK
    } else {
        TJPixelFormat::BGR
    };

    if let Some(scratch) = scratch_opt {
        let mut stage = ScratchStageGuard::new(scratch);
        try_resize_vec(&mut stage.buf, scratch_len)?;
        let image = Image {
            pixels: &mut stage.buf[..scratch_len],
            width: header.width,
            pitch: scratch_pitch,
            height: header.height,
            format: tj_format,
        };
        dec.decompress(src, image)
            .map_err(|e| CameraError::DecodeError(format!("JPEG decompress: {}", e)))?;
        stage.commit();
        drop(stage);

        mat.try_resize(h, w, 3)?;
        if is_cmyk {
            cmyk_to_bgr(&scratch[..scratch_len], mat.data_mut());
        } else {
            mat.data_mut().copy_from_slice(&scratch[..scratch_len]);
        }
    } else {
        let mut stage = ScratchStageGuard::new(&mut mat.scratch);
        try_resize_vec(&mut stage.buf, scratch_len)?;
        let image = Image {
            pixels: &mut stage.buf[..scratch_len],
            width: header.width,
            pitch: scratch_pitch,
            height: header.height,
            format: tj_format,
        };
        dec.decompress(src, image)
            .map_err(|e| CameraError::DecodeError(format!("JPEG decompress: {}", e)))?;
        stage.commit();
        drop(stage);

        mat.try_resize(h, w, 3)?;
        if is_cmyk {
            cmyk_to_bgr(&mat.scratch[..scratch_len], &mut mat.data);
        } else {
            mat.data.copy_from_slice(&mat.scratch[..scratch_len]);
        }
    }

    Ok(())
}

/// Lightweight O(N_input) pre-check verifying that `src` contains a valid `SOS` (`0xFF 0xDA`)
/// header followed by at least one scan byte and an `EOI` (`0xFF 0xD9`) marker.
///
/// Walking markers up to `SOS` prevents an `EOI` inside an embedded APP1/EXIF thumbnail
/// from satisfying the check, and rejects truncated header-only frames before allocating a
/// large `W × H × 3` staging buffer.
pub(super) fn has_eoi_after_sos(src: &[u8]) -> bool {
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return false;
    }
    let mut i = 2usize;
    while i < src.len() {
        if src[i] != 0xFF {
            return false;
        }
        while i < src.len() && src[i] == 0xFF {
            i += 1;
        }
        if i >= src.len() {
            return false;
        }
        let marker = src[i];
        i += 1;

        match marker {
            // Stuffed zero byte, TEM, RST0..RST7, SOI have no length payload.
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            // EOI before SOS means no scan data exists.
            0xD9 => return false,
            _ => {
                if i + 2 > src.len() {
                    return false;
                }
                let seg_len = u16::from_be_bytes([src[i], src[i + 1]]) as usize;
                if seg_len < 2 || i + seg_len > src.len() {
                    return false;
                }
                i += seg_len;
                if marker == 0xDA {
                    // Require at least 1 scan byte before the EOI marker (`0xFF 0xD9`).
                    return src[i..]
                        .windows(2)
                        .position(|w| w == [0xFF, 0xD9])
                        .is_some_and(|pos| pos > 0);
                }
            }
        }
    }
    false
}

pub(super) fn try_resize_vec(buf: &mut Vec<u8>, needed: usize) -> Result<()> {
    if needed > isize::MAX as usize {
        return Err(CameraError::DecodeError(format!(
            "JPEG staging buffer size {needed} exceeds address space limit"
        )));
    }
    if needed > buf.capacity() {
        let additional = needed - buf.len();
        buf.try_reserve_exact(additional).map_err(|_| {
            CameraError::DecodeError(format!(
                "failed to allocate {needed} bytes for JPEG staging buffer"
            ))
        })?;
    }
    if buf.len() != needed {
        buf.resize(needed, 0);
    }
    Ok(())
}

/// RAII staging guard for a reusable MJPEG scratch buffer (`Camera::mjpeg_scratch` or `Mat::scratch`).
///
/// Records the slot's prior capacity before decoding:
/// - If decoding succeeds and [`Self::commit`] is called, the buffer (including any growth) is
///   restored to `slot` for zero-allocation steady-state reuse.
/// - If decoding fails or unwinds without `commit()`, any capacity grown specifically for the
///   rejected frame is discarded (`Vec::new()` when `prev_cap == 0`, or `shrink_to(prev_cap)`
///   when pre-warmed) so a single corrupt frame cannot permanently pin up to `max_output_bytes`.
pub(super) struct ScratchStageGuard<'a> {
    slot: &'a mut Vec<u8>,
    pub(super) buf: Vec<u8>,
    prev_cap: usize,
    committed: bool,
}

impl<'a> ScratchStageGuard<'a> {
    pub(super) fn new(slot: &'a mut Vec<u8>) -> Self {
        let buf = std::mem::take(slot);
        let prev_cap = buf.capacity();
        Self {
            slot,
            buf,
            prev_cap,
            committed: false,
        }
    }

    pub(super) fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for ScratchStageGuard<'_> {
    fn drop(&mut self) {
        if self.committed || self.buf.capacity() <= self.prev_cap {
            *self.slot = std::mem::take(&mut self.buf);
        } else if self.prev_cap == 0 {
            *self.slot = Vec::new();
        } else {
            self.buf.clear();
            self.buf.shrink_to(self.prev_cap);
            *self.slot = std::mem::take(&mut self.buf);
        }
    }
}

/// Parsed JPEG `SOF` + first `SOS` metadata used for pre-decode working-set accounting.
struct JpegScanHeaderInfo {
    #[cfg_attr(not(feature = "turbojpeg"), allow(dead_code))]
    sof_marker: u8,
    sampling: Vec<(usize, usize)>,
    #[cfg_attr(not(feature = "turbojpeg"), allow(dead_code))]
    first_sos_components: Option<u8>,
}

/// Extract `SOF` marker, per-component `(h_samp, v_samp)` factors, and first `SOS` component
/// count (`Ns`) from `src`.
///
/// Shared by both `zune-jpeg` and `turbojpeg` working-set checks so progressive (`SOF2`) and
/// multi-scan baseline (`Ns < num_components`) DCT buffers are bounded before decompression.
fn parse_jpeg_scan_header_info(src: &[u8]) -> Option<JpegScanHeaderInfo> {
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    let mut sof_marker = None;
    let mut sampling: Option<Vec<(usize, usize)>> = None;
    let mut first_sos_components = None;

    while i < src.len() {
        if src[i] != 0xFF {
            break;
        }
        while i < src.len() && src[i] == 0xFF {
            i += 1;
        }
        if i >= src.len() {
            break;
        }
        let marker = src[i];
        i += 1;
        match marker {
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            0xD9 => break,
            _ => {
                if i + 2 > src.len() {
                    break;
                }
                let seg_len = u16::from_be_bytes([src[i], src[i + 1]]) as usize;
                if seg_len < 2 || i + seg_len > src.len() {
                    break;
                }
                let payload = &src[i + 2..i + seg_len];
                i += seg_len;
                let is_sof =
                    (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC);
                if is_sof && sampling.is_none() {
                    if payload.len() < 6 {
                        return None;
                    }
                    let ncomp = payload[5] as usize;
                    if ncomp == 0 || payload.len() < 6 + ncomp * 3 {
                        return None;
                    }
                    let mut factors = Vec::with_capacity(ncomp);
                    for c in 0..ncomp {
                        let hv = payload[6 + c * 3 + 1];
                        let hs = usize::from(hv >> 4);
                        let vs = usize::from(hv & 0x0F);
                        if hs == 0 || vs == 0 {
                            return None;
                        }
                        factors.push((hs, vs));
                    }
                    sof_marker = Some(marker);
                    sampling = Some(factors);
                } else if marker == 0xDA {
                    if !payload.is_empty() {
                        first_sos_components = Some(payload[0]);
                    }
                    break;
                }
            }
        }
    }

    Some(JpegScanHeaderInfo {
        sof_marker: sof_marker?,
        sampling: sampling?,
        first_sos_components,
    })
}

/// Validate `turbojpeg` staging-buffer and progressive/multi-scan `libjpeg-turbo` `JBLOCK`
/// (`i16[64]` = 128 B/block) working-set limits before allocating `scratch` or calling
/// `Decompressor::decompress()`.
///
/// Note: `turbojpeg 1.4.0`'s safe `Decompressor` wrapper does not expose `tj3Set`
/// (`TJPARAM_MAXMEMORY`/`TJPARAM_MAXPIXELS`) without breaking the public
/// `Option<&mut turbojpeg::Decompressor>` API, so this pre-decode check enforces exact
/// CMYK 4-bpp staging and MCU-rounded progressive/multi-scan coefficient caps upfront.
#[cfg(any(feature = "turbojpeg", test))]
pub(super) fn validate_turbojpeg_working_set(
    src: &[u8],
    width: usize,
    height: usize,
    is_cmyk: bool,
    limits: FrameDecodeLimits,
) -> Result<(usize, usize)> {
    let bpp = if is_cmyk { 4usize } else { 3usize };
    let scratch_pitch = width.checked_mul(bpp).ok_or_else(|| {
        CameraError::DecodeError(format!(
            "JPEG staging row stride overflow for {width}x{height} ({bpp} bpp)"
        ))
    })?;
    let scratch_len = height.checked_mul(scratch_pitch).ok_or_else(|| {
        CameraError::DecodeError(format!(
            "JPEG staging buffer size overflow for {width}x{height} ({bpp} bpp)"
        ))
    })?;
    if scratch_len > isize::MAX as usize {
        return Err(CameraError::DecodeError(format!(
            "JPEG staging buffer size {scratch_len} exceeds address space limit for {width}x{height}"
        )));
    }
    if scratch_len > limits.max_output_bytes {
        return Err(CameraError::DecodeError(format!(
            "JPEG staging buffer size ({scratch_len} bytes, {bpp} bpp) exceeds limit ({} bytes)",
            limits.max_output_bytes
        )));
    }

    if let Some(scan_info) = parse_jpeg_scan_header_info(src) {
        let is_progressive = matches!(scan_info.sof_marker, 0xC2 | 0xC6 | 0xCA | 0xCE);
        let is_multi_scan = !is_progressive
            && scan_info
                .first_sos_components
                .is_some_and(|ns| usize::from(ns) < scan_info.sampling.len());
        if is_progressive || is_multi_scan {
            let max_h = scan_info
                .sampling
                .iter()
                .map(|&(hs, _)| hs)
                .max()
                .unwrap_or(1)
                .max(1);
            let max_v = scan_info
                .sampling
                .iter()
                .map(|&(_, vs)| vs)
                .max()
                .unwrap_or(1)
                .max(1);
            let mcu_w = max_h.checked_mul(8).ok_or_else(|| {
                CameraError::DecodeError(format!("JPEG MCU width overflow for {width}x{height}"))
            })?;
            let mcu_h = max_v.checked_mul(8).ok_or_else(|| {
                CameraError::DecodeError(format!("JPEG MCU height overflow for {width}x{height}"))
            })?;
            let mcu_cols = width.div_ceil(mcu_w);
            let mcu_rows = height.div_ceil(mcu_h);

            // `libjpeg-turbo` allocates virtual `JBLOCK` (`short[64]` = 128 B/block) arrays.
            let bytes_per_jblock = 64 * std::mem::size_of::<i16>();
            let mut coeff_bytes = 0usize;
            for &(hs, vs) in &scan_info.sampling {
                let comp_blocks = mcu_cols
                    .checked_mul(hs)
                    .and_then(|v| v.checked_mul(mcu_rows))
                    .and_then(|v| v.checked_mul(vs))
                    .ok_or_else(|| {
                        CameraError::DecodeError(format!(
                            "JPEG JBLOCK count overflow for {width}x{height}"
                        ))
                    })?;
                let plane_bytes = comp_blocks.checked_mul(bytes_per_jblock).ok_or_else(|| {
                    CameraError::DecodeError(format!(
                        "JPEG JBLOCK plane size overflow for {width}x{height}"
                    ))
                })?;
                coeff_bytes = coeff_bytes.checked_add(plane_bytes).ok_or_else(|| {
                    CameraError::DecodeError(format!(
                        "JPEG JBLOCK working-set overflow for {width}x{height}"
                    ))
                })?;
            }

            let total_working_set = scratch_len.checked_add(coeff_bytes).ok_or_else(|| {
                CameraError::DecodeError(format!(
                    "turbojpeg working-set size overflow for {width}x{height}"
                ))
            })?;
            if total_working_set > limits.max_output_bytes {
                return Err(CameraError::DecodeError(format!(
                    "turbojpeg progressive/multi-scan working set ({total_working_set} bytes: \
                     {scratch_len} staging + {coeff_bytes} JBLOCK coefficients) exceeds limit ({} bytes)",
                    limits.max_output_bytes
                )));
            }
        }
    }

    Ok((scratch_pitch, scratch_len))
}

/// Extract `(h_samp, v_samp)` per component from the first JPEG `SOF` marker in `src`.
///
/// Used to compute exact MCU-rounded DCT coefficient working sets for progressive and
/// multi-scan baseline JPEGs before `zune-jpeg` allocates its internal coefficient planes.
#[cfg(not(feature = "turbojpeg"))]
fn parse_jpeg_sof_sampling(src: &[u8]) -> Option<Vec<(usize, usize)>> {
    parse_jpeg_scan_header_info(src).map(|info| info.sampling)
}

/// Compute `zune-jpeg`'s buffered DCT coefficient working-set size in bytes for progressive
/// or multi-scan baseline JPEGs, accounting for:
/// - MCU rounding (`mcu_cols * h_samp * 8` × `mcu_rows * v_samp * 8` per component),
/// - `i16` coefficients (128 B/block) + `nonzero: Vec<u64>` mask (8 B/block) = 136 B/block
///   for progressive (`SOF2`) scans, and
/// - `i32` coefficients (256 B/block) for multi-scan baseline/sequential (`SOF0`/`SOF1`) scans.
#[cfg(not(feature = "turbojpeg"))]
pub(super) fn estimate_zune_coeff_working_set_bytes(
    width: usize,
    height: usize,
    sampling: &[(usize, usize)],
    is_progressive: bool,
) -> Result<usize> {
    let max_h = sampling.iter().map(|&(hs, _)| hs).max().unwrap_or(1).max(1);
    let max_v = sampling.iter().map(|&(_, vs)| vs).max().unwrap_or(1).max(1);
    let mcu_w = max_h.checked_mul(8).ok_or_else(|| {
        CameraError::DecodeError(format!("JPEG MCU width overflow for {width}x{height}"))
    })?;
    let mcu_h = max_v.checked_mul(8).ok_or_else(|| {
        CameraError::DecodeError(format!("JPEG MCU height overflow for {width}x{height}"))
    })?;
    let mcu_cols = width.div_ceil(mcu_w);
    let mcu_rows = height.div_ceil(mcu_h);

    // Progressive: `Vec<i16>` (64 * 2 B) + `nonzero: Vec<u64>` (8 B per 8x8 block) = 136 B/block.
    // Multi-scan baseline: `Vec<i32>` (64 * 4 B) = 256 B/block.
    let bytes_per_block: usize = if is_progressive {
        64 * std::mem::size_of::<i16>() + std::mem::size_of::<u64>()
    } else {
        64 * std::mem::size_of::<i32>()
    };

    let mut total = 0usize;
    for &(hs, vs) in sampling {
        let comp_blocks = mcu_cols
            .checked_mul(hs)
            .and_then(|v| v.checked_mul(mcu_rows))
            .and_then(|v| v.checked_mul(vs))
            .ok_or_else(|| {
                CameraError::DecodeError(format!(
                    "JPEG MCU block count overflow for {width}x{height}"
                ))
            })?;
        let plane_bytes = comp_blocks.checked_mul(bytes_per_block).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "JPEG coefficient plane size overflow for {width}x{height}"
            ))
        })?;
        total = total.checked_add(plane_bytes).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "JPEG coefficient working-set overflow for {width}x{height}"
            ))
        })?;
    }
    Ok(total)
}

/// Decode on the calling thread, including when it belongs to a bounded RustCV pool.
/// Decodes into a reusable staging buffer via `JpegDecoder::decode_into` so steady-state
/// frames perform zero large heap allocations and truncated/corrupt scans leave `mat` untouched.
#[cfg(not(feature = "turbojpeg"))]
pub(super) fn decode_mjpeg(
    src: &[u8],
    mat: &mut Mat,
    limits: FrameDecodeLimits,
    scratch_opt: Option<&mut Vec<u8>>,
) -> Result<()> {
    use zune_jpeg::zune_core::{
        bytestream::ZCursor, colorspace::ColorSpace as JpegColorSpace, options::DecoderOptions,
    };
    use zune_jpeg::JpegDecoder;

    if !has_eoi_after_sos(src) {
        return Err(CameraError::DecodeError(
            "JPEG stream missing EOI marker after SOS scan header".to_string(),
        ));
    }

    // Start with RGB (supported for YCbCr, grayscale, RGB, and CMYK/YCCK inputs alike),
    // then upgrade YCbCr inputs to direct SIMD BGR output after parsing the header.
    let options = DecoderOptions::default()
        .set_num_threads(1)
        .set_max_width(limits.max_width as usize)
        .set_max_height(limits.max_height as usize)
        .set_strict_mode(true)
        .jpeg_set_out_colorspace(JpegColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(src), options);
    decoder
        .decode_headers()
        .map_err(|e| CameraError::DecodeError(format!("JPEG header: {e}")))?;
    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| CameraError::DecodeError("missing JPEG image info".into()))?;

    // JPEG stores both dimensions in 16-bit SOF fields.
    let (w, h) = (width as u32, height as u32);
    validate_dims_and_limits(w, h, limits)?;
    // validate_dims_and_limits checked the packed three-channel size for overflow.
    let expected = width * height * 3;

    // Progressive (SOF2) and multi-scan baseline JPEGs buffer full-image DCT coefficient planes
    // inside `zune-jpeg` in addition to the output buffer:
    // - Progressive: `i16` coefficients (128 B/block) + `nonzero: Vec<u64>` mask (8 B/block).
    // - Multi-scan baseline: `i32` coefficients (256 B/block).
    // Enforce the MCU-rounded working set against `limits.max_output_bytes` before decoding.
    let info = decoder
        .info()
        .ok_or_else(|| CameraError::DecodeError("missing JPEG image info".into()))?;
    let is_progressive = info.sof.is_progressive();
    let buffers_coeffs = decoder.buffers_all_coefficients().unwrap_or(false) || is_progressive;
    if buffers_coeffs {
        let mcu_coeff_bytes = if let Some(sampling) = parse_jpeg_sof_sampling(src) {
            estimate_zune_coeff_working_set_bytes(width, height, &sampling, is_progressive)?
        } else {
            0
        };
        let layout_coeff_bytes = {
            let raw = decoder.raw_output();
            let layout = raw.layout().ok_or_else(|| {
                CameraError::DecodeError(format!(
                    "JPEG coefficient layout overflow for {width}x{height}"
                ))
            })?;
            let comp_count = raw
                .num_components()
                .unwrap_or(usize::from(info.components))
                .min(layout.len());
            let mut total_coeff_bytes = 0usize;
            for plane in &layout[..comp_count] {
                let plane_bytes = if is_progressive {
                    let coeffs = plane
                        .byte_size
                        .checked_mul(std::mem::size_of::<i16>())
                        .ok_or_else(|| {
                            CameraError::DecodeError(format!(
                                "JPEG coefficient plane size overflow for {width}x{height}"
                            ))
                        })?;
                    let mask = plane
                        .byte_size
                        .div_ceil(64)
                        .checked_mul(std::mem::size_of::<u64>())
                        .ok_or_else(|| {
                            CameraError::DecodeError(format!(
                                "JPEG nonzero mask size overflow for {width}x{height}"
                            ))
                        })?;
                    coeffs.checked_add(mask).ok_or_else(|| {
                        CameraError::DecodeError(format!(
                            "JPEG progressive plane size overflow for {width}x{height}"
                        ))
                    })?
                } else {
                    plane
                        .byte_size
                        .checked_mul(std::mem::size_of::<i32>())
                        .ok_or_else(|| {
                            CameraError::DecodeError(format!(
                                "JPEG multi-scan plane size overflow for {width}x{height}"
                            ))
                        })?
                };
                total_coeff_bytes =
                    total_coeff_bytes.checked_add(plane_bytes).ok_or_else(|| {
                        CameraError::DecodeError(format!(
                            "JPEG coefficient working-set overflow for {width}x{height}"
                        ))
                    })?;
            }
            total_coeff_bytes
        };
        let coeff_bytes = mcu_coeff_bytes.max(layout_coeff_bytes);
        let total_working_set = expected.checked_add(coeff_bytes).ok_or_else(|| {
            CameraError::DecodeError(format!(
                "JPEG working-set size overflow for {width}x{height}"
            ))
        })?;
        if total_working_set > limits.max_output_bytes {
            return Err(CameraError::DecodeError(format!(
                "progressive/multi-scan JPEG working set ({total_working_set} bytes: \
                 {expected} output + {coeff_bytes} coefficients) exceeds limit ({} bytes)",
                limits.max_output_bytes
            )));
        }
    }

    let direct_bgr = decoder.input_colorspace() == Some(JpegColorSpace::YCbCr);
    if direct_bgr {
        decoder.set_options(options.jpeg_set_out_colorspace(JpegColorSpace::BGR));
    }
    if decoder.output_buffer_size() != Some(expected) {
        return Err(CameraError::DecodeError(format!(
            "unexpected JPEG output buffer size {:?}, expected {expected}",
            decoder.output_buffer_size()
        )));
    }

    // Decode into a reusable staging buffer before mutating `mat` so a truncated/corrupt scan
    // leaves the previous frame (pixels, dimensions, and backing capacity) completely intact,
    // and any scratch growth triggered solely for a rejected frame is reclaimed on drop.
    // Drop `decoder` immediately after `decode_into` so buffered progressive/multi-scan DCT
    // planes are freed before `mat.try_resize` allocates or copies.
    if let Some(scratch) = scratch_opt {
        let mut stage = ScratchStageGuard::new(scratch);
        try_resize_vec(&mut stage.buf, expected)?;
        decoder
            .decode_into(&mut stage.buf[..expected])
            .map_err(|e| CameraError::DecodeError(format!("JPEG decode: {e}")))?;
        drop(decoder);
        stage.commit();
        drop(stage);

        mat.try_resize(h, w, 3)?;
        if direct_bgr {
            mat.data.copy_from_slice(&scratch[..expected]);
        } else {
            rgb_to_bgr(&scratch[..expected], &mut mat.data);
        }
    } else {
        let mut stage = ScratchStageGuard::new(&mut mat.scratch);
        try_resize_vec(&mut stage.buf, expected)?;
        decoder
            .decode_into(&mut stage.buf[..expected])
            .map_err(|e| CameraError::DecodeError(format!("JPEG decode: {e}")))?;
        drop(decoder);
        stage.commit();
        drop(stage);

        mat.try_resize(h, w, 3)?;
        if direct_bgr {
            mat.data.copy_from_slice(&mat.scratch[..expected]);
        } else {
            rgb_to_bgr(&mat.scratch[..expected], &mut mat.data);
        }
    }
    Ok(())
}
