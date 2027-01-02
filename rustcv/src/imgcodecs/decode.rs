//! Hardened image decoding (`imread*`, `imdecode*`), EXIF orientation, and bomb defenses.

use std::io::{BufRead, Cursor, Seek};
use std::path::Path;

use image::ImageDecoder;

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};

use super::{map_image_error, ImageDecodeLimits, ImreadMode};

/// Read an image file as a 3-channel `BGR24` [`Mat`] using [`ImageDecodeLimits::default()`].
///
/// Supports PNG, JPEG, and BMP containers and automatically applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::Io`] if opening or reading the file fails,
/// [`RustCvError::MemoryLimitExceeded`] if the image exceeds [`ImageDecodeLimits::default()`],
/// or [`RustCvError::ImageCodec`] if the payload is unsupported or corrupt.
pub fn imread<P: AsRef<Path>>(path: P) -> Result<Mat> {
    imread_with_limits(path, ImreadMode::Color, &ImageDecodeLimits::default())
}

/// Read an image file with a specific [`ImreadMode`] using [`ImageDecodeLimits::default()`].
///
/// Automatically applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::Io`] if opening or reading the file fails,
/// [`RustCvError::MemoryLimitExceeded`] if the image exceeds [`ImageDecodeLimits::default()`],
/// or [`RustCvError::ImageCodec`] if the payload is unsupported or corrupt.
pub fn imread_with_mode<P: AsRef<Path>>(path: P, mode: ImreadMode) -> Result<Mat> {
    imread_with_limits(path, mode, &ImageDecodeLimits::default())
}

/// Generous header/metadata slack (64 KiB) added on top of `ImageDecodeLimits::max_alloc_bytes`
/// when capping raw container input bytes, so tiny images with normal BMP/PNG/EXIF headers
/// remain accepted while unbounded multi-hundred-MiB file reads are blocked upfront.
const MAX_CONTAINER_HEADER_SLACK: u64 = 64 * 1024;

#[inline]
pub(super) fn max_input_bytes_for_limits(limits: &ImageDecodeLimits) -> u64 {
    limits
        .max_alloc_bytes
        .saturating_add(MAX_CONTAINER_HEADER_SLACK)
}

/// Read an image file with explicit [`ImreadMode`] and [`ImageDecodeLimits`].
///
/// Verifies the path refers to a regular file, enforces a bounded raw-file read cap derived
/// from `limits.max_alloc_bytes` (preventing `image::codecs::jpeg::JpegDecoder::new()` from
/// reading arbitrarily large files into RAM), sniffs the container format from magic bytes,
/// enforces pre-decode JPEG progressive/multi-scan working-set limits, and automatically
/// applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::Io`] if opening or reading the file fails (or the path is not a
/// regular file), [`RustCvError::MemoryLimitExceeded`] if the raw file size, JPEG working set,
/// or decoded raster violates `limits` (before or after EXIF orientation, or after channel
/// conversion), [`RustCvError::InvalidDimensions`] if output dimensions overflow `i32`, or
/// [`RustCvError::ImageCodec`] on decode failure.
pub fn imread_with_limits<P: AsRef<Path>>(
    path: P,
    mode: ImreadMode,
    limits: &ImageDecodeLimits,
) -> Result<Mat> {
    use std::io::Read;

    let file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(RustCvError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "imread requires a regular file",
        )));
    }
    let max_input = max_input_bytes_for_limits(limits);
    if meta.len() > max_input {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "image file size {} bytes exceeds configured input cap {max_input} bytes",
            meta.len()
        )));
    }

    // Read through `Read::take(max_input + 1)` so a file growing concurrently on disk
    // (TOCTOU) cannot bypass the metadata size check.
    let cap_plus_one = max_input.saturating_add(1);
    let mut buf = Vec::new();
    let reserve_hint = usize::try_from(meta.len()).unwrap_or(0);
    if reserve_hint > 0 && reserve_hint <= isize::MAX as usize {
        buf.try_reserve_exact(reserve_hint).map_err(|_| {
            RustCvError::MemoryLimitExceeded(format!(
                "failed to reserve {reserve_hint} bytes to read image file"
            ))
        })?;
    }
    file.take(cap_plus_one).read_to_end(&mut buf)?;
    if (buf.len() as u64) > max_input {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "image file grew beyond configured input cap {max_input} bytes during read"
        )));
    }

    imdecode_with_limits(&buf, mode, limits)
}

/// Decode an image from an in-memory byte slice using [`ImageDecodeLimits::default()`].
///
/// Automatically detects the container format (PNG, JPEG, BMP) and applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::MemoryLimitExceeded`] if the image exceeds
/// [`ImageDecodeLimits::default()`], or [`RustCvError::ImageCodec`] if the buffer is empty,
/// truncated, or not a recognized format.
pub fn imdecode(buf: &[u8], mode: ImreadMode) -> Result<Mat> {
    imdecode_with_limits(buf, mode, &ImageDecodeLimits::default())
}

/// Decode an image from an in-memory byte slice with explicit [`ImageDecodeLimits`].
///
/// Automatically detects the container format (PNG, JPEG, BMP), enforces pre-decode raw-input
/// and JPEG progressive/multi-scan working-set limits, and applies EXIF orientation (`1`–`8`).
///
/// # Errors
/// Returns [`RustCvError::MemoryLimitExceeded`] if the raw input size, JPEG working set, or
/// decoded raster violates `limits` (before or after EXIF orientation, or after channel
/// conversion), [`RustCvError::InvalidDimensions`] if output dimensions overflow `i32`, or
/// [`RustCvError::ImageCodec`] if the buffer cannot be decoded.
pub fn imdecode_with_limits(
    buf: &[u8],
    mode: ImreadMode,
    limits: &ImageDecodeLimits,
) -> Result<Mat> {
    let max_input = max_input_bytes_for_limits(limits);
    if (buf.len() as u64) > max_input {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "encoded image buffer ({} bytes) exceeds configured input cap {max_input} bytes",
            buf.len()
        )));
    }

    // `image` 0.25's `JpegDecoder` ignores `Limits::max_alloc` for progressive/multi-scan DCT
    // coefficient planes and re-parses headers with `usize::MAX`. Enforce dimension and full
    // working-set limits directly on the JPEG header before handing `buf` to `image`.
    if buf.starts_with(&[0xFF, 0xD8]) {
        validate_jpeg_pre_decode_limits(buf, limits)?;
    }

    // `png` 0.18 + `image` 0.25 hold up to 3 concurrent copies of a PNG `eXIf` chunk during
    // `decoder.orientation()` without charging `Limits::max_alloc` for the clones. Cap `eXIf`
    // chunk sizes before handing `buf` to `image`.
    if buf.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        validate_png_pre_decode_limits(buf, limits)?;
    }

    let reader = image::ImageReader::new(Cursor::new(buf))
        .with_guessed_format()
        .map_err(|e| RustCvError::ImageCodec(e.to_string()))?;
    decode_reader(reader, mode, limits).map_err(|err| match err {
        // In-memory `Cursor<&[u8]>` never performs OS/disk I/O; any I/O error raised
        // during in-memory decoding (e.g., `UnexpectedEof` or invalid negative seek)
        // indicates a truncated or malformed image payload.
        RustCvError::Io(io_err) => RustCvError::ImageCodec(io_err.to_string()),
        other => other,
    })
}

/// Pre-decode PNG chunk scan run before `image::codecs::png::PngDecoder`.
///
/// In `png 0.18` + `image 0.25`, parsing a PNG `eXIf` chunk via `decoder.orientation()`
/// holds three simultaneous copies (`raw_bytes`, `info.exif_metadata`, and `exif_metadata()`'s
/// `Vec<u8>` clone) without charging `Limits::max_alloc` for the second and third copies.
/// Rejecting any `eXIf` chunk exceeding `min(limits.max_alloc_bytes / 4, 16 MiB)` prevents
/// a `~3x max_alloc_bytes` peak RAM bypass while allowing all legitimate EXIF blocks.
fn validate_png_pre_decode_limits(buf: &[u8], limits: &ImageDecodeLimits) -> Result<()> {
    const MAX_PNG_EXIF_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
    let exif_cap = (limits.max_alloc_bytes / 4).min(MAX_PNG_EXIF_CHUNK_BYTES);

    let mut pos = 8usize;
    while pos + 12 <= buf.len() {
        let chunk_len = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        let chunk_type = &buf[pos + 4..pos + 8];
        if chunk_type == b"eXIf" && u64::from(chunk_len) > exif_cap {
            return Err(RustCvError::MemoryLimitExceeded(format!(
                "PNG eXIf chunk size ({chunk_len} bytes) exceeds metadata cap ({exif_cap} bytes \
                 derived from max_alloc_bytes={})",
                limits.max_alloc_bytes
            )));
        }
        if chunk_type == b"IEND" {
            break;
        }
        let Some(next) = pos
            .checked_add(12)
            .and_then(|v| v.checked_add(chunk_len as usize))
        else {
            break;
        };
        if next > buf.len() {
            break;
        }
        pos = next;
    }
    Ok(())
}

/// Pre-decode JPEG header & DCT working-set check run before `image::codecs::jpeg::JpegDecoder`.
///
/// Parses markers up to `SOF` and the first `SOS` to:
/// 1. Reject dimensions exceeding `limits.max_width` / `limits.max_height` before `JpegDecoder`
///    allocates or parses with `usize::MAX`.
/// 2. Enforce `limits.max_alloc_bytes` against `output_bytes + coeff_bytes` for progressive
///    (`SOF2`/`SOF10`: `i16` coefficients + 1-byte/block nonzero mask) and multi-scan baseline
///    (`ns < num_components`: `i32` coefficients per MCU-rounded component plane).
fn validate_jpeg_pre_decode_limits(buf: &[u8], limits: &ImageDecodeLimits) -> Result<()> {
    struct JpegSofInfo {
        marker: u8,
        width: u32,
        height: u32,
        sampling: Vec<(u32, u32)>,
    }

    let mut i = 2usize;
    let mut sof_info: Option<JpegSofInfo> = None;
    let mut first_sos_components: Option<u8> = None;

    while i < buf.len() {
        if buf[i] != 0xFF {
            break;
        }
        while i < buf.len() && buf[i] == 0xFF {
            i += 1;
        }
        if i >= buf.len() {
            break;
        }
        let marker = buf[i];
        i += 1;

        match marker {
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            0xD9 => break,
            _ => {
                if i + 2 > buf.len() {
                    break;
                }
                let seg_len = u16::from_be_bytes([buf[i], buf[i + 1]]) as usize;
                if seg_len < 2 || i + seg_len > buf.len() {
                    break;
                }
                let payload = &buf[i + 2..i + seg_len];
                i += seg_len;

                // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15 (excluding DHT=0xC4, JPG=0xC8, DAC=0xCC).
                let is_sof =
                    (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC);
                if is_sof && sof_info.is_none() {
                    if payload.len() < 6 {
                        break;
                    }
                    let h = u32::from(u16::from_be_bytes([payload[1], payload[2]]));
                    let w = u32::from(u16::from_be_bytes([payload[3], payload[4]]));
                    let ncomp = payload[5] as usize;
                    if ncomp == 0 || payload.len() < 6 + ncomp * 3 {
                        break;
                    }
                    validate_decoded_dimensions(w, h, limits, "JPEG image dimensions")?;
                    let mut sampling = Vec::with_capacity(ncomp);
                    for c in 0..ncomp {
                        let hv = payload[6 + c * 3 + 1];
                        let hs = u32::from(hv >> 4);
                        let vs = u32::from(hv & 0x0F);
                        if hs == 0 || vs == 0 {
                            break;
                        }
                        sampling.push((hs, vs));
                    }
                    if sampling.len() == ncomp {
                        sof_info = Some(JpegSofInfo {
                            marker,
                            width: w,
                            height: h,
                            sampling,
                        });
                    }
                } else if marker == 0xDA {
                    if !payload.is_empty() {
                        first_sos_components = Some(payload[0]);
                    }
                    break;
                }
            }
        }
    }

    let Some(JpegSofInfo {
        marker: sof_marker,
        width: w,
        height: h,
        sampling,
    }) = sof_info
    else {
        return Ok(());
    };
    let ncomp = sampling.len();
    let out_channels: u64 = if ncomp == 1 { 1 } else { 3 };
    let output_bytes = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(out_channels))
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded(format!(
                "JPEG output buffer size overflow for {w}x{h}"
            ))
        })?;
    if output_bytes > limits.max_alloc_bytes {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "JPEG decoded buffer size {output_bytes} bytes exceeds configured limit {} bytes",
            limits.max_alloc_bytes
        )));
    }

    let is_progressive = matches!(sof_marker, 0xC2 | 0xC6 | 0xCA | 0xCE);
    let is_multi_scan =
        !is_progressive && first_sos_components.is_some_and(|ns| usize::from(ns) < ncomp);

    if is_progressive || is_multi_scan {
        let max_h = sampling.iter().map(|&(hs, _)| hs).max().unwrap_or(1);
        let max_v = sampling.iter().map(|&(_, vs)| vs).max().unwrap_or(1);
        let mcu_cols = u64::from(w).div_ceil(8 * u64::from(max_h));
        let mcu_rows = u64::from(h).div_ceil(8 * u64::from(max_v));

        // Progressive JPEGs buffer `i16` coefficients (128 B/block) + 1 B/block nonzero mask
        // (= 129 B/block). Multi-scan baseline JPEGs buffer `i32` coefficients (256 B/block).
        let bytes_per_block: u64 = if is_progressive { 64 * 2 + 1 } else { 64 * 4 };
        let mut coeff_bytes = 0u64;
        for &(hs, vs) in &sampling {
            let comp_blocks = mcu_cols
                .checked_mul(u64::from(hs))
                .and_then(|v| v.checked_mul(mcu_rows))
                .and_then(|v| v.checked_mul(u64::from(vs)))
                .ok_or_else(|| {
                    RustCvError::MemoryLimitExceeded(format!(
                        "JPEG DCT block count overflow for {w}x{h}"
                    ))
                })?;
            let plane_bytes = comp_blocks.checked_mul(bytes_per_block).ok_or_else(|| {
                RustCvError::MemoryLimitExceeded(format!(
                    "JPEG coefficient plane size overflow for {w}x{h}"
                ))
            })?;
            coeff_bytes = coeff_bytes.checked_add(plane_bytes).ok_or_else(|| {
                RustCvError::MemoryLimitExceeded(format!(
                    "JPEG coefficient working-set overflow for {w}x{h}"
                ))
            })?;
        }

        let total_working_set = output_bytes.checked_add(coeff_bytes).ok_or_else(|| {
            RustCvError::MemoryLimitExceeded(format!("JPEG working-set size overflow for {w}x{h}"))
        })?;
        if total_working_set > limits.max_alloc_bytes {
            return Err(RustCvError::MemoryLimitExceeded(format!(
                "progressive/multi-scan JPEG working set ({total_working_set} bytes: \
                 {output_bytes} output + {coeff_bytes} coefficients) exceeds configured limit {} bytes",
                limits.max_alloc_bytes
            )));
        }
    }

    Ok(())
}

/// Validate `(width, height)` against configured [`ImageDecodeLimits`].
fn validate_decoded_dimensions(
    width: u32,
    height: u32,
    limits: &ImageDecodeLimits,
    label: &str,
) -> Result<()> {
    if width > limits.max_width || height > limits.max_height {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "{label} {width}x{height} exceed configured limit {}x{}",
            limits.max_width, limits.max_height
        )));
    }
    Ok(())
}

/// Core hardened decoding pipeline shared by [`imread_with_limits`] and [`imdecode_with_limits`].
///
/// Enforces decompression-bomb defenses before and after pixel decoding, extracts and applies
/// EXIF orientation (`1`–`8`), and converts the resulting raster into an OpenCV-layout [`Mat`].
fn decode_reader<R: BufRead + Seek>(
    mut reader: image::ImageReader<R>,
    mode: ImreadMode,
    decode_limits: &ImageDecodeLimits,
) -> Result<Mat> {
    // Stage 1 (decompression-bomb defense): Install `image::Limits` on the reader *before*
    // constructing the format decoder so container header parsers and internal decoder
    // allocations abort early when encountering hostile dimensions or compressed bombs.
    let mut img_limits = image::Limits::default();
    img_limits.max_image_width = Some(decode_limits.max_width);
    img_limits.max_image_height = Some(decode_limits.max_height);
    img_limits.max_alloc = Some(decode_limits.max_alloc_bytes);
    reader.limits(img_limits);

    let mut decoder = reader.into_decoder().map_err(map_image_error)?;

    // Stage 2 (pre-decode explicit header check): Verify header dimensions and raw decoded
    // byte count *before* allocating or decompressing the pixel raster. Individual container
    // decoders inside `image` may treat `Limits::max_alloc` as non-strict or defer checks
    // until mid-decode; checking here guarantees a fail-fast `MemoryLimitExceeded`.
    let (raw_w, raw_h) = decoder.dimensions();
    validate_decoded_dimensions(raw_w, raw_h, decode_limits, "image dimensions")?;
    let decoded_bytes = decoder.total_bytes();
    if decoded_bytes > decode_limits.max_alloc_bytes {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "decoded buffer size {decoded_bytes} bytes exceeds configured limit {} bytes",
            decode_limits.max_alloc_bytes
        )));
    }

    // Query EXIF orientation metadata *before* calling `DynamicImage::from_decoder(decoder)`:
    // `from_decoder` consumes `decoder` by value (dropping its parsed container/EXIF metadata)
    // and returns a pixel-only `DynamicImage` that does not retain EXIF tags. Containers
    // without EXIF (e.g., BMP or stripped PNG/JPEG) fall back cleanly to `NoTransforms` (1).
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);

    // Pre-decode oriented dimension check: EXIF orientations 5–8 transpose width and height
    // (90°/270° rotation with or without flip). Checking the post-rotation dimensions *before*
    // decoding prevents rejected asymmetric inputs from allocating decoded + rotated buffers.
    let (oriented_w, oriented_h) = match orientation {
        image::metadata::Orientation::Rotate90
        | image::metadata::Orientation::Rotate270
        | image::metadata::Orientation::Rotate90FlipH
        | image::metadata::Orientation::Rotate270FlipH => (raw_h, raw_w),
        _ => (raw_w, raw_h),
    };
    validate_decoded_dimensions(
        oriented_w,
        oriented_h,
        decode_limits,
        "oriented image dimensions",
    )?;

    let mut img = image::DynamicImage::from_decoder(decoder).map_err(map_image_error)?;
    img.apply_orientation(orientation);

    // Stage 3 (post-EXIF defense-in-depth dimension check): Re-validate the actual oriented
    // `DynamicImage` dimensions in case a decoder reports adjusted dimensions post-decode.
    validate_decoded_dimensions(
        img.width(),
        img.height(),
        decode_limits,
        "oriented image dimensions",
    )?;

    dynamic_image_to_mat(img, mode, decode_limits.max_alloc_bytes)
}

/// Stage 4 (post-conversion output layout check): Validate `i32` OpenCV dimensions, stride,
/// and final `Mat` byte footprint (`width * height * channels * elem_type.byte_size()`) against
/// `max_alloc_bytes`.
///
/// Channel expansion during conversion (e.g., decoding 1-channel grayscale as 3-channel
/// `ImreadMode::Color`, or promoting 2-channel `La8`/`La16` to 4-channel `BGRA32`/`BGRA16` under
/// `ImreadMode::Unchanged`) can multiply memory usage by 2×–3× beyond `decoder.total_bytes()`,
/// so this final check prevents expanded buffers from breaching `max_alloc_bytes`.
fn checked_output_layout(
    width: u32,
    height: u32,
    channels: u8,
    elem_type: ElementType,
    max_alloc_bytes: u64,
) -> Result<(i32, i32, usize)> {
    let cols = i32::try_from(width).map_err(|_| {
        RustCvError::InvalidDimensions(format!("image width {width} exceeds i32::MAX"))
    })?;
    let rows = i32::try_from(height).map_err(|_| {
        RustCvError::InvalidDimensions(format!("image height {height} exceeds i32::MAX"))
    })?;
    let elem_bytes = elem_type.byte_size();
    let total_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(u64::from(channels)))
        .and_then(|samples| samples.checked_mul(elem_bytes as u64))
        .ok_or_else(|| {
            RustCvError::MemoryLimitExceeded("output image byte size overflow".to_string())
        })?;
    if total_bytes > max_alloc_bytes {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "output Mat size {total_bytes} bytes exceeds configured limit {max_alloc_bytes} bytes"
        )));
    }
    let step = (width as usize)
        .checked_mul(channels as usize)
        .and_then(|row_samples| row_samples.checked_mul(elem_bytes))
        .ok_or_else(|| RustCvError::InvalidDimensions("row stride overflow".to_string()))?;
    Ok((rows, cols, step))
}

/// Fallibly allocate an output byte buffer for decoded 16-bit rasters without aborting on OOM.
fn try_alloc_decode_buf(total_bytes: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(total_bytes).map_err(|_| {
        RustCvError::MemoryLimitExceeded(format!(
            "failed to allocate {total_bytes} bytes for decoded image buffer"
        ))
    })?;
    Ok(data)
}

/// Dispatch a decoded `DynamicImage` to the target [`Mat`] layout according to [`ImreadMode`].
///
/// - [`ImreadMode::Color`]: 3-channel 8-bit `BGR24` (16-bit sources deterministically downscaled).
/// - [`ImreadMode::Grayscale`]: 1-channel 8-bit grayscale (16-bit sources deterministically downscaled).
/// - [`ImreadMode::Unchanged`]: preserves 16-bit depth as native-endian `ElementType::U16` for
///   `L16` (1ch), `Rgb16` (3ch BGR), and `La16`/`Rgba16` (4ch BGRA), and yields `ElementType::U8`
///   for 8-bit and floating-point sources (`L8` -> 1ch, `La8`/`Rgba8`/`Rgba32F` -> 4ch BGRA,
///   others -> 3ch BGR).
fn dynamic_image_to_mat(
    img: image::DynamicImage,
    mode: ImreadMode,
    max_alloc_bytes: u64,
) -> Result<Mat> {
    match mode {
        ImreadMode::Color => dynamic_image_to_bgr(img, max_alloc_bytes),
        ImreadMode::Grayscale => dynamic_image_to_gray(img, max_alloc_bytes),
        ImreadMode::Unchanged => match img.color() {
            image::ColorType::L8 => dynamic_image_to_gray(img, max_alloc_bytes),
            image::ColorType::L16 => dynamic_image_to_gray16(img, max_alloc_bytes),
            image::ColorType::Rgb16 => dynamic_image_to_bgr16(img, max_alloc_bytes),
            image::ColorType::La16 | image::ColorType::Rgba16 => {
                dynamic_image_to_bgra16(img, max_alloc_bytes)
            }
            image::ColorType::La8 | image::ColorType::Rgba8 | image::ColorType::Rgba32F => {
                dynamic_image_to_bgra(img, max_alloc_bytes)
            }
            _ => dynamic_image_to_bgr(img, max_alloc_bytes),
        },
    }
}

/// Convert a `DynamicImage` into a tightly packed 1-channel `U8` grayscale [`Mat`],
/// transferring ownership of the underlying `Vec<u8>` directly without an extra copy.
fn dynamic_image_to_gray(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(
        img.width(),
        img.height(),
        1,
        ElementType::U8,
        max_alloc_bytes,
    )?;
    let data = img.into_luma8().into_raw();
    Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::U8)
}

/// Convert a `DynamicImage` into a tightly packed 3-channel `BGR24` [`Mat`] with zero extra
/// allocation by swapping `R ↔ B` in-place on the owned RGB buffer.
fn dynamic_image_to_bgr(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(
        img.width(),
        img.height(),
        3,
        ElementType::U8,
        max_alloc_bytes,
    )?;
    // Take ownership of the tightly packed RGB `Vec<u8>` (zero-copy when already `ImageRgb8`),
    // then reinterpret it as fixed-width `[u8; 3]` pixel chunks via `as_chunks_mut::<3>()`.
    // Swapping indices 0 and 2 (`R ↔ B`, leaving `G` untouched) converts RGB → BGR directly
    // in place with zero extra heap allocation, and the statically known 3-byte chunk width
    // eliminates per-pixel bounds checks so LLVM can auto-vectorize the loop.
    let mut data = img.into_rgb8().into_raw();
    let (pixels, _) = data.as_chunks_mut::<3>();
    for px in pixels {
        px.swap(0, 2);
    }
    Mat::from_raw_parts(data, rows, cols, step, 3, ElementType::U8)
}

/// Convert a `DynamicImage` into a tightly packed 4-channel `BGRA32` [`Mat`] with zero extra
/// allocation by swapping `R ↔ B` in-place on the owned RGBA buffer.
fn dynamic_image_to_bgra(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(
        img.width(),
        img.height(),
        4,
        ElementType::U8,
        max_alloc_bytes,
    )?;
    // Take ownership of the tightly packed RGBA `Vec<u8>` (zero-copy when already `ImageRgba8`),
    // chunk it into `&mut [[u8; 4]]` via `as_chunks_mut::<4>()`, and swap indices 0 and 2
    // (`R ↔ B`) in place while preserving `G` (index 1) and `A` (index 3). This avoids
    // allocating a second full-frame buffer and eliminates bounds checks in the inner loop.
    let mut data = img.into_rgba8().into_raw();
    let (pixels, _) = data.as_chunks_mut::<4>();
    for px in pixels {
        px.swap(0, 2);
    }
    Mat::from_raw_parts(data, rows, cols, step, 4, ElementType::U8)
}

/// Convert a 16-bit grayscale `DynamicImage` (`L16`) into a tightly packed 1-channel
/// native-endian `ElementType::U16` [`Mat`].
fn dynamic_image_to_gray16(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(
        img.width(),
        img.height(),
        1,
        ElementType::U16,
        max_alloc_bytes,
    )?;
    let raw = img.into_luma16().into_raw();
    let total_bytes = (rows as usize)
        .checked_mul(step)
        .ok_or_else(|| RustCvError::MemoryLimitExceeded("U16 buffer size overflow".to_string()))?;
    let mut data = try_alloc_decode_buf(total_bytes)?;
    for sample in raw {
        data.extend_from_slice(&sample.to_ne_bytes());
    }
    Mat::from_raw_parts(data, rows, cols, step, 1, ElementType::U16)
}

/// Convert a 16-bit RGB `DynamicImage` (`Rgb16`) into a tightly packed 3-channel native-endian
/// `ElementType::U16` [`Mat`] in OpenCV `BGR` channel order.
fn dynamic_image_to_bgr16(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(
        img.width(),
        img.height(),
        3,
        ElementType::U16,
        max_alloc_bytes,
    )?;
    let raw = img.into_rgb16().into_raw();
    let total_bytes = (rows as usize)
        .checked_mul(step)
        .ok_or_else(|| RustCvError::MemoryLimitExceeded("U16 buffer size overflow".to_string()))?;
    let mut data = try_alloc_decode_buf(total_bytes)?;
    let (pixels, _) = raw.as_chunks::<3>();
    for &[r, g, b] in pixels {
        data.extend_from_slice(&b.to_ne_bytes());
        data.extend_from_slice(&g.to_ne_bytes());
        data.extend_from_slice(&r.to_ne_bytes());
    }
    Mat::from_raw_parts(data, rows, cols, step, 3, ElementType::U16)
}

/// Convert a 16-bit alpha-bearing `DynamicImage` (`La16`/`Rgba16`) into a tightly packed
/// 4-channel native-endian `ElementType::U16` [`Mat`] in OpenCV `BGRA` channel order.
fn dynamic_image_to_bgra16(img: image::DynamicImage, max_alloc_bytes: u64) -> Result<Mat> {
    let (rows, cols, step) = checked_output_layout(
        img.width(),
        img.height(),
        4,
        ElementType::U16,
        max_alloc_bytes,
    )?;
    let raw = img.into_rgba16().into_raw();
    let total_bytes = (rows as usize)
        .checked_mul(step)
        .ok_or_else(|| RustCvError::MemoryLimitExceeded("U16 buffer size overflow".to_string()))?;
    let mut data = try_alloc_decode_buf(total_bytes)?;
    let (pixels, _) = raw.as_chunks::<4>();
    for &[r, g, b, a] in pixels {
        data.extend_from_slice(&b.to_ne_bytes());
        data.extend_from_slice(&g.to_ne_bytes());
        data.extend_from_slice(&r.to_ne_bytes());
        data.extend_from_slice(&a.to_ne_bytes());
    }
    Mat::from_raw_parts(data, rows, cols, step, 4, ElementType::U16)
}
