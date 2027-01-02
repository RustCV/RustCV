//! Single-pass fused AI / VLA preprocessing ([`blob_from_image`], [`blob_from_image_into`]).
//!
//! Traditional vision preprocessing chains four separate memory passes (`letterbox` ->
//! `cvt_color` -> `f32`/`f16` normalization -> `HWC -> CHW` transpose), multiplying DRAM traffic
//! and requiring intermediate [`Mat`] allocations.
//!
//! This module fuses all four stages into a **single L1-cache-resident pass** with:
//! - Presets for common production models: [`BlobConfig::yolov8`], [`BlobConfig::imagenet`], and
//!   [`BlobConfig::vla_clip`].
//! - Bit-exact parity with `letterbox` / `resize` + optional `BGR -> RGB` channel swap +
//!   `out[c] = (px[c] * scale - mean[c]) / std[c]` + `HWC -> CHW` (or `HWC`) output in
//!   [`ElementType::F32`] or [`ElementType::F16`].
//! - Stack-resident 256-entry normalization LUTs (`3 KiB` for `F32`, `1.5 KiB` for `F16`) so
//!   `F16` conversion runs only 768 times per frame instead of once per pixel.
//! - Zero steady-state heap allocations (both sequentially and under `--features parallel`),
//!   SIMD vertical bilinear blending, and multi-core row striping.

use crate::core::f16::F16;
use crate::core::mat::{ElementType, Mat, TensorLayout};
use crate::core::parallel::{for_each_planar3_row_chunk_mut, for_each_uniform_row_stripe_mut};
use crate::core::types::Scalar;
use crate::error::{Result, RustCvError};
use crate::imgproc::resize::{
    bilinear_y_coords_q15, build_bilinear_x_lut_q15, compute_letterbox_info,
    resize_bilinear_horiz_2x_dispatch, resize_bilinear_horiz_dispatch, Interpolation,
    LetterboxInfo, X_HOIST_MAX,
};

/// Horizontal stack-tile width in pixels (keeps tile LUT + 16-bit row caches comfortably in L1).
const X_TILE: usize = 128;

/// Spatial resizing strategy applied during fused blob preprocessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlobResizeMode {
    /// Stretch-resize directly to `(width, height)` (ImageNet / ViT / CLIP / VLA convention).
    #[default]
    Resize,
    /// Isotropic aspect-ratio-preserving letterbox into `(width, height)` filled with
    /// `pad_color` in source channel order (e.g. `Scalar::all(114)` for YOLOv8), returning
    /// `Some(LetterboxInfo)` for inverse bounding-box projection.
    Letterbox {
        /// Constant margin color in source channel order (`[B, G, R]` for 3-channel BGR inputs).
        pad_color: Scalar,
    },
}

/// Configuration for single-pass fused AI / VLA image preprocessing.
///
/// Per-channel normalization is defined in **output** channel order (`[R, G, B]` when
/// `swap_rb == true`, `[B, G, R]` when `swap_rb == false`, or `[channel 0]` for 1-channel input):
///
/// ```text
/// out[c] = (px[c] * scale - mean[c]) / std[c]
/// ```
///
/// For [`BlobResizeMode::Letterbox`], `pad_color` is specified in source channel order (matching
/// [`crate::imgproc::letterbox_into`]) and undergoes the exact same `swap_rb` and normalization
/// formula as active image pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlobConfig {
    /// Target tensor width in pixels (`> 0`).
    pub width: i32,
    /// Target tensor height in pixels (`> 0`).
    pub height: i32,
    /// Spatial fitting mode (`Resize` or `Letterbox`).
    pub resize_mode: BlobResizeMode,
    /// Resampling kernel (`Bilinear` default, or `Nearest`).
    pub interpolation: Interpolation,
    /// Swap channels `0 <-> 2` (`BGR -> RGB`) for 3-channel inputs. Ignored for 1-channel inputs.
    pub swap_rb: bool,
    /// Multiplicative pixel scale applied prior to subtracting `mean` (default `1.0 / 255.0`).
    pub scale: f32,
    /// Per-output-channel mean subtracted after multiplying by `scale`.
    pub mean: [f32; 3],
    /// Per-output-channel standard deviation divisor (must be finite and non-zero).
    pub std: [f32; 3],
    /// Output tensor layout (`TensorLayout::Chw` default for ONNX / PyTorch / TensorRT).
    pub layout: TensorLayout,
    /// Output scalar precision (`ElementType::F32` default, or `ElementType::F16`).
    pub elem_type: ElementType,
}

impl BlobConfig {
    /// Preset for Ultralytics YOLOv8 / RT-DETR models (`Letterbox` with gray `114`, `BGR -> RGB`,
    /// `/ 255.0`, `CHW`, `F32`). Typically `(640, 640)`.
    pub const fn yolov8(width: i32, height: i32) -> Self {
        Self {
            width,
            height,
            resize_mode: BlobResizeMode::Letterbox {
                pad_color: Scalar::all(114),
            },
            interpolation: Interpolation::Bilinear,
            swap_rb: true,
            scale: 1.0 / 255.0,
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
            layout: TensorLayout::Chw,
            elem_type: ElementType::F32,
        }
    }

    /// Preset for ImageNet-normalized vision backbones (ResNet, MobileNet, ConvNeXt, DINOv2):
    /// `Resize`, `BGR -> RGB`, `/ 255.0`, `mean = [0.485, 0.456, 0.406]`,
    /// `std = [0.229, 0.224, 0.225]`, `CHW`, `F32`. Typically `(224, 224)`.
    pub const fn imagenet(width: i32, height: i32) -> Self {
        Self {
            width,
            height,
            resize_mode: BlobResizeMode::Resize,
            interpolation: Interpolation::Bilinear,
            swap_rb: true,
            scale: 1.0 / 255.0,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            layout: TensorLayout::Chw,
            elem_type: ElementType::F32,
        }
    }

    /// Preset for CLIP / VLA vision encoders (OpenAI CLIP, OpenVLA): `Resize`, `BGR -> RGB`,
    /// `/ 255.0`, `mean = [0.48145466, 0.4578275, 0.40821073]`,
    /// `std = [0.26862954, 0.26130258, 0.27577711]`, `CHW`, `F32`. Typically `(224, 224)`.
    pub const fn vla_clip(width: i32, height: i32) -> Self {
        Self {
            width,
            height,
            resize_mode: BlobResizeMode::Resize,
            interpolation: Interpolation::Bilinear,
            swap_rb: true,
            scale: 1.0 / 255.0,
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            layout: TensorLayout::Chw,
            elem_type: ElementType::F32,
        }
    }

    /// Override spatial resize mode (`Resize` or `Letterbox`).
    pub const fn with_resize_mode(mut self, resize_mode: BlobResizeMode) -> Self {
        self.resize_mode = resize_mode;
        self
    }

    /// Override resampling interpolation method.
    pub const fn with_interpolation(mut self, interpolation: Interpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// Override `BGR -> RGB` channel swapping.
    pub const fn with_swap_rb(mut self, swap_rb: bool) -> Self {
        self.swap_rb = swap_rb;
        self
    }

    /// Override multiplicative input pixel scale.
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Override per-output-channel normalization mean.
    pub const fn with_mean(mut self, mean: [f32; 3]) -> Self {
        self.mean = mean;
        self
    }

    /// Override per-output-channel normalization standard deviation.
    pub const fn with_std(mut self, std: [f32; 3]) -> Self {
        self.std = std;
        self
    }

    /// Override output tensor layout (`TensorLayout::Chw` or `TensorLayout::Hwc`).
    pub const fn with_layout(mut self, layout: TensorLayout) -> Self {
        self.layout = layout;
        self
    }

    /// Override output scalar element type (`ElementType::F32` or `ElementType::F16`).
    pub const fn with_elem_type(mut self, elem_type: ElementType) -> Self {
        self.elem_type = elem_type;
        self
    }
}

/// Preprocess `src` into a newly allocated AI inference tensor according to `config`.
///
/// Returns `(blob_mat, letterbox_info)` where `letterbox_info` is `Some(LetterboxInfo)` for
/// [`BlobResizeMode::Letterbox`] and `None` for [`BlobResizeMode::Resize`].
///
/// For steady-state camera/inference loops, prefer [`blob_from_image_into`] to reuse an existing
/// destination [`Mat`] with zero heap allocations.
///
/// # Errors
///
/// Returns the same validation and allocation errors as [`blob_from_image_into`].
pub fn blob_from_image(src: &Mat, config: &BlobConfig) -> Result<(Mat, Option<LetterboxInfo>)> {
    let mut dst = Mat::empty();
    let info = blob_from_image_into(src, &mut dst, config)?;
    Ok((dst, info))
}

/// Preprocess `src` into `dst` in a single fused pass, reusing `dst`'s backing buffer with zero
/// steady-state heap allocations.
///
/// Performs all input validation before modifying `dst` (strong exception safety). Returns
/// `Some(LetterboxInfo)` when `config.resize_mode` is [`BlobResizeMode::Letterbox`], or `None`
/// for [`BlobResizeMode::Resize`].
///
/// # Errors
///
/// Returns:
/// - [`RustCvError::InvalidDimensions`] if `src` is empty, `config.width <= 0 || config.height <= 0`,
///   `src` buffer is truncated, or `scale`/`mean`/`std` contain non-finite or zero `std` values.
/// - [`RustCvError::UnsupportedFormat`] if `src.elem_type != ElementType::U8`,
///   `src.layout != TensorLayout::Hwc`, or `config.elem_type` is neither `F32` nor `F16`.
/// - [`RustCvError::UnsupportedChannels`] if `src.channels` is not `1` or `3`.
/// - [`RustCvError::MemoryLimitExceeded`] if sizing `dst` fails or overflows.
pub fn blob_from_image_into(
    src: &Mat,
    dst: &mut Mat,
    config: &BlobConfig,
) -> Result<Option<LetterboxInfo>> {
    validate_blob_inputs(src, config)?;

    let lut = NormLut::build(config, src.channels)?;

    dst.ensure_size_with_layout(
        config.height,
        config.width,
        src.channels,
        config.elem_type,
        config.layout,
    )?;
    dst.color_space = src.color_space;
    dst.color_range = src.color_range;

    let (letterbox_info, pad_x, pad_y, region_w, region_h, pad_color) = match config.resize_mode {
        BlobResizeMode::Resize => (
            None,
            0i32,
            0i32,
            config.width,
            config.height,
            Scalar::all(0),
        ),
        BlobResizeMode::Letterbox { pad_color } => {
            let info = compute_letterbox_info(src.cols, src.rows, config.width, config.height);
            (
                Some(info),
                info.pad_x,
                info.pad_y,
                info.resized_width,
                info.resized_height,
                pad_color,
            )
        }
    };

    let params = FusedParams {
        dst_w: config.width as usize,
        dst_h: config.height as usize,
        pad_x: pad_x as usize,
        pad_y: pad_y as usize,
        region_w: region_w as usize,
        region_h: region_h as usize,
        pad_color,
        interpolation: config.interpolation,
        swap_rb: config.swap_rb && src.channels == 3,
    };

    match (src.channels, config.layout, config.elem_type) {
        (3, TensorLayout::Chw, ElementType::F32) => {
            fused_3ch_chw::<F32Out>(src, dst, &params, &lut);
        }
        (3, TensorLayout::Chw, ElementType::F16) => {
            fused_3ch_chw::<F16Out>(src, dst, &params, &lut);
        }
        (3, TensorLayout::Hwc, ElementType::F32) => {
            fused_3ch_hwc::<F32Out>(src, dst, &params, &lut);
        }
        (3, TensorLayout::Hwc, ElementType::F16) => {
            fused_3ch_hwc::<F16Out>(src, dst, &params, &lut);
        }
        (1, TensorLayout::Chw | TensorLayout::Hwc, ElementType::F32) => {
            fused_1ch::<F32Out>(src, dst, &params, &lut);
        }
        (1, TensorLayout::Chw | TensorLayout::Hwc, ElementType::F16) => {
            fused_1ch::<F16Out>(src, dst, &params, &lut);
        }
        _ => unreachable!("channels, layout, and element type validated above"),
    }

    Ok(letterbox_info)
}

fn validate_blob_inputs(src: &Mat, config: &BlobConfig) -> Result<()> {
    if src.is_empty() {
        return Err(RustCvError::InvalidDimensions(
            "blob_from_image: source matrix must not be empty".to_string(),
        ));
    }
    if src.layout != TensorLayout::Hwc {
        return Err(RustCvError::UnsupportedFormat(
            "blob_from_image requires HWC source matrix".to_string(),
        ));
    }
    if src.elem_type != ElementType::U8 {
        return Err(RustCvError::UnsupportedFormat(format!(
            "blob_from_image requires U8 source matrix, got {:?}",
            src.elem_type
        )));
    }
    if !matches!(src.channels, 1 | 3) {
        return Err(RustCvError::UnsupportedChannels {
            expected: "1 or 3".to_string(),
            actual: src.channels,
        });
    }
    if config.width <= 0 || config.height <= 0 {
        return Err(RustCvError::InvalidDimensions(format!(
            "blob_from_image target dimensions must be positive, got {}x{}",
            config.width, config.height
        )));
    }
    if !matches!(config.elem_type, ElementType::F32 | ElementType::F16) {
        return Err(RustCvError::UnsupportedFormat(format!(
            "blob_from_image output elem_type must be F32 or F16, got {:?}",
            config.elem_type
        )));
    }
    if !config.scale.is_finite() {
        return Err(RustCvError::InvalidDimensions(format!(
            "blob_from_image scale must be finite, got {}",
            config.scale
        )));
    }
    let active_channels = usize::from(src.channels);
    for c in 0..active_channels {
        if !config.mean[c].is_finite() {
            return Err(RustCvError::InvalidDimensions(format!(
                "blob_from_image mean[{c}] must be finite, got {}",
                config.mean[c]
            )));
        }
        if !config.std[c].is_finite() || config.std[c] == 0.0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "blob_from_image std[{c}] must be finite and non-zero, got {}",
                config.std[c]
            )));
        }
    }

    let packed_row = src.row_byte_width();
    if src.step < packed_row {
        return Err(RustCvError::InvalidDimensions(format!(
            "blob_from_image: source step ({}) is smaller than packed row width ({packed_row})",
            src.step
        )));
    }
    let rows_usize = src.rows as usize;
    let required = (rows_usize - 1)
        .checked_mul(src.step)
        .and_then(|v| v.checked_add(packed_row))
        .ok_or_else(|| {
            RustCvError::InvalidDimensions(
                "blob_from_image: source buffer footprint overflow".to_string(),
            )
        })?;
    if src.data.len() < required {
        return Err(RustCvError::InvalidDimensions(format!(
            "blob_from_image: source buffer too small (got {} bytes, need at least {required})",
            src.data.len()
        )));
    }
    Ok(())
}

/// Precomputed 256-entry per-output-channel normalization tables stored on the stack.
///
/// Storing pre-encoded native-endian byte representations eliminates per-pixel float math and
/// runs `F16::from_f32` only `256 * channels` times per call instead of once per output pixel.
struct NormLut {
    f32_bytes: [[[u8; 4]; 256]; 3],
    f16_bytes: [[[u8; 2]; 256]; 3],
}

impl NormLut {
    /// Precompute per-channel normalized `F32` or `F16` byte patterns for all 256 `u8` inputs.
    ///
    /// Runs *before* resizing `dst` so overflow in `f32` or `F16` (e.g., `|norm| >= 65520.0`
    /// rounding to `±inf` in binary16) fails cleanly with strong exception safety.
    fn build(config: &BlobConfig, channels: u8) -> Result<Self> {
        let mut f32_bytes = [[[0u8; 4]; 256]; 3];
        let mut f16_bytes = [[[0u8; 2]; 256]; 3];
        let active = usize::from(channels);
        for c in 0..active {
            let mean = config.mean[c];
            let std = config.std[c];
            for v in 0..256usize {
                let norm = ((v as f32) * config.scale - mean) / std;
                if !norm.is_finite() {
                    return Err(RustCvError::InvalidDimensions(format!(
                        "blob_from_image normalization overflowed for channel {c} value {v}"
                    )));
                }
                match config.elem_type {
                    ElementType::F32 => f32_bytes[c][v] = norm.to_ne_bytes(),
                    ElementType::F16 => {
                        let half = F16::from_f32(norm);
                        // Guard against values finite in `f32` (`>= 65520.0`) overflowing to
                        // `±Infinity` in IEEE-754 binary16.
                        if !half.is_finite() {
                            return Err(RustCvError::InvalidDimensions(format!(
                                "blob_from_image F16 normalization overflowed for channel {c} value {v}"
                            )));
                        }
                        f16_bytes[c][v] = half.to_ne_bytes();
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(Self {
            f32_bytes,
            f16_bytes,
        })
    }
}

trait OutputElem {
    const BYTES: usize;
    fn fill_span(dst: &mut [u8], lut: &NormLut, out_ch: usize, val: u8);
    fn write_at(dst: &mut [u8], byte_offset: usize, lut: &NormLut, out_ch: usize, val: u8);
}

struct F32Out;
impl OutputElem for F32Out {
    const BYTES: usize = 4;

    #[inline]
    fn fill_span(dst: &mut [u8], lut: &NormLut, out_ch: usize, val: u8) {
        let word = lut.f32_bytes[out_ch][usize::from(val)];
        let (chunks, _) = dst.as_chunks_mut::<4>();
        chunks.fill(word);
    }

    #[inline]
    fn write_at(dst: &mut [u8], byte_offset: usize, lut: &NormLut, out_ch: usize, val: u8) {
        dst[byte_offset..byte_offset + 4].copy_from_slice(&lut.f32_bytes[out_ch][usize::from(val)]);
    }
}

struct F16Out;
impl OutputElem for F16Out {
    const BYTES: usize = 2;

    #[inline]
    fn fill_span(dst: &mut [u8], lut: &NormLut, out_ch: usize, val: u8) {
        let word = lut.f16_bytes[out_ch][usize::from(val)];
        let (chunks, _) = dst.as_chunks_mut::<2>();
        chunks.fill(word);
    }

    #[inline]
    fn write_at(dst: &mut [u8], byte_offset: usize, lut: &NormLut, out_ch: usize, val: u8) {
        dst[byte_offset..byte_offset + 2].copy_from_slice(&lut.f16_bytes[out_ch][usize::from(val)]);
    }
}

struct FusedParams {
    dst_w: usize,
    dst_h: usize,
    pad_x: usize,
    pad_y: usize,
    region_w: usize,
    region_h: usize,
    pad_color: Scalar,
    interpolation: Interpolation,
    swap_rb: bool,
}

impl FusedParams {
    #[inline]
    fn pad_channel_src_val(&self, out_ch: usize) -> u8 {
        if self.swap_rb {
            match out_ch {
                0 => self.pad_color.v2,
                1 => self.pad_color.v1,
                _ => self.pad_color.v0,
            }
        } else {
            match out_ch {
                0 => self.pad_color.v0,
                1 => self.pad_color.v1,
                _ => self.pad_color.v2,
            }
        }
    }

    #[inline]
    fn is_identity_region(&self, src: &Mat) -> bool {
        src.cols as usize == self.region_w && src.rows as usize == self.region_h
    }
}

#[inline]
fn build_nearest_x_lut(
    src_w: usize,
    region_w: usize,
    tx: usize,
    tile_w: usize,
    ch: usize,
    x_lut: &mut [usize; X_TILE],
) {
    let scale_x = (src_w as f64) / (region_w as f64);
    let max_sx = src_w - 1;
    for (k, slot) in x_lut[..tile_w].iter_mut().enumerate() {
        let sx = ((((tx + k) as f64) + 0.5) * scale_x).floor() as isize;
        *slot = (sx.clamp(0, max_sx as isize) as usize) * ch;
    }
}

#[inline]
fn nearest_y_coord(dy: usize, src_h: usize, region_h: usize) -> usize {
    let scale_y = (src_h as f64) / (region_h as f64);
    let sy = (((dy as f64) + 0.5) * scale_y).floor() as isize;
    sy.clamp(0, (src_h - 1) as isize) as usize
}

/// Resample a single horizontal tile of width `tile_w` into `tile_out[..tile_w * C]` using
/// cached 16-bit Q7 horizontal blends (either exact 2:1 or general Q15) and SIMD vertical blend,
/// matching `imgproc::resize` **bit-for-bit (`0 LSB`)**.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_bilinear_tile_row_q7<const C: usize, H>(
    y0: usize,
    y1: usize,
    wy_q15: i16,
    tile_w: usize,
    row_buf0: &mut [u16],
    row_buf1: &mut [u16],
    cached_y: &mut [usize; 2],
    tile_out: &mut [u8],
    mut load_horiz: H,
) where
    H: FnMut(usize, &mut [u16]),
{
    let count = tile_w * C;
    let slot0 = if cached_y[0] == y0 {
        0
    } else if cached_y[1] == y0 {
        1
    } else {
        let s = usize::from(cached_y[0] == y1);
        if s == 0 {
            load_horiz(y0, &mut row_buf0[..count]);
        } else {
            load_horiz(y0, &mut row_buf1[..count]);
        }
        cached_y[s] = y0;
        s
    };
    let slot1 = if y1 == y0 {
        slot0
    } else if cached_y[0] == y1 {
        0
    } else if cached_y[1] == y1 {
        1
    } else {
        let s = 1 - slot0;
        if s == 0 {
            load_horiz(y1, &mut row_buf0[..count]);
        } else {
            load_horiz(y1, &mut row_buf1[..count]);
        }
        cached_y[s] = y1;
        s
    };

    let (top, bot): (&[u16], &[u16]) = match (slot0, slot1) {
        (0, 0) => (&row_buf0[..count], &row_buf0[..count]),
        (0, 1) => (&row_buf0[..count], &row_buf1[..count]),
        (1, 0) => (&row_buf1[..count], &row_buf0[..count]),
        _ => (&row_buf1[..count], &row_buf1[..count]),
    };

    crate::simd::resize_bilinear_vert_u16_row(top, bot, &mut tile_out[..count], wy_q15);
}

#[inline]
fn scatter_3ch_chw_tile<O: OutputElem>(
    tile_u8: &[u8],
    tile_w: usize,
    swap_rb: bool,
    lut: &NormLut,
    dst0: &mut [u8],
    dst1: &mut [u8],
    dst2: &mut [u8],
) {
    let (s0, s1, s2) = if swap_rb { (2, 1, 0) } else { (0, 1, 2) };
    let (pixels, _) = tile_u8[..tile_w * 3].as_chunks::<3>();
    for (k, px) in pixels.iter().enumerate() {
        let off = k * O::BYTES;
        O::write_at(dst0, off, lut, 0, px[s0]);
        O::write_at(dst1, off, lut, 1, px[s1]);
        O::write_at(dst2, off, lut, 2, px[s2]);
    }
}

#[inline]
fn scatter_3ch_hwc_tile<O: OutputElem>(
    tile_u8: &[u8],
    tile_w: usize,
    swap_rb: bool,
    lut: &NormLut,
    dst_row: &mut [u8],
) {
    let (s0, s1, s2) = if swap_rb { (2, 1, 0) } else { (0, 1, 2) };
    let pixel_bytes = 3 * O::BYTES;
    let (pixels, _) = tile_u8[..tile_w * 3].as_chunks::<3>();
    for (k, px) in pixels.iter().enumerate() {
        let base = k * pixel_bytes;
        O::write_at(dst_row, base, lut, 0, px[s0]);
        O::write_at(dst_row, base + O::BYTES, lut, 1, px[s1]);
        O::write_at(dst_row, base + 2 * O::BYTES, lut, 2, px[s2]);
    }
}

#[inline]
fn scatter_1ch_tile<O: OutputElem>(
    tile_u8: &[u8],
    tile_w: usize,
    lut: &NormLut,
    dst_row: &mut [u8],
) {
    for (k, &px) in tile_u8[..tile_w].iter().enumerate() {
        O::write_at(dst_row, k * O::BYTES, lut, 0, px);
    }
}

/// Single-pass 3-channel `HWC -> CHW` fused kernel (the hot path for YOLOv8 / ImageNet / CLIP).
///
/// Splits the contiguous CHW output buffer into 3 disjoint mutable channel planes (`p0`, `p1`,
/// `p2`) via safe `split_at_mut`, then dispatches row stripes across workers via
/// [`for_each_planar3_row_chunk_mut`]. Each worker operates exclusively on stack-allocated
/// `X_TILE = 128` pixel buffers (~6 KiB total), guaranteeing L1 cache residency and **0 heap
/// allocations** both sequentially and under `--features parallel`.
fn fused_3ch_chw<O: OutputElem>(src: &Mat, dst: &mut Mat, p: &FusedParams, lut: &NormLut) {
    let row_bytes = dst.step;
    let plane_bytes = p.dst_h * row_bytes;
    let (p0, rest) = dst.data[..plane_bytes * 3].split_at_mut(plane_bytes);
    let (p1, p2) = rest.split_at_mut(plane_bytes);

    let active_y_end = p.pad_y + p.region_h;
    let left_bytes = p.pad_x * O::BYTES;
    let right_start = (p.pad_x + p.region_w) * O::BYTES;
    let pad0 = p.pad_channel_src_val(0);
    let pad1 = p.pad_channel_src_val(1);
    let pad2 = p.pad_channel_src_val(2);
    // Identity fast path (e.g., 640x480 -> 640x640 letterbox where `scale == 1.0`) skips
    // resampling altogether and scatters source rows directly through `NormLut`.
    let is_identity = p.is_identity_region(src);
    let src_w = src.cols as usize;
    let src_h = src.rows as usize;
    let is_1x_horiz = src_w == p.region_w;
    let is_2x_horiz = src_w == p.region_w.saturating_mul(2);
    let hoist_general = !is_identity
        && p.interpolation == Interpolation::Bilinear
        && !is_1x_horiz
        && !is_2x_horiz
        && p.region_w <= X_HOIST_MAX;

    let mut hoisted_x0 = [0u32; X_HOIST_MAX];
    let mut hoisted_x1 = [0u32; X_HOIST_MAX];
    let mut hoisted_wx = [0i16; X_HOIST_MAX];
    if hoist_general {
        build_bilinear_x_lut_q15(
            src_w,
            p.region_w,
            0,
            p.region_w,
            &mut hoisted_x0,
            &mut hoisted_x1,
            &mut hoisted_wx,
        );
    }

    for_each_planar3_row_chunk_mut(
        p0,
        p1,
        p2,
        p.dst_h,
        p.dst_w,
        row_bytes,
        |r_start, c0, c1, c2| {
            let stripe_h = c0.len() / row_bytes;
            let stripe_end = r_start + stripe_h;

            // 1. Fill top/bottom border rows and left/right margins for rows in this stripe.
            for local_r in 0..stripe_h {
                let y = r_start + local_r;
                let off = local_r * row_bytes;
                let r0 = &mut c0[off..off + row_bytes];
                let r1 = &mut c1[off..off + row_bytes];
                let r2 = &mut c2[off..off + row_bytes];
                if y < p.pad_y || y >= active_y_end {
                    O::fill_span(r0, lut, 0, pad0);
                    O::fill_span(r1, lut, 1, pad1);
                    O::fill_span(r2, lut, 2, pad2);
                } else {
                    if left_bytes > 0 {
                        O::fill_span(&mut r0[..left_bytes], lut, 0, pad0);
                        O::fill_span(&mut r1[..left_bytes], lut, 1, pad1);
                        O::fill_span(&mut r2[..left_bytes], lut, 2, pad2);
                    }
                    if right_start < row_bytes {
                        O::fill_span(&mut r0[right_start..], lut, 0, pad0);
                        O::fill_span(&mut r1[right_start..], lut, 1, pad1);
                        O::fill_span(&mut r2[right_start..], lut, 2, pad2);
                    }
                }
            }

            // 2. Intersect this stripe with the active resized region `[pad_y .. active_y_end)`.
            let y_lo = r_start.max(p.pad_y);
            let y_hi = stripe_end.min(active_y_end);
            if y_lo >= y_hi {
                return;
            }

            if is_identity {
                for y in y_lo..y_hi {
                    let dy = y - p.pad_y;
                    let srow = src.row_bytes(dy as i32);
                    let off = (y - r_start) * row_bytes + left_bytes;
                    let span = p.region_w * O::BYTES;
                    scatter_3ch_chw_tile::<O>(
                        srow,
                        p.region_w,
                        p.swap_rb,
                        lut,
                        &mut c0[off..off + span],
                        &mut c1[off..off + span],
                        &mut c2[off..off + span],
                    );
                }
                return;
            }

            let mut tile_u8 = [0u8; X_TILE * 3];
            match p.interpolation {
                Interpolation::Nearest => {
                    let mut x_lut = [0usize; X_TILE];
                    let mut tx = 0usize;
                    while tx < p.region_w {
                        let tile_w = (p.region_w - tx).min(X_TILE);
                        build_nearest_x_lut(src_w, p.region_w, tx, tile_w, 3, &mut x_lut);
                        let x_off = left_bytes + tx * O::BYTES;
                        let span = tile_w * O::BYTES;
                        for y in y_lo..y_hi {
                            let sy = nearest_y_coord(y - p.pad_y, src_h, p.region_h);
                            let srow = src.row_bytes(sy as i32);
                            for (k, &si) in x_lut[..tile_w].iter().enumerate() {
                                let di = k * 3;
                                tile_u8[di] = srow[si];
                                tile_u8[di + 1] = srow[si + 1];
                                tile_u8[di + 2] = srow[si + 2];
                            }
                            let off = (y - r_start) * row_bytes + x_off;
                            scatter_3ch_chw_tile::<O>(
                                &tile_u8,
                                tile_w,
                                p.swap_rb,
                                lut,
                                &mut c0[off..off + span],
                                &mut c1[off..off + span],
                                &mut c2[off..off + span],
                            );
                        }
                        tx += tile_w;
                    }
                }
                Interpolation::Bilinear => {
                    if is_1x_horiz {
                        // Fast Path A (1:1 horizontal): direct vertical-only u8 SIMD blend.
                        for y in y_lo..y_hi {
                            let (y0, y1, wy_q15) =
                                bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                            let r0 = src.row_bytes(y0 as i32);
                            let off_base = (y - r_start) * row_bytes + left_bytes;
                            if y0 == y1 || wy_q15 == 0 {
                                let span = p.region_w * O::BYTES;
                                scatter_3ch_chw_tile::<O>(
                                    r0,
                                    p.region_w,
                                    p.swap_rb,
                                    lut,
                                    &mut c0[off_base..off_base + span],
                                    &mut c1[off_base..off_base + span],
                                    &mut c2[off_base..off_base + span],
                                );
                            } else {
                                let r1 = src.row_bytes(y1 as i32);
                                let mut tx = 0usize;
                                while tx < p.region_w {
                                    let tile_w = (p.region_w - tx).min(X_TILE);
                                    let b0 = tx * 3;
                                    let b1 = b0 + tile_w * 3;
                                    crate::simd::resize_bilinear_vert_u8_row(
                                        &r0[b0..b1],
                                        &r1[b0..b1],
                                        &mut tile_u8[..tile_w * 3],
                                        wy_q15,
                                    );
                                    let off = off_base + tx * O::BYTES;
                                    let span = tile_w * O::BYTES;
                                    scatter_3ch_chw_tile::<O>(
                                        &tile_u8,
                                        tile_w,
                                        p.swap_rb,
                                        lut,
                                        &mut c0[off..off + span],
                                        &mut c1[off..off + span],
                                        &mut c2[off..off + span],
                                    );
                                    tx += tile_w;
                                }
                            }
                        }
                    } else if is_2x_horiz {
                        // Fast Path B (2:1 horizontal): vectorized pair sum -> Q7 u16 + vertical SIMD.
                        let mut row_buf0 = [0u16; X_TILE * 3];
                        let mut row_buf1 = [0u16; X_TILE * 3];
                        let mut tx = 0usize;
                        while tx < p.region_w {
                            let tile_w = (p.region_w - tx).min(X_TILE);
                            let src_b0 = tx * 6;
                            let src_b1 = src_b0 + tile_w * 6;
                            let mut cached_y = [usize::MAX; 2];
                            let x_off = left_bytes + tx * O::BYTES;
                            let span = tile_w * O::BYTES;
                            for y in y_lo..y_hi {
                                let (y0, y1, wy_q15) =
                                    bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                                compute_bilinear_tile_row_q7::<3, _>(
                                    y0,
                                    y1,
                                    wy_q15,
                                    tile_w,
                                    &mut row_buf0,
                                    &mut row_buf1,
                                    &mut cached_y,
                                    &mut tile_u8,
                                    |sy, hbuf| {
                                        resize_bilinear_horiz_2x_dispatch(
                                            &src.row_bytes(sy as i32)[src_b0..src_b1],
                                            hbuf,
                                            3,
                                        );
                                    },
                                );
                                let off = (y - r_start) * row_bytes + x_off;
                                scatter_3ch_chw_tile::<O>(
                                    &tile_u8,
                                    tile_w,
                                    p.swap_rb,
                                    lut,
                                    &mut c0[off..off + span],
                                    &mut c1[off..off + span],
                                    &mut c2[off..off + span],
                                );
                            }
                            tx += tile_w;
                        }
                    } else {
                        // General arbitrary ratio: hoisted LUT (<=2048) or tile LUT + 16-bit SIMD.
                        let mut x0_tile = [0u32; X_TILE];
                        let mut x1_tile = [0u32; X_TILE];
                        let mut wx_tile = [0i16; X_TILE];
                        let mut row_buf0 = [0u16; X_TILE * 3];
                        let mut row_buf1 = [0u16; X_TILE * 3];
                        let mut tx = 0usize;
                        while tx < p.region_w {
                            let tile_w = (p.region_w - tx).min(X_TILE);
                            let (x0_s, x1_s, wx_s): (&[u32], &[u32], &[i16]) = if hoist_general {
                                (
                                    &hoisted_x0[tx..tx + tile_w],
                                    &hoisted_x1[tx..tx + tile_w],
                                    &hoisted_wx[tx..tx + tile_w],
                                )
                            } else {
                                build_bilinear_x_lut_q15(
                                    src_w,
                                    p.region_w,
                                    tx,
                                    tile_w,
                                    &mut x0_tile,
                                    &mut x1_tile,
                                    &mut wx_tile,
                                );
                                (&x0_tile[..tile_w], &x1_tile[..tile_w], &wx_tile[..tile_w])
                            };
                            let mut cached_y = [usize::MAX; 2];
                            let x_off = left_bytes + tx * O::BYTES;
                            let span = tile_w * O::BYTES;
                            for y in y_lo..y_hi {
                                let (y0, y1, wy_q15) =
                                    bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                                compute_bilinear_tile_row_q7::<3, _>(
                                    y0,
                                    y1,
                                    wy_q15,
                                    tile_w,
                                    &mut row_buf0,
                                    &mut row_buf1,
                                    &mut cached_y,
                                    &mut tile_u8,
                                    |sy, hbuf| {
                                        resize_bilinear_horiz_dispatch(
                                            src.row_bytes(sy as i32),
                                            x0_s,
                                            x1_s,
                                            wx_s,
                                            hbuf,
                                            3,
                                        );
                                    },
                                );
                                let off = (y - r_start) * row_bytes + x_off;
                                scatter_3ch_chw_tile::<O>(
                                    &tile_u8,
                                    tile_w,
                                    p.swap_rb,
                                    lut,
                                    &mut c0[off..off + span],
                                    &mut c1[off..off + span],
                                    &mut c2[off..off + span],
                                );
                            }
                            tx += tile_w;
                        }
                    }
                }
            }
        },
    );
}

fn fill_hwc_3ch_pad<O: OutputElem>(span: &mut [u8], lut: &NormLut, p: &FusedParams) {
    let pixel_bytes = 3 * O::BYTES;
    let pad0 = p.pad_channel_src_val(0);
    let pad1 = p.pad_channel_src_val(1);
    let pad2 = p.pad_channel_src_val(2);
    for px in span.chunks_exact_mut(pixel_bytes) {
        O::write_at(px, 0, lut, 0, pad0);
        O::write_at(px, O::BYTES, lut, 1, pad1);
        O::write_at(px, 2 * O::BYTES, lut, 2, pad2);
    }
}

fn fused_3ch_hwc<O: OutputElem>(src: &Mat, dst: &mut Mat, p: &FusedParams, lut: &NormLut) {
    let row_bytes = dst.step;
    let pixel_bytes = 3 * O::BYTES;
    let active_y_end = p.pad_y + p.region_h;
    let left_bytes = p.pad_x * pixel_bytes;
    let right_start = (p.pad_x + p.region_w) * pixel_bytes;
    let is_identity = p.is_identity_region(src);
    let src_w = src.cols as usize;
    let src_h = src.rows as usize;
    let is_1x_horiz = src_w == p.region_w;
    let is_2x_horiz = src_w == p.region_w.saturating_mul(2);
    let hoist_general = !is_identity
        && p.interpolation == Interpolation::Bilinear
        && !is_1x_horiz
        && !is_2x_horiz
        && p.region_w <= X_HOIST_MAX;

    let mut hoisted_x0 = [0u32; X_HOIST_MAX];
    let mut hoisted_x1 = [0u32; X_HOIST_MAX];
    let mut hoisted_wx = [0i16; X_HOIST_MAX];
    if hoist_general {
        build_bilinear_x_lut_q15(
            src_w,
            p.region_w,
            0,
            p.region_w,
            &mut hoisted_x0,
            &mut hoisted_x1,
            &mut hoisted_wx,
        );
    }

    for_each_uniform_row_stripe_mut(
        &mut dst.data,
        p.dst_h,
        p.dst_w,
        row_bytes,
        |r_start, chunk| {
            let stripe_h = chunk.len() / row_bytes;
            let stripe_end = r_start + stripe_h;

            for local_r in 0..stripe_h {
                let y = r_start + local_r;
                let row = &mut chunk[local_r * row_bytes..(local_r + 1) * row_bytes];
                if y < p.pad_y || y >= active_y_end {
                    fill_hwc_3ch_pad::<O>(row, lut, p);
                } else {
                    if left_bytes > 0 {
                        fill_hwc_3ch_pad::<O>(&mut row[..left_bytes], lut, p);
                    }
                    if right_start < row_bytes {
                        fill_hwc_3ch_pad::<O>(&mut row[right_start..], lut, p);
                    }
                }
            }

            let y_lo = r_start.max(p.pad_y);
            let y_hi = stripe_end.min(active_y_end);
            if y_lo >= y_hi {
                return;
            }

            if is_identity {
                let span = p.region_w * pixel_bytes;
                for y in y_lo..y_hi {
                    let srow = src.row_bytes((y - p.pad_y) as i32);
                    let off = (y - r_start) * row_bytes + left_bytes;
                    scatter_3ch_hwc_tile::<O>(
                        srow,
                        p.region_w,
                        p.swap_rb,
                        lut,
                        &mut chunk[off..off + span],
                    );
                }
                return;
            }

            let mut tile_u8 = [0u8; X_TILE * 3];
            match p.interpolation {
                Interpolation::Nearest => {
                    let mut x_lut = [0usize; X_TILE];
                    let mut tx = 0usize;
                    while tx < p.region_w {
                        let tile_w = (p.region_w - tx).min(X_TILE);
                        build_nearest_x_lut(src_w, p.region_w, tx, tile_w, 3, &mut x_lut);
                        let x_off = left_bytes + tx * pixel_bytes;
                        let span = tile_w * pixel_bytes;
                        for y in y_lo..y_hi {
                            let sy = nearest_y_coord(y - p.pad_y, src_h, p.region_h);
                            let srow = src.row_bytes(sy as i32);
                            for (k, &si) in x_lut[..tile_w].iter().enumerate() {
                                let di = k * 3;
                                tile_u8[di] = srow[si];
                                tile_u8[di + 1] = srow[si + 1];
                                tile_u8[di + 2] = srow[si + 2];
                            }
                            let off = (y - r_start) * row_bytes + x_off;
                            scatter_3ch_hwc_tile::<O>(
                                &tile_u8,
                                tile_w,
                                p.swap_rb,
                                lut,
                                &mut chunk[off..off + span],
                            );
                        }
                        tx += tile_w;
                    }
                }
                Interpolation::Bilinear => {
                    if is_1x_horiz {
                        for y in y_lo..y_hi {
                            let (y0, y1, wy_q15) =
                                bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                            let r0 = src.row_bytes(y0 as i32);
                            let off_base = (y - r_start) * row_bytes + left_bytes;
                            if y0 == y1 || wy_q15 == 0 {
                                let span = p.region_w * pixel_bytes;
                                scatter_3ch_hwc_tile::<O>(
                                    r0,
                                    p.region_w,
                                    p.swap_rb,
                                    lut,
                                    &mut chunk[off_base..off_base + span],
                                );
                            } else {
                                let r1 = src.row_bytes(y1 as i32);
                                let mut tx = 0usize;
                                while tx < p.region_w {
                                    let tile_w = (p.region_w - tx).min(X_TILE);
                                    let b0 = tx * 3;
                                    let b1 = b0 + tile_w * 3;
                                    crate::simd::resize_bilinear_vert_u8_row(
                                        &r0[b0..b1],
                                        &r1[b0..b1],
                                        &mut tile_u8[..tile_w * 3],
                                        wy_q15,
                                    );
                                    let off = off_base + tx * pixel_bytes;
                                    let span = tile_w * pixel_bytes;
                                    scatter_3ch_hwc_tile::<O>(
                                        &tile_u8,
                                        tile_w,
                                        p.swap_rb,
                                        lut,
                                        &mut chunk[off..off + span],
                                    );
                                    tx += tile_w;
                                }
                            }
                        }
                    } else if is_2x_horiz {
                        let mut row_buf0 = [0u16; X_TILE * 3];
                        let mut row_buf1 = [0u16; X_TILE * 3];
                        let mut tx = 0usize;
                        while tx < p.region_w {
                            let tile_w = (p.region_w - tx).min(X_TILE);
                            let src_b0 = tx * 6;
                            let src_b1 = src_b0 + tile_w * 6;
                            let mut cached_y = [usize::MAX; 2];
                            let x_off = left_bytes + tx * pixel_bytes;
                            let span = tile_w * pixel_bytes;
                            for y in y_lo..y_hi {
                                let (y0, y1, wy_q15) =
                                    bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                                compute_bilinear_tile_row_q7::<3, _>(
                                    y0,
                                    y1,
                                    wy_q15,
                                    tile_w,
                                    &mut row_buf0,
                                    &mut row_buf1,
                                    &mut cached_y,
                                    &mut tile_u8,
                                    |sy, hbuf| {
                                        resize_bilinear_horiz_2x_dispatch(
                                            &src.row_bytes(sy as i32)[src_b0..src_b1],
                                            hbuf,
                                            3,
                                        );
                                    },
                                );
                                let off = (y - r_start) * row_bytes + x_off;
                                scatter_3ch_hwc_tile::<O>(
                                    &tile_u8,
                                    tile_w,
                                    p.swap_rb,
                                    lut,
                                    &mut chunk[off..off + span],
                                );
                            }
                            tx += tile_w;
                        }
                    } else {
                        let mut x0_tile = [0u32; X_TILE];
                        let mut x1_tile = [0u32; X_TILE];
                        let mut wx_tile = [0i16; X_TILE];
                        let mut row_buf0 = [0u16; X_TILE * 3];
                        let mut row_buf1 = [0u16; X_TILE * 3];
                        let mut tx = 0usize;
                        while tx < p.region_w {
                            let tile_w = (p.region_w - tx).min(X_TILE);
                            let (x0_s, x1_s, wx_s): (&[u32], &[u32], &[i16]) = if hoist_general {
                                (
                                    &hoisted_x0[tx..tx + tile_w],
                                    &hoisted_x1[tx..tx + tile_w],
                                    &hoisted_wx[tx..tx + tile_w],
                                )
                            } else {
                                build_bilinear_x_lut_q15(
                                    src_w,
                                    p.region_w,
                                    tx,
                                    tile_w,
                                    &mut x0_tile,
                                    &mut x1_tile,
                                    &mut wx_tile,
                                );
                                (&x0_tile[..tile_w], &x1_tile[..tile_w], &wx_tile[..tile_w])
                            };
                            let mut cached_y = [usize::MAX; 2];
                            let x_off = left_bytes + tx * pixel_bytes;
                            let span = tile_w * pixel_bytes;
                            for y in y_lo..y_hi {
                                let (y0, y1, wy_q15) =
                                    bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                                compute_bilinear_tile_row_q7::<3, _>(
                                    y0,
                                    y1,
                                    wy_q15,
                                    tile_w,
                                    &mut row_buf0,
                                    &mut row_buf1,
                                    &mut cached_y,
                                    &mut tile_u8,
                                    |sy, hbuf| {
                                        resize_bilinear_horiz_dispatch(
                                            src.row_bytes(sy as i32),
                                            x0_s,
                                            x1_s,
                                            wx_s,
                                            hbuf,
                                            3,
                                        );
                                    },
                                );
                                let off = (y - r_start) * row_bytes + x_off;
                                scatter_3ch_hwc_tile::<O>(
                                    &tile_u8,
                                    tile_w,
                                    p.swap_rb,
                                    lut,
                                    &mut chunk[off..off + span],
                                );
                            }
                            tx += tile_w;
                        }
                    }
                }
            }
        },
    );
}

fn fused_1ch<O: OutputElem>(src: &Mat, dst: &mut Mat, p: &FusedParams, lut: &NormLut) {
    let row_bytes = dst.step;
    let active_y_end = p.pad_y + p.region_h;
    let left_bytes = p.pad_x * O::BYTES;
    let right_start = (p.pad_x + p.region_w) * O::BYTES;
    let pad0 = p.pad_color.v0;
    let is_identity = p.is_identity_region(src);
    let src_w = src.cols as usize;
    let src_h = src.rows as usize;
    let is_1x_horiz = src_w == p.region_w;
    let is_2x_horiz = src_w == p.region_w.saturating_mul(2);
    let hoist_general = !is_identity
        && p.interpolation == Interpolation::Bilinear
        && !is_1x_horiz
        && !is_2x_horiz
        && p.region_w <= X_HOIST_MAX;

    let mut hoisted_x0 = [0u32; X_HOIST_MAX];
    let mut hoisted_x1 = [0u32; X_HOIST_MAX];
    let mut hoisted_wx = [0i16; X_HOIST_MAX];
    if hoist_general {
        build_bilinear_x_lut_q15(
            src_w,
            p.region_w,
            0,
            p.region_w,
            &mut hoisted_x0,
            &mut hoisted_x1,
            &mut hoisted_wx,
        );
    }

    for_each_uniform_row_stripe_mut(
        &mut dst.data,
        p.dst_h,
        p.dst_w,
        row_bytes,
        |r_start, chunk| {
            let stripe_h = chunk.len() / row_bytes;
            let stripe_end = r_start + stripe_h;

            for local_r in 0..stripe_h {
                let y = r_start + local_r;
                let row = &mut chunk[local_r * row_bytes..(local_r + 1) * row_bytes];
                if y < p.pad_y || y >= active_y_end {
                    O::fill_span(row, lut, 0, pad0);
                } else {
                    if left_bytes > 0 {
                        O::fill_span(&mut row[..left_bytes], lut, 0, pad0);
                    }
                    if right_start < row_bytes {
                        O::fill_span(&mut row[right_start..], lut, 0, pad0);
                    }
                }
            }

            let y_lo = r_start.max(p.pad_y);
            let y_hi = stripe_end.min(active_y_end);
            if y_lo >= y_hi {
                return;
            }

            if is_identity {
                let span = p.region_w * O::BYTES;
                for y in y_lo..y_hi {
                    let srow = src.row_bytes((y - p.pad_y) as i32);
                    let off = (y - r_start) * row_bytes + left_bytes;
                    scatter_1ch_tile::<O>(srow, p.region_w, lut, &mut chunk[off..off + span]);
                }
                return;
            }

            let mut tile_u8 = [0u8; X_TILE];
            match p.interpolation {
                Interpolation::Nearest => {
                    let mut x_lut = [0usize; X_TILE];
                    let mut tx = 0usize;
                    while tx < p.region_w {
                        let tile_w = (p.region_w - tx).min(X_TILE);
                        build_nearest_x_lut(src_w, p.region_w, tx, tile_w, 1, &mut x_lut);
                        let x_off = left_bytes + tx * O::BYTES;
                        let span = tile_w * O::BYTES;
                        for y in y_lo..y_hi {
                            let sy = nearest_y_coord(y - p.pad_y, src_h, p.region_h);
                            let srow = src.row_bytes(sy as i32);
                            for k in 0..tile_w {
                                tile_u8[k] = srow[x_lut[k]];
                            }
                            let off = (y - r_start) * row_bytes + x_off;
                            scatter_1ch_tile::<O>(
                                &tile_u8,
                                tile_w,
                                lut,
                                &mut chunk[off..off + span],
                            );
                        }
                        tx += tile_w;
                    }
                }
                Interpolation::Bilinear => {
                    if is_1x_horiz {
                        for y in y_lo..y_hi {
                            let (y0, y1, wy_q15) =
                                bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                            let r0 = src.row_bytes(y0 as i32);
                            let off_base = (y - r_start) * row_bytes + left_bytes;
                            if y0 == y1 || wy_q15 == 0 {
                                let span = p.region_w * O::BYTES;
                                scatter_1ch_tile::<O>(
                                    r0,
                                    p.region_w,
                                    lut,
                                    &mut chunk[off_base..off_base + span],
                                );
                            } else {
                                let r1 = src.row_bytes(y1 as i32);
                                let mut tx = 0usize;
                                while tx < p.region_w {
                                    let tile_w = (p.region_w - tx).min(X_TILE);
                                    crate::simd::resize_bilinear_vert_u8_row(
                                        &r0[tx..tx + tile_w],
                                        &r1[tx..tx + tile_w],
                                        &mut tile_u8[..tile_w],
                                        wy_q15,
                                    );
                                    let off = off_base + tx * O::BYTES;
                                    let span = tile_w * O::BYTES;
                                    scatter_1ch_tile::<O>(
                                        &tile_u8,
                                        tile_w,
                                        lut,
                                        &mut chunk[off..off + span],
                                    );
                                    tx += tile_w;
                                }
                            }
                        }
                    } else if is_2x_horiz {
                        let mut row_buf0 = [0u16; X_TILE];
                        let mut row_buf1 = [0u16; X_TILE];
                        let mut tx = 0usize;
                        while tx < p.region_w {
                            let tile_w = (p.region_w - tx).min(X_TILE);
                            let src_b0 = tx * 2;
                            let src_b1 = src_b0 + tile_w * 2;
                            let mut cached_y = [usize::MAX; 2];
                            let x_off = left_bytes + tx * O::BYTES;
                            let span = tile_w * O::BYTES;
                            for y in y_lo..y_hi {
                                let (y0, y1, wy_q15) =
                                    bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                                compute_bilinear_tile_row_q7::<1, _>(
                                    y0,
                                    y1,
                                    wy_q15,
                                    tile_w,
                                    &mut row_buf0,
                                    &mut row_buf1,
                                    &mut cached_y,
                                    &mut tile_u8,
                                    |sy, hbuf| {
                                        resize_bilinear_horiz_2x_dispatch(
                                            &src.row_bytes(sy as i32)[src_b0..src_b1],
                                            hbuf,
                                            1,
                                        );
                                    },
                                );
                                let off = (y - r_start) * row_bytes + x_off;
                                scatter_1ch_tile::<O>(
                                    &tile_u8,
                                    tile_w,
                                    lut,
                                    &mut chunk[off..off + span],
                                );
                            }
                            tx += tile_w;
                        }
                    } else {
                        let mut x0_tile = [0u32; X_TILE];
                        let mut x1_tile = [0u32; X_TILE];
                        let mut wx_tile = [0i16; X_TILE];
                        let mut row_buf0 = [0u16; X_TILE];
                        let mut row_buf1 = [0u16; X_TILE];
                        let mut tx = 0usize;
                        while tx < p.region_w {
                            let tile_w = (p.region_w - tx).min(X_TILE);
                            let (x0_s, x1_s, wx_s): (&[u32], &[u32], &[i16]) = if hoist_general {
                                (
                                    &hoisted_x0[tx..tx + tile_w],
                                    &hoisted_x1[tx..tx + tile_w],
                                    &hoisted_wx[tx..tx + tile_w],
                                )
                            } else {
                                build_bilinear_x_lut_q15(
                                    src_w,
                                    p.region_w,
                                    tx,
                                    tile_w,
                                    &mut x0_tile,
                                    &mut x1_tile,
                                    &mut wx_tile,
                                );
                                (&x0_tile[..tile_w], &x1_tile[..tile_w], &wx_tile[..tile_w])
                            };
                            let mut cached_y = [usize::MAX; 2];
                            let x_off = left_bytes + tx * O::BYTES;
                            let span = tile_w * O::BYTES;
                            for y in y_lo..y_hi {
                                let (y0, y1, wy_q15) =
                                    bilinear_y_coords_q15(y - p.pad_y, src_h, p.region_h);
                                compute_bilinear_tile_row_q7::<1, _>(
                                    y0,
                                    y1,
                                    wy_q15,
                                    tile_w,
                                    &mut row_buf0,
                                    &mut row_buf1,
                                    &mut cached_y,
                                    &mut tile_u8,
                                    |sy, hbuf| {
                                        resize_bilinear_horiz_dispatch(
                                            src.row_bytes(sy as i32),
                                            x0_s,
                                            x1_s,
                                            wx_s,
                                            hbuf,
                                            1,
                                        );
                                    },
                                );
                                let off = (y - r_start) * row_bytes + x_off;
                                scatter_1ch_tile::<O>(
                                    &tile_u8,
                                    tile_w,
                                    lut,
                                    &mut chunk[off..off + span],
                                );
                            }
                            tx += tile_w;
                        }
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgproc::{cvt_color, letterbox, resize, ColorConversionCode};

    fn make_strided(rows: i32, cols: i32, channels: u8, pad: usize) -> Mat {
        let ch = usize::from(channels);
        let step = (cols as usize) * ch + pad;
        let mut data = vec![0xA5u8; (rows as usize) * step];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                for k in 0..ch {
                    data[r * step + c * ch + k] =
                        ((r * 41 + c * 23 + k * 79 + (r ^ c) * 11) & 0xFF) as u8;
                }
            }
        }
        Mat::from_raw_parts(data, rows, cols, step, channels, ElementType::U8).unwrap()
    }

    /// Reference 4-pass pipeline (`letterbox`/`resize` -> `cvt_color` -> normalize -> layout).
    fn reference_blob(src: &Mat, cfg: &BlobConfig) -> (Mat, Option<LetterboxInfo>) {
        let (resized, info) = match cfg.resize_mode {
            BlobResizeMode::Resize => (
                resize(src, cfg.width, cfg.height, cfg.interpolation).unwrap(),
                None,
            ),
            BlobResizeMode::Letterbox { pad_color } => {
                let (m, info) =
                    letterbox(src, cfg.width, cfg.height, pad_color, cfg.interpolation).unwrap();
                (m, Some(info))
            }
        };
        let ordered = if cfg.swap_rb && src.channels == 3 {
            cvt_color(&resized, ColorConversionCode::BgrToRgb).unwrap()
        } else {
            resized
        };

        let mut out = Mat::try_new_with_layout(
            cfg.height,
            cfg.width,
            src.channels,
            cfg.elem_type,
            cfg.layout,
        )
        .unwrap();
        let ch = usize::from(src.channels);
        let h = cfg.height as usize;
        let w = cfg.width as usize;

        for y in 0..h {
            let srow = ordered.row_bytes(y as i32);
            for x in 0..w {
                for c in 0..ch {
                    let px = srow[x * ch + c];
                    let norm = ((px as f32) * cfg.scale - cfg.mean[c]) / cfg.std[c];
                    let bytes: &[u8] = match cfg.elem_type {
                        ElementType::F32 => &norm.to_ne_bytes()[..],
                        ElementType::F16 => &F16::from_f32(norm).to_ne_bytes()[..],
                        _ => unreachable!(),
                    };
                    let elem_sz = cfg.elem_type.byte_size();
                    match cfg.layout {
                        TensorLayout::Chw => {
                            let row_mut = out.try_plane_row_bytes_mut(c as u8, y as i32).unwrap();
                            row_mut[x * elem_sz..(x + 1) * elem_sz].copy_from_slice(bytes);
                        }
                        TensorLayout::Hwc => {
                            let row_mut = out.row_bytes_mut(y as i32);
                            let off = (x * ch + c) * elem_sz;
                            row_mut[off..off + elem_sz].copy_from_slice(bytes);
                        }
                    }
                }
            }
        }
        (out, info)
    }

    #[test]
    fn fused_blob_matches_reference_4pass_bit_exact_across_presets_layouts_and_types() {
        let bgr = make_strided(97, 143, 3, 19);
        let gray = make_strided(97, 143, 1, 13);

        let configs = [
            // YOLOv8 letterbox (pad_y > 0), F32 & F16, CHW & HWC
            BlobConfig::yolov8(160, 160),
            BlobConfig::yolov8(160, 160).with_elem_type(ElementType::F16),
            BlobConfig::yolov8(160, 160).with_layout(TensorLayout::Hwc),
            BlobConfig::yolov8(160, 160)
                .with_layout(TensorLayout::Hwc)
                .with_elem_type(ElementType::F16),
            // Portrait / wide canvas letterbox (pad_x > 0) with non-uniform BGR pad_color!
            BlobConfig::yolov8(263, 89)
                .with_resize_mode(BlobResizeMode::Letterbox {
                    pad_color: Scalar::new(11, 77, 213),
                })
                .with_interpolation(Interpolation::Nearest),
            BlobConfig::yolov8(263, 89).with_resize_mode(BlobResizeMode::Letterbox {
                pad_color: Scalar::new(11, 77, 213),
            }),
            // ImageNet & VLA CLIP presets (> X_TILE=128)
            BlobConfig::imagenet(224, 224),
            BlobConfig::vla_clip(224, 224).with_elem_type(ElementType::F16),
            // No swap_rb & identity dimensions (exact 1:1 region)
            BlobConfig::imagenet(143, 97).with_swap_rb(false),
            BlobConfig::yolov8(143, 97).with_swap_rb(true),
            // Explicit 1:1 horizontal vertical-only bilinear (`src_w == region_w`, `src_h != region_h`)
            BlobConfig::imagenet(143, 121).with_swap_rb(true),
            BlobConfig::imagenet(143, 63)
                .with_swap_rb(false)
                .with_layout(TensorLayout::Hwc)
                .with_elem_type(ElementType::F16),
        ];

        let mut dst = Mat::empty();
        for cfg in configs {
            let (exp, exp_info) = reference_blob(&bgr, &cfg);
            let got_info = blob_from_image_into(&bgr, &mut dst, &cfg).unwrap();
            assert_eq!(got_info, exp_info, "info mismatch for {cfg:?}");
            assert_eq!(dst.rows, exp.rows);
            assert_eq!(dst.cols, exp.cols);
            assert_eq!(dst.channels, exp.channels);
            assert_eq!(dst.elem_type, exp.elem_type);
            assert_eq!(dst.layout, exp.layout);
            assert_eq!(dst.data, exp.data, "3ch data mismatch for {cfg:?}");
        }

        // Exact 2:1 horizontal decimation (`src_w == 2 * region_w`) across Letterbox/Resize, CHW/HWC, F32/F16
        let bgr_2x = make_strided(72, 160, 3, 13);
        let gray_2x = make_strided(72, 160, 1, 9);
        for cfg in [
            BlobConfig::yolov8(80, 80),
            BlobConfig::yolov8(80, 80)
                .with_swap_rb(false)
                .with_elem_type(ElementType::F16),
            BlobConfig::imagenet(80, 53).with_layout(TensorLayout::Hwc),
            BlobConfig::imagenet(80, 36).with_elem_type(ElementType::F16),
        ] {
            for src in [&bgr_2x, &gray_2x] {
                let (exp, exp_info) = reference_blob(src, &cfg);
                let got_info = blob_from_image_into(src, &mut dst, &cfg).unwrap();
                assert_eq!(got_info, exp_info);
                assert_eq!(
                    dst.data, exp.data,
                    "2:1 blob {}ch mismatch for {cfg:?}",
                    src.channels
                );
            }
        }

        // 1-channel grayscale across F32/F16, CHW/HWC, Resize/Letterbox, Nearest/Bilinear
        for cfg in [
            BlobConfig::yolov8(160, 120),
            BlobConfig::yolov8(240, 80).with_elem_type(ElementType::F16),
            BlobConfig::imagenet(143, 97).with_layout(TensorLayout::Hwc),
            BlobConfig::vla_clip(173, 131)
                .with_interpolation(Interpolation::Nearest)
                .with_elem_type(ElementType::F16),
        ] {
            let (exp, exp_info) = reference_blob(&gray, &cfg);
            let (got, got_info) = blob_from_image(&gray, &cfg).unwrap();
            assert_eq!(got_info, exp_info);
            assert_eq!(got.data, exp.data, "1ch data mismatch for {cfg:?}");
        }
    }

    #[test]
    fn blob_validation_preserves_dst_strong_exception_safety() {
        let bgr = make_strided(16, 24, 3, 0);
        let mut dst = Mat::try_new_with_type(8, 8, 3, ElementType::F32).unwrap();
        dst.data.fill(0x5A);
        let snapshot = dst.data.clone();

        // Empty source
        assert!(matches!(
            blob_from_image_into(&Mat::empty(), &mut dst, &BlobConfig::yolov8(32, 32)),
            Err(RustCvError::InvalidDimensions(_))
        ));
        // CHW source rejected
        let chw_src = Mat::try_new_chw(16, 24, 3, ElementType::U8).unwrap();
        assert!(matches!(
            blob_from_image_into(&chw_src, &mut dst, &BlobConfig::yolov8(32, 32)),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        // Non-U8 source rejected
        let f32_src = Mat::try_new_with_type(16, 24, 3, ElementType::F32).unwrap();
        assert!(matches!(
            blob_from_image_into(&f32_src, &mut dst, &BlobConfig::yolov8(32, 32)),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        // 4ch source rejected
        let bgra_src = make_strided(16, 24, 4, 0);
        assert!(matches!(
            blob_from_image_into(&bgra_src, &mut dst, &BlobConfig::yolov8(32, 32)),
            Err(RustCvError::UnsupportedChannels { .. })
        ));
        // Bad target dims / output elem_type / non-finite or zero std
        assert!(matches!(
            blob_from_image_into(&bgr, &mut dst, &BlobConfig::yolov8(0, 32)),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            blob_from_image_into(
                &bgr,
                &mut dst,
                &BlobConfig::yolov8(32, 32).with_elem_type(ElementType::U8)
            ),
            Err(RustCvError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            blob_from_image_into(
                &bgr,
                &mut dst,
                &BlobConfig::yolov8(32, 32).with_std([1.0, 0.0, 1.0])
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            blob_from_image_into(
                &bgr,
                &mut dst,
                &BlobConfig::yolov8(32, 32).with_scale(f32::NAN)
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        // Negative zero std, +/-Inf params, F32 & F16 normalization overflow, truncated src
        assert!(matches!(
            blob_from_image_into(
                &bgr,
                &mut dst,
                &BlobConfig::yolov8(32, 32).with_std([1.0, -0.0, 1.0])
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            blob_from_image_into(
                &bgr,
                &mut dst,
                &BlobConfig::yolov8(32, 32).with_mean([f32::INFINITY, 0.0, 0.0])
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            blob_from_image_into(
                &bgr,
                &mut dst,
                &BlobConfig::yolov8(32, 32)
                    .with_scale(1e38)
                    .with_std([1e-5, 1.0, 1.0])
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        assert!(matches!(
            blob_from_image_into(
                &bgr,
                &mut dst,
                &BlobConfig::yolov8(32, 32)
                    .with_elem_type(ElementType::F16)
                    .with_scale(1000.0)
            ),
            Err(RustCvError::InvalidDimensions(_))
        ));
        let mut truncated = bgr.clone();
        truncated.data.truncate(10);
        assert!(matches!(
            blob_from_image_into(&truncated, &mut dst, &BlobConfig::yolov8(32, 32)),
            Err(RustCvError::InvalidDimensions(_))
        ));

        // Strong exception safety: dst untouched across all failures
        assert_eq!(dst.rows, 8);
        assert_eq!(dst.cols, 8);
        assert_eq!(dst.data, snapshot);

        // Identity region (`src == region`) with non-zero pad_x / pad_y AND reusing an
        // aligned padded-stride `dst` resets `dst.step` cleanly.
        let mut aligned_dst = Mat::try_new_aligned(
            32,
            33,
            3,
            ElementType::F32,
            TensorLayout::Chw,
            crate::core::aligned::SIMD_ALIGN,
        )
        .unwrap();
        assert!(aligned_dst.step > 33 * 4);
        for &(dst_w, dst_h) in &[(24, 32), (40, 16)] {
            let cfg =
                BlobConfig::yolov8(dst_w, dst_h).with_resize_mode(BlobResizeMode::Letterbox {
                    pad_color: Scalar::new(10, 20, 30),
                });
            let (exp, exp_info) = reference_blob(&bgr, &cfg);
            let got_info = blob_from_image_into(&bgr, &mut aligned_dst, &cfg).unwrap();
            assert_eq!(got_info, exp_info);
            assert_eq!(aligned_dst.step, (dst_w as usize) * 4);
            assert_eq!(aligned_dst.data, exp.data);
        }
    }

    #[test]
    fn blob_edge_dimensions_1x1_and_thin_strips_never_panic() {
        for &(r, c) in &[(1, 1), (1, 17), (17, 1)] {
            let src = make_strided(r, c, 3, 5);
            for cfg in [
                BlobConfig::yolov8(1, 1),
                BlobConfig::yolov8(19, 7),
                BlobConfig::imagenet(7, 19).with_elem_type(ElementType::F16),
            ] {
                let (exp, exp_info) = reference_blob(&src, &cfg);
                let (got, got_info) = blob_from_image(&src, &cfg).unwrap();
                assert_eq!(got_info, exp_info);
                assert_eq!(got.data, exp.data, "edge {r}x{c} -> {cfg:?} mismatch");
            }
        }
    }
}
