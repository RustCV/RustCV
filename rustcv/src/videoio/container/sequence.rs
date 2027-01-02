//! OpenCV-compatible image-sequence reader ([`ImageSequenceReader`]) and writer
//! ([`ImageSequenceWriter`]) backed by [`crate::imgcodecs`].
//!
//! Supports both printf-style numbered file patterns (e.g., `frame_%04d.png`, `img_%d.jpg`)
//! and directory paths containing lexicographically sorted `.png`, `.jpg`/`.jpeg`, or `.bmp`
//! images.

use std::path::{Path, PathBuf};

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};
use crate::imgcodecs::{imread_with_limits, imwrite, ImageDecodeLimits, ImreadMode};
use crate::videoio::packet::{VideoCodec, VideoDecodeLimits, VideoStreamInfo};

/// Parse a printf-style decimal sequence pattern (`%d` or `%0Nd`, `N in 1..=16`) located
/// strictly inside the **filename component** (never matching `%` inside parent directories such
/// as `/tmp/100%done/clip.mp4`) and ending in a supported image extension (`.png`, `.jpg`,
/// `.jpeg`, or `.bmp`).
///
/// Returns `(prefix, zero_pad_width, suffix)` where `prefix` includes any parent directory path.
pub(crate) fn parse_printf_pattern(pattern: &str) -> Option<(&str, usize, &str)> {
    // Isolate the filename component (after the last `/` or `\`).
    let fname_start = pattern.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    let fname = &pattern[fname_start..];
    let pct_rel = fname.find('%')?;
    let pct = fname_start + pct_rel;
    let prefix = &pattern[..pct];
    let rest = &pattern[pct + 1..];
    let d_pos = rest.find('d')?;
    let spec = &rest[..d_pos];
    let suffix = &rest[d_pos + 1..];

    // Guard against path separators inside the remainder and require a supported image extension.
    if suffix.contains(['/', '\\']) || !is_supported_image_ext(Path::new(fname)) {
        return None;
    }

    let width = if spec.is_empty() {
        0
    } else {
        let digits = spec.strip_prefix('0').unwrap_or(spec);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let parsed: usize = digits.parse().ok()?;
        if parsed == 0 || parsed > 16 {
            return None;
        }
        parsed
    };

    Some((prefix, width, suffix))
}

/// Format frame `index` against a parsed `(prefix, width, suffix)` printf pattern.
fn format_pattern_path(prefix: &str, width: usize, suffix: &str, index: u64) -> PathBuf {
    if width == 0 {
        PathBuf::from(format!("{prefix}{index}{suffix}"))
    } else {
        PathBuf::from(format!("{prefix}{index:0width$}{suffix}"))
    }
}

/// Returns `true` if `path` has a supported image file extension (`.png`, `.jpg`, `.jpeg`, `.bmp`).
fn is_supported_image_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            ext.eq_ignore_ascii_case("png")
                || ext.eq_ignore_ascii_case("jpg")
                || ext.eq_ignore_ascii_case("jpeg")
                || ext.eq_ignore_ascii_case("bmp")
        })
        .unwrap_or(false)
}

/// Sequential & seekable reader over a numbered image sequence or image directory.
pub struct ImageSequenceReader {
    paths: Vec<PathBuf>,
    cursor: usize,
    info: VideoStreamInfo,
    img_limits: ImageDecodeLimits,
}

impl ImageSequenceReader {
    /// Open an image sequence from either a directory of images or a printf pattern
    /// (e.g. `frame_%04d.png`), enforcing [`VideoDecodeLimits`].
    pub fn open_with_limits(path: &Path, limits: VideoDecodeLimits) -> Result<Self> {
        let paths = if path.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(path)?
                .filter_map(|e| e.ok().map(|de| de.path()))
                .filter(|p| p.is_file() && is_supported_image_ext(p))
                .collect();
            entries.sort();
            if entries.len() > limits.max_frames {
                return Err(RustCvError::MemoryLimitExceeded(format!(
                    "image sequence directory contains {} files, exceeding max_frames ({})",
                    entries.len(),
                    limits.max_frames
                )));
            }
            entries
        } else if let Some((prefix, width, suffix)) = path.to_str().and_then(parse_printf_pattern) {
            // Match OpenCV convention: probe index 0 first, then index 1.
            let p0 = format_pattern_path(prefix, width, suffix, 0);
            let p1 = format_pattern_path(prefix, width, suffix, 1);
            let start = if p0.is_file() {
                0u64
            } else if p1.is_file() {
                1u64
            } else {
                return Err(RustCvError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("no image sequence frames found matching {}", path.display()),
                )));
            };

            let mut entries = Vec::new();
            let mut idx = start;
            while entries.len() < limits.max_frames {
                let candidate = format_pattern_path(prefix, width, suffix, idx);
                if !candidate.is_file() {
                    break;
                }
                entries.push(candidate);
                idx += 1;
            }
            entries
        } else {
            return Err(RustCvError::UnsupportedFormat(format!(
                "path is neither an image directory nor a printf sequence pattern: {}",
                path.display()
            )));
        };

        if paths.is_empty() {
            return Err(RustCvError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("image sequence contains zero frames: {}", path.display()),
            )));
        }

        let max_alloc = (u64::from(limits.max_width) * u64::from(limits.max_height) * 4)
            .max(limits.max_packet_bytes as u64);
        let img_limits = ImageDecodeLimits::default()
            .with_max_dimensions(limits.max_width, limits.max_height)
            .with_max_alloc_bytes(max_alloc);

        // Probe the first frame to validate readability and populate stream dimensions.
        let first = imread_with_limits(&paths[0], ImreadMode::Color, &img_limits)?;
        let width = first.cols as u32;
        let height = first.rows as u32;
        let fps = 30.0f64;
        let frame_count = paths.len() as u64;
        let duration_us = ((frame_count as f64) * 1_000_000.0 / fps).round() as u64;

        Ok(Self {
            paths,
            cursor: 0,
            info: VideoStreamInfo {
                width,
                height,
                fps,
                frame_count: Some(frame_count),
                duration_us: Some(duration_us),
                codec: VideoCodec::RawBgr24,
                extra_data: Vec::new(),
            },
            img_limits,
        })
    }

    /// Return stream metadata for this image sequence.
    pub fn stream_info(&self) -> &VideoStreamInfo {
        &self.info
    }

    /// Seek to an exact 0-based frame index (`0..=frame_count`).
    pub fn seek_frame(&mut self, frame_index: u64) -> Result<()> {
        let idx = usize::try_from(frame_index).map_err(|_| {
            RustCvError::InvalidDimensions(format!(
                "image sequence seek_frame index {frame_index} exceeds usize"
            ))
        })?;
        if idx > self.paths.len() {
            return Err(RustCvError::InvalidDimensions(format!(
                "image sequence seek_frame index {idx} out of range (frame_count={})",
                self.paths.len()
            )));
        }
        self.cursor = idx;
        Ok(())
    }

    /// Seek to the frame corresponding to `timestamp_us` at the nominal sequence FPS.
    pub fn seek_timestamp_us(&mut self, timestamp_us: u64) -> Result<()> {
        let target = ((timestamp_us as f64) * self.info.fps / 1_000_000.0).floor() as usize;
        self.cursor = target.min(self.paths.len());
        Ok(())
    }

    /// Decode the next image in the sequence into `dst` (packed BGR24), returning `Ok(false)` at EOF.
    pub fn read_frame_into(&mut self, dst: &mut Mat) -> Result<bool> {
        let Some(path) = self.paths.get(self.cursor) else {
            return Ok(false);
        };
        let decoded = imread_with_limits(path, ImreadMode::Color, &self.img_limits)?;
        dst.ensure_size(
            decoded.rows,
            decoded.cols,
            decoded.channels,
            ElementType::U8,
        )?;
        dst.color_space = decoded.color_space;
        dst.color_range = decoded.color_range;
        dst.data.copy_from_slice(&decoded.data);
        self.cursor += 1;
        Ok(true)
    }
}

/// Numbered image-sequence writer emitting one image file per frame (e.g., `frame_%04d.png`).
pub struct ImageSequenceWriter {
    prefix: String,
    pad_width: usize,
    suffix: String,
    width: u32,
    height: u32,
    frames_written: u64,
}

impl ImageSequenceWriter {
    /// Create a new image-sequence writer from a printf pattern path (e.g., `out/frame_%04d.png`).
    pub fn new(pattern: &Path, width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "ImageSequenceWriter requires positive dimensions, got {width}x{height}"
            )));
        }
        let pattern_str = pattern.to_str().ok_or_else(|| {
            RustCvError::UnsupportedFormat("image sequence pattern must be valid UTF-8".to_string())
        })?;
        let (prefix, pad_width, suffix) = parse_printf_pattern(pattern_str).ok_or_else(|| {
            RustCvError::UnsupportedFormat(format!(
                "invalid image sequence printf pattern: {pattern_str}"
            ))
        })?;
        let probe_path = format_pattern_path(prefix, pad_width, suffix, 0);
        if !is_supported_image_ext(&probe_path) {
            return Err(RustCvError::UnsupportedFormat(format!(
                "image sequence pattern must end in .png, .jpg/.jpeg, or .bmp: {pattern_str}"
            )));
        }
        Ok(Self {
            prefix: prefix.to_string(),
            pad_width,
            suffix: suffix.to_string(),
            width,
            height,
            frames_written: 0,
        })
    }

    /// Encode and atomically write the next frame using [`crate::imgcodecs::imwrite`].
    pub fn write(&mut self, mat: &Mat) -> Result<()> {
        if mat.cols as u32 != self.width || mat.rows as u32 != self.height {
            return Err(RustCvError::InvalidDimensions(format!(
                "ImageSequenceWriter expected {}x{}, got {}x{}",
                self.width, self.height, mat.cols, mat.rows
            )));
        }
        let out_path = format_pattern_path(
            &self.prefix,
            self.pad_width,
            &self.suffix,
            self.frames_written,
        );
        imwrite(&out_path, mat)?;
        self.frames_written += 1;
        Ok(())
    }

    /// Return the total number of frames written so far.
    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_printf_pattern_ignores_percent_in_parent_dirs_and_non_image_extensions() {
        // Parent directory containing `%d` or `%02d` MUST NOT hijack .mp4/.avi container paths!
        assert_eq!(parse_printf_pattern("/tmp/100%done/clip.mp4"), None);
        assert_eq!(parse_printf_pattern("/data/50%02days/out.avi"), None);
        assert_eq!(parse_printf_pattern(r"C:\100%done\video.mp4"), None);
        assert_eq!(parse_printf_pattern("/tmp/frame_%04d.avi"), None);
        assert_eq!(parse_printf_pattern("/tmp/frame_%04d.mp4"), None);

        // Valid image-sequence patterns in filename component (even inside `%`-containing parent dirs)
        assert_eq!(
            parse_printf_pattern("/tmp/frame_%04d.png"),
            Some(("/tmp/frame_", 4, ".png"))
        );
        assert_eq!(
            parse_printf_pattern("/tmp/100%done/img_%d.jpg"),
            Some(("/tmp/100%done/img_", 0, ".jpg"))
        );
        assert_eq!(
            parse_printf_pattern("frame_%06d.bmp"),
            Some(("frame_", 6, ".bmp"))
        );
    }
}
