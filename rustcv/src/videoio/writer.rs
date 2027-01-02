//! Atomic, pure-Rust [`VideoWriter`] supporting AVI (`MJPG` / `RawBgr24`), MP4 (`Mjpeg` /
//! `H264` / `H265`), and numbered image sequences (`frame_%04d.png`).
//!
//! File-backed container writes stream into a unique sibling temporary file guarded by an RAII
//! cleanup handle and atomically rename onto the final path only when [`VideoWriter::finish`]
//! succeeds, preventing truncated or corrupt output files on early drop or error.

use std::fs::{File, OpenOptions};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::mat::{ElementType, Mat};
use crate::error::{Result, RustCvError};
use crate::imgcodecs::{imencode, ImageFormat};
use crate::videoio::container::avi::AviMuxer;
use crate::videoio::container::mp4::Mp4Muxer;
use crate::videoio::container::sequence::{parse_printf_pattern, ImageSequenceWriter};
use crate::videoio::packet::{EncodedPacket, VideoCodec};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII guard that removes a sibling temporary file on drop unless committed via [`Self::commit`].
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(temp_path: PathBuf) -> Self {
        Self {
            path: Some(temp_path),
        }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("TempFileGuard active")
    }

    fn commit(mut self, target: &Path) -> Result<()> {
        if let Some(tmp) = self.path.take() {
            if let Err(err) = std::fs::rename(&tmp, target) {
                let _ = std::fs::remove_file(&tmp);
                return Err(RustCvError::Io(err));
            }
        }
        Ok(())
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(tmp) = self.path.take() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

fn create_sibling_temp_file(target: &Path) -> Result<(File, TempFileGuard)> {
    let pid = std::process::id();
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("video");

    // Use `create_new(true)` (`O_CREAT | O_EXCL`) to refuse following symlinks or clobbering
    // an existing file at a colliding temp path.
    for _ in 0..64 {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{fname}.rustcv_{pid}_{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((file, TempFileGuard::new(tmp_path))),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(RustCvError::Io(err)),
        }
    }
    Err(RustCvError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!(
            "failed to create unique staging temp file next to {}",
            target.display()
        ),
    )))
}

enum WriterBackend {
    Avi {
        muxer: AviMuxer<BufWriter<File>>,
        target: PathBuf,
        guard: TempFileGuard,
    },
    Mp4 {
        muxer: Mp4Muxer<BufWriter<File>>,
        target: PathBuf,
        guard: TempFileGuard,
    },
    Sequence(ImageSequenceWriter),
}

/// Pure-Rust video container and image-sequence writer with atomic file publication and
/// zero-reencode [`EncodedPacket`] passthrough.
pub struct VideoWriter {
    backend: WriterBackend,
    codec: VideoCodec,
    width: u32,
    height: u32,
    fps: f64,
    frame_duration_us: u64,
    staging_buf: Vec<u8>,
}

impl VideoWriter {
    /// Create a new video writer for `path` (auto-detecting `.avi`, `.mp4`/`.m4v`/`.mov`, or
    /// printf image-sequence pattern such as `frame_%04d.png`).
    ///
    /// # Errors
    ///
    /// Returns an error without creating any file if dimensions, `fps`, container extension, or
    /// codec pairing are invalid.
    pub fn new(
        path: impl AsRef<Path>,
        codec: VideoCodec,
        fps: f64,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        Self::with_extra_data(path, codec, fps, width, height, Vec::new())
    }

    /// Create a new video writer carrying explicit codec configuration `extra_data` (such as
    /// ISO BMFF `avcC` for [`VideoCodec::H264`] or `hvcC` for [`VideoCodec::H265`]).
    ///
    /// # Errors
    ///
    /// Returns an error without leaving any temporary or truncated file on disk if parameters or
    /// target paths are invalid.
    pub fn with_extra_data(
        path: impl AsRef<Path>,
        codec: VideoCodec,
        fps: f64,
        width: u32,
        height: u32,
        extra_data: Vec<u8>,
    ) -> Result<Self> {
        if width == 0 || height == 0 || !fps.is_finite() || fps <= 0.0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "VideoWriter requires positive dimensions and finite fps > 0, got {width}x{height} @ {fps}"
            )));
        }

        let target = path.as_ref().to_path_buf();
        let frame_duration_us = (1_000_000.0 / fps).round().max(1.0) as u64;

        // 1. Check printf image-sequence pattern first.
        if target.to_str().and_then(parse_printf_pattern).is_some() {
            if matches!(codec, VideoCodec::H264 | VideoCodec::H265) {
                return Err(RustCvError::UnsupportedFormat(format!(
                    "image sequence writer does not support {codec:?}; use .mp4 for H264/H265"
                )));
            }
            let seq = ImageSequenceWriter::new(&target, width, height)?;
            return Ok(Self {
                backend: WriterBackend::Sequence(seq),
                codec,
                width,
                height,
                fps,
                frame_duration_us,
                staging_buf: Vec::new(),
            });
        }

        // 2. Detect container from file extension before creating any temp file.
        let ext = target
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        match ext.as_str() {
            "avi" => {
                if !matches!(codec, VideoCodec::Mjpeg | VideoCodec::RawBgr24) {
                    return Err(RustCvError::UnsupportedFormat(format!(
                        "AVI container supports Mjpeg and RawBgr24 only, got {codec:?}"
                    )));
                }
                let (file, guard) = create_sibling_temp_file(&target)?;
                let muxer = AviMuxer::new(BufWriter::new(file), codec, fps, width, height)?;
                Ok(Self {
                    backend: WriterBackend::Avi {
                        muxer,
                        target,
                        guard,
                    },
                    codec,
                    width,
                    height,
                    fps,
                    frame_duration_us,
                    staging_buf: Vec::new(),
                })
            }
            "mp4" | "m4v" | "mov" => {
                if !matches!(codec, VideoCodec::Mjpeg | VideoCodec::H264 | VideoCodec::H265) {
                    return Err(RustCvError::UnsupportedFormat(format!(
                        "MP4 container supports Mjpeg, H264, and H265 only, got {codec:?}"
                    )));
                }
                let (file, guard) = create_sibling_temp_file(&target)?;
                let muxer =
                    Mp4Muxer::new(BufWriter::new(file), codec, fps, width, height, extra_data)?;
                Ok(Self {
                    backend: WriterBackend::Mp4 {
                        muxer,
                        target,
                        guard,
                    },
                    codec,
                    width,
                    height,
                    fps,
                    frame_duration_us,
                    staging_buf: Vec::new(),
                })
            }
            _ => Err(RustCvError::UnsupportedFormat(format!(
                "unsupported VideoWriter container extension {:?} (expected .avi, .mp4, or image sequence pattern)",
                target.display()
            ))),
        }
    }

    /// Encode and write a 3-channel 8-bit BGR24 `Hwc` [`Mat`] matching `(height, width)`.
    ///
    /// For [`VideoCodec::H264`] and [`VideoCodec::H265`] passthrough streams, call
    /// [`Self::write_packet`] instead.
    ///
    /// # Errors
    ///
    /// Returns an error if `mat` fails format/dimension validation, if the writer is configured
    /// for a passthrough-only codec (`H264`/`H265`), or on I/O/encoding failure.
    pub fn write(&mut self, mat: &Mat) -> Result<()> {
        if mat.is_empty() {
            return Err(RustCvError::InvalidDimensions(
                "VideoWriter::write: input Mat is empty".to_string(),
            ));
        }
        mat.validate_hwc("VideoWriter::write")?;
        if mat.elem_type != ElementType::U8 {
            return Err(RustCvError::UnsupportedFormat(format!(
                "VideoWriter::write requires ElementType::U8 BGR24 Mat, got {:?}",
                mat.elem_type
            )));
        }
        if mat.channels != 3 {
            return Err(RustCvError::UnsupportedChannels {
                expected: "3".to_string(),
                actual: mat.channels,
            });
        }
        if mat.cols as u32 != self.width || mat.rows as u32 != self.height {
            return Err(RustCvError::InvalidDimensions(format!(
                "VideoWriter::write expected {}x{}, got {}x{}",
                self.width, self.height, mat.cols, mat.rows
            )));
        }
        let _ = mat.try_row_bytes(mat.rows - 1)?;

        if let WriterBackend::Sequence(ref mut seq) = self.backend {
            return seq.write(mat);
        }

        let frame_idx = self.frames_written();
        let pts_us = frame_idx.saturating_mul(self.frame_duration_us);

        match self.codec {
            VideoCodec::Mjpeg => {
                let jpeg = imencode(ImageFormat::Jpeg, mat)?;
                let pkt = EncodedPacket {
                    codec: VideoCodec::Mjpeg,
                    data: &jpeg,
                    pts_us,
                    dts_us: pts_us,
                    duration_us: self.frame_duration_us,
                    is_keyframe: true,
                    width: self.width,
                    height: self.height,
                };
                self.write_packet(&pkt)
            }
            VideoCodec::RawBgr24 => {
                // Pack standard Windows DIB bottom-up 4-byte-aligned rows into reusable staging_buf.
                let rows = self.height as usize;
                let row_bytes = (self.width as usize) * 3;
                let dib_stride = row_bytes.div_ceil(4) * 4;
                let total = rows * dib_stride;
                self.staging_buf.resize(total, 0);
                for dst_r in 0..rows {
                    let src_r = rows - 1 - dst_r;
                    let src_row = mat.try_row_bytes(src_r as i32)?;
                    let dst_off = dst_r * dib_stride;
                    self.staging_buf[dst_off..dst_off + row_bytes].copy_from_slice(src_row);
                    if dib_stride > row_bytes {
                        self.staging_buf[dst_off + row_bytes..dst_off + dib_stride].fill(0);
                    }
                }
                let pkt = EncodedPacket {
                    codec: VideoCodec::RawBgr24,
                    data: &self.staging_buf,
                    pts_us,
                    dts_us: pts_us,
                    duration_us: self.frame_duration_us,
                    is_keyframe: true,
                    width: self.width,
                    height: self.height,
                };
                match &mut self.backend {
                    WriterBackend::Avi { muxer, .. } => muxer.write_packet(&pkt),
                    _ => unreachable!(),
                }
            }
            VideoCodec::H264 | VideoCodec::H265 => Err(RustCvError::UnsupportedFormat(format!(
                "VideoWriter::write cannot encode raw pixels to {:?}; use write_packet() for zero-reencode passthrough",
                self.codec
            ))),
        }
    }

    /// Write a pre-encoded [`EncodedPacket`] directly into the container with zero re-encoding.
    ///
    /// Supported for AVI (`Mjpeg`, `RawBgr24`) and MP4 (`Mjpeg`, `H264`, `H265`).
    pub fn write_packet(&mut self, pkt: &EncodedPacket<'_>) -> Result<()> {
        if pkt.codec != self.codec {
            return Err(RustCvError::UnsupportedFormat(format!(
                "VideoWriter configured for {:?}, cannot accept {:?} packet",
                self.codec, pkt.codec
            )));
        }
        if pkt.data.is_empty() {
            return Err(RustCvError::InvalidDimensions(
                "VideoWriter::write_packet: packet payload is empty".to_string(),
            ));
        }
        match &mut self.backend {
            WriterBackend::Avi { muxer, .. } => muxer.write_packet(pkt),
            WriterBackend::Mp4 { muxer, .. } => muxer.write_packet(pkt),
            WriterBackend::Sequence(_) => Err(RustCvError::UnsupportedFormat(
                "write_packet is not supported for image sequences; use write(&Mat)".to_string(),
            )),
        }
    }

    /// Return the total number of frames/packets written so far.
    pub fn frames_written(&self) -> u64 {
        match &self.backend {
            WriterBackend::Avi { muxer, .. } => muxer.frames_written(),
            WriterBackend::Mp4 { muxer, .. } => muxer.frames_written(),
            WriterBackend::Sequence(seq) => seq.frames_written(),
        }
    }

    /// Return the configured nominal frame rate (frames per second).
    pub fn fps(&self) -> f64 {
        self.fps
    }

    /// Finalize container headers/indices, flush to disk, and atomically publish the output file.
    ///
    /// Dropping a [`VideoWriter`] without calling `finish()` cleans up the temporary staging file
    /// and leaves no partial output file behind.
    pub fn finish(self) -> Result<()> {
        match self.backend {
            WriterBackend::Avi {
                muxer,
                target,
                guard,
            } => {
                let file_writer = muxer.finish()?;
                drop(file_writer);
                let _ = guard.path();
                guard.commit(&target)
            }
            WriterBackend::Mp4 {
                muxer,
                target,
                guard,
            } => {
                let file_writer = muxer.finish()?;
                drop(file_writer);
                let _ = guard.path();
                guard.commit(&target)
            }
            WriterBackend::Sequence(_) => Ok(()),
        }
    }
}
