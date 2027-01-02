//! Pure-Rust RIFF/AVI container demuxer ([`AviDemuxer`]) and muxer ([`AviMuxer`]).
//!
//! Supports `MJPG` (Motion JPEG) and `DIB ` (`BI_RGB` 24-bit BGR, both standard bottom-up
//! `biHeight > 0` and top-down `biHeight < 0` with 4-byte scanline alignment), full random-access
//! seeking via `idx1` (or linear `movi` scan fallback), zero-reencode packet passthrough, and
//! strict [`VideoDecodeLimits`] validation against corrupt or OOM-bomb inputs.

use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{Result, RustCvError};
use crate::videoio::packet::{EncodedPacket, VideoCodec, VideoDecodeLimits, VideoStreamInfo};

/// RIFF `AVIF_HASINDEX` flag set in `avih.dwFlags`.
const AVIF_HASINDEX: u32 = 0x0000_0010;
/// RIFF `AVIIF_KEYFRAME` flag set in `idx1.dwFlags`.
const AVIIF_KEYFRAME: u32 = 0x0000_0010;

/// Single indexed frame inside an AVI `movi` list.
#[derive(Debug, Clone, Copy)]
struct AviFrameEntry {
    /// Absolute byte offset of the frame payload (immediately after the 8-byte chunk header).
    data_offset: u64,
    /// Payload size in bytes.
    size: usize,
    /// Whether `AVIIF_KEYFRAME` was set (or implicit for intra-only MJPG/DIB).
    is_keyframe: bool,
}

/// Pure-Rust RIFF/AVI demuxer over any `Read + Seek` stream.
pub struct AviDemuxer<R: Read + Seek> {
    reader: R,
    info: VideoStreamInfo,
    frames: Vec<AviFrameEntry>,
    cursor: usize,
    /// `true` when `RawBgr24` rows are stored bottom-up (`biHeight > 0`, standard Windows DIB).
    bottom_up: bool,
    frame_duration_us: u64,
}

impl<R: Read + Seek> AviDemuxer<R> {
    /// Open and validate an AVI stream using [`VideoDecodeLimits::default()`].
    pub fn open(reader: R) -> Result<Self> {
        Self::open_with_limits(reader, VideoDecodeLimits::default())
    }

    /// Open and validate an AVI stream enforcing explicit [`VideoDecodeLimits`].
    pub fn open_with_limits(mut reader: R, limits: VideoDecodeLimits) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        if file_len < 12 {
            return Err(RustCvError::UnsupportedFormat(
                "AVI stream too short to contain RIFF header".to_string(),
            ));
        }

        let mut top = [0u8; 12];
        reader.read_exact(&mut top)?;
        if &top[0..4] != b"RIFF" || &top[8..12] != b"AVI " {
            return Err(RustCvError::UnsupportedFormat(
                "missing RIFF/AVI signature".to_string(),
            ));
        }
        let riff_payload = u64::from(u32::from_le_bytes([top[4], top[5], top[6], top[7]]));
        let riff_end = 8u64.saturating_add(riff_payload).min(file_len);

        // Parsed stream header metadata.
        let mut avih_us_per_frame: u32 = 0;
        let mut avih_width: u32 = 0;
        let mut avih_height: u32 = 0;
        let mut strh_scale: u32 = 0;
        let mut strh_rate: u32 = 0;
        let mut strh_handler: [u8; 4] = [0; 4];
        let mut bi_width: i32 = 0;
        let mut bi_height: i32 = 0;
        let mut bi_bit_count: u16 = 0;
        let mut bi_compression: [u8; 4] = [0; 4];
        let mut found_video_stream = false;
        let mut movi_list_type_offset: Option<u64> = None;
        let mut movi_data_end: u64 = 0;
        let mut idx1_span: Option<(u64, u64)> = None;

        // Walk top-level chunks inside RIFF/AVI.
        let mut pos = 12u64;
        while pos + 8 <= riff_end {
            reader.seek(SeekFrom::Start(pos))?;
            let mut hdr = [0u8; 8];
            if reader.read_exact(&mut hdr).is_err() {
                break;
            }
            let fourcc = [hdr[0], hdr[1], hdr[2], hdr[3]];
            let chunk_size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
            let data_start = pos + 8;
            let Some(data_end) = data_start.checked_add(chunk_size) else {
                return Err(RustCvError::InvalidDimensions(
                    "AVI chunk size overflow".to_string(),
                ));
            };
            let clamped_end = data_end.min(riff_end);

            if &fourcc == b"LIST" && chunk_size >= 4 && data_start + 4 <= riff_end {
                let mut list_type = [0u8; 4];
                reader.read_exact(&mut list_type)?;
                if &list_type == b"hdrl" {
                    parse_hdrl(
                        &mut reader,
                        data_start + 4,
                        clamped_end,
                        &mut avih_us_per_frame,
                        &mut avih_width,
                        &mut avih_height,
                        &mut strh_scale,
                        &mut strh_rate,
                        &mut strh_handler,
                        &mut bi_width,
                        &mut bi_height,
                        &mut bi_bit_count,
                        &mut bi_compression,
                        &mut found_video_stream,
                    )?;
                } else if &list_type == b"movi" && movi_list_type_offset.is_none() {
                    movi_list_type_offset = Some(data_start);
                    movi_data_end = clamped_end;
                }
            } else if &fourcc == b"idx1" && idx1_span.is_none() {
                idx1_span = Some((data_start, clamped_end));
            }

            // RIFF chunks are 2-byte word-aligned.
            let padded = chunk_size.saturating_add(chunk_size & 1);
            let Some(next_pos) = data_start.checked_add(padded) else {
                break;
            };
            if next_pos <= pos {
                break;
            }
            pos = next_pos;
        }

        if !found_video_stream {
            return Err(RustCvError::UnsupportedFormat(
                "AVI container does not contain a video (`vids`) stream".to_string(),
            ));
        }

        let Some(movi_type_off) = movi_list_type_offset else {
            return Err(RustCvError::UnsupportedFormat(
                "AVI container missing `movi` list".to_string(),
            ));
        };

        let width = if bi_width > 0 {
            bi_width as u32
        } else {
            avih_width
        };
        let height = if bi_height != 0 {
            bi_height.unsigned_abs()
        } else {
            avih_height
        };
        if width == 0 || height == 0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "AVI frame dimensions must be positive, got {width}x{height}"
            )));
        }
        if width > limits.max_width || height > limits.max_height {
            return Err(RustCvError::InvalidDimensions(format!(
                "AVI frame dimensions ({width}x{height}) exceed VideoDecodeLimits ({}x{})",
                limits.max_width, limits.max_height
            )));
        }

        let codec = resolve_avi_codec(strh_handler, bi_compression, bi_bit_count)?;
        let bottom_up = codec == VideoCodec::RawBgr24 && bi_height >= 0;

        let fps = if strh_scale > 0 && strh_rate > 0 {
            f64::from(strh_rate) / f64::from(strh_scale)
        } else if avih_us_per_frame > 0 {
            1_000_000.0 / f64::from(avih_us_per_frame)
        } else {
            30.0
        };
        let fps = if fps.is_finite() && fps > 0.0 {
            fps
        } else {
            30.0
        };
        let frame_duration_us = (1_000_000.0 / fps).round().max(1.0) as u64;

        // Build frame index from `idx1` when present, falling back to scanning `movi`.
        let mut frames = if let Some((idx_start, idx_end)) = idx1_span {
            parse_idx1(
                &mut reader,
                idx_start,
                idx_end,
                movi_type_off,
                file_len,
                limits,
            )?
        } else {
            Vec::new()
        };

        if frames.is_empty() {
            frames = scan_movi_chunks(
                &mut reader,
                movi_type_off + 4,
                movi_data_end,
                file_len,
                limits,
            )?;
        }

        let frame_count = frames.len() as u64;
        let duration_us = frame_count.checked_mul(frame_duration_us);

        Ok(Self {
            reader,
            info: VideoStreamInfo {
                width,
                height,
                fps,
                frame_count: Some(frame_count),
                duration_us,
                codec,
                extra_data: Vec::new(),
            },
            frames,
            cursor: 0,
            bottom_up,
            frame_duration_us,
        })
    }

    /// Return parsed video stream metadata.
    pub fn stream_info(&self) -> &VideoStreamInfo {
        &self.info
    }

    /// Returns `true` when uncompressed `RawBgr24` rows are stored bottom-up (`biHeight > 0`).
    pub fn is_bottom_up(&self) -> bool {
        self.bottom_up
    }

    /// Seek to an exact 0-based frame index (`0..=frame_count`).
    ///
    /// Seeking to `frame_count` positions the stream cleanly at EOF.
    pub fn seek_frame(&mut self, frame_index: u64) -> Result<()> {
        let idx = usize::try_from(frame_index).map_err(|_| {
            RustCvError::InvalidDimensions(format!(
                "AVI seek_frame index {frame_index} exceeds usize"
            ))
        })?;
        if idx > self.frames.len() {
            return Err(RustCvError::InvalidDimensions(format!(
                "AVI seek_frame index {idx} out of range (frame_count={})",
                self.frames.len()
            )));
        }
        self.cursor = idx;
        Ok(())
    }

    /// Seek to the frame nearest to (at or immediately preceding) `timestamp_us`, clamped to EOF.
    pub fn seek_timestamp_us(&mut self, timestamp_us: u64) -> Result<()> {
        let target = ((timestamp_us as f64) * self.info.fps / 1_000_000.0).floor() as usize;
        self.cursor = target.min(self.frames.len());
        Ok(())
    }

    /// Read the next encoded packet into `buf` (zero steady-state allocations once `buf` capacity
    /// suffices), returning `Ok(None)` at EOF.
    pub fn read_packet_into<'a>(
        &mut self,
        buf: &'a mut Vec<u8>,
    ) -> Result<Option<EncodedPacket<'a>>> {
        let Some(&entry) = self.frames.get(self.cursor) else {
            return Ok(None);
        };
        let frame_idx = self.cursor as u64;

        if buf.capacity() < entry.size {
            let additional = entry.size - buf.len();
            buf.try_reserve(additional).map_err(|_| {
                RustCvError::MemoryLimitExceeded(format!(
                    "AVI: failed to reserve {} bytes for packet buffer",
                    entry.size
                ))
            })?;
        }
        buf.resize(entry.size, 0);
        self.reader.seek(SeekFrom::Start(entry.data_offset))?;
        self.reader.read_exact(buf)?;
        self.cursor += 1;

        let pts_us = frame_idx.saturating_mul(self.frame_duration_us);
        Ok(Some(EncodedPacket {
            codec: self.info.codec,
            data: buf.as_slice(),
            pts_us,
            dts_us: pts_us,
            duration_us: self.frame_duration_us,
            is_keyframe: entry.is_keyframe,
            width: self.info.width,
            height: self.info.height,
        }))
    }
}

/// Pure-Rust RIFF/AVI muxer writing standard `hdrl` + `movi` + `idx1` streams over `Write + Seek`.
pub struct AviMuxer<W: Write + Seek> {
    writer: W,
    codec: VideoCodec,
    width: u32,
    height: u32,
    fps: f64,
    movi_type_offset: u64,
    movi_size_offset: u64,
    avih_total_frames_offset: u64,
    avih_max_buf_offset: u64,
    strh_length_offset: u64,
    strh_max_buf_offset: u64,
    max_chunk_size: u32,
    idx1_entries: Vec<([u8; 4], u32, u32, u32)>,
}

impl<W: Write + Seek> AviMuxer<W> {
    /// Create a new AVI muxer and write placeholder RIFF/AVI headers.
    ///
    /// Supports [`VideoCodec::Mjpeg`] and [`VideoCodec::RawBgr24`].
    pub fn new(
        mut writer: W,
        codec: VideoCodec,
        fps: f64,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        if !matches!(codec, VideoCodec::Mjpeg | VideoCodec::RawBgr24) {
            return Err(RustCvError::UnsupportedFormat(format!(
                "AVI muxer supports Mjpeg and RawBgr24 only, got {codec:?}"
            )));
        }
        if width == 0 || height == 0 || !fps.is_finite() || fps <= 0.0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "AVI muxer requires positive dimensions and finite fps > 0, got {width}x{height} @ {fps}"
            )));
        }
        if width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err(RustCvError::InvalidDimensions(format!(
                "AVI dimensions ({width}x{height}) exceed i32::MAX"
            )));
        }

        let us_per_frame = (1_000_000.0 / fps).round().clamp(1.0, f64::from(u32::MAX)) as u32;
        let rate = (fps * 1000.0).round().clamp(1.0, f64::from(u32::MAX)) as u32;
        let scale = 1000u32;

        let (handler, compression, raw_image_size) = match codec {
            VideoCodec::Mjpeg => (*b"MJPG", *b"MJPG", 0u32),
            VideoCodec::RawBgr24 => {
                let dib_row = (width as u64 * 3).div_ceil(4) * 4;
                let img_bytes = dib_row.checked_mul(u64::from(height)).ok_or_else(|| {
                    RustCvError::MemoryLimitExceeded("AVI DIB frame size overflow".to_string())
                })?;
                let img_u32 = u32::try_from(img_bytes).map_err(|_| {
                    RustCvError::MemoryLimitExceeded("AVI DIB frame exceeds 4 GiB".to_string())
                })?;
                (*b"DIB ", [0u8; 4], img_u32)
            }
            _ => unreachable!(),
        };

        // Top-level RIFF header (size patched on `finish`).
        writer.write_all(b"RIFF")?;
        writer.write_all(&0u32.to_le_bytes())?;
        writer.write_all(b"AVI ")?;

        // Build `hdrl` list:
        // strl payload = 4 ("strl") + (8 + 56) (strh) + (8 + 40) (strf) = 116 bytes
        // hdrl payload = 4 ("hdrl") + (8 + 56) (avih) + (8 + 116) (LIST strl) = 192 bytes
        writer.write_all(b"LIST")?;
        writer.write_all(&192u32.to_le_bytes())?;
        writer.write_all(b"hdrl")?;

        // `avih` (56 bytes)
        writer.write_all(b"avih")?;
        writer.write_all(&56u32.to_le_bytes())?;
        let avih_start = writer.stream_position()?;
        writer.write_all(&us_per_frame.to_le_bytes())?; // dwMicroSecPerFrame
        writer.write_all(&0u32.to_le_bytes())?; // dwMaxBytesPerSec
        writer.write_all(&0u32.to_le_bytes())?; // dwPaddingGranularity
        writer.write_all(&AVIF_HASINDEX.to_le_bytes())?; // dwFlags
        let avih_total_frames_offset = avih_start + 16;
        writer.write_all(&0u32.to_le_bytes())?; // dwTotalFrames (patched)
        writer.write_all(&0u32.to_le_bytes())?; // dwInitialFrames
        writer.write_all(&1u32.to_le_bytes())?; // dwStreams
        let avih_max_buf_offset = avih_start + 28;
        writer.write_all(&0u32.to_le_bytes())?; // dwSuggestedBufferSize (patched)
        writer.write_all(&width.to_le_bytes())?; // dwWidth
        writer.write_all(&height.to_le_bytes())?; // dwHeight
        writer.write_all(&[0u8; 16])?; // dwReserved[4]

        // `LIST strl`
        writer.write_all(b"LIST")?;
        writer.write_all(&116u32.to_le_bytes())?;
        writer.write_all(b"strl")?;

        // `strh` (56 bytes)
        writer.write_all(b"strh")?;
        writer.write_all(&56u32.to_le_bytes())?;
        let strh_start = writer.stream_position()?;
        writer.write_all(b"vids")?; // fccType
        writer.write_all(&handler)?; // fccHandler
        writer.write_all(&0u32.to_le_bytes())?; // dwFlags
        writer.write_all(&0u16.to_le_bytes())?; // wPriority
        writer.write_all(&0u16.to_le_bytes())?; // wLanguage
        writer.write_all(&0u32.to_le_bytes())?; // dwInitialFrames
        writer.write_all(&scale.to_le_bytes())?; // dwScale
        writer.write_all(&rate.to_le_bytes())?; // dwRate
        writer.write_all(&0u32.to_le_bytes())?; // dwStart
        let strh_length_offset = strh_start + 32;
        writer.write_all(&0u32.to_le_bytes())?; // dwLength (patched)
        let strh_max_buf_offset = strh_start + 36;
        writer.write_all(&0u32.to_le_bytes())?; // dwSuggestedBufferSize (patched)
        writer.write_all(&0u32.to_le_bytes())?; // dwQuality
        writer.write_all(&0u32.to_le_bytes())?; // dwSampleSize
        writer.write_all(&0u16.to_le_bytes())?; // rcFrame.left
        writer.write_all(&0u16.to_le_bytes())?; // rcFrame.top
        writer.write_all(&(width.min(u32::from(u16::MAX)) as u16).to_le_bytes())?;
        writer.write_all(&(height.min(u32::from(u16::MAX)) as u16).to_le_bytes())?;

        // `strf` (`BITMAPINFOHEADER`, 40 bytes)
        writer.write_all(b"strf")?;
        writer.write_all(&40u32.to_le_bytes())?;
        writer.write_all(&40u32.to_le_bytes())?; // biSize
        writer.write_all(&(width as i32).to_le_bytes())?; // biWidth
        writer.write_all(&(height as i32).to_le_bytes())?; // biHeight (>0 bottom-up for DIB)
        writer.write_all(&1u16.to_le_bytes())?; // biPlanes
        writer.write_all(&24u16.to_le_bytes())?; // biBitCount
        writer.write_all(&compression)?; // biCompression
        writer.write_all(&raw_image_size.to_le_bytes())?; // biSizeImage
        writer.write_all(&0i32.to_le_bytes())?; // biXPelsPerMeter
        writer.write_all(&0i32.to_le_bytes())?; // biYPelsPerMeter
        writer.write_all(&0u32.to_le_bytes())?; // biClrUsed
        writer.write_all(&0u32.to_le_bytes())?; // biClrImportant

        // `LIST movi` header (size patched on `finish`)
        writer.write_all(b"LIST")?;
        let movi_size_offset = writer.stream_position()?;
        writer.write_all(&0u32.to_le_bytes())?;
        let movi_type_offset = writer.stream_position()?;
        writer.write_all(b"movi")?;

        Ok(Self {
            writer,
            codec,
            width,
            height,
            fps,
            movi_type_offset,
            movi_size_offset,
            avih_total_frames_offset,
            avih_max_buf_offset,
            strh_length_offset,
            strh_max_buf_offset,
            max_chunk_size: 0,
            idx1_entries: Vec::new(),
        })
    }

    /// Append a single encoded frame payload into the `movi` list.
    pub fn write_packet(&mut self, pkt: &EncodedPacket<'_>) -> Result<()> {
        if pkt.codec != self.codec {
            return Err(RustCvError::UnsupportedFormat(format!(
                "AVI muxer configured for {:?}, cannot write {:?} packet",
                self.codec, pkt.codec
            )));
        }
        let chunk_size = u32::try_from(pkt.data.len()).map_err(|_| {
            RustCvError::MemoryLimitExceeded("AVI packet exceeds 4 GiB RIFF limit".to_string())
        })?;
        let cur_pos = self.writer.stream_position()?;
        let rel_offset = cur_pos
            .checked_sub(self.movi_type_offset)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                RustCvError::MemoryLimitExceeded(
                    "AVI file exceeds 4 GiB RIFF offset limit".to_string(),
                )
            })?;

        let chunk_id = match self.codec {
            VideoCodec::Mjpeg => *b"00dc",
            VideoCodec::RawBgr24 => *b"00db",
            _ => unreachable!(),
        };

        self.writer.write_all(&chunk_id)?;
        self.writer.write_all(&chunk_size.to_le_bytes())?;
        self.writer.write_all(pkt.data)?;
        if (chunk_size & 1) != 0 {
            self.writer.write_all(&[0u8])?;
        }

        let flags = if pkt.is_keyframe { AVIIF_KEYFRAME } else { 0 };
        self.idx1_entries
            .push((chunk_id, flags, rel_offset, chunk_size));
        self.max_chunk_size = self.max_chunk_size.max(chunk_size);
        Ok(())
    }

    /// Return the number of frames written so far.
    pub fn frames_written(&self) -> u64 {
        self.idx1_entries.len() as u64
    }

    /// Return stream metadata for the muxer.
    pub fn stream_info(&self) -> VideoStreamInfo {
        let count = self.frames_written();
        let dur = ((count as f64) * 1_000_000.0 / self.fps).round() as u64;
        VideoStreamInfo {
            width: self.width,
            height: self.height,
            fps: self.fps,
            frame_count: Some(count),
            duration_us: Some(dur),
            codec: self.codec,
            extra_data: Vec::new(),
        }
    }

    /// Write the `idx1` index chunk, patch RIFF/AVI sizes and frame counts, and flush.
    pub fn finish(mut self) -> Result<W> {
        let movi_end = self.writer.stream_position()?;
        let movi_size = movi_end
            .checked_sub(self.movi_type_offset)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                RustCvError::MemoryLimitExceeded("AVI movi list exceeds 4 GiB".to_string())
            })?;

        let idx1_bytes = self
            .idx1_entries
            .len()
            .checked_mul(16)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                RustCvError::MemoryLimitExceeded("AVI idx1 chunk exceeds 4 GiB".to_string())
            })?;
        self.writer.write_all(b"idx1")?;
        self.writer.write_all(&idx1_bytes.to_le_bytes())?;
        for &(cid, flags, rel_off, size) in &self.idx1_entries {
            self.writer.write_all(&cid)?;
            self.writer.write_all(&flags.to_le_bytes())?;
            self.writer.write_all(&rel_off.to_le_bytes())?;
            self.writer.write_all(&size.to_le_bytes())?;
        }

        let file_end = self.writer.stream_position()?;
        let riff_size = file_end
            .checked_sub(8)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                RustCvError::MemoryLimitExceeded("AVI RIFF payload exceeds 4 GiB".to_string())
            })?;
        let total_frames = u32::try_from(self.idx1_entries.len()).map_err(|_| {
            RustCvError::MemoryLimitExceeded("AVI frame count exceeds u32::MAX".to_string())
        })?;

        // Patch RIFF size, avih fields, strh fields, and movi size.
        self.writer.seek(SeekFrom::Start(4))?;
        self.writer.write_all(&riff_size.to_le_bytes())?;
        self.writer
            .seek(SeekFrom::Start(self.avih_total_frames_offset))?;
        self.writer.write_all(&total_frames.to_le_bytes())?;
        self.writer
            .seek(SeekFrom::Start(self.avih_max_buf_offset))?;
        self.writer.write_all(&self.max_chunk_size.to_le_bytes())?;
        self.writer.seek(SeekFrom::Start(self.strh_length_offset))?;
        self.writer.write_all(&total_frames.to_le_bytes())?;
        self.writer
            .seek(SeekFrom::Start(self.strh_max_buf_offset))?;
        self.writer.write_all(&self.max_chunk_size.to_le_bytes())?;
        self.writer.seek(SeekFrom::Start(self.movi_size_offset))?;
        self.writer.write_all(&movi_size.to_le_bytes())?;
        self.writer.seek(SeekFrom::Start(file_end))?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

// ============================================================================
// Private RIFF/AVI Parsing Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn parse_hdrl<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    avih_us_per_frame: &mut u32,
    avih_width: &mut u32,
    avih_height: &mut u32,
    strh_scale: &mut u32,
    strh_rate: &mut u32,
    strh_handler: &mut [u8; 4],
    bi_width: &mut i32,
    bi_height: &mut i32,
    bi_bit_count: &mut u16,
    bi_compression: &mut [u8; 4],
    found_video: &mut bool,
) -> Result<()> {
    let mut pos = start;
    while pos + 8 <= end {
        reader.seek(SeekFrom::Start(pos))?;
        let mut hdr = [0u8; 8];
        if reader.read_exact(&mut hdr).is_err() {
            break;
        }
        let fourcc = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(size) else {
            break;
        };
        let clamped_end = data_end.min(end);

        if &fourcc == b"avih" && clamped_end - data_start >= 40 {
            let mut buf = [0u8; 40];
            reader.read_exact(&mut buf)?;
            *avih_us_per_frame = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            *avih_width = u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]);
            *avih_height = u32::from_le_bytes([buf[36], buf[37], buf[38], buf[39]]);
        } else if &fourcc == b"LIST" && size >= 4 && data_start + 4 <= end && !*found_video {
            let mut list_type = [0u8; 4];
            reader.read_exact(&mut list_type)?;
            if &list_type == b"strl" {
                parse_strl(
                    reader,
                    data_start + 4,
                    clamped_end,
                    strh_scale,
                    strh_rate,
                    strh_handler,
                    bi_width,
                    bi_height,
                    bi_bit_count,
                    bi_compression,
                    found_video,
                )?;
            }
        }

        let padded = size.saturating_add(size & 1);
        let Some(next_pos) = data_start.checked_add(padded) else {
            break;
        };
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn parse_strl<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    strh_scale: &mut u32,
    strh_rate: &mut u32,
    strh_handler: &mut [u8; 4],
    bi_width: &mut i32,
    bi_height: &mut i32,
    bi_bit_count: &mut u16,
    bi_compression: &mut [u8; 4],
    found_video: &mut bool,
) -> Result<()> {
    let mut is_vids = false;
    let mut pos = start;
    while pos + 8 <= end {
        reader.seek(SeekFrom::Start(pos))?;
        let mut hdr = [0u8; 8];
        if reader.read_exact(&mut hdr).is_err() {
            break;
        }
        let fourcc = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(size) else {
            break;
        };
        let clamped_end = data_end.min(end);

        if &fourcc == b"strh" && clamped_end - data_start >= 28 {
            let mut buf = [0u8; 28];
            reader.read_exact(&mut buf)?;
            if &buf[0..4] == b"vids" {
                is_vids = true;
                *found_video = true;
                *strh_handler = [buf[4], buf[5], buf[6], buf[7]];
                *strh_scale = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
                *strh_rate = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
            }
        } else if &fourcc == b"strf" && is_vids && clamped_end - data_start >= 20 {
            let mut buf = [0u8; 20];
            reader.read_exact(&mut buf)?;
            *bi_width = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
            *bi_height = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
            *bi_bit_count = u16::from_le_bytes([buf[14], buf[15]]);
            *bi_compression = [buf[16], buf[17], buf[18], buf[19]];
        }

        let padded = size.saturating_add(size & 1);
        let Some(next_pos) = data_start.checked_add(padded) else {
            break;
        };
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }
    Ok(())
}

fn resolve_avi_codec(
    strh_handler: [u8; 4],
    bi_compression: [u8; 4],
    bi_bit_count: u16,
) -> Result<VideoCodec> {
    let is_mjpg =
        |cc: [u8; 4]| cc.eq_ignore_ascii_case(b"MJPG") || cc.eq_ignore_ascii_case(b"JPEG");
    if is_mjpg(bi_compression) || is_mjpg(strh_handler) {
        return Ok(VideoCodec::Mjpeg);
    }
    let is_dib = bi_compression == [0, 0, 0, 0]
        || bi_compression.eq_ignore_ascii_case(b"DIB ")
        || strh_handler.eq_ignore_ascii_case(b"DIB ");
    if is_dib && bi_bit_count == 24 {
        return Ok(VideoCodec::RawBgr24);
    }
    Err(RustCvError::UnsupportedFormat(format!(
        "unsupported AVI video codec (handler={:?}, compression={:?}, bpp={bi_bit_count})",
        String::from_utf8_lossy(&strh_handler),
        String::from_utf8_lossy(&bi_compression),
    )))
}

fn is_video_chunk_id(id: [u8; 4]) -> bool {
    // Stream 00 compressed (`00dc`) or uncompressed (`00db`) video frame chunk.
    &id[0..2] == b"00" && (&id[2..4] == b"dc" || &id[2..4] == b"db")
}

fn parse_idx1<R: Read + Seek>(
    reader: &mut R,
    idx_start: u64,
    idx_end: u64,
    movi_type_off: u64,
    file_len: u64,
    limits: VideoDecodeLimits,
) -> Result<Vec<AviFrameEntry>> {
    let total_entries = usize::try_from((idx_end - idx_start) / 16).map_err(|_| {
        RustCvError::MemoryLimitExceeded("AVI idx1 entry count exceeds usize".to_string())
    })?;
    if total_entries > limits.max_frames {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "AVI idx1 entry count ({total_entries}) exceeds VideoDecodeLimits::max_frames ({})",
            limits.max_frames
        )));
    }
    let mut frames = Vec::with_capacity(total_entries);
    let mut offset_mode: Option<bool> = None; // Some(true) => relative to movi_type_off; Some(false) => absolute

    for i in 0..total_entries {
        reader.seek(SeekFrom::Start(idx_start + (i as u64) * 16))?;
        let mut rec = [0u8; 16];
        reader.read_exact(&mut rec)?;
        let cid = [rec[0], rec[1], rec[2], rec[3]];
        if !is_video_chunk_id(cid) {
            continue;
        }
        let flags = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
        let raw_off = u64::from(u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]));
        let size = u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]) as usize;
        if size > limits.max_packet_bytes {
            return Err(RustCvError::MemoryLimitExceeded(format!(
                "AVI packet size ({size}) exceeds VideoDecodeLimits::max_packet_bytes ({})",
                limits.max_packet_bytes
            )));
        }

        // Detect relative-to-`movi` vs absolute offsets on the first entry.
        let use_relative = match offset_mode {
            Some(m) => m,
            None => {
                let rel_hdr = movi_type_off.checked_add(raw_off);
                let rel_matches = rel_hdr
                    .filter(|&off| off + 8 <= file_len)
                    .and_then(|off| {
                        reader.seek(SeekFrom::Start(off)).ok()?;
                        let mut probe = [0u8; 4];
                        reader.read_exact(&mut probe).ok()?;
                        Some(probe == cid)
                    })
                    .unwrap_or(false);
                offset_mode = Some(rel_matches);
                rel_matches
            }
        };

        let hdr_offset = if use_relative {
            movi_type_off.checked_add(raw_off)
        } else {
            Some(raw_off)
        }
        .ok_or_else(|| RustCvError::InvalidDimensions("AVI idx1 offset overflow".to_string()))?;

        let data_offset = hdr_offset.checked_add(8).ok_or_else(|| {
            RustCvError::InvalidDimensions("AVI idx1 data offset overflow".to_string())
        })?;
        let end_offset = data_offset
            .checked_add(size as u64)
            .ok_or_else(|| RustCvError::InvalidDimensions("AVI packet end overflow".to_string()))?;
        if end_offset > file_len {
            return Err(RustCvError::InvalidDimensions(format!(
                "AVI idx1 frame extends past EOF (end={end_offset}, file_len={file_len})"
            )));
        }

        frames.push(AviFrameEntry {
            data_offset,
            size,
            is_keyframe: (flags & AVIIF_KEYFRAME) != 0 || cid == *b"00db",
        });
    }

    Ok(frames)
}

fn scan_movi_chunks<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    file_len: u64,
    limits: VideoDecodeLimits,
) -> Result<Vec<AviFrameEntry>> {
    let mut frames = Vec::new();
    let mut pos = start;
    let bound = end.min(file_len);
    while pos + 8 <= bound {
        reader.seek(SeekFrom::Start(pos))?;
        let mut hdr = [0u8; 8];
        if reader.read_exact(&mut hdr).is_err() {
            break;
        }
        let cid = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(size as u64) else {
            return Err(RustCvError::InvalidDimensions(
                "AVI movi chunk size overflow".to_string(),
            ));
        };
        if data_end > bound {
            return Err(RustCvError::InvalidDimensions(
                "AVI movi chunk truncated before EOF".to_string(),
            ));
        }

        if is_video_chunk_id(cid) {
            if frames.len() >= limits.max_frames {
                return Err(RustCvError::MemoryLimitExceeded(format!(
                    "AVI frame count exceeds VideoDecodeLimits::max_frames ({})",
                    limits.max_frames
                )));
            }
            if size > limits.max_packet_bytes {
                return Err(RustCvError::MemoryLimitExceeded(format!(
                    "AVI packet size ({size}) exceeds VideoDecodeLimits::max_packet_bytes ({})",
                    limits.max_packet_bytes
                )));
            }
            frames.push(AviFrameEntry {
                data_offset: data_start,
                size,
                is_keyframe: true,
            });
        }

        let padded = (size as u64).saturating_add((size as u64) & 1);
        let Some(next_pos) = data_start.checked_add(padded) else {
            break;
        };
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn in_memory_avi_mux_demux_seek_and_corrupt_rejection() {
        let mut cursor = Cursor::new(Vec::new());
        let mut muxer = AviMuxer::new(&mut cursor, VideoCodec::Mjpeg, 25.0, 16, 12).unwrap();
        let payloads = [
            vec![0xFFu8, 0xD8, 0x01, 0x02, 0xFF, 0xD9],
            vec![0xFFu8, 0xD8, 0xAA, 0xFF, 0xD9], // odd length -> exercises RIFF 2-byte pad!
            vec![0xFFu8, 0xD8, 0x10, 0x20, 0x30, 0x40, 0xFF, 0xD9],
        ];
        for (i, data) in payloads.iter().enumerate() {
            let pkt = EncodedPacket {
                codec: VideoCodec::Mjpeg,
                data,
                pts_us: (i as u64) * 40_000,
                dts_us: (i as u64) * 40_000,
                duration_us: 40_000,
                is_keyframe: true,
                width: 16,
                height: 12,
            };
            muxer.write_packet(&pkt).unwrap();
        }
        let _ = muxer.finish().unwrap();
        let bytes = cursor.into_inner();

        let mut demux = AviDemuxer::open(Cursor::new(bytes.as_slice())).unwrap();
        assert_eq!(demux.stream_info().frame_count, Some(3));
        assert_eq!(demux.stream_info().codec, VideoCodec::Mjpeg);

        let mut buf = Vec::new();
        for expected in &payloads {
            let pkt = demux.read_packet_into(&mut buf).unwrap().unwrap();
            assert_eq!(pkt.data, expected.as_slice());
        }
        assert!(demux.read_packet_into(&mut buf).unwrap().is_none());

        // Seek back to frame 1
        demux.seek_frame(1).unwrap();
        let pkt1 = demux.read_packet_into(&mut buf).unwrap().unwrap();
        assert_eq!(pkt1.data, payloads[1].as_slice());
        assert!(demux.seek_frame(99).is_err());

        // Tight packet-size limit must reject the 8-byte frame cleanly
        let tight = VideoDecodeLimits {
            max_packet_bytes: 6,
            ..Default::default()
        };
        assert!(AviDemuxer::open_with_limits(Cursor::new(bytes.as_slice()), tight).is_err());
    }
}
