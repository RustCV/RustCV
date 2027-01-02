//! Pure-Rust ISO BMFF (MP4) container demuxer ([`Mp4Demuxer`]) and muxer ([`Mp4Muxer`]).
//!
//! Supports:
//! - [`VideoCodec::Mjpeg`] (`jpeg` / `mjpa` / `mp4v` MJPEG sample entries)
//! - [`VideoCodec::H264`] (`avc1` / `avc3` + `avcC` decoder configuration record)
//! - [`VideoCodec::H265`] (`hvc1` / `hev1` + `hvcC` decoder configuration record)
//!
//! Enforces strict [`VideoDecodeLimits`] (hard box recursion depth `<= 32`, checked 32/64-bit
//! box sizes, sample-table entry caps `<= max_frames`, and payload bounds `<= max_packet_bytes`)
//! so untrusted or fuzz-mutated MP4 inputs never panic or allocate unbounded memory.

use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{Result, RustCvError};
use crate::videoio::packet::{EncodedPacket, VideoCodec, VideoDecodeLimits, VideoStreamInfo};

/// Hard maximum nested ISO BMFF container depth to prevent stack exhaustion on malicious input.
const MAX_BOX_DEPTH: usize = 32;
/// Fixed microsecond timescale used by [`Mp4Muxer`] (`1 tick = 1 µs`).
const MUX_TIMESCALE: u32 = 1_000_000;

/// Single indexed sample inside an MP4 `mdat` payload.
#[derive(Debug, Clone, Copy)]
struct Mp4Sample {
    offset: u64,
    size: usize,
    pts_us: u64,
    duration_us: u64,
    is_keyframe: bool,
}

/// Pure-Rust ISO BMFF (MP4) demuxer over any `Read + Seek` stream.
pub struct Mp4Demuxer<R: Read + Seek> {
    reader: R,
    info: VideoStreamInfo,
    samples: Vec<Mp4Sample>,
    cursor: usize,
}

impl<R: Read + Seek> Mp4Demuxer<R> {
    /// Open and validate an MP4 stream using [`VideoDecodeLimits::default()`].
    pub fn open(reader: R) -> Result<Self> {
        Self::open_with_limits(reader, VideoDecodeLimits::default())
    }

    /// Open and validate an MP4 stream enforcing explicit [`VideoDecodeLimits`].
    pub fn open_with_limits(mut reader: R, limits: VideoDecodeLimits) -> Result<Self> {
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        if file_len < 8 {
            return Err(RustCvError::UnsupportedFormat(
                "MP4 stream too short to contain box header".to_string(),
            ));
        }

        // Locate top-level `moov` box (validating box boundaries along the way).
        let mut moov_span: Option<(u64, u64)> = None;
        let mut pos = 0u64;
        let mut box_count = 0usize;
        while pos < file_len {
            box_count += 1;
            if box_count > 10_000 {
                return Err(RustCvError::InvalidDimensions(
                    "MP4 top-level box count limit exceeded".to_string(),
                ));
            }
            let (btype, payload_start, box_end) = read_box_header(&mut reader, pos, file_len)?;
            if &btype == b"moov" {
                moov_span = Some((payload_start, box_end));
                break;
            }
            pos = box_end;
        }

        let Some((moov_start, moov_end)) = moov_span else {
            return Err(RustCvError::UnsupportedFormat(
                "MP4 stream missing `moov` box".to_string(),
            ));
        };

        // Parse the first video (`vide`) track inside `moov`.
        let parsed = parse_moov(&mut reader, moov_start, moov_end, file_len, limits, 1)?
            .ok_or_else(|| {
                RustCvError::UnsupportedFormat(
                    "MP4 `moov` contains no supported video track".to_string(),
                )
            })?;

        Ok(Self {
            reader,
            info: parsed.info,
            samples: parsed.samples,
            cursor: 0,
        })
    }

    /// Return parsed video stream metadata (including `avcC`/`hvcC` `extra_data`).
    pub fn stream_info(&self) -> &VideoStreamInfo {
        &self.info
    }

    /// Seek to an exact 0-based sample index (`0..=frame_count`).
    pub fn seek_frame(&mut self, frame_index: u64) -> Result<()> {
        let idx = usize::try_from(frame_index).map_err(|_| {
            RustCvError::InvalidDimensions(format!(
                "MP4 seek_frame index {frame_index} exceeds usize"
            ))
        })?;
        if idx > self.samples.len() {
            return Err(RustCvError::InvalidDimensions(format!(
                "MP4 seek_frame index {idx} out of range (frame_count={})",
                self.samples.len()
            )));
        }
        self.cursor = idx;
        Ok(())
    }

    /// Seek via binary search to the sample whose `pts_us` is nearest (at or preceding)
    /// `timestamp_us`, clamped to EOF.
    pub fn seek_timestamp_us(&mut self, timestamp_us: u64) -> Result<()> {
        if self.samples.is_empty() {
            self.cursor = 0;
            return Ok(());
        }
        let pos = self.samples.partition_point(|s| s.pts_us <= timestamp_us);
        self.cursor = pos.saturating_sub(1).min(self.samples.len());
        Ok(())
    }

    /// Read the next sample payload into `buf` with zero steady-state heap allocations.
    pub fn read_packet_into<'a>(
        &mut self,
        buf: &'a mut Vec<u8>,
    ) -> Result<Option<EncodedPacket<'a>>> {
        let Some(&sample) = self.samples.get(self.cursor) else {
            return Ok(None);
        };
        if buf.capacity() < sample.size {
            let additional = sample.size - buf.len();
            buf.try_reserve(additional).map_err(|_| {
                RustCvError::MemoryLimitExceeded(format!(
                    "MP4: failed to reserve {} bytes for packet buffer",
                    sample.size
                ))
            })?;
        }
        buf.resize(sample.size, 0);
        self.reader.seek(SeekFrom::Start(sample.offset))?;
        self.reader.read_exact(buf)?;
        self.cursor += 1;

        Ok(Some(EncodedPacket {
            codec: self.info.codec,
            data: buf.as_slice(),
            pts_us: sample.pts_us,
            dts_us: sample.pts_us,
            duration_us: sample.duration_us,
            is_keyframe: sample.is_keyframe,
            width: self.info.width,
            height: self.info.height,
        }))
    }
}

/// Recorded sample entry buffered by [`Mp4Muxer`] until `moov` is emitted on [`Mp4Muxer::finish`].
#[derive(Debug, Clone, Copy)]
struct MuxSample {
    offset: u64,
    size: u32,
    duration_us: u32,
    is_keyframe: bool,
}

/// Pure-Rust ISO BMFF (MP4) muxer supporting `Mjpeg`, `H264` (`avc1` + `avcC`), and `H265`
/// (`hvc1` + `hvcC`) over any `Write + Seek` sink.
pub struct Mp4Muxer<W: Write + Seek> {
    writer: W,
    codec: VideoCodec,
    width: u32,
    height: u32,
    fps: f64,
    default_duration_us: u32,
    extra_data: Vec<u8>,
    mdat_start_offset: u64,
    samples: Vec<MuxSample>,
}

impl<W: Write + Seek> Mp4Muxer<W> {
    /// Create a new MP4 muxer and emit `ftyp` + extended 64-bit `mdat` header.
    pub fn new(
        mut writer: W,
        codec: VideoCodec,
        fps: f64,
        width: u32,
        height: u32,
        extra_data: Vec<u8>,
    ) -> Result<Self> {
        if !matches!(
            codec,
            VideoCodec::Mjpeg | VideoCodec::H264 | VideoCodec::H265
        ) {
            return Err(RustCvError::UnsupportedFormat(format!(
                "MP4 muxer supports Mjpeg, H264, and H265 only, got {codec:?}"
            )));
        }
        if width == 0 || height == 0 || !fps.is_finite() || fps <= 0.0 {
            return Err(RustCvError::InvalidDimensions(format!(
                "MP4 muxer requires positive dimensions and finite fps > 0, got {width}x{height} @ {fps}"
            )));
        }
        if width > u32::from(u16::MAX) || height > u32::from(u16::MAX) {
            return Err(RustCvError::InvalidDimensions(format!(
                "MP4 VisualSampleEntry dimensions ({width}x{height}) exceed u16::MAX"
            )));
        }

        // Write `ftyp` box (24 bytes): isom / iso2 / mp41
        let mut ftyp = [0u8; 24];
        ftyp[0..4].copy_from_slice(&24u32.to_be_bytes());
        ftyp[4..8].copy_from_slice(b"ftyp");
        ftyp[8..12].copy_from_slice(b"isom");
        ftyp[12..16].copy_from_slice(&0x0000_0200u32.to_be_bytes());
        ftyp[16..20].copy_from_slice(b"isom");
        ftyp[20..24].copy_from_slice(b"mp41");
        writer.write_all(&ftyp)?;

        // Write 16-byte extended-size `mdat` header (`size == 1`, `largesize` patched on finish).
        let mdat_start_offset = writer.stream_position()?;
        writer.write_all(&1u32.to_be_bytes())?;
        writer.write_all(b"mdat")?;
        writer.write_all(&16u64.to_be_bytes())?;

        let default_duration_us =
            (1_000_000.0 / fps).round().clamp(1.0, f64::from(u32::MAX)) as u32;

        Ok(Self {
            writer,
            codec,
            width,
            height,
            fps,
            default_duration_us,
            extra_data,
            mdat_start_offset,
            samples: Vec::new(),
        })
    }

    /// Append an encoded packet directly into `mdat` with zero re-encoding.
    pub fn write_packet(&mut self, pkt: &EncodedPacket<'_>) -> Result<()> {
        if pkt.codec != self.codec {
            return Err(RustCvError::UnsupportedFormat(format!(
                "MP4 muxer configured for {:?}, cannot write {:?} packet",
                self.codec, pkt.codec
            )));
        }
        let size = u32::try_from(pkt.data.len()).map_err(|_| {
            RustCvError::MemoryLimitExceeded("MP4 sample size exceeds u32::MAX".to_string())
        })?;
        let offset = self.writer.stream_position()?;
        self.writer.write_all(pkt.data)?;
        let dur = if pkt.duration_us > 0 {
            pkt.duration_us.min(u64::from(u32::MAX)) as u32
        } else {
            self.default_duration_us
        };
        self.samples.push(MuxSample {
            offset,
            size,
            duration_us: dur,
            is_keyframe: pkt.is_keyframe,
        });
        Ok(())
    }

    /// Return the number of samples written so far.
    pub fn frames_written(&self) -> u64 {
        self.samples.len() as u64
    }

    /// Return stream metadata for this muxer.
    pub fn stream_info(&self) -> VideoStreamInfo {
        let dur: u64 = self.samples.iter().map(|s| u64::from(s.duration_us)).sum();
        VideoStreamInfo {
            width: self.width,
            height: self.height,
            fps: self.fps,
            frame_count: Some(self.frames_written()),
            duration_us: Some(dur),
            codec: self.codec,
            extra_data: self.extra_data.clone(),
        }
    }

    /// Patch `mdat` 64-bit size, serialize the complete `moov` box tree, and flush.
    pub fn finish(mut self) -> Result<W> {
        let mdat_end = self.writer.stream_position()?;
        let mdat_size = mdat_end
            .checked_sub(self.mdat_start_offset)
            .ok_or_else(|| RustCvError::InvalidDimensions("MP4 mdat size underflow".to_string()))?;

        // Patch `mdat` largesize at `mdat_start_offset + 8`.
        self.writer
            .seek(SeekFrom::Start(self.mdat_start_offset + 8))?;
        self.writer.write_all(&mdat_size.to_be_bytes())?;
        self.writer.seek(SeekFrom::Start(mdat_end))?;

        let moov = self.build_moov_box()?;
        self.writer.write_all(&moov)?;
        self.writer.flush()?;
        Ok(self.writer)
    }

    fn build_moov_box(&self) -> Result<Vec<u8>> {
        let total_duration: u64 = self.samples.iter().map(|s| u64::from(s.duration_us)).sum();
        let mvhd = build_mvhd_v1(MUX_TIMESCALE, total_duration);
        let tkhd = build_tkhd_v1(1, total_duration, self.width, self.height);
        let mdhd = build_mdhd_v1(MUX_TIMESCALE, total_duration);
        let hdlr = build_hdlr_vide();
        let vmhd = build_vmhd();
        let dinf = build_dinf();

        let stsd = build_stsd(
            self.codec,
            self.width as u16,
            self.height as u16,
            &self.extra_data,
        )?;
        let stts = build_stts(&self.samples);
        let stsc = build_stsc_one_per_chunk(!self.samples.is_empty());
        let stsz = build_stsz(&self.samples)?;
        let co64 = build_co64(&self.samples)?;
        let stss = build_stss(&self.samples);

        let mut stbl_payload = Vec::new();
        stbl_payload.extend_from_slice(&stsd);
        stbl_payload.extend_from_slice(&stts);
        stbl_payload.extend_from_slice(&stsc);
        stbl_payload.extend_from_slice(&stsz);
        stbl_payload.extend_from_slice(&co64);
        if let Some(stss_box) = stss {
            stbl_payload.extend_from_slice(&stss_box);
        }
        let stbl = wrap_box(b"stbl", &stbl_payload)?;

        let mut minf_payload = Vec::new();
        minf_payload.extend_from_slice(&vmhd);
        minf_payload.extend_from_slice(&dinf);
        minf_payload.extend_from_slice(&stbl);
        let minf = wrap_box(b"minf", &minf_payload)?;

        let mut mdia_payload = Vec::new();
        mdia_payload.extend_from_slice(&mdhd);
        mdia_payload.extend_from_slice(&hdlr);
        mdia_payload.extend_from_slice(&minf);
        let mdia = wrap_box(b"mdia", &mdia_payload)?;

        let mut trak_payload = Vec::new();
        trak_payload.extend_from_slice(&tkhd);
        trak_payload.extend_from_slice(&mdia);
        let trak = wrap_box(b"trak", &trak_payload)?;

        let mut moov_payload = Vec::new();
        moov_payload.extend_from_slice(&mvhd);
        moov_payload.extend_from_slice(&trak);
        wrap_box(b"moov", &moov_payload)
    }
}

// ============================================================================
// Private ISO BMFF Box Reader & Track Parser
// ============================================================================

struct ParsedTrack {
    info: VideoStreamInfo,
    samples: Vec<Mp4Sample>,
}

/// Reads an ISO BMFF box header at `pos`, returning `(box_type, payload_start, box_end)`.
fn read_box_header<R: Read + Seek>(
    reader: &mut R,
    pos: u64,
    parent_end: u64,
) -> Result<([u8; 4], u64, u64)> {
    if pos + 8 > parent_end {
        return Err(RustCvError::InvalidDimensions(
            "MP4 box header truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(pos))?;
    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr)?;
    let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let btype = [hdr[4], hdr[5], hdr[6], hdr[7]];

    let (payload_start, box_end) = if size32 == 0 {
        (pos + 8, parent_end)
    } else if size32 == 1 {
        if pos + 16 > parent_end {
            return Err(RustCvError::InvalidDimensions(
                "MP4 extended 64-bit box header truncated".to_string(),
            ));
        }
        let mut ext = [0u8; 8];
        reader.read_exact(&mut ext)?;
        let size64 = u64::from_be_bytes(ext);
        if size64 < 16 {
            return Err(RustCvError::InvalidDimensions(
                "MP4 extended box size < 16".to_string(),
            ));
        }
        let end = pos.checked_add(size64).ok_or_else(|| {
            RustCvError::InvalidDimensions("MP4 extended box end overflow".to_string())
        })?;
        (pos + 16, end)
    } else {
        let size64 = u64::from(size32);
        if size64 < 8 {
            return Err(RustCvError::InvalidDimensions(
                "MP4 box size < 8".to_string(),
            ));
        }
        let end = pos
            .checked_add(size64)
            .ok_or_else(|| RustCvError::InvalidDimensions("MP4 box end overflow".to_string()))?;
        (pos + 8, end)
    };

    if box_end > parent_end || box_end <= pos {
        return Err(RustCvError::InvalidDimensions(format!(
            "MP4 box {:?} out of bounds (start={pos}, end={box_end}, parent_end={parent_end})",
            String::from_utf8_lossy(&btype)
        )));
    }
    Ok((btype, payload_start, box_end))
}

fn parse_moov<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    file_len: u64,
    limits: VideoDecodeLimits,
    depth: usize,
) -> Result<Option<ParsedTrack>> {
    if depth > MAX_BOX_DEPTH {
        return Err(RustCvError::InvalidDimensions(
            "MP4 box nesting depth exceeded".to_string(),
        ));
    }
    let mut pos = start;
    while pos < end {
        let (btype, p_start, b_end) = read_box_header(reader, pos, end)?;
        if &btype == b"trak" {
            if let Some(track) = parse_trak(reader, p_start, b_end, file_len, limits, depth + 1)? {
                return Ok(Some(track));
            }
        }
        pos = b_end;
    }
    Ok(None)
}

fn parse_trak<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    file_len: u64,
    limits: VideoDecodeLimits,
    depth: usize,
) -> Result<Option<ParsedTrack>> {
    if depth > MAX_BOX_DEPTH {
        return Err(RustCvError::InvalidDimensions(
            "MP4 box nesting depth exceeded".to_string(),
        ));
    }
    let mut pos = start;
    while pos < end {
        let (btype, p_start, b_end) = read_box_header(reader, pos, end)?;
        if &btype == b"mdia" {
            return parse_mdia(reader, p_start, b_end, file_len, limits, depth + 1);
        }
        pos = b_end;
    }
    Ok(None)
}

fn parse_mdia<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    file_len: u64,
    limits: VideoDecodeLimits,
    depth: usize,
) -> Result<Option<ParsedTrack>> {
    if depth > MAX_BOX_DEPTH {
        return Err(RustCvError::InvalidDimensions(
            "MP4 box nesting depth exceeded".to_string(),
        ));
    }
    let mut is_video = false;
    let mut timescale: u32 = 0;
    let mut mdhd_duration: u64 = 0;
    let mut minf_span: Option<(u64, u64)> = None;

    let mut pos = start;
    while pos < end {
        let (btype, p_start, b_end) = read_box_header(reader, pos, end)?;
        match &btype {
            b"hdlr" => {
                if b_end - p_start >= 12 {
                    reader.seek(SeekFrom::Start(p_start + 8))?;
                    let mut h = [0u8; 4];
                    reader.read_exact(&mut h)?;
                    if &h == b"vide" {
                        is_video = true;
                    }
                }
            }
            b"mdhd" => {
                if b_end - p_start >= 24 {
                    reader.seek(SeekFrom::Start(p_start))?;
                    let mut vbuf = [0u8; 4];
                    reader.read_exact(&mut vbuf)?;
                    let version = vbuf[0];
                    if version == 0 && b_end - p_start >= 20 {
                        let mut buf = [0u8; 16];
                        reader.read_exact(&mut buf)?;
                        timescale = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
                        mdhd_duration =
                            u64::from(u32::from_be_bytes([buf[12], buf[13], buf[14], buf[15]]));
                    } else if version == 1 && b_end - p_start >= 32 {
                        let mut buf = [0u8; 28];
                        reader.read_exact(&mut buf)?;
                        timescale = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
                        mdhd_duration = u64::from_be_bytes([
                            buf[20], buf[21], buf[22], buf[23], buf[24], buf[25], buf[26], buf[27],
                        ]);
                    }
                }
            }
            b"minf" => {
                minf_span = Some((p_start, b_end));
            }
            _ => {}
        }
        pos = b_end;
    }

    if !is_video {
        return Ok(None);
    }
    let Some((minf_start, minf_end)) = minf_span else {
        return Ok(None);
    };
    let timescale = if timescale == 0 {
        MUX_TIMESCALE
    } else {
        timescale
    };

    // Locate `stbl` inside `minf`.
    let mut stbl_span = None;
    let mut mpos = minf_start;
    while mpos < minf_end {
        let (btype, p_start, b_end) = read_box_header(reader, mpos, minf_end)?;
        if &btype == b"stbl" {
            stbl_span = Some((p_start, b_end));
            break;
        }
        mpos = b_end;
    }
    let Some((stbl_start, stbl_end)) = stbl_span else {
        return Ok(None);
    };

    parse_stbl(
        reader,
        stbl_start,
        stbl_end,
        file_len,
        timescale,
        mdhd_duration,
        limits,
        depth + 1,
    )
    .map(Some)
}

#[allow(clippy::too_many_arguments)]
fn parse_stbl<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    file_len: u64,
    timescale: u32,
    mdhd_duration: u64,
    limits: VideoDecodeLimits,
    depth: usize,
) -> Result<ParsedTrack> {
    if depth > MAX_BOX_DEPTH {
        return Err(RustCvError::InvalidDimensions(
            "MP4 box nesting depth exceeded".to_string(),
        ));
    }

    let mut stsd_parsed: Option<(VideoCodec, u32, u32, Vec<u8>)> = None;
    let mut stts_entries: Vec<(u32, u32)> = Vec::new();
    let mut stsc_entries: Vec<(u32, u32)> = Vec::new();
    let mut stsz_sizes: Vec<usize> = Vec::new();
    let mut chunk_offsets: Vec<u64> = Vec::new();
    let mut stss_keyframes: Option<Vec<u32>> = None;

    let mut pos = start;
    while pos < end {
        let (btype, p_start, b_end) = read_box_header(reader, pos, end)?;
        match &btype {
            b"stsd" => {
                stsd_parsed = Some(parse_stsd(reader, p_start, b_end, limits, depth + 1)?);
            }
            b"stts" => {
                stts_entries = parse_stts(reader, p_start, b_end, limits)?;
            }
            b"stsc" => {
                stsc_entries = parse_stsc(reader, p_start, b_end, limits)?;
            }
            b"stsz" => {
                stsz_sizes = parse_stsz(reader, p_start, b_end, limits)?;
            }
            b"stco" => {
                chunk_offsets = parse_stco(reader, p_start, b_end, limits)?;
            }
            b"co64" => {
                chunk_offsets = parse_co64(reader, p_start, b_end, limits)?;
            }
            b"stss" => {
                stss_keyframes = Some(parse_stss(reader, p_start, b_end, limits)?);
            }
            _ => {}
        }
        pos = b_end;
    }

    let (codec, width, height, extra_data) = stsd_parsed.ok_or_else(|| {
        RustCvError::UnsupportedFormat("MP4 video track missing `stsd` box".to_string())
    })?;

    if width == 0 || height == 0 || width > limits.max_width || height > limits.max_height {
        return Err(RustCvError::InvalidDimensions(format!(
            "MP4 video dimensions ({width}x{height}) invalid or exceed VideoDecodeLimits ({}x{})",
            limits.max_width, limits.max_height
        )));
    }

    let sample_count = stsz_sizes.len();
    if sample_count > limits.max_frames {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "MP4 sample count ({sample_count}) exceeds VideoDecodeLimits::max_frames ({})",
            limits.max_frames
        )));
    }

    // Expand `stts` durations per sample (fallback to 1/30s ticks if absent).
    let mut sample_durations_ticks = Vec::with_capacity(sample_count);
    for &(cnt, delta) in &stts_entries {
        let take = (cnt as usize).min(sample_count.saturating_sub(sample_durations_ticks.len()));
        sample_durations_ticks.resize(sample_durations_ticks.len() + take, delta);
        if sample_durations_ticks.len() >= sample_count {
            break;
        }
    }
    let fallback_delta = (u64::from(timescale) / 30).max(1) as u32;
    if sample_durations_ticks.len() < sample_count {
        sample_durations_ticks.resize(sample_count, fallback_delta);
    }

    // Build keyframe lookup table (per ISO 14496-12, absent `stss` means every sample is sync).
    let mut is_keyframe_flags = vec![stss_keyframes.is_none(); sample_count];
    if let Some(ref syncs) = stss_keyframes {
        for &one_based in syncs {
            if one_based >= 1 {
                if let Some(slot) = is_keyframe_flags.get_mut((one_based - 1) as usize) {
                    *slot = true;
                }
            }
        }
    }

    // Map each sample to its byte offset in `mdat` via `stsc` + `stco`/`co64` + `stsz`.
    let mut samples = Vec::with_capacity(sample_count);
    if sample_count > 0 {
        if chunk_offsets.is_empty() || stsc_entries.is_empty() {
            return Err(RustCvError::InvalidDimensions(
                "MP4 track missing chunk table (`stsc`/`stco`/`co64`)".to_string(),
            ));
        }

        let mut sample_idx = 0usize;
        let mut pts_ticks = 0u64;
        let num_chunks = chunk_offsets.len();

        for (stsc_i, &(first_chunk_1b, samples_per_chunk)) in stsc_entries.iter().enumerate() {
            if first_chunk_1b == 0 || samples_per_chunk == 0 {
                return Err(RustCvError::InvalidDimensions(
                    "MP4 invalid zero entry in `stsc`".to_string(),
                ));
            }
            let start_chunk = (first_chunk_1b - 1) as usize;
            let end_chunk = stsc_entries
                .get(stsc_i + 1)
                .map(|&(next_fc, _)| (next_fc.saturating_sub(1)) as usize)
                .unwrap_or(num_chunks)
                .min(num_chunks);

            for &base_off in chunk_offsets.iter().take(end_chunk).skip(start_chunk) {
                let mut cur_off = base_off;
                for _ in 0..samples_per_chunk {
                    if sample_idx >= sample_count {
                        break;
                    }
                    let sz = stsz_sizes[sample_idx];
                    let sample_end = cur_off.checked_add(sz as u64).ok_or_else(|| {
                        RustCvError::InvalidDimensions("MP4 sample offset overflow".to_string())
                    })?;
                    if sample_end > file_len {
                        return Err(RustCvError::InvalidDimensions(format!(
                            "MP4 sample {sample_idx} extends past EOF ({sample_end} > {file_len})"
                        )));
                    }
                    let delta = u64::from(sample_durations_ticks[sample_idx]);
                    let pts_us = ticks_to_us(pts_ticks, timescale);
                    let dur_us = ticks_to_us(delta, timescale);
                    samples.push(Mp4Sample {
                        offset: cur_off,
                        size: sz,
                        pts_us,
                        duration_us: dur_us,
                        is_keyframe: is_keyframe_flags[sample_idx],
                    });
                    cur_off = sample_end;
                    pts_ticks = pts_ticks.saturating_add(delta);
                    sample_idx += 1;
                }
                if sample_idx >= sample_count {
                    break;
                }
            }
            if sample_idx >= sample_count {
                break;
            }
        }

        if samples.len() != sample_count {
            return Err(RustCvError::InvalidDimensions(format!(
                "MP4 sample table mismatch: stsz={sample_count}, mapped={}",
                samples.len()
            )));
        }
    }

    let total_dur_us = if !samples.is_empty() {
        let last = samples[samples.len() - 1];
        Some(last.pts_us.saturating_add(last.duration_us))
    } else if mdhd_duration > 0 {
        Some(ticks_to_us(mdhd_duration, timescale))
    } else {
        Some(0)
    };

    let fps = match total_dur_us {
        Some(dur) if dur > 0 && !samples.is_empty() => {
            (samples.len() as f64) * 1_000_000.0 / (dur as f64)
        }
        _ => 30.0,
    };

    Ok(ParsedTrack {
        info: VideoStreamInfo {
            width,
            height,
            fps,
            frame_count: Some(samples.len() as u64),
            duration_us: total_dur_us,
            codec,
            extra_data,
        },
        samples,
    })
}

fn ticks_to_us(ticks: u64, timescale: u32) -> u64 {
    ((u128::from(ticks) * 1_000_000) / u128::from(timescale)) as u64
}

fn parse_stsd<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    limits: VideoDecodeLimits,
    depth: usize,
) -> Result<(VideoCodec, u32, u32, Vec<u8>)> {
    if depth > MAX_BOX_DEPTH {
        return Err(RustCvError::InvalidDimensions(
            "MP4 box nesting depth exceeded".to_string(),
        ));
    }
    if end - start < 8 {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stsd` box truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(start + 4))?;
    let mut cnt_buf = [0u8; 4];
    reader.read_exact(&mut cnt_buf)?;
    let entry_count = u32::from_be_bytes(cnt_buf);
    if entry_count == 0 {
        return Err(RustCvError::UnsupportedFormat(
            "MP4 `stsd` has zero sample descriptions".to_string(),
        ));
    }

    let (entry_type, entry_payload, entry_end) = read_box_header(reader, start + 8, end)?;
    // VisualSampleEntry fixed header after 8-byte box header is 78 bytes.
    if entry_end - entry_payload < 78 {
        return Err(RustCvError::InvalidDimensions(
            "MP4 VisualSampleEntry truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(entry_payload + 24))?;
    let mut wh = [0u8; 4];
    reader.read_exact(&mut wh)?;
    let width = u32::from(u16::from_be_bytes([wh[0], wh[1]]));
    let height = u32::from(u16::from_be_bytes([wh[2], wh[3]]));

    let codec = match &entry_type {
        b"jpeg" | b"mjpa" | b"mp4v" => VideoCodec::Mjpeg,
        b"avc1" | b"avc3" => VideoCodec::H264,
        b"hvc1" | b"hev1" => VideoCodec::H265,
        other => {
            return Err(RustCvError::UnsupportedFormat(format!(
                "unsupported MP4 video sample entry {:?}",
                String::from_utf8_lossy(other)
            )));
        }
    };

    // Scan child config boxes (`avcC` / `hvcC`) after the 78-byte VisualSampleEntry header.
    let mut extra_data = Vec::new();
    let mut cpos = entry_payload + 78;
    while cpos + 8 <= entry_end {
        let Ok((ctype, cstart, cend)) = read_box_header(reader, cpos, entry_end) else {
            break;
        };
        if (codec == VideoCodec::H264 && &ctype == b"avcC")
            || (codec == VideoCodec::H265 && &ctype == b"hvcC")
        {
            let clen = usize::try_from(cend - cstart).map_err(|_| {
                RustCvError::MemoryLimitExceeded(
                    "MP4 codec extra_data length exceeds usize".to_string(),
                )
            })?;
            if clen > limits.max_packet_bytes {
                return Err(RustCvError::MemoryLimitExceeded(
                    "MP4 codec extra_data exceeds max_packet_bytes".to_string(),
                ));
            }
            extra_data.resize(clen, 0);
            reader.seek(SeekFrom::Start(cstart))?;
            reader.read_exact(&mut extra_data)?;
            break;
        }
        cpos = cend;
    }

    Ok((codec, width, height, extra_data))
}

fn parse_stts<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    limits: VideoDecodeLimits,
) -> Result<Vec<(u32, u32)>> {
    if end - start < 8 {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stts` truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(start + 4))?;
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    let count = usize::try_from(u32::from_be_bytes(buf)).map_err(|_| {
        RustCvError::MemoryLimitExceeded("MP4 `stts` entry count exceeds usize".to_string())
    })?;
    if count > limits.max_frames {
        return Err(RustCvError::MemoryLimitExceeded(
            "MP4 `stts` entry count exceeds max_frames".to_string(),
        ));
    }
    let table_end = (count as u64)
        .checked_mul(8)
        .and_then(|n| start.checked_add(8).and_then(|s| s.checked_add(n)))
        .ok_or_else(|| RustCvError::InvalidDimensions("MP4 `stts` size overflow".to_string()))?;
    if table_end > end {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stts` truncated".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut rec = [0u8; 8];
        reader.read_exact(&mut rec)?;
        out.push((
            u32::from_be_bytes([rec[0], rec[1], rec[2], rec[3]]),
            u32::from_be_bytes([rec[4], rec[5], rec[6], rec[7]]),
        ));
    }
    Ok(out)
}

fn parse_stsc<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    limits: VideoDecodeLimits,
) -> Result<Vec<(u32, u32)>> {
    if end - start < 8 {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stsc` truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(start + 4))?;
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    let count = usize::try_from(u32::from_be_bytes(buf)).map_err(|_| {
        RustCvError::MemoryLimitExceeded("MP4 `stsc` entry count exceeds usize".to_string())
    })?;
    if count > limits.max_frames {
        return Err(RustCvError::MemoryLimitExceeded(
            "MP4 `stsc` entry count exceeds max_frames".to_string(),
        ));
    }
    let table_end = (count as u64)
        .checked_mul(12)
        .and_then(|n| start.checked_add(8).and_then(|s| s.checked_add(n)))
        .ok_or_else(|| RustCvError::InvalidDimensions("MP4 `stsc` size overflow".to_string()))?;
    if table_end > end {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stsc` truncated".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut rec = [0u8; 12];
        reader.read_exact(&mut rec)?;
        let first_chunk = u32::from_be_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let samples_per_chunk = u32::from_be_bytes([rec[4], rec[5], rec[6], rec[7]]);
        out.push((first_chunk, samples_per_chunk));
    }
    Ok(out)
}

fn parse_stsz<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    limits: VideoDecodeLimits,
) -> Result<Vec<usize>> {
    if end - start < 12 {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stsz` truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(start + 4))?;
    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr)?;
    let fixed_size = usize::try_from(u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]))
        .map_err(|_| {
            RustCvError::MemoryLimitExceeded("MP4 fixed sample size exceeds usize".to_string())
        })?;
    let count =
        usize::try_from(u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]])).map_err(|_| {
            RustCvError::MemoryLimitExceeded("MP4 `stsz` sample count exceeds usize".to_string())
        })?;
    if count > limits.max_frames {
        return Err(RustCvError::MemoryLimitExceeded(format!(
            "MP4 `stsz` sample count ({count}) exceeds VideoDecodeLimits::max_frames ({})",
            limits.max_frames
        )));
    }
    if fixed_size != 0 {
        if fixed_size > limits.max_packet_bytes {
            return Err(RustCvError::MemoryLimitExceeded(
                "MP4 fixed sample size exceeds max_packet_bytes".to_string(),
            ));
        }
        return Ok(vec![fixed_size; count]);
    }
    let table_end = (count as u64)
        .checked_mul(4)
        .and_then(|n| start.checked_add(12).and_then(|s| s.checked_add(n)))
        .ok_or_else(|| RustCvError::InvalidDimensions("MP4 `stsz` size overflow".to_string()))?;
    if table_end > end {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stsz` truncated".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut s = [0u8; 4];
        reader.read_exact(&mut s)?;
        let sz = u32::from_be_bytes(s) as usize;
        if sz > limits.max_packet_bytes {
            return Err(RustCvError::MemoryLimitExceeded(format!(
                "MP4 sample size ({sz}) exceeds VideoDecodeLimits::max_packet_bytes ({})",
                limits.max_packet_bytes
            )));
        }
        out.push(sz);
    }
    Ok(out)
}

fn parse_stco<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    limits: VideoDecodeLimits,
) -> Result<Vec<u64>> {
    if end - start < 8 {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stco` truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(start + 4))?;
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    let count = usize::try_from(u32::from_be_bytes(buf)).map_err(|_| {
        RustCvError::MemoryLimitExceeded("MP4 `stco` entry count exceeds usize".to_string())
    })?;
    if count > limits.max_frames {
        return Err(RustCvError::MemoryLimitExceeded(
            "MP4 `stco` entry count exceeds max_frames".to_string(),
        ));
    }
    let table_end = (count as u64)
        .checked_mul(4)
        .and_then(|n| start.checked_add(8).and_then(|s| s.checked_add(n)))
        .ok_or_else(|| RustCvError::InvalidDimensions("MP4 `stco` size overflow".to_string()))?;
    if table_end > end {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stco` truncated".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut o = [0u8; 4];
        reader.read_exact(&mut o)?;
        out.push(u64::from(u32::from_be_bytes(o)));
    }
    Ok(out)
}

fn parse_co64<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    limits: VideoDecodeLimits,
) -> Result<Vec<u64>> {
    if end - start < 8 {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `co64` truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(start + 4))?;
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    let count = usize::try_from(u32::from_be_bytes(buf)).map_err(|_| {
        RustCvError::MemoryLimitExceeded("MP4 `co64` entry count exceeds usize".to_string())
    })?;
    if count > limits.max_frames {
        return Err(RustCvError::MemoryLimitExceeded(
            "MP4 `co64` entry count exceeds max_frames".to_string(),
        ));
    }
    let table_end = (count as u64)
        .checked_mul(8)
        .and_then(|n| start.checked_add(8).and_then(|s| s.checked_add(n)))
        .ok_or_else(|| RustCvError::InvalidDimensions("MP4 `co64` size overflow".to_string()))?;
    if table_end > end {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `co64` truncated".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut o = [0u8; 8];
        reader.read_exact(&mut o)?;
        out.push(u64::from_be_bytes(o));
    }
    Ok(out)
}

fn parse_stss<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    limits: VideoDecodeLimits,
) -> Result<Vec<u32>> {
    if end - start < 8 {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stss` truncated".to_string(),
        ));
    }
    reader.seek(SeekFrom::Start(start + 4))?;
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    let count = usize::try_from(u32::from_be_bytes(buf)).map_err(|_| {
        RustCvError::MemoryLimitExceeded("MP4 `stss` entry count exceeds usize".to_string())
    })?;
    if count > limits.max_frames {
        return Err(RustCvError::MemoryLimitExceeded(
            "MP4 `stss` entry count exceeds max_frames".to_string(),
        ));
    }
    let table_end = (count as u64)
        .checked_mul(4)
        .and_then(|n| start.checked_add(8).and_then(|s| s.checked_add(n)))
        .ok_or_else(|| RustCvError::InvalidDimensions("MP4 `stss` size overflow".to_string()))?;
    if table_end > end {
        return Err(RustCvError::InvalidDimensions(
            "MP4 `stss` truncated".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut s = [0u8; 4];
        reader.read_exact(&mut s)?;
        out.push(u32::from_be_bytes(s));
    }
    Ok(out)
}

// ============================================================================
// Private ISO BMFF Box Serialization Helpers
// ============================================================================

fn wrap_box(btype: &[u8; 4], payload: &[u8]) -> Result<Vec<u8>> {
    let total = payload
        .len()
        .checked_add(8)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| RustCvError::MemoryLimitExceeded("MP4 box exceeds 4 GiB".to_string()))?;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(btype);
    out.extend_from_slice(payload);
    Ok(out)
}

fn build_mvhd_v1(timescale: u32, duration: u64) -> Vec<u8> {
    let mut p = Vec::with_capacity(112);
    p.extend_from_slice(&[1, 0, 0, 0]); // version=1, flags=0
    p.extend_from_slice(&0u64.to_be_bytes()); // creation_time
    p.extend_from_slice(&0u64.to_be_bytes()); // modification_time
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&duration.to_be_bytes());
    p.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    p.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
    p.extend_from_slice(&[0u8; 10]); // reserved
                                     // Identity 3x3 matrix (36 bytes)
    let matrix: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];
    for m in matrix {
        p.extend_from_slice(&m.to_be_bytes());
    }
    p.extend_from_slice(&[0u8; 24]); // pre_defined
    p.extend_from_slice(&2u32.to_be_bytes()); // next_track_ID
    wrap_box(b"mvhd", &p).expect("fixed-size mvhd")
}

fn build_tkhd_v1(track_id: u32, duration: u64, width: u32, height: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(96);
    p.extend_from_slice(&[1, 0, 0, 3]); // version=1, flags=track_enabled|track_in_movie
    p.extend_from_slice(&0u64.to_be_bytes()); // creation_time
    p.extend_from_slice(&0u64.to_be_bytes()); // modification_time
    p.extend_from_slice(&track_id.to_be_bytes());
    p.extend_from_slice(&0u32.to_be_bytes()); // reserved
    p.extend_from_slice(&duration.to_be_bytes());
    p.extend_from_slice(&[0u8; 8]); // reserved
    p.extend_from_slice(&0u16.to_be_bytes()); // layer
    p.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
    p.extend_from_slice(&0u16.to_be_bytes()); // volume
    p.extend_from_slice(&0u16.to_be_bytes()); // reserved
    let matrix: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];
    for m in matrix {
        p.extend_from_slice(&m.to_be_bytes());
    }
    p.extend_from_slice(&(width << 16).to_be_bytes());
    p.extend_from_slice(&(height << 16).to_be_bytes());
    wrap_box(b"tkhd", &p).expect("fixed-size tkhd")
}

fn build_mdhd_v1(timescale: u32, duration: u64) -> Vec<u8> {
    let mut p = Vec::with_capacity(36);
    p.extend_from_slice(&[1, 0, 0, 0]); // version=1
    p.extend_from_slice(&0u64.to_be_bytes()); // creation_time
    p.extend_from_slice(&0u64.to_be_bytes()); // modification_time
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&duration.to_be_bytes());
    p.extend_from_slice(&0x55C4u16.to_be_bytes()); // language = "und"
    p.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    wrap_box(b"mdhd", &p).expect("fixed-size mdhd")
}

fn build_hdlr_vide() -> Vec<u8> {
    let mut p = Vec::with_capacity(40);
    p.extend_from_slice(&[0u8; 4]); // version/flags
    p.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    p.extend_from_slice(b"vide");
    p.extend_from_slice(&[0u8; 12]); // reserved
    p.extend_from_slice(b"RustCV Video\0");
    wrap_box(b"hdlr", &p).expect("fixed-size hdlr")
}

fn build_vmhd() -> Vec<u8> {
    let mut p = [0u8; 12];
    p[3] = 1; // flags = 1
    wrap_box(b"vmhd", &p).expect("fixed-size vmhd")
}

fn build_dinf() -> Vec<u8> {
    let url_box = wrap_box(b"url ", &[0, 0, 0, 1]).expect("fixed-size url");
    let mut dref_p = Vec::with_capacity(8 + url_box.len());
    dref_p.extend_from_slice(&[0u8; 4]); // version/flags
    dref_p.extend_from_slice(&1u32.to_be_bytes()); // entry_count = 1
    dref_p.extend_from_slice(&url_box);
    let dref = wrap_box(b"dref", &dref_p).expect("fixed-size dref");
    wrap_box(b"dinf", &dref).expect("fixed-size dinf")
}

fn build_stsd(codec: VideoCodec, width: u16, height: u16, extra_data: &[u8]) -> Result<Vec<u8>> {
    let entry_fourcc = match codec {
        VideoCodec::Mjpeg => b"jpeg",
        VideoCodec::H264 => b"avc1",
        VideoCodec::H265 => b"hvc1",
        VideoCodec::RawBgr24 => unreachable!(),
    };
    let mut vse = Vec::with_capacity(78 + extra_data.len() + 8);
    vse.extend_from_slice(&[0u8; 6]); // reserved
    vse.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    vse.extend_from_slice(&[0u8; 16]); // pre_defined + reserved
    vse.extend_from_slice(&width.to_be_bytes());
    vse.extend_from_slice(&height.to_be_bytes());
    vse.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horizresolution = 72 dpi
    vse.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vertresolution = 72 dpi
    vse.extend_from_slice(&0u32.to_be_bytes()); // reserved
    vse.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    vse.extend_from_slice(&[0u8; 32]); // compressorname
    vse.extend_from_slice(&24u16.to_be_bytes()); // depth
    vse.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined = -1
    debug_assert_eq!(vse.len(), 78);

    if !extra_data.is_empty() {
        let cfg_tag = match codec {
            VideoCodec::H264 => Some(b"avcC"),
            VideoCodec::H265 => Some(b"hvcC"),
            _ => None,
        };
        if let Some(tag) = cfg_tag {
            let cfg_box = wrap_box(tag, extra_data)?;
            vse.extend_from_slice(&cfg_box);
        }
    }

    let sample_entry = wrap_box(entry_fourcc, &vse)?;
    let mut stsd_p = Vec::with_capacity(8 + sample_entry.len());
    stsd_p.extend_from_slice(&[0u8; 4]); // version/flags
    stsd_p.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    stsd_p.extend_from_slice(&sample_entry);
    wrap_box(b"stsd", &stsd_p)
}

fn build_stts(samples: &[MuxSample]) -> Vec<u8> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for s in samples {
        if let Some(last) = runs.last_mut() {
            if last.1 == s.duration_us && last.0 < u32::MAX {
                last.0 += 1;
                continue;
            }
        }
        runs.push((1, s.duration_us));
    }
    let mut p = Vec::with_capacity(8 + runs.len() * 8);
    p.extend_from_slice(&[0u8; 4]);
    p.extend_from_slice(&(runs.len() as u32).to_be_bytes());
    for (cnt, delta) in runs {
        p.extend_from_slice(&cnt.to_be_bytes());
        p.extend_from_slice(&delta.to_be_bytes());
    }
    wrap_box(b"stts", &p).expect("stts box")
}

fn build_stsc_one_per_chunk(has_samples: bool) -> Vec<u8> {
    let mut p = Vec::with_capacity(20);
    p.extend_from_slice(&[0u8; 4]);
    if has_samples {
        p.extend_from_slice(&1u32.to_be_bytes()); // entry_count = 1
        p.extend_from_slice(&1u32.to_be_bytes()); // first_chunk = 1
        p.extend_from_slice(&1u32.to_be_bytes()); // samples_per_chunk = 1
        p.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index = 1
    } else {
        p.extend_from_slice(&0u32.to_be_bytes());
    }
    wrap_box(b"stsc", &p).expect("stsc box")
}

fn build_stsz(samples: &[MuxSample]) -> Result<Vec<u8>> {
    let count = u32::try_from(samples.len()).map_err(|_| {
        RustCvError::MemoryLimitExceeded("MP4 sample count exceeds u32::MAX".to_string())
    })?;
    let mut p = Vec::with_capacity(12 + samples.len() * 4);
    p.extend_from_slice(&[0u8; 4]); // version/flags
    p.extend_from_slice(&0u32.to_be_bytes()); // variable sample_size
    p.extend_from_slice(&count.to_be_bytes());
    for s in samples {
        p.extend_from_slice(&s.size.to_be_bytes());
    }
    wrap_box(b"stsz", &p)
}

fn build_co64(samples: &[MuxSample]) -> Result<Vec<u8>> {
    let count = u32::try_from(samples.len()).map_err(|_| {
        RustCvError::MemoryLimitExceeded("MP4 chunk count exceeds u32::MAX".to_string())
    })?;
    let mut p = Vec::with_capacity(8 + samples.len() * 8);
    p.extend_from_slice(&[0u8; 4]);
    p.extend_from_slice(&count.to_be_bytes());
    for s in samples {
        p.extend_from_slice(&s.offset.to_be_bytes());
    }
    wrap_box(b"co64", &p)
}

fn build_stss(samples: &[MuxSample]) -> Option<Vec<u8>> {
    if samples.is_empty() || samples.iter().all(|s| s.is_keyframe) {
        return None;
    }
    let keyframes: Vec<u32> = samples
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.is_keyframe.then_some((i + 1) as u32))
        .collect();
    let mut p = Vec::with_capacity(8 + keyframes.len() * 4);
    p.extend_from_slice(&[0u8; 4]);
    p.extend_from_slice(&(keyframes.len() as u32).to_be_bytes());
    for k in keyframes {
        p.extend_from_slice(&k.to_be_bytes());
    }
    wrap_box(b"stss", &p).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn in_memory_mp4_h264_and_h265_passthrough_seek_and_depth_limit() {
        for (codec, extra) in [
            (VideoCodec::H264, vec![1u8, 0x42, 0xC0, 0x1E]),
            (VideoCodec::H265, vec![1u8, 0x01, 0x60, 0x00, 0x03]),
        ] {
            let mut cursor = Cursor::new(Vec::new());
            let mut muxer =
                Mp4Muxer::new(&mut cursor, codec, 30.0, 320, 240, extra.clone()).unwrap();
            let payloads = [
                vec![0x00, 0x00, 0x00, 0x02, 0x65, 0x11],
                vec![0x00, 0x00, 0x00, 0x02, 0x41, 0x22],
                vec![0x00, 0x00, 0x00, 0x02, 0x65, 0x33],
            ];
            for (i, payload) in payloads.iter().enumerate() {
                let pkt = EncodedPacket {
                    codec,
                    data: payload,
                    pts_us: (i as u64) * 33_333,
                    dts_us: (i as u64) * 33_333,
                    duration_us: 33_333,
                    is_keyframe: i != 1,
                    width: 320,
                    height: 240,
                };
                muxer.write_packet(&pkt).unwrap();
            }
            let _ = muxer.finish().unwrap();
            let bytes = cursor.into_inner();

            let mut demux = Mp4Demuxer::open(Cursor::new(bytes.as_slice())).unwrap();
            assert_eq!(demux.stream_info().codec, codec);
            assert_eq!(demux.stream_info().extra_data, extra);
            assert_eq!(demux.stream_info().frame_count, Some(3));

            let mut buf = Vec::new();
            for (i, exp) in payloads.iter().enumerate() {
                let pkt = demux.read_packet_into(&mut buf).unwrap().unwrap();
                assert_eq!(pkt.data, exp.as_slice());
                assert_eq!(pkt.is_keyframe, i != 1);
            }
            assert!(demux.read_packet_into(&mut buf).unwrap().is_none());

            // Timestamp seek to sample 2
            demux.seek_timestamp_us(66_666).unwrap();
            let pkt2 = demux.read_packet_into(&mut buf).unwrap().unwrap();
            assert_eq!(pkt2.data, payloads[2].as_slice());
            assert!(pkt2.is_keyframe);
        }

        // Malicious deeply nested `moov`/`trak` boxes exceeding MAX_BOX_DEPTH must fail cleanly.
        let mut nested = Vec::new();
        let depth = MAX_BOX_DEPTH + 4;
        for d in 0..depth {
            let rem = ((depth - d) * 8) as u32;
            nested.extend_from_slice(&rem.to_be_bytes());
            nested.extend_from_slice(if d == 0 { b"moov" } else { b"trak" });
        }
        assert!(Mp4Demuxer::open(Cursor::new(nested.as_slice())).is_err());
    }
}
