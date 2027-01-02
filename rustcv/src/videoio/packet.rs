//! Encoded video packet types, codec identifiers, stream metadata, and container decode limits.

/// Video codec carried inside a container stream or [`EncodedPacket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    /// Motion JPEG (`MJPG` in AVI; `jpeg` / `mjpa` / `mp4v` in MP4).
    Mjpeg,
    /// Uncompressed 24-bit BGR (`DIB ` / `BI_RGB` 24bpp in AVI, or lossless image sequences).
    RawBgr24,
    /// H.264 / AVC elementary bitstream (`avc1` / `avc3` + `avcC` in MP4; zero-reencode
    /// packet passthrough).
    H264,
    /// H.265 / HEVC elementary bitstream (`hvc1` / `hev1` + `hvcC` in MP4; zero-reencode
    /// packet passthrough).
    H265,
}

/// Borrowed compressed or uncompressed video packet read from or written to a container.
///
/// Returned by [`crate::videoio::VideoCapture::read_packet_into`] borrowing the caller's reusable
/// `Vec<u8>` buffer for zero steady-state heap allocations, and accepted by
/// [`crate::videoio::VideoWriter::write_packet`] for zero-reencode passthrough muxing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodedPacket<'a> {
    /// Codec of the payload bytes.
    pub codec: VideoCodec,
    /// Raw encoded (or uncompressed DIB) packet bytes.
    pub data: &'a [u8],
    /// Presentation timestamp in microseconds (`µs`).
    pub pts_us: u64,
    /// Decoding timestamp in microseconds (`µs`).
    pub dts_us: u64,
    /// Nominal packet duration in microseconds (`µs`).
    pub duration_us: u64,
    /// `true` if this packet is an independent random-access keyframe (sync sample / IDR).
    pub is_keyframe: bool,
    /// Coded frame width in pixels.
    pub width: u32,
    /// Coded frame height in pixels.
    pub height: u32,
}

impl EncodedPacket<'_> {
    /// Clone the borrowed payload into an [`OwnedEncodedPacket`].
    pub fn to_owned(&self) -> OwnedEncodedPacket {
        OwnedEncodedPacket {
            codec: self.codec,
            data: self.data.to_vec(),
            pts_us: self.pts_us,
            dts_us: self.dts_us,
            duration_us: self.duration_us,
            is_keyframe: self.is_keyframe,
            width: self.width,
            height: self.height,
        }
    }
}

/// Heap-owned counterpart of [`EncodedPacket`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedEncodedPacket {
    /// Codec of the payload bytes.
    pub codec: VideoCodec,
    /// Owned raw packet bytes.
    pub data: Vec<u8>,
    /// Presentation timestamp in microseconds (`µs`).
    pub pts_us: u64,
    /// Decoding timestamp in microseconds (`µs`).
    pub dts_us: u64,
    /// Nominal packet duration in microseconds (`µs`).
    pub duration_us: u64,
    /// `true` if this packet is an independent random-access keyframe (sync sample / IDR).
    pub is_keyframe: bool,
    /// Coded frame width in pixels.
    pub width: u32,
    /// Coded frame height in pixels.
    pub height: u32,
}

impl OwnedEncodedPacket {
    /// Borrow this owned packet as a zero-copy [`EncodedPacket`].
    pub fn as_packet(&self) -> EncodedPacket<'_> {
        EncodedPacket {
            codec: self.codec,
            data: &self.data,
            pts_us: self.pts_us,
            dts_us: self.dts_us,
            duration_us: self.duration_us,
            is_keyframe: self.is_keyframe,
            width: self.width,
            height: self.height,
        }
    }
}

/// Stream-level metadata exposed by [`crate::videoio::VideoCapture::stream_info`].
#[derive(Debug, Clone, PartialEq)]
pub struct VideoStreamInfo {
    /// Coded frame width in pixels.
    pub width: u32,
    /// Coded frame height in pixels.
    pub height: u32,
    /// Nominal frame rate in frames per second.
    pub fps: f64,
    /// Total number of frames/samples in the stream, if known.
    pub frame_count: Option<u64>,
    /// Total stream duration in microseconds, if known.
    pub duration_us: Option<u64>,
    /// Primary video stream codec.
    pub codec: VideoCodec,
    /// Codec-specific decoder configuration record (e.g., ISO BMFF `avcC` for H.264 or `hvcC`
    /// for H.265), or empty when not applicable.
    pub extra_data: Vec<u8>,
}

/// Resource ceilings enforced while parsing untrusted video containers to prevent OOM bombs,
/// deeply nested box recursion, and absurd index allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoDecodeLimits {
    /// Maximum permitted frame width in pixels (default: `8_192`).
    pub max_width: u32,
    /// Maximum permitted frame height in pixels (default: `8_192`).
    pub max_height: u32,
    /// Maximum permitted single encoded packet size in bytes (default: `64 MiB`).
    pub max_packet_bytes: usize,
    /// Maximum permitted number of indexed frames/samples in a container (default: `1_000_000`).
    pub max_frames: usize,
}

impl Default for VideoDecodeLimits {
    fn default() -> Self {
        Self {
            max_width: 8_192,
            max_height: 8_192,
            max_packet_bytes: 64 * 1024 * 1024,
            max_frames: 1_000_000,
        }
    }
}
