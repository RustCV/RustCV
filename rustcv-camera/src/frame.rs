//! Zero-copy borrowed [`Frame`] and heap-owned [`OwnedFrame`] types carrying dual timestamps,
//! clock domain, colorimetry, and optional physical capture metadata.

use std::marker::PhantomData;

use crate::config::FrameDecodeLimits;
use crate::error::Result;
use crate::hal::{monotonic_now_us, ClockDomain, ColorRange, ColorSpace, FrameMetadata, RawFrame};
use crate::mat::Mat;
use crate::pixel_format::PixelFormat;

/// A zero-copy frame borrowing data directly from a [`crate::hal::CameraBackend`] buffer.
///
/// The lifetime `'a` is tied to the [`crate::Camera`] that produced it. While a `Frame`
/// exists, the camera cannot produce the next frame (enforced at compile time by `&mut self`).
pub struct Frame<'a> {
    /// Raw pixel data (`bytesused` valid bytes).
    data: &'a [u8],
    /// Image width in pixels.
    width: u32,
    /// Image height in pixels.
    height: u32,
    /// Row stride in bytes (`0` means tightly packed).
    stride: usize,
    /// Pixel format of the raw data.
    pixel_format: PixelFormat,
    /// Driver-assigned frame sequence number (gaps indicate dropped frames).
    sequence: u64,
    /// Sensor / driver capture timestamp in microseconds.
    sensor_timestamp_us: u64,
    /// Host monotonic arrival timestamp in microseconds when frame reached userspace.
    host_arrival_timestamp_us: u64,
    /// Clock domain semantics for `sensor_timestamp_us`.
    clock_domain: ClockDomain,
    /// Color space reported by the capture driver.
    color_space: ColorSpace,
    /// Quantization range reported by the capture driver.
    color_range: ColorRange,
    /// Optional physical capture metadata (exposure, gain, rolling shutter readout).
    metadata: Option<FrameMetadata>,
    /// Marker tying the lifetime to the backend buffer.
    _marker: PhantomData<&'a ()>,
}

impl std::fmt::Debug for Frame<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .field("pixel_format", &self.pixel_format)
            .field("sequence", &self.sequence)
            .field("sensor_timestamp_us", &self.sensor_timestamp_us)
            .field("host_arrival_timestamp_us", &self.host_arrival_timestamp_us)
            .field("clock_domain", &self.clock_domain)
            .field("color_space", &self.color_space)
            .field("color_range", &self.color_range)
            .field("data_len", &self.data.len())
            .finish()
    }
}

impl<'a> Frame<'a> {
    /// Create a [`Frame`] from a borrowed byte slice with default clock/colorimetry metadata.
    pub fn from_slice(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride: usize,
        pixel_format: PixelFormat,
        sequence: u64,
        timestamp_us: u64,
    ) -> Self {
        Self {
            data,
            width,
            height,
            stride,
            pixel_format,
            sequence,
            sensor_timestamp_us: timestamp_us,
            host_arrival_timestamp_us: monotonic_now_us(),
            clock_domain: ClockDomain::Monotonic,
            color_space: ColorSpace::Unknown,
            color_range: ColorRange::Unknown,
            metadata: None,
            _marker: PhantomData,
        }
    }

    /// Construct a [`Frame`] directly from a HAL [`RawFrame`].
    pub fn from_raw(raw: RawFrame<'a>) -> Self {
        Self {
            data: raw.data,
            width: raw.width,
            height: raw.height,
            stride: raw.stride,
            pixel_format: raw.pixel_format,
            sequence: raw.sequence,
            sensor_timestamp_us: raw.sensor_timestamp_us,
            host_arrival_timestamp_us: raw.host_arrival_timestamp_us,
            clock_domain: raw.clock_domain,
            color_space: raw.color_space,
            color_range: raw.color_range,
            metadata: raw.metadata,
            _marker: PhantomData,
        }
    }

    /// Return a copy of this frame with updated colorimetry metadata (builder helper).
    pub fn with_colorimetry(mut self, color_space: ColorSpace, color_range: ColorRange) -> Self {
        self.color_space = color_space;
        self.color_range = color_range;
        self
    }

    /// Return a copy of this frame with updated physical capture metadata.
    pub fn with_metadata(mut self, metadata: Option<FrameMetadata>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Access the raw pixel data (zero-copy).
    pub fn data(&self) -> &[u8] {
        self.data
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Row stride in bytes (`0` means tightly packed).
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Pixel format of the raw data.
    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    /// Driver-assigned frame sequence number.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Sensor / kernel capture timestamp in microseconds.
    ///
    /// Equivalent to [`Self::sensor_timestamp_us`]; retained for backward compatibility.
    pub fn timestamp_us(&self) -> u64 {
        self.sensor_timestamp_us
    }

    /// Sensor / driver capture timestamp in microseconds.
    pub fn sensor_timestamp_us(&self) -> u64 {
        self.sensor_timestamp_us
    }

    /// Host monotonic arrival timestamp in microseconds (measured upon delivery to userspace).
    pub fn host_arrival_timestamp_us(&self) -> u64 {
        self.host_arrival_timestamp_us
    }

    /// Clock domain semantics of [`Self::sensor_timestamp_us`].
    pub fn clock_domain(&self) -> ClockDomain {
        self.clock_domain
    }

    /// Color space metadata reported by the capture driver.
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// Quantization range metadata reported by the capture driver.
    pub fn color_range(&self) -> ColorRange {
        self.color_range
    }

    /// Optional per-frame physical capture metadata (exposure, gain, rolling shutter readout).
    pub fn metadata(&self) -> Option<FrameMetadata> {
        self.metadata
    }

    /// Copy the raw data into an [`OwnedFrame`] that can outlive the camera borrow.
    pub fn to_owned(&self) -> OwnedFrame {
        OwnedFrame {
            data: self.data.to_vec(),
            width: self.width,
            height: self.height,
            stride: self.stride,
            pixel_format: self.pixel_format,
            sequence: self.sequence,
            sensor_timestamp_us: self.sensor_timestamp_us,
            host_arrival_timestamp_us: self.host_arrival_timestamp_us,
            clock_domain: self.clock_domain,
            color_space: self.color_space,
            color_range: self.color_range,
            metadata: self.metadata,
        }
    }

    /// Decode this frame into an existing reusable BGR [`Mat`] using default limits.
    pub fn decode_into(&self, mat: &mut Mat) -> Result<()> {
        crate::decode::decode_frame(self, mat, None)
    }

    /// Decode this frame into an existing reusable BGR [`Mat`] while enforcing explicit
    /// [`FrameDecodeLimits`].
    pub fn decode_into_with_limits(&self, mat: &mut Mat, limits: FrameDecodeLimits) -> Result<()> {
        crate::decode::decode_frame_with_limits(self, mat, limits, None)
    }

    /// Decode this frame into a newly allocated BGR [`Mat`].
    pub fn decode_bgr(&self) -> Result<Mat> {
        let mut mat = Mat::new();
        crate::decode::decode_frame(self, &mut mat, None)?;
        Ok(mat)
    }
}

/// An owned frame with heap-allocated pixel storage that can be freely sent across threads.
#[derive(Debug, Clone)]
pub struct OwnedFrame {
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
    pixel_format: PixelFormat,
    sequence: u64,
    sensor_timestamp_us: u64,
    host_arrival_timestamp_us: u64,
    clock_domain: ClockDomain,
    color_space: ColorSpace,
    color_range: ColorRange,
    metadata: Option<FrameMetadata>,
}

impl OwnedFrame {
    /// Raw pixel payload bytes.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Row stride in bytes (`0` means tightly packed).
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Pixel format of the raw data.
    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    /// Driver-assigned frame sequence number.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Sensor / kernel capture timestamp in microseconds.
    pub fn timestamp_us(&self) -> u64 {
        self.sensor_timestamp_us
    }

    /// Sensor / driver capture timestamp in microseconds.
    pub fn sensor_timestamp_us(&self) -> u64 {
        self.sensor_timestamp_us
    }

    /// Host monotonic arrival timestamp in microseconds.
    pub fn host_arrival_timestamp_us(&self) -> u64 {
        self.host_arrival_timestamp_us
    }

    /// Clock domain semantics of [`Self::sensor_timestamp_us`].
    pub fn clock_domain(&self) -> ClockDomain {
        self.clock_domain
    }

    /// Color space metadata reported by the capture driver.
    pub fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    /// Quantization range metadata reported by the capture driver.
    pub fn color_range(&self) -> ColorRange {
        self.color_range
    }

    /// Optional per-frame physical capture metadata.
    pub fn metadata(&self) -> Option<FrameMetadata> {
        self.metadata
    }

    /// Borrow this owned frame as a zero-copy [`Frame`].
    pub fn as_frame(&self) -> Frame<'_> {
        Frame {
            data: &self.data,
            width: self.width,
            height: self.height,
            stride: self.stride,
            pixel_format: self.pixel_format,
            sequence: self.sequence,
            sensor_timestamp_us: self.sensor_timestamp_us,
            host_arrival_timestamp_us: self.host_arrival_timestamp_us,
            clock_domain: self.clock_domain,
            color_space: self.color_space,
            color_range: self.color_range,
            metadata: self.metadata,
            _marker: PhantomData,
        }
    }
}
