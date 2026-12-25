/// Zero-copy frame types.
///
/// [`Frame`] borrows directly from the kernel's mmap buffer — no copies.
/// Rust's lifetime system guarantees at compile time that the frame data
/// cannot outlive the camera's buffer pool.
///
/// Compare with other approaches:
/// - C/C++ (OpenCV): reference counting at runtime (overhead + possible leaks)
/// - nokhwa: clones buffer data into Vec (copy overhead)
/// - rustcv-camera: compile-time lifetime check (zero overhead)
use std::marker::PhantomData;

use crate::error::Result;
use crate::mat::Mat;
use crate::pixel_format::PixelFormat;

/// A zero-copy frame borrowing data from the camera's mmap buffer.
///
/// The lifetime `'a` is tied to the [`Camera`](crate::Camera) that produced it.
/// While a `Frame` exists, the camera cannot produce the next frame
/// (enforced by `&mut self` borrow on `next_frame()`).
///
/// # Examples
///
/// ```ignore
/// let mut cam = Camera::open(0)?;
///
/// // OK: frame is dropped before next call
/// let frame = cam.next_frame()?;
/// let data = frame.data();
/// drop(frame);
/// let frame2 = cam.next_frame()?;
///
/// // COMPILE ERROR: cannot borrow cam mutably twice
/// // let frame = cam.next_frame()?;
/// // let frame2 = cam.next_frame()?; // error!
/// ```
pub struct Frame<'a> {
    /// Raw pixel data from the mmap buffer. Only contains `bytesused` bytes.
    data: &'a [u8],

    /// Image width in pixels.
    width: u32,

    /// Image height in pixels.
    height: u32,

    /// Row stride in bytes (`0` means tightly packed).
    stride: usize,

    /// Pixel format of the raw data (e.g., MJPEG, YUYV).
    pixel_format: PixelFormat,

    /// Driver-assigned frame sequence number.
    ///
    /// Gaps in sequence numbers indicate dropped frames.
    sequence: u64,

    /// Kernel capture timestamp in microseconds.
    timestamp_us: u64,

    /// Marker to tie the lifetime to the camera/backend.
    _marker: PhantomData<&'a ()>,
}

impl<'a> Frame<'a> {
    /// Create a new Frame from a borrowed byte slice.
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
            timestamp_us,
            _marker: PhantomData,
        }
    }

    /// Create a new Frame (crate-internal constructor).
    pub(crate) fn new(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride: usize,
        pixel_format: PixelFormat,
        sequence: u64,
        timestamp_us: u64,
    ) -> Self {
        Self::from_slice(
            data,
            width,
            height,
            stride,
            pixel_format,
            sequence,
            timestamp_us,
        )
    }

    /// Access the raw pixel data (zero-copy).
    ///
    /// The format of this data depends on [`pixel_format()`](Self::pixel_format):
    /// - `Mjpeg`: JPEG-compressed bytes (needs decoding)
    /// - `Yuyv`: YUYV 4:2:2 packed bytes (needs conversion)
    /// - `Bgr24`: Ready-to-use BGR pixels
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

    /// Kernel capture timestamp in microseconds.
    pub fn timestamp_us(&self) -> u64 {
        self.timestamp_us
    }

    /// Copy the raw data into an [`OwnedFrame`] that can outlive the camera borrow.
    ///
    /// Use this when you need to:
    /// - Send frame data to another thread
    /// - Keep frame data after calling `next_frame()` again
    /// - Store frames in a collection
    pub fn to_owned(&self) -> OwnedFrame {
        OwnedFrame {
            data: self.data.to_vec(),
            width: self.width,
            height: self.height,
            stride: self.stride,
            pixel_format: self.pixel_format,
            sequence: self.sequence,
            timestamp_us: self.timestamp_us,
        }
    }

    /// Decode this frame into an existing reusable BGR [`Mat`].
    pub fn decode_into(&self, mat: &mut Mat) -> Result<()> {
        crate::decode::decode_frame(self, mat, None)
    }

    /// Decode this frame into a BGR [`Mat`].
    ///
    /// This is a convenience method that allocates a new Mat.
    /// For zero-allocation decoding, use [`crate::Camera::read_decoded()`]
    /// or [`crate::VideoCapture::read()`] which reuse an existing Mat.
    pub fn decode_bgr(&self) -> Result<Mat> {
        let mut mat = Mat::new();
        crate::decode::decode_frame(self, &mut mat, None)?;
        Ok(mat)
    }
}

/// An owned frame with heap-allocated data.
///
/// Unlike [`Frame`], this has no lifetime constraints — it can be freely
/// stored, sent across threads, or kept indefinitely.
///
/// Created via [`Frame::to_owned()`].
#[derive(Debug, Clone)]
pub struct OwnedFrame {
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: usize,
    pixel_format: PixelFormat,
    sequence: u64,
    timestamp_us: u64,
}

impl OwnedFrame {
    pub fn data(&self) -> &[u8] {
        &self.data
    }
    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
    pub fn timestamp_us(&self) -> u64 {
        self.timestamp_us
    }

    /// Borrow this owned frame as a zero-copy [`Frame`].
    pub fn as_frame(&self) -> Frame<'_> {
        Frame::from_slice(
            &self.data,
            self.width,
            self.height,
            self.stride,
            self.pixel_format,
            self.sequence,
            self.timestamp_us,
        )
    }
}
