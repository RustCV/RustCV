//! Basic geometric and color primitives shared across `core` and `imgproc`.
//!
//! Coordinates follow standard raster-image conventions: the origin `(0, 0)` is the
//! top-left pixel, `+x` increases rightward (columns), and `+y` increases downward (rows).

/// 2D integer pixel coordinate `(x, y)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Point {
    /// Horizontal coordinate (column index, increasing rightward).
    pub x: i32,
    /// Vertical coordinate (row index, increasing downward).
    pub y: i32,
}

impl Point {
    /// Construct a new 2D pixel coordinate `(x, y)`.
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// 2D axis-aligned integer rectangle defined by top-left origin `(x, y)` and extents `(width, height)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    /// Leftmost column coordinate (inclusive).
    pub x: i32,
    /// Topmost row coordinate (inclusive).
    pub y: i32,
    /// Horizontal extent in pixels.
    pub width: i32,
    /// Vertical extent in pixels.
    pub height: i32,
}

impl Rect {
    /// Construct a new rectangle at `(x, y)` with size `width × height`.
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Up to 3-channel 8-bit color value following OpenCV's BGR channel ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Scalar {
    /// Channel 0: Blue (or grayscale intensity for 1-channel matrices).
    pub v0: u8,
    /// Channel 1: Green.
    pub v1: u8,
    /// Channel 2: Red.
    pub v2: u8,
}

impl Scalar {
    /// Construct a BGR color scalar `(blue, green, red)`.
    pub const fn new(b: u8, g: u8, r: u8) -> Self {
        Self {
            v0: b,
            v1: g,
            v2: r,
        }
    }

    /// Construct a monochrome scalar with all three channels set to `v`.
    pub const fn all(v: u8) -> Self {
        Self {
            v0: v,
            v1: v,
            v2: v,
        }
    }
}
