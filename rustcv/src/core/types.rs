//! Basic geometric and color primitives shared across `core` and `imgproc`.

/// 2D integer pixel coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// 2D integer rectangle (origin `(x, y)` and extents `(width, height)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Up to 3-channel color scalar (OpenCV convention: `v0 = B`, `v1 = G`, `v2 = R`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Scalar {
    pub v0: u8, // Blue (or Gray for 1-channel)
    pub v1: u8, // Green
    pub v2: u8, // Red
}

impl Scalar {
    pub const fn new(b: u8, g: u8, r: u8) -> Self {
        Self {
            v0: b,
            v1: g,
            v2: r,
        }
    }

    pub const fn all(v: u8) -> Self {
        Self {
            v0: v,
            v1: v,
            v2: v,
        }
    }
}
