//! Pure-Rust image processing primitives: color space conversions, geometric transforms,
//! and 2D raster drawing.
//!
//! All operators share three core design principles:
//! - **OpenCV-familiar conventions**: BGR channel ordering for 3-channel color images,
//!   top-left raster coordinates `(0, 0)` with `+x` rightward and `+y` downward, and
//!   negative `thickness` indicating filled primitives.
//! - **Arbitrary row-stride compatibility**: source [`crate::core::mat::Mat`] buffers with
//!   padded row steps (`step > cols * pixel_bytes`) are read row-by-row without assuming
//!   contiguous storage.
//! - **Zero-allocation steady-state pipelines**: allocating helpers ([`cvt_color`], [`flip`],
//!   [`rotate`]) pair with in-place destination reuse variants ([`cvt_color_into`],
//!   [`flip_into`], [`rotate_into`]) backed by [`crate::core::mat::Mat::ensure_size`].

pub mod color;
pub mod drawing;
pub mod transform;

pub use color::{cvt_color, cvt_color_into, ColorConversionCode};
pub use drawing::{circle, line, polylines, put_text, rectangle, Point, Rect, Scalar};
#[cfg(feature = "ttf-font")]
pub use drawing::{put_text_with_font, Font};
pub use transform::{flip, flip_into, rotate, rotate_into, FlipCode, RotateCode};
