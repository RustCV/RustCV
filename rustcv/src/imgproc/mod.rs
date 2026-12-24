//! Image processing primitives: color conversions, geometric transforms, and 2D drawing.

pub mod color;
pub mod drawing;
pub mod transform;

pub use color::{cvt_color, cvt_color_into, ColorConversionCode};
pub use drawing::{circle, line, polylines, put_text, rectangle, Point, Rect, Scalar};
#[cfg(feature = "ttf-font")]
pub use drawing::{put_text_with_font, Font};
pub use transform::{flip, flip_into, rotate, rotate_into, FlipCode, RotateCode};
