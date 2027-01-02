//! Pure-Rust image processing primitives: color space conversions, geometric transforms,
//! resizing, image pyramids, histograms, affine/perspective warping, lookup-table remapping,
//! spatial filtering, edge detection, thresholding, CLAHE, false-color colormaps, and 2D
//! raster drawing.
//!
//! All operators share three core design principles:
//! - **OpenCV-familiar conventions**: BGR channel ordering for 3-channel color images,
//!   top-left raster coordinates `(0, 0)` with `+x` rightward and `+y` downward, and
//!   negative `thickness` indicating filled primitives.
//! - **Arbitrary row-stride compatibility**: source [`crate::core::mat::Mat`] buffers with
//!   padded row steps (`step > cols * pixel_bytes`) are read row-by-row without assuming
//!   contiguous storage.
//! - **Zero-allocation steady-state pipelines**: allocating helpers pair with in-place
//!   destination reuse variants (`*_into`, plus `&mut ScratchBuf` where intermediate planes
//!   are required) backed by [`crate::core::mat::Mat::ensure_size`].

pub mod binary;
pub mod blob;
pub mod calib;
pub mod color;
pub mod contours;
pub mod drawing;
pub mod filter;
pub mod hist;
pub mod match_template;
pub mod morphology;
pub mod pyramid;
pub mod resize;
pub mod transform;
pub mod warp;

pub use binary::{
    connected_components, connected_components_with_stats, connected_components_with_stats_into,
    distance_transform, distance_transform_into, ComponentStats, ConnectedComponents, Connectivity,
    DistanceType,
};
pub use blob::{blob_from_image, blob_from_image_into, BlobConfig, BlobResizeMode};
pub use calib::{
    find_homography, init_undistort_rectify_map, init_undistort_rectify_map_into, undistort,
    undistort_into, CameraIntrinsics, DistortionCoeffs, HomographyConfig, HomographyResult,
};
pub use color::{cvt_color, cvt_color_into, ColorConversionCode};
pub use contours::{
    approx_poly_dp, arc_length, bounding_rect, contour_area, contour_area_signed, convex_hull,
    draw_contours, find_contours, find_contours_into, ContourApprox, ContourHierarchy,
    ContoursResult, RetrievalMode,
};
pub use drawing::{circle, line, polylines, put_text, rectangle, Point, Rect, Scalar};
#[cfg(feature = "ttf-font")]
pub use drawing::{put_text_with_font, Font};
pub use filter::{
    apply_color_map, apply_color_map_into, box_blur, box_blur_into, canny, canny_into, clahe,
    clahe_into, gaussian_blur, gaussian_blur_into, sharpen, sharpen_into, sobel, sobel_into,
    threshold, threshold_into, BlurKernel, ColorMap, ThresholdType,
};
pub use hist::{
    calc_hist, calc_hist_channel_into, calc_hist_into, calc_hist_view, calc_hist_view_channel_into,
    calc_hist_view_into, equalize_hist, equalize_hist_into,
};
pub use match_template::{
    match_template, match_template_into, min_max_loc, MinMaxLoc, TemplateMatchMethod,
};
pub use morphology::{
    dilate, dilate_into, erode, erode_into, get_structuring_element, morphology_ex,
    morphology_ex_into, MorphOp, MorphShape,
};
pub use pyramid::{pyr_down, pyr_down_into, pyr_up, pyr_up_into};
pub use resize::{letterbox, letterbox_into, resize, resize_into, Interpolation, LetterboxInfo};
pub use transform::{flip, flip_into, rotate, rotate_into, FlipCode, RotateCode};
pub use warp::{
    get_rotation_matrix_2d, remap, remap_into, warp_affine, warp_affine_into, warp_perspective,
    warp_perspective_into, BorderMode,
};
