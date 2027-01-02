//! Morphological filtering, connected-component labeling with stats, exact Euclidean
//! distance transform, and Suzuki-Abe contour hierarchy & geometry demo (hardware-free).
//!
//! Run with default or minimal core features:
//! ```bash
//! cargo run -p rustcv --example morphology_contours_demo
//! cargo run -p rustcv --no-default-features --example morphology_contours_demo
//! ```

use rustcv::imgproc::{
    approx_poly_dp, arc_length, bounding_rect, connected_components_with_stats_into, contour_area,
    convex_hull, distance_transform_into, draw_contours, find_contours_into,
    get_structuring_element, morphology_ex_into, rectangle, Connectivity, ContourApprox,
    DistanceType, MorphOp, MorphShape, RetrievalMode,
};
use rustcv::prelude::*;

fn main() -> Result<()> {
    println!("=== RustCV: Morphology, Connected Components, Distance Transform & Contours ===");

    // 1. Build a synthetic 64x96 binary scene containing:
    //    - A hollow rectangular frame (outer ring + hole + inner island)
    //    - A solid square with single-pixel salt noise outside
    let mut mask = Mat::try_new(64, 96, 1)?;
    rectangle(&mut mask, Rect::new(8, 8, 34, 34), Scalar::all(255), -1);
    rectangle(&mut mask, Rect::new(14, 14, 22, 22), Scalar::all(0), -1);
    rectangle(&mut mask, Rect::new(20, 20, 10, 10), Scalar::all(255), -1);
    rectangle(&mut mask, Rect::new(56, 16, 24, 24), Scalar::all(255), -1);
    // Single-pixel salt noise speckles
    mask.row_bytes_mut(4)[4] = 255;
    mask.row_bytes_mut(58)[88] = 255;

    // 2. Morphological opening removes the single-pixel salt noise while preserving the shapes.
    let kernel = get_structuring_element(MorphShape::Rect, 3, 3)?;
    let mut cleaned = Mat::empty();
    let mut gradient = Mat::empty();
    let mut scratch = ScratchBuf::new();
    morphology_ex_into(&mask, &mut cleaned, MorphOp::Open, &kernel, 1, &mut scratch)?;
    morphology_ex_into(
        &cleaned,
        &mut gradient,
        MorphOp::Gradient,
        &kernel,
        1,
        &mut scratch,
    )?;
    assert_eq!(cleaned.row_bytes(4)[4], 0);
    assert_eq!(cleaned.row_bytes(58)[88], 0);
    println!(
        "[1/4 Morphology]   Opened {}x{} mask (salt noise removed) & computed gradient",
        cleaned.cols, cleaned.rows
    );

    // 3. Connected Components with Stats (8-connected): expects background + 3 foreground blobs
    //    (outer ring, inner island, right square).
    let mut labels = Vec::new();
    let mut stats = Vec::new();
    let num_labels = connected_components_with_stats_into(
        &cleaned,
        Connectivity::Eight,
        &mut labels,
        &mut stats,
        &mut scratch,
    )?;
    assert_eq!(num_labels, 4);
    println!(
        "[2/4 Components]   num_labels={num_labels} (bg + {} foreground components)",
        num_labels - 1
    );
    for (lbl, st) in stats.iter().enumerate().skip(1) {
        println!(
            "                   label {lbl}: bbox=({}, {}, {}x{}) area={} centroid=({:.1}, {:.1})",
            st.left, st.top, st.width, st.height, st.area, st.centroid_x, st.centroid_y
        );
    }

    // 4. Exact O(W*H) Euclidean distance transform (Felzenszwalb-Huttenlocher L2).
    let mut dist = Mat::empty();
    distance_transform_into(&cleaned, &mut dist, DistanceType::L2, &mut scratch)?;
    let center_dist = dist.at_f32(28, 68).unwrap_or(0.0);
    assert!(center_dist >= 11.0);
    println!(
        "[3/4 Distance L2]  distance at center of 24x24 square (68, 28) = {center_dist:.2} px"
    );

    // 5. Suzuki-Abe nested contour tree + polygon approximation + convex hull + draw_contours.
    let mut contours = Vec::new();
    let mut hierarchy = Vec::new();
    find_contours_into(
        &cleaned,
        RetrievalMode::Tree,
        ContourApprox::Simple,
        &mut contours,
        &mut hierarchy,
        &mut scratch,
    )?;
    assert_eq!(contours.len(), 4);
    println!(
        "[4/4 Contours]     extracted {} nested contours (Tree hierarchy):",
        contours.len()
    );
    let mut canvas = Mat::try_new(64, 96, 3)?;
    for (i, (c, h)) in contours.iter().zip(&hierarchy).enumerate() {
        let approx = approx_poly_dp(c, 1.0, true);
        let hull = convex_hull(c);
        let bbox = bounding_rect(c).unwrap();
        println!(
            "                   contour {i}: pts={} approx={} hull={} area={:.1} perim={:.1} bbox=({},{},{}x{}) parent={}",
            c.len(),
            approx.len(),
            hull.len(),
            contour_area(c),
            arc_length(c, true),
            bbox.x,
            bbox.y,
            bbox.width,
            bbox.height,
            h.parent
        );
    }
    draw_contours(&mut canvas, &contours, None, Scalar::new(0, 255, 0), 1)?;
    assert!(canvas.data.contains(&255));
    println!("All morphology, CCL, distance transform, and contour checks passed!");
    Ok(())
}
