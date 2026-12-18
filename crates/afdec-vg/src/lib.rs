//! Layer 3: `DefineShape1..4` & `DefineMorphShape1..2` planar half-edge topology bidirectional
//! codec, `Afdec-VG` declarative vector/UI/button/text DSL, adaptive `<= 0.5 twip` cubic/arc
//! subdivision, and lossless `data-afdec-*` SVG bridge (`docs/spec/04`).
//!
//! Design axioms: `#![forbid(unsafe_code)]`, zero rasterization, zero I/O, 100% `Send + Sync`.

#![forbid(unsafe_code)]

pub mod approx;
pub mod emit;
pub mod error;
pub mod extract;
pub mod spec;
pub mod svg;
pub mod swf_shape;

pub use approx::{
    approx_arc_to_quads, approx_cubic_to_quads, parse_svg_path_to_quads,
    primitive_to_quad_contours, quantize_contour_to_twips, PointF64, QuadContourF64, QuadEdgeI32,
    QuadSegmentF64, DEFAULT_TOLERANCE_TWIPS,
};
pub use emit::{
    compile_button_spec, emit_edit_text_spec, emit_morph_shape_spec, emit_shape_spec,
    vg_fill_to_swf, vg_stroke_to_swf, CompiledButton, ShapeEmitOptions, ShapeEmitResult,
};
pub use error::VgError;
pub use extract::{
    build_outer_hole_tree, compute_vg_shape_bounds_px, extract_button1_spec, extract_button2_spec,
    extract_closed_rings_from_half_edges, extract_edit_text_spec, extract_glyph_contours,
    extract_layers_from_swf_shape, extract_morph_shape_spec, extract_shape_spec,
    ring_winding_number, swf_fill_to_vg, swf_line_to_vg, ContourWithHoles, ExtractedRing,
};
pub use spec::{
    flatten_vg_layers, multiply_fill_opacity, transform_vg_fill_matrix, CoordUnit, GradientStop,
    LineCap, LineJoin, SpreadMode, TextAlign, VgBlendMode, VgButtonChild, VgButtonSpec,
    VgEditTextSpec, VgFill, VgFilter, VgFontRef, VgLayer, VgMorphShapeSpec, VgPrimitive,
    VgShapeSpec, VgStroke, VisualAssetSpec,
};
pub use svg::{shape_to_svg, svg_to_shape};
pub use swf_shape::{
    collect_morph_bitmap_refs, collect_shape_bitmap_refs, decode_morph_shape_data,
    decode_plain_shape, decode_shape_with_style, encode_morph_shape_data, encode_plain_shape,
    encode_shape_with_style, interpolate_morph_shape, MorphFillStyle, MorphGradientStop,
    MorphLineStyle, ShapeRecord, StyleChangeRecord, SwfFillStyle, SwfGradientStop,
    SwfInterpolationMode, SwfLineCap, SwfLineJoin, SwfLineStyle, SwfMorphShapeData, SwfShape,
    SwfShapeWithStyle, SwfSpreadMode,
};
