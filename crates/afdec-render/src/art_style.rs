//! Deterministic art-style profiler (`measure_movie_art_style`) summarizing a SWF movie's vector
//! geometry, stroke widths, fill types, bitmap share, quantized palettes, and embedded fonts
//! without invoking an LLM or full-stage rasterization.

use crate::bitmap::decode_movie_bitmap;
use afdec_core::{CharacterId, Rgba};
use afdec_graph::{MovieSnapshot, WorkspaceGraph};
use afdec_swf::{TagPayload, TypedTag};
use afdec_vg::{
    decode_shape_with_style, ShapeRecord, SwfFillStyle, SwfLineStyle,
};
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

#[derive(Debug, Default)]
struct ShapeSample {
    edges: usize,
    curved: usize,
    w_px: i32,
    h_px: i32,
    solid: bool,
    gradient: bool,
    bitmap: bool,
    outlined: bool,
}

/// Measures the visual art style of the primary movie (or named `movie_alias`) in `ws`.
/// Returns an empty string when the movie contains too little vector/bitmap art to characterize.
pub fn measure_workspace_art_style(ws: &WorkspaceGraph, movie_alias: Option<&str>) -> String {
    let movie = match movie_alias {
        Some(alias) => ws.movie_by_alias(alias).ok().map(|m| m.as_ref()),
        None => ws
            .movie_order
            .first()
            .and_then(|id| ws.movies.get(id))
            .map(|m| m.as_ref()),
    };
    match movie {
        Some(m) => measure_movie_art_style(m),
        None => String::new(),
    }
}

/// Measures how `movie`'s art is constructed from its shape, bitmap, and font tags.
pub fn measure_movie_art_style(movie: &MovieSnapshot) -> String {
    let frame_rect = movie.container.header.frame_size;
    let stage_w = ((frame_rect.x_max.0 - frame_rect.x_min.0) / 20).max(1);
    let stage_h = ((frame_rect.y_max.0 - frame_rect.y_min.0) / 20).max(1);
    let raw = movie.container.raw.as_slice();

    let mut shapes: Vec<ShapeSample> = Vec::new();
    let mut vec_colors: FxHashMap<u32, f64> = FxHashMap::default();
    let mut line_widths: Vec<f64> = Vec::new();
    let mut dark_lines: usize = 0;
    let mut total_lines: usize = 0;
    let mut radial_grads: usize = 0;
    let mut linear_grads: usize = 0;

    let mut bitmap_ids: Vec<(CharacterId, Option<(u32, u32)>)> = Vec::new();

    for slot in &movie.container.tags {
        let TagPayload::Parsed(ref typed) = slot.payload else {
            continue;
        };
        match &**typed {
            TypedTag::DefineShape(st) => {
                let bytes = st.shape_with_style.as_slice(raw);
                let Ok(sw) = decode_shape_with_style(bytes, st.version) else {
                    continue;
                };
                let mut s = ShapeSample {
                    w_px: ((st.shape_bounds.x_max.0 - st.shape_bounds.x_min.0) / 20).max(0),
                    h_px: ((st.shape_bounds.y_max.0 - st.shape_bounds.y_min.0) / 20).max(0),
                    ..ShapeSample::default()
                };

                let mut fill_groups: Vec<&[SwfFillStyle]> = vec![sw.fill_styles.as_slice()];
                let mut stroke_groups: Vec<&[SwfLineStyle]> = vec![sw.line_styles.as_slice()];
                let mut uses_line = false;

                for rec in &sw.records {
                    match rec {
                        ShapeRecord::CurvedEdge { .. } => {
                            s.edges += 1;
                            s.curved += 1;
                        }
                        ShapeRecord::StraightEdge { .. } => {
                            s.edges += 1;
                        }
                        ShapeRecord::StyleChange(sc) => {
                            if let Some((ref nf, ref nl)) = sc.new_styles {
                                fill_groups.push(nf.as_slice());
                                stroke_groups.push(nl.as_slice());
                            }
                            if sc.line_style.is_some_and(|ls| ls > 0) {
                                uses_line = true;
                            }
                        }
                    }
                }
                if s.edges == 0 {
                    continue;
                }

                let area = ((s.w_px as f64) * (s.h_px as f64)).max(1.0);
                let weight = area.sqrt();

                for fa in &fill_groups {
                    for fill in *fa {
                        match fill {
                            SwfFillStyle::Solid(c) => {
                                s.solid = true;
                                add_quantized_color(&mut vec_colors, *c, weight);
                            }
                            SwfFillStyle::LinearGradient { stops, .. } => {
                                s.gradient = true;
                                linear_grads += 1;
                                if !stops.is_empty() {
                                    let sw_w = weight / (stops.len() as f64);
                                    for g in stops {
                                        add_quantized_color(&mut vec_colors, g.color, sw_w);
                                    }
                                }
                            }
                            SwfFillStyle::RadialGradient { stops, .. }
                            | SwfFillStyle::FocalGradient { stops, .. } => {
                                s.gradient = true;
                                radial_grads += 1;
                                if !stops.is_empty() {
                                    let sw_w = weight / (stops.len() as f64);
                                    for g in stops {
                                        add_quantized_color(&mut vec_colors, g.color, sw_w);
                                    }
                                }
                            }
                            SwfFillStyle::Bitmap { .. } => {
                                s.bitmap = true;
                            }
                        }
                    }
                }

                let mut shape_has_strokes = false;
                if uses_line {
                    for la in &stroke_groups {
                        for ls in *la {
                            line_widths.push(f64::from(ls.width) / 20.0);
                            total_lines += 1;
                            shape_has_strokes = true;
                            if let SwfFillStyle::Solid(c) = ls.fill {
                                if is_dark_rgb(c) {
                                    dark_lines += 1;
                                }
                            }
                        }
                    }
                }
                s.outlined = uses_line && shape_has_strokes;
                shapes.push(s);
            }
            TypedTag::DefineBitsLossless(b) => {
                bitmap_ids.push((b.id, Some((u32::from(b.width), u32::from(b.height)))));
            }
            TypedTag::DefineBits(b) => {
                let dims = sniff_image_dimensions(b.jpeg_data.as_slice(raw));
                bitmap_ids.push((b.id, dims));
            }
            TypedTag::DefineBitsJpeg2(b) => {
                let dims = sniff_image_dimensions(b.image_data.as_slice(raw));
                bitmap_ids.push((b.id, dims));
            }
            TypedTag::DefineBitsJpeg3(b) => {
                let dims = sniff_image_dimensions(b.image_data.as_slice(raw));
                bitmap_ids.push((b.id, dims));
            }
            TypedTag::DefineBitsJpeg4(b) => {
                let dims = sniff_image_dimensions(b.image_data.as_slice(raw));
                bitmap_ids.push((b.id, dims));
            }
            _ => {}
        }
    }

    let images = bitmap_ids.len();
    if shapes.len() < 3 && images == 0 {
        return String::new();
    }

    let mut big_images = 0usize;
    let mut sized_bitmaps: Vec<(CharacterId, u64)> = Vec::with_capacity(images);
    for &(cid, dims_opt) in &bitmap_ids {
        if let Some((w, h)) = dims_opt {
            if w as i32 >= stage_w / 4 || h as i32 >= stage_h / 4 {
                big_images += 1;
            }
            sized_bitmaps.push((cid, u64::from(w) * u64::from(h)));
        } else {
            sized_bitmaps.push((cid, 0));
        }
    }

    let mut bmp_shapes = 0usize;
    let mut vector_area = 0i64;
    let mut bitmap_shape_area = 0i64;
    let mut vec_shapes: Vec<&ShapeSample> = Vec::new();
    for s in &shapes {
        let area = i64::from(s.w_px) * i64::from(s.h_px);
        if s.bitmap {
            bmp_shapes += 1;
            bitmap_shape_area += area;
        } else {
            vec_shapes.push(s);
            vector_area += area;
        }
    }

    let raster = images > 0 && (bitmap_shape_area > vector_area || bmp_shapes * 2 > shapes.len());
    let n = vec_shapes.len();
    let mut solid_only = 0usize;
    let mut grad_count = 0usize;
    let mut outl_count = 0usize;
    let mut total_edges = 0u64;
    let mut total_curved = 0u64;
    let mut edge_counts: Vec<usize> = Vec::with_capacity(n);
    let mut sizes: Vec<i32> = Vec::with_capacity(n);

    for s in &vec_shapes {
        if s.gradient {
            grad_count += 1;
        }
        if s.solid && !s.gradient && !s.bitmap {
            solid_only += 1;
        }
        if s.outlined {
            outl_count += 1;
        }
        total_edges += s.edges as u64;
        total_curved += s.curved as u64;
        edge_counts.push(s.edges);
        sizes.push(s.w_px.max(s.h_px));
    }
    edge_counts.sort_unstable();
    sizes.sort_unstable();
    line_widths.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut out = String::with_capacity(768);
    out.push_str(&format!(
        "Measured from the {} shapes and {} bitmaps in the file (stage {}x{}). Files the game loads and art its code draws are not included.\n",
        shapes.len(),
        images,
        stage_w,
        stage_h
    ));
    out.push_str("- Rendering: ");
    out.push_str(if raster {
        "mostly BITMAP art (painted or pixel pictures placed in frames); the vector figures below describe only the rest"
    } else if images > 0 {
        "mostly vector art, with some bitmaps"
    } else {
        "vector art only"
    });
    if images > 0 {
        out.push_str(&format!(
            "; {} bitmaps, {} of them a quarter of the stage or larger",
            images, big_images
        ));
    }
    out.push_str(".\n");

    if n > 2 {
        out.push_str(&format!(
            "- Fills: {} of shapes flat colour only, {} use gradients",
            pct(solid_only as u64, n as u64),
            pct(grad_count as u64, n as u64)
        ));
        if grad_count > 0 {
            out.push_str(if radial_grads >= linear_grads {
                " (mostly radial)"
            } else {
                " (mostly linear)"
            });
        }
        out.push_str(".\n");

        out.push_str(&format!(
            "- Outlines: {} of shapes have strokes",
            pct(outl_count as u64, n as u64)
        ));
        if !line_widths.is_empty() {
            let med = quantile_f64(&line_widths, 0.5);
            let p10 = quantile_f64(&line_widths, 0.1);
            let p90 = quantile_f64(&line_widths, 0.9);
            let med_str = if med < 0.2 {
                "hairline".to_owned()
            } else {
                format!("{} px", fmt_num(med))
            };
            out.push_str(&format!(
                "; typical width {} (most between {} and {} px)",
                med_str,
                fmt_num(p10),
                fmt_num(p90)
            ));
            if total_lines > 0 {
                out.push_str(&format!(
                    ", {} of them dark",
                    pct(dark_lines as u64, total_lines as u64)
                ));
            }
        }
        out.push_str(".\n");

        let cs = if total_edges == 0 {
            0.0
        } else {
            (total_curved as f64) / (total_edges as f64)
        };
        let geom_desc = if cs > 0.6 {
            "smooth, hand-drawn look"
        } else if cs > 0.3 {
            "mixed curves and straight lines"
        } else {
            "angular, mostly straight lines"
        };
        out.push_str(&format!(
            "- Geometry: {} of edges are curves ({}).\n",
            pct(total_curved, total_edges),
            geom_desc
        ));
        out.push_str(&format!(
            "- Detail: edges per shape median {}, 90th percentile {}, most detailed {}.\n",
            quantile_usize(&edge_counts, 0.5),
            quantile_usize(&edge_counts, 0.9),
            edge_counts.last().copied().unwrap_or(0)
        ));
        out.push_str(&format!(
            "- Size of shapes as defined (longer side; instances may be scaled): median {} px, 90th percentile {} px.\n",
            quantile_i32(&sizes, 0.5),
            quantile_i32(&sizes, 0.9)
        ));
    }

    append_palette(&mut out, "Palette of vector fills", &vec_colors);
    if !sized_bitmaps.is_empty() {
        let sample_count = sized_bitmaps.len().min(40);
        let bmp_colors = sample_largest_bitmaps(movie, &mut sized_bitmaps, 40);
        append_palette(
            &mut out,
            &format!("Palette of the {} largest bitmaps", sample_count),
            &bmp_colors,
        );
    }

    let mut font_entries: Vec<(u16, &str)> = movie
        .font_names
        .iter()
        .map(|(cid, name)| (cid.0, name.trim()))
        .filter(|(_, name)| !name.is_empty())
        .collect();
    font_entries.sort_by_key(|(id, _)| *id);
    let mut seen_fonts = BTreeSet::new();
    let mut fonts: Vec<&str> = Vec::new();
    for (_, name) in font_entries {
        if seen_fonts.insert(name) {
            fonts.push(name);
            if fonts.len() >= 8 {
                break;
            }
        }
    }
    if !fonts.is_empty() {
        out.push_str("- Embedded fonts: ");
        out.push_str(&fonts.join(", "));
        out.push_str(".\n");
    }

    out
}

fn sample_largest_bitmaps(
    movie: &MovieSnapshot,
    sized: &mut [(CharacterId, u64)],
    max_bitmaps: usize,
) -> FxHashMap<u32, f64> {
    sized.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0 .0.cmp(&b.0 .0)));
    let mut colors: FxHashMap<u32, f64> = FxHashMap::default();
    for &(cid, _) in sized.iter().take(max_bitmaps) {
        let Some(pix) = decode_movie_bitmap(movie, cid) else {
            continue;
        };
        let w = pix.width() as usize;
        let h = pix.height() as usize;
        if w == 0 || h == 0 {
            continue;
        }
        let area = (w * h) as f64;
        let step = ((area / 1500.0).sqrt() as usize).max(1);
        let weight = area.sqrt() / 1500.0 * ((step * step) as f64);
        let pixels = pix.pixels();
        let mut y = step / 2;
        while y < h {
            let row = y * w;
            let mut x = step / 2;
            while x < w {
                let p = pixels[row + x].demultiply();
                if p.alpha() >= 40 {
                    let key = (u32::from((p.red() & 0xF0) | 8) << 16)
                        | (u32::from((p.green() & 0xF0) | 8) << 8)
                        | u32::from((p.blue() & 0xF0) | 8);
                    *colors.entry(key).or_insert(0.0) += weight;
                }
                x += step;
            }
            y += step;
        }
    }
    colors
}

fn append_palette(out: &mut String, title: &str, colors: &FxHashMap<u32, f64>) {
    if colors.is_empty() {
        return;
    }
    let mut entries: Vec<(u32, f64)> = colors.iter().map(|(&k, &v)| (k, v)).collect();
    entries.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    out.push_str("- ");
    out.push_str(title);
    out.push_str(" (most used first): ");

    let mut sat_sum = 0.0;
    let mut bri_sum = 0.0;
    let mut weight_tot = 0.0;

    for (i, &(rgb, w)) in entries.iter().enumerate() {
        let r = ((rgb >> 16) & 0xFF) as u8;
        let g = ((rgb >> 8) & 0xFF) as u8;
        let b = (rgb & 0xFF) as u8;
        let (s, v) = rgb_to_sv(r, g, b);
        sat_sum += s * w;
        bri_sum += v * w;
        weight_tot += w;
        if i < 14 {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&format!("#{:06X}", rgb));
        }
    }

    if weight_tot > 0.0 {
        let sat = sat_sum / weight_tot;
        let light = bri_sum / weight_tot;
        let sat_desc = if sat > 0.55 {
            "saturated"
        } else if sat > 0.25 {
            "moderately saturated"
        } else {
            "muted / greyish"
        };
        let light_desc = if light > 0.7 {
            "bright"
        } else if light > 0.4 {
            "mid-tone"
        } else {
            "dark"
        };
        out.push_str(&format!("; overall {}, {}.\n", sat_desc, light_desc));
    } else {
        out.push_str(".\n");
    }
}

#[inline]
fn add_quantized_color(map: &mut FxHashMap<u32, f64>, c: Rgba, weight: f64) {
    if c.a < 40 {
        return;
    }
    let key = (u32::from((c.r & 0xF0) | 8) << 16)
        | (u32::from((c.g & 0xF0) | 8) << 8)
        | u32::from((c.b & 0xF0) | 8);
    *map.entry(key).or_insert(0.0) += weight;
}

#[inline]
fn is_dark_rgb(c: Rgba) -> bool {
    u32::from(c.r) * 299 + u32::from(c.g) * 587 + u32::from(c.b) * 114 < 70_000
}

#[inline]
fn rgb_to_sv(r: u8, g: u8, b: u8) -> (f64, f64) {
    let rf = f64::from(r) / 255.0;
    let gf = f64::from(g) / 255.0;
    let bf = f64::from(b) / 255.0;
    let max_c = rf.max(gf).max(bf);
    let min_c = rf.min(gf).min(bf);
    let sat = if max_c == 0.0 {
        0.0
    } else {
        (max_c - min_c) / max_c
    };
    (sat, max_c)
}

#[inline]
fn pct(a: u64, n: u64) -> String {
    if n == 0 {
        "0%".to_owned()
    } else {
        format!("{}%", ((a as f64) * 100.0 / (n as f64)).round() as i64)
    }
}

#[inline]
fn quantile_f64(sorted: &[f64], p: f64) -> f64 {
    let idx = ((p * (sorted.len() as f64)) as usize).min(sorted.len().saturating_sub(1));
    sorted[idx]
}

#[inline]
fn quantile_usize(sorted: &[usize], p: f64) -> usize {
    let idx = ((p * (sorted.len() as f64)) as usize).min(sorted.len().saturating_sub(1));
    sorted[idx]
}

#[inline]
fn quantile_i32(sorted: &[i32], p: f64) -> i32 {
    let idx = ((p * (sorted.len() as f64)) as usize).min(sorted.len().saturating_sub(1));
    sorted[idx]
}

#[inline]
fn fmt_num(d: f64) -> String {
    if (d - d.round()).abs() < 1e-6 {
        format!("{}", d.round() as i64)
    } else {
        format!("{:.1}", d)
    }
}

/// Fast header-only dimension sniffer for PNG, GIF, and SWF JPEG streams (zero pixel allocation).
fn sniff_image_dimensions(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() >= 24 && &data[0..8] == b"\x89PNG\r\n\x1a\n" {
        let w = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
        let h = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
        return (w > 0 && h > 0).then_some((w, h));
    }
    if data.len() >= 10 && (&data[0..6] == b"GIF87a" || &data[0..6] == b"GIF89a") {
        let w = u32::from(u16::from_le_bytes([data[6], data[7]]));
        let h = u32::from(u16::from_le_bytes([data[8], data[9]]));
        return (w > 0 && h > 0).then_some((w, h));
    }
    // Scan JPEG markers for SOF0..SOF3 / SOF5..SOF7 / SOF9..SOF11 / SOF13..SOF15
    let mut i = 0usize;
    while i + 8 < data.len() {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < data.len() && data[i] == 0xFF {
            i += 1;
        }
        if i >= data.len() {
            break;
        }
        let marker = data[i];
        i += 1;
        if marker == 0x00 || marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if i + 2 > data.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([data[i], data[i + 1]]));
        if seg_len < 2 {
            break;
        }
        if matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        ) && i + 7 <= data.len()
        {
            let h = u32::from(u16::from_be_bytes([data[i + 3], data[i + 4]]));
            let w = u32::from(u16::from_be_bytes([data[i + 5], data[i + 6]]));
            if w > 0 && h > 0 {
                return Some((w, h));
            }
        }
        i = i.saturating_add(seg_len);
    }
    None
}
