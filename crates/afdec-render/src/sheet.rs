//! Multi-frame registration-locked sprite-sheet renderer, frame-range parser (`"1-30:3"`),
//! `8x8` checkerboard alpha compositor, and premultiplied bilinear preview scaler for `visual.render`.

use crate::error::RenderError;
use crate::pipeline::{encode_rgba8_png, HeadlessRenderer};
use crate::types::{
    ChildBoxInfo, MeasureBoundsRequest, RenderRequest, RenderTarget, MAX_RENDER_DIMENSION,
};
use afdec_core::RectPx;
use afdec_graph::WorkspaceGraph;
use std::time::Instant;

/// Maximum number of frames rendered into a single sprite-sheet grid.
pub const MAX_SHEET_FRAMES: usize = 64;

/// Default maximum longer-side pixel budget for multi-frame sprite sheets.
pub const DEFAULT_SHEET_MAX_SIDE_PX: u32 = 960;

/// Output of [`render_sprite_sheet`].
#[derive(Debug, Clone)]
pub struct SpriteSheetOutput {
    pub width_px: u32,
    pub height_px: u32,
    pub union_world_bounds_px: RectPx,
    pub png_bytes: Vec<u8>,
    pub frame_bounds: Vec<String>,
    pub total_frames: u16,
    pub sheet_grid: [u32; 2],
    pub sampled_from: Option<usize>,
    pub first_frame_child_boxes: Vec<ChildBoxInfo>,
    pub render_ms: f64,
}

/// Parses a compact frame selection expression (`"1-30:3"`, `"1,5,10"`, `"5-"`, `"*"`, `"all"`)
/// against `total_frames` (`>= 1`), returning `(selected_frames, Some(expanded_count_if_sampled))`.
pub fn parse_frame_selection(
    spec: &str,
    total_frames: u16,
) -> Result<(Vec<u16>, Option<usize>), RenderError> {
    let total = total_frames.max(1);
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(RenderError::RenderFailed {
            target: "frames".to_owned(),
            reason: "frames specification cannot be empty".to_owned(),
        });
    }

    let mut expanded: Vec<u16> = Vec::new();
    let mut push_unique = |f: u16| {
        let clamped = f.clamp(1, total);
        if !expanded.contains(&clamped) {
            expanded.push(clamped);
        }
    };

    if trimmed == "*" || trimmed.eq_ignore_ascii_case("all") {
        for f in 1..=total {
            push_unique(f);
        }
    } else {
        for raw_part in trimmed.split(',') {
            let part = raw_part.trim();
            if part.is_empty() {
                continue;
            }
            let (range_part, step) = match part.split_once(':') {
                Some((r, s)) => {
                    let st = s.trim().parse::<u16>().map_err(|_| RenderError::RenderFailed {
                        target: "frames".to_owned(),
                        reason: format!("invalid frame step in `{part}`"),
                    })?;
                    if st == 0 {
                        return Err(RenderError::RenderFailed {
                            target: "frames".to_owned(),
                            reason: format!("frame step cannot be 0 in `{part}`"),
                        });
                    }
                    (r.trim(), st)
                }
                None => (part, 1u16),
            };

            if let Some((a_str, b_str)) = range_part.split_once('-') {
                let start = if a_str.trim().is_empty() {
                    1u16
                } else {
                    a_str
                        .trim()
                        .parse::<u16>()
                        .map_err(|_| RenderError::RenderFailed {
                            target: "frames".to_owned(),
                            reason: format!("invalid start frame in `{part}`"),
                        })?
                        .clamp(1, total)
                };
                let end = if b_str.trim().is_empty() {
                    total
                } else {
                    b_str
                        .trim()
                        .parse::<u16>()
                        .map_err(|_| RenderError::RenderFailed {
                            target: "frames".to_owned(),
                            reason: format!("invalid end frame in `{part}`"),
                        })?
                        .clamp(1, total)
                };
                if start <= end {
                    let mut f = start;
                    loop {
                        push_unique(f);
                        match f.checked_add(step) {
                            Some(next) if next <= end => f = next,
                            _ => break,
                        }
                    }
                } else {
                    let mut f = start;
                    loop {
                        push_unique(f);
                        match f.checked_sub(step) {
                            Some(next) if next >= end && next >= 1 => f = next,
                            _ => break,
                        }
                    }
                }
            } else {
                let single = range_part.parse::<u16>().map_err(|_| RenderError::RenderFailed {
                    target: "frames".to_owned(),
                    reason: format!("invalid frame number `{part}`"),
                })?;
                push_unique(single);
            }
        }
    }

    if expanded.is_empty() {
        expanded.push(1);
    }

    if expanded.len() <= MAX_SHEET_FRAMES {
        Ok((expanded, None))
    } else {
        let orig_len = expanded.len();
        let mut sampled = Vec::with_capacity(MAX_SHEET_FRAMES);
        for i in 0..MAX_SHEET_FRAMES {
            let idx = i * (orig_len - 1) / (MAX_SHEET_FRAMES - 1);
            sampled.push(expanded[idx]);
        }
        sampled.dedup();
        Ok((sampled, Some(orig_len)))
    }
}

/// Composites an straight-RGBA8 buffer over an optional `8x8` `#DCDCDC`/`#C4C4C4` checkerboard
/// and optionally downscales its longer side to `max_side_px` using premultiplied bilinear filtering.
pub fn postprocess_single_render_png(
    rgba: &[u8],
    width_px: u32,
    height_px: u32,
    max_side_px: Option<u32>,
    checkerboard: bool,
) -> Result<(u32, u32, Vec<u8>), RenderError> {
    let w = width_px.max(1);
    let h = height_px.max(1);
    let (tw, th) = match max_side_px {
        Some(limit) if limit >= 16 && w.max(h) > limit => {
            let ratio = (limit as f64) / (w.max(h) as f64);
            let nw = ((w as f64) * ratio).round().max(1.0) as u32;
            let nh = ((h as f64) * ratio).round().max(1.0) as u32;
            (nw, nh)
        }
        _ => (w, h),
    };

    let resampled_pm = if tw == w && th == h {
        straight_to_premultiplied(rgba)
    } else {
        let src_pm = straight_to_premultiplied(rgba);
        bilinear_resize_premultiplied(&src_pm, w, h, tw, th)
    };

    let final_rgba = if checkerboard {
        let mut out = vec![0u8; (tw as usize) * (th as usize) * 4];
        for y in 0..th {
            for x in 0..tw {
                let bg = u16::from(checker_gray(x, y));
                let idx = ((y * tw + x) as usize) * 4;
                let pr = u16::from(resampled_pm[idx]);
                let pg = u16::from(resampled_pm[idx + 1]);
                let pb = u16::from(resampled_pm[idx + 2]);
                let pa = u16::from(resampled_pm[idx + 3]);
                let inv = 255u16.saturating_sub(pa);
                out[idx] = (pr + (bg * inv + 127) / 255).min(255) as u8;
                out[idx + 1] = (pg + (bg * inv + 127) / 255).min(255) as u8;
                out[idx + 2] = (pb + (bg * inv + 127) / 255).min(255) as u8;
                out[idx + 3] = 255;
            }
        }
        out
    } else if tw == w && th == h {
        rgba.to_vec()
    } else {
        premultiplied_to_straight(&resampled_pm)
    };

    let png = encode_rgba8_png(tw, th, &final_rgba)?;
    Ok((tw, th, png))
}

/// Renders a multi-frame registration-locked sprite sheet across `frames_spec`.
pub fn render_sprite_sheet(
    renderer: &mut HeadlessRenderer,
    ws: &WorkspaceGraph,
    base_req: &RenderRequest,
    frames_spec: &str,
    max_side_px: Option<u32>,
    checkerboard: bool,
) -> Result<SpriteSheetOutput, RenderError> {
    let started = Instant::now();
    let total_frames = resolve_target_total_frames(ws, &base_req.target)?;
    let (frames, sampled_from) = parse_frame_selection(frames_spec, total_frames)?;

    let count = frames.len();
    let cols = ((count as f64).sqrt().ceil() as u32).max(1);
    let rows = ((count as u32) + cols - 1) / cols;

    // Determine shared world viewport across all sampled frames so (0, 0) registration stays locked.
    let union_world = if let Some(explicit) = base_req.region_px {
        explicit
    } else {
        compute_union_world_viewport(renderer, ws, &base_req.target, &frames, base_req.padding_px)?
    };

    let max_side = max_side_px
        .unwrap_or(DEFAULT_SHEET_MAX_SIDE_PX)
        .clamp(64, MAX_RENDER_DIMENSION);
    let avail_w = max_side.saturating_sub(cols + 1).max(cols * 16);
    let avail_h = max_side.saturating_sub(rows + 1).max(rows * 16);
    let max_cell_w = (avail_w / cols).max(16) as f32;
    let max_cell_h = (avail_h / rows).max(16) as f32;

    let world_w = union_world.w.max(1.0);
    let world_h = union_world.h.max(1.0);
    let fit_scale = (max_cell_w / world_w).min(max_cell_h / world_h);
    let cell_scale = base_req.scale.min(fit_scale).clamp(0.05, 16.0);

    let mut frame_renders = Vec::with_capacity(count);
    let mut frame_bounds = Vec::with_capacity(count);
    let mut first_boxes = Vec::new();

    for (idx, &frame_no) in frames.iter().enumerate() {
        let mut req = base_req.clone();
        req.target = with_target_frame(&base_req.target, frame_no);
        req.region_px = Some(union_world);
        req.scale = cell_scale;
        if base_req.background.is_none() && checkerboard {
            req.background = None;
        }
        let out = renderer.render(ws, &req)?;
        if idx == 0 {
            first_boxes = out.child_boxes.clone();
        }
        let tight = measure_non_transparent_world_bounds(
            &out.rgba_pixels,
            out.width_px,
            out.height_px,
            out.world_bounds_px,
        );
        match tight {
            Some((wx, wy, ww, wh)) => {
                frame_bounds.push(format!("f{frame_no}=({wx},{wy},{ww}x{wh})"));
            }
            None => {
                frame_bounds.push(format!("f{frame_no}=empty"));
            }
        }
        frame_renders.push((frame_no, out));
    }

    let cell_w = frame_renders
        .first()
        .map(|(_, r)| r.width_px)
        .unwrap_or(32)
        .max(1);
    let cell_h = frame_renders
        .first()
        .map(|(_, r)| r.height_px)
        .unwrap_or(32)
        .max(1);

    let sheet_w = cols * cell_w + (cols + 1);
    let sheet_h = rows * cell_h + (rows + 1);
    if sheet_w > MAX_RENDER_DIMENSION || sheet_h > MAX_RENDER_DIMENSION {
        return Err(RenderError::DimensionsExceeded {
            width: sheet_w,
            height: sheet_h,
            max_dim: MAX_RENDER_DIMENSION,
        });
    }

    // Fill entire canvas with 1px `#555555` grid border color, and unused trailing cells with `#3A3A3A`.
    let mut sheet = vec![0u8; (sheet_w as usize) * (sheet_h as usize) * 4];
    for px in sheet.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x55, 0x55, 0x55, 0xFF]);
    }
    for slot in 0..(cols * rows) as usize {
        let col = (slot as u32) % cols;
        let row = (slot as u32) / cols;
        let ox = 1 + col * (cell_w + 1);
        let oy = 1 + row * (cell_h + 1);
        if slot >= frame_renders.len() {
            fill_rect_rgba(&mut sheet, sheet_w, sheet_h, ox, oy, cell_w, cell_h, [0x3A, 0x3A, 0x3A, 0xFF]);
            continue;
        }
        let (frame_no, ref rendered) = frame_renders[slot];
        let copy_w = rendered.width_px.min(cell_w);
        let copy_h = rendered.height_px.min(cell_h);

        for y in 0..cell_h {
            for x in 0..cell_w {
                let dst = (((oy + y) * sheet_w + (ox + x)) as usize) * 4;
                let (bg_r, bg_g, bg_b, bg_a) = if let Some(bg_hex) = base_req.background {
                    (bg_hex.0.r, bg_hex.0.g, bg_hex.0.b, bg_hex.0.a)
                } else if checkerboard {
                    let g = checker_gray(x, y);
                    (g, g, g, 255)
                } else {
                    (0, 0, 0, 0)
                };

                if x < copy_w && y < copy_h {
                    let src = (((y * rendered.width_px) + x) as usize) * 4;
                    let sr = u16::from(rendered.rgba_pixels[src]);
                    let sg = u16::from(rendered.rgba_pixels[src + 1]);
                    let sb = u16::from(rendered.rgba_pixels[src + 2]);
                    let sa = u16::from(rendered.rgba_pixels[src + 3]);
                    if bg_a == 255 {
                        let inv = 255u16.saturating_sub(sa);
                        sheet[dst] = ((sr * sa + u16::from(bg_r) * inv + 127) / 255) as u8;
                        sheet[dst + 1] = ((sg * sa + u16::from(bg_g) * inv + 127) / 255) as u8;
                        sheet[dst + 2] = ((sb * sa + u16::from(bg_b) * inv + 127) / 255) as u8;
                        sheet[dst + 3] = 255;
                    } else {
                        sheet[dst] = sr as u8;
                        sheet[dst + 1] = sg as u8;
                        sheet[dst + 2] = sb as u8;
                        sheet[dst + 3] = sa as u8;
                    }
                } else {
                    sheet[dst] = bg_r;
                    sheet[dst + 1] = bg_g;
                    sheet[dst + 2] = bg_b;
                    sheet[dst + 3] = bg_a;
                }
            }
        }

        // Stamp crisp `f<N>` pixel badge in top-left corner of cell
        let label = format!("f{frame_no}");
        draw_frame_badge(&mut sheet, sheet_w, sheet_h, ox + 2, oy + 2, &label);
    }

    let png_bytes = encode_rgba8_png(sheet_w, sheet_h, &sheet)?;
    Ok(SpriteSheetOutput {
        width_px: sheet_w,
        height_px: sheet_h,
        union_world_bounds_px: union_world,
        png_bytes,
        frame_bounds,
        total_frames,
        sheet_grid: [cols, rows],
        sampled_from,
        first_frame_child_boxes: first_boxes,
        render_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

fn resolve_target_total_frames(
    ws: &WorkspaceGraph,
    target: &RenderTarget,
) -> Result<u16, RenderError> {
    match target {
        RenderTarget::Stage { movie, .. } => {
            let m = ws.movie_by_alias(movie)?;
            Ok(m.container.header.frame_count.max(1))
        }
        RenderTarget::Symbol { uri, .. } => {
            if let Ok(tl) = ws.timeline(uri) {
                Ok(tl.frame_count.max(1))
            } else {
                Ok(1)
            }
        }
        RenderTarget::ButtonState { .. } => Ok(1),
    }
}

fn with_target_frame(target: &RenderTarget, frame: u16) -> RenderTarget {
    match target {
        RenderTarget::Stage { movie, .. } => RenderTarget::Stage {
            movie: movie.clone(),
            frame,
        },
        RenderTarget::Symbol { uri, .. } => RenderTarget::Symbol {
            uri: uri.clone(),
            frame,
        },
        RenderTarget::ButtonState { uri, state } => RenderTarget::ButtonState {
            uri: uri.clone(),
            state: *state,
        },
    }
}

fn compute_union_world_viewport(
    renderer: &mut HeadlessRenderer,
    ws: &WorkspaceGraph,
    target: &RenderTarget,
    frames: &[u16],
    padding_px: f32,
) -> Result<RectPx, RenderError> {
    match target {
        RenderTarget::Stage { movie, .. } => {
            let m = ws.movie_by_alias(movie)?;
            let r = m.container.header.frame_size.to_px();
            Ok(RectPx {
                x: r.x,
                y: r.y,
                w: r.w.max(1.0),
                h: r.h.max(1.0),
            })
        }
        RenderTarget::Symbol { uri, .. } => {
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for &f in frames {
                let mb = renderer.measure_bounds(
                    ws,
                    &MeasureBoundsRequest {
                        uri: uri.clone(),
                        frame: Some(f),
                        override_text: None,
                    },
                )?;
                if mb.bounds_px.w > 0.0 || mb.bounds_px.h > 0.0 {
                    min_x = min_x.min(mb.bounds_px.x);
                    min_y = min_y.min(mb.bounds_px.y);
                    max_x = max_x.max(mb.bounds_px.x + mb.bounds_px.w);
                    max_y = max_y.max(mb.bounds_px.y + mb.bounds_px.h);
                }
            }
            let pad = padding_px.max(0.0);
            if min_x.is_finite() && max_x.is_finite() {
                Ok(RectPx {
                    x: min_x - pad,
                    y: min_y - pad,
                    w: (max_x - min_x + pad * 2.0).max(16.0),
                    h: (max_y - min_y + pad * 2.0).max(16.0),
                })
            } else {
                Ok(RectPx {
                    x: -16.0,
                    y: -16.0,
                    w: 32.0,
                    h: 32.0,
                })
            }
        }
        RenderTarget::ButtonState { uri, .. } => {
            let mb = renderer.measure_bounds(
                ws,
                &MeasureBoundsRequest {
                    uri: uri.clone(),
                    frame: None,
                    override_text: None,
                },
            )?;
            let pad = padding_px.max(0.0);
            Ok(RectPx {
                x: mb.bounds_px.x - pad,
                y: mb.bounds_px.y - pad,
                w: (mb.bounds_px.w + pad * 2.0).max(16.0),
                h: (mb.bounds_px.h + pad * 2.0).max(16.0),
            })
        }
    }
}

fn measure_non_transparent_world_bounds(
    rgba: &[u8],
    w: u32,
    h: u32,
    world: RectPx,
) -> Option<(i32, i32, i32, i32)> {
    if w == 0 || h == 0 {
        return None;
    }
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut any = false;

    for y in 0..h {
        let row = (y * w) as usize;
        for x in 0..w {
            if rgba[(row + x as usize) * 4 + 3] > 0 {
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if !any {
        return None;
    }

    let sx = world.w / (w as f32);
    let sy = world.h / (h as f32);
    let wx = (world.x + (min_x as f32) * sx).round() as i32;
    let wy = (world.y + (min_y as f32) * sy).round() as i32;
    let ww = (((max_x - min_x + 1) as f32) * sx).round().max(1.0) as i32;
    let wh = (((max_y - min_y + 1) as f32) * sy).round().max(1.0) as i32;
    Some((wx, wy, ww, wh))
}

#[inline]
fn checker_gray(x: u32, y: u32) -> u8 {
    if ((x / 8) + (y / 8)) & 1 == 0 {
        0xDC
    } else {
        0xC4
    }
}

fn straight_to_premultiplied(rgba: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; rgba.len()];
    for (s, d) in rgba.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        let a = u16::from(s[3]);
        d[0] = ((u16::from(s[0]) * a + 127) / 255) as u8;
        d[1] = ((u16::from(s[1]) * a + 127) / 255) as u8;
        d[2] = ((u16::from(s[2]) * a + 127) / 255) as u8;
        d[3] = s[3];
    }
    out
}

fn premultiplied_to_straight(pm: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; pm.len()];
    for (s, d) in pm.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        let a = u16::from(s[3]);
        if a == 0 {
            d.copy_from_slice(&[0, 0, 0, 0]);
        } else if a == 255 {
            d.copy_from_slice(s);
        } else {
            d[0] = ((u16::from(s[0]) * 255 + a / 2) / a).min(255) as u8;
            d[1] = ((u16::from(s[1]) * 255 + a / 2) / a).min(255) as u8;
            d[2] = ((u16::from(s[2]) * 255 + a / 2) / a).min(255) as u8;
            d[3] = s[3];
        }
    }
    out
}

fn bilinear_resize_premultiplied(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let mut dst = vec![0u8; (dw as usize) * (dh as usize) * 4];
    let scale_x = (sw as f32) / (dw as f32);
    let scale_y = (sh as f32) / (dh as f32);
    for dy in 0..dh {
        let fy = ((dy as f32) + 0.5) * scale_y - 0.5;
        let y0 = fy.floor().clamp(0.0, (sh - 1) as f32) as u32;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - (y0 as f32)).clamp(0.0, 1.0);
        for dx in 0..dw {
            let fx = ((dx as f32) + 0.5) * scale_x - 0.5;
            let x0 = fx.floor().clamp(0.0, (sw - 1) as f32) as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - (x0 as f32)).clamp(0.0, 1.0);

            let p00 = ((y0 * sw + x0) as usize) * 4;
            let p10 = ((y0 * sw + x1) as usize) * 4;
            let p01 = ((y1 * sw + x0) as usize) * 4;
            let p11 = ((y1 * sw + x1) as usize) * 4;
            let out_idx = ((dy * dw + dx) as usize) * 4;

            for c in 0..4 {
                let top = (src[p00 + c] as f32) * (1.0 - wx) + (src[p10 + c] as f32) * wx;
                let bot = (src[p01 + c] as f32) * (1.0 - wx) + (src[p11 + c] as f32) * wx;
                let val = top * (1.0 - wy) + bot * wy;
                dst[out_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

fn fill_rect_rgba(
    buf: &mut [u8],
    bw: u32,
    bh: u32,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
    rgba: [u8; 4],
) {
    let x_end = (rx + rw).min(bw);
    let y_end = (ry + rh).min(bh);
    for y in ry..y_end {
        for x in rx..x_end {
            let idx = ((y * bw + x) as usize) * 4;
            buf[idx..idx + 4].copy_from_slice(&rgba);
        }
    }
}

fn blend_pixel(buf: &mut [u8], bw: u32, bh: u32, x: u32, y: u32, rgba: [u8; 4]) {
    if x >= bw || y >= bh {
        return;
    }
    let idx = ((y * bw + x) as usize) * 4;
    let sa = u16::from(rgba[3]);
    let inv = 255u16.saturating_sub(sa);
    buf[idx] = ((u16::from(rgba[0]) * sa + u16::from(buf[idx]) * inv + 127) / 255) as u8;
    buf[idx + 1] = ((u16::from(rgba[1]) * sa + u16::from(buf[idx + 1]) * inv + 127) / 255) as u8;
    buf[idx + 2] = ((u16::from(rgba[2]) * sa + u16::from(buf[idx + 2]) * inv + 127) / 255) as u8;
    buf[idx + 3] = 255;
}

fn draw_frame_badge(buf: &mut [u8], bw: u32, bh: u32, x0: u32, y0: u32, text: &str) {
    let pill_w = (text.len() as u32) * 5 + 3;
    let pill_h = 9u32;
    for py in 0..pill_h {
        for px in 0..pill_w {
            blend_pixel(buf, bw, bh, x0 + px, y0 + py, [18, 18, 18, 185]);
        }
    }
    let mut cx = x0 + 2;
    let cy = y0 + 2;
    for ch in text.chars() {
        let glyph = mini_glyph_4x5(ch);
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col_idx in 0..4u32 {
                if (bits & (1 << (3 - col_idx))) != 0 {
                    blend_pixel(
                        buf,
                        bw,
                        bh,
                        cx + col_idx,
                        cy + (row_idx as u32),
                        [255, 255, 255, 255],
                    );
                }
            }
        }
        cx += 5;
    }
}

const fn mini_glyph_4x5(ch: char) -> [u8; 5] {
    match ch {
        'f' => [0b0110, 0b0100, 0b1110, 0b0100, 0b0100],
        '0' => [0b0110, 0b1001, 0b1001, 0b1001, 0b0110],
        '1' => [0b0010, 0b0110, 0b0010, 0b0010, 0b0111],
        '2' => [0b1110, 0b0001, 0b0110, 0b1000, 0b1111],
        '3' => [0b1110, 0b0001, 0b0110, 0b0001, 0b1110],
        '4' => [0b1001, 0b1001, 0b1111, 0b0001, 0b0001],
        '5' => [0b1111, 0b1000, 0b1110, 0b0001, 0b1110],
        '6' => [0b0111, 0b1000, 0b1110, 0b1001, 0b0110],
        '7' => [0b1111, 0b0001, 0b0010, 0b0100, 0b0100],
        '8' => [0b0110, 0b1001, 0b0110, 0b1001, 0b0110],
        '9' => [0b0110, 0b1001, 0b0111, 0b0001, 0b1110],
        _ => [0b0000, 0b0000, 0b0110, 0b0000, 0b0000],
    }
}
