//! Multimodal AI `debug_overlay` renderer (`docs/spec/04` §3.1):
//! draws high-contrast child bounding boxes, built-in zero-dependency 5×7 pixel labels
//! (`instanceName (#id) [x,y wxh]`), `(0,0)` world origin crosshair, and optional coordinate
//! grid/ruler directly onto the rendered `tiny_skia::Pixmap`.

use crate::types::{ChildBoxInfo, DebugOverlayOptions};
use tiny_skia::{Pixmap, PremultipliedColorU8};

/// Viewport mapping between target world logical pixels and output PNG image pixels.
#[derive(Debug, Clone, Copy)]
pub struct OverlayViewport {
    pub world_x_px: f32,
    pub world_y_px: f32,
    pub scale: f32,
}

impl OverlayViewport {
    #[inline]
    pub fn world_to_image(&self, wx: f32, wy: f32) -> (i32, i32) {
        let ix = ((wx - self.world_x_px) * self.scale).round() as i32;
        let iy = ((wy - self.world_y_px) * self.scale).round() as i32;
        (ix, iy)
    }
}

/// Draws the requested AI multimodal `debug_overlay` elements onto `pixmap`.
pub fn draw_debug_overlay(
    pixmap: &mut Pixmap,
    opts: &DebugOverlayOptions,
    vp: &OverlayViewport,
    child_boxes: &[ChildBoxInfo],
) {
    let w = pixmap.width() as i32;
    let h = pixmap.height() as i32;
    if w <= 0 || h <= 0 {
        return;
    }

    // 1. Optional world-space coordinate grid & top/left rulers
    if let Some(step) = opts.grid_step_px {
        if step >= 4 {
            draw_coordinate_grid(pixmap, vp, step);
        }
    }

    // Disciplined technical drafting palette (Blueprint Indigo & Steel Slate — zero neon rainbow)
    const PALETTE: [(u8, u8, u8); 2] = [
        (67, 83, 224),   // Blueprint Indigo (#4353E0)
        (46, 107, 168),  // Drafting Steel (#2E6BA8)
    ];

    // 2. Child instance bounding boxes (cull off-viewport children when region_px crops scene)
    if opts.show_bounds {
        for (idx, cb) in child_boxes.iter().enumerate() {
            let (r, g, b) = PALETTE[idx % PALETTE.len()];
            let x0 = cb.bounds_image_px.x.floor() as i32;
            let y0 = cb.bounds_image_px.y.floor() as i32;
            let x1 = (cb.bounds_image_px.x + cb.bounds_image_px.w).ceil() as i32;
            let y1 = (cb.bounds_image_px.y + cb.bounds_image_px.h).ceil() as i32;
            if x1 <= x0 || y1 <= y0 || x1 <= 0 || x0 >= w || y1 <= 0 || y0 >= h {
                continue;
            }
            // Subtle white separation halo + crisp blueprint wireframe
            draw_rect_outline(pixmap, x0 - 1, y0 - 1, x1 + 1, y1 + 1, (255, 255, 255, 115));
            draw_rect_outline(pixmap, x0, y0, x1, y1, (r, g, b, 225));
        }
    }

    // Pre-compute (0,0) origin badge rect so child pill labels never collide with it.
    let origin_badge = if opts.show_origin_crosshair {
        let (ox, oy) = vp.world_to_image(0.0, 0.0);
        if ox >= -12 && ox <= w + 12 && oy >= -12 && oy <= h + 12 {
            let tag = "(0,0)";
            let tw = measure_text_5x7(tag);
            let lx = (ox + 6).clamp(1, (w - tw - 5).max(1));
            let ly = (oy + 6).clamp(1, (h - 12).max(1));
            Some((ox, oy, lx, ly, tw))
        } else {
            None
        }
    } else {
        None
    };

    // 3. Compact high-contrast coordinate pill labels with overlap avoidance
    if opts.show_labels {
        let mut occupied_pills: Vec<(i32, i32, i32, i32)> = Vec::new();
        if let Some((_, _, lx, ly, tw)) = origin_badge {
            occupied_pills.push((lx - 2, ly - 2, lx + tw + 6, ly + 12));
        }
        for (idx, cb) in child_boxes.iter().enumerate() {
            let bx0 = cb.bounds_image_px.x.floor() as i32;
            let by0 = cb.bounds_image_px.y.floor() as i32;
            let bx1 = (cb.bounds_image_px.x + cb.bounds_image_px.w).ceil() as i32;
            let by1 = (cb.bounds_image_px.y + cb.bounds_image_px.h).ceil() as i32;
            if bx1 <= bx0 || by1 <= by0 || bx1 <= 0 || bx0 >= w || by1 <= 0 || by0 >= h {
                continue;
            }
            let (r, g, b) = PALETTE[idx % PALETTE.len()];
            let name = cb
                .instance_name
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("child");
            let label = format!(
                "{} (#{}) [{},{} {}x{}]",
                truncate_ascii(name, 16),
                cb.character_id.0,
                cb.bounds_world_px.x.round() as i32,
                cb.bounds_world_px.y.round() as i32,
                cb.bounds_world_px.w.round() as i32,
                cb.bounds_world_px.h.round() as i32,
            );
            let text_w = measure_text_5x7(&label);
            let pill_w = text_w + 6;
            let pill_h = 11;

            let mut px = (cb.bounds_image_px.x.floor() as i32).clamp(1, (w - pill_w - 1).max(1));
            let mut py = (cb.bounds_image_px.y.floor() as i32 - pill_h - 1)
                .max(1)
                .min((h - pill_h - 1).max(1));

            // Avoid overlapping existing pills (including the (0,0) origin badge):
            // prefer sliding right along the box's top edge while anchored to the box,
            // otherwise nudge vertically downward.
            for _ in 0..8 {
                let Some(&(_, _, ox1, _)) = occupied_pills.iter().find(|&&(ox0, oy0, ox1, oy1)| {
                    px < ox1 && px + pill_w > ox0 && py < oy1 && py + pill_h > oy0
                }) else {
                    break;
                };
                let shifted_x = ox1 + 2;
                if shifted_x + pill_w <= w - 1 && shifted_x < bx1 {
                    let shifted_overlaps = occupied_pills.iter().any(|&(rx0, ry0, rx1, ry1)| {
                        shifted_x < rx1 && shifted_x + pill_w > rx0 && py < ry1 && py + pill_h > ry0
                    });
                    if !shifted_overlaps {
                        px = shifted_x;
                        break;
                    }
                }
                if py + pill_h + 12 < h {
                    py += pill_h + 2;
                } else {
                    break;
                }
            }
            px = px.clamp(1, (w - pill_w - 1).max(1));
            py = py.clamp(1, (h - pill_h - 1).max(1));
            occupied_pills.push((px, py, px + pill_w, py + pill_h));

            fill_rect_blend(pixmap, px, py, px + pill_w, py + pill_h, (20, 20, 20, 228));
            draw_rect_outline(pixmap, px, py, px + pill_w, py + pill_h, (r, g, b, 215));
            draw_text_5x7(pixmap, px + 3, py + 2, &label, (245, 245, 242, 255));
        }
    }

    // 4. Crisp (0,0) world origin crosshair
    if let Some((ox, oy, lx, ly, tw)) = origin_badge {
        let arm = 9;
        // Subtle white backing for visibility over dark or light art
        for d in -arm..=arm {
            blend_pixel(pixmap, ox + d, oy - 1, (255, 255, 255, 210));
            blend_pixel(pixmap, ox + d, oy + 1, (255, 255, 255, 210));
            blend_pixel(pixmap, ox - 1, oy + d, (255, 255, 255, 210));
            blend_pixel(pixmap, ox + 1, oy + d, (255, 255, 255, 210));
        }
        // Swiss vermilion crosshair core
        for d in -arm..=arm {
            blend_pixel(pixmap, ox + d, oy, (216, 58, 16, 255));
            blend_pixel(pixmap, ox, oy + d, (216, 58, 16, 255));
        }
        fill_rect_blend(pixmap, lx, ly, lx + tw + 4, ly + 10, (20, 20, 20, 225));
        draw_text_5x7(pixmap, lx + 2, ly + 2, "(0,0)", (245, 245, 242, 255));
    }
}

fn draw_coordinate_grid(pixmap: &mut Pixmap, vp: &OverlayViewport, step_px: u32) {
    let w = pixmap.width() as i32;
    let h = pixmap.height() as i32;
    let step = step_px as f32;
    let world_w = w as f32 / vp.scale.max(0.01);
    let world_h = h as f32 / vp.scale.max(0.01);

    let first_x = (vp.world_x_px / step).ceil() as i32 * step_px as i32;
    let last_x = ((vp.world_x_px + world_w) / step).floor() as i32 * step_px as i32;
    let first_y = (vp.world_y_px / step).ceil() as i32 * step_px as i32;
    let last_y = ((vp.world_y_px + world_h) / step).floor() as i32 * step_px as i32;

    let mut wx = first_x;
    let mut guards = 0usize;
    while wx <= last_x && guards < 256 {
        guards += 1;
        let (ix, _) = vp.world_to_image(wx as f32, vp.world_y_px);
        if ix >= 0 && ix < w {
            for y in 0..h {
                if y % 2 == 0 {
                    blend_pixel(pixmap, ix, y, (140, 180, 220, 75));
                }
            }
            let lbl = wx.to_string();
            let tw = measure_text_5x7(&lbl);
            if ix + tw + 3 < w {
                fill_rect_blend(pixmap, ix + 1, 1, ix + tw + 3, 10, (20, 24, 32, 165));
                draw_text_5x7(pixmap, ix + 2, 2, &lbl, (210, 230, 255, 240));
            }
        }
        wx = wx.saturating_add(step_px as i32);
    }

    let mut wy = first_y;
    guards = 0;
    while wy <= last_y && guards < 256 {
        guards += 1;
        let (_, iy) = vp.world_to_image(vp.world_x_px, wy as f32);
        if iy >= 0 && iy < h {
            for x in 0..w {
                if x % 2 == 0 {
                    blend_pixel(pixmap, x, iy, (140, 180, 220, 75));
                }
            }
            let lbl = wy.to_string();
            let tw = measure_text_5x7(&lbl);
            if iy + 10 < h && iy > 12 {
                fill_rect_blend(pixmap, 1, iy + 1, tw + 3, iy + 10, (20, 24, 32, 165));
                draw_text_5x7(pixmap, 2, iy + 2, &lbl, (210, 230, 255, 240));
            }
        }
        wy = wy.saturating_add(step_px as i32);
    }
}

pub(crate) fn truncate_ascii(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in s.chars().take(max_chars) {
        if ch.is_ascii() && !ch.is_ascii_control() {
            out.push(ch);
        } else {
            out.push('?');
        }
    }
    out
}

#[inline]
pub(crate) fn blend_pixel(pixmap: &mut Pixmap, x: i32, y: i32, rgba: (u8, u8, u8, u8)) {
    let w = pixmap.width() as i32;
    let h = pixmap.height() as i32;
    if x < 0 || y < 0 || x >= w || y >= h || rgba.3 == 0 {
        return;
    }
    let idx = (y as usize) * (w as usize) + (x as usize);
    let dst = pixmap.pixels()[idx];
    let sa = u16::from(rgba.3);
    let inv_sa = 255 - sa;
    let sr = (u16::from(rgba.0) * sa + 127) / 255;
    let sg = (u16::from(rgba.1) * sa + 127) / 255;
    let sb = (u16::from(rgba.2) * sa + 127) / 255;

    let na = (sa + (u16::from(dst.alpha()) * inv_sa + 127) / 255).min(255) as u8;
    let nr = (sr + (u16::from(dst.red()) * inv_sa + 127) / 255).min(u16::from(na)) as u8;
    let ng = (sg + (u16::from(dst.green()) * inv_sa + 127) / 255).min(u16::from(na)) as u8;
    let nb = (sb + (u16::from(dst.blue()) * inv_sa + 127) / 255).min(u16::from(na)) as u8;

    if let Some(pm) = PremultipliedColorU8::from_rgba(nr, ng, nb, na) {
        pixmap.pixels_mut()[idx] = pm;
    }
}

pub(crate) fn fill_rect_blend(
    pixmap: &mut Pixmap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    rgba: (u8, u8, u8, u8),
) {
    let w = pixmap.width() as i32;
    let h = pixmap.height() as i32;
    let sx = x0.max(0);
    let sy = y0.max(0);
    let ex = x1.min(w);
    let ey = y1.min(h);
    for y in sy..ey {
        for x in sx..ex {
            blend_pixel(pixmap, x, y, rgba);
        }
    }
}

pub(crate) fn draw_rect_outline(
    pixmap: &mut Pixmap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    rgba: (u8, u8, u8, u8),
) {
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let rx1 = x1 - 1;
    let ry1 = y1 - 1;
    for x in x0..=rx1 {
        blend_pixel(pixmap, x, y0, rgba);
        blend_pixel(pixmap, x, ry1, rgba);
    }
    for y in (y0 + 1)..ry1 {
        blend_pixel(pixmap, x0, y, rgba);
        blend_pixel(pixmap, rx1, y, rgba);
    }
}

#[inline]
pub fn measure_text_5x7(text: &str) -> i32 {
    if text.is_empty() {
        0
    } else {
        (text.len() as i32) * 6 - 1
    }
}

pub fn draw_text_5x7(
    pixmap: &mut Pixmap,
    x: i32,
    y: i32,
    text: &str,
    rgba: (u8, u8, u8, u8),
) {
    let mut cx = x;
    for b in text.bytes() {
        let glyph = glyph_5x7(b);
        for (row_idx, &row_bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (row_bits & (1 << (4 - col))) != 0 {
                    blend_pixel(pixmap, cx + col, y + row_idx as i32, rgba);
                }
            }
        }
        cx += 6;
    }
}

/// Built-in zero-dependency crisp 5×7 bitmap font covering printable ASCII `0x20..=0x7E`.
fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch {
        b' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        b'"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        b'$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        b'&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        b'\'' => [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        b'*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        b'/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        b':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        b';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        b'<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        b'>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        b'?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        b'@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        b'\\' => [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        b'^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        b'`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        b'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        b'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        b'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        b'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        b'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        b'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        b'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        b'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        b'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        b'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        b'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        b'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        b'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        b'p' => [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        b'q' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        b'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        b's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        b't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        b'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        b'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        b'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        b'y' => [0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        b'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        b'{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        b'|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        b'~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        _ => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F],
    }
}
