//! Offscreen compositing effects: `ColorTransform`, all 14 SWF `BlendMode`s, and core SWF
//! surface filters (`Blur`, `DropShadow`, `Glow`, `Bevel`, `GradientGlow`, `GradientBevel`,
//! `Convolution`, and 4×5 `ColorMatrix`) using O(1)-per-pixel separable multi-pass box-Gaussian blur.

use crate::bitmap::premultiply_rgba;
use afdec_core::{ColorTransform, Rgba};
use afdec_swf::tag::{BlendMode as SwfBlendMode, SwfFilter};
use tiny_skia::{
    BlendMode as SkiaBlendMode, FilterQuality, Mask, Pixmap, PixmapPaint, PremultipliedColorU8,
    Transform,
};

/// Estimates the extra pixel margin required around a node's screen bounding box for `filters`.
pub fn estimate_filter_margin_px(filters: &[SwfFilter], scale: f32) -> i32 {
    let mut margin = 0.0f32;
    let s = scale.abs().max(0.1);
    for f in filters {
        match f {
            SwfFilter::Blur { blur_x, blur_y, .. } => {
                margin = margin.max(blur_x.to_f32().max(blur_y.to_f32()) * s);
            }
            SwfFilter::Glow { blur_x, blur_y, .. } => {
                margin = margin.max(blur_x.to_f32().max(blur_y.to_f32()) * s);
            }
            SwfFilter::DropShadow {
                blur_x,
                blur_y,
                distance,
                ..
            }
            | SwfFilter::Bevel {
                blur_x,
                blur_y,
                distance,
                ..
            }
            | SwfFilter::GradientGlow {
                blur_x,
                blur_y,
                distance,
                ..
            }
            | SwfFilter::GradientBevel {
                blur_x,
                blur_y,
                distance,
                ..
            } => {
                margin =
                    margin.max((blur_x.to_f32().max(blur_y.to_f32()) + distance.to_f32().abs()) * s);
            }
            SwfFilter::Convolution {
                matrix_x, matrix_y, ..
            } => {
                margin = margin.max(f32::from((*matrix_x).max(*matrix_y)) * 0.5);
            }
            SwfFilter::ColorMatrix { .. } => {}
        }
    }
    (margin.ceil() as i32).clamp(0, 128)
}

/// Concatenates parent and child SWF `ColorTransform`s (`parent(child(c))`).
#[inline]
pub fn concat_color_transform(parent: ColorTransform, child: ColorTransform) -> ColorTransform {
    if parent == ColorTransform::IDENTITY {
        return child;
    }
    if child == ColorTransform::IDENTITY {
        return parent;
    }
    let mul = |a: i16, b: i16| -> i16 {
        ((i32::from(a) * i32::from(b)) >> 8).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    };
    let add = |pm: i16, ca: i16, pa: i16| -> i16 {
        (((i32::from(pm) * i32::from(ca)) >> 8) + i32::from(pa))
            .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    };
    ColorTransform {
        r_mult: mul(parent.r_mult, child.r_mult),
        g_mult: mul(parent.g_mult, child.g_mult),
        b_mult: mul(parent.b_mult, child.b_mult),
        a_mult: mul(parent.a_mult, child.a_mult),
        r_add: add(parent.r_mult, child.r_add, parent.r_add),
        g_add: add(parent.g_mult, child.g_add, parent.g_add),
        b_add: add(parent.b_mult, child.b_add, parent.b_add),
        a_add: add(parent.a_mult, child.a_add, parent.a_add),
    }
}

/// Applies a SWF `ColorTransform` in-place to every non-empty pixel of a premultiplied [`Pixmap`].
pub fn apply_color_transform_pixmap(pixmap: &mut Pixmap, cx: ColorTransform) {
    if cx == ColorTransform::IDENTITY {
        return;
    }
    for px in pixmap.pixels_mut() {
        if px.alpha() == 0 && cx.a_add <= 0 {
            continue;
        }
        let straight = px.demultiply();
        let out = cx.apply(Rgba::new(
            straight.red(),
            straight.green(),
            straight.blue(),
            straight.alpha(),
        ));
        *px = premultiply_rgba(out.r, out.g, out.b, out.a);
    }
}

/// Applies an ordered list of SWF surface filters in-place on `pixmap`.
pub fn apply_swf_filters(pixmap: &mut Pixmap, filters: &[SwfFilter], scale: f32) {
    let s = scale.abs().max(0.1);
    for filter in filters {
        match filter {
            SwfFilter::Blur {
                blur_x,
                blur_y,
                flags,
            } => {
                let rx = blur_radius(blur_x.to_f32() * s);
                let ry = blur_radius(blur_y.to_f32() * s);
                let passes = ((flags >> 3) as usize).clamp(1, 3);
                box_blur_rgba(pixmap, rx, ry, passes);
            }
            SwfFilter::Glow {
                color,
                blur_x,
                blur_y,
                strength,
                flags,
            } => {
                let rx = blur_radius(blur_x.to_f32() * s);
                let ry = blur_radius(blur_y.to_f32() * s);
                let passes = ((flags & 0x1F) as usize).clamp(1, 3);
                apply_shadow_or_glow(
                    pixmap,
                    *color,
                    rx,
                    ry,
                    0,
                    0,
                    strength.to_f32(),
                    (flags & 0x80) != 0,
                    (flags & 0x40) != 0,
                    (flags & 0x20) != 0,
                    passes,
                );
            }
            SwfFilter::DropShadow {
                color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => {
                let rx = blur_radius(blur_x.to_f32() * s);
                let ry = blur_radius(blur_y.to_f32() * s);
                let rad = angle.to_f32();
                let dist = distance.to_f32() * s;
                let dx = (rad.cos() * dist).round() as i32;
                let dy = (rad.sin() * dist).round() as i32;
                let passes = ((flags & 0x1F) as usize).clamp(1, 3);
                apply_shadow_or_glow(
                    pixmap,
                    *color,
                    rx,
                    ry,
                    dx,
                    dy,
                    strength.to_f32(),
                    (flags & 0x80) != 0,
                    (flags & 0x40) != 0,
                    (flags & 0x20) != 0,
                    passes,
                );
            }
            SwfFilter::Bevel {
                shadow_color,
                highlight_color,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => {
                let rx = blur_radius(blur_x.to_f32() * s);
                let ry = blur_radius(blur_y.to_f32() * s);
                let rad = angle.to_f32();
                let dist = distance.to_f32() * s;
                let dx = (rad.cos() * dist).round() as i32;
                let dy = (rad.sin() * dist).round() as i32;
                let passes = ((flags & 0x0F) as usize).clamp(1, 3);
                let inner = (flags & 0x80) != 0;
                let knockout = (flags & 0x40) != 0;
                let composite_source = (flags & 0x20) != 0;
                let on_top = (flags & 0x10) != 0;
                apply_bevel(
                    pixmap,
                    *shadow_color,
                    *highlight_color,
                    rx,
                    ry,
                    dx,
                    dy,
                    strength.to_f32(),
                    inner,
                    knockout,
                    composite_source,
                    on_top,
                    passes,
                );
            }
            SwfFilter::GradientGlow {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => {
                if !colors.is_empty() {
                    let rx = blur_radius(blur_x.to_f32() * s);
                    let ry = blur_radius(blur_y.to_f32() * s);
                    let rad = angle.to_f32();
                    let dist = distance.to_f32() * s;
                    let dx = (rad.cos() * dist).round() as i32;
                    let dy = (rad.sin() * dist).round() as i32;
                    let passes = ((flags & 0x0F) as usize).clamp(1, 3);
                    let lut = build_gradient_filter_lut(colors, ratios);
                    apply_gradient_glow(
                        pixmap,
                        &lut,
                        rx,
                        ry,
                        dx,
                        dy,
                        strength.to_f32(),
                        (flags & 0x80) != 0,
                        (flags & 0x40) != 0,
                        (flags & 0x20) != 0,
                        (flags & 0x10) != 0,
                        passes,
                    );
                }
            }
            SwfFilter::GradientBevel {
                colors,
                ratios,
                blur_x,
                blur_y,
                angle,
                distance,
                strength,
                flags,
            } => {
                if !colors.is_empty() {
                    let rx = blur_radius(blur_x.to_f32() * s);
                    let ry = blur_radius(blur_y.to_f32() * s);
                    let rad = angle.to_f32();
                    let dist = distance.to_f32() * s;
                    let dx = (rad.cos() * dist).round() as i32;
                    let dy = (rad.sin() * dist).round() as i32;
                    let passes = ((flags & 0x0F) as usize).clamp(1, 3);
                    let lut = build_gradient_filter_lut(colors, ratios);
                    apply_gradient_bevel(
                        pixmap,
                        &lut,
                        rx,
                        ry,
                        dx,
                        dy,
                        strength.to_f32(),
                        (flags & 0x80) != 0,
                        (flags & 0x40) != 0,
                        (flags & 0x20) != 0,
                        (flags & 0x10) != 0,
                        passes,
                    );
                }
            }
            SwfFilter::ColorMatrix { matrix_bits } => {
                let mut m = [0.0f32; 20];
                for (dst, &bits) in m.iter_mut().zip(matrix_bits.iter()) {
                    *dst = f32::from_bits(bits);
                }
                apply_color_matrix(pixmap, &m);
            }
            SwfFilter::Convolution {
                matrix_x,
                matrix_y,
                divisor_bits,
                bias_bits,
                matrix_bits,
                default_color,
                flags,
            } => {
                apply_convolution(
                    pixmap,
                    usize::from(*matrix_x),
                    usize::from(*matrix_y),
                    f32::from_bits(*divisor_bits),
                    f32::from_bits(*bias_bits),
                    matrix_bits,
                    *default_color,
                    (flags & 0x02) != 0,
                    (flags & 0x01) != 0,
                );
            }
        }
    }
}

#[inline]
fn blur_radius(blur_px: f32) -> usize {
    if blur_px <= 1.0 {
        0
    } else {
        (((blur_px - 1.0) * 0.5).ceil() as usize).min(64)
    }
}

/// O(W * H) separable horizontal + vertical sliding-window box blur on premultiplied RGBA8.
fn box_blur_rgba(pixmap: &mut Pixmap, rx: usize, ry: usize, passes: usize) {
    if rx == 0 && ry == 0 {
        return;
    }
    let w = pixmap.width() as usize;
    let h = pixmap.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    let mut tmp = vec![0u8; w * h * 4];
    let data = pixmap.data_mut();

    for _ in 0..passes {
        if rx > 0 {
            let win = (rx * 2 + 1) as u32;
            let half = win / 2;
            for y in 0..h {
                let row = y * w * 4;
                let mut acc = [0u32; 4];
                // Initialize window centered at x = 0 (out-of-bounds pixels are transparent 0)
                for kx in 0..=rx.min(w - 1) {
                    let o = row + kx * 4;
                    acc[0] += u32::from(data[o]);
                    acc[1] += u32::from(data[o + 1]);
                    acc[2] += u32::from(data[o + 2]);
                    acc[3] += u32::from(data[o + 3]);
                }
                for x in 0..w {
                    let dst = row + x * 4;
                    tmp[dst] = ((acc[0] + half) / win).min(255) as u8;
                    tmp[dst + 1] = ((acc[1] + half) / win).min(255) as u8;
                    tmp[dst + 2] = ((acc[2] + half) / win).min(255) as u8;
                    tmp[dst + 3] = ((acc[3] + half) / win).min(255) as u8;

                    if x >= rx {
                        let rem = row + (x - rx) * 4;
                        acc[0] -= u32::from(data[rem]);
                        acc[1] -= u32::from(data[rem + 1]);
                        acc[2] -= u32::from(data[rem + 2]);
                        acc[3] -= u32::from(data[rem + 3]);
                    }
                    let add_x = x + rx + 1;
                    if add_x < w {
                        let add = row + add_x * 4;
                        acc[0] += u32::from(data[add]);
                        acc[1] += u32::from(data[add + 1]);
                        acc[2] += u32::from(data[add + 2]);
                        acc[3] += u32::from(data[add + 3]);
                    }
                }
            }
            data.copy_from_slice(&tmp);
        }

        if ry > 0 {
            let win = (ry * 2 + 1) as u32;
            let half = win / 2;
            for x in 0..w {
                let mut acc = [0u32; 4];
                for ky in 0..=ry.min(h - 1) {
                    let o = (ky * w + x) * 4;
                    acc[0] += u32::from(data[o]);
                    acc[1] += u32::from(data[o + 1]);
                    acc[2] += u32::from(data[o + 2]);
                    acc[3] += u32::from(data[o + 3]);
                }
                for y in 0..h {
                    let dst = (y * w + x) * 4;
                    tmp[dst] = ((acc[0] + half) / win).min(255) as u8;
                    tmp[dst + 1] = ((acc[1] + half) / win).min(255) as u8;
                    tmp[dst + 2] = ((acc[2] + half) / win).min(255) as u8;
                    tmp[dst + 3] = ((acc[3] + half) / win).min(255) as u8;

                    if y >= ry {
                        let rem = ((y - ry) * w + x) * 4;
                        acc[0] -= u32::from(data[rem]);
                        acc[1] -= u32::from(data[rem + 1]);
                        acc[2] -= u32::from(data[rem + 2]);
                        acc[3] -= u32::from(data[rem + 3]);
                    }
                    let add_y = y + ry + 1;
                    if add_y < h {
                        let add = (add_y * w + x) * 4;
                        acc[0] += u32::from(data[add]);
                        acc[1] += u32::from(data[add + 1]);
                        acc[2] += u32::from(data[add + 2]);
                        acc[3] += u32::from(data[add + 3]);
                    }
                }
            }
            data.copy_from_slice(&tmp);
        }
    }
}

/// O(W * H) 1-channel separable sliding-window alpha blur used by `DropShadow` & `Glow`.
fn box_blur_alpha(buf: &mut [u8], w: usize, h: usize, rx: usize, ry: usize, passes: usize) {
    if (rx == 0 && ry == 0) || w == 0 || h == 0 {
        return;
    }
    let mut tmp = vec![0u8; w * h];
    for _ in 0..passes {
        if rx > 0 {
            let win = (rx * 2 + 1) as u32;
            let half = win / 2;
            for y in 0..h {
                let row = y * w;
                let mut acc = 0u32;
                for kx in 0..=rx.min(w - 1) {
                    acc += u32::from(buf[row + kx]);
                }
                for x in 0..w {
                    tmp[row + x] = ((acc + half) / win).min(255) as u8;
                    if x >= rx {
                        acc -= u32::from(buf[row + x - rx]);
                    }
                    let ax = x + rx + 1;
                    if ax < w {
                        acc += u32::from(buf[row + ax]);
                    }
                }
            }
            buf.copy_from_slice(&tmp);
        }
        if ry > 0 {
            let win = (ry * 2 + 1) as u32;
            let half = win / 2;
            for x in 0..w {
                let mut acc = 0u32;
                for ky in 0..=ry.min(h - 1) {
                    acc += u32::from(buf[ky * w + x]);
                }
                for y in 0..h {
                    tmp[y * w + x] = ((acc + half) / win).min(255) as u8;
                    if y >= ry {
                        acc -= u32::from(buf[(y - ry) * w + x]);
                    }
                    let ay = y + ry + 1;
                    if ay < h {
                        acc += u32::from(buf[ay * w + x]);
                    }
                }
            }
            buf.copy_from_slice(&tmp);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_shadow_or_glow(
    pixmap: &mut Pixmap,
    color: Rgba,
    rx: usize,
    ry: usize,
    dx: i32,
    dy: i32,
    strength: f32,
    inner: bool,
    knockout: bool,
    composite_source: bool,
    passes: usize,
) {
    let w = pixmap.width() as usize;
    let h = pixmap.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    let src_pixels: Vec<PremultipliedColorU8> = pixmap.pixels().to_vec();
    let mut alpha = vec![if inner { 255u8 } else { 0u8 }; w * h];

    for y in 0..h {
        let sy = y as i32 - dy;
        if sy < 0 || sy >= h as i32 {
            continue;
        }
        for x in 0..w {
            let sx = x as i32 - dx;
            if sx < 0 || sx >= w as i32 {
                continue;
            }
            let sa = src_pixels[sy as usize * w + sx as usize].alpha();
            alpha[y * w + x] = if inner { 255 - sa } else { sa };
        }
    }

    box_blur_alpha(&mut alpha, w, h, rx, ry, passes);

    let str_scale = strength.max(0.0);
    let dst_pixels = pixmap.pixels_mut();

    for i in 0..(w * h) {
        let src = src_pixels[i];
        let sa = src.alpha();
        let a_blur = (f32::from(alpha[i]) * str_scale).round().clamp(0.0, 255.0) as u8;
        let eff_a = ((u16::from(a_blur) * u16::from(color.a) + 127) / 255) as u8;
        let sh = premultiply_rgba(color.r, color.g, color.b, eff_a);

        let out = if inner {
            // Clip shadow inside source alpha
            let sh_clipped = scale_premul(sh, sa);
            if knockout || !composite_source {
                sh_clipped
            } else {
                // Inner shadow drawn OVER source
                source_over_premul(sh_clipped, src)
            }
        } else if knockout {
            // Outer knockout: shadow outside source only
            scale_premul(sh, 255 - sa)
        } else if !composite_source {
            sh
        } else {
            // Standard outer shadow: source drawn OVER shadow
            source_over_premul(src, sh)
        };
        dst_pixels[i] = out;
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_bevel(
    pixmap: &mut Pixmap,
    shadow_color: Rgba,
    highlight_color: Rgba,
    rx: usize,
    ry: usize,
    dx: i32,
    dy: i32,
    strength: f32,
    inner: bool,
    knockout: bool,
    composite_source: bool,
    on_top: bool,
    passes: usize,
) {
    let w = pixmap.width() as usize;
    let h = pixmap.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    let src_pixels: Vec<PremultipliedColorU8> = pixmap.pixels().to_vec();
    let mut sh_alpha = vec![if inner { 255u8 } else { 0u8 }; w * h];
    let mut hi_alpha = vec![if inner { 255u8 } else { 0u8 }; w * h];

    for y in 0..h {
        for x in 0..w {
            let sx = x as i32 - dx;
            let sy = y as i32 - dy;
            if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                let sa = src_pixels[sy as usize * w + sx as usize].alpha();
                sh_alpha[y * w + x] = if inner { 255 - sa } else { sa };
            }
            let hx = x as i32 + dx;
            let hy = y as i32 + dy;
            if hx >= 0 && hx < w as i32 && hy >= 0 && hy < h as i32 {
                let sa = src_pixels[hy as usize * w + hx as usize].alpha();
                hi_alpha[y * w + x] = if inner { 255 - sa } else { sa };
            }
        }
    }

    box_blur_alpha(&mut sh_alpha, w, h, rx, ry, passes);
    box_blur_alpha(&mut hi_alpha, w, h, rx, ry, passes);

    let str_scale = strength.max(0.0);
    let dst_pixels = pixmap.pixels_mut();

    for i in 0..(w * h) {
        let src = src_pixels[i];
        let sa = src.alpha();

        // Differential bevel difference (prevents shadow & highlight cancelling to mud)
        let s_raw = f32::from(sh_alpha[i]);
        let h_raw = f32::from(hi_alpha[i]);
        let s_net = ((s_raw - h_raw).max(0.0) * str_scale).round().clamp(0.0, 255.0) as u8;
        let h_net = ((h_raw - s_raw).max(0.0) * str_scale).round().clamp(0.0, 255.0) as u8;

        let s_eff = ((u16::from(s_net) * u16::from(shadow_color.a) + 127) / 255) as u8;
        let h_eff = ((u16::from(h_net) * u16::from(highlight_color.a) + 127) / 255) as u8;

        let sh_pm = premultiply_rgba(shadow_color.r, shadow_color.g, shadow_color.b, s_eff);
        let hi_pm = premultiply_rgba(
            highlight_color.r,
            highlight_color.g,
            highlight_color.b,
            h_eff,
        );
        let bevel = source_over_premul(hi_pm, sh_pm);

        let base = if knockout || !composite_source {
            PremultipliedColorU8::TRANSPARENT
        } else {
            src
        };

        dst_pixels[i] = if on_top {
            source_over_premul(bevel, base)
        } else if inner {
            let clipped = scale_premul(bevel, sa);
            source_over_premul(clipped, base)
        } else {
            let outer = if knockout {
                scale_premul(bevel, 255 - sa)
            } else {
                bevel
            };
            source_over_premul(base, outer)
        };
    }
}

fn build_gradient_filter_lut(colors: &[Rgba], ratios: &[u8]) -> [PremultipliedColorU8; 256] {
    let mut lut = [PremultipliedColorU8::TRANSPARENT; 256];
    let n = colors.len().min(ratios.len());
    if n == 0 {
        if let Some(&c) = colors.first() {
            let pm = premultiply_rgba(c.r, c.g, c.b, c.a);
            lut.fill(pm);
        }
        return lut;
    }
    let mut stops: Vec<(u8, Rgba)> = (0..n).map(|i| (ratios[i], colors[i])).collect();
    stops.sort_by_key(|s| s.0);

    for idx in 0..=255u8 {
        let rgba = if idx <= stops[0].0 {
            stops[0].1
        } else if idx >= stops[stops.len() - 1].0 {
            stops[stops.len() - 1].1
        } else {
            let mut seg = 0usize;
            while seg + 1 < stops.len() && stops[seg + 1].0 < idx {
                seg += 1;
            }
            let (r0, c0) = stops[seg];
            let (r1, c1) = stops[seg + 1];
            if r1 <= r0 {
                c1
            } else {
                let t = f32::from(idx - r0) / f32::from(r1 - r0);
                let lerp = |a: u8, b: u8| -> u8 {
                    (f32::from(a) + (f32::from(b) - f32::from(a)) * t)
                        .round()
                        .clamp(0.0, 255.0) as u8
                };
                Rgba::new(
                    lerp(c0.r, c1.r),
                    lerp(c0.g, c1.g),
                    lerp(c0.b, c1.b),
                    lerp(c0.a, c1.a),
                )
            }
        };
        lut[usize::from(idx)] = premultiply_rgba(rgba.r, rgba.g, rgba.b, rgba.a);
    }
    lut
}

#[allow(clippy::too_many_arguments)]
fn apply_gradient_glow(
    pixmap: &mut Pixmap,
    lut: &[PremultipliedColorU8; 256],
    rx: usize,
    ry: usize,
    dx: i32,
    dy: i32,
    strength: f32,
    inner: bool,
    knockout: bool,
    composite_source: bool,
    on_top: bool,
    passes: usize,
) {
    let w = pixmap.width() as usize;
    let h = pixmap.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    let src_pixels: Vec<PremultipliedColorU8> = pixmap.pixels().to_vec();
    let mut alpha = vec![if inner { 255u8 } else { 0u8 }; w * h];

    for y in 0..h {
        let sy = y as i32 - dy;
        if sy < 0 || sy >= h as i32 {
            continue;
        }
        for x in 0..w {
            let sx = x as i32 - dx;
            if sx < 0 || sx >= w as i32 {
                continue;
            }
            let sa = src_pixels[sy as usize * w + sx as usize].alpha();
            alpha[y * w + x] = if inner { 255 - sa } else { sa };
        }
    }

    box_blur_alpha(&mut alpha, w, h, rx, ry, passes);

    let str_scale = strength.max(0.0);
    let dst_pixels = pixmap.pixels_mut();
    for i in 0..(w * h) {
        let src = src_pixels[i];
        let sa = src.alpha();
        let ramp_idx = (f32::from(alpha[i]) * str_scale).round().clamp(0.0, 255.0) as usize;
        let glow = lut[ramp_idx];
        let base = if knockout || !composite_source {
            PremultipliedColorU8::TRANSPARENT
        } else {
            src
        };

        dst_pixels[i] = if on_top {
            source_over_premul(glow, base)
        } else if inner {
            let clipped = scale_premul(glow, sa);
            source_over_premul(clipped, base)
        } else {
            let outer = if knockout {
                scale_premul(glow, 255 - sa)
            } else {
                glow
            };
            source_over_premul(base, outer)
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_gradient_bevel(
    pixmap: &mut Pixmap,
    lut: &[PremultipliedColorU8; 256],
    rx: usize,
    ry: usize,
    dx: i32,
    dy: i32,
    strength: f32,
    inner: bool,
    knockout: bool,
    composite_source: bool,
    on_top: bool,
    passes: usize,
) {
    let w = pixmap.width() as usize;
    let h = pixmap.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    let src_pixels: Vec<PremultipliedColorU8> = pixmap.pixels().to_vec();
    let mut sh_alpha = vec![if inner { 255u8 } else { 0u8 }; w * h];
    let mut hi_alpha = vec![if inner { 255u8 } else { 0u8 }; w * h];

    for y in 0..h {
        for x in 0..w {
            let sx = x as i32 - dx;
            let sy = y as i32 - dy;
            if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                let sa = src_pixels[sy as usize * w + sx as usize].alpha();
                sh_alpha[y * w + x] = if inner { 255 - sa } else { sa };
            }
            let hx = x as i32 + dx;
            let hy = y as i32 + dy;
            if hx >= 0 && hx < w as i32 && hy >= 0 && hy < h as i32 {
                let sa = src_pixels[hy as usize * w + hx as usize].alpha();
                hi_alpha[y * w + x] = if inner { 255 - sa } else { sa };
            }
        }
    }

    box_blur_alpha(&mut sh_alpha, w, h, rx, ry, passes);
    box_blur_alpha(&mut hi_alpha, w, h, rx, ry, passes);

    let str_scale = strength.max(0.0);
    let dst_pixels = pixmap.pixels_mut();
    for i in 0..(w * h) {
        let src = src_pixels[i];
        let sa = src.alpha();
        let diff = (f32::from(hi_alpha[i]) - f32::from(sh_alpha[i])) * str_scale * 0.5;
        let ramp_idx = (128.0 + diff).round().clamp(0.0, 255.0) as usize;
        let bevel = lut[ramp_idx];
        let base = if knockout || !composite_source {
            PremultipliedColorU8::TRANSPARENT
        } else {
            src
        };

        dst_pixels[i] = if on_top {
            source_over_premul(bevel, base)
        } else if inner {
            let clipped = scale_premul(bevel, sa);
            source_over_premul(clipped, base)
        } else {
            let outer = if knockout {
                scale_premul(bevel, 255 - sa)
            } else {
                bevel
            };
            source_over_premul(base, outer)
        };
    }
}

#[inline]
fn scale_premul(c: PremultipliedColorU8, factor: u8) -> PremultipliedColorU8 {
    let f = u16::from(factor);
    let r = ((u16::from(c.red()) * f + 127) / 255) as u8;
    let g = ((u16::from(c.green()) * f + 127) / 255) as u8;
    let b = ((u16::from(c.blue()) * f + 127) / 255) as u8;
    let a = ((u16::from(c.alpha()) * f + 127) / 255) as u8;
    PremultipliedColorU8::from_rgba(r.min(a), g.min(a), b.min(a), a)
        .unwrap_or(PremultipliedColorU8::TRANSPARENT)
}

#[inline]
fn source_over_premul(src: PremultipliedColorU8, dst: PremultipliedColorU8) -> PremultipliedColorU8 {
    let inv_sa = u16::from(255 - src.alpha());
    let blend = |s: u8, d: u8| -> u8 {
        (u16::from(s) + ((u16::from(d) * inv_sa + 127) / 255)).min(255) as u8
    };
    let a = blend(src.alpha(), dst.alpha());
    let r = blend(src.red(), dst.red()).min(a);
    let g = blend(src.green(), dst.green()).min(a);
    let b = blend(src.blue(), dst.blue()).min(a);
    PremultipliedColorU8::from_rgba(r, g, b, a).unwrap_or(PremultipliedColorU8::TRANSPARENT)
}

fn apply_color_matrix(pixmap: &mut Pixmap, m: &[f32; 20]) {
    let has_alpha_bias = m[19].abs() > 0.5;
    for px in pixmap.pixels_mut() {
        if px.alpha() == 0 && !has_alpha_bias {
            continue;
        }
        let s = px.demultiply();
        let (r, g, b, a) = (
            f32::from(s.red()),
            f32::from(s.green()),
            f32::from(s.blue()),
            f32::from(s.alpha()),
        );
        let nr = (m[0] * r + m[1] * g + m[2] * b + m[3] * a + m[4])
            .round()
            .clamp(0.0, 255.0) as u8;
        let ng = (m[5] * r + m[6] * g + m[7] * b + m[8] * a + m[9])
            .round()
            .clamp(0.0, 255.0) as u8;
        let nb = (m[10] * r + m[11] * g + m[12] * b + m[13] * a + m[14])
            .round()
            .clamp(0.0, 255.0) as u8;
        let na = (m[15] * r + m[16] * g + m[17] * b + m[18] * a + m[19])
            .round()
            .clamp(0.0, 255.0) as u8;
        *px = premultiply_rgba(nr, ng, nb, na);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_convolution(
    pixmap: &mut Pixmap,
    mx: usize,
    my: usize,
    divisor: f32,
    bias: f32,
    matrix_bits: &[u32],
    default_color: Rgba,
    clamp_edge: bool,
    preserve_alpha: bool,
) {
    if mx == 0 || my == 0 || matrix_bits.len() != mx * my {
        return;
    }
    let w = pixmap.width() as usize;
    let h = pixmap.height() as usize;
    let inv_div = if divisor.abs() > 1e-6 {
        1.0 / divisor
    } else {
        1.0
    };
    let kernel: Vec<f32> = matrix_bits.iter().map(|&b| f32::from_bits(b)).collect();
    let src: Vec<PremultipliedColorU8> = pixmap.pixels().to_vec();
    let half_x = (mx / 2) as i32;
    let half_y = (my / 2) as i32;
    let dst = pixmap.pixels_mut();

    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for ky in 0..my {
                let sy = y as i32 + ky as i32 - half_y;
                for kx in 0..mx {
                    let sx = x as i32 + kx as i32 - half_x;
                    let weight = kernel[ky * mx + kx];
                    if weight == 0.0 {
                        continue;
                    }
                    let (r, g, b, a) = if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                        let s = src[sy as usize * w + sx as usize].demultiply();
                        (s.red(), s.green(), s.blue(), s.alpha())
                    } else if clamp_edge {
                        let cx = sx.clamp(0, w as i32 - 1) as usize;
                        let cy = sy.clamp(0, h as i32 - 1) as usize;
                        let s = src[cy * w + cx].demultiply();
                        (s.red(), s.green(), s.blue(), s.alpha())
                    } else {
                        (
                            default_color.r,
                            default_color.g,
                            default_color.b,
                            default_color.a,
                        )
                    };
                    acc[0] += f32::from(r) * weight;
                    acc[1] += f32::from(g) * weight;
                    acc[2] += f32::from(b) * weight;
                    acc[3] += f32::from(a) * weight;
                }
            }
            let orig_a = src[y * w + x].alpha();
            let nr = (acc[0] * inv_div + bias).round().clamp(0.0, 255.0) as u8;
            let ng = (acc[1] * inv_div + bias).round().clamp(0.0, 255.0) as u8;
            let nb = (acc[2] * inv_div + bias).round().clamp(0.0, 255.0) as u8;
            let na = if preserve_alpha {
                orig_a
            } else {
                (acc[3] * inv_div + bias).round().clamp(0.0, 255.0) as u8
            };
            dst[y * w + x] = premultiply_rgba(nr, ng, nb, na);
        }
    }
}

/// Maps SWF `BlendMode` to `tiny_skia::BlendMode` (returns `None` for custom `Subtract` / `Invert`).
#[inline]
pub fn map_blend_mode(bm: SwfBlendMode) -> Option<SkiaBlendMode> {
    match bm {
        SwfBlendMode::Normal | SwfBlendMode::Layer | SwfBlendMode::Raw(_) => {
            Some(SkiaBlendMode::SourceOver)
        }
        SwfBlendMode::Multiply => Some(SkiaBlendMode::Multiply),
        SwfBlendMode::Screen => Some(SkiaBlendMode::Screen),
        SwfBlendMode::Lighten => Some(SkiaBlendMode::Lighten),
        SwfBlendMode::Darken => Some(SkiaBlendMode::Darken),
        SwfBlendMode::Difference => Some(SkiaBlendMode::Difference),
        SwfBlendMode::Add => Some(SkiaBlendMode::Plus),
        SwfBlendMode::Overlay => Some(SkiaBlendMode::Overlay),
        SwfBlendMode::Hardlight => Some(SkiaBlendMode::HardLight),
        SwfBlendMode::Alpha => Some(SkiaBlendMode::DestinationIn),
        SwfBlendMode::Erase => Some(SkiaBlendMode::DestinationOut),
        SwfBlendMode::Subtract | SwfBlendMode::Invert => None,
    }
}

/// Composites `src` onto `dst` at `(dst_x, dst_y)` applying any of the 14 SWF `BlendMode`s + `mask`.
pub fn composite_pixmap(
    dst: &mut Pixmap,
    dst_x: i32,
    dst_y: i32,
    src: &Pixmap,
    blend_mode: SwfBlendMode,
    mask: Option<&Mask>,
) {
    if let Some(skia_bm) = map_blend_mode(blend_mode) {
        let paint = PixmapPaint {
            opacity: 1.0,
            blend_mode: skia_bm,
            quality: FilterQuality::Nearest,
        };
        dst.draw_pixmap(dst_x, dst_y, src.as_ref(), &paint, Transform::identity(), mask);
        return;
    }

    // Custom Flash Subtract / Invert per-pixel compositing
    let dw = dst.width() as i32;
    let dh = dst.height() as i32;
    let sw = src.width() as i32;
    let sh = src.height() as i32;
    let mask_data = mask.map(|m| m.data());
    let src_px = src.pixels();
    let dst_px = dst.pixels_mut();

    for sy in 0..sh {
        let dy = dst_y + sy;
        if dy < 0 || dy >= dh {
            continue;
        }
        for sx in 0..sw {
            let dx = dst_x + sx;
            if dx < 0 || dx >= dw {
                continue;
            }
            let mut sp = src_px[(sy * sw + sx) as usize];
            if sp.alpha() == 0 {
                continue;
            }
            let di = (dy * dw + dx) as usize;
            if let Some(md) = mask_data {
                let ma = md[di];
                if ma == 0 {
                    continue;
                }
                if ma < 255 {
                    sp = scale_premul(sp, ma);
                }
            }
            let dp = dst_px[di];
            dst_px[di] = match blend_mode {
                SwfBlendMode::Subtract => {
                    let da = u16::from(dp.alpha());
                    let sub_r = ((u16::from(sp.red()) * da + 127) / 255) as u8;
                    let sub_g = ((u16::from(sp.green()) * da + 127) / 255) as u8;
                    let sub_b = ((u16::from(sp.blue()) * da + 127) / 255) as u8;
                    let nr = dp.red().saturating_sub(sub_r);
                    let ng = dp.green().saturating_sub(sub_g);
                    let nb = dp.blue().saturating_sub(sub_b);
                    let na = dp.alpha();
                    PremultipliedColorU8::from_rgba(nr.min(na), ng.min(na), nb.min(na), na)
                        .unwrap_or(dp)
                }
                SwfBlendMode::Invert => {
                    let sa = u16::from(sp.alpha());
                    let inv_sa = 255 - sa;
                    let da = u16::from(dp.alpha());
                    let inv_ch = |dc: u8| -> u8 {
                        let d_inv = da.saturating_sub(u16::from(dc));
                        (((sa * d_inv + inv_sa * u16::from(dc)) + 127) / 255).min(da) as u8
                    };
                    let na = dp.alpha();
                    PremultipliedColorU8::from_rgba(
                        inv_ch(dp.red()),
                        inv_ch(dp.green()),
                        inv_ch(dp.blue()),
                        na,
                    )
                    .unwrap_or(dp)
                }
                _ => dp,
            };
        }
    }
}
