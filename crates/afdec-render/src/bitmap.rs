//! Complete SWF bitmap decoder supporting all 6 SWF bitmap tag formats into premultiplied
//! `tiny_skia::Pixmap` buffers:
//! - `JPEGTables(8)` + `DefineBits(6)` (including Flash `FF D9 FF D8` marker sanitization);
//! - `DefineBitsJPEG2(21)` (JPEG, embedded PNG, or embedded GIF87a/89a);
//! - `DefineBitsJPEG3(35)` & `DefineBitsJPEG4(90)` (JPEG/PNG/GIF + Zlib alpha channel merge);
//! - `DefineBitsLossless(20)` & `DefineBitsLossless2(36)` (format 3 indexed palette with 4-byte
//!   row alignment, format 4 big-endian PIX15 with 4-byte alignment, format 5 PIX24 & ARGB32).

use afdec_core::{CharacterId, MovieId};
use afdec_graph::MovieSnapshot;
use afdec_swf::tag::DefineBitsLosslessTag;
use afdec_swf::{decompress_zlib_payload, TagPayload, TypedTag};
use rustc_hash::FxHashMap;
use std::io::Cursor;
use std::sync::Arc;
use tiny_skia::{IntSize, Pixmap, PremultipliedColorU8};

/// Per-renderer decoded bitmap cache keyed by `(MovieId, CharacterId)`.
#[derive(Debug, Default)]
pub struct BitmapCache {
    decoded: FxHashMap<(MovieId, CharacterId), Option<Arc<Pixmap>>>,
}

impl BitmapCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns or lazily decodes the bitmap `char_id` from `movie`.
    pub fn get_or_decode(
        &mut self,
        movie: &MovieSnapshot,
        char_id: CharacterId,
    ) -> Option<Arc<Pixmap>> {
        let key = (movie.movie_id, char_id);
        if let Some(cached) = self.decoded.get(&key) {
            return cached.clone();
        }
        let pix = decode_movie_bitmap(movie, char_id).map(Arc::new);
        self.decoded.insert(key, pix.clone());
        pix
    }

    /// Returns exact resident heap bytes of all cached decoded bitmaps and map buckets.
    pub fn resident_bytes(&self) -> usize {
        if self.decoded.capacity() == 0 {
            return 0;
        }
        let table_bytes =
            self.decoded.capacity() * std::mem::size_of::<((MovieId, CharacterId), Option<Arc<Pixmap>>)>();
        let pixel_bytes: usize = self
            .decoded
            .values()
            .flatten()
            .map(|pix| std::mem::size_of::<Pixmap>() + pix.data().len())
            .sum();
        table_bytes + pixel_bytes
    }

    /// Evicts cached bitmaps belonging to `movie_id`.
    pub fn invalidate_movie(&mut self, movie_id: MovieId) {
        self.decoded.retain(|&(mid, _), _| mid != movie_id);
        if self.decoded.is_empty() {
            self.decoded = FxHashMap::default();
        }
    }
}

/// Decodes any SWF bitmap character (`DefineBits*` / `DefineBitsLossless*`) from `movie`.
pub fn decode_movie_bitmap(movie: &MovieSnapshot, char_id: CharacterId) -> Option<Pixmap> {
    let entry = movie.symbols.get(&char_id)?;
    let slot = movie.container.tags.get(entry.tag_index)?;
    let raw = movie.container.raw.as_slice();

    let TagPayload::Parsed(ref typed) = slot.payload else {
        return None;
    };

    match &**typed {
        TypedTag::DefineBits(b) => {
            let tables = find_jpeg_tables(movie);
            decode_jpeg_or_image(tables, b.jpeg_data.as_slice(raw), None)
        }
        TypedTag::DefineBitsJpeg2(b) => {
            decode_jpeg_or_image(None, b.image_data.as_slice(raw), None)
        }
        TypedTag::DefineBitsJpeg3(b) => {
            let alpha = b.bitmap_alpha_data.as_slice(raw);
            decode_jpeg_or_image(
                None,
                b.image_data.as_slice(raw),
                (!alpha.is_empty()).then_some(alpha),
            )
        }
        TypedTag::DefineBitsJpeg4(b) => {
            let alpha = b.bitmap_alpha_data.as_slice(raw);
            decode_jpeg_or_image(
                None,
                b.image_data.as_slice(raw),
                (!alpha.is_empty()).then_some(alpha),
            )
        }
        TypedTag::DefineBitsLossless(b) => decode_lossless(b, raw),
        _ => None,
    }
}

fn find_jpeg_tables(movie: &MovieSnapshot) -> Option<&[u8]> {
    let raw = movie.container.raw.as_slice();
    for slot in &movie.container.tags {
        if let TagPayload::Parsed(ref typed) = slot.payload {
            if let TypedTag::JpegTables(ref slice) = **typed {
                let b = slice.as_slice(raw);
                if !b.is_empty() {
                    return Some(b);
                }
            }
        }
    }
    None
}

/// Decodes JPEG (with optional `JPEGTables` + Zlib `alpha_zlib`), PNG, or GIF87a/89a bytes.
pub fn decode_jpeg_or_image(
    jpeg_tables: Option<&[u8]>,
    image_data: &[u8],
    alpha_zlib: Option<&[u8]>,
) -> Option<Pixmap> {
    if image_data.is_empty() {
        return None;
    }

    // 1. Embedded PNG inside DefineBitsJPEG2/3/4 (SWF 8+)
    if image_data.len() >= 8 && &image_data[0..8] == b"\x89PNG\r\n\x1a\n" {
        return decode_png_to_pixmap(image_data);
    }

    // 2. Embedded GIF87a / GIF89a inside DefineBitsJPEG2/3/4 (SWF 8+)
    if image_data.len() >= 10 && (&image_data[0..6] == b"GIF87a" || &image_data[0..6] == b"GIF89a")
    {
        return decode_gif_first_frame(image_data);
    }

    // 3. SWF JPEG (sanitize erroneous FF D9 FF D8 glue markers & splice JPEGTables)
    let clean_jpeg = sanitize_swf_jpeg(jpeg_tables, image_data);
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(clean_jpeg.as_slice()));
    let (pixels, info) = match decoder.decode().ok().and_then(|px| Some((px, decoder.info()?))) {
        Some(ok) => ok,
        None if jpeg_tables.is_some() => {
            // Fallback: some DefineBits streams already embed full DQT/DHT tables alongside a dummy/corrupt JPEGTables
            let retry = sanitize_swf_jpeg(None, image_data);
            let mut dec2 = jpeg_decoder::Decoder::new(Cursor::new(retry.as_slice()));
            let px = dec2.decode().ok()?;
            (px, dec2.info()?)
        }
        None => return None,
    };
    let w = u32::from(info.width);
    let h = u32::from(info.height);
    let pixel_count = (w as usize).checked_mul(h as usize)?;
    if pixel_count == 0 {
        return None;
    }

    let alpha_buf = alpha_zlib.and_then(|az| {
        let dec = decompress_zlib_payload(az, pixel_count).ok()?;
        (!dec.is_empty()).then_some(dec)
    });

    let mut rgba = vec![0u8; pixel_count * 4];
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            for i in 0..pixel_count {
                let s = i * 3;
                if s + 2 >= pixels.len() {
                    break;
                }
                let (r, g, b) = (pixels[s], pixels[s + 1], pixels[s + 2]);
                write_jpeg_pixel(&mut rgba[i * 4..i * 4 + 4], r, g, b, alpha_buf.as_deref(), i);
            }
        }
        jpeg_decoder::PixelFormat::L8 => {
            for i in 0..pixel_count.min(pixels.len()) {
                let l = pixels[i];
                write_jpeg_pixel(&mut rgba[i * 4..i * 4 + 4], l, l, l, alpha_buf.as_deref(), i);
            }
        }
        jpeg_decoder::PixelFormat::CMYK32 => {
            for i in 0..pixel_count {
                let s = i * 4;
                if s + 3 >= pixels.len() {
                    break;
                }
                // Adobe JPEG CMYK is inverted (255 - ink)
                let c = u16::from(pixels[s]);
                let m = u16::from(pixels[s + 1]);
                let y = u16::from(pixels[s + 2]);
                let k = u16::from(pixels[s + 3]);
                let r = ((c * k + 127) / 255) as u8;
                let g = ((m * k + 127) / 255) as u8;
                let b = ((y * k + 127) / 255) as u8;
                write_jpeg_pixel(&mut rgba[i * 4..i * 4 + 4], r, g, b, alpha_buf.as_deref(), i);
            }
        }
        jpeg_decoder::PixelFormat::L16 => {
            for i in 0..pixel_count {
                let s = i * 2;
                if s + 1 >= pixels.len() {
                    break;
                }
                let l = pixels[s];
                write_jpeg_pixel(&mut rgba[i * 4..i * 4 + 4], l, l, l, alpha_buf.as_deref(), i);
            }
        }
    }

    let size = IntSize::from_wh(w, h)?;
    Pixmap::from_vec(rgba, size)
}

#[inline]
fn write_jpeg_pixel(dst: &mut [u8], r: u8, g: u8, b: u8, alpha_buf: Option<&[u8]>, idx: usize) {
    if let Some(ab) = alpha_buf {
        let a = ab.get(idx).copied().unwrap_or(255);
        // SWF DefineBitsJPEG3/4 stores premultiplied RGB; clamp channel <= alpha to fix JPEG ringing
        dst[0] = r.min(a);
        dst[1] = g.min(a);
        dst[2] = b.min(a);
        dst[3] = a;
    } else {
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = 255;
    }
}

/// Sanitizes Flash's quirky JPEG byte streams:
/// 1. Strips erroneous leading `FF D9 FF D8` prefixes;
/// 2. Splices `JPEGTables` (if present for `DefineBits`) right after `FF D8`;
/// 3. Strips interior `FF D9` / `FF D8` markers before `FF DA` (SOS) without modifying scan data.
pub fn sanitize_swf_jpeg(tables: Option<&[u8]>, image_data: &[u8]) -> Vec<u8> {
    let mut combined = Vec::with_capacity(
        tables.map_or(0, |t| t.len()) + image_data.len() + 4,
    );
    combined.extend_from_slice(&[0xFF, 0xD8]);

    fn strip_outer_soi_eoi(mut s: &[u8]) -> &[u8] {
        loop {
            if s.starts_with(&[0xFF, 0xD9, 0xFF, 0xD8]) {
                s = &s[4..];
            } else if s.starts_with(&[0xFF, 0xD8]) {
                s = &s[2..];
            } else {
                break;
            }
        }
        while s.ends_with(&[0xFF, 0xD9]) {
            s = &s[..s.len() - 2];
        }
        s
    }

    if let Some(tbl) = tables {
        let body = strip_outer_soi_eoi(tbl);
        append_sanitized_jpeg_stream(body, &mut combined, false);
    }

    let mut img = image_data;
    while img.starts_with(&[0xFF, 0xD9, 0xFF, 0xD8]) {
        img = &img[4..];
    }
    if img.starts_with(&[0xFF, 0xD8]) {
        img = &img[2..];
    }
    append_sanitized_jpeg_stream(img, &mut combined, true);
    if !combined.ends_with(&[0xFF, 0xD9]) {
        combined.extend_from_slice(&[0xFF, 0xD9]);
    }
    combined
}

/// Walks JPEG segments prior to `FF DA` (SOS), removing stray `FF D8`/`FF D9` markers and
/// copying entropy-coded scan data untouched once `FF DA` is reached.
fn append_sanitized_jpeg_stream(src: &[u8], dst: &mut Vec<u8>, copy_after_sos: bool) {
    let mut i = 0usize;
    while i < src.len() {
        if src[i] != 0xFF {
            // Skip stray inter-marker padding bytes (e.g. 0x00 after interior EOI) prior to SOS
            i += 1;
            continue;
        }
        let marker_start = i;
        while i < src.len() && src[i] == 0xFF {
            i += 1;
        }
        if i >= src.len() {
            return;
        }
        let marker = src[i];
        i += 1;

        // Drop interior SOI (D8) and EOI (D9) markers before SOS
        if marker == 0xD8 || marker == 0xD9 {
            continue;
        }
        // Standalone markers (RST0..7, TEM)
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            dst.push(0xFF);
            dst.push(marker);
            continue;
        }
        if marker == 0xDA {
            // Start of Scan: copy this SOS segment + all remaining entropy scan data verbatim!
            if copy_after_sos {
                dst.extend_from_slice(&src[marker_start..]);
            }
            return;
        }
        if i + 2 > src.len() {
            return;
        }
        let seg_len = usize::from(u16::from_be_bytes([src[i], src[i + 1]]));
        if seg_len < 2 || i + seg_len > src.len() {
            if copy_after_sos {
                dst.extend_from_slice(&src[marker_start..]);
            }
            return;
        }
        dst.push(0xFF);
        dst.push(marker);
        dst.extend_from_slice(&src[i..i + seg_len]);
        i += seg_len;
    }
}

/// Decodes a standard PNG byte slice into a premultiplied [`Pixmap`].
pub fn decode_png_to_pixmap(data: &[u8]) -> Option<Pixmap> {
    let mut decoder = png::Decoder::new(Cursor::new(data));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let buf_size = reader.output_buffer_size()?;
    let mut buf = vec![0u8; buf_size];
    let info = reader.next_frame(&mut buf).ok()?;
    let bytes = &buf[..info.buffer_size()];
    let w = info.width;
    let h = info.height;
    let pixel_count = (w as usize).checked_mul(h as usize)?;
    let mut rgba = vec![0u8; pixel_count * 4];

    match info.color_type {
        png::ColorType::Rgba => {
            for i in 0..pixel_count {
                let s = i * 4;
                if s + 3 >= bytes.len() {
                    break;
                }
                let (r, g, b, a) = (bytes[s], bytes[s + 1], bytes[s + 2], bytes[s + 3]);
                let pm = premultiply_rgba(r, g, b, a);
                rgba[s] = pm.red();
                rgba[s + 1] = pm.green();
                rgba[s + 2] = pm.blue();
                rgba[s + 3] = pm.alpha();
            }
        }
        png::ColorType::Rgb => {
            for i in 0..pixel_count {
                let s = i * 3;
                if s + 2 >= bytes.len() {
                    break;
                }
                let d = i * 4;
                rgba[d] = bytes[s];
                rgba[d + 1] = bytes[s + 1];
                rgba[d + 2] = bytes[s + 2];
                rgba[d + 3] = 255;
            }
        }
        png::ColorType::Grayscale => {
            for (i, &l) in bytes.iter().take(pixel_count).enumerate() {
                let d = i * 4;
                rgba[d] = l;
                rgba[d + 1] = l;
                rgba[d + 2] = l;
                rgba[d + 3] = 255;
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for i in 0..pixel_count {
                let s = i * 2;
                if s + 1 >= bytes.len() {
                    break;
                }
                let (l, a) = (bytes[s], bytes[s + 1]);
                let pm = premultiply_rgba(l, l, l, a);
                let d = i * 4;
                rgba[d] = pm.red();
                rgba[d + 1] = pm.green();
                rgba[d + 2] = pm.blue();
                rgba[d + 3] = pm.alpha();
            }
        }
        png::ColorType::Indexed => return None,
    }

    let size = IntSize::from_wh(w, h)?;
    Pixmap::from_vec(rgba, size)
}

/// Decodes `DefineBitsLossless` (Tag 20) and `DefineBitsLossless2` (Tag 36).
pub fn decode_lossless(tag: &DefineBitsLosslessTag, raw_swf: &[u8]) -> Option<Pixmap> {
    let w = usize::from(tag.width);
    let h = usize::from(tag.height);
    if w == 0 || h == 0 {
        return None;
    }

    let expected_len = match tag.bitmap_format {
        3 => {
            let pal = usize::from(tag.bitmap_color_table_size.unwrap_or(0)) + 1;
            let pal_bytes = pal * if tag.has_alpha { 4 } else { 3 };
            let stride = (w + 3) & !3;
            pal_bytes.checked_add(stride.checked_mul(h)?)?
        }
        4 => {
            let stride = (w * 2 + 3) & !3;
            stride.checked_mul(h)?
        }
        5 => w.checked_mul(4)?.checked_mul(h)?,
        _ => return None,
    };

    let data = decompress_zlib_payload(tag.zlib_bitmap_data.as_slice(raw_swf), expected_len).ok()?;
    let mut rgba = vec![0u8; w.checked_mul(h)?.checked_mul(4)?];

    match tag.bitmap_format {
        3 => {
            let pal_len = usize::from(tag.bitmap_color_table_size.unwrap_or(0)) + 1;
            let entry_bytes = if tag.has_alpha { 4 } else { 3 };
            let pal_bytes = pal_len * entry_bytes;
            if data.len() < pal_bytes {
                return None;
            }
            let palette = &data[..pal_bytes];
            let indices = &data[pal_bytes..];
            let stride = (w + 3) & !3;

            for y in 0..h {
                let row_off = y * stride;
                for x in 0..w {
                    let idx = indices.get(row_off + x).copied().unwrap_or(0) as usize;
                    let dst = (y * w + x) * 4;
                    if idx < pal_len {
                        let po = idx * entry_bytes;
                        if tag.has_alpha {
                            let a = palette[po + 3];
                            // DefineBitsLossless2 palette entries are premultiplied RGBA
                            rgba[dst] = palette[po].min(a);
                            rgba[dst + 1] = palette[po + 1].min(a);
                            rgba[dst + 2] = palette[po + 2].min(a);
                            rgba[dst + 3] = a;
                        } else {
                            rgba[dst] = palette[po];
                            rgba[dst + 1] = palette[po + 1];
                            rgba[dst + 2] = palette[po + 2];
                            rgba[dst + 3] = 255;
                        }
                    }
                }
            }
        }
        4 => {
            let stride = (w * 2 + 3) & !3;
            for y in 0..h {
                let row_off = y * stride;
                for x in 0..w {
                    let off = row_off + x * 2;
                    if off + 1 >= data.len() {
                        break;
                    }
                    let px = u16::from_be_bytes([data[off], data[off + 1]]);
                    let r5 = ((px >> 10) & 0x1F) as u8;
                    let g5 = ((px >> 5) & 0x1F) as u8;
                    let b5 = (px & 0x1F) as u8;
                    let dst = (y * w + x) * 4;
                    rgba[dst] = (r5 << 3) | (r5 >> 2);
                    rgba[dst + 1] = (g5 << 3) | (g5 >> 2);
                    rgba[dst + 2] = (b5 << 3) | (b5 >> 2);
                    rgba[dst + 3] = 255;
                }
            }
        }
        5 => {
            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 4;
                    if off + 3 >= data.len() {
                        break;
                    }
                    if tag.has_alpha {
                        // DefineBitsLossless2 format 5: premultiplied [A, R, G, B]
                        let a = data[off];
                        rgba[off] = data[off + 1].min(a);
                        rgba[off + 1] = data[off + 2].min(a);
                        rgba[off + 2] = data[off + 3].min(a);
                        rgba[off + 3] = a;
                    } else {
                        // DefineBitsLossless format 5: [reserved, R, G, B]
                        rgba[off] = data[off + 1];
                        rgba[off + 1] = data[off + 2];
                        rgba[off + 2] = data[off + 3];
                        rgba[off + 3] = 255;
                    }
                }
            }
        }
        _ => return None,
    }

    let size = IntSize::from_wh(u32::from(tag.width), u32::from(tag.height))?;
    Pixmap::from_vec(rgba, size)
}

#[inline]
pub(crate) fn premultiply_rgba(r: u8, g: u8, b: u8, a: u8) -> PremultipliedColorU8 {
    let pm = |c: u8| -> u8 { ((u16::from(c) * u16::from(a) + 127) / 255) as u8 };
    PremultipliedColorU8::from_rgba(pm(r), pm(g), pm(b), a)
        .unwrap_or(PremultipliedColorU8::TRANSPARENT)
}

// ============================================================================
// Pure-Rust Safe GIF87a/89a First-Frame LZW Decoder (for embedded SWF 8+ GIFs)
// ============================================================================

fn decode_gif_first_frame(data: &[u8]) -> Option<Pixmap> {
    if data.len() < 13 {
        return None;
    }
    let screen_w = usize::from(u16::from_le_bytes([data[6], data[7]]));
    let screen_h = usize::from(u16::from_le_bytes([data[8], data[9]]));
    if screen_w == 0 || screen_h == 0 {
        return None;
    }
    let packed = data[10];
    let has_gct = (packed & 0x80) != 0;
    let gct_size = 1usize << ((packed & 0x07) + 1);
    let mut pos = 13usize;
    let gct = if has_gct {
        let end = pos.checked_add(gct_size * 3)?;
        if end > data.len() {
            return None;
        }
        let s = &data[pos..end];
        pos = end;
        Some(s)
    } else {
        None
    };

    let mut transparent_idx: Option<u8> = None;

    while pos < data.len() {
        match data[pos] {
            0x21 => {
                // Extension block
                pos += 1;
                if pos >= data.len() {
                    break;
                }
                let label = data[pos];
                pos += 1;
                if label == 0xF9 && pos + 5 <= data.len() && data[pos] >= 4 {
                    let gce_flags = data[pos + 1];
                    if (gce_flags & 0x01) != 0 {
                        transparent_idx = Some(data[pos + 4]);
                    }
                }
                while pos < data.len() {
                    let sub_len = usize::from(data[pos]);
                    pos += 1;
                    if sub_len == 0 {
                        break;
                    }
                    pos = pos.saturating_add(sub_len).min(data.len());
                }
            }
            0x2C => {
                // Image Descriptor
                if pos + 10 > data.len() {
                    return None;
                }
                let left = usize::from(u16::from_le_bytes([data[pos + 1], data[pos + 2]]));
                let top = usize::from(u16::from_le_bytes([data[pos + 3], data[pos + 4]]));
                let img_w = usize::from(u16::from_le_bytes([data[pos + 5], data[pos + 6]]));
                let img_h = usize::from(u16::from_le_bytes([data[pos + 7], data[pos + 8]]));
                let img_flags = data[pos + 9];
                pos += 10;

                let has_lct = (img_flags & 0x80) != 0;
                let interlaced = (img_flags & 0x40) != 0;
                let lct = if has_lct {
                    let lct_size = 1usize << ((img_flags & 0x07) + 1);
                    let end = pos.checked_add(lct_size * 3)?;
                    if end > data.len() {
                        return None;
                    }
                    let s = &data[pos..end];
                    pos = end;
                    Some(s)
                } else {
                    None
                };
                let palette = lct.or(gct)?;
                if pos >= data.len() {
                    return None;
                }
                let min_code_size = data[pos];
                pos += 1;
                let mut lzw_stream = Vec::new();
                while pos < data.len() {
                    let sub_len = usize::from(data[pos]);
                    pos += 1;
                    if sub_len == 0 {
                        break;
                    }
                    let end = pos.saturating_add(sub_len).min(data.len());
                    lzw_stream.extend_from_slice(&data[pos..end]);
                    pos = end;
                }

                let indices = gif_lzw_decode(&lzw_stream, min_code_size, img_w * img_h)?;
                let mut rgba = vec![0u8; screen_w.checked_mul(screen_h)?.checked_mul(4)?];

                let row_order: Vec<usize> = if interlaced {
                    let mut rows = Vec::with_capacity(img_h);
                    for &(start, step) in &[(0, 8), (4, 8), (2, 4), (1, 2)] {
                        let mut y = start;
                        while y < img_h {
                            rows.push(y);
                            y += step;
                        }
                    }
                    rows
                } else {
                    (0..img_h).collect()
                };

                for (src_row, &dst_y_rel) in row_order.iter().enumerate() {
                    let dy = top + dst_y_rel;
                    if dy >= screen_h {
                        continue;
                    }
                    for x in 0..img_w {
                        let dx = left + x;
                        if dx >= screen_w {
                            continue;
                        }
                        let Some(&cidx) = indices.get(src_row * img_w + x) else {
                            continue;
                        };
                        if transparent_idx == Some(cidx) {
                            continue;
                        }
                        let po = usize::from(cidx) * 3;
                        if po + 2 < palette.len() {
                            let d = (dy * screen_w + dx) * 4;
                            rgba[d] = palette[po];
                            rgba[d + 1] = palette[po + 1];
                            rgba[d + 2] = palette[po + 2];
                            rgba[d + 3] = 255;
                        }
                    }
                }
                let size = IntSize::from_wh(screen_w as u32, screen_h as u32)?;
                return Pixmap::from_vec(rgba, size);
            }
            0x3B => break,
            _ => pos += 1,
        }
    }
    None
}

fn gif_lzw_decode(stream: &[u8], min_code_size: u8, max_pixels: usize) -> Option<Vec<u8>> {
    if !(2..=8).contains(&min_code_size) {
        return None;
    }
    let clear_code = 1u16 << min_code_size;
    let eoi_code = clear_code + 1;

    let mut code_size = min_code_size + 1;
    let mut next_code = eoi_code + 1;
    let mut prefix = [0u16; 4096];
    let mut suffix = [0u8; 4096];
    for i in 0..clear_code {
        suffix[usize::from(i)] = i as u8;
    }

    let mut out = Vec::with_capacity(max_pixels.min(65536));
    let mut bit_buf: u32 = 0;
    let mut bit_cnt: u8 = 0;
    let mut byte_pos: usize = 0;
    let mut prev_code: Option<u16> = None;
    let mut stack = Vec::with_capacity(256);

    loop {
        while bit_cnt < code_size {
            if byte_pos >= stream.len() {
                return Some(out);
            }
            bit_buf |= u32::from(stream[byte_pos]) << bit_cnt;
            byte_pos += 1;
            bit_cnt += 8;
        }
        let code = (bit_buf & ((1u32 << code_size) - 1)) as u16;
        bit_buf >>= code_size;
        bit_cnt -= code_size;

        if code == clear_code {
            code_size = min_code_size + 1;
            next_code = eoi_code + 1;
            prev_code = None;
            continue;
        }
        if code == eoi_code {
            break;
        }

        let Some(old) = prev_code else {
            if code < clear_code {
                out.push(code as u8);
                prev_code = Some(code);
            }
            continue;
        };

        stack.clear();
        let first_char = if code < next_code {
            let mut cur = code;
            while cur >= clear_code {
                stack.push(suffix[usize::from(cur)]);
                cur = prefix[usize::from(cur)];
                if stack.len() > 4096 {
                    return Some(out);
                }
            }
            let fc = cur as u8;
            stack.push(fc);
            fc
        } else if code == next_code {
            let mut cur = old;
            while cur >= clear_code {
                cur = prefix[usize::from(cur)];
            }
            let fc = cur as u8;
            stack.push(fc);
            let mut walk = old;
            while walk >= clear_code {
                stack.push(suffix[usize::from(walk)]);
                walk = prefix[usize::from(walk)];
                if stack.len() > 4096 {
                    return Some(out);
                }
            }
            stack.push(walk as u8);
            fc
        } else {
            break;
        };

        for &b in stack.iter().rev() {
            if out.len() >= max_pixels {
                return Some(out);
            }
            out.push(b);
        }

        if next_code < 4096 {
            prefix[usize::from(next_code)] = old;
            suffix[usize::from(next_code)] = first_char;
            next_code += 1;
            if next_code == (1u16 << code_size) && code_size < 12 {
                code_size += 1;
            }
        }
        prev_code = Some(code);
    }

    Some(out)
}
