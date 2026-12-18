//! MSB-first SWF `BitReader` / `BitWriter`, minimal `SB[n]` / `UB[n]` bit-width calculators,
//! and binary codecs for `RECT`, `MATRIX`, `CXFORM`, `CXFORMWITHALPHA`, `RGB`, `RGBA`, and strings.

use crate::buffer::SwfString;
use crate::error::SwfError;
use afdec_core::{ByteSpan, ColorTransform, Fixed16, Matrix2D, Rect, Rgb, Rgba, Twips};

/// Computes the minimal signed two's-complement bit width (`SB[n]`) needed to represent `v`.
///
/// Follows `docs/spec/01-binary-container-and-dirty-patching.md` §2:
/// - `0` returns `0` (so all-zero compound fields use `Nbits = 0`);
/// - non-zero `v` returns `32 - (if v < 0 { !v } else { v }).leading_zeros() + 1` (range `1..=32`,
///   overflow-free even for `i32::MIN`).
#[inline]
pub const fn min_signed_bits(v: i32) -> u8 {
    if v == 0 {
        0
    } else {
        let mag = if v < 0 { !v } else { v };
        (32 - mag.leading_zeros() + 1) as u8
    }
}

/// Computes the minimal unsigned bit width (`UB[n]`) needed to represent `v` (`0..=32`).
#[inline]
pub const fn min_unsigned_bits(v: u32) -> u8 {
    if v == 0 {
        0
    } else {
        (32 - v.leading_zeros()) as u8
    }
}

/// MSB-first SWF bit/byte reader over a borrowed slice, tracking absolute offsets into `RawSwfBuffer`.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    base_offset: u32,
    pos: usize,
    bit_buf: u8,
    bit_cnt: u8,
}

impl<'a> BitReader<'a> {
    /// Creates a new reader over `data`, where `data[0]` sits at `base_offset` inside `RawSwfBuffer`.
    #[inline]
    pub const fn new(data: &'a [u8], base_offset: u32) -> Self {
        Self {
            data,
            base_offset,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    /// Current byte cursor relative to `data[0]` (does not count buffered unread bits).
    #[inline]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Current absolute byte offset inside the top-level `RawSwfBuffer`.
    #[inline]
    pub const fn abs_pos(&self) -> u32 {
        self.base_offset + self.pos as u32
    }

    /// Number of full unread bytes remaining after `self.pos`.
    #[inline]
    pub const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Returns `true` when at or past the end of `data` with no buffered bits.
    #[inline]
    pub const fn is_eof(&self) -> bool {
        self.pos >= self.data.len() && self.bit_cnt == 0
    }

    /// Discards any remaining unread low bits in the current byte, aligning to the next byte boundary.
    #[inline]
    pub fn align_byte(&mut self) {
        self.bit_cnt = 0;
        self.bit_buf = 0;
    }

    /// Moves the byte cursor to `new_pos` (relative to `data[0]`) and clears any partial bit buffer.
    #[inline]
    pub fn set_pos(&mut self, new_pos: usize) -> Result<(), SwfError> {
        if new_pos > self.data.len() {
            return Err(SwfError::ContainerCorrupt {
                byte_offset: self.base_offset.saturating_add(new_pos as u32),
                detail: format!(
                    "seek out of bounds: position {new_pos} > slice length {}",
                    self.data.len()
                ),
            });
        }
        self.align_byte();
        self.pos = new_pos;
        Ok(())
    }

    /// Advances by `n` aligned bytes.
    #[inline]
    pub fn skip_bytes(&mut self, n: usize) -> Result<(), SwfError> {
        self.align_byte();
        let next = self
            .pos
            .checked_add(n)
            .ok_or_else(|| self.eof_err("byte skip overflow"))?;
        if next > self.data.len() {
            return Err(self.eof_err(&format!(
                "unexpected EOF skipping {n} bytes (remaining {})",
                self.remaining()
            )));
        }
        self.pos = next;
        Ok(())
    }

    #[inline]
    fn eof_err(&self, detail: &str) -> SwfError {
        SwfError::ContainerCorrupt {
            byte_offset: self.abs_pos(),
            detail: detail.to_owned(),
        }
    }

    /// Reads a single MSB-first bit.
    #[inline]
    pub fn read_bit(&mut self) -> Result<bool, SwfError> {
        Ok(self.read_ub(1)? != 0)
    }

    /// Reads an `n`-bit MSB-first unsigned integer (`UB[n]`, `0 <= n <= 32`).
    #[inline]
    pub fn read_ub(&mut self, n: u8) -> Result<u32, SwfError> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(self.eof_err(&format!("UB[{n}] exceeds 32 bits")));
        }

        let mut remaining = n;
        let mut acc: u64 = 0;

        while remaining > 0 {
            if self.bit_cnt == 0 {
                if self.pos >= self.data.len() {
                    return Err(self.eof_err("unexpected EOF inside bitstream"));
                }
                self.bit_buf = self.data[self.pos];
                self.pos += 1;
                self.bit_cnt = 8;
            }
            let take = remaining.min(self.bit_cnt);
            let shift = self.bit_cnt - take;
            let mask = ((1u16 << take) - 1) as u8;
            let bits = (self.bit_buf >> shift) & mask;
            acc = (acc << take) | u64::from(bits);
            self.bit_cnt -= take;
            remaining -= take;
        }

        Ok(acc as u32)
    }

    /// Reads an `n`-bit MSB-first signed two's-complement integer (`SB[n]`, `0 <= n <= 32`).
    #[inline]
    pub fn read_sb(&mut self, n: u8) -> Result<i32, SwfError> {
        if n == 0 {
            return Ok(0);
        }
        let raw = self.read_ub(n)?;
        if n == 32 {
            return Ok(raw as i32);
        }
        let sign_bit = 1u32 << (n - 1);
        if (raw & sign_bit) != 0 {
            let ext_mask = !0u32 << n;
            Ok((raw | ext_mask) as i32)
        } else {
            Ok(raw as i32)
        }
    }

    /// Reads an `n`-bit MSB-first signed 16.16 fixed-point number (`FB[n]`, `0 <= n <= 32`).
    #[inline]
    pub fn read_fb(&mut self, n: u8) -> Result<Fixed16, SwfError> {
        Ok(Fixed16::from_raw(self.read_sb(n)?))
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, SwfError> {
        self.align_byte();
        if self.pos >= self.data.len() {
            return Err(self.eof_err("unexpected EOF reading u8"));
        }
        let v = self.data[self.pos];
        self.pos += 1;
        Ok(v)
    }

    #[inline]
    pub fn read_u16(&mut self) -> Result<u16, SwfError> {
        let bytes = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    #[inline]
    pub fn read_i16(&mut self) -> Result<i16, SwfError> {
        Ok(self.read_u16()? as i16)
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, SwfError> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    #[inline]
    pub fn read_i32(&mut self) -> Result<i32, SwfError> {
        Ok(self.read_u32()? as i32)
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64, SwfError> {
        let bytes = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], SwfError> {
        self.align_byte();
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| self.eof_err("byte read length overflow"))?;
        if end > self.data.len() {
            return Err(self.eof_err(&format!(
                "unexpected EOF reading {len} bytes (remaining {})",
                self.remaining()
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// Reads `len` bytes and returns their absolute [`ByteSpan`] inside `RawSwfBuffer`.
    #[inline]
    pub fn read_span(&mut self, len: usize) -> Result<ByteSpan, SwfError> {
        self.align_byte();
        let start = self.abs_pos();
        let _ = self.read_bytes(len)?;
        let end = self.abs_pos();
        Ok(ByteSpan::new(start, end))
    }

    /// Consumes all remaining bytes in `data` and returns their absolute [`ByteSpan`].
    #[inline]
    pub fn read_rest_span(&mut self) -> ByteSpan {
        self.align_byte();
        let start = self.abs_pos();
        self.pos = self.data.len();
        let end = self.abs_pos();
        ByteSpan::new(start, end)
    }

    #[inline]
    pub fn read_rgb(&mut self) -> Result<Rgb, SwfError> {
        let b = self.read_bytes(3)?;
        Ok(Rgb::new(b[0], b[1], b[2]))
    }

    #[inline]
    pub fn read_rgba(&mut self) -> Result<Rgba, SwfError> {
        let b = self.read_bytes(4)?;
        Ok(Rgba::new(b[0], b[1], b[2], b[3]))
    }

    /// Reads a byte-aligned SWF `RECT` and realigns to the next byte boundary.
    pub fn read_rect(&mut self) -> Result<Rect, SwfError> {
        self.align_byte();
        let nbits = self.read_ub(5)? as u8;
        let x_min = Twips(self.read_sb(nbits)?);
        let x_max = Twips(self.read_sb(nbits)?);
        let y_min = Twips(self.read_sb(nbits)?);
        let y_max = Twips(self.read_sb(nbits)?);
        self.align_byte();
        Ok(Rect {
            x_min,
            x_max,
            y_min,
            y_max,
        })
    }

    /// Reads a byte-aligned SWF `MATRIX` and realigns to the next byte boundary.
    pub fn read_matrix(&mut self) -> Result<Matrix2D, SwfError> {
        self.align_byte();
        let (a, d) = if self.read_bit()? {
            let nbits = self.read_ub(5)? as u8;
            (self.read_fb(nbits)?, self.read_fb(nbits)?)
        } else {
            (Fixed16::ONE, Fixed16::ONE)
        };
        let (b, c) = if self.read_bit()? {
            let nbits = self.read_ub(5)? as u8;
            (self.read_fb(nbits)?, self.read_fb(nbits)?)
        } else {
            (Fixed16::ZERO, Fixed16::ZERO)
        };
        let n_trans = self.read_ub(5)? as u8;
        let tx = Twips(self.read_sb(n_trans)?);
        let ty = Twips(self.read_sb(n_trans)?);
        self.align_byte();
        Ok(Matrix2D { a, b, c, d, tx, ty })
    }

    /// Reads a byte-aligned SWF `CXFORM` (`with_alpha = false`) or `CXFORMWITHALPHA` (`with_alpha = true`).
    pub fn read_cxform(&mut self, with_alpha: bool) -> Result<ColorTransform, SwfError> {
        self.align_byte();
        let has_add = self.read_bit()?;
        let has_mult = self.read_bit()?;
        let nbits = self.read_ub(4)? as u8;

        let mut cx = ColorTransform::IDENTITY;
        if has_mult {
            cx.r_mult = self.read_sb(nbits)? as i16;
            cx.g_mult = self.read_sb(nbits)? as i16;
            cx.b_mult = self.read_sb(nbits)? as i16;
            if with_alpha {
                cx.a_mult = self.read_sb(nbits)? as i16;
            }
        }
        if has_add {
            cx.r_add = self.read_sb(nbits)? as i16;
            cx.g_add = self.read_sb(nbits)? as i16;
            cx.b_add = self.read_sb(nbits)? as i16;
            if with_alpha {
                cx.a_add = self.read_sb(nbits)? as i16;
            }
        }
        self.align_byte();
        Ok(cx)
    }

    /// Reads a NUL-terminated string into a lossless [`SwfString`].
    /// If the tag ends before a `\0` byte, preserves the remaining bytes with `terminated = false`.
    pub fn read_c_string(&mut self) -> Result<SwfString, SwfError> {
        self.align_byte();
        let rem = &self.data[self.pos..];
        if let Some(nul_idx) = rem.iter().position(|&b| b == 0) {
            let s = SwfString::from_raw_bytes(&rem[..nul_idx], true);
            self.pos += nul_idx + 1;
            Ok(s)
        } else {
            let s = SwfString::from_raw_bytes(rem, false);
            self.pos = self.data.len();
            Ok(s)
        }
    }

    /// Reads a `u8` length-prefixed byte string (used by `DefineFontInfo` and `DefineFont2/3`).
    pub fn read_len_prefixed_bytes(&mut self) -> Result<Vec<u8>, SwfError> {
        let len = self.read_u8()? as usize;
        Ok(self.read_bytes(len)?.to_vec())
    }

    /// Reads an SWF variable-length 1..=5 byte `EncodedU32` (used by `DefineSceneAndFrameLabelData`).
    pub fn read_encoded_u32(&mut self) -> Result<u32, SwfError> {
        self.align_byte();
        let mut result: u32 = 0;
        for shift in (0..35).step_by(7) {
            let byte = self.read_u8()?;
            result |= u32::from(byte & 0x7F) << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
        }
        Ok(result)
    }
}

/// MSB-first SWF bit/byte writer.
#[derive(Debug, Default, Clone)]
pub struct BitWriter {
    buf: Vec<u8>,
    cur_byte: u8,
    /// Number of valid MSB bits currently accumulated in `cur_byte` (`0..8`).
    bit_pos: u8,
}

impl BitWriter {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            cur_byte: 0,
            bit_pos: 0,
        }
    }

    /// Flushes any partial byte (zero-padding low bits) and returns the finished byte buffer.
    #[inline]
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.align_byte();
        self.buf
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len() + usize::from(self.bit_pos > 0)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty() && self.bit_pos == 0
    }

    /// Pads any partial byte with low 0 bits and flushes it into `self.buf`.
    #[inline]
    pub fn align_byte(&mut self) {
        if self.bit_pos > 0 {
            self.buf.push(self.cur_byte);
            self.cur_byte = 0;
            self.bit_pos = 0;
        }
    }

    /// Writes a single bit MSB-first.
    #[inline]
    pub fn write_bit(&mut self, bit: bool) {
        if bit {
            self.cur_byte |= 1u8 << (7 - self.bit_pos);
        }
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.buf.push(self.cur_byte);
            self.cur_byte = 0;
            self.bit_pos = 0;
        }
    }

    /// Writes the lowest `n` bits of `val` MSB-first (`UB[n]`, `0 <= n <= 32`).
    #[inline]
    pub fn write_ub(&mut self, val: u32, n: u8) {
        if n == 0 {
            return;
        }
        debug_assert!(n <= 32, "UB width must be <= 32");
        let n = n.min(32);
        let mask = (1u64 << n) - 1;
        let masked = u64::from(val) & mask;
        let mut remaining = n;

        while remaining > 0 {
            let space = 8 - self.bit_pos;
            let take = remaining.min(space);
            let src_shift = remaining - take;
            let chunk = ((masked >> src_shift) & ((1u64 << take) - 1)) as u8;
            let dst_shift = space - take;
            self.cur_byte |= chunk << dst_shift;
            self.bit_pos += take;
            remaining -= take;
            if self.bit_pos == 8 {
                self.buf.push(self.cur_byte);
                self.cur_byte = 0;
                self.bit_pos = 0;
            }
        }
    }

    /// Writes `val` as an `n`-bit signed two's-complement integer (`SB[n]`, `0 <= n <= 32`).
    #[inline]
    pub fn write_sb(&mut self, val: i32, n: u8) {
        self.write_ub(val as u32, n);
    }

    /// Writes a `Fixed16` as an `n`-bit signed 16.16 fixed-point field (`FB[n]`, `0 <= n <= 32`).
    #[inline]
    pub fn write_fb(&mut self, val: Fixed16, n: u8) {
        self.write_sb(val.raw(), n);
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.align_byte();
        self.buf.push(v);
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.align_byte();
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i16(&mut self, v: i16) {
        self.write_u16(v as u16);
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.align_byte();
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i32(&mut self, v: i32) {
        self.write_u32(v as u32);
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.align_byte();
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.align_byte();
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub fn write_rgb(&mut self, rgb: Rgb) {
        self.write_bytes(&[rgb.r, rgb.g, rgb.b]);
    }

    #[inline]
    pub fn write_rgba(&mut self, rgba: Rgba) {
        self.write_bytes(&[rgba.r, rgba.g, rgba.b, rgba.a]);
    }

    /// Encodes a SWF `RECT` using minimal `Nbits` (`0..=31`).
    pub fn write_rect(&mut self, rect: &Rect) -> Result<(), SwfError> {
        self.align_byte();
        let nbits = [rect.x_min.0, rect.x_max.0, rect.y_min.0, rect.y_max.0]
            .into_iter()
            .map(min_signed_bits)
            .max()
            .unwrap_or(0);
        if nbits > 31 {
            return Err(SwfError::EncodeError(format!(
                "RECT coordinate requires {nbits} bits (SWF UB[5] max is 31)"
            )));
        }
        self.write_ub(u32::from(nbits), 5);
        self.write_sb(rect.x_min.0, nbits);
        self.write_sb(rect.x_max.0, nbits);
        self.write_sb(rect.y_min.0, nbits);
        self.write_sb(rect.y_max.0, nbits);
        self.align_byte();
        Ok(())
    }

    /// Encodes a SWF `MATRIX` using minimal bit widths.
    pub fn write_matrix(&mut self, m: &Matrix2D) -> Result<(), SwfError> {
        self.align_byte();
        let has_scale = m.has_scale();
        self.write_bit(has_scale);
        if has_scale {
            let nbits = min_signed_bits(m.a.0).max(min_signed_bits(m.d.0)).max(1);
            if nbits > 31 {
                return Err(SwfError::EncodeError(format!(
                    "MATRIX scale requires {nbits} bits (SWF UB[5] max is 31)"
                )));
            }
            self.write_ub(u32::from(nbits), 5);
            self.write_fb(m.a, nbits);
            self.write_fb(m.d, nbits);
        }

        let has_rotate = m.has_rotate();
        self.write_bit(has_rotate);
        if has_rotate {
            let nbits = min_signed_bits(m.b.0).max(min_signed_bits(m.c.0)).max(1);
            if nbits > 31 {
                return Err(SwfError::EncodeError(format!(
                    "MATRIX rotate/skew requires {nbits} bits (SWF UB[5] max is 31)"
                )));
            }
            self.write_ub(u32::from(nbits), 5);
            self.write_fb(m.b, nbits);
            self.write_fb(m.c, nbits);
        }

        let n_trans = min_signed_bits(m.tx.0).max(min_signed_bits(m.ty.0));
        if n_trans > 31 {
            return Err(SwfError::EncodeError(format!(
                "MATRIX translate requires {n_trans} bits (SWF UB[5] max is 31)"
            )));
        }
        self.write_ub(u32::from(n_trans), 5);
        self.write_sb(m.tx.0, n_trans);
        self.write_sb(m.ty.0, n_trans);
        self.align_byte();
        Ok(())
    }

    /// Encodes a SWF `CXFORM` (`with_alpha = false`) or `CXFORMWITHALPHA` (`with_alpha = true`).
    pub fn write_cxform(&mut self, cx: &ColorTransform, with_alpha: bool) -> Result<(), SwfError> {
        self.align_byte();
        let has_add = if with_alpha {
            cx.has_add_rgba()
        } else {
            cx.has_add_rgb()
        };
        let has_mult = if with_alpha {
            cx.has_mult_rgba()
        } else {
            cx.has_mult_rgb()
        };

        let mut nbits: u8 = 0;
        if has_mult {
            nbits = nbits
                .max(min_signed_bits(i32::from(cx.r_mult)))
                .max(min_signed_bits(i32::from(cx.g_mult)))
                .max(min_signed_bits(i32::from(cx.b_mult)));
            if with_alpha {
                nbits = nbits.max(min_signed_bits(i32::from(cx.a_mult)));
            }
        }
        if has_add {
            nbits = nbits
                .max(min_signed_bits(i32::from(cx.r_add)))
                .max(min_signed_bits(i32::from(cx.g_add)))
                .max(min_signed_bits(i32::from(cx.b_add)));
            if with_alpha {
                nbits = nbits.max(min_signed_bits(i32::from(cx.a_add)));
            }
        }
        if has_mult || has_add {
            nbits = nbits.max(1);
        }
        if nbits > 15 {
            return Err(SwfError::EncodeError(format!(
                "CXFORM field requires {nbits} bits (SWF UB[4] max is 15)"
            )));
        }

        self.write_bit(has_add);
        self.write_bit(has_mult);
        self.write_ub(u32::from(nbits), 4);

        if has_mult {
            self.write_sb(i32::from(cx.r_mult), nbits);
            self.write_sb(i32::from(cx.g_mult), nbits);
            self.write_sb(i32::from(cx.b_mult), nbits);
            if with_alpha {
                self.write_sb(i32::from(cx.a_mult), nbits);
            }
        }
        if has_add {
            self.write_sb(i32::from(cx.r_add), nbits);
            self.write_sb(i32::from(cx.g_add), nbits);
            self.write_sb(i32::from(cx.b_add), nbits);
            if with_alpha {
                self.write_sb(i32::from(cx.a_add), nbits);
            }
        }
        self.align_byte();
        Ok(())
    }

    /// Writes a lossless [`SwfString`] (emitting `\0` when `is_terminated()`).
    #[inline]
    pub fn write_c_string(&mut self, s: &SwfString) {
        self.write_bytes(s.raw_bytes());
        if s.is_terminated() {
            self.write_u8(0);
        }
    }

    /// Writes a `u8` length-prefixed byte slice.
    pub fn write_len_prefixed_bytes(&mut self, bytes: &[u8]) -> Result<(), SwfError> {
        let len = u8::try_from(bytes.len()).map_err(|_| {
            SwfError::EncodeError(format!(
                "length-prefixed SWF string exceeds 255 bytes ({})",
                bytes.len()
            ))
        })?;
        self.write_u8(len);
        self.write_bytes(bytes);
        Ok(())
    }

    /// Writes an SWF variable-length 1..=5 byte `EncodedU32`.
    pub fn write_encoded_u32(&mut self, mut val: u32) {
        self.align_byte();
        loop {
            let mut byte = (val & 0x7F) as u8;
            val >>= 7;
            if val != 0 {
                byte |= 0x80;
                self.buf.push(byte);
            } else {
                self.buf.push(byte);
                break;
            }
        }
    }
}
