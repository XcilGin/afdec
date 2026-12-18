//! Exact AVM2 primitive binary codecs (`u8`, `i8`, `u16`, `s24`, `u30`, `u32`, `s32`, `d64`).
//!
//! Strictly matches `avmplus::AbcParser` wire semantics, including the critical `s32` encoding
//! where negative 32-bit integers are encoded as 5-byte unsigned LEB128 (`val as u32`) rather
//! than sign-extending bit 6 of shorter 1..=4 byte sequences.

use crate::error::AbcError;
use afdec_core::ByteSpan;

/// Maximum unsigned value representable in an AVM2 `u30`.
pub const U30_MAX: u32 = 0x3FFF_FFFF;

/// Minimum signed value representable in an AVM2 `s24`.
pub const S24_MIN: i32 = -0x0080_0000;

/// Maximum signed value representable in an AVM2 `s24`.
pub const S24_MAX: i32 = 0x007F_FFFF;

/// Returns the exact canonical wire byte length (`1..=5`) of an AVM2 `u32` / `u30`.
#[inline]
pub const fn encoded_u32_len(val: u32) -> u32 {
    if val < (1 << 7) {
        1
    } else if val < (1 << 14) {
        2
    } else if val < (1 << 21) {
        3
    } else if val < (1 << 28) {
        4
    } else {
        5
    }
}

/// Returns the exact canonical wire byte length (`1..=5`) of an AVM2 `s32` (`avmplus` encoding).
#[inline]
pub const fn encoded_s32_len(val: i32) -> u32 {
    encoded_u32_len(val as u32)
}

/// Zero-copy cursor over an ABC byte slice anchored at `base_offset` inside a backing buffer.
#[derive(Debug, Clone)]
pub struct AbcReader<'a> {
    buf: &'a [u8],
    pos: usize,
    base_offset: u32,
}

impl<'a> AbcReader<'a> {
    /// Creates a new reader over `buf` whose logical start offset inside the backing buffer is `base_offset`.
    #[inline]
    pub const fn new(buf: &'a [u8], base_offset: u32) -> Self {
        Self {
            buf,
            pos: 0,
            base_offset,
        }
    }

    /// Relative cursor position inside `buf`.
    #[inline]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Absolute byte offset inside the backing buffer (`base_offset + pos`).
    #[inline]
    pub const fn abs_pos(&self) -> u32 {
        self.base_offset.saturating_add(self.pos as u32)
    }

    /// Total length of the underlying slice.
    #[inline]
    pub const fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if the underlying slice is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Number of unread bytes remaining.
    #[inline]
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Returns `true` if all bytes have been consumed.
    #[inline]
    pub const fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, AbcError> {
        if self.pos >= self.buf.len() {
            return Err(AbcError::UnexpectedEof {
                byte_offset: self.abs_pos(),
                needed: 1,
                remaining: 0,
            });
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    pub fn read_i8(&mut self) -> Result<i8, AbcError> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], AbcError> {
        let end = self.pos.checked_add(len).ok_or_else(|| AbcError::UnexpectedEof {
            byte_offset: self.abs_pos(),
            needed: len,
            remaining: self.remaining(),
        })?;
        if end > self.buf.len() {
            return Err(AbcError::UnexpectedEof {
                byte_offset: self.abs_pos(),
                needed: len,
                remaining: self.remaining(),
            });
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// Consumes `len` bytes and returns their `ByteSpan` anchored into the backing buffer.
    #[inline]
    pub fn read_span(&mut self, len: usize) -> Result<ByteSpan, AbcError> {
        let start = self.abs_pos();
        let _ = self.read_bytes(len)?;
        let end = self.abs_pos();
        Ok(ByteSpan::new(start, end))
    }

    #[inline]
    pub fn read_u16(&mut self) -> Result<u16, AbcError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    /// Reads a 3-byte little-endian signed 24-bit integer (`-8_388_608..=8_388_607`).
    #[inline]
    pub fn read_s24(&mut self) -> Result<i32, AbcError> {
        let b = self.read_bytes(3)?;
        let raw = u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16);
        Ok(((raw << 8) as i32) >> 8)
    }

    /// Reads an AVM2 variable-length `u32` (1..=5 bytes) matching `avmplus::AbcParser::readU32`.
    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, AbcError> {
        let b0 = u32::from(self.read_u8()?);
        if (b0 & 0x80) == 0 {
            return Ok(b0);
        }
        let b1 = u32::from(self.read_u8()?);
        let res = (b0 & 0x7F) | (b1 << 7);
        if (b1 & 0x80) == 0 {
            return Ok(res);
        }
        let b2 = u32::from(self.read_u8()?);
        let res = (res & 0x3FFF) | (b2 << 14);
        if (b2 & 0x80) == 0 {
            return Ok(res);
        }
        let b3 = u32::from(self.read_u8()?);
        let res = (res & 0x001F_FFFF) | (b3 << 21);
        if (b3 & 0x80) == 0 {
            return Ok(res);
        }
        let b4 = u32::from(self.read_u8()?);
        let res = (res & 0x0FFF_FFFF) | ((b4 & 0x0F) << 28);
        Ok(res)
    }

    /// Reads an AVM2 variable-length `s32` matching `avmplus::AbcParser::readS32` (identical wire
    /// layout to `u32`; negative values have bit 31 set and occupy 5 bytes).
    #[inline]
    pub fn read_s32(&mut self) -> Result<i32, AbcError> {
        Ok(self.read_u32()? as i32)
    }

    /// Reads an AVM2 variable-length `u30`, rejecting values with bits 30..=31 set.
    #[inline]
    pub fn read_u30(&mut self) -> Result<u32, AbcError> {
        let offset = self.abs_pos();
        let val = self.read_u32()?;
        if (val & 0xC000_0000) != 0 {
            return Err(AbcError::InvalidU30 {
                byte_offset: offset,
                value: val,
            });
        }
        Ok(val)
    }

    /// Reads an IEEE-754 little-endian `d64` as exact raw `u64` bits.
    #[inline]
    pub fn read_d64_bits(&mut self) -> Result<u64, AbcError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Reads an IEEE-754 little-endian `f64`.
    #[inline]
    pub fn read_d64(&mut self) -> Result<f64, AbcError> {
        Ok(f64::from_bits(self.read_d64_bits()?))
    }
}

/// Linear binary writer for AVM2 ABC payloads and instruction streams.
#[derive(Debug, Default, Clone)]
pub struct AbcWriter {
    buf: Vec<u8>,
}

impl AbcWriter {
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    pub fn write_u8(&mut self, val: u8) {
        self.buf.push(val);
    }

    #[inline]
    pub fn write_i8(&mut self, val: i8) {
        self.buf.push(val as u8);
    }

    #[inline]
    pub fn write_u16(&mut self, val: u16) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Writes a 3-byte little-endian signed 24-bit integer.
    #[inline]
    pub fn write_s24(&mut self, val: i32) -> Result<(), AbcError> {
        if !(S24_MIN..=S24_MAX).contains(&val) {
            return Err(AbcError::S24Overflow(val));
        }
        let u = val as u32;
        self.buf.push((u & 0xFF) as u8);
        self.buf.push(((u >> 8) & 0xFF) as u8);
        self.buf.push(((u >> 16) & 0xFF) as u8);
        Ok(())
    }

    /// Writes an AVM2 variable-length `u32` (1..=5 bytes).
    #[inline]
    pub fn write_u32(&mut self, mut val: u32) {
        loop {
            let byte = (val & 0x7F) as u8;
            val >>= 7;
            if val == 0 {
                self.buf.push(byte);
                break;
            }
            self.buf.push(byte | 0x80);
        }
    }

    /// Writes an AVM2 variable-length `s32` (`avmplus` wire layout: `write_u32(val as u32)`).
    #[inline]
    pub fn write_s32(&mut self, val: i32) {
        self.write_u32(val as u32);
    }

    /// Writes an AVM2 variable-length `u30`, rejecting values exceeding `0x3FFF_FFFF`.
    #[inline]
    pub fn write_u30(&mut self, val: u32) -> Result<(), AbcError> {
        if val > U30_MAX {
            return Err(AbcError::U30Overflow(val));
        }
        self.write_u32(val);
        Ok(())
    }

    /// Writes exact raw IEEE-754 little-endian `d64` bits.
    #[inline]
    pub fn write_d64_bits(&mut self, bits: u64) {
        self.buf.extend_from_slice(&bits.to_le_bytes());
    }

    /// Writes an IEEE-754 little-endian `f64`.
    #[inline]
    pub fn write_d64(&mut self, val: f64) {
        self.write_d64_bits(val.to_bits());
    }
}
