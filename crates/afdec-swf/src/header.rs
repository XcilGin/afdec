//! SWF header representation with verbatim `RECT` span preservation (`docs/spec/01` §1.2).

use crate::compression::Compression;
use afdec_core::{ByteSpan, Rect};

/// Parsed SWF movie header retaining the original `RECT` byte span to guarantee zero-ripple re-emission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwfHeader {
    pub compression: Compression,
    pub version: u8,
    pub frame_size: Rect,
    /// Exact byte span of the original `RECT` inside `RawSwfBuffer` (typically `0..1..=17`).
    /// Emitted verbatim while `!dirty`, preventing offset drift from non-minimal `Nbits` encoding.
    pub raw_frame_size_span: Option<ByteSpan>,
    /// 8.8 unsigned fixed-point frame rate (e.g., `24.0 fps == 0x1800 == 6144`).
    pub frame_rate_fixed8: u16,
    /// Total frame count in the root movie timeline.
    pub frame_count: u16,
    /// Marks whether `frame_size` (`RECT`) was mutated and must be re-encoded with minimal `Nbits`.
    /// Updating fixed-width `frame_rate_fixed8` or `frame_count` preserves `raw_frame_size_span`.
    pub dirty: bool,
}

impl SwfHeader {
    /// Returns the frame rate in frames per second (`f32`).
    #[inline]
    pub fn fps(&self) -> f32 {
        f32::from(self.frame_rate_fixed8) / 256.0
    }

    /// Sets the frame rate in frames per second while preserving `raw_frame_size_span`.
    #[inline]
    pub fn set_fps(&mut self, fps: f32) {
        if fps.is_nan() {
            return;
        }
        let raw = (fps * 256.0).round().clamp(0.0, f32::from(u16::MAX)) as u16;
        self.frame_rate_fixed8 = raw;
    }

    /// Updates `frame_size`, invalidating `raw_frame_size_span` and marking the header `RECT` dirty.
    #[inline]
    pub fn set_frame_size(&mut self, rect: Rect) {
        self.frame_size = rect;
        self.raw_frame_size_span = None;
        self.dirty = true;
    }

    /// Updates `frame_count` while preserving `raw_frame_size_span`.
    #[inline]
    pub fn set_frame_count(&mut self, count: u16) {
        self.frame_count = count;
    }
}
