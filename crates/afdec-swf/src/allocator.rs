//! 65,536-bit `CharacterIdAllocator` (`docs/spec/01-binary-container-and-dirty-patching.md` §6).

use afdec_core::CharacterId;

/// 8 KB inline bitmap tracking all occupied SWF `CharacterId`s (`1..=65535`; `0` permanently reserved).
///
/// Allocation policy:
/// - Prefer monotonically increasing IDs strictly above `max_used` so newly created symbols never
///   collide with hidden/stale references;
/// - Only once `65535` is reached, wrap around and reuse freed holes in `1..=65535`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterIdAllocator {
    bits: [u64; 1024],
    max_used: u16,
    wrapped: bool,
}

impl CharacterIdAllocator {
    /// Creates an empty allocator with `CharacterId(0)` (root stage) and `CharacterId(0xFFFF)`
    /// (Flash bitmap/morph sentinel) permanently reserved.
    pub fn new() -> Self {
        let mut bits = [0u64; 1024];
        bits[0] = 1; // Reserve CharacterId(0) (root stage)
        bits[1023] = 1u64 << 63; // Reserve CharacterId(0xFFFF) sentinel
        Self {
            bits,
            max_used: 0,
            wrapped: false,
        }
    }

    /// Marks `id` as occupied (also updating `max_used`).
    #[inline]
    pub fn mark_used(&mut self, id: CharacterId) {
        let idx = usize::from(id.0);
        self.bits[idx >> 6] |= 1u64 << (idx & 63);
        if id.0 > self.max_used {
            self.max_used = id.0;
        }
        if id.0 == u16::MAX {
            self.wrapped = true;
        }
    }

    /// Releases `id` so it may be reused after wrap-around (`0` and `0xFFFF` cannot be freed).
    #[inline]
    pub fn free(&mut self, id: CharacterId) {
        if id.0 == 0 || id.0 == u16::MAX {
            return;
        }
        let idx = usize::from(id.0);
        self.bits[idx >> 6] &= !(1u64 << (idx & 63));
    }

    /// Returns `true` if `id` is currently marked occupied.
    #[inline]
    pub fn is_used(&self, id: CharacterId) -> bool {
        let idx = usize::from(id.0);
        (self.bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Returns the highest `CharacterId` ever occupied in this allocator.
    #[inline]
    pub const fn max_used(&self) -> u16 {
        self.max_used
    }

    /// Allocates the next available `CharacterId` (`1..=65534`), or `None` if all 65,534 IDs are in use.
    pub fn allocate(&mut self) -> Option<CharacterId> {
        if !self.wrapped && self.max_used < u16::MAX - 1 {
            let next = self.max_used + 1;
            let id = CharacterId(next);
            self.mark_used(id);
            return Some(id);
        }

        self.wrapped = true;
        for (word_idx, &word) in self.bits.iter().enumerate() {
            let free_mask = !word;
            if free_mask != 0 {
                let bit = free_mask.trailing_zeros() as usize;
                let id_val = ((word_idx << 6) | bit) as u16;
                let id = CharacterId(id_val);
                self.mark_used(id);
                return Some(id);
            }
        }
        None
    }
}

impl Default for CharacterIdAllocator {
    fn default() -> Self {
        Self::new()
    }
}
