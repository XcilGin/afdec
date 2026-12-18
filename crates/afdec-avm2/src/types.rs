//! Strongly-typed AVM2 ABC structural entities (`AbcFileSnapshot`, `MethodInfo`, `MetadataInfo`,
//! `TraitInfo`, `InstanceInfo`, `ClassInfo`, `ScriptInfo`, `MethodBodySlot`, `ExceptionInfo`).
//!
//! Aligns with `docs/spec/03-dual-vm-ir-dialect-and-verifier.md` §1.1.

use crate::error::AbcError;
use crate::pool::{ConstantKind, ConstantPool};
use afdec_core::{AbcId, ByteSpan, TagSlotId};
use std::sync::Arc;

// ============================================================================
// MethodInfo & MethodFlags
// ============================================================================

/// Raw AVM2 `method_info.flags` bitset preserving all 8 bits losslessly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct MethodFlags(pub u8);

impl MethodFlags {
    pub const NEED_ARGUMENTS: u8 = 0x01;
    pub const NEED_ACTIVATION: u8 = 0x02;
    pub const NEED_REST: u8 = 0x04;
    pub const HAS_OPTIONAL: u8 = 0x08;
    pub const IGNORE_REST: u8 = 0x10;
    pub const NATIVE: u8 = 0x20;
    pub const SET_DXNS: u8 = 0x40;
    pub const HAS_PARAM_NAMES: u8 = 0x80;

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn contains(self, mask: u8) -> bool {
        (self.0 & mask) == mask
    }

    #[inline]
    pub fn insert(&mut self, mask: u8) {
        self.0 |= mask;
    }

    #[inline]
    pub fn remove(&mut self, mask: u8) {
        self.0 &= !mask;
    }

    /// Returns `true` if either `NEED_ARGUMENTS` or `NEED_REST` allocates the extra array register.
    #[inline]
    pub const fn has_arguments_or_rest(self) -> bool {
        (self.0 & (Self::NEED_ARGUMENTS | Self::NEED_REST)) != 0
    }
}

/// Optional parameter default value entry in `MethodInfo`.
///
/// Preserves the exact wire `val` alongside `kind` (for instance, Adobe ASC writes `val = 10`
/// for `False`, `val = 11` for `True`, `val = 12` for `Null`, `val = 0` for `Undefined`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OptionDetail {
    pub val: u32,
    pub kind: ConstantKind,
}

impl OptionDetail {
    #[inline]
    pub const fn undefined_val() -> Self {
        Self {
            val: 0,
            kind: ConstantKind::Undefined,
        }
    }

    #[inline]
    pub const fn false_val() -> Self {
        Self {
            val: ConstantKind::False.to_u8() as u32,
            kind: ConstantKind::False,
        }
    }

    #[inline]
    pub const fn true_val() -> Self {
        Self {
            val: ConstantKind::True.to_u8() as u32,
            kind: ConstantKind::True,
        }
    }

    #[inline]
    pub const fn null_val() -> Self {
        Self {
            val: ConstantKind::Null.to_u8() as u32,
            kind: ConstantKind::Null,
        }
    }
}

/// AVM2 `method_info` signature entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodInfo {
    /// `u30` multiname indices for each formal parameter (`0` = `*`).
    pub param_types: Vec<u32>,
    /// `u30` multiname index for the return type (`0` = `*`).
    pub return_type: u32,
    /// `u30` string index for the method name (`0` = anonymous).
    pub name: u32,
    pub flags: MethodFlags,
    /// Present iff `flags.contains(MethodFlags::HAS_OPTIONAL)`.
    pub options: Option<Vec<OptionDetail>>,
    /// Present iff `flags.contains(MethodFlags::HAS_PARAM_NAMES)`; length equals `param_types.len()`.
    pub param_names: Option<Vec<u32>>,
}

impl MethodInfo {
    /// Minimum local register count required at entry (`this` + params + optional `arguments`/`...rest`).
    #[inline]
    pub fn required_entry_locals(&self) -> u32 {
        1u32.saturating_add(self.param_types.len() as u32)
            .saturating_add(u32::from(self.flags.has_arguments_or_rest()))
    }
}

// ============================================================================
// MetadataInfo (Planar keys[n] + values[n] per avmplus/Tamarin errata)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MetadataItem {
    /// `u30` string index (`0` = positional/unnamed attribute argument).
    pub key: u32,
    /// `u30` string index.
    pub value: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataInfo {
    /// `u30` string index.
    pub name: u32,
    pub items: Vec<MetadataItem>,
}

// ============================================================================
// TraitInfo, TraitAttr, TraitData
// ============================================================================

/// Upper 4 bits of `traits_info.kind` byte (`FINAL = 0x01`, `OVERRIDE = 0x02`, `METADATA = 0x04`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TraitAttr(pub u8);

impl TraitAttr {
    pub const FINAL: u8 = 0x01;
    pub const OVERRIDE: u8 = 0x02;
    pub const METADATA: u8 = 0x04;

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn contains(self, mask: u8) -> bool {
        (self.0 & mask) == mask
    }

    #[inline]
    pub fn insert(&mut self, mask: u8) {
        self.0 |= mask;
    }

    #[inline]
    pub fn remove(&mut self, mask: u8) {
        self.0 &= !mask;
    }
}

/// All 7 AVM2 trait kinds (`0..=6`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraitData {
    /// `0` (`Trait_Slot`)
    Slot {
        slot_id: u32,
        type_name: u32,
        vindex: u32,
        /// Present iff `vindex != 0`.
        vkind: Option<ConstantKind>,
    },
    /// `1` (`Trait_Method`)
    Method { disp_id: u32, method: u32 },
    /// `2` (`Trait_Getter`)
    Getter { disp_id: u32, method: u32 },
    /// `3` (`Trait_Setter`)
    Setter { disp_id: u32, method: u32 },
    /// `4` (`Trait_Class`)
    Class { slot_id: u32, class_idx: u32 },
    /// `5` (`Trait_Function`)
    Function { slot_id: u32, function: u32 },
    /// `6` (`Trait_Const`)
    Const {
        slot_id: u32,
        type_name: u32,
        vindex: u32,
        /// Present iff `vindex != 0`.
        vkind: Option<ConstantKind>,
    },
}

impl TraitData {
    #[inline]
    pub const fn kind_nibble(&self) -> u8 {
        match self {
            Self::Slot { .. } => 0,
            Self::Method { .. } => 1,
            Self::Getter { .. } => 2,
            Self::Setter { .. } => 3,
            Self::Class { .. } => 4,
            Self::Function { .. } => 5,
            Self::Const { .. } => 6,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitInfo {
    /// `u30` multiname index (must be a `QName` in valid ABC).
    pub name: u32,
    pub attr: TraitAttr,
    pub data: TraitData,
    /// `u30` indices into `AbcFileSnapshot.metadata`; present iff `attr.contains(TraitAttr::METADATA)`.
    pub metadata: Option<Vec<u32>>,
}

// ============================================================================
// InstanceInfo, ClassInfo, ScriptInfo
// ============================================================================

/// AVM2 `instance_info.flags` bitset preserving all 8 bits losslessly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct InstanceFlags(pub u8);

impl InstanceFlags {
    pub const CLASS_SEALED: u8 = 0x01;
    pub const CLASS_FINAL: u8 = 0x02;
    pub const CLASS_INTERFACE: u8 = 0x04;
    pub const CLASS_PROTECTED_NS: u8 = 0x08;

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn contains(self, mask: u8) -> bool {
        (self.0 & mask) == mask
    }

    #[inline]
    pub fn insert(&mut self, mask: u8) {
        self.0 |= mask;
    }

    #[inline]
    pub fn remove(&mut self, mask: u8) {
        self.0 &= !mask;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceInfo {
    /// `u30` multiname index (`QName`).
    pub name: u32,
    /// `u30` multiname index (`0` for `Object` or interfaces).
    pub super_name: u32,
    pub flags: InstanceFlags,
    /// Present iff `flags.contains(InstanceFlags::CLASS_PROTECTED_NS)`.
    pub protected_ns: Option<u32>,
    /// `u30` multiname indices of implemented/extended interfaces.
    pub interfaces: Vec<u32>,
    /// `u30` method index of the instance constructor (`iinit`).
    pub iinit: u32,
    pub traits: Vec<TraitInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassInfo {
    /// `u30` method index of the static class initializer (`cinit`).
    pub cinit: u32,
    pub traits: Vec<TraitInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptInfo {
    /// `u30` method index of the script initializer (`sinit`).
    pub init: u32,
    pub traits: Vec<TraitInfo>,
}

// ============================================================================
// ExceptionInfo, MethodCodeStorage, MethodBodySlot, AbcFileSnapshot
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExceptionInfo {
    pub from: u32,
    pub to: u32,
    pub target: u32,
    /// `u30` multiname index of caught exception type (`0` = `*`).
    pub exc_type: u32,
    /// `u30` multiname index of catch variable name (`0` = unnamed; present in ABC >= 46.16).
    pub var_name: u32,
}

/// Zero-copy bytecode storage for a [`MethodBodySlot`].
///
/// Untouched methods retain `Original(ByteSpan)` into `AbcFileSnapshot.backing_bytes` and emit
/// verbatim without instruction decoding/re-encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MethodCodeStorage {
    Original(ByteSpan),
    Compiled(Arc<[u8]>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodBodySlot {
    pub method_idx: u32,
    pub max_stack: u32,
    pub local_count: u32,
    pub init_scope_depth: u32,
    pub max_scope_depth: u32,
    pub code: MethodCodeStorage,
    pub exceptions: Vec<ExceptionInfo>,
    pub traits: Vec<TraitInfo>,
    pub dirty: bool,
}

impl MethodBodySlot {
    /// Returns the raw bytecode slice for this method body.
    #[inline]
    pub fn code_bytes<'a>(&'a self, backing: &'a [u8]) -> &'a [u8] {
        match &self.code {
            MethodCodeStorage::Original(span) => span.slice(backing),
            MethodCodeStorage::Compiled(bytes) => bytes,
        }
    }

    /// Replaces the bytecode with freshly compiled bytes and marks this slot dirty.
    pub fn replace_compiled_code(&mut self, bytes: impl Into<Arc<[u8]>>) {
        self.code = MethodCodeStorage::Compiled(bytes.into());
        self.dirty = true;
    }
}

/// Immutable-friendly CoW snapshot of a single AVM2 `DoABC` / `DoABC2` bytecode unit.
#[derive(Debug, Clone)]
pub struct AbcFileSnapshot {
    pub abc_id: AbcId,
    pub tag_slot: TagSlotId,
    /// `true` for `DoABC2` (Tag 82), `false` for legacy `DoABC` (Tag 72).
    pub is_do_abc2: bool,
    /// `DoABC2` flags (e.g. `0x01` = `kDoAbcLazyInitializeFlag`); `0` for legacy `DoABC`.
    pub flags: u32,
    /// `DoABC2` symbolic name; empty for legacy `DoABC`.
    pub name: String,
    pub minor_version: u16,
    pub major_version: u16,
    /// Immutable backing bytes shared zero-copy with `SwfContainer.raw.bytes` (or standalone ABC bytes).
    pub backing_bytes: Arc<[u8]>,
    /// Append-Only CoW constant pool: indices `[1..=orig_len]` never shift.
    pub cpool: Arc<ConstantPool>,
    pub methods: Vec<Arc<MethodInfo>>,
    pub metadata: Vec<Arc<MetadataInfo>>,
    pub instances: Vec<Arc<InstanceInfo>>,
    pub classes: Vec<Arc<ClassInfo>>,
    pub scripts: Vec<Arc<ScriptInfo>>,
    /// Per-method body slots; untouched slots copy original `ByteSpan` verbatim on emit.
    pub bodies: Vec<Arc<MethodBodySlot>>,
    /// Set to `true` when structural tables (methods/metadata/instances/classes/scripts) are mutated.
    pub structure_dirty: bool,
    /// Derived `Send + Sync` CoW semantic index cache (lazily populated and incrementally refreshed).
    pub(crate) semantic_cache: crate::index::AbcIndexCache,
}

impl AbcFileSnapshot {
    /// Creates an empty ABC 46.16 snapshot for authoring from scratch.
    pub fn new_empty(abc_id: AbcId, tag_slot: TagSlotId, name: impl Into<String>) -> Self {
        Self {
            abc_id,
            tag_slot,
            is_do_abc2: true,
            flags: 1,
            name: name.into(),
            minor_version: 16,
            major_version: 46,
            backing_bytes: Arc::from([] as [u8; 0]),
            cpool: Arc::new(ConstantPool::new()),
            methods: Vec::new(),
            metadata: Vec::new(),
            instances: Vec::new(),
            classes: Vec::new(),
            scripts: Vec::new(),
            bodies: Vec::new(),
            structure_dirty: true,
            semantic_cache: crate::index::AbcIndexCache::new(),
        }
    }

    /// Returns `true` if this ABC uses `var_name` in `ExceptionInfo` (`version >= 46.16`).
    #[inline]
    pub const fn has_exception_var_name(&self) -> bool {
        self.major_version > 46 || (self.major_version == 46 && self.minor_version >= 16)
    }

    /// Returns `true` if any pool entry was appended, any structural table was mutated, or any
    /// `MethodBodySlot` is marked dirty.
    pub fn has_any_dirty(&self) -> bool {
        self.structure_dirty || self.cpool.is_appended() || self.bodies.iter().any(|b| b.dirty)
    }

    /// Returns the CoW-synchronized derived semantic index for this ABC snapshot ($O(1)$ cache hit,
    /// incremental $O(|\Delta|)$ delta refresh after CoW mutations).
    #[inline]
    pub fn semantic_index(&self) -> Arc<crate::index::AbcSemanticIndex> {
        self.semantic_cache.get_or_refresh(self)
    }

    /// Looks up the `(body_index, &Arc<MethodBodySlot>)` for a given `method_idx` in $O(1)$.
    pub fn body_for_method(&self, method_idx: u32) -> Option<(usize, &Arc<MethodBodySlot>)> {
        if let Some(res) = self.semantic_cache.try_fast_body_for_method(self, method_idx) {
            return res;
        }
        self.semantic_index().body_for_method(self, method_idx)
    }

    /// CoW-mutates the constant pool in place.
    #[inline]
    pub fn cpool_mut(&mut self) -> &mut ConstantPool {
        Arc::make_mut(&mut self.cpool)
    }

    /// Surgically replaces a single `MethodBodySlot`'s compiled bytecode via CoW (`Arc::make_mut`),
    /// leaving all other `MethodBodySlot`s untouched and verbatim.
    pub fn replace_method_code(
        &mut self,
        body_idx: usize,
        compiled: impl Into<Arc<[u8]>>,
    ) -> Result<(), AbcError> {
        let len = self.bodies.len() as u32;
        let slot = self
            .bodies
            .get_mut(body_idx)
            .ok_or(AbcError::EntityIndexOutOfBounds {
                entity: "method_bodies",
                index: body_idx as u32,
                len,
            })?;
        Arc::make_mut(slot).replace_compiled_code(compiled);
        Ok(())
    }

    /// Surgically replaces an entire `MethodBodySlot` at `body_idx` (marking it dirty).
    pub fn replace_method_body(
        &mut self,
        body_idx: usize,
        mut new_body: MethodBodySlot,
    ) -> Result<(), AbcError> {
        let len = self.bodies.len() as u32;
        if body_idx >= self.bodies.len() {
            return Err(AbcError::EntityIndexOutOfBounds {
                entity: "method_bodies",
                index: body_idx as u32,
                len,
            });
        }
        new_body.dirty = true;
        self.bodies[body_idx] = Arc::new(new_body);
        Ok(())
    }
}
