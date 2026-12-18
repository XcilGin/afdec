//! Strongly-typed entity identifiers used across all Afdec layers.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::num::ParseIntError;
use std::str::FromStr;

macro_rules! define_id {
    (
        $(#[$meta:meta])*
        pub struct $name:ident(pub $inner:ty);
    ) => {
        $(#[$meta])*
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default,
            Serialize, Deserialize, JsonSchema
        )]
        #[serde(transparent)]
        pub struct $name(pub $inner);

        impl $name {
            /// Returns the underlying integer value.
            #[inline]
            pub const fn get(self) -> $inner {
                self.0
            }
        }

        impl From<$inner> for $name {
            #[inline]
            fn from(value: $inner) -> Self {
                Self(value)
            }
        }

        impl From<$name> for $inner {
            #[inline]
            fn from(value: $name) -> Self {
                value.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

define_id! {
    /// Unique identifier for an open Afdec workspace session.
    pub struct WorkspaceId(pub u64);
}

define_id! {
    /// Unique identifier for a loaded SWF movie within a workspace.
    pub struct MovieId(pub u32);
}

define_id! {
    /// Monotonic identifier for an immutable Copy-on-Write workspace snapshot revision.
    pub struct RevisionId(pub u64);
}

impl RevisionId {
    /// Initial revision created when a workspace is opened or created.
    pub const INITIAL: Self = Self(0);

    /// Returns the next sequential revision identifier.
    #[inline]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

define_id! {
    /// Monotonic identifier for an explicit MVCC staging transaction within a workspace.
    pub struct TxId(pub u64);
}

impl TxId {
    /// Constructs a `TxId` from a raw `u64`.
    #[inline]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Returns the next sequential transaction identifier.
    #[inline]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

impl FromStr for TxId {
    type Err = ParseIntError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let digits = trimmed
            .strip_prefix("tx-")
            .or_else(|| trimmed.strip_prefix("tx_"))
            .or_else(|| trimmed.strip_prefix("tx:"))
            .filter(|rest| !rest.is_empty())
            .unwrap_or(trimmed);
        digits.parse::<u64>().map(Self)
    }
}

define_id! {
    /// Strongly-typed session/connection scope identifier isolating multi-client workspace operations.
    pub struct ClientScopeId(pub u64);
}

impl ClientScopeId {
    /// Default client scope used by single-connection / legacy context-free Engine calls.
    pub const DEFAULT: Self = Self(0);

    /// Constructs a `ClientScopeId` from a raw `u64`.
    #[inline]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }
}

impl FromStr for ClientScopeId {
    type Err = ParseIntError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let digits = trimmed
            .strip_prefix("scope-")
            .or_else(|| trimmed.strip_prefix("scope_"))
            .or_else(|| trimmed.strip_prefix("scope:"))
            .or_else(|| trimmed.strip_prefix("client-"))
            .or_else(|| trimmed.strip_prefix("client_"))
            .or_else(|| trimmed.strip_prefix("client:"))
            .filter(|rest| !rest.is_empty())
            .unwrap_or(trimmed);
        digits.parse::<u64>().map(Self)
    }
}

define_id! {
    /// SWF character dictionary ID (`1..=65535`; `0` is reserved for the root stage timeline).
    pub struct CharacterId(pub u16);
}

impl CharacterId {
    /// Reserved character ID representing the root movie stage timeline.
    pub const STAGE: Self = Self(0);

    /// Flash IDE sentinel used in `DefineShape` bitmap fill styles for missing/invalid bitmaps.
    pub const INVALID_BITMAP_SENTINEL: Self = Self(0xFFFF);

    /// Returns `true` if this ID represents the root stage (`0`).
    #[inline]
    pub const fn is_stage(self) -> bool {
        self.0 == 0
    }
}

define_id! {
    /// Stable logical slot identifier for a `TagSlot` within a timeline (root or `DefineSprite`).
    pub struct TagSlotId(pub u32);
}

define_id! {
    /// Unique identifier for a lifted `TimelineTrack` within a `TimelineModel`.
    pub struct TrackId(pub u32);
}

define_id! {
    /// Unique identifier for an indivisible AVM1 `TimelineCodeCluster`.
    pub struct ClusterId(pub u32);
}

define_id! {
    /// Index/identifier for a `DoABC` / `DoABC2` bytecode unit within a movie.
    pub struct AbcId(pub u32);
}

define_id! {
    /// Zero-based index into an ABC file's `classes` / `instances` table.
    pub struct ClassIdx(pub u32);
}

define_id! {
    /// Zero-based index into an ABC file's `method_info` table.
    pub struct MethodId(pub u32);
}

define_id! {
    /// Unique identifier for an AVM1 code unit within a movie.
    pub struct As2UnitId(pub u32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_roundtrip_and_constants() {
        assert!(CharacterId::STAGE.is_stage());
        assert!(!CharacterId(1).is_stage());
        assert_eq!(CharacterId::INVALID_BITMAP_SENTINEL.get(), 0xFFFF);
        assert_eq!(RevisionId::INITIAL.next(), RevisionId(1));

        let ws = WorkspaceId::from(42u64);
        assert_eq!(u64::from(ws), 42);
        assert_eq!(ws.to_string(), "42");

        let json = serde_json::to_string(&CharacterId(142)).expect("serialize id");
        assert_eq!(json, "142");
        let parsed: CharacterId = serde_json::from_str(&json).expect("deserialize id");
        assert_eq!(parsed, CharacterId(142));

        let tx = TxId::new(17);
        assert_eq!(tx.to_string(), "17");
        assert_eq!("17".parse::<TxId>().unwrap(), tx);
        assert_eq!("tx-17".parse::<TxId>().unwrap(), tx);
        assert_eq!(tx.next(), TxId(18));
        assert!("tx-".parse::<TxId>().is_err());
        let tx_json = serde_json::to_string(&tx).unwrap();
        assert_eq!(tx_json, "17");
        assert_eq!(serde_json::from_str::<TxId>(&tx_json).unwrap(), tx);

        assert_eq!(ClientScopeId::DEFAULT, ClientScopeId(0));
        let scope = ClientScopeId::new(99);
        assert_eq!(scope.to_string(), "99");
        assert_eq!("99".parse::<ClientScopeId>().unwrap(), scope);
        assert_eq!("scope-99".parse::<ClientScopeId>().unwrap(), scope);
        assert_eq!("client_99".parse::<ClientScopeId>().unwrap(), scope);
        assert!("scope-".parse::<ClientScopeId>().is_err());
        let scope_json = serde_json::to_string(&scope).unwrap();
        assert_eq!(scope_json, "99");
        assert_eq!(
            serde_json::from_str::<ClientScopeId>(&scope_json).unwrap(),
            scope
        );
    }
}
