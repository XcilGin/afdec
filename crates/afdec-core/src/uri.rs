//! Deterministic Afdec URI grammar (`swf://<movie>/<entity_path>`), parser, and formatter.
//!
//! Strictly implements Layer 1 URI grammar (`docs/spec/02-semantic-scene-and-multi-swf-graph.md` §1).

use crate::id::CharacterId;
use schemars::gen::SchemaGenerator;
use schemars::schema::{InstanceType, Schema, SchemaObject};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;
use thiserror::Error;

/// Error returned when parsing an `AfdecUri`, `SymbolUri`, or `CodeUri`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum UriParseError {
    #[error("URI must start with \"swf://\"")]
    MissingScheme,
    #[error("URI is missing entity path after movie alias")]
    MissingEntityPath,
    #[error("invalid movie alias \"{0}\": must match [A-Za-z0-9._-]+ and not be \".\" or \"..\"")]
    InvalidMovieAlias(String),
    #[error("invalid entity path \"{0}\"")]
    InvalidEntityPath(String),
    #[error("invalid character ID \"{0}\"")]
    InvalidCharacterId(String),
    #[error("invalid numeric index \"{0}\"")]
    InvalidIndex(String),
    #[error("URI \"{0}\" does not point to a symbol or stage target")]
    NotASymbolUri(String),
    #[error("URI \"{0}\" does not point to a code target")]
    NotACodeUri(String),
}

/// Identifies a symbol either by exact `CharacterId` or by export/class name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymbolSelector {
    Id(CharacterId),
    Name(String),
}

impl fmt::Display for SymbolSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Id(id) => write!(f, "{}", id.0),
            Self::Name(name) => {
                if parse_canonical_u16(name).is_some() || name.starts_with("name:") {
                    write!(f, "name:{name}")
                } else {
                    f.write_str(name)
                }
            }
        }
    }
}

/// Asset category addressed under `swf://<movie>/asset/<kind>/<char_id>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AssetUriKind {
    Bitmap,
    Sound,
    Font,
    Video,
}

impl AssetUriKind {
    /// Returns the canonical lowercase URI path segment.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bitmap => "bitmap",
            Self::Sound => "sound",
            Self::Font => "font",
            Self::Video => "video",
        }
    }
}

impl fmt::Display for AssetUriKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured AVM1 (AS1/AS2) script target path under `swf://<movie>/as2/<target>`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum As2Target {
    /// `root.frame[<frame>].action[<action_index>]`
    RootFrameAction { frame: u16, action_index: u32 },
    /// `root.depth[<depth>].on[<event>]`
    RootClipEvent { depth: u16, event: String },
    /// `symbol[<symbol>].init`
    SymbolInit { symbol: CharacterId },
    /// `symbol[<symbol>].frame[<frame>].action[<action_index>]`
    SymbolFrameAction {
        symbol: CharacterId,
        frame: u16,
        action_index: u32,
    },
    /// `symbol[<symbol>].depth[<depth>].on[<event>]`
    SymbolClipEvent {
        symbol: CharacterId,
        depth: u16,
        event: String,
    },
    /// `button[<button>].cond[<cond_index>]`
    ButtonCond {
        button: CharacterId,
        cond_index: u32,
    },
}

impl fmt::Display for As2Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RootFrameAction {
                frame,
                action_index,
            } => write!(f, "root.frame[{frame}].action[{action_index}]"),
            Self::RootClipEvent { depth, event } => write!(f, "root.depth[{depth}].on[{event}]"),
            Self::SymbolInit { symbol } => write!(f, "symbol[{}].init", symbol.0),
            Self::SymbolFrameAction {
                symbol,
                frame,
                action_index,
            } => write!(
                f,
                "symbol[{}].frame[{frame}].action[{action_index}]",
                symbol.0
            ),
            Self::SymbolClipEvent {
                symbol,
                depth,
                event,
            } => write!(f, "symbol[{}].depth[{depth}].on[{event}]", symbol.0),
            Self::ButtonCond { button, cond_index } => {
                write!(f, "button[{}].cond[{cond_index}]", button.0)
            }
        }
    }
}

/// Entity path inside a movie addressed by an [`AfdecUri`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EntityTarget {
    /// Root stage timeline (`stage`).
    Stage,
    /// Component prefab (`symbol/<CharId | ExportOrClassName>`).
    Symbol(SymbolSelector),
    /// AVM2 class or member (`as3/<QualifiedClassName>[#<MemberAnchor>]`).
    As3 {
        class_name: String,
        member: Option<String>,
    },
    /// AVM1 script entrypoint (`as2/<As2TargetPath>`).
    As2(As2Target),
    /// Embedded `DefineBinaryData` resource (`binary/<CharId>`).
    Binary(CharacterId),
    /// Multimedia asset (`asset/<bitmap|sound|font|video>/<CharId>`).
    Asset { kind: AssetUriKind, id: CharacterId },
}

impl fmt::Display for EntityTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stage => f.write_str("stage"),
            Self::Symbol(selector) => write!(f, "symbol/{selector}"),
            Self::As3 { class_name, member } => {
                let escaped_cls = escape_as3_class_name(class_name);
                match member {
                    Some(m) => write!(f, "as3/{escaped_cls}#{m}"),
                    None => write!(f, "as3/{escaped_cls}"),
                }
            }
            Self::As2(target) => write!(f, "as2/{target}"),
            Self::Binary(id) => write!(f, "binary/{}", id.0),
            Self::Asset { kind, id } => write!(f, "asset/{kind}/{}", id.0),
        }
    }
}

/// Unified resource URI addressing any entity in an Afdec workspace.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AfdecUri {
    pub movie: String,
    pub entity: EntityTarget,
}

impl AfdecUri {
    /// Creates an `AfdecUri` addressing the root stage of `movie`.
    pub fn stage(movie: impl Into<String>) -> Self {
        Self {
            movie: movie.into(),
            entity: EntityTarget::Stage,
        }
    }

    /// Creates an `AfdecUri` addressing a symbol by `CharacterId`.
    pub fn symbol_id(movie: impl Into<String>, id: CharacterId) -> Self {
        Self {
            movie: movie.into(),
            entity: EntityTarget::Symbol(SymbolSelector::Id(id)),
        }
    }

    /// Creates an `AfdecUri` addressing a symbol by export or class name.
    pub fn symbol_name(movie: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            movie: movie.into(),
            entity: EntityTarget::Symbol(SymbolSelector::Name(name.into())),
        }
    }

    /// Creates an `AfdecUri` addressing an AVM2 class or member.
    pub fn as3(
        movie: impl Into<String>,
        class_name: impl Into<String>,
        member: Option<String>,
    ) -> Self {
        Self {
            movie: movie.into(),
            entity: EntityTarget::As3 {
                class_name: class_name.into(),
                member,
            },
        }
    }

    /// Creates an `AfdecUri` addressing an AVM1 code target.
    pub fn as2(movie: impl Into<String>, target: As2Target) -> Self {
        Self {
            movie: movie.into(),
            entity: EntityTarget::As2(target),
        }
    }
}

impl fmt::Display for AfdecUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "swf://{}/{}", self.movie, self.entity)
    }
}

impl FromStr for AfdecUri {
    type Err = UriParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let rest = s
            .strip_prefix("swf://")
            .ok_or(UriParseError::MissingScheme)?;
        let (movie, entity_str) = rest
            .split_once('/')
            .ok_or(UriParseError::MissingEntityPath)?;
        validate_movie_alias(movie)?;
        let entity = parse_entity_target(entity_str)?;
        Ok(Self {
            movie: movie.to_owned(),
            entity,
        })
    }
}

impl Serialize for AfdecUri {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for AfdecUri {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for AfdecUri {
    fn schema_name() -> String {
        "AfdecUri".to_owned()
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        string_schema("afdec-uri")
    }
}

/// Target of a [`SymbolUri`] (either the root stage or a specific symbol).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymbolTarget {
    Stage,
    Symbol(SymbolSelector),
}

/// Strongly-typed URI restricted to stage or symbol prefab entities.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolUri {
    pub movie: String,
    pub target: SymbolTarget,
}

impl SymbolUri {
    /// Creates a `SymbolUri` targeting the root stage.
    pub fn stage(movie: impl Into<String>) -> Self {
        Self {
            movie: movie.into(),
            target: SymbolTarget::Stage,
        }
    }

    /// Creates a `SymbolUri` targeting a symbol by `CharacterId`.
    pub fn from_id(movie: impl Into<String>, id: CharacterId) -> Self {
        Self {
            movie: movie.into(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(id)),
        }
    }

    /// Creates a `SymbolUri` targeting a symbol by export/class name.
    pub fn from_name(movie: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            movie: movie.into(),
            target: SymbolTarget::Symbol(SymbolSelector::Name(name.into())),
        }
    }
}

impl From<SymbolUri> for AfdecUri {
    fn from(value: SymbolUri) -> Self {
        let entity = match value.target {
            SymbolTarget::Stage => EntityTarget::Stage,
            SymbolTarget::Symbol(sel) => EntityTarget::Symbol(sel),
        };
        Self {
            movie: value.movie,
            entity,
        }
    }
}

impl TryFrom<AfdecUri> for SymbolUri {
    type Error = UriParseError;

    fn try_from(value: AfdecUri) -> Result<Self, Self::Error> {
        match value.entity {
            EntityTarget::Stage => Ok(Self {
                movie: value.movie,
                target: SymbolTarget::Stage,
            }),
            EntityTarget::Symbol(sel) => Ok(Self {
                movie: value.movie,
                target: SymbolTarget::Symbol(sel),
            }),
            _ => Err(UriParseError::NotASymbolUri(value.to_string())),
        }
    }
}

impl fmt::Display for SymbolUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.target {
            SymbolTarget::Stage => write!(f, "swf://{}/stage", self.movie),
            SymbolTarget::Symbol(sel) => write!(f, "swf://{}/symbol/{sel}", self.movie),
        }
    }
}

impl FromStr for SymbolUri {
    type Err = UriParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let uri: AfdecUri = s.parse()?;
        Self::try_from(uri)
    }
}

impl Serialize for SymbolUri {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for SymbolUri {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for SymbolUri {
    fn schema_name() -> String {
        "SymbolUri".to_owned()
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        string_schema("afdec-symbol-uri")
    }
}

/// Target of a [`CodeUri`] (either an AVM2 class/member or an AVM1 script unit).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CodeTarget {
    As3 {
        class_name: String,
        member: Option<String>,
    },
    As2(As2Target),
}

/// Strongly-typed URI restricted to AVM2 (`as3/...`) or AVM1 (`as2/...`) code entities.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CodeUri {
    pub movie: String,
    pub target: CodeTarget,
}

impl CodeUri {
    /// Creates a `CodeUri` targeting an AVM2 class or member.
    pub fn as3(
        movie: impl Into<String>,
        class_name: impl Into<String>,
        member: Option<String>,
    ) -> Self {
        Self {
            movie: movie.into(),
            target: CodeTarget::As3 {
                class_name: class_name.into(),
                member,
            },
        }
    }

    /// Creates a `CodeUri` targeting an AVM1 code entrypoint.
    pub fn as2(movie: impl Into<String>, target: As2Target) -> Self {
        Self {
            movie: movie.into(),
            target: CodeTarget::As2(target),
        }
    }
}

impl From<CodeUri> for AfdecUri {
    fn from(value: CodeUri) -> Self {
        let entity = match value.target {
            CodeTarget::As3 { class_name, member } => EntityTarget::As3 { class_name, member },
            CodeTarget::As2(t) => EntityTarget::As2(t),
        };
        Self {
            movie: value.movie,
            entity,
        }
    }
}

impl TryFrom<AfdecUri> for CodeUri {
    type Error = UriParseError;

    fn try_from(value: AfdecUri) -> Result<Self, Self::Error> {
        match value.entity {
            EntityTarget::As3 { class_name, member } => Ok(Self {
                movie: value.movie,
                target: CodeTarget::As3 { class_name, member },
            }),
            EntityTarget::As2(t) => Ok(Self {
                movie: value.movie,
                target: CodeTarget::As2(t),
            }),
            _ => Err(UriParseError::NotACodeUri(value.to_string())),
        }
    }
}

impl fmt::Display for CodeUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.target {
            CodeTarget::As3 { class_name, member } => {
                let escaped_cls = escape_as3_class_name(class_name);
                match member {
                    Some(m) => write!(f, "swf://{}/as3/{escaped_cls}#{m}", self.movie),
                    None => write!(f, "swf://{}/as3/{escaped_cls}", self.movie),
                }
            }
            CodeTarget::As2(t) => write!(f, "swf://{}/as2/{t}", self.movie),
        }
    }
}

impl FromStr for CodeUri {
    type Err = UriParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let uri: AfdecUri = s.parse()?;
        Self::try_from(uri)
    }
}

impl Serialize for CodeUri {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for CodeUri {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for CodeUri {
    fn schema_name() -> String {
        "CodeUri".to_owned()
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        string_schema("afdec-code-uri")
    }
}

fn string_schema(format_name: &str) -> Schema {
    Schema::Object(SchemaObject {
        instance_type: Some(InstanceType::String.into()),
        format: Some(format_name.to_owned()),
        ..Default::default()
    })
}

/// Validates that `alias` conforms to the Afdec movie alias grammar (`[A-Za-z0-9._-]+`, not `.` or `..`).
pub fn validate_movie_alias(alias: &str) -> Result<(), UriParseError> {
    if alias.is_empty()
        || alias == "."
        || alias == ".."
        || !alias
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(UriParseError::InvalidMovieAlias(alias.to_owned()));
    }
    Ok(())
}

/// Sanitizes an arbitrary filename stem or string into a valid movie alias.
pub fn sanitize_movie_alias(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().max(4));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out == "." || out == ".." {
        "movie".to_owned()
    } else {
        out
    }
}

fn match_25_chain_23(bytes: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i + 1 < bytes.len() && bytes[i] == b'2' && bytes[i + 1] == b'5' {
        i += 2;
    }
    if i + 1 < bytes.len() && bytes[i] == b'2' && bytes[i + 1] == b'3' {
        Some(i / 2)
    } else {
        None
    }
}

fn escape_as3_class_name(cls: &str) -> Cow<'_, str> {
    if !cls.as_bytes().iter().any(|&b| b == b'#' || b == b'%') {
        return Cow::Borrowed(cls);
    }
    let bytes = cls.as_bytes();
    let mut out = String::with_capacity(cls.len() + 4);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            out.push_str("%23");
            i += 1;
        } else if bytes[i] == b'%' {
            if let Some(chain_len) = match_25_chain_23(&bytes[i + 1..]) {
                out.push('%');
                for _ in 0..=chain_len {
                    out.push_str("25");
                }
                out.push_str("23");
                i += 1 + chain_len * 2 + 2;
            } else {
                out.push('%');
                i += 1;
            }
        } else {
            let ch = cls[i..].chars().next().unwrap_or('\u{FFFD}');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Cow::Owned(out)
}

fn unescape_as3_class_name(cls: &str) -> String {
    if !cls.as_bytes().contains(&b'%') {
        return cls.to_owned();
    }
    let bytes = cls.as_bytes();
    let mut out = String::with_capacity(cls.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if let Some(chain_len) = match_25_chain_23(&bytes[i + 1..]) {
                if chain_len == 0 {
                    out.push('#');
                } else {
                    out.push('%');
                    for _ in 0..(chain_len - 1) {
                        out.push_str("25");
                    }
                    out.push_str("23");
                }
                i += 1 + chain_len * 2 + 2;
            } else {
                out.push('%');
                i += 1;
            }
        } else {
            let ch = cls[i..].chars().next().unwrap_or('\u{FFFD}');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn parse_canonical_u16(s: &str) -> Option<u16> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if s.len() > 1 && s.starts_with('0') {
        return None;
    }
    s.parse::<u16>().ok()
}

fn parse_canonical_u32(s: &str) -> Result<u32, UriParseError> {
    if s.is_empty()
        || !s.bytes().all(|b| b.is_ascii_digit())
        || (s.len() > 1 && s.starts_with('0'))
    {
        return Err(UriParseError::InvalidIndex(s.to_owned()));
    }
    s.parse::<u32>()
        .map_err(|_| UriParseError::InvalidIndex(s.to_owned()))
}

fn parse_char_id(s: &str) -> Result<CharacterId, UriParseError> {
    parse_canonical_u16(s)
        .map(CharacterId)
        .ok_or_else(|| UriParseError::InvalidCharacterId(s.to_owned()))
}

fn parse_entity_target(path: &str) -> Result<EntityTarget, UriParseError> {
    if path == "stage" {
        return Ok(EntityTarget::Stage);
    }

    if let Some(rest) = path.strip_prefix("symbol/") {
        if rest.is_empty() {
            return Err(UriParseError::InvalidEntityPath(path.to_owned()));
        }
        if let Some(escaped_name) = rest.strip_prefix("name:") {
            if escaped_name.is_empty() {
                return Err(UriParseError::InvalidEntityPath(path.to_owned()));
            }
            return Ok(EntityTarget::Symbol(SymbolSelector::Name(
                escaped_name.to_owned(),
            )));
        }
        return match parse_canonical_u16(rest) {
            Some(id) => Ok(EntityTarget::Symbol(SymbolSelector::Id(CharacterId(id)))),
            None => Ok(EntityTarget::Symbol(SymbolSelector::Name(rest.to_owned()))),
        };
    }

    if let Some(rest) = path.strip_prefix("as3/") {
        if rest.is_empty() {
            return Err(UriParseError::InvalidEntityPath(path.to_owned()));
        }
        return match rest.split_once('#') {
            Some((cls, member)) => {
                if cls.is_empty() || member.is_empty() {
                    return Err(UriParseError::InvalidEntityPath(path.to_owned()));
                }
                Ok(EntityTarget::As3 {
                    class_name: unescape_as3_class_name(cls),
                    member: Some(member.to_owned()),
                })
            }
            None => Ok(EntityTarget::As3 {
                class_name: unescape_as3_class_name(rest),
                member: None,
            }),
        };
    }

    if let Some(rest) = path.strip_prefix("as2/") {
        return Ok(EntityTarget::As2(parse_as2_target(rest, path)?));
    }

    if let Some(rest) = path.strip_prefix("binary/") {
        return Ok(EntityTarget::Binary(parse_char_id(rest)?));
    }

    if let Some(rest) = path.strip_prefix("asset/") {
        let (kind_str, id_str) = rest
            .split_once('/')
            .ok_or_else(|| UriParseError::InvalidEntityPath(path.to_owned()))?;
        let kind = match kind_str {
            "bitmap" => AssetUriKind::Bitmap,
            "sound" => AssetUriKind::Sound,
            "font" => AssetUriKind::Font,
            "video" => AssetUriKind::Video,
            _ => return Err(UriParseError::InvalidEntityPath(path.to_owned())),
        };
        let id = parse_char_id(id_str)?;
        return Ok(EntityTarget::Asset { kind, id });
    }

    Err(UriParseError::InvalidEntityPath(path.to_owned()))
}

fn parse_bracketed<'a>(s: &'a str, prefix: &str, full_path: &str) -> Result<(&'a str, &'a str), UriParseError> {
    let rest = s
        .strip_prefix(prefix)
        .and_then(|r| r.strip_prefix('['))
        .ok_or_else(|| UriParseError::InvalidEntityPath(full_path.to_owned()))?;
    let (inner, after) = rest
        .split_once(']')
        .ok_or_else(|| UriParseError::InvalidEntityPath(full_path.to_owned()))?;
    if inner.is_empty() {
        return Err(UriParseError::InvalidEntityPath(full_path.to_owned()));
    }
    Ok((inner, after))
}

fn parse_as2_target(s: &str, full_path: &str) -> Result<As2Target, UriParseError> {
    if let Some(rest) = s.strip_prefix("root.") {
        if rest.starts_with("frame[") {
            let (frame_str, after) = parse_bracketed(rest, "frame", full_path)?;
            let after_dot = after
                .strip_prefix('.')
                .ok_or_else(|| UriParseError::InvalidEntityPath(full_path.to_owned()))?;
            let (action_str, tail) = parse_bracketed(after_dot, "action", full_path)?;
            if !tail.is_empty() {
                return Err(UriParseError::InvalidEntityPath(full_path.to_owned()));
            }
            let frame = parse_canonical_u16(frame_str)
                .ok_or_else(|| UriParseError::InvalidIndex(frame_str.to_owned()))?;
            let action_index = parse_canonical_u32(action_str)?;
            return Ok(As2Target::RootFrameAction {
                frame,
                action_index,
            });
        }
        if rest.starts_with("depth[") {
            let (depth_str, after) = parse_bracketed(rest, "depth", full_path)?;
            let after_dot = after
                .strip_prefix('.')
                .ok_or_else(|| UriParseError::InvalidEntityPath(full_path.to_owned()))?;
            let (event, tail) = parse_bracketed(after_dot, "on", full_path)?;
            if !tail.is_empty() {
                return Err(UriParseError::InvalidEntityPath(full_path.to_owned()));
            }
            let depth = parse_canonical_u16(depth_str)
                .ok_or_else(|| UriParseError::InvalidIndex(depth_str.to_owned()))?;
            return Ok(As2Target::RootClipEvent {
                depth,
                event: event.to_owned(),
            });
        }
        return Err(UriParseError::InvalidEntityPath(full_path.to_owned()));
    }

    if s.starts_with("symbol[") {
        let (sym_str, after) = parse_bracketed(s, "symbol", full_path)?;
        let symbol = parse_char_id(sym_str)?;
        let rest = after
            .strip_prefix('.')
            .ok_or_else(|| UriParseError::InvalidEntityPath(full_path.to_owned()))?;
        if rest == "init" {
            return Ok(As2Target::SymbolInit { symbol });
        }
        if rest.starts_with("frame[") {
            let (frame_str, after_f) = parse_bracketed(rest, "frame", full_path)?;
            let after_dot = after_f
                .strip_prefix('.')
                .ok_or_else(|| UriParseError::InvalidEntityPath(full_path.to_owned()))?;
            let (action_str, tail) = parse_bracketed(after_dot, "action", full_path)?;
            if !tail.is_empty() {
                return Err(UriParseError::InvalidEntityPath(full_path.to_owned()));
            }
            let frame = parse_canonical_u16(frame_str)
                .ok_or_else(|| UriParseError::InvalidIndex(frame_str.to_owned()))?;
            let action_index = parse_canonical_u32(action_str)?;
            return Ok(As2Target::SymbolFrameAction {
                symbol,
                frame,
                action_index,
            });
        }
        if rest.starts_with("depth[") {
            let (depth_str, after_d) = parse_bracketed(rest, "depth", full_path)?;
            let after_dot = after_d
                .strip_prefix('.')
                .ok_or_else(|| UriParseError::InvalidEntityPath(full_path.to_owned()))?;
            let (event, tail) = parse_bracketed(after_dot, "on", full_path)?;
            if !tail.is_empty() {
                return Err(UriParseError::InvalidEntityPath(full_path.to_owned()));
            }
            let depth = parse_canonical_u16(depth_str)
                .ok_or_else(|| UriParseError::InvalidIndex(depth_str.to_owned()))?;
            return Ok(As2Target::SymbolClipEvent {
                symbol,
                depth,
                event: event.to_owned(),
            });
        }
        return Err(UriParseError::InvalidEntityPath(full_path.to_owned()));
    }

    if s.starts_with("button[") {
        let (btn_str, after) = parse_bracketed(s, "button", full_path)?;
        let button = parse_char_id(btn_str)?;
        let rest = after
            .strip_prefix('.')
            .ok_or_else(|| UriParseError::InvalidEntityPath(full_path.to_owned()))?;
        let (cond_str, tail) = parse_bracketed(rest, "cond", full_path)?;
        if !tail.is_empty() {
            return Err(UriParseError::InvalidEntityPath(full_path.to_owned()));
        }
        let cond_index = parse_canonical_u32(cond_str)?;
        return Ok(As2Target::ButtonCond { button, cond_index });
    }

    Err(UriParseError::InvalidEntityPath(full_path.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_uri_variants() {
        let cases = [
            "swf://main/stage",
            "swf://ui_shop/symbol/142",
            "swf://ui_shop/symbol/ui.ShopPanel",
            "swf://main/as3/game.Hero",
            "swf://main/as3/game.Hero#takeDamage",
            "swf://main/as3/game.Hero#ns#12::a",
            "swf://skill_10/as2/root.frame[1].action[0]",
            "swf://skill_10/as2/root.depth[2].on[enterFrame]",
            "swf://main/as2/symbol[142].init",
            "swf://main/as2/symbol[142].frame[3].action[0]",
            "swf://main/as2/symbol[142].depth[4].on[press]",
            "swf://main/as2/button[87].cond[0]",
            "swf://main/binary/42",
            "swf://main/asset/bitmap/7",
            "swf://main/asset/sound/8",
            "swf://main/asset/font/9",
            "swf://main/asset/video/10",
        ];

        for raw in cases {
            let parsed: AfdecUri = raw.parse().unwrap_or_else(|e| panic!("failed {raw}: {e}"));
            assert_eq!(parsed.to_string(), raw);

            let json = serde_json::to_string(&parsed).expect("serialize uri");
            let back: AfdecUri = serde_json::from_str(&json).expect("deserialize uri");
            assert_eq!(back, parsed);
        }
    }

    #[test]
    fn symbol_and_code_uri_conversions() {
        let sym: SymbolUri = "swf://main/symbol/ui.ShopPanel".parse().expect("symbol uri");
        assert_eq!(sym.to_string(), "swf://main/symbol/ui.ShopPanel");
        let generic: AfdecUri = sym.clone().into();
        assert_eq!(SymbolUri::try_from(generic).expect("back to symbol"), sym);

        let stage: SymbolUri = "swf://main/stage".parse().expect("stage uri");
        assert_eq!(stage, SymbolUri::stage("main"));

        let code: CodeUri = "swf://main/as3/game.Hero#ns#12::a"
            .parse()
            .expect("code uri");
        assert_eq!(code.to_string(), "swf://main/as3/game.Hero#ns#12::a");
        let generic_code: AfdecUri = code.clone().into();
        assert!(SymbolUri::try_from(generic_code.clone()).is_err());
        assert_eq!(CodeUri::try_from(generic_code).expect("back to code"), code);
    }

    #[test]
    fn reject_invalid_uris() {
        let bad = [
            "http://main/stage",
            "swf://main",
            "swf:///stage",
            "swf://../stage",
            "swf://bad alias/stage",
            "swf://main/unknown/1",
            "swf://main/symbol/",
            "swf://main/as3/",
            "swf://main/as3/Foo#",
            "swf://main/as3/#bar",
            "swf://main/binary/99999",
            "swf://main/asset/mesh/1",
            "swf://main/as2/symbol[1].bad",
        ];
        for raw in bad {
            assert!(
                raw.parse::<AfdecUri>().is_err(),
                "expected invalid URI to fail: {raw}"
            );
        }
    }

    #[test]
    fn bijective_numeric_symbol_names_and_hash_class_names() {
        let num_sym = SymbolUri::from_name("main", "142");
        assert_eq!(num_sym.to_string(), "swf://main/symbol/name:142");
        assert_eq!(
            num_sym.to_string().parse::<SymbolUri>().expect("parse name:142"),
            num_sym
        );

        let prefixed_sym = SymbolUri::from_name("main", "name:hero");
        assert_eq!(prefixed_sym.to_string(), "swf://main/symbol/name:name:hero");
        assert_eq!(
            prefixed_sym
                .to_string()
                .parse::<SymbolUri>()
                .expect("parse name:name:hero"),
            prefixed_sym
        );

        for cls in ["obf#1::Hero", "a%23b", "a%2523b", "foo%bar#baz"] {
            for member in [None, Some("run".to_owned()), Some("ns#2::x".to_owned())] {
                let u = CodeUri::as3("main", cls, member.clone());
                let s = u.to_string();
                let parsed: CodeUri = s.parse().unwrap_or_else(|e| panic!("parse {s}: {e}"));
                assert_eq!(parsed, u);
            }
        }
    }
}
