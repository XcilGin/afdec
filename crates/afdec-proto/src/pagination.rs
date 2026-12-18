//! Token-budget projection (`detail_level`) and opaque cursor pagination (`docs/spec/05` §3).

use crate::base64::{decode_base64, encode_base64_url_nopad};
use crate::error::RpcErrorObject;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Default items per page (`docs/spec/05` §3).
pub const DEFAULT_PAGE_LIMIT: usize = 50;
/// Maximum items per page (`docs/spec/05` §3).
pub const MAX_PAGE_LIMIT: usize = 200;

const CURSOR_PREFIX: &str = "cur1_";

/// Token-budget projection level supported by all read endpoints (`docs/spec/05` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DetailLevel {
    /// Minimal overview counts and identifiers; prunes large child/edge/link arrays.
    Summary,
    /// Balanced default for AI agents; caps large nested arrays to compact slices.
    #[default]
    Standard,
    /// Unpruned full projection.
    Full,
}

/// Trait implemented by response types that support `detail_level` token-budget pruning.
pub trait DetailProjectable {
    fn project_detail(&mut self, level: DetailLevel);
}

/// Clamps an optional user-provided page limit to `1..=MAX_PAGE_LIMIT` (default `DEFAULT_PAGE_LIMIT`).
#[inline]
pub fn clamp_limit(limit: Option<usize>) -> usize {
    limit.unwrap_or(DEFAULT_PAGE_LIMIT).clamp(1, MAX_PAGE_LIMIT)
}

#[derive(Debug, Serialize, Deserialize)]
struct CursorPayload<'a> {
    v: u8,
    o: usize,
    s: &'a str,
}

#[derive(Debug, Deserialize)]
struct OwnedCursorPayload {
    v: u8,
    o: usize,
    s: String,
}

/// Encodes an opaque pagination cursor tied to `scope` and `offset`.
pub fn encode_cursor(offset: usize, scope: &str) -> String {
    let payload = CursorPayload {
        v: 1,
        o: offset,
        s: scope,
    };
    let json = serde_json::to_vec(&payload).unwrap_or_default();
    format!("{CURSOR_PREFIX}{}", encode_base64_url_nopad(&json))
}

/// Decodes an opaque cursor and validates its version and scope fingerprint.
pub fn decode_cursor(cursor: &str, expected_scope: &str) -> Result<usize, RpcErrorObject> {
    let b64 = cursor
        .strip_prefix(CURSOR_PREFIX)
        .ok_or_else(|| RpcErrorObject::invalid_params(format!("invalid cursor `{cursor}`")))?;
    let bytes = decode_base64(b64)
        .map_err(|e| RpcErrorObject::invalid_params(format!("corrupt cursor `{cursor}`: {e}")))?;
    let parsed: OwnedCursorPayload = serde_json::from_slice(&bytes)
        .map_err(|e| RpcErrorObject::invalid_params(format!("malformed cursor `{cursor}`: {e}")))?;
    if parsed.v != 1 || parsed.s != expected_scope {
        return Err(RpcErrorObject::invalid_params(format!(
            "cursor scope mismatch for `{cursor}`"
        )));
    }
    Ok(parsed.o)
}

/// Paginated slice result produced by [`paginate_items`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageSlice<T> {
    pub items: Vec<T>,
    pub next_cursor: Option<String>,
    pub total_count: usize,
}

/// Slices `items` according to opaque `cursor` and `limit`, emitting `next_cursor` when more remain.
pub fn paginate_items<T>(
    items: Vec<T>,
    cursor: Option<&str>,
    limit: Option<usize>,
    scope: &str,
) -> Result<PageSlice<T>, RpcErrorObject> {
    let total_count = items.len();
    let offset = match cursor {
        Some(c) if !c.trim().is_empty() => decode_cursor(c.trim(), scope)?,
        _ => 0,
    };
    let page_size = clamp_limit(limit);
    if offset >= total_count {
        return Ok(PageSlice {
            items: Vec::new(),
            next_cursor: None,
            total_count,
        });
    }
    let end = offset.saturating_add(page_size).min(total_count);
    let page_items: Vec<T> = items.into_iter().skip(offset).take(end - offset).collect();
    let next_cursor = (end < total_count).then(|| encode_cursor(end, scope));
    Ok(PageSlice {
        items: page_items,
        next_cursor,
        total_count,
    })
}
