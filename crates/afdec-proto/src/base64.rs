//! Zero-dependency, `#![forbid(unsafe_code)]` RFC 4648 Base64 codec (standard and URL-safe).

use thiserror::Error;

const STD_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Error returned when decoding an invalid Base64 string.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Base64Error {
    #[error("invalid Base64 character `{0:?}` at byte offset {1}")]
    InvalidChar(char, usize),
    #[error("invalid Base64 length ({0} non-padding symbols)")]
    InvalidLength(usize),
}

/// Encodes `input` using standard RFC 4648 Base64 with `=` padding.
pub fn encode_base64(input: &[u8]) -> String {
    encode_with_alphabet(input, STD_ALPHABET, true)
}

/// Encodes `input` using URL-safe Base64 without padding (used for opaque pagination cursors).
pub fn encode_base64_url_nopad(input: &[u8]) -> String {
    encode_with_alphabet(input, URL_ALPHABET, false)
}

fn encode_with_alphabet(input: &[u8], alphabet: &[u8; 64], pad: bool) -> String {
    if input.is_empty() {
        return String::new();
    }
    let out_len = input.len().div_ceil(3) * 4;
    let mut out = String::with_capacity(out_len);
    let mut chunks = input.chunks_exact(3);
    for chunk in &mut chunks {
        let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        out.push(alphabet[((n >> 18) & 0x3F) as usize] as char);
        out.push(alphabet[((n >> 12) & 0x3F) as usize] as char);
        out.push(alphabet[((n >> 6) & 0x3F) as usize] as char);
        out.push(alphabet[(n & 0x3F) as usize] as char);
    }
    let rem = chunks.remainder();
    match rem.len() {
        1 => {
            let n = (rem[0] as u32) << 16;
            out.push(alphabet[((n >> 18) & 0x3F) as usize] as char);
            out.push(alphabet[((n >> 12) & 0x3F) as usize] as char);
            if pad {
                out.push('=');
                out.push('=');
            }
        }
        2 => {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(alphabet[((n >> 18) & 0x3F) as usize] as char);
            out.push(alphabet[((n >> 12) & 0x3F) as usize] as char);
            out.push(alphabet[((n >> 6) & 0x3F) as usize] as char);
            if pad {
                out.push('=');
            }
        }
        _ => {}
    }
    out
}

/// Decodes standard or URL-safe Base64 (ignoring ASCII whitespace and optional `=` padding).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, Base64Error> {
    let mut sextets: Vec<u8> = Vec::with_capacity(input.len());
    let mut seen_pad = false;
    for (idx, b) in input.bytes().enumerate() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            seen_pad = true;
            continue;
        }
        if seen_pad {
            return Err(Base64Error::InvalidChar(b as char, idx));
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(Base64Error::InvalidChar(b as char, idx)),
        };
        sextets.push(val);
    }

    if sextets.len() % 4 == 1 {
        return Err(Base64Error::InvalidLength(sextets.len()));
    }

    let mut out = Vec::with_capacity((sextets.len() * 3) / 4);
    let mut chunks = sextets.chunks_exact(4);
    for chunk in &mut chunks {
        let n = ((chunk[0] as u32) << 18)
            | ((chunk[1] as u32) << 12)
            | ((chunk[2] as u32) << 6)
            | (chunk[3] as u32);
        out.push(((n >> 16) & 0xFF) as u8);
        out.push(((n >> 8) & 0xFF) as u8);
        out.push((n & 0xFF) as u8);
    }
    let rem = chunks.remainder();
    match rem.len() {
        2 => {
            let n = ((rem[0] as u32) << 18) | ((rem[1] as u32) << 12);
            out.push(((n >> 16) & 0xFF) as u8);
        }
        3 => {
            let n = ((rem[0] as u32) << 18) | ((rem[1] as u32) << 12) | ((rem[2] as u32) << 6);
            out.push(((n >> 16) & 0xFF) as u8);
            out.push(((n >> 8) & 0xFF) as u8);
        }
        _ => {}
    }
    Ok(out)
}
