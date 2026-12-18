//! SWF outer container compression codec (`FWS` uncompressed, `CWS` Zlib, `ZWS` Adobe LZMA1).
//!
//! Strictly implements `docs/spec/01-binary-container-and-dirty-patching.md` §1.1, including the
//! Adobe `ZWS` 12+5 byte header splicing/stripping of the omitted 8-byte LZMA uncompressed size.

use crate::error::SwfError;
use flate2::write::ZlibEncoder;
use flate2::{Decompress, FlushDecompress, Status as FlateStatus};
use std::io::Write;
use xz2::stream::{Action, LzmaOptions, Status, Stream};
use xz2::write::XzEncoder;

/// SWF container compression format determined by the 3-byte magic prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compression {
    /// `"FWS"`: uncompressed payload starting at offset 8.
    None,
    /// `"CWS"`: RFC 1950 Zlib compressed payload starting at offset 8 (SWF 6+).
    Zlib,
    /// `"ZWS"`: Adobe LZMA1 layout `[8..12]: compressed_len u32 LE`, `[12..17]: 5B lzma_props`,
    /// `[17..]: raw LZMA1 stream` (SWF 13+).
    Lzma,
}

impl Compression {
    /// Returns the 3-byte SWF magic signature.
    #[inline]
    pub const fn signature(self) -> &'static [u8; 3] {
        match self {
            Self::None => b"FWS",
            Self::Zlib => b"CWS",
            Self::Lzma => b"ZWS",
        }
    }
}

/// Decompresses a raw `.swf` file into `(compression, version, uncompressed_file_length, body_bytes)`.
pub fn decompress_swf_container(
    raw_file: &[u8],
) -> Result<(Compression, u8, u32, Vec<u8>), SwfError> {
    if raw_file.len() > u32::MAX as usize {
        return Err(SwfError::ContainerCorrupt {
            byte_offset: u32::MAX,
            detail: format!("SWF file exceeds 4 GiB limit ({} bytes)", raw_file.len()),
        });
    }
    if raw_file.len() < 8 {
        return Err(SwfError::ContainerCorrupt {
            byte_offset: 0,
            detail: format!("SWF file too short ({} bytes, minimum 8)", raw_file.len()),
        });
    }

    let compression = match &raw_file[0..3] {
        b"FWS" => Compression::None,
        b"CWS" => Compression::Zlib,
        b"ZWS" => Compression::Lzma,
        other => {
            return Err(SwfError::ContainerCorrupt {
                byte_offset: 0,
                detail: format!("invalid SWF signature {:02X?}", other),
            });
        }
    };

    let version = raw_file[3];
    let uncompressed_file_length =
        u32::from_le_bytes([raw_file[4], raw_file[5], raw_file[6], raw_file[7]]);
    if uncompressed_file_length < 8 {
        return Err(SwfError::ContainerCorrupt {
            byte_offset: 4,
            detail: format!(
                "invalid SWF uncompressed file_length {uncompressed_file_length} (< 8)"
            ),
        });
    }
    let expected_body_len = (uncompressed_file_length - 8) as usize;

    let body = match compression {
        Compression::None => {
            if raw_file.len() < uncompressed_file_length as usize {
                return Err(SwfError::ContainerCorrupt {
                    byte_offset: raw_file.len() as u32,
                    detail: format!(
                        "FWS file truncated: header declares {} bytes, file has {} bytes",
                        uncompressed_file_length,
                        raw_file.len()
                    ),
                });
            }
            raw_file[8..].to_vec()
        }
        Compression::Zlib => {
            // The file length is a bound, not a request to reserve that much memory.
            // Unlike embedded bitmap payloads, the outer stream must end cleanly.
            decompress_flate_inner(&raw_file[8..], expected_body_len, FlateMode::Cws)?
        }
        Compression::Lzma => {
            if raw_file.len() < 17 {
                return Err(SwfError::ContainerCorrupt {
                    byte_offset: raw_file.len() as u32,
                    detail: format!(
                        "ZWS header too short ({} bytes, minimum 17)",
                        raw_file.len()
                    ),
                });
            }
            let compressed_data_length =
                u32::from_le_bytes([raw_file[8], raw_file[9], raw_file[10], raw_file[11]]) as usize;
            let payload_end =
                17usize
                    .checked_add(compressed_data_length)
                    .ok_or_else(|| SwfError::ContainerCorrupt {
                        byte_offset: 8,
                        detail: "ZWS compressed_data_length overflow".to_owned(),
                    })?;
            if payload_end > raw_file.len() {
                return Err(SwfError::ContainerCorrupt {
                    byte_offset: 8,
                    detail: format!(
                        "ZWS compressed payload out of bounds: needs {} bytes, file has {} bytes",
                        payload_end,
                        raw_file.len()
                    ),
                });
            }

            // Adobe ZWS omits the standard 8-byte uncompressed size from the 13-byte .lzma header.
            // Splice the virtual 13-byte header and decode both EOPM-terminated (Adobe Animate / AIR)
            // and non-EOPM LZMA1 streams cleanly under liblzma (xz 5.2).
            let lzma_props = &raw_file[12..17];
            let raw_lzma_stream = &raw_file[17..payload_end];
            decode_zws_lzma1(lzma_props, expected_body_len, raw_lzma_stream)?
        }
    };

    Ok((compression, version, uncompressed_file_length, body))
}

fn decode_zws_lzma1_once(
    lzma_props: &[u8],
    header_unpacked_size: u64,
    expected_body_len: usize,
    raw_lzma_stream: &[u8],
) -> Result<Vec<u8>, SwfError> {
    let mut virtual_lzma = Vec::with_capacity(13 + raw_lzma_stream.len());
    virtual_lzma.extend_from_slice(lzma_props);
    virtual_lzma.extend_from_slice(&header_unpacked_size.to_le_bytes());
    virtual_lzma.extend_from_slice(raw_lzma_stream);

    let mut stream =
        Stream::new_lzma_decoder(u64::MAX).map_err(|e| SwfError::ContainerCorrupt {
            byte_offset: 12,
            detail: format!("failed to initialize LZMA1 decoder: {e}"),
        })?;
    let mut body = Vec::with_capacity(expected_body_len.min(1024 * 1024));
    let mut chunk = [0u8; 64 * 1024];
    let mut in_pos = 0usize;

    loop {
        let prev_in = stream.total_in();
        let prev_out = stream.total_out();
        let status = stream
            .process(&virtual_lzma[in_pos..], &mut chunk, Action::Finish)
            .map_err(|e| SwfError::ContainerCorrupt {
                byte_offset: 17,
                detail: format!("ZWS LZMA1 decompression failed: {e}"),
            })?;
        let consumed = (stream.total_in() - prev_in) as usize;
        let produced = (stream.total_out() - prev_out) as usize;
        in_pos += consumed;
        if body.len().saturating_add(produced) > expected_body_len {
            return Err(SwfError::ContainerCorrupt {
                byte_offset: 17,
                detail: format!(
                    "ZWS decompressed payload exceeded declared length {expected_body_len}"
                ),
            });
        }
        body.extend_from_slice(&chunk[..produced]);
        match status {
            Status::StreamEnd => break,
            Status::Ok | Status::MemNeeded => {
                if consumed == 0 && produced == 0 {
                    return Err(SwfError::ContainerCorrupt {
                        byte_offset: 17,
                        detail: "ZWS LZMA1 stream ended before StreamEnd".to_owned(),
                    });
                }
            }
            Status::GetCheck => {}
        }
    }

    if body.len() != expected_body_len {
        return Err(SwfError::ContainerCorrupt {
            byte_offset: 17,
            detail: format!(
                "ZWS decompressed body length mismatch: expected {expected_body_len}, got {}",
                body.len()
            ),
        });
    }
    Ok(body)
}

fn decode_zws_lzma1(
    lzma_props: &[u8],
    expected_body_len: usize,
    raw_lzma_stream: &[u8],
) -> Result<Vec<u8>, SwfError> {
    // Primary pass: EOPM-terminated streams (Adobe Animate/Flash/AIR ZWS and lzma_alone_encoder).
    // liblzma (xz 5.2) requires LZMA_VLI_UNKNOWN (u64::MAX) in the 13-byte header when an EOPM marker is present.
    match decode_zws_lzma1_once(lzma_props, u64::MAX, expected_body_len, raw_lzma_stream) {
        Ok(body) => Ok(body),
        Err(_) => {
            // Fallback pass: non-EOPM LZMA1 streams (writeEndMark = 0) require exact uncompressed_body_len.
            decode_zws_lzma1_once(
                lzma_props,
                expected_body_len as u64,
                expected_body_len,
                raw_lzma_stream,
            )
        }
    }
}

/// Compresses an uncompressed SWF body buffer into a full `.swf` container (`FWS` / `CWS` / `ZWS`).
pub fn compress_swf_container(
    compression: Compression,
    version: u8,
    uncompressed_body: &[u8],
    zlib_level: u32,
) -> Result<Vec<u8>, SwfError> {
    let body_len_u32 = u32::try_from(uncompressed_body.len())
        .map_err(|_| SwfError::EncodeError("SWF uncompressed body exceeds u32::MAX".to_owned()))?;
    let uncompressed_file_length = body_len_u32
        .checked_add(8)
        .ok_or_else(|| SwfError::EncodeError("SWF file length exceeds u32::MAX".to_owned()))?;

    match compression {
        Compression::None => {
            let mut out = Vec::with_capacity(8 + uncompressed_body.len());
            out.extend_from_slice(b"FWS");
            out.push(version);
            out.extend_from_slice(&uncompressed_file_length.to_le_bytes());
            out.extend_from_slice(uncompressed_body);
            Ok(out)
        }
        Compression::Zlib => {
            let mut out = Vec::with_capacity(8 + uncompressed_body.len() / 2);
            out.extend_from_slice(b"CWS");
            out.push(version);
            out.extend_from_slice(&uncompressed_file_length.to_le_bytes());
            let mut encoder =
                ZlibEncoder::new(out, flate2::Compression::new(zlib_level.min(9)));
            encoder
                .write_all(uncompressed_body)
                .map_err(|e| SwfError::EncodeError(format!("CWS Zlib compress failed: {e}")))?;
            encoder
                .finish()
                .map_err(|e| SwfError::EncodeError(format!("CWS Zlib finish failed: {e}")))
        }
        Compression::Lzma => {
            if version < 7 {
                return Err(SwfError::EncodeError(format!(
                    "ZWS (LZMA) container requires SWF version >= 13 (cannot auto-upgrade legacy SWF v{version} < 7 across AVM1 semantics boundary)"
                )));
            }
            let effective_version = version.max(13);
            let preset = zlib_level.min(9);
            let opts = LzmaOptions::new_preset(preset)
                .map_err(|e| SwfError::EncodeError(format!("LZMA1 preset init failed: {e}")))?;
            let stream = Stream::new_lzma_encoder(&opts)
                .map_err(|e| SwfError::EncodeError(format!("LZMA1 encoder init failed: {e}")))?;
            let mut encoder = XzEncoder::new_stream(Vec::new(), stream);
            encoder
                .write_all(uncompressed_body)
                .map_err(|e| SwfError::EncodeError(format!("ZWS LZMA1 write failed: {e}")))?;
            let lzma_alone = encoder
                .finish()
                .map_err(|e| SwfError::EncodeError(format!("ZWS LZMA1 finish failed: {e}")))?;
            if lzma_alone.len() < 13 {
                return Err(SwfError::EncodeError(
                    "LZMA1 encoder produced output shorter than 13-byte header".to_owned(),
                ));
            }

            // Extract 5-byte LZMA properties, strip the 8-byte uncompressed size [5..13],
            // and write Adobe ZWS header: "ZWS" + version (>=13) + uncompressed_len + compressed_len + props + payload.
            let lzma_props = &lzma_alone[0..5];
            let raw_lzma_payload = &lzma_alone[13..];
            let compressed_data_length = u32::try_from(raw_lzma_payload.len()).map_err(|_| {
                SwfError::EncodeError("ZWS compressed payload exceeds u32::MAX".to_owned())
            })?;

            let mut out = Vec::with_capacity(17 + raw_lzma_payload.len());
            out.extend_from_slice(b"ZWS");
            out.push(effective_version);
            out.extend_from_slice(&uncompressed_file_length.to_le_bytes());
            out.extend_from_slice(&compressed_data_length.to_le_bytes());
            out.extend_from_slice(lzma_props);
            out.extend_from_slice(raw_lzma_payload);
            Ok(out)
        }
    }
}

/// Decompresses a Zlib payload (used by `DefineBitsLossless`/`2`, `DefineBitsJPEG3`/`4` alpha
/// masks, and compressed binary resources) while keeping `flate2` strictly scoped in `afdec-swf`.
///
/// Tolerates wild Flash trailing bytes or truncated Adler-32 trailers once the stream reaches
/// `max_output_bytes` or exhausts compressed data after producing valid output, and falls back
/// to raw Deflate when no Zlib header is present.
pub fn decompress_zlib_payload(
    compressed: &[u8],
    max_output_bytes: usize,
) -> Result<Vec<u8>, SwfError> {
    if compressed.is_empty() || max_output_bytes == 0 {
        return Ok(Vec::new());
    }

    match decompress_flate_inner(compressed, max_output_bytes, FlateMode::ZlibPayload) {
        Ok(out) => Ok(out),
        Err(zlib_err) => decompress_flate_inner(compressed, max_output_bytes, FlateMode::RawPayload)
            .map_err(|_| zlib_err),
    }
}

enum FlateMode {
    Cws,
    ZlibPayload,
    RawPayload,
}

fn decompress_flate_inner(
    compressed: &[u8],
    max_output_bytes: usize,
    mode: FlateMode,
) -> Result<Vec<u8>, SwfError> {
    let exact_length = matches!(mode, FlateMode::Cws);
    let base_offset = if exact_length { 8 } else { 0 };
    let mut decomp = Decompress::new(!matches!(mode, FlateMode::RawPayload));
    let mut out = Vec::with_capacity(max_output_bytes.min(64 * 1024));
    let mut chunk = [0u8; 16 * 1024];
    let mut in_pos = 0usize;

    loop {
        if !exact_length && out.len() == max_output_bytes {
            return Ok(out);
        }
        // Leave room for one extra byte to distinguish stream end from overflow.
        let room = (max_output_bytes - out.len()).clamp(1, chunk.len());
        let prev_in = decomp.total_in();
        let prev_out = decomp.total_out();

        match decomp.decompress(&compressed[in_pos..], &mut chunk[..room], FlushDecompress::Sync) {
            Ok(status) => {
                let consumed = (decomp.total_in() - prev_in) as usize;
                let produced = (decomp.total_out() - prev_out) as usize;
                in_pos += consumed;
                if out.len() + produced > max_output_bytes {
                    return Err(SwfError::ContainerCorrupt {
                        byte_offset: 4,
                        detail: format!(
                            "CWS output exceeds declared body length {max_output_bytes}"
                        ),
                    });
                }
                out.extend_from_slice(&chunk[..produced]);
                match status {
                    FlateStatus::StreamEnd if exact_length && out.len() != max_output_bytes => {
                        return Err(SwfError::ContainerCorrupt {
                            byte_offset: 4,
                            detail: format!(
                                "CWS body length mismatch: expected {max_output_bytes}, got {}",
                                out.len()
                            ),
                        });
                    }
                    FlateStatus::StreamEnd => return Ok(out),
                    FlateStatus::Ok | FlateStatus::BufError => {
                        if consumed == 0 && produced == 0 {
                            if !exact_length && !out.is_empty() {
                                return Ok(out);
                            }
                            return Err(SwfError::ContainerCorrupt {
                                byte_offset: (base_offset + in_pos) as u32,
                                detail: "Zlib stream ended before StreamEnd".to_owned(),
                            });
                        }
                    }
                }
            }
            Err(e) => {
                // Embedded Flash bitmap/alpha streams produced by legacy commercial packers
                // occasionally corrupt the trailing 4-byte Adler32 checksum after emitting
                // the complete pixel buffer. Outer CWS streams (`exact_length`) still fail.
                let produced = (decomp.total_out() - prev_out) as usize;
                if !exact_length && out.len() + produced == max_output_bytes {
                    out.extend_from_slice(&chunk[..produced]);
                    return Ok(out);
                }
                return Err(SwfError::ContainerCorrupt {
                    byte_offset: (base_offset + in_pos) as u32,
                    detail: format!("Zlib payload decompression failed: {e}"),
                });
            }
        }
    }
}

/// Compresses raw bytes into a standard RFC 1950 Zlib stream (level `0..=9`).
pub fn compress_zlib_payload(raw: &[u8], level: u32) -> Result<Vec<u8>, SwfError> {
    let mut encoder = ZlibEncoder::new(Vec::new(), flate2::Compression::new(level.min(9)));
    encoder
        .write_all(raw)
        .map_err(|e| SwfError::EncodeError(format!("Zlib payload compress failed: {e}")))?;
    encoder
        .finish()
        .map_err(|e| SwfError::EncodeError(format!("Zlib payload finish failed: {e}")))
}
