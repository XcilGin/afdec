//! 100% safe (`#![forbid(unsafe_code)]`), cancel-safe async byte framing & HTTP/1.1 + SSE
//! wire primitives built strictly on `tokio::io::{AsyncRead, AsyncWrite, ReadBuf}` without
//! requiring `tokio/io-util` or `unsafe` `hyper` adapters.

use afdec_proto::FramingMode;
use std::future::poll_fn;
use std::io;
use std::pin::Pin;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

/// Maximum single JSON-RPC / HTTP request payload size (64 MiB).
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const READ_CHUNK_BYTES: usize = 16 * 1024;

/// Outcome of reading one RPC frame when oversize or malformed frames are recovered non-fatally.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadRpcFrame {
    Frame(Vec<u8>),
    TooLarge,
    InvalidFrame(String),
    Eof,
}

/// Outcome of reading one MCP `stdio` frame (auto-detecting NDJSON vs LSP `Content-Length`)
/// while recovering non-fatally from oversized payloads or malformed LSP headers.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadMcpFrame {
    Frame(Vec<u8>, FramingMode),
    TooLarge(FramingMode),
    InvalidFrame(FramingMode, String),
    Eof,
}

/// Cancel-safe buffered stream accumulator supporting NDJSON, LSP `Content-Length`, and HTTP/1.1.
#[derive(Debug, Default)]
pub struct FrameBuffer {
    buf: Vec<u8>,
    discarding_oversize_ndjson: bool,
}

impl FrameBuffer {
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(READ_CHUNK_BYTES),
            discarding_oversize_ndjson: false,
        }
    }

    /// Clears buffered bytes and resets oversized-line discard state after a framing error.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.discarding_oversize_ndjson = false;
    }

    /// Drains any non-whitespace trailing NDJSON line remaining at clean EOF.
    pub fn take_trailing_ndjson(&mut self) -> Option<Vec<u8>> {
        if self.buf.is_empty() {
            return None;
        }
        let mut rem = std::mem::take(&mut self.buf);
        while matches!(rem.last(), Some(b'\n' | b'\r')) {
            rem.pop();
        }
        if rem.iter().all(|b| b.is_ascii_whitespace()) {
            None
        } else {
            Some(rem)
        }
    }

    /// Appends raw bytes directly into the frame buffer (also used by deterministic unit tests
    /// for split-chunk / sticky-packet verification).
    pub fn push_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.buf.len().saturating_add(bytes.len()) > MAX_FRAME_BYTES + 65536 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incoming frame exceeded 64 MiB limit",
            ));
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    /// Reads one chunk from `reader` into the internal buffer (cancel-safe: never drops bytes).
    /// Returns `Ok(0)` on clean EOF.
    pub async fn read_more<R: AsyncRead + Unpin>(&mut self, reader: &mut R) -> io::Result<usize> {
        let mut tmp = [0u8; READ_CHUNK_BYTES];
        let n = poll_fn(|cx| {
            let mut rbuf = ReadBuf::new(&mut tmp);
            match Pin::new(&mut *reader).poll_read(cx, &mut rbuf) {
                std::task::Poll::Ready(Ok(())) => std::task::Poll::Ready(Ok(rbuf.filled().len())),
                std::task::Poll::Ready(Err(e)) => std::task::Poll::Ready(Err(e)),
                std::task::Poll::Pending => std::task::Poll::Pending,
            }
        })
        .await?;
        if n > 0 {
            self.push_bytes(&tmp[..n])?;
        }
        Ok(n)
    }

    /// Attempts to extract the next complete NDJSON line without performing I/O.
    pub fn try_pop_ndjson(&mut self) -> Option<Vec<u8>> {
        loop {
            let pos = self.buf.iter().position(|&b| b == b'\n')?;
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if line.iter().all(|b| b.is_ascii_whitespace()) {
                continue;
            }
            return Some(line);
        }
    }

    /// Attempts to extract the next complete LSP (`Content-Length: N\r\n\r\n<body>`) frame.
    ///
    /// Uses exact UTF-8 **byte** length for `Content-Length` so multi-byte Chinese/Unicode
    /// characters across split or sticky packets never misalign frame boundaries.
    pub fn try_pop_lsp(&mut self) -> io::Result<Option<Vec<u8>>> {
        // Trim leading empty lines before headers
        while self.buf.starts_with(b"\r\n") {
            self.buf.drain(..2);
        }
        while self.buf.starts_with(b"\n") {
            self.buf.drain(..1);
        }
        let Some((hdr_end, sep_len)) = find_header_end(&self.buf) else {
            if self.buf.len() > 8192 {
                self.buf.clear();
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "LSP header block exceeded 8 KiB without terminator",
                ));
            }
            return Ok(None);
        };
        let header_str = match std::str::from_utf8(&self.buf[..hdr_end]) {
            Ok(s) => s,
            Err(e) => {
                let msg = format!("non-UTF8 LSP header: {e}");
                self.buf.drain(..hdr_end + sep_len);
                return Err(io::Error::new(io::ErrorKind::InvalidData, msg));
            }
        };
        let content_len = match parse_content_length_header(header_str) {
            Ok(Some(len)) => len,
            Ok(None) => {
                self.buf.drain(..hdr_end + sep_len);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing Content-Length header in LSP frame",
                ));
            }
            Err(e) => {
                self.buf.drain(..hdr_end + sep_len);
                return Err(e);
            }
        };
        if content_len > MAX_FRAME_BYTES {
            self.buf.clear();
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("LSP Content-Length {content_len} exceeds 64 MiB limit"),
            ));
        }
        let body_start = hdr_end + sep_len;
        if self.buf.len() < body_start + content_len {
            return Ok(None);
        }
        self.buf.drain(..body_start);
        let body: Vec<u8> = self.buf.drain(..content_len).collect();
        Ok(Some(body))
    }

    /// Reads the next complete frame using explicit [`FramingMode`].
    /// Returns `Ok(None)` on clean EOF.
    pub async fn read_rpc_frame<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
        framing: FramingMode,
    ) -> io::Result<Option<Vec<u8>>> {
        loop {
            match framing {
                FramingMode::Ndjson => {
                    if let Some(frame) = self.try_pop_ndjson() {
                        return Ok(Some(frame));
                    }
                }
                FramingMode::Lsp => {
                    if let Some(frame) = self.try_pop_lsp()? {
                        return Ok(Some(frame));
                    }
                }
            }
            let n = self.read_more(reader).await?;
            if n == 0 {
                if framing == FramingMode::Ndjson && !self.buf.is_empty() {
                    let rem = std::mem::take(&mut self.buf);
                    if !rem.iter().all(|b| b.is_ascii_whitespace()) {
                        return Ok(Some(rem));
                    }
                } else if framing == FramingMode::Lsp
                    && !self.buf.iter().all(|b| b.is_ascii_whitespace())
                {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated LSP frame at EOF",
                    ));
                }
                return Ok(None);
            }
        }
    }

    /// Reads the next complete frame using explicit [`FramingMode`], recovering gracefully
    /// from oversized (>64 MiB) payloads or malformed LSP headers without killing the daemon connection.
    pub async fn read_rpc_frame_resilient<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
        framing: FramingMode,
    ) -> io::Result<ReadRpcFrame> {
        if framing == FramingMode::Lsp {
            loop {
                match self.try_pop_lsp() {
                    Ok(Some(f)) => return Ok(ReadRpcFrame::Frame(f)),
                    Ok(None) => {}
                    Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                        return Ok(ReadRpcFrame::InvalidFrame(e.to_string()));
                    }
                    Err(e) => return Err(e),
                }

                let mut tmp = [0u8; READ_CHUNK_BYTES];
                let n = poll_fn(|cx| {
                    let mut rbuf = ReadBuf::new(&mut tmp);
                    match Pin::new(&mut *reader).poll_read(cx, &mut rbuf) {
                        std::task::Poll::Ready(Ok(())) => {
                            std::task::Poll::Ready(Ok(rbuf.filled().len()))
                        }
                        std::task::Poll::Ready(Err(e)) => std::task::Poll::Ready(Err(e)),
                        std::task::Poll::Pending => std::task::Poll::Pending,
                    }
                })
                .await?;

                if n == 0 {
                    if !self.buf.iter().all(|b| b.is_ascii_whitespace()) {
                        self.buf.clear();
                        return Ok(ReadRpcFrame::InvalidFrame(
                            "truncated LSP frame at EOF".to_owned(),
                        ));
                    }
                    self.buf.clear();
                    return Ok(ReadRpcFrame::Eof);
                }

                if self.buf.len().saturating_add(n) > MAX_FRAME_BYTES + 65536 {
                    self.buf.clear();
                    return Ok(ReadRpcFrame::TooLarge);
                }
                self.buf.extend_from_slice(&tmp[..n]);
            }
        }

        loop {
            if !self.discarding_oversize_ndjson {
                if let Some(frame) = self.try_pop_ndjson() {
                    return Ok(ReadRpcFrame::Frame(frame));
                }
            }

            let mut tmp = [0u8; READ_CHUNK_BYTES];
            let n = poll_fn(|cx| {
                let mut rbuf = ReadBuf::new(&mut tmp);
                match Pin::new(&mut *reader).poll_read(cx, &mut rbuf) {
                    std::task::Poll::Ready(Ok(())) => {
                        std::task::Poll::Ready(Ok(rbuf.filled().len()))
                    }
                    std::task::Poll::Ready(Err(e)) => std::task::Poll::Ready(Err(e)),
                    std::task::Poll::Pending => std::task::Poll::Pending,
                }
            })
            .await?;

            if n == 0 {
                if self.discarding_oversize_ndjson {
                    self.discarding_oversize_ndjson = false;
                    self.buf.clear();
                    return Ok(ReadRpcFrame::TooLarge);
                }
                if !self.buf.is_empty() {
                    let rem = std::mem::take(&mut self.buf);
                    if !rem.iter().all(|b| b.is_ascii_whitespace()) {
                        return Ok(ReadRpcFrame::Frame(rem));
                    }
                }
                return Ok(ReadRpcFrame::Eof);
            }

            let chunk = &tmp[..n];
            if self.discarding_oversize_ndjson {
                if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
                    self.discarding_oversize_ndjson = false;
                    if nl + 1 < chunk.len() {
                        self.buf.extend_from_slice(&chunk[nl + 1..]);
                    }
                    return Ok(ReadRpcFrame::TooLarge);
                }
                continue;
            }

            if self.buf.len().saturating_add(n) > MAX_FRAME_BYTES {
                self.buf.clear();
                if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
                    if nl + 1 < chunk.len() {
                        self.buf.extend_from_slice(&chunk[nl + 1..]);
                    }
                    return Ok(ReadRpcFrame::TooLarge);
                }
                self.discarding_oversize_ndjson = true;
                continue;
            }

            self.buf.extend_from_slice(chunk);
        }
    }

    /// Reads an MCP `stdio` frame, supporting standard NDJSON while transparently auto-detecting
    /// `Content-Length:` / `Content-Type:` LSP headers if sent by an MCP host.
    ///
    /// Unlike naive first-character checks, malformed NDJSON lines starting with ASCII letters
    /// (e.g. `invalid\n`) are immediately recognized as NDJSON rather than stalling for `\r\n\r\n`.
    pub async fn read_mcp_frame<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
    ) -> io::Result<Option<(Vec<u8>, FramingMode)>> {
        loop {
            // Trim leading whitespace/newlines before sniffing framing
            let ws_prefix = self
                .buf
                .iter()
                .take_while(|&&b| b == b'\r' || b == b'\n' || b == b' ' || b == b'\t')
                .count();
            if ws_prefix > 0 {
                self.buf.drain(..ws_prefix);
            }

            if !self.buf.is_empty() {
                match sniff_lsp_or_ndjson(&self.buf) {
                    SniffKind::Lsp => {
                        if let Some(frame) = self.try_pop_lsp()? {
                            return Ok(Some((frame, FramingMode::Lsp)));
                        }
                    }
                    SniffKind::Ndjson => {
                        if let Some(frame) = self.try_pop_ndjson() {
                            return Ok(Some((frame, FramingMode::Ndjson)));
                        }
                    }
                    SniffKind::NeedMoreBytes => {
                        // Partial prefix of `Content-Length:` or `Content-Type:` without `\n` yet
                    }
                }
            }

            let n = self.read_more(reader).await?;
            if n == 0 {
                if !self.buf.is_empty() {
                    let rem = std::mem::take(&mut self.buf);
                    if !rem.iter().all(|b| b.is_ascii_whitespace()) {
                        return Ok(Some((rem, FramingMode::Ndjson)));
                    }
                }
                return Ok(None);
            }
        }
    }

    /// Resilient MCP `stdio` reader that auto-detects NDJSON vs LSP `Content-Length` while
    /// converting oversized (>64 MiB) lines or malformed LSP headers into non-fatal outcomes
    /// so `afdec mcp` never exits on a single malformed request.
    pub async fn read_mcp_frame_resilient<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
    ) -> io::Result<ReadMcpFrame> {
        loop {
            if !self.discarding_oversize_ndjson {
                let ws_prefix = self
                    .buf
                    .iter()
                    .take_while(|&&b| b == b'\r' || b == b'\n' || b == b' ' || b == b'\t')
                    .count();
                if ws_prefix > 0 {
                    self.buf.drain(..ws_prefix);
                }

                if !self.buf.is_empty() {
                    match sniff_lsp_or_ndjson(&self.buf) {
                        SniffKind::Lsp => match self.try_pop_lsp() {
                            Ok(Some(frame)) => {
                                return Ok(ReadMcpFrame::Frame(frame, FramingMode::Lsp));
                            }
                            Ok(None) => {}
                            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                                return Ok(ReadMcpFrame::InvalidFrame(
                                    FramingMode::Lsp,
                                    e.to_string(),
                                ));
                            }
                            Err(e) => return Err(e),
                        },
                        SniffKind::Ndjson => {
                            if let Some(frame) = self.try_pop_ndjson() {
                                return Ok(ReadMcpFrame::Frame(frame, FramingMode::Ndjson));
                            }
                        }
                        SniffKind::NeedMoreBytes => {}
                    }
                }
            }

            let mut tmp = [0u8; READ_CHUNK_BYTES];
            let n = poll_fn(|cx| {
                let mut rbuf = ReadBuf::new(&mut tmp);
                match Pin::new(&mut *reader).poll_read(cx, &mut rbuf) {
                    std::task::Poll::Ready(Ok(())) => {
                        std::task::Poll::Ready(Ok(rbuf.filled().len()))
                    }
                    std::task::Poll::Ready(Err(e)) => std::task::Poll::Ready(Err(e)),
                    std::task::Poll::Pending => std::task::Poll::Pending,
                }
            })
            .await?;

            if n == 0 {
                if self.discarding_oversize_ndjson {
                    self.discarding_oversize_ndjson = false;
                    self.buf.clear();
                    return Ok(ReadMcpFrame::TooLarge(FramingMode::Ndjson));
                }
                if !self.buf.is_empty() {
                    let rem = std::mem::take(&mut self.buf);
                    if !rem.iter().all(|b| b.is_ascii_whitespace()) {
                        if sniff_lsp_or_ndjson(&rem) == SniffKind::Lsp {
                            return Ok(ReadMcpFrame::InvalidFrame(
                                FramingMode::Lsp,
                                "truncated LSP frame at EOF".to_owned(),
                            ));
                        }
                        return Ok(ReadMcpFrame::Frame(rem, FramingMode::Ndjson));
                    }
                }
                return Ok(ReadMcpFrame::Eof);
            }

            let chunk = &tmp[..n];
            if self.discarding_oversize_ndjson {
                if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
                    self.discarding_oversize_ndjson = false;
                    if nl + 1 < chunk.len() {
                        self.buf.extend_from_slice(&chunk[nl + 1..]);
                    }
                    return Ok(ReadMcpFrame::TooLarge(FramingMode::Ndjson));
                }
                continue;
            }

            if self.buf.len().saturating_add(n) > MAX_FRAME_BYTES + 65536 {
                let was_lsp = sniff_lsp_or_ndjson(&self.buf) == SniffKind::Lsp;
                self.buf.clear();
                if was_lsp {
                    return Ok(ReadMcpFrame::TooLarge(FramingMode::Lsp));
                }
                if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
                    if nl + 1 < chunk.len() {
                        self.buf.extend_from_slice(&chunk[nl + 1..]);
                    }
                    return Ok(ReadMcpFrame::TooLarge(FramingMode::Ndjson));
                }
                self.discarding_oversize_ndjson = true;
                continue;
            }

            self.buf.extend_from_slice(chunk);
        }
    }

    /// Reads one HTTP/1.1 request (`Content-Length` or `Transfer-Encoding: chunked`).
    /// Returns `Ok(None)` on clean EOF between requests.
    pub async fn read_http_request<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
    ) -> io::Result<Option<HttpRequest>> {
        loop {
            if let Some((hdr_end, sep_len)) = find_header_end(&self.buf) {
                let header_bytes = self.buf[..hdr_end].to_vec();
                let header_str = std::str::from_utf8(&header_bytes).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid UTF-8 HTTP headers: {e}"),
                    )
                })?;
                let mut lines = header_str.lines();
                let req_line = lines.next().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "empty HTTP request line")
                })?;
                let mut parts = req_line.split_whitespace();
                let method = parts
                    .next()
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "missing HTTP method")
                    })?
                    .to_ascii_uppercase();
                let path = parts
                    .next()
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "missing HTTP path")
                    })?
                    .to_owned();

                let mut headers: Vec<(String, String)> = Vec::new();
                for line in lines {
                    if let Some((k, v)) = line.split_once(':') {
                        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_owned()));
                    }
                }

                let is_chunked = headers.iter().any(|(k, v)| {
                    k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked")
                });
                let content_length = match headers.iter().find(|(k, _)| k == "content-length") {
                    Some((_, v)) => v.parse::<usize>().map_err(|e| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid HTTP Content-Length `{v}`: {e}"),
                        )
                    })?,
                    None => 0,
                };
                if content_length > MAX_FRAME_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "HTTP Content-Length exceeds 64 MiB limit",
                    ));
                }

                self.buf.drain(..hdr_end + sep_len);

                let body = if is_chunked {
                    self.read_chunked_body(reader).await?
                } else if content_length > 0 {
                    while self.buf.len() < content_length {
                        if self.read_more(reader).await? == 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "truncated HTTP request body",
                            ));
                        }
                    }
                    self.buf.drain(..content_length).collect()
                } else {
                    Vec::new()
                };

                return Ok(Some(HttpRequest {
                    method,
                    path,
                    headers,
                    body,
                }));
            }

            if self.buf.len() > 65536 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "HTTP request headers exceeded 64 KiB limit",
                ));
            }

            let n = self.read_more(reader).await?;
            if n == 0 {
                return Ok(None);
            }
        }
    }

    async fn read_chunked_body<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
    ) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        loop {
            let line = loop {
                if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                    let mut raw: Vec<u8> = self.buf.drain(..=pos).collect();
                    if raw.last() == Some(&b'\n') {
                        raw.pop();
                    }
                    if raw.last() == Some(&b'\r') {
                        raw.pop();
                    }
                    break raw;
                }
                if self.read_more(reader).await? == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "EOF in chunked HTTP body",
                    ));
                }
            };
            let size_str = std::str::from_utf8(&line)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let chunk_len = usize::from_str_radix(size_str, 16)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad hex chunk size"))?;
            if chunk_len == 0 {
                // Consume optional trailer lines until an empty line (`\r\n` or `\n`)
                loop {
                    if self.buf.starts_with(b"\r\n") {
                        self.buf.drain(..2);
                        break;
                    }
                    if self.buf.starts_with(b"\n") {
                        self.buf.drain(..1);
                        break;
                    }
                    if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                        self.buf.drain(..=pos);
                        continue;
                    }
                    if self.read_more(reader).await? == 0 {
                        break;
                    }
                }
                break;
            }
            if out.len().saturating_add(chunk_len) > MAX_FRAME_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "chunked HTTP body exceeds 64 MiB limit",
                ));
            }
            while self.buf.len() < chunk_len + 1 {
                if self.read_more(reader).await? == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated HTTP chunk data",
                    ));
                }
            }
            if self.buf[chunk_len] == b'\r'
                && self.buf.len() < chunk_len + 2
                && self.read_more(reader).await? == 0
            {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated HTTP chunk CRLF",
                ));
            }
            out.extend(self.buf.drain(..chunk_len));
            if self.buf.starts_with(b"\r\n") {
                self.buf.drain(..2);
            } else if self.buf.starts_with(b"\n") {
                self.buf.drain(..1);
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing line terminator after HTTP chunk payload",
                ));
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SniffKind {
    Lsp,
    Ndjson,
    NeedMoreBytes,
}

fn sniff_lsp_or_ndjson(buf: &[u8]) -> SniffKind {
    const PREFIX_CL: &[u8] = b"content-length:";
    const PREFIX_CT: &[u8] = b"content-type:";

    if buf.len() >= PREFIX_CL.len() && buf[..PREFIX_CL.len()].eq_ignore_ascii_case(PREFIX_CL) {
        return SniffKind::Lsp;
    }
    if buf.len() >= PREFIX_CT.len() && buf[..PREFIX_CT.len()].eq_ignore_ascii_case(PREFIX_CT) {
        return SniffKind::Lsp;
    }

    let matches_cl_prefix =
        buf.len() < PREFIX_CL.len() && PREFIX_CL[..buf.len()].eq_ignore_ascii_case(buf);
    let matches_ct_prefix =
        buf.len() < PREFIX_CT.len() && PREFIX_CT[..buf.len()].eq_ignore_ascii_case(buf);

    if (matches_cl_prefix || matches_ct_prefix) && !buf.contains(&b'\n') {
        SniffKind::NeedMoreBytes
    } else {
        SniffKind::Ndjson
    }
}

/// Parsed HTTP/1.1 request.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, lower_name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == lower_name)
            .map(|(_, v)| v.as_str())
    }
}

/// Encodes a JSON payload into an NDJSON or LSP `Content-Length` wire frame.
pub fn encode_rpc_frame(framing: FramingMode, json_bytes: &[u8]) -> Vec<u8> {
    match framing {
        FramingMode::Ndjson => {
            let mut out = Vec::with_capacity(json_bytes.len() + 1);
            out.extend_from_slice(json_bytes);
            out.push(b'\n');
            out
        }
        FramingMode::Lsp => {
            let header = format!("Content-Length: {}\r\n\r\n", json_bytes.len());
            let mut out = Vec::with_capacity(header.len() + json_bytes.len());
            out.extend_from_slice(header.as_bytes());
            out.extend_from_slice(json_bytes);
            out
        }
    }
}

/// Writes `data` completely to `writer` and flushes (100% safe `poll_fn` loop).
pub async fn write_all_and_flush<W: AsyncWrite + Unpin>(
    writer: &mut W,
    data: &[u8],
) -> io::Result<()> {
    let mut written = 0usize;
    while written < data.len() {
        let slice = &data[written..];
        let n = poll_fn(|cx| Pin::new(&mut *writer).poll_write(cx, slice)).await?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "failed to write whole frame to stream",
            ));
        }
        written += n;
    }
    poll_fn(|cx| Pin::new(&mut *writer).poll_flush(cx)).await
}

/// Formats an HTTP/1.1 fixed-length response.
pub fn format_http_response(
    status: &str,
    content_type: Option<&str>,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> Vec<u8> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Accept, Mcp-Session-Id\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n",
        body.len()
    );
    if let Some(ct) = content_type {
        head.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    let mut out = Vec::with_capacity(head.len() + body.len());
    out.extend_from_slice(head.as_bytes());
    out.extend_from_slice(body);
    out
}

/// Formats HTTP/1.1 SSE stream headers (`text/event-stream`).
pub fn format_sse_headers(session_id: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         Connection: keep-alive\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Mcp-Session-Id: {session_id}\r\n\r\n"
    )
    .into_bytes()
}

/// Formats a single SSE `event: message` frame.
pub fn format_sse_message(json_str: &str) -> Vec<u8> {
    format!("event: message\ndata: {json_str}\n\n").into_bytes()
}

fn find_header_end(buf: &[u8]) -> Option<(usize, usize)> {
    for i in 0..buf.len() {
        if i + 4 <= buf.len() && &buf[i..i + 4] == b"\r\n\r\n" {
            return Some((i, 4));
        }
        if i + 2 <= buf.len() && &buf[i..i + 2] == b"\n\n" {
            return Some((i, 2));
        }
    }
    None
}

fn parse_content_length_header(headers: &str) -> io::Result<Option<usize>> {
    for line in headers.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                let len = v.trim().parse::<usize>().map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid Content-Length value `{v}`: {e}"),
                    )
                })?;
                return Ok(Some(len));
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn frame_buffer_handles_split_sticky_and_multibyte_utf8_lsp_and_ndjson() {
        // 1. Sticky + split LSP frames containing multi-byte Chinese UTF-8
        let payload1 =
            r#"{"jsonrpc":"2.0","id":1,"method":"graph.search","params":{"query":"金庸群侠传3加强版"}}"#
                .as_bytes();
        let payload2 =
            r#"{"jsonrpc":"2.0","id":2,"method":"code.write","params":{"source":"trace(\"雷炎之怒\");"}}"#
                .as_bytes();
        let mut wire = encode_rpc_frame(FramingMode::Lsp, payload1);
        wire.extend_from_slice(&encode_rpc_frame(FramingMode::Lsp, payload2));

        // Feed 3 bytes at a time into `AsyncRead` slice to stress split-header + split-UTF8 + sticky body!
        struct TinyChunkReader<'a> {
            data: &'a [u8],
            pos: usize,
            step: usize,
        }
        impl<'a> AsyncRead for TinyChunkReader<'a> {
            fn poll_read(
                mut self: Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
                buf: &mut ReadBuf<'_>,
            ) -> std::task::Poll<io::Result<()>> {
                if self.pos >= self.data.len() {
                    return std::task::Poll::Ready(Ok(()));
                }
                let end = (self.pos + self.step).min(self.data.len());
                buf.put_slice(&self.data[self.pos..end]);
                self.pos = end;
                std::task::Poll::Ready(Ok(()))
            }
        }

        let mut reader = TinyChunkReader {
            data: &wire,
            pos: 0,
            step: 3,
        };
        let mut fb = FrameBuffer::new();
        let f1 = fb
            .read_rpc_frame(&mut reader, FramingMode::Lsp)
            .await
            .unwrap()
            .unwrap();
        let f2 = fb
            .read_rpc_frame(&mut reader, FramingMode::Lsp)
            .await
            .unwrap()
            .unwrap();
        let f3 = fb
            .read_rpc_frame(&mut reader, FramingMode::Lsp)
            .await
            .unwrap();
        assert_eq!(f1, payload1);
        assert_eq!(f2, payload2);
        assert!(f3.is_none());

        // 2. Malformed alphabetic NDJSON on MCP auto-sniffer must NOT hang waiting for LSP `\r\n\r\n`
        let bad_ndjson = b"invalid_json_line\n{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}\n";
        let mut mcp_reader = TinyChunkReader {
            data: bad_ndjson,
            pos: 0,
            step: 4,
        };
        let mut mcp_fb = FrameBuffer::new();
        let (m1, mode1) = mcp_fb
            .read_mcp_frame(&mut mcp_reader)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(mode1, FramingMode::Ndjson);
        assert_eq!(m1, b"invalid_json_line");
        let (m2, mode2) = mcp_fb
            .read_mcp_frame(&mut mcp_reader)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(mode2, FramingMode::Ndjson);
        assert_eq!(m2, b"{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}");
    }

    #[test]
    fn frame_buffer_rejects_oversized_lsp_content_length() {
        let mut fb = FrameBuffer::new();
        let malicious = format!("Content-Length: {}\r\n\r\n{{}}", MAX_FRAME_BYTES + 1);
        fb.push_bytes(malicious.as_bytes()).unwrap();
        let err = fb
            .try_pop_lsp()
            .expect_err("must reject >64MiB Content-Length");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
