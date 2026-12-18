//! Pure-Tokio `stdio` <-> local Streamable HTTP MCP bridge (`afdec mcp-proxy --url <http://...>`).
//!
//! Allows any stdio-only or version-sensitive AI CLI (`claude`, `codex`, `gemini`, `opencode`,
//! custom CLIs) to talk directly to Afdec Studio's live in-memory `DaemonCore` workspace engine.

use afdec_daemon::io_prim::{encode_rpc_frame, write_all_and_flush, FrameBuffer, ReadMcpFrame};
use afdec_proto::FramingMode;
use std::io;
use tokio::net::TcpStream;

struct ParsedHttpUrl {
    host_header: String,
    connect_addr: String,
    path: String,
}

fn parse_local_http_url(raw: &str) -> Result<ParsedHttpUrl, String> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("mcp-proxy only supports plain http:// URLs, got `{trimmed}`"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, "/mcp".to_owned()),
    };
    if authority.is_empty() {
        return Err(format!("missing host in URL `{trimmed}`"));
    }
    let connect_addr = if authority.starts_with('[') {
        if authority.contains("]:") {
            authority.to_owned()
        } else {
            format!("{authority}:80")
        }
    } else if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedHttpUrl {
        host_header: authority.to_owned(),
        connect_addr,
        path,
    })
}

/// Runs the `stdio` <-> Streamable HTTP MCP proxy until `stdin` reaches EOF.
pub async fn run_mcp_proxy(url: &str) -> io::Result<()> {
    let parsed = parse_local_http_url(url)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

    let mut stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader_buf = FrameBuffer::new();
    let mut session_id: Option<String> = None;

    loop {
        match reader_buf.read_mcp_frame_resilient(&mut stdin).await? {
            ReadMcpFrame::Frame(raw_bytes, framing) => {
                if raw_bytes.iter().all(|b| b.is_ascii_whitespace()) {
                    continue;
                }
                match forward_post_to_mcp(&parsed, &raw_bytes, &mut session_id, framing, &mut stdout)
                    .await
                {
                    Ok(()) => {}
                    Err(e) => {
                        eprintln!("[afdec mcp-proxy] HTTP forward error: {e}");
                        // Return a JSON-RPC internal error if this looked like a request with an id.
                        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw_bytes) {
                            if let Some(id) = val.get("id") {
                                let err_obj = serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": {
                                        "code": -32603,
                                        "message": format!("afdec mcp-proxy transport error: {e}")
                                    }
                                });
                                if let Ok(bytes) = serde_json::to_vec(&err_obj) {
                                    let frame = encode_rpc_frame(framing, &bytes);
                                    let _ = write_all_and_flush(&mut stdout, &frame).await;
                                }
                            }
                        }
                    }
                }
            }
            ReadMcpFrame::TooLarge(_) => {
                eprintln!("[afdec mcp-proxy] dropped oversized stdio frame (>64 MiB)");
            }
            ReadMcpFrame::InvalidFrame(_, msg) => {
                eprintln!("[afdec mcp-proxy] dropped invalid stdio frame: {msg}");
            }
            ReadMcpFrame::Eof => break,
        }
    }

    if let Some(sid) = session_id {
        let _ = send_delete_session(&parsed, &sid).await;
    }
    Ok(())
}

async fn forward_post_to_mcp(
    target: &ParsedHttpUrl,
    body: &[u8],
    session_id: &mut Option<String>,
    framing: FramingMode,
    stdout: &mut tokio::io::Stdout,
) -> io::Result<()> {
    let mut stream = TcpStream::connect(&target.connect_addr).await?;
    let _ = stream.set_nodelay(true);

    let mut req_head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n",
        target.path,
        target.host_header,
        body.len()
    );
    if let Some(sid) = session_id.as_deref() {
        req_head.push_str(&format!("Mcp-Session-Id: {sid}\r\n"));
    }
    req_head.push_str("\r\n");

    write_all_and_flush(&mut stream, req_head.as_bytes()).await?;
    write_all_and_flush(&mut stream, body).await?;

    // Read HTTP response headers + body
    let mut raw = Vec::with_capacity(4096);
    let mut tmp = [0u8; 8192];
    let (hdr_end, sep_len) = loop {
        if let Some(found) = find_header_end(&raw) {
            break found;
        }
        let n = read_chunk(&mut stream, &mut tmp).await?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "EOF before HTTP response headers",
            ));
        }
        raw.extend_from_slice(&tmp[..n]);
        if raw.len() > 65536 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP response headers exceeded 64 KiB",
            ));
        }
    };

    let header_str = std::str::from_utf8(&raw[..hdr_end])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut lines = header_str.lines();
    let status_line = lines.next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);

    let mut content_length: Option<usize> = None;
    let mut is_sse = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "mcp-session-id" && !val.is_empty() {
                *session_id = Some(val.to_owned());
            } else if kl == "content-length" {
                content_length = val.parse::<usize>().ok();
            } else if kl == "content-type" && val.to_ascii_lowercase().contains("text/event-stream")
            {
                is_sse = true;
            }
        }
    }

    let mut resp_body = raw.split_off(hdr_end + sep_len);

    if status_code == 202 || status_code == 204 {
        return Ok(());
    }

    if is_sse {
        let mut line_buf = resp_body;
        loop {
            while let Some(nl) = line_buf.iter().position(|&b| b == b'\n') {
                let mut line: Vec<u8> = line_buf.drain(..=nl).collect();
                while matches!(line.last(), Some(b'\n' | b'\r')) {
                    line.pop();
                }
                if let Ok(s) = std::str::from_utf8(&line) {
                    if let Some(payload) = s.strip_prefix("data:") {
                        let trimmed = payload.trim();
                        if !trimmed.is_empty() {
                            let frame = encode_rpc_frame(framing, trimmed.as_bytes());
                            write_all_and_flush(stdout, &frame).await?;
                        }
                    }
                }
            }
            let n = read_chunk(&mut stream, &mut tmp).await?;
            if n == 0 {
                break;
            }
            line_buf.extend_from_slice(&tmp[..n]);
        }
        return Ok(());
    }

    if let Some(cl) = content_length {
        while resp_body.len() < cl {
            let n = read_chunk(&mut stream, &mut tmp).await?;
            if n == 0 {
                break;
            }
            resp_body.extend_from_slice(&tmp[..n]);
        }
        resp_body.truncate(cl);
    } else {
        loop {
            let n = read_chunk(&mut stream, &mut tmp).await?;
            if n == 0 {
                break;
            }
            resp_body.extend_from_slice(&tmp[..n]);
        }
    }

    if !resp_body.iter().all(|b| b.is_ascii_whitespace()) {
        let frame = encode_rpc_frame(framing, &resp_body);
        write_all_and_flush(stdout, &frame).await?;
    }
    Ok(())
}

async fn send_delete_session(target: &ParsedHttpUrl, sid: &str) -> io::Result<()> {
    let mut stream = TcpStream::connect(&target.connect_addr).await?;
    let req = format!(
        "DELETE {} HTTP/1.1\r\nHost: {}\r\nMcp-Session-Id: {}\r\nConnection: close\r\n\r\n",
        target.path, target.host_header, sid
    );
    write_all_and_flush(&mut stream, req.as_bytes()).await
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

async fn read_chunk(stream: &mut TcpStream, buf: &mut [u8]) -> io::Result<usize> {
    use std::future::poll_fn;
    use std::pin::Pin;
    use tokio::io::{AsyncRead, ReadBuf};

    poll_fn(|cx| {
        let mut rbuf = ReadBuf::new(buf);
        match Pin::new(&mut *stream).poll_read(cx, &mut rbuf) {
            std::task::Poll::Ready(Ok(())) => std::task::Poll::Ready(Ok(rbuf.filled().len())),
            std::task::Poll::Ready(Err(e)) => std::task::Poll::Ready(Err(e)),
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    })
    .await
}
