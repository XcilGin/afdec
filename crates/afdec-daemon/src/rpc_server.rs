//! Local High-Speed JSON-RPC 2.0 Daemon transport layer (`--stdio`, `--socket`,
//! `#[cfg(windows)] --pipe`, `--tcp`) supporting NDJSON and LSP (`Content-Length`) framing,
//! stale Unix socket self-healing with non-socket & live-daemon protection, and clean half-close
//! EOF draining.

use crate::io_prim::{write_all_and_flush, FrameBuffer, ReadRpcFrame};
use crate::mcp_server::StreamPipeline;
use crate::session::{DaemonCore, ProtocolMode};
use afdec_proto::FramingMode;
use std::io;
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// Local JSON-RPC 2.0 daemon transport binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DaemonTransport {
    Stdio,
    Socket(PathBuf),
    Pipe(String),
    Tcp(String),
}

/// Runs the local high-speed JSON-RPC 2.0 daemon on the configured transport and framing mode.
pub async fn run_rpc_daemon(
    core: Arc<DaemonCore>,
    transport: DaemonTransport,
    framing: FramingMode,
) -> io::Result<()> {
    match transport {
        DaemonTransport::Stdio => run_stdio(core, framing).await,
        DaemonTransport::Tcp(addr) => run_tcp(core, &addr, framing).await,
        DaemonTransport::Socket(path) => run_unix_socket(core, path, framing).await,
        DaemonTransport::Pipe(name) => run_named_pipe(core, name, framing).await,
    }
}

async fn run_stdio(core: Arc<DaemonCore>, framing: FramingMode) -> io::Result<()> {
    let stdin = tokio::io::stdin();
    let stdout = tokio::io::stdout();
    serve_split_stream(core, stdin, stdout, framing).await
}

async fn run_tcp(core: Arc<DaemonCore>, addr: &str, framing: FramingMode) -> io::Result<()> {
    let listener = TcpListener::bind(addr).await?;
    let local = listener.local_addr()?;
    eprintln!("[afdec daemon] JSON-RPC TCP server listening on {local} (framing={framing:?})");
    loop {
        let (stream, _peer) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let (read_half, write_half) = stream.into_split();
        let core_clone = Arc::clone(&core);
        tokio::spawn(async move {
            if let Err(e) = serve_split_stream(core_clone, read_half, write_half, framing).await {
                eprintln!("[afdec daemon tcp] client error: {e}");
            }
        });
    }
}

/// Safely prepares a Unix Domain Socket path before binding:
/// 1. Refuses to remove regular files, directories, or symlinks (`AlreadyExists`) so accidental
///    `--socket /path/to/game.swf` NEVER destroys user files!
/// 2. If a socket file already exists, probes it with a non-destructive `UnixStream::connect`:
///    - If connection succeeds, an active server is listening -> refuses with `AddrInUse`;
///    - If connection fails (`ConnectionRefused` / stale dead socket), safely unlinks it!
#[cfg(unix)]
pub fn prepare_unix_socket_path(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::FileTypeExt;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(meta) => {
            if !meta.file_type().is_socket() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!(
                        "refusing to unlink non-socket file `{}`; choose a valid `.sock` path",
                        path.display()
                    ),
                ));
            }
            // Probe whether an active daemon is currently listening on this socket
            match std::os::unix::net::UnixStream::connect(path) {
                Ok(_live_stream) => Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    format!(
                        "Unix socket `{}` is already in use by an active daemon process",
                        path.display()
                    ),
                )),
                Err(_) => {
                    // Stale dead socket left behind by an abruptly terminated process: safe to heal
                    std::fs::remove_file(path)
                }
            }
        }
    }
}

#[cfg(unix)]
struct UnixSocketCleanupGuard {
    path: PathBuf,
    inode: Option<u64>,
}

#[cfg(unix)]
impl UnixSocketCleanupGuard {
    fn new(path: PathBuf) -> Self {
        use std::os::unix::fs::MetadataExt;
        let inode = std::fs::symlink_metadata(&path).ok().map(|m| m.ino());
        Self { path, inode }
    }
}

#[cfg(unix)]
impl Drop for UnixSocketCleanupGuard {
    fn drop(&mut self) {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        if let Ok(meta) = std::fs::symlink_metadata(&self.path) {
            if meta.file_type().is_socket()
                && self.inode.map_or(true, |expected| meta.ino() == expected)
            {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
}

#[cfg(unix)]
async fn run_unix_socket(
    core: Arc<DaemonCore>,
    path: PathBuf,
    framing: FramingMode,
) -> io::Result<()> {
    prepare_unix_socket_path(&path)?;
    let listener = tokio::net::UnixListener::bind(&path)?;
    let _cleanup_guard = UnixSocketCleanupGuard::new(path.clone());

    eprintln!(
        "[afdec daemon] JSON-RPC Unix Socket listening on {} (framing={framing:?})",
        path.display()
    );
    loop {
        let (stream, _peer) = listener.accept().await?;
        let (read_half, write_half) = stream.into_split();
        let core_clone = Arc::clone(&core);
        tokio::spawn(async move {
            if let Err(e) = serve_split_stream(core_clone, read_half, write_half, framing).await {
                eprintln!("[afdec daemon unix] client error: {e}");
            }
        });
    }
}

#[cfg(not(unix))]
async fn run_unix_socket(
    _core: Arc<DaemonCore>,
    path: PathBuf,
    _framing: FramingMode,
) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "Unix domain sockets (`{}`) are not supported on this platform; use --pipe or --tcp",
            path.display()
        ),
    ))
}

#[cfg(windows)]
async fn run_named_pipe(
    core: Arc<DaemonCore>,
    name: String,
    framing: FramingMode,
) -> io::Result<()> {
    use tokio::net::windows::named_pipe::ServerOptions;

    let pipe_path = if name.starts_with(r"\\.\pipe\") {
        name
    } else {
        format!(r"\\.\pipe\{name}")
    };
    let mut server = ServerOptions::new()
        .first_pipe_instance(true)
        .create(&pipe_path)?;
    eprintln!(
        "[afdec daemon] JSON-RPC Windows Named Pipe listening on {pipe_path} (framing={framing:?})"
    );

    loop {
        server.connect().await?;
        let connected = server;
        server = ServerOptions::new().create(&pipe_path)?;
        let core_clone = Arc::clone(&core);
        tokio::spawn(async move {
            if let Err(e) = serve_duplex_stream(core_clone, connected, framing).await {
                eprintln!("[afdec daemon pipe] client error: {e}");
            }
        });
    }
}

#[cfg(not(windows))]
async fn run_named_pipe(
    _core: Arc<DaemonCore>,
    name: String,
    _framing: FramingMode,
) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "Windows Named Pipes (`{name}`) are only supported on Windows; use --socket or --tcp"
        ),
    ))
}

/// Full-duplex split reader + causal FIFO barrier pipeline + dedicated writer task loop
/// (used by `stdio`, `TcpStream`, and `UnixStream`).
async fn serve_split_stream<R, W>(
    core: Arc<DaemonCore>,
    mut reader: R,
    mut writer: W,
    framing: FramingMode,
) -> io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Vec<u8>>();
    let pipeline = StreamPipeline::spawn(Arc::clone(&core), ProtocolMode::LocalJsonRpc, out_tx);
    let writer_core = Arc::clone(&core);
    let writer_scope = pipeline.scope_id();
    let writer_handle = tokio::spawn(async move {
        while let Some(frame) = out_rx.recv().await {
            if write_all_and_flush(&mut writer, &frame).await.is_err() {
                writer_core.cancel_all_scoped_requests(writer_scope);
                break;
            }
        }
    });

    let mut reader_buf = FrameBuffer::new();
    loop {
        match reader_buf
            .read_rpc_frame_resilient(&mut reader, framing)
            .await?
        {
            ReadRpcFrame::Frame(raw_bytes) => pipeline.ingest_raw_frame(framing, raw_bytes),
            ReadRpcFrame::TooLarge => {
                pipeline.emit_invalid_request(framing, "incoming frame exceeded 64 MiB limit")
            }
            ReadRpcFrame::InvalidFrame(msg) => pipeline.emit_invalid_request(framing, msg),
            ReadRpcFrame::Eof => break,
        }
    }

    // Drain all queued & concurrent tasks cleanly on client half-close EOF before closing writer!
    pipeline.shutdown().await;
    let _ = writer_handle.await;
    Ok(())
}

/// Cancel-safe single-handle duplex loop (used for `#[cfg(windows)] NamedPipeServer` without `io-util`).
#[allow(dead_code)]
async fn serve_duplex_stream<S>(
    core: Arc<DaemonCore>,
    mut stream: S,
    framing: FramingMode,
) -> io::Result<()>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Vec<u8>>();
    let pipeline = StreamPipeline::spawn(Arc::clone(&core), ProtocolMode::LocalJsonRpc, out_tx);
    let mut reader_buf = FrameBuffer::new();

    loop {
        // Drain any already-buffered complete frames before polling I/O
        loop {
            let popped = match framing {
                FramingMode::Ndjson => reader_buf.try_pop_ndjson(),
                FramingMode::Lsp => match reader_buf.try_pop_lsp() {
                    Ok(opt) => opt,
                    Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                        pipeline.emit_invalid_request(framing, e.to_string());
                        continue;
                    }
                    Err(e) => return Err(e),
                },
            };
            if let Some(raw_bytes) = popped {
                pipeline.ingest_raw_frame(framing, raw_bytes);
            } else {
                break;
            }
        }

        tokio::select! {
            read_res = reader_buf.read_more(&mut stream) => {
                let n = match read_res {
                    Ok(n) => n,
                    Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                        reader_buf.clear();
                        pipeline.emit_invalid_request(framing, e.to_string());
                        continue;
                    }
                    Err(e) => return Err(e),
                };
                if n == 0 {
                    // Drain any trailing un-terminated NDJSON line at EOF
                    if framing == FramingMode::Ndjson {
                        if let Some(rem) = reader_buf.take_trailing_ndjson() {
                            pipeline.ingest_raw_frame(framing, rem);
                        }
                    }
                    break;
                }
            }
            Some(out_bytes) = out_rx.recv() => {
                write_all_and_flush(&mut stream, &out_bytes).await?;
            }
        }
    }

    // Wait for all scheduled & concurrent tasks to finish and flush every response frame before exit!
    pipeline.shutdown().await;
    while let Some(out_bytes) = out_rx.recv().await {
        write_all_and_flush(&mut stream, &out_bytes).await?;
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn unix_socket_prepare_refuses_non_socket_and_active_listener_and_heals_stale_socket() {
        let pid = std::process::id();
        let dir = PathBuf::from(format!("/tmp/afdec_uds_guard_{pid}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Must NEVER delete a regular file!
        let regular_file = dir.join("precious.swf");
        std::fs::write(&regular_file, b"FWS\x09dummy").unwrap();
        let err = prepare_unix_socket_path(&regular_file)
            .expect_err("must refuse unlinking regular file");
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert!(
            regular_file.exists(),
            "regular file must remain 100% untouched"
        );

        // 2. Active bound socket must be refused with AddrInUse (not hijacked!)
        let sock_path = dir.join("test.sock");
        {
            let _live_listener = std::os::unix::net::UnixListener::bind(&sock_path).unwrap();
            let err_active = prepare_unix_socket_path(&sock_path)
                .expect_err("must refuse unlinking active listener socket");
            assert_eq!(err_active.kind(), io::ErrorKind::AddrInUse);
        }

        // 3. Once `_live_listener` drops without unlinking, `sock_path` is a stale dead socket -> must self-heal!
        assert!(sock_path.exists());
        prepare_unix_socket_path(&sock_path).expect("stale dead socket must be cleaned up");
        assert!(!sock_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
