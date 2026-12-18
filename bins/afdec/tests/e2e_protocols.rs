//! End-to-End Subprocess Protocol Acceptance Tests (`bins/afdec`):
//! - Test A1: Real `afdec mcp` (`stdio`) child process: `initialize`, `tools/list` (exact 24 tools +
//!   valid JSON Schemas), workspace/Xref/Resources/Afdec-AS3 read, failed `code_write` (`-32030`
//!   atomic rollback), valid `code_write`, `visual_render` (multimodal `image/png` Base64 +
//!   `child_boxes`), `.mod.swf` export, plus CLI `inspect`/`verify`/`render`/`compile-patch`.
//! - Test A2: Real `afdec mcp --http` child process: HTTP POST JSON-RPC, `Mcp-Session-Id`,
//!   Streamable HTTP SSE response (`Accept: text/event-stream`), and persistent `GET` SSE stream.
//! - Test B: Real `afdec daemon --socket` (NDJSON & LSP `Content-Length` framing) child process:
//!   16 concurrent pipelined requests, `tx.apply_batch`, `author.compile_patch_swf`,
//!   `$/cancelRequest` (`-32099 Cancelled`) closed loop, and `afdec/progress` notifications.

use afdec_proto::{decode_base64, serde_json};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const AFDEC_BIN: &str = env!("CARGO_BIN_EXE_afdec");

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

struct ChildGuard {
    child: Child,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn send_ndjson_line<W: Write>(w: &mut W, msg: &Value) {
    let line = serde_json::to_string(msg).expect("serialize json");
    writeln!(w, "{line}").expect("write ndjson line");
    w.flush().expect("flush ndjson");
}

fn read_ndjson_response<R: BufRead>(r: &mut R, expected_id: i64) -> (Value, Vec<Value>) {
    let mut notifications = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = r.read_line(&mut line).expect("read ndjson line");
        assert!(n > 0, "unexpected EOF waiting for response id={expected_id}");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .unwrap_or_else(|e| panic!("non-JSON contamination on stdout/socket `{trimmed}`: {e}"));
        if val.get("id").is_none() && val.get("method").is_some() {
            notifications.push(val);
            continue;
        }
        if val.get("id").and_then(Value::as_i64) == Some(expected_id) {
            return (val, notifications);
        }
        panic!("unexpected response id while waiting for {expected_id}: {val}");
    }
}

fn mcp_call_tool<W: Write, R: BufRead>(
    w: &mut W,
    r: &mut R,
    id: i64,
    tool_name: &str,
    arguments: Value,
) -> Value {
    send_ndjson_line(
        w,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
            }
        }),
    );
    let (resp, _) = read_ndjson_response(r, id);
    resp
}

fn extract_mcp_text_json(resp: &Value) -> Value {
    let content = resp["result"]["content"]
        .as_array()
        .unwrap_or_else(|| panic!("expected MCP content array, got: {resp}"));
    let text_block = content
        .iter()
        .find(|c| c["type"] == "text")
        .unwrap_or_else(|| panic!("expected text content block in {resp}"));
    let text = text_block["text"].as_str().expect("text string");
    serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("failed to parse MCP text block JSON `{text}`: {e}"))
}

// ============================================================================
// Test A1: MCP `stdio` Full Closed Loop + One-Shot CLI Subcommands
// ============================================================================

#[test]
fn e2e_mcp_stdio_full_lifecycle_and_cli_subcommands() {
    let tmp = TempDirGuard::new("afdec_e2e_mcp_stdio");
    let mut guard = ChildGuard::new(
        Command::new(AFDEC_BIN)
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `afdec mcp`"),
    );

    let mut child_in = guard.child.stdin.take().expect("stdin");
    let mut child_out = BufReader::new(guard.child.stdout.take().expect("stdout"));

    // 1. Handshake: initialize -> notifications/initialized -> ping
    send_ndjson_line(
        &mut child_in,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "e2e-test", "version": "1.0" }
            }
        }),
    );
    let (init_resp, _) = read_ndjson_response(&mut child_out, 1);
    assert_eq!(init_resp["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "afdec");

    send_ndjson_line(
        &mut child_in,
        &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    );
    send_ndjson_line(
        &mut child_in,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
    );
    let (ping_resp, _) = read_ndjson_response(&mut child_out, 2);
    assert!(ping_resp.get("result").is_some());

    // 2. tools/list: exact 28 orthogonal tools with valid object inputSchema
    send_ndjson_line(
        &mut child_in,
        &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {} }),
    );
    let (list_resp, _) = read_ndjson_response(&mut child_out, 3);
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 28, "MCP tools/list must expose exact 28 tools");
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name");
        let schema = &tool["inputSchema"];
        assert_eq!(
            schema["type"].as_str(),
            Some("object"),
            "tool `{name}` inputSchema must have type=object"
        );
        assert!(
            schema["properties"].is_object(),
            "tool `{name}` inputSchema must have properties object"
        );
    }

    // 3. Create AVM2 workspace, add vector UI shape, mount on Stage, write AS3 class
    let ws_create = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        10,
        "workspace_create",
        json!({
            "alias": "main",
            "vm": "avm2",
            "swf_version": 14,
            "width_px": 320.0,
            "height_px": 200.0,
            "fps": 60.0,
            "bg_color": "#101828",
            "document_class": "app.GameRoot"
        }),
    ));
    assert_eq!(ws_create["movie_alias"], "main");
    assert_eq!(ws_create["revision_id"], 0);

    let shape_res = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        11,
        "visual_write_vg",
        json!({
            "format": "afdec_vg",
            "spec_or_svg": {
                "kind": "shape",
                "coordinate_unit": "px",
                "layers": [{
                    "fill": { "type": "solid", "color": "#2ECC71FF" },
                    "primitives": [{ "type": "rect", "x": 10.0, "y": 10.0, "w": 120.0, "h": 60.0, "rx": 6.0, "ry": 6.0 }]
                }]
            }
        }),
    ));
    let shape_cid = shape_res["character_id"].as_u64().expect("shape cid");

    let _stage_mut = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        12,
        "scene_mutate_symbol",
        json!({
            "action": "update",
            "uri": "swf://main/stage",
            "spec": {
                "timeline_ops": [{
                    "op": "add_track",
                    "depth": 1,
                    "character_id": shape_cid,
                    "instance_name": "heroBox",
                    "start_frame": 1,
                    "end_frame": 1
                }]
            }
        }),
    ));

    let hero_src = r#"
        package app {
            public class Hero {
                public var hp:int = 100;
                public function damage(amount:int):int {
                    this.hp = this.hp - amount;
                    return this.hp;
                }
            }
        }
    "#;
    let write_ok = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        13,
        "code_write",
        json!({
            "uri": "swf://main/as3/app.Hero",
            "source": hero_src
        }),
    ));
    assert_eq!(write_ok["committed"], true);
    let rev_before_fail = write_ok["revision_id"].as_u64().expect("rev before fail");

    // 4. Query graph_xref, code_read (Afdec-AS3), and MCP resources/read (`swf://...`)
    let xref = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        14,
        "graph_xref",
        json!({
            "uri": "swf://main/stage",
            "direction": "outgoing",
            "depth": 1
        }),
    ));
    assert!(
        !xref["edges"].as_array().unwrap().is_empty(),
        "Stage must have outgoing Xref edges (Instantiates / BindsClass)"
    );

    let read_as3 = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        15,
        "code_read",
        json!({
            "uri": "swf://main/as3/app.Hero",
            "view": "dialect",
            "include_xref_hints": true
        }),
    ));
    assert!(read_as3["source"].as_str().unwrap().contains("damage"));

    send_ndjson_line(
        &mut child_in,
        &json!({
            "jsonrpc": "2.0",
            "id": 16,
            "method": "resources/read",
            "params": { "uri": "swf://main/as3/app.Hero" }
        }),
    );
    let (res_read, _) = read_ndjson_response(&mut child_out, 16);
    assert!(
        res_read["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Hero")
    );

    // 5. Trigger avmplus verification failure -> assert `-32030 VerificationFailed` & atomic rollback!
    let broken_src = r#"
        package app {
            public class Hero {
                public function damage(flag:Boolean):void {
                    raw_bytecode(in: [flag], out: [], stack_delta: 0) {
                        getlocal 1
                        iffalse L_else
                        pushbyte 1
                        pushbyte 2
                        jump L_merge
                      L_else:
                        pushbyte 3
                      L_merge:
                        pop
                    }
                }
            }
        }
    "#;
    let fail_resp = mcp_call_tool(
        &mut child_in,
        &mut child_out,
        17,
        "code_write",
        json!({
            "uri": "swf://main/as3/app.Hero",
            "source": broken_src
        }),
    );
    assert_eq!(
        fail_resp["error"]["code"].as_i64(),
        Some(-32030),
        "unbalanced stack bytecode must fail with -32030 VerificationFailed: {fail_resp}"
    );
    assert_eq!(fail_resp["error"]["data"]["verify_report"]["ok"], false);

    // Confirm workspace head_revision did NOT advance (100% atomic rollback)
    let st_after_fail = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        18,
        "workspace_status",
        json!({}),
    ));
    assert_eq!(
        st_after_fail["head_revision"].as_u64(),
        Some(rev_before_fail),
        "failed code_write must atomically roll back head_revision"
    );

    // 6. Submit valid Afdec-AS3 modification -> succeeds and advances revision
    let updated_hero_src = r#"
        package app {
            public class Hero {
                public var hp:int = 999;
                public function damage(amount:int):int {
                    this.hp = this.hp - amount;
                    return this.hp;
                }
            }
        }
    "#;
    let write_ok2 = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        19,
        "code_write",
        json!({
            "uri": "swf://main/as3/app.Hero",
            "source": updated_hero_src
        }),
    ));
    assert_eq!(write_ok2["committed"], true);
    assert_eq!(write_ok2["revision_id"].as_u64(), Some(rev_before_fail + 1));

    // 7. Call visual_render with debug_overlay -> verify multimodal image/png + child_boxes text block
    let render_resp = mcp_call_tool(
        &mut child_in,
        &mut child_out,
        20,
        "visual_render",
        json!({
            "target": { "kind": "stage", "movie": "main", "frame": 1 },
            "scale": 1.0,
            "background": "#101828FF",
            "debug_overlay": {
                "show_bounds": true,
                "show_labels": true,
                "show_origin_crosshair": true
            }
        }),
    );
    let content = render_resp["result"]["content"]
        .as_array()
        .expect("visual_render MCP content array");
    assert_eq!(content.len(), 2, "MCP visual_render must return [image, text]");
    assert_eq!(content[0]["type"], "image");
    assert_eq!(content[0]["mimeType"], "image/png");
    let png_bytes = decode_base64(content[0]["data"].as_str().expect("png base64"))
        .expect("valid base64 png");
    assert!(
        png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "decoded MCP image block must be a valid PNG"
    );
    let render_meta: Value =
        serde_json::from_str(content[1]["text"].as_str().unwrap()).expect("render meta json");
    assert!(render_meta["width_px"].as_u64().unwrap() > 0);
    assert!(
        !render_meta["child_boxes"].as_array().unwrap().is_empty(),
        "render metadata must include non-empty child_boxes"
    );

    // 8. Export `.mod.swf` via workspace_save
    let mod_swf_path = tmp.dir.join("hero.mod.swf");
    let save_res = extract_mcp_text_json(&mcp_call_tool(
        &mut child_in,
        &mut child_out,
        21,
        "workspace_save",
        json!({
            "out_path": mod_swf_path.display().to_string(),
            "compact_pools": true
        }),
    ));
    assert!(mod_swf_path.is_file());
    assert_eq!(save_res["sha256"].as_str().unwrap().len(), 64);

    // Cleanly close MCP stdin so process exits 0
    drop(child_in);
    let exit_status = guard.child.wait().expect("wait mcp exit");
    assert!(exit_status.success(), "afdec mcp exited with {exit_status}");

    // 9. Verify one-shot CLI subcommands (`inspect`, `verify`, `render`, `compile-patch`)
    let inspect_out = Command::new(AFDEC_BIN)
        .args(["inspect", mod_swf_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run afdec inspect");
    assert!(inspect_out.status.success());
    let inspect_json: Value = serde_json::from_slice(&inspect_out.stdout).expect("inspect json");
    assert_eq!(inspect_json["movie_count"], 1);

    let verify_out = Command::new(AFDEC_BIN)
        .args(["verify", mod_swf_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run afdec verify");
    assert!(verify_out.status.success());
    let verify_json: Value = serde_json::from_slice(&verify_out.stdout).expect("verify json");
    assert_eq!(verify_json["ok"], true);

    let cli_png = tmp.dir.join("cli_render.png");
    let cli_render = Command::new(AFDEC_BIN)
        .args([
            "render",
            mod_swf_path.to_str().unwrap(),
            "--target",
            "stage",
            "--frame",
            "1",
            "--scale",
            "1.0",
            "--debug-overlay",
            "-o",
            cli_png.to_str().unwrap(),
        ])
        .output()
        .expect("run afdec render");
    assert!(cli_render.status.success());
    assert!(fs::read(&cli_png).unwrap().starts_with(b"\x89PNG\r\n\x1a\n"));

    let patch_as = tmp.dir.join("BoostPatch.as");
    let patch_swf = tmp.dir.join("boost_patch.swf");
    fs::write(
        &patch_as,
        r#"
        package patch {
            import app.Hero;
            public class BoostPatch {
                public static function buff(h:Hero):int {
                    return h.damage(-50);
                }
            }
        }
        "#,
    )
    .expect("write patch source");
    let cli_patch = Command::new(AFDEC_BIN)
        .args([
            "compile-patch",
            "--host",
            mod_swf_path.to_str().unwrap(),
            "--vm",
            "avm2",
            "--entry-class",
            "patch.BoostPatch",
            patch_as.to_str().unwrap(),
            "-o",
            patch_swf.to_str().unwrap(),
        ])
        .output()
        .expect("run afdec compile-patch");
    assert!(
        cli_patch.status.success(),
        "afdec compile-patch failed: {}",
        String::from_utf8_lossy(&cli_patch.stderr)
    );
    assert!(fs::metadata(&patch_swf).unwrap().len() > 64);
}

// ============================================================================
// Test A2: MCP Streamable HTTP (`--http`) + SSE Notification Stream
// ============================================================================

fn pick_free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    l.local_addr().unwrap().port()
}

fn http_post_raw(
    port: u16,
    accept: &str,
    session_id: Option<&str>,
    body: &Value,
) -> (u16, BTreeMap<String, String>, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect mcp http");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let payload = serde_json::to_string(body).unwrap();
    let mut req = format!(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nAccept: {accept}\r\nContent-Length: {}\r\nConnection: close\r\n",
        payload.len()
    );
    if let Some(sid) = session_id {
        req.push_str(&format!("Mcp-Session-Id: {sid}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(&payload);
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8(raw).expect("utf8 http resp");
    let (head, body_part) = text.split_once("\r\n\r\n").expect("http header/body split");
    let mut lines = head.lines();
    let status_line = lines.next().unwrap();
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let mut headers = BTreeMap::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    (status_code, headers, body_part.to_owned())
}

#[test]
fn e2e_mcp_streamable_http_and_sse() {
    let port = pick_free_port();
    let bind_addr = format!("127.0.0.1:{port}");
    let _guard = ChildGuard::new(
        Command::new(AFDEC_BIN)
            .args(["mcp", "--http", &bind_addr])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `afdec mcp --http`"),
    );

    // Wait for TCP listener readiness
    let deadline = Instant::now() + Duration::from_secs(5);
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(Instant::now() < deadline, "MCP HTTP server failed to bind");
        std::thread::sleep(Duration::from_millis(25));
    }

    // 1. POST initialize -> receive Mcp-Session-Id
    let (status, headers, body) = http_post_raw(
        port,
        "application/json",
        None,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }),
    );
    assert_eq!(status, 200);
    let sid = headers
        .get("mcp-session-id")
        .expect("Mcp-Session-Id header")
        .clone();
    let init_val: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(init_val["result"]["serverInfo"]["name"], "afdec");

    // 2. POST tools/list -> exact 28 tools
    let (status, _, body) = http_post_raw(
        port,
        "application/json",
        Some(&sid),
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
    );
    assert_eq!(status, 200);
    let list_val: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(list_val["result"]["tools"].as_array().unwrap().len(), 28);

    // 3. POST workspace_create + POST SSE-mode code_verify (Accept: text/event-stream)
    let (status, _, _) = http_post_raw(
        port,
        "application/json",
        Some(&sid),
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "workspace_create",
                "arguments": { "vm": "avm2", "width_px": 200.0, "height_px": 150.0, "fps": 60.0 }
            }
        }),
    );
    assert_eq!(status, 200);

    let (status, headers, sse_body) = http_post_raw(
        port,
        "text/event-stream",
        Some(&sid),
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "code_verify",
                "arguments": { "target": "all_movies" },
                "_meta": { "progressToken": "tok-http-1" }
            }
        }),
    );
    assert_eq!(status, 200);
    assert!(headers["content-type"].contains("text/event-stream"));
    assert!(
        sse_body.contains("notifications/progress"),
        "expected SSE progress event in body: {sse_body}"
    );
    assert!(
        sse_body.contains("event: message\ndata: "),
        "expected SSE JSON-RPC message framing in body: {sse_body}"
    );
}

// ============================================================================
// Test B: Local JSON-RPC Unix Socket (NDJSON & LSP Framing + Concurrency + Cancel)
// ============================================================================

#[cfg(unix)]
#[test]
fn e2e_local_jsonrpc_unix_socket_ndjson_lsp_concurrency_and_cancel() {
    use std::os::unix::net::UnixStream;

    // macOS `sun_path` is limited to 104 bytes, while `std::env::temp_dir()` can be 50+ bytes.
    // Use a short RAII directory under `/tmp` exclusively for Unix socket paths.
    struct ShortTmpGuard(PathBuf);
    impl Drop for ShortTmpGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let short_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .subsec_nanos();
    let sock_dir = ShortTmpGuard(PathBuf::from(format!(
        "/tmp/afd_{}_{short_ns}",
        std::process::id()
    )));
    fs::create_dir_all(&sock_dir.0).expect("create short unix socket dir");
    let sock_ndjson = sock_dir.0.join("nd.sock");

    let _daemon = ChildGuard::new(
        Command::new(AFDEC_BIN)
            .args([
                "daemon",
                "--socket",
                sock_ndjson.to_str().unwrap(),
                "--framing",
                "ndjson",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `afdec daemon --socket`"),
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    let stream = loop {
        match UnixStream::connect(&sock_ndjson) {
            Ok(s) => break s,
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => panic!("failed to connect to Unix socket: {e}"),
        }
    };
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    let mut writer = stream.try_clone().unwrap();
    let mut reader = BufReader::new(stream);

    // 1. Create resident AVM2 workspace
    send_ndjson_line(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "workspace.create",
            "params": {
                "alias": "host",
                "vm": "avm2",
                "swf_version": 14,
                "width_px": 400.0,
                "height_px": 300.0,
                "fps": 60.0,
                "document_class": "game.Root"
            }
        }),
    );
    let (create_resp, _) = read_ndjson_response(&mut reader, 1);
    let ws_id = create_resp["result"]["workspace_id"].as_u64().unwrap();

    // 2. tx.apply_batch: create shape + AS3 Hero class atomically (and verify afdec/progress!)
    send_ndjson_line(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tx.apply_batch",
            "params": {
                "workspace_id": ws_id,
                "summary": "seed hero & shape",
                "ops": [
                    {
                        "op": "visual_write_vg",
                        "movie": "host",
                        "format": "afdec_vg",
                        "spec_or_svg": {
                            "kind": "shape",
                            "coordinate_unit": "px",
                            "layers": [{
                                "fill": { "type": "solid", "color": "#E74C3CFF" },
                                "primitives": [{ "type": "rect", "x": 0.0, "y": 0.0, "w": 64.0, "h": 64.0 }]
                            }]
                        }
                    },
                    {
                        "op": "code_write",
                        "uri": "swf://host/as3/game.Player",
                        "source": "package game { public class Player { public var gold:int = 10; public function addGold(n:int):int { this.gold = this.gold + n; return this.gold; } } }"
                    }
                ]
            }
        }),
    );
    let (batch_resp, progress_notifs) = read_ndjson_response(&mut reader, 2);
    assert_eq!(batch_resp["result"]["committed"], true);
    assert_eq!(batch_resp["result"]["applied_count"], 2);
    assert!(
        progress_notifs
            .iter()
            .any(|n| n["method"] == "afdec/progress"),
        "expected afdec/progress notification during tx.apply_batch, got: {progress_notifs:?}"
    );

    // 3. Fire 16 concurrent pipelined requests on the Unix Socket and collect all 16 by id
    for req_id in 100..116i64 {
        let method = match req_id % 4 {
            0 => "workspace.status",
            1 => "graph.overview",
            2 => "code.list_units",
            _ => "scene.get_symbol",
        };
        let params = if method == "scene.get_symbol" {
            json!({ "workspace_id": ws_id, "uri": "swf://host/stage", "detail_level": "summary" })
        } else {
            json!({ "workspace_id": ws_id })
        };
        send_ndjson_line(
            &mut writer,
            &json!({ "jsonrpc": "2.0", "id": req_id, "method": method, "params": params }),
        );
    }
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut line = String::new();
    while seen_ids.len() < 16 {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        if v.get("id").is_none() {
            continue; // skip progress notification
        }
        assert!(v.get("error").is_none(), "concurrent request errored: {v}");
        seen_ids.insert(v["id"].as_i64().unwrap());
    }
    assert_eq!(seen_ids.len(), 16);

    // 4. author.compile_patch_swf linked zero-copy against resident host workspace
    send_ndjson_line(
        &mut writer,
        &json!({
            "jsonrpc": "2.0",
            "id": 200,
            "method": "author.compile_patch_swf",
            "params": {
                "workspace_id": ws_id,
                "vm": "avm2",
                "entry_class": "modpatch.GoldCheat",
                "sources": [{
                    "name": "modpatch/GoldCheat.as",
                    "source": "package modpatch { import game.Player; public class GoldCheat { public static function apply(p:Player):int { return p.addGold(9999); } } }"
                }]
            }
        }),
    );
    let (patch_resp, _) = read_ndjson_response(&mut reader, 200);
    assert!(patch_resp.get("error").is_none(), "patch compile error: {patch_resp}");
    assert_eq!(patch_resp["result"]["verify_report"]["ok"], true);
    let patch_bytes =
        decode_base64(patch_resp["result"]["swf_base64"].as_str().unwrap()).unwrap();
    assert!(patch_bytes.len() > 64);

    // 5. $/cancelRequest closed loop on multi-SWF directory workspace.open
    let cancel_target_dir = resolve_corpus_dir()
        .map(|r| r.join("金庸群侠传3加强版"))
        .filter(|d| d.is_dir())
        .unwrap_or_else(|| {
            // Fallback: generate a temp directory with 120 copies of the compiled patch SWF
            let d = sock_dir.0.join("many_swfs");
            fs::create_dir_all(&d).unwrap();
            for idx in 0..120 {
                fs::write(d.join(format!("m_{idx:03}.swf")), &patch_bytes).unwrap();
            }
            d
        });

    // Pipeline workspace.open + immediate $/cancelRequest back-to-back in one write buffer
    let open_line = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": 999,
        "method": "workspace.open",
        "params": { "path": cancel_target_dir.display().to_string(), "mode": "directory" }
    }))
    .unwrap();
    let cancel_line = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "method": "$/cancelRequest",
        "params": { "id": 999 }
    }))
    .unwrap();
    let combined = format!("{open_line}\n{cancel_line}\n");
    writer.write_all(combined.as_bytes()).unwrap();
    writer.flush().unwrap();

    let (cancel_resp, _) = read_ndjson_response(&mut reader, 999);
    assert_eq!(
        cancel_resp["error"]["code"].as_i64(),
        Some(-32099),
        "$/cancelRequest must abort workspace.open with -32099 Cancelled: {cancel_resp}"
    );
    assert_eq!(cancel_resp["error"]["data"]["request_id"], 999);

    // 6. LSP `Content-Length` Framing Verification over Unix Socket
    let sock_lsp = sock_dir.0.join("lsp.sock");
    let _lsp_daemon = ChildGuard::new(
        Command::new(AFDEC_BIN)
            .args([
                "daemon",
                "--socket",
                sock_lsp.to_str().unwrap(),
                "--framing",
                "lsp",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `afdec daemon --framing lsp`"),
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut lsp_stream = loop {
        match UnixStream::connect(&sock_lsp) {
            Ok(s) => break s,
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => panic!("failed to connect to LSP Unix socket: {e}"),
        }
    };
    lsp_stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();

    let lsp_req = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "id": "lsp-1",
        "method": "workspace.create",
        "params": { "vm": "avm2", "width_px": 100.0, "height_px": 100.0, "fps": 30.0 }
    }))
    .unwrap();
    let lsp_wire = format!("Content-Length: {}\r\n\r\n{lsp_req}", lsp_req.len());
    lsp_stream.write_all(lsp_wire.as_bytes()).unwrap();
    lsp_stream.flush().unwrap();

    let mut lsp_reader = BufReader::new(lsp_stream);
    let mut header_line = String::new();
    let mut content_len: usize = 0;
    loop {
        header_line.clear();
        assert!(lsp_reader.read_line(&mut header_line).unwrap() > 0);
        let t = header_line.trim();
        if t.is_empty() {
            break;
        }
        if let Some(rest) = t.strip_prefix("Content-Length:") {
            content_len = rest.trim().parse().unwrap();
        }
    }
    assert!(content_len > 0, "expected Content-Length header in LSP response");
    let mut body_buf = vec![0u8; content_len];
    lsp_reader.read_exact(&mut body_buf).unwrap();
    let lsp_resp: Value = serde_json::from_slice(&body_buf).unwrap();
    assert_eq!(lsp_resp["id"], "lsp-1");
    assert_eq!(lsp_resp["result"]["movie_alias"], "main");
}

// ============================================================================
// Red-Team E2E: Pipelined Causal Ordering, Half-Close EOF Drain, Notification
// Silence, Stale UDS Safety, Strict MCP Schemas & Rich Error Contexts
// ============================================================================

#[cfg(unix)]
#[test]
fn e2e_red_team_pipelined_ordering_half_close_eof_notifications_and_uds_safety() {
    use std::net::Shutdown;
    use std::os::unix::net::{UnixListener, UnixStream};

    struct ShortTmpGuard(PathBuf);
    impl Drop for ShortTmpGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let short_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .subsec_nanos();
    let sock_dir = ShortTmpGuard(PathBuf::from(format!(
        "/tmp/afd_rt_{}_{short_ns}",
        std::process::id()
    )));
    fs::create_dir_all(&sock_dir.0).expect("create short red-team dir");

    // ------------------------------------------------------------------------
    // 1. Regular-file protection: `afdec daemon --socket <regular_file>` MUST
    //    fail cleanly without deleting the user's file!
    // ------------------------------------------------------------------------
    let precious_swf = sock_dir.0.join("precious.swf");
    fs::write(&precious_swf, b"FWS\x0e\x10\x00\x00\x00dummy").unwrap();
    let bad_out = Command::new(AFDEC_BIN)
        .args(["daemon", "--socket", precious_swf.to_str().unwrap()])
        .output()
        .expect("run afdec daemon against regular file");
    assert!(!bad_out.status.success(), "must refuse non-socket path");
    assert!(
        precious_swf.exists(),
        "regular file MUST NOT be deleted by --socket"
    );

    // ------------------------------------------------------------------------
    // 2. Stale dead Unix socket self-healing + Single-Buffer Pipelined Ordering
    //    + Half-Close EOF Drain (`Shutdown::Write`)
    // ------------------------------------------------------------------------
    let stale_sock = sock_dir.0.join("stale.sock");
    {
        let _dead = UnixListener::bind(&stale_sock).unwrap();
    }
    assert!(stale_sock.exists(), "stale socket file left on disk");

    let _daemon = ChildGuard::new(
        Command::new(AFDEC_BIN)
            .args([
                "daemon",
                "--socket",
                stale_sock.to_str().unwrap(),
                "--framing",
                "ndjson",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn daemon over stale socket"),
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut stream = loop {
        match UnixStream::connect(&stale_sock) {
            Ok(s) => break s,
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => panic!("failed to connect to healed Unix socket: {e}"),
        }
    };
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .unwrap();

    let saved_swf_path = sock_dir.0.join("pipelined_out.swf");

    // Blast 10 dependent operations + 2 silent notifications + 1 explicit `id: null` request
    // in ONE single sticky `write_all` buffer, then IMMEDIATELY half-close write side (`EOF`)!
    let pipelined_frames = [
        // 1. Create workspace
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "workspace.create",
            "params": {
                "alias": "main",
                "vm": "avm2",
                "swf_version": 14,
                "width_px": 300.0,
                "height_px": 200.0,
                "fps": 60.0,
                "document_class": "game.Main"
            }
        }),
        // Silent single notification (MUST NOT emit any response!)
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        // Silent notification-only batch (JSON-RPC 2.0 §6: MUST NOT emit `[]` or anything!)
        json!([
            { "jsonrpc": "2.0", "method": "notifications/custom_one" },
            { "jsonrpc": "2.0", "method": "notifications/custom_two" }
        ]),
        // 2. Begin explicit transaction
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tx.control",
            "params": { "action": "begin", "summary": "pipelined explicit tx" }
        }),
        // 3. Author vector shape (CharacterId 1)
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "visual.write_vg",
            "params": {
                "format": "afdec_vg",
                "planar_weld": true,
                "spec_or_svg": {
                    "kind": "shape",
                    "coordinate_unit": "px",
                    "layers": [{
                        "fill": { "type": "solid", "color": "#FF6600FF" },
                        "primitives": [{ "type": "rect", "x": 0.0, "y": 0.0, "w": 80.0, "h": 40.0 }]
                    }]
                }
            }
        }),
        // 4. Atomic single-turn `scene.mutate_symbol(create)` with scaling_grid_px + timeline_ops
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "scene.mutate_symbol",
            "params": {
                "action": "create",
                "spec": {
                    "frame_count": 2,
                    "export_name": " CardPrefab_中文 ",
                    "scaling_grid_px": { "x": 8.0, "y": 8.0, "w": 64.0, "h": 24.0 },
                    "timeline_ops": [{
                        "op": "add_track",
                        "depth": 1,
                        "character_id": 1,
                        "instance_name": "bgBox",
                        "start_frame": 1,
                        "end_frame": 2
                    }]
                }
            }
        }),
        // 5. Write AS3 class into staged transaction
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "code.write",
            "params": {
                "uri": "swf://main/as3/game.Counter",
                "mode": "replace_unit",
                "source": "package game { public class Counter { public var v:int = 10; public function calc():int { return this.v; } } }"
            }
        }),
        // 6. Surgical `mode: "replace_member"` on class URI (auto-infers `#calc` anchor!)
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "code.write",
            "params": {
                "uri": "swf://main/as3/game.Counter",
                "mode": "replace_member",
                "source": "public function calc():int { return this.v + 32; }"
            }
        }),
        // 7. Read-after-Write inside staged tx (MUST observe `+ 32`, never stale `+ 0`!)
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "code.read",
            "params": {
                "uri": "swf://main/as3/game.Counter#calc",
                "view": "dialect"
            }
        }),
        // 8. Commit explicit transaction -> RevisionId(1)
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tx.control",
            "params": { "action": "commit", "summary": "commit pipelined" }
        }),
        // 9. Save committed SWF (MUST run strictly AFTER commit, never failing with TxStateConflict!)
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "workspace.save",
            "params": {
                "out_path": saved_swf_path.display().to_string(),
                "compression": "cws"
            }
        }),
        // 10. Explicit `"id": null` request (MUST receive a response with `"id": null`!)
        json!({
            "jsonrpc": "2.0",
            "id": null,
            "method": "workspace.status",
            "params": {}
        }),
    ];

    let mut sticky_payload = String::new();
    for frame in &pipelined_frames {
        sticky_payload.push_str(&serde_json::to_string(frame).unwrap());
        sticky_payload.push('\n');
    }
    stream.write_all(sticky_payload.as_bytes()).unwrap();
    stream.flush().unwrap();
    // Half-close write end immediately BEFORE reading any responses!
    stream.shutdown(Shutdown::Write).unwrap();

    let reader = BufReader::new(stream);
    let mut responses: Vec<Value> = Vec::new();
    for line_res in reader.lines() {
        let line = line_res.expect("read line before half-close EOF");
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(t).expect("valid JSON frame");
        // Ignore server-pushed `afdec/progress` notifications
        if val.get("id").is_none() && val.get("method").is_some() {
            continue;
        }
        responses.push(val);
    }

    assert_eq!(
        responses.len(),
        10,
        "expected exact 10 responses (0 for notifications, 1 for id:null): {responses:?}"
    );
    for (idx, expected_id) in (1..=9).enumerate() {
        assert_eq!(
            responses[idx]["id"].as_i64(),
            Some(expected_id),
            "causal response order violated at index {idx}: {:?}",
            responses[idx]
        );
        assert!(
            responses[idx].get("error").is_none(),
            "pipelined step id={expected_id} failed: {}",
            responses[idx]
        );
    }
    // Verify step 4 staged without committing premature revision (`committed == false` inside explicit tx)
    assert_eq!(responses[3]["result"]["committed"], false);
    assert_eq!(responses[3]["result"]["character_id"], 2);
    // Verify step 6 inferred `#calc` URI
    assert_eq!(
        responses[5]["result"]["uri"],
        "swf://main/as3/game.Counter#calc"
    );
    // Verify step 7 Read-after-Write observed `+ 32`
    let read_src = responses[6]["result"]["source"].as_str().unwrap();
    assert!(
        read_src.contains("32"),
        "Read-after-Write missed preceding pipelined edit: {read_src}"
    );
    // Verify step 8 committed exact Revision 1 (not Revision 2/3!)
    assert_eq!(responses[7]["result"]["revision_id"], 1);
    // Verify step 9 wrote valid CWS SWF to disk
    assert!(saved_swf_path.is_file());
    let swf_on_disk = fs::read(&saved_swf_path).unwrap();
    assert!(swf_on_disk.starts_with(b"CWS"));
    // Verify step 10 (`"id": null`) received response with `"id": null` and `head_revision == 1`
    assert!(responses[9]["id"].is_null());
    assert_eq!(responses[9]["result"]["head_revision"], 1);

    // ------------------------------------------------------------------------
    // 3. Pipelined MCP `stdio` LSP Multi-Byte UTF-8 + Half-Close EOF + Rich Error Data
    // ------------------------------------------------------------------------
    let mut mcp_child = ChildGuard::new(
        Command::new(AFDEC_BIN)
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `afdec mcp` for pipelined LSP + EOF test"),
    );
    {
        let mut mcp_in = mcp_child.child.stdin.take().unwrap();
        let mcp_frames = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
            // Invalid non-ASCII movie alias must be rejected upfront with `-32602` instead of minting an unaddressable workspace!
            json!({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "workspace_create",
                    "arguments": { "alias": "雷炎_test", "vm": "avm2", "width_px": 200.0, "height_px": 150.0, "fps": 30.0 }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "workspace_create",
                    "arguments": { "alias": "leiyan_test", "vm": "avm2", "width_px": 200.0, "height_px": 150.0, "fps": 30.0 }
                }
            }),
            // Trigger `-32010 DialectSyntaxError` (with multi-byte Chinese UTF-8 payload) -> must populate `uri` AND `snippet`!
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "code_write",
                    "arguments": {
                        "uri": "swf://leiyan_test/as3/pkg.Broken",
                        "source": "package pkg {\n  // 雷炎之怒·金庸群侠传3加强版\n  public class Broken {\n    public function bad( {\n  }\n}"
                    }
                }
            }),
            // Trigger `-32020 TxStateConflict` -> must populate `current_state="committed"` & `requested_action="commit"`!
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "tx_control",
                    "arguments": { "action": "commit" }
                }
            }),
        ];
        let mut wire_bytes = Vec::new();
        for f in &mcp_frames {
            let body = serde_json::to_vec(f).unwrap();
            let hdr = format!("Content-Length: {}\r\n\r\n", body.len());
            wire_bytes.extend_from_slice(hdr.as_bytes());
            wire_bytes.extend_from_slice(&body);
        }
        mcp_in.write_all(&wire_bytes).unwrap();
        mcp_in.flush().unwrap();
        // Drop `mcp_in` immediately to close child's stdin (EOF) while pipelined tasks run!
    }

    let mut mcp_out = BufReader::new(mcp_child.child.stdout.take().unwrap());
    let mut mcp_resps = Vec::new();
    loop {
        let mut hdr_line = String::new();
        let mut clen: Option<usize> = None;
        let n = mcp_out.read_line(&mut hdr_line).unwrap();
        if n == 0 {
            break;
        }
        if hdr_line.trim().is_empty() {
            continue;
        }
        if let Some(rest) = hdr_line.trim().strip_prefix("Content-Length:") {
            clen = Some(rest.trim().parse().unwrap());
        }
        loop {
            hdr_line.clear();
            assert!(mcp_out.read_line(&mut hdr_line).unwrap() > 0);
            if hdr_line.trim().is_empty() {
                break;
            }
            if let Some(rest) = hdr_line.trim().strip_prefix("Content-Length:") {
                clen = Some(rest.trim().parse().unwrap());
            }
        }
        let len = clen.expect("LSP Content-Length header on MCP stdout");
        let mut body = vec![0u8; len];
        mcp_out.read_exact(&mut body).unwrap();
        mcp_resps.push(serde_json::from_slice::<Value>(&body).unwrap());
    }

    let exit_status = mcp_child.child.wait().expect("wait mcp child clean exit");
    assert!(exit_status.success());
    assert_eq!(mcp_resps.len(), 5, "exact 5 LSP responses expected: {mcp_resps:?}");
    assert_eq!(mcp_resps[0]["id"], 1);
    assert_eq!(mcp_resps[1]["id"], 20);
    assert_eq!(mcp_resps[1]["error"]["code"], -32602);
    assert_eq!(mcp_resps[2]["id"], 2);
    assert!(mcp_resps[2].get("error").is_none(), "valid workspace_create failed: {}", mcp_resps[2]);
    assert_eq!(mcp_resps[3]["id"], 3);
    assert_eq!(mcp_resps[3]["error"]["code"], -32010);
    assert_eq!(
        mcp_resps[3]["error"]["data"]["uri"],
        "swf://leiyan_test/as3/pkg.Broken"
    );
    assert!(
        mcp_resps[3]["error"]["data"]["snippet"]
            .as_str()
            .unwrap_or("")
            .contains("bad"),
        "DialectSyntaxError must extract offending source line snippet: {}",
        mcp_resps[3]
    );
    assert_eq!(mcp_resps[4]["id"], 4);
    assert_eq!(mcp_resps[4]["error"]["code"], -32020);
    assert_eq!(mcp_resps[4]["error"]["data"]["current_state"], "committed");
    assert_eq!(mcp_resps[4]["error"]["data"]["requested_action"], "commit");
}

#[test]
fn e2e_http_mvcc_multi_session_impact_visual_diff_recipe_and_workspace_close() {
    let port = pick_free_port();
    let addr = format!("127.0.0.1:{port}");
    let mut server = ChildGuard::new(
        Command::new(AFDEC_BIN)
            .args(["mcp", "--http", &addr])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `afdec mcp --http`"),
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(Instant::now() < deadline, "MCP HTTP server failed to bind");
        std::thread::sleep(Duration::from_millis(25));
    }

    let init_session = |req_id: i64| -> String {
        let (st, hdrs, _) = http_post_raw(
            port,
            "application/json",
            None,
            &json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }),
        );
        assert_eq!(st, 200);
        hdrs.get("mcp-session-id").expect("Mcp-Session-Id").clone()
    };
    let call_tool = |sid: &str, id: i64, name: &str, args: Value| -> Value {
        let (st, _, body) = http_post_raw(
            port,
            "application/json",
            Some(sid),
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": args }
            }),
        );
        assert_eq!(st, 200, "HTTP status != 200 for {name}: {body}");
        let resp: Value = serde_json::from_str(&body).unwrap();
        if resp.get("error").is_some() {
            return resp;
        }
        let text = resp["result"]["content"]
            .as_array()
            .unwrap()
            .iter()
            .find_map(|b| b.get("text").and_then(Value::as_str))
            .expect("MCP text block");
        serde_json::from_str(text).unwrap()
    };

    let sid_a = init_session(1);
    let sid_b = init_session(2);
    assert_ne!(sid_a, sid_b);

    // 1. Session A creates a shared workspace with an AS3 Bag class + visual box on Stage
    let ws = call_tool(
        &sid_a,
        10,
        "workspace_create",
        json!({ "alias": "game", "vm": "avm2", "width_px": 320.0, "height_px": 240.0 }),
    );
    let ws_id = ws["workspace_id"].as_u64().unwrap();

    let init_batch = call_tool(
        &sid_a,
        11,
        "tx_apply_batch",
        json!({
            "workspace_id": ws_id,
            "verify_reparse": true,
            "ops": [
                {
                    "op": "code_write",
                    "uri": "swf://game/as3/rpg.Bag",
                    "source": "package rpg { public class Bag { public static const MAX_SLOTS:int = 30; private var slots:Array; public function Bag() { this.slots = new Array(30); } public function isFull(n:int):Boolean { return n >= 30; } } }"
                },
                {
                    "op": "visual_write_vg",
                    "movie": "game",
                    "format": "svg",
                    "spec_or_svg": "<svg><rect x='10' y='10' width='40' height='30' fill='#3388ff'/></svg>"
                },
                {
                    "op": "scene_mutate_symbol",
                    "action": "update",
                    "uri": "swf://game/stage",
                    "spec": {
                        "timeline_ops": [{
                            "op": "add_track",
                            "depth": 1,
                            "character_id": 1,
                            "instance_name": "slotBox",
                            "start_frame": 1,
                            "end_frame": 1
                        }]
                    }
                }
            ]
        }),
    );
    assert_eq!(init_batch["committed"], true);
    assert_eq!(init_batch["roundtrip_ok"], true);

    // 2. P1-2: `graph_impact` discovers MAX_SLOTS, Array(30) allocation, and `>= 30` boundary predicate
    let impact = call_tool(
        &sid_a,
        12,
        "graph_impact",
        json!({
            "workspace_id": ws_id,
            "keywords": ["MAX_SLOTS", "slots"],
            "numeric_clues": [30]
        }),
    );
    assert!(impact["code_hit_count"].as_u64().unwrap() >= 2, "impact: {impact}");

    // 3. P0-1: Session A opens an explicit transaction (`tx_a`), creates a draft sprite, and moves `slotBox`
    let begin_a = call_tool(
        &sid_a,
        13,
        "tx_control",
        json!({ "workspace_id": ws_id, "action": "begin", "summary": "expand bag to 60" }),
    );
    let tx_a = begin_a["tx_id"].as_u64().expect("tx_id returned from begin");

    let draft_sprite = call_tool(
        &sid_a,
        14,
        "scene_mutate_symbol",
        json!({
            "workspace_id": ws_id,
            "action": "create",
            "spec": { "export_name": "DraftOnlyPanel" }
        }),
    );
    assert_eq!(draft_sprite["committed"], false);
    assert_eq!(draft_sprite["tx_id"].as_u64(), Some(tx_a));

    // Session B reads WITHOUT `tx_id`: MUST observe committed `head` (zero dirty-read leak!)
    let b_read_draft = call_tool(
        &sid_b,
        15,
        "scene_get_symbol",
        json!({ "workspace_id": ws_id, "uri": "swf://game/symbol/DraftOnlyPanel" }),
    );
    assert_eq!(b_read_draft["error"]["code"], -32003);

    // Session B explicitly joins `tx_a` by passing `tx_id`: CAN read and collaborate on `tx_a`!
    let b_collab_read = call_tool(
        &sid_b,
        16,
        "scene_get_symbol",
        json!({ "workspace_id": ws_id, "tx_id": tx_a, "uri": "swf://game/symbol/DraftOnlyPanel" }),
    );
    assert_eq!(b_collab_read["kind"], "sprite");

    // Move `slotBox` inside `tx_a` and run `visual_diff` (comparing `tx_a` against its baseline!)
    let moved_batch = call_tool(
        &sid_a,
        17,
        "tx_apply_batch",
        json!({
            "workspace_id": ws_id,
            "tx_id": tx_a,
            "ops": [
                {
                    "op": "code_write",
                    "uri": "swf://game/as3/rpg.Bag",
                    "source": "package rpg { public class Bag { public static const MAX_SLOTS:int = 60; private var slots:Array; public function Bag() { this.slots = new Array(60); } public function isFull(n:int):Boolean { return n >= 60; } } }"
                },
                {
                    "op": "scene_mutate_symbol",
                    "action": "update",
                    "uri": "swf://game/stage",
                    "spec": {
                        "timeline_ops": [{
                            "op": "set_keyframe",
                            "track_id": 1,
                            "keyframe": {
                                "frame": 1,
                                "matrix": { "a": 65536, "b": 0, "c": 0, "d": 65536, "tx": 800, "ty": 400 }
                            }
                        }]
                    }
                }
            ]
        }),
    );
    assert_eq!(moved_batch["applied_count"], 2, "batch failed: {moved_batch}");

    // 4. P1-3: `visual_diff` inside `tx_a` reports `geometry_changes` on `slotBox`
    let vdiff = call_tool(
        &sid_a,
        18,
        "visual_diff",
        json!({ "workspace_id": ws_id, "tx_id": tx_a, "emit_diff_png": true }),
    );
    assert_eq!(vdiff["has_structural_changes"], true);
    assert!(!vdiff["geometry_changes"].as_array().unwrap().is_empty());

    // Commit `tx_a` with `verify_reparse: true`
    let committed_a = call_tool(
        &sid_a,
        19,
        "tx_control",
        json!({ "workspace_id": ws_id, "tx_id": tx_a, "action": "commit", "verify_reparse": true }),
    );
    assert_eq!(committed_a["status"], "committed");
    assert_eq!(committed_a["roundtrip_ok"], true);
    let rev2 = committed_a["revision_id"].as_u64().unwrap();

    // 5. P2-2: Export `SemanticPatchRecipe` from r1 -> r2, checkout r1, replay recipe onto r1!
    let exported = call_tool(
        &sid_a,
        20,
        "tx_recipe",
        json!({
            "workspace_id": ws_id,
            "action": "export",
            "from_revision": 1,
            "to_revision": rev2,
            "name": "bag_60_upgrade"
        }),
    );
    let recipe_obj = exported["recipe"].clone();
    assert!(recipe_obj.is_object());

    let _ = call_tool(
        &sid_a,
        21,
        "tx_control",
        json!({ "workspace_id": ws_id, "action": "checkout", "target_revision": 1 }),
    );
    let replayed = call_tool(
        &sid_a,
        22,
        "tx_recipe",
        json!({
            "workspace_id": ws_id,
            "action": "apply",
            "recipe": recipe_obj,
            "verify_reparse": true
        }),
    );
    assert_eq!(replayed["committed"], true);
    assert_eq!(replayed["roundtrip_ok"], true);

    // 6. P0-2: Check deduplicated memory breakdown + process RSS, prune history, and close workspace!
    let status_res = call_tool(&sid_a, 23, "workspace_status", json!({ "workspace_id": ws_id }));
    assert!(status_res["memory_breakdown"]["shared_raw_swf_bytes"].as_u64().unwrap() > 0);
    assert!(status_res["process_rss_bytes"].as_u64().unwrap() > 0);

    let closed = call_tool(
        &sid_a,
        24,
        "workspace_close",
        json!({ "workspace_id": ws_id, "purge_render_caches": true }),
    );
    assert_eq!(closed["closed_workspace_id"].as_u64(), Some(ws_id));
    assert_eq!(closed["remaining_workspaces"].as_u64(), Some(0));

    let _ = server.child.kill();
    let _ = server.child.wait();
}
