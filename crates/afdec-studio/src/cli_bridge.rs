//! Local AI CLI auto-detection (with login-shell & nvm/homebrew PATH discovery) and
//! live MCP-bridged execution (`claude`, `codex`, `gemini`, `opencode`, and custom CLIs).

use crate::config::{CliPresetKind, CliProfile};
use crate::llm::CancelController;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, OnceLock};
use std::time::Instant;

static CLI_TMP_SEQ: AtomicU64 = AtomicU64::new(1);
static RESOLVED_PATH: OnceLock<String> = OnceLock::new();

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedCli {
    pub preset: CliPresetKind,
    pub id_hint: String,
    pub name: String,
    pub binary_name: String,
    pub resolved_path: Option<String>,
    pub available: bool,
    pub version: Option<String>,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliTestResult {
    pub ok: bool,
    pub resolved_path: Option<String>,
    pub version: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone)]
pub enum CliStreamEvent {
    Thinking(String),
    Text(String),
    Status(String),
}

struct TempPathGuard {
    path: PathBuf,
    is_dir: bool,
}

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if self.is_dir {
            let _ = fs::remove_dir_all(&self.path);
        } else {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Resolves a rich `PATH` that works reliably even when launched from a macOS `.app` bundle
/// where `LaunchServices` only provides `/usr/bin:/bin:/usr/sbin:/sbin`.
pub fn resolve_user_path() -> &'static str {
    RESOLVED_PATH
        .get_or_init(|| {
            let mut dirs: Vec<String> = Vec::new();
            let mut seen: BTreeSet<String> = BTreeSet::new();
            let mut push_dir = |d: String| {
                let trimmed = d.trim();
                if !trimmed.is_empty() && seen.insert(trimmed.to_owned()) {
                    dirs.push(trimmed.to_owned());
                }
            };

            if let Ok(cur) = env::var("PATH") {
                for part in env::split_paths(&cur) {
                    push_dir(part.to_string_lossy().into_owned());
                }
            }

            #[cfg(unix)]
            {
                // Query the user's login shell PATH best-effort.
                let shell = env::var("SHELL").unwrap_or_else(|_| "/bin/zsh".to_owned());
                if let Ok(out) = Command::new(&shell)
                    .args(["-lc", "printf '%s' \"$PATH\""])
                    .stdin(Stdio::null())
                    .stderr(Stdio::null())
                    .output()
                {
                    if out.status.success() {
                        let s = String::from_utf8_lossy(&out.stdout);
                        for part in env::split_paths(s.as_ref()) {
                            push_dir(part.to_string_lossy().into_owned());
                        }
                    }
                }

                for fixed in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"] {
                    push_dir(fixed.to_owned());
                }

                if let Ok(home) = env::var("HOME") {
                    let h = PathBuf::from(&home);
                    for rel in [
                        ".local/bin",
                        ".cargo/bin",
                        ".bun/bin",
                        ".volta/bin",
                        ".npm-global/bin",
                        ".pnpm-global/bin",
                        "Library/pnpm",
                        ".asdf/shims",
                        ".mise/shims",
                    ] {
                        let cand = h.join(rel);
                        if cand.is_dir() {
                            push_dir(cand.to_string_lossy().into_owned());
                        }
                    }
                    // Scan nvm node bin directories (newest version first)
                    let nvm_dir = h.join(".nvm/versions/node");
                    if let Ok(rd) = fs::read_dir(&nvm_dir) {
                        let mut versions: Vec<PathBuf> = rd
                            .flatten()
                            .map(|e| e.path().join("bin"))
                            .filter(|p| p.is_dir())
                            .collect();
                        versions.sort();
                        versions.reverse();
                        for v in versions {
                            push_dir(v.to_string_lossy().into_owned());
                        }
                    }
                    // Scan fnm node bin directories
                    let fnm_dir = h.join(".fnm/node-versions");
                    if let Ok(rd) = fs::read_dir(&fnm_dir) {
                        let mut versions: Vec<PathBuf> = rd
                            .flatten()
                            .map(|e| e.path().join("installation/bin"))
                            .filter(|p| p.is_dir())
                            .collect();
                        versions.sort();
                        versions.reverse();
                        for v in versions {
                            push_dir(v.to_string_lossy().into_owned());
                        }
                    }
                }
            }

            #[cfg(windows)]
            {
                if let Ok(appdata) = env::var("APPDATA") {
                    let p = PathBuf::from(&appdata).join("npm");
                    if p.is_dir() {
                        push_dir(p.to_string_lossy().into_owned());
                    }
                }
                if let Ok(local_appdata) = env::var("LOCALAPPDATA") {
                    let la = PathBuf::from(&local_appdata);
                    for rel in ["pnpm", "Programs\\nodejs", "Microsoft\\WinGet\\Links"] {
                        let cand = la.join(rel);
                        if cand.is_dir() {
                            push_dir(cand.to_string_lossy().into_owned());
                        }
                    }
                }
                if let Ok(profile) = env::var("USERPROFILE") {
                    let h = PathBuf::from(&profile);
                    for rel in [
                        ".local\\bin",
                        ".cargo\\bin",
                        ".bun\\bin",
                        ".volta\\bin",
                        "scoop\\shims",
                        ".npm-global",
                    ] {
                        let cand = h.join(rel);
                        if cand.is_dir() {
                            push_dir(cand.to_string_lossy().into_owned());
                        }
                    }
                }
                if let Ok(pf) = env::var("ProgramFiles") {
                    let node = PathBuf::from(&pf).join("nodejs");
                    if node.is_dir() {
                        push_dir(node.to_string_lossy().into_owned());
                    }
                }
            }

            let sep = if cfg!(windows) { ";" } else { ":" };
            dirs.join(sep)
        })
        .as_str()
}

/// Resolves an executable name or path against [`resolve_user_path`].
pub fn find_executable(cmd: &str) -> Option<PathBuf> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return None;
    }
    let expanded = if let Some(rest) = trimmed.strip_prefix("~/") {
        env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(rest))
            .unwrap_or_else(|| PathBuf::from(trimmed))
    } else {
        PathBuf::from(trimmed)
    };
    if expanded.components().count() > 1 || expanded.is_absolute() {
        return is_executable_file(&expanded).then_some(expanded);
    }

    for dir in env::split_paths(resolve_user_path()) {
        #[cfg(windows)]
        {
            for ext in ["exe", "cmd", "bat"] {
                let with_ext = dir.join(format!("{trimmed}.{ext}"));
                if is_executable_file(&with_ext) {
                    return Some(with_ext);
                }
            }
        }
        let cand = dir.join(trimmed);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

#[cfg(windows)]
fn apply_no_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn apply_no_window(_cmd: &mut Command) {}

/// Builds a [`Command`] for `exe`, unwrapping npm `.cmd`/`.bat` shims on Windows into direct
/// `node.exe <script.js>` invocations so multiline/UTF-8/Chinese prompts never hit `cmd.exe` quoting issues.
fn build_cli_command(exe: &Path) -> Command {
    #[cfg(windows)]
    {
        let is_batch = exe
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"));
        if is_batch {
            if let Some((node_exe, script_path)) = unwrap_npm_cmd_shim(exe) {
                let mut cmd = Command::new(node_exe);
                cmd.arg(script_path);
                apply_no_window(&mut cmd);
                return cmd;
            }
            let mut cmd = Command::new("cmd.exe");
            cmd.args(["/D", "/C"]);
            cmd.arg(exe);
            apply_no_window(&mut cmd);
            return cmd;
        }
    }
    let mut cmd = Command::new(exe);
    apply_no_window(&mut cmd);
    cmd
}

#[cfg(windows)]
fn unwrap_npm_cmd_shim(cmd_path: &Path) -> Option<(PathBuf, PathBuf)> {
    let dir = cmd_path.parent()?;
    let raw = fs::read_to_string(cmd_path).ok()?;
    for token in ["%dp0%\\", "%~dp0\\"] {
        let mut search_from = 0usize;
        while let Some(pos) = raw[search_from..].find(token) {
            let start = search_from + pos + token.len();
            let rest = &raw[start..];
            let end = rest
                .find(|c: char| matches!(c, '"' | '\'' | '\r' | '\n'))
                .unwrap_or(rest.len());
            let rel = rest[..end].trim();
            if rel.ends_with(".js") || rel.ends_with(".mjs") || rel.ends_with(".cjs") {
                let candidate = dir.join(rel);
                if candidate.is_file() {
                    let local_node = dir.join("node.exe");
                    let node_exe = if local_node.is_file() {
                        local_node
                    } else {
                        find_executable("node")?
                    };
                    return Some((node_exe, candidate));
                }
            }
            search_from = start;
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn probe_cli_version(exe: &Path) -> Option<String> {
    let mut cmd = build_cli_command(exe);
    let out = cmd
        .arg("--version")
        .env("PATH", resolve_user_path())
        .stdin(Stdio::null())
        .output()
        .ok()?;
    let raw = if out.status.success() {
        String::from_utf8_lossy(&out.stdout).into_owned()
    } else {
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let line = raw.lines().find(|l| !l.trim().is_empty())?.trim();
    Some(line.chars().take(120).collect())
}

/// Scans the host for supported local AI Coding CLIs.
pub fn detect_local_clis() -> Vec<DetectedCli> {
    let presets = [
        (
            CliPresetKind::ClaudeCode,
            "cli_claude",
            "Claude Code",
            "claude",
            "Anthropic 官方 Coding CLI，自动注入 Afdec 实时共享 MCP 引擎",
        ),
        (
            CliPresetKind::Codex,
            "cli_codex",
            "OpenAI Codex CLI",
            "codex",
            "OpenAI 官方 Coding CLI，通过实时 MCP 代理操作当前 SWF 工作区",
        ),
        (
            CliPresetKind::GeminiCli,
            "cli_gemini",
            "Gemini CLI",
            "gemini",
            "Google 官方 Gemini CLI，隔离注入 Afdec 实时共享 MCP 配置",
        ),
        (
            CliPresetKind::OpenCode,
            "cli_opencode",
            "OpenCode CLI",
            "opencode",
            "开源终端 Coding Agent，通过环境变量与 MCP 配置桥接 Afdec",
        ),
    ];

    presets
        .into_iter()
        .map(|(preset, id_hint, name, bin, desc)| {
            let resolved = find_executable(bin);
            let version = resolved.as_deref().and_then(probe_cli_version);
            DetectedCli {
                preset,
                id_hint: id_hint.to_owned(),
                name: name.to_owned(),
                binary_name: bin.to_owned(),
                available: resolved.is_some(),
                resolved_path: resolved.map(|p| p.to_string_lossy().into_owned()),
                version,
                description: desc.to_owned(),
            }
        })
        .collect()
}

/// Tests whether a configured CLI profile is executable and reports its resolved path & version.
pub fn test_cli_profile(profile: &CliProfile) -> CliTestResult {
    let Some(exe) = find_executable(&profile.command) else {
        return CliTestResult {
            ok: false,
            resolved_path: None,
            version: None,
            message: format!(
                "未找到可执行文件 `{}`（请检查 PATH 或填写绝对路径）",
                profile.command
            ),
        };
    };
    let version = probe_cli_version(&exe);
    let path_str = exe.to_string_lossy().into_owned();
    let msg = match &version {
        Some(v) => format!("可用：{v}"),
        None => format!("已找到可执行文件：{path_str}"),
    };
    CliTestResult {
        ok: true,
        resolved_path: Some(path_str),
        version,
        message: msg,
    }
}

fn create_temp_mcp_config(afdec_bin: &Path, mcp_url: &str) -> Result<TempPathGuard, String> {
    let seq = CLI_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = env::temp_dir().join(format!("afdec-mcp-cfg-{}-{seq}.json", std::process::id()));
    let cfg = json!({
        "mcpServers": {
            "afdec": {
                "command": afdec_bin.to_string_lossy(),
                "args": ["mcp-proxy", "--url", mcp_url]
            }
        }
    });
    let bytes = serde_json::to_vec_pretty(&cfg).map_err(|e| e.to_string())?;
    fs::write(&path, bytes).map_err(|e| format!("failed to write temp MCP config: {e}"))?;
    Ok(TempPathGuard {
        path,
        is_dir: false,
    })
}

fn create_temp_gemini_workdir(afdec_bin: &Path, mcp_url: &str) -> Result<TempPathGuard, String> {
    let seq = CLI_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("afdec-gemini-run-{}-{seq}", std::process::id()));
    let gemini_dir = dir.join(".gemini");
    fs::create_dir_all(&gemini_dir)
        .map_err(|e| format!("failed to create temp Gemini config dir: {e}"))?;
    let settings = json!({
        "mcpServers": {
            "afdec": {
                "command": afdec_bin.to_string_lossy(),
                "args": ["mcp-proxy", "--url", mcp_url],
                "trust": true
            }
        }
    });
    let bytes = serde_json::to_vec_pretty(&settings).map_err(|e| e.to_string())?;
    fs::write(gemini_dir.join("settings.json"), bytes)
        .map_err(|e| format!("failed to write temp Gemini settings.json: {e}"))?;
    Ok(TempPathGuard {
        path: dir,
        is_dir: true,
    })
}

fn toml_quote(s: &str) -> String {
    let escaped = s.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

/// Runs a single prompt turn through a linked local CLI attached to Afdec Studio's live shared MCP server.
pub fn run_cli_turn<F>(
    profile: &CliProfile,
    prompt: &str,
    mcp_url: &str,
    afdec_bin: &Path,
    active_workspace_path: Option<&str>,
    cancel: &CancelController,
    mut on_event: F,
) -> Result<(String, Option<String>), String>
where
    F: FnMut(CliStreamEvent),
{
    if cancel.is_cancelled() {
        return Err("已取消执行".to_owned());
    }

    let exe = find_executable(&profile.command).ok_or_else(|| {
        format!(
            "未找到 CLI 可执行文件 `{}`，请在「链接 CLI」设置中确认路径。",
            profile.command
        )
    })?;

    let mcp_cfg_guard = create_temp_mcp_config(afdec_bin, mcp_url)?;
    let mut extra_guards: Vec<TempPathGuard> = Vec::new();

    let mut cmd = build_cli_command(&exe);
    cmd.env("PATH", resolve_user_path())
        .env("AFDEC_MCP_URL", mcp_url)
        .env("AFDEC_MCP_CONFIG", &mcp_cfg_guard.path)
        .env("AFDEC_BIN", afdec_bin)
        .env("PYTHONUTF8", "1")
        .env("NO_COLOR", "1");
    for (k, v) in &profile.env {
        if !k.trim().is_empty() {
            cmd.env(k.trim(), v);
        }
    }

    let pipe_prompt_stdin = profile.prompt_via_stdin;

    match profile.preset {
        CliPresetKind::ClaudeCode => {
            cmd.args([
                "-p",
                prompt,
                "--mcp-config",
                &mcp_cfg_guard.path.to_string_lossy(),
                "--allowedTools",
                "mcp__afdec__*",
                "--output-format",
                "stream-json",
                "--verbose",
            ]);
            for a in &profile.extra_args {
                cmd.arg(a);
            }
        }
        CliPresetKind::Codex => {
            let cmd_toml = format!(
                "mcp_servers.afdec.command={}",
                toml_quote(&afdec_bin.to_string_lossy())
            );
            let args_toml = format!(
                "mcp_servers.afdec.args=[\"mcp-proxy\",\"--url\",{}]",
                toml_quote(mcp_url)
            );
            cmd.args([
                "exec",
                "--skip-git-repo-check",
                "--json",
                "-c",
                &cmd_toml,
                "-c",
                &args_toml,
            ]);
            for a in &profile.extra_args {
                cmd.arg(a);
            }
            cmd.arg(prompt);
        }
        CliPresetKind::GeminiCli => {
            let workdir_guard = create_temp_gemini_workdir(afdec_bin, mcp_url)?;
            cmd.current_dir(&workdir_guard.path);
            extra_guards.push(workdir_guard);
            cmd.args(["-p", prompt, "--output-format", "stream-json"]);
            for a in &profile.extra_args {
                cmd.arg(a);
            }
        }
        CliPresetKind::OpenCode => {
            cmd.args(["run", prompt]);
            for a in &profile.extra_args {
                cmd.arg(a);
            }
        }
        CliPresetKind::Custom => {
            let ws_str = active_workspace_path.unwrap_or("");
            let afdec_str = afdec_bin.to_string_lossy();
            let mcp_cfg_str = mcp_cfg_guard.path.to_string_lossy();
            let mut substituted_prompt = false;
            for raw_arg in &profile.args_template {
                if raw_arg.contains("{{prompt}}") {
                    substituted_prompt = true;
                }
                let rendered = raw_arg
                    .replace("{{prompt}}", prompt)
                    .replace("{{mcp_url}}", mcp_url)
                    .replace("{{mcp_config_file}}", &mcp_cfg_str)
                    .replace("{{afdec_bin}}", &afdec_str)
                    .replace("{{workspace_path}}", ws_str);
                cmd.arg(rendered);
            }
            for a in &profile.extra_args {
                cmd.arg(a);
            }
            if !substituted_prompt && !pipe_prompt_stdin {
                cmd.arg(prompt);
            }
        }
    }

    if let Some(wd) = profile
        .working_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if profile.preset != CliPresetKind::GeminiCli {
            cmd.current_dir(wd);
        }
    }

    if pipe_prompt_stdin {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    on_event(CliStreamEvent::Status(format!(
        "正在启动本地 CLI `{}` 并连接到共享 Afdec MCP ({mcp_url})…",
        profile.name
    )));

    let started = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("启动 CLI `{}` 失败：{e}", profile.command))?;

    if pipe_prompt_stdin {
        if let Some(mut stdin_pipe) = child.stdin.take() {
            use std::io::Write;
            let _ = stdin_pipe.write_all(prompt.as_bytes());
        }
    }

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "CLI stdout 不可用".to_owned())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "CLI stderr 不可用".to_owned())?;

    if !cancel.attach_child(child) {
        return Err("已取消执行".to_owned());
    }

    enum PipeLine {
        Stdout(String),
        Stderr(String),
    }

    let (tx, rx) = mpsc::channel::<PipeLine>();
    let tx_out = tx.clone();
    let out_thread = std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            let _ = tx_out.send(PipeLine::Stdout(line));
        }
    });
    let err_thread = std::thread::spawn(move || {
        let reader = BufReader::new(stderr);
        for line in reader.lines().map_while(Result::ok) {
            let _ = tx.send(PipeLine::Stderr(line));
        }
    });

    let mut parser = CliOutputParser::new(profile.preset);
    let mut stderr_lines: Vec<String> = Vec::new();

    for msg in rx {
        if cancel.is_cancelled() {
            break;
        }
        match msg {
            PipeLine::Stdout(line) => {
                parser.ingest_line(&line, &mut on_event);
            }
            PipeLine::Stderr(line) => {
                if stderr_lines.len() < 80 {
                    stderr_lines.push(line);
                }
            }
        }
    }

    let exit_status = cancel.wait_and_detach_child();
    let _ = out_thread.join();
    let _ = err_thread.join();
    drop(extra_guards);
    drop(mcp_cfg_guard);

    if cancel.is_cancelled() {
        return Err("已取消执行".to_owned());
    }

    let (mut final_text, thinking) = parser.finish();
    let ok = exit_status.is_some_and(|s| s.success());
    if !ok {
        let code = exit_status
            .and_then(|s| s.code())
            .map(|c| c.to_string())
            .unwrap_or_else(|| "signal".to_owned());
        let err_tail = stderr_lines.join("\n").trim().to_owned();
        if final_text.trim().is_empty() {
            return Err(format!(
                "CLI `{}` 执行失败（exit {code}，耗时 {}ms）{}",
                profile.name,
                started.elapsed().as_millis(),
                if err_tail.is_empty() {
                    String::new()
                } else {
                    format!("\n{err_tail}")
                }
            ));
        }
        if !err_tail.is_empty() {
            final_text.push_str(&format!("\n\n---\n**CLI 退出码 {code}**：\n```\n{err_tail}\n```"));
        }
    } else if final_text.trim().is_empty() && !stderr_lines.is_empty() {
        final_text = stderr_lines.join("\n");
    }

    Ok((final_text, thinking))
}

struct CliOutputParser {
    preset: CliPresetKind,
    text: String,
    thinking: String,
    emitted_stream_deltas: bool,
    fallback_result: Option<String>,
}

impl CliOutputParser {
    fn new(preset: CliPresetKind) -> Self {
        Self {
            preset,
            text: String::new(),
            thinking: String::new(),
            emitted_stream_deltas: false,
            fallback_result: None,
        }
    }

    fn ingest_line<F: FnMut(CliStreamEvent)>(&mut self, line: &str, on_event: &mut F) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        match self.preset {
            CliPresetKind::ClaudeCode => {
                if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                    let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
                    match kind {
                        "stream_event" => {
                            if let Some(delta) = val.get("event").and_then(|e| e.get("delta")) {
                                if let Some(t) = delta.get("text").and_then(Value::as_str) {
                                    self.emitted_stream_deltas = true;
                                    self.text.push_str(t);
                                    on_event(CliStreamEvent::Text(t.to_owned()));
                                } else if let Some(th) =
                                    delta.get("thinking").and_then(Value::as_str)
                                {
                                    self.thinking.push_str(th);
                                    on_event(CliStreamEvent::Thinking(th.to_owned()));
                                }
                            }
                        }
                        "assistant" => {
                            if let Some(blocks) = val
                                .get("message")
                                .and_then(|m| m.get("content"))
                                .and_then(Value::as_array)
                            {
                                for b in blocks {
                                    match b.get("type").and_then(Value::as_str) {
                                        Some("text") if !self.emitted_stream_deltas => {
                                            if let Some(t) = b.get("text").and_then(Value::as_str) {
                                                if !t.is_empty() {
                                                    if !self.text.is_empty() {
                                                        self.text.push('\n');
                                                        on_event(CliStreamEvent::Text(
                                                            "\n".to_owned(),
                                                        ));
                                                    }
                                                    self.text.push_str(t);
                                                    on_event(CliStreamEvent::Text(t.to_owned()));
                                                }
                                            }
                                        }
                                        Some("thinking") => {
                                            if let Some(th) =
                                                b.get("thinking").and_then(Value::as_str)
                                            {
                                                if !th.is_empty() {
                                                    self.thinking.push_str(th);
                                                    on_event(CliStreamEvent::Thinking(
                                                        th.to_owned(),
                                                    ));
                                                }
                                            }
                                        }
                                        Some("tool_use") => {
                                            if let Some(name) =
                                                b.get("name").and_then(Value::as_str)
                                            {
                                                on_event(CliStreamEvent::Status(format!(
                                                    "Claude Code 调用工具：{name}"
                                                )));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        "result" => {
                            if let Some(res_text) = val.get("result").and_then(Value::as_str) {
                                if !res_text.trim().is_empty() {
                                    self.fallback_result = Some(res_text.to_owned());
                                }
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                self.push_plain(line, on_event);
            }
            CliPresetKind::Codex => {
                if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                    let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
                    match kind {
                        "item.completed" | "item.updated" => {
                            if let Some(item) = val.get("item") {
                                let item_type =
                                    item.get("type").and_then(Value::as_str).unwrap_or("");
                                match item_type {
                                    "agent_message" if kind == "item.completed" => {
                                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                                            if !self.text.is_empty() {
                                                self.text.push('\n');
                                                on_event(CliStreamEvent::Text("\n".to_owned()));
                                            }
                                            self.text.push_str(t);
                                            on_event(CliStreamEvent::Text(t.to_owned()));
                                        }
                                    }
                                    "reasoning" if kind == "item.completed" => {
                                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                                            self.thinking.push_str(t);
                                            self.thinking.push('\n');
                                            on_event(CliStreamEvent::Thinking(format!("{t}\n")));
                                        }
                                    }
                                    "mcp_tool_call" => {
                                        let tool = item
                                            .get("tool")
                                            .and_then(Value::as_str)
                                            .unwrap_or("afdec");
                                        on_event(CliStreamEvent::Status(format!(
                                            "Codex 调用 MCP 工具：{tool}"
                                        )));
                                    }
                                    _ => {}
                                }
                            }
                        }
                        "error" => {
                            if let Some(m) = val.get("message").and_then(Value::as_str) {
                                self.push_plain(m, on_event);
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                self.push_plain(line, on_event);
            }
            CliPresetKind::GeminiCli => {
                if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                    let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
                    if kind == "message"
                        && val.get("role").and_then(Value::as_str) == Some("assistant")
                    {
                        if let Some(c) = val.get("content").and_then(Value::as_str) {
                            self.text.push_str(c);
                            on_event(CliStreamEvent::Text(c.to_owned()));
                        }
                        return;
                    }
                    if kind == "tool_use" {
                        if let Some(n) = val.get("tool_name").and_then(Value::as_str) {
                            on_event(CliStreamEvent::Status(format!("Gemini CLI 调用：{n}")));
                        }
                        return;
                    }
                    if let Some(r) = val.get("response").and_then(Value::as_str) {
                        self.fallback_result = Some(r.to_owned());
                        return;
                    }
                    return;
                }
                self.push_plain(line, on_event);
            }
            CliPresetKind::OpenCode | CliPresetKind::Custom => {
                self.push_plain(line, on_event);
            }
        }
    }

    fn push_plain<F: FnMut(CliStreamEvent)>(&mut self, line: &str, on_event: &mut F) {
        if !self.text.is_empty() {
            self.text.push('\n');
            on_event(CliStreamEvent::Text("\n".to_owned()));
        }
        self.text.push_str(line);
        on_event(CliStreamEvent::Text(line.to_owned()));
    }

    fn finish(mut self) -> (String, Option<String>) {
        if self.text.trim().is_empty() {
            if let Some(fb) = self.fallback_result.take() {
                self.text = fb;
            }
        }
        (
            self.text,
            (!self.thinking.trim().is_empty()).then_some(self.thinking),
        )
    }
}
