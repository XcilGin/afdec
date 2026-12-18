//! Persistent Studio configuration (`~/.afdec/studio.json`) and chat session store
//! (`~/.afdec/sessions.json`) with strict `0600` local file permissions and masked API key views.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static ID_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn generate_id(prefix: &str) -> String {
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts = now_ms();
    let mut hasher = blake3::Hasher::new();
    hasher.update(prefix.as_bytes());
    hasher.update(&ts.to_le_bytes());
    hasher.update(&seq.to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    let hex = hasher.finalize().to_hex();
    format!("{prefix}_{}", &hex.as_str()[..12])
}

/// Generates a strong per-launch hex session token for local HTTP API authentication.
pub fn generate_launch_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"afdec-studio-launch-token-v1");
    hasher.update(&now_ms().to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    hasher.update(&ID_SEQ.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    // Mix OS CSPRNG entropy via stdlib RandomState (works identically on macOS, Linux, and Windows).
    for i in 0u64..4 {
        let mut rh = RandomState::new().build_hasher();
        rh.write_u64(i);
        hasher.update(&rh.finish().to_le_bytes());
    }
    #[cfg(unix)]
    {
        if let Ok(mut f) = fs::File::open("/dev/urandom") {
            let mut rand_bytes = [0u8; 32];
            if io::Read::read_exact(&mut f, &mut rand_bytes).is_ok() {
                hasher.update(&rand_bytes);
            }
        }
    }
    let hex = hasher.finalize().to_hex();
    hex.as_str()[..32].to_owned()
}

pub fn studio_data_dir() -> PathBuf {
    if let Ok(custom) = env::var("AFDEC_STUDIO_HOME") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".afdec");
        }
    }
    if let Ok(profile) = env::var("USERPROFILE") {
        if !profile.trim().is_empty() {
            return PathBuf::from(profile).join(".afdec");
        }
    }
    env::temp_dir().join("afdec-studio")
}

pub fn config_file_path() -> PathBuf {
    studio_data_dir().join("studio.json")
}

pub fn sessions_file_path() -> PathBuf {
    studio_data_dir().join("sessions.json")
}

/// Supported LLM wire protocols for BYOK API Key profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    OpenAiCompat,
    Anthropic,
    Gemini,
}

impl Default for ProviderKind {
    fn default() -> Self {
        Self::OpenAiCompat
    }
}

/// User-configured BYOK API provider profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiProviderProfile {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub kind: ProviderKind,
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    pub model: String,
    #[serde(default = "default_true")]
    pub supports_vision: bool,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub proxy_url: Option<String>,
    #[serde(default)]
    pub extra_headers: BTreeMap<String, String>,
}

fn default_true() -> bool {
    true
}

fn default_max_tokens() -> u32 {
    8192
}

fn default_max_tool_turns() -> u32 {
    18
}

impl ApiProviderProfile {
    /// Resolves `env:VAR_NAME` indirection if used, otherwise returns the stored API key verbatim.
    pub fn effective_api_key(&self) -> String {
        let trimmed = self.api_key.trim();
        if let Some(var_name) = trimmed.strip_prefix("env:") {
            let var_name = var_name.trim();
            if var_name.is_empty() {
                return String::new();
            }
            return env::var(var_name).unwrap_or_default();
        }
        trimmed.to_owned()
    }

    /// Returns a UI-safe masked representation that never exposes raw secrets.
    pub fn to_view(&self) -> ApiProviderView {
        let effective = self.effective_api_key();
        ApiProviderView {
            id: self.id.clone(),
            name: self.name.clone(),
            kind: self.kind,
            base_url: self.base_url.clone(),
            api_key_masked: mask_secret(&self.api_key),
            has_api_key: !self.api_key.trim().is_empty(),
            effective_key_ready: !effective.is_empty() || is_local_endpoint(&self.base_url),
            model: self.model.clone(),
            supports_vision: self.supports_vision,
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            proxy_url: self.proxy_url.clone(),
            extra_headers: self.extra_headers.clone(),
        }
    }
}

pub fn is_local_endpoint(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    lower.starts_with("http://localhost")
        || lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://[::1]")
}

pub fn mask_secret(raw: &str) -> String {
    let s = raw.trim();
    if s.is_empty() {
        return String::new();
    }
    if s.starts_with("env:") {
        return s.to_owned();
    }
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= 8 {
        return "••••••••".to_owned();
    }
    let head: String = chars[..4].iter().collect();
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{head}••••{tail}")
}

/// UI-safe view of [`ApiProviderProfile`] with masked API key.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiProviderView {
    pub id: String,
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    pub api_key_masked: String,
    pub has_api_key: bool,
    pub effective_key_ready: bool,
    pub model: String,
    pub supports_vision: bool,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub proxy_url: Option<String>,
    pub extra_headers: BTreeMap<String, String>,
}

/// Built-in CLI preset protocol for auto-injecting Afdec's live shared MCP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CliPresetKind {
    ClaudeCode,
    Codex,
    GeminiCli,
    OpenCode,
    Custom,
}

impl Default for CliPresetKind {
    fn default() -> Self {
        Self::Custom
    }
}

/// User-linked local AI CLI profile bridged to Afdec's live shared MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliProfile {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub preset: CliPresetKind,
    pub command: String,
    #[serde(default)]
    pub args_template: Vec<String>,
    #[serde(default)]
    pub extra_args: Vec<String>,
    #[serde(default)]
    pub working_dir: Option<String>,
    #[serde(default)]
    pub prompt_via_stdin: bool,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Active AI mode in the Studio top switcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatMode {
    Api,
    Cli,
}

impl Default for ChatMode {
    fn default() -> Self {
        Self::Api
    }
}

/// Persisted root configuration (`~/.afdec/studio.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioConfig {
    #[serde(default)]
    pub active_mode: ChatMode,
    #[serde(default)]
    pub active_provider_id: Option<String>,
    #[serde(default)]
    pub active_cli_id: Option<String>,
    #[serde(default = "default_max_tool_turns")]
    pub max_tool_turns: u32,
    #[serde(default)]
    pub global_proxy_url: Option<String>,
    #[serde(default)]
    pub recent_workspaces: Vec<String>,
    #[serde(default)]
    pub providers: Vec<ApiProviderProfile>,
    #[serde(default)]
    pub clis: Vec<CliProfile>,
}

impl Default for StudioConfig {
    fn default() -> Self {
        Self {
            active_mode: ChatMode::Api,
            active_provider_id: None,
            active_cli_id: None,
            max_tool_turns: default_max_tool_turns(),
            global_proxy_url: None,
            recent_workspaces: Vec::new(),
            providers: Vec::new(),
            clis: Vec::new(),
        }
    }
}

/// UI-safe view of [`StudioConfig`] with masked API keys.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioConfigView {
    pub active_mode: ChatMode,
    pub active_provider_id: Option<String>,
    pub active_cli_id: Option<String>,
    pub max_tool_turns: u32,
    pub global_proxy_url: Option<String>,
    pub recent_workspaces: Vec<String>,
    pub providers: Vec<ApiProviderView>,
    pub clis: Vec<CliProfile>,
}

impl StudioConfig {
    pub fn to_view(&self) -> StudioConfigView {
        StudioConfigView {
            active_mode: self.active_mode,
            active_provider_id: self.active_provider_id.clone(),
            active_cli_id: self.active_cli_id.clone(),
            max_tool_turns: self.max_tool_turns,
            global_proxy_url: self.global_proxy_url.clone(),
            recent_workspaces: self.recent_workspaces.clone(),
            providers: self.providers.iter().map(ApiProviderProfile::to_view).collect(),
            clis: self.clis.clone(),
        }
    }

    pub fn push_recent_workspace(&mut self, path: &str) {
        let p = path.trim();
        if p.is_empty() {
            return;
        }
        self.recent_workspaces.retain(|x| x != p);
        self.recent_workspaces.insert(0, p.to_owned());
        self.recent_workspaces.truncate(12);
    }

    pub fn effective_proxy_for(&self, provider: &ApiProviderProfile) -> Option<String> {
        provider
            .proxy_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.global_proxy_url
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .map(str::to_owned)
    }

    pub fn load() -> Self {
        let path = config_file_path();
        match fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str::<Self>(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        write_private_atomic(&config_file_path(), json.as_bytes())
    }
}

/// Recorded tool call inside a chat message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolStep {
    pub call_id: String,
    pub name: String,
    pub arguments: Value,
    pub ok: bool,
    pub duration_ms: u64,
    pub result_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_png_base64: Option<String>,
}

/// A single message in a Studio conversation session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: String,
    pub role: String, // "user" | "assistant" | "system"
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_label: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_steps: Vec<ChatToolStep>,
    pub timestamp_ms: u64,
}

/// A persisted chat conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    pub created_ms: u64,
    pub updated_ms: u64,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
}

impl ChatSession {
    pub fn new(title: impl Into<String>) -> Self {
        let now = now_ms();
        Self {
            id: generate_id("chat"),
            title: title.into(),
            created_ms: now,
            updated_ms: now,
            messages: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SessionStore {
    pub sessions: Vec<ChatSession>,
}

impl SessionStore {
    pub fn load() -> Self {
        let path = sessions_file_path();
        match fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str::<Self>(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> io::Result<()> {
        // Keep persisted sessions nimble by keeping at most the latest 40 sessions
        // and trimming very old inline PNG thumbnails beyond the last 8 per session.
        let mut trimmed = self.clone();
        trimmed.sessions.truncate(40);
        for sess in &mut trimmed.sessions {
            let mut img_budget = 8usize;
            for msg in sess.messages.iter_mut().rev() {
                for step in msg.tool_steps.iter_mut().rev() {
                    if step.image_png_base64.is_some() {
                        if img_budget > 0 {
                            img_budget -= 1;
                        } else {
                            step.image_png_base64 = None;
                        }
                    }
                }
            }
        }
        let json = serde_json::to_string_pretty(&trimmed)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        write_private_atomic(&sessions_file_path(), json.as_bytes())
    }
}

/// Atomically writes a private file (`0700` dir, `0600` file on Unix).
pub fn write_private_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let tmp_name = format!(
        ".{}.tmp.{}.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("afdec"),
        std::process::id(),
        ID_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let tmp_path = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(tmp_name);

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        fs::write(&tmp_path, bytes)?;
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        #[cfg(windows)]
        {
            let _ = err;
            let _ = fs::remove_file(path);
            fs::rename(&tmp_path, path)?;
        }
        #[cfg(not(windows))]
        {
            return Err(err);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_secret_handles_env_short_and_standard_keys() {
        assert_eq!(mask_secret(""), "");
        assert_eq!(mask_secret("env:OPENAI_API_KEY"), "env:OPENAI_API_KEY");
        assert_eq!(mask_secret("short"), "••••••••");
        assert_eq!(mask_secret("sk-1234567890abcdef"), "sk-1••••cdef");
    }
}
