<p align="center">
  <img src="docs/assets/hero-banner.png" alt="Afdec Studio — AI-Native Flash/SWF Decompiler, Semantic Engine & Authoring Core" width="100%" />
</p>

<p align="center">
  <a href="https://xcil.cc/flashaimaster"><img src="https://img.shields.io/badge/Flagship%20App-FlashAIMaster%20%E2%86%97-d13415?style=flat-square&labelColor=1c1b18" alt="FlashAIMaster" /></a>
  <a href="https://github.com/XcilGin/afdec/releases/latest"><img src="https://img.shields.io/github/v/release/XcilGin/afdec?style=flat-square&color=1c1b18&label=Afdec%20Studio&labelColor=5c5b55" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Rust-Pure%20Safe-1c1b18?style=flat-square&labelColor=5c5b55" alt="Pure Rust" />
  <img src="https://img.shields.io/badge/VM-AVM2%20%2B%20AVM1-1c1b18?style=flat-square&labelColor=5c5b55" alt="Dual VM" />
  <img src="https://img.shields.io/badge/Protocol-MCP%20%2B%20JSON--RPC-1d7a5f?style=flat-square&labelColor=1c1b18" alt="MCP + JSON-RPC" />
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-5c5b55?style=flat-square&labelColor=1c1b18" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="./README.md">简体中文</a> · <strong>English</strong>
</p>

# Afdec — AI-Native Flash/SWF Decompiler, Semantic Engine & Studio Workbench

> [!TIP]
> **Looking to play and mod classic Flash games directly with natural language — without wiring up CLI, MCP, or external Flash players?**
> Try [**FlashAIMaster**](https://xcil.cc/flashaimaster), the official turnkey desktop workbench built by the author of Afdec (`Drag-and-drop .swf` · `Live in-app gameplay` · `One-click AI modding` · `macOS & Windows`).

**Afdec** is a 100% pure-Rust, `#![forbid(unsafe_code)]` Flash/SWF semantic engine, dual-VM (`AVM2 / AS3` & `AVM1 / AS1-2`) compiler, declarative vector/UI authoring toolkit, headless CPU rasterizer, dual-protocol (`MCP` + Local `JSON-RPC 2.0`) resident daemon, and built-in **Afdec Studio** end-user workbench.

It requires **zero JVM**, **zero Flex SDK**, **zero Node/Python runtime**, and **zero GPU/windowing dependencies**, compiling into a single native `afdec` binary alongside native macOS (`Afdec Studio.app`) and Windows (`Afdec Studio.exe`) desktop apps.

---

## Afdec Studio — End-User Client (BYOK API Key & 1-Click CLI Prompt)

<p align="center">
  <img src="docs/assets/studio-workbench.png" alt="Afdec Studio Live SWF AI Workbench" width="100%" />
</p>

Download prebuilt desktop apps from [**GitHub Releases (`v0.1.0`)**](https://github.com/XcilGin/afdec/releases/latest) or launch directly from the single binary (`afdec ui`):

| Bring Your Own API Key (BYOK) | Link Your Own AI CLI (Zero-Form Prompt) |
| :---: | :---: |
| <img src="docs/assets/studio-api-key.png" alt="Afdec Studio BYOK API Key Connection Hub" width="100%" /> | <img src="docs/assets/studio-cli-bridge.png" alt="Afdec Studio Zero-Form CLI Prompt & Shared MCP" width="100%" /> |
| **Multi-Protocol API Keys**: OpenAI / OpenAI-compatible (DeepSeek, OpenRouter, SiliconFlow, Ollama, custom base URL), Anthropic Claude, and Google Gemini — with live connectivity testing, model fetching, streaming 28-tool loops, multimodal PNG render feedback, and local `0600` key storage (`~/.afdec/studio.json`). | **Copy One Prompt, Zero Forms**: No binary paths, flags, or env forms to fill out — click once to copy a ready-to-send prompt (pre-filled with your live `/mcp` URL, `afdec mcp-proxy` stdio bridge, and currently open SWF workspaces) and paste it directly to **Claude Code**, **Codex CLI**, **Gemini CLI**, **Cursor**, or **Antigravity**. Every external tool call and `visual_render` syncs live to Studio. |

---

## Afdec vs. FlashAIMaster — Which Should You Use?

<p align="center">
  <a href="https://xcil.cc/flashaimaster">
    <img src="docs/assets/flashaimaster-card.png" alt="FlashAIMaster — Official Flagship Desktop App Built by the Author of Afdec" width="100%" />
  </a>
</p>

| | **Afdec** (This Repo · MIT) | [**FlashAIMaster**](https://xcil.cc/flashaimaster) (Official Flagship App) |
| :--- | :--- | :--- |
| **Target Audience** | Developers, reverse engineers, CI pipelines, MCP / CLI coding-agent power users | Players, Flash modders & creators who want turnkey play-and-mod out of the box |
| **Setup** | Build/run binary, bring your own API key or connect a local CLI / MCP host | Install & launch — zero CLI, zero MCP config, zero external runtime |
| **Flash Gameplay** | Headless static frame/symbol rasterization (`tiny-skia`) | Built-in live interactive Flash playback & instant playtesting loop |
| **Workflow** | 28-tool MCP / JSON-RPC engine + lightweight BYOK/CLI workbench (`afdec ui`) | Full desktop game workbench: drag `.swf`, play live, ask AI to mod gameplay/UI/stats |
| **Get It** | `cargo build --release` or [GitHub Releases](https://github.com/XcilGin/afdec/releases/latest) | [**xcil.cc/flashaimaster →**](https://xcil.cc/flashaimaster) |

---

## Headless Vector Authoring, Debug Overlay & Visual Diff

<p align="center">
  <img src="docs/assets/render-and-diff.png" alt="Real Afdec tiny-skia Headless Render, Debug Overlay and Component Visual Diff" width="100%" />
</p>

Every image above is generated directly by Afdec's built-in `afdec-vg` + `afdec-render` (`tiny-skia`) CPU rasterizer with zero Flash Player, zero browser, and zero GPU dependencies.

---

## Full-Stack Architecture

<p align="center">
  <img src="docs/assets/architecture-overview.png" alt="Afdec Full-Stack Architecture Overview" width="100%" />
</p>

### Core Capabilities

- **Zero-Ripple Binary Preservation (`afdec-swf`)**: Lossless `FWS` / `CWS` / `ZWS` container codec preserving untouched tags, forced-long headers, and original `RECT` encodings verbatim.
- **Unified Scene, Impact & Multi-SWF Semantic Graph (`afdec-graph`)**: Projects single or multi-SWF game directories into `SymbolCard` prefabs, lifted `TimelineTrack`s, fine-grained incremental `XrefGraph`, cross-SWF `ApplicationDomainIndex`, canonical emit-and-reparse equivalence checks, and cross-layer `graph.impact` intent slicing (constants, allocations, bounds, loops, persistence, UI grids, and 9-slice coupling).
- **Bijective Dual-VM Dialects & Verifiers (`afdec-avm2`, `afdec-avm1`)**: Lossless `Afdec-AS3` & `Afdec-AS2` with inline `raw_bytecode` / `raw_actions` isolation for obfuscated/Tag-253 blocks, `avmplus`-aligned dataflow verification, and surgical single-method / structural micro-patching.
- **Declarative Vector/UI DSL, Headless Renderer & Visual Diff (`afdec-vg`, `afdec-render`)**: Planar half-edge `DefineShape1..4` ↔ `Afdec-VG` / SVG roundtrip, on-demand font table loading with LRU outline budgets, `tiny-skia` CPU rasterizer, multimodal `debug_overlay`, and component-level `visual.diff` (geometry, appearance, text overflow, and sibling occlusion changes).
- **MVCC Transactions, Replayable Semantic Recipes & Patch Compiler (`afdec-author`, `afdec-engine`)**: Multi-client MVCC `TxId` snapshot isolation & explicit collaboration, CoW `RevisionId` DAG with pin/retention pruning and pointer-deduplicated memory + process RSS stats, drift-resistant `SemanticPatchRecipe` export/relocation/replay across game updates, and millisecond host-linked standalone `Patch SWF` compilation.
- **Dual-Protocol Server & Embedded Studio (`afdec-proto`, `afdec-daemon`, `afdec-studio`)**: 28 orthogonal tools exposed with a single `serde` + `schemars` source of truth over **MCP (`stdio` / Streamable HTTP+SSE)**, **Local JSON-RPC 2.0 (`stdio` / Unix Socket / Windows Named Pipe / TCP, NDJSON or LSP `Content-Length` framing)**, and **Afdec Studio (`afdec ui`)**.

---

## Quick Start

### 1. Launch Afdec Studio (Desktop App or Single Binary)

- **Prebuilt Desktop Apps**: Download `AfdecStudio-macOS-arm64.zip` or `AfdecStudio-Windows-x64.zip` from [**Releases**](https://github.com/XcilGin/afdec/releases/latest).
- **Build & Run from Source**:

```bash
# Build the single native binary
cargo build --release --bin afdec

# Launch Afdec Studio in your default browser (cross-platform)
./target/release/afdec ui
./target/release/afdec ui --workspace /path/to/game.swf
```

- **Package Standalone Desktop Apps**:

```bash
# macOS Apple Silicon / Intel -> dist/Afdec Studio.app
./scripts/package-macos.sh

# Windows x64 (natively on Windows PowerShell) -> dist/AfdecStudio-Windows-x64.zip
.\scripts\package-windows.ps1

# Windows x64 (cross-compiled from macOS/Linux with Zig) -> dist/AfdecStudio-Windows-x64.zip
AFDEC_ZIG_BIN=/path/to/zig ./scripts/package-windows-cross.sh
```

### 2. CLI Subcommands

```bash
# Inspect a single SWF or multi-SWF directory (overview or specific swf:// URI)
afdec inspect game.swf
afdec inspect ./game_dir --uri swf://UI/symbol/1151 --json

# Run full static verification (+ optional independent emit -> reparse semantic graph comparison)
afdec verify game.swf --verify-reparse [--json]

# Analyze cross-code, scene grid, 9-slice, and multi-SWF impact slices for an editing intent
afdec impact ./game_dir --keyword MAX_SLOTS --keyword bag --clue 30 [--json]

# Render Stage or Symbol to PNG, or compute structured component-level visual diffs
afdec render game.swf --target stage --frame 1 --scale 1.0 --debug-overlay -o preview.png
afdec visual-diff v1.swf v1_mod.swf --target stage -o diff_overlay.png [--json]

# Export and replay drift-resistant semantic edit recipes across game updates
afdec recipe export v1_orig.swf v1_mod.swf --name bag_60_mod -o bag_60.recipe.json
afdec recipe apply v2_official_update.swf --recipe bag_60.recipe.json --verify-reparse -o v2_mod.swf

# Compile a standalone Patch SWF linked against a host SWF/directory's ApplicationDomain
afdec compile-patch --host game.swf --vm avm2 --entry-class patch.HotkeyMod --swf-version 14 patch/HotkeyMod.as -o patch.swf
```

---

## MCP Client Integration

### 1. Local Coding Agent (`stdio` — Antigravity, Claude Code, Cursor)

Add `afdec` to your MCP client configuration (all diagnostics go strictly to `stderr`; `stdout` is 100% pure JSON-RPC):

```json
{
  "mcpServers": {
    "afdec": {
      "command": "/path/to/afdec",
      "args": ["mcp"]
    }
  }
}
```

### 2. Remote / Multi-Client Streamable HTTP + SSE

```bash
afdec mcp --http 127.0.0.1:8765
```

- `POST http://127.0.0.1:8765/mcp` — JSON-RPC 2.0 single/batch requests (`application/json` or `text/event-stream` via `Accept` header)
- `GET http://127.0.0.1:8765/mcp` — Persistent SSE notification stream
- Reuse the returned `Mcp-Session-Id` header on subsequent POST, GET and DELETE requests. Progress and cancellation are scoped to that session.
- Multimodal `visual_render` and `visual_diff(emit_diff_png=true)` return native MCP `{ "type": "image", "mimeType": "image/png", "data": "<base64>" }` blocks alongside structured component JSON.
- `resources/read` directly resolves any `swf://<movie>/...` URI (`stage`, `symbol/...`, `as3/...`, `as2/...`, `binary/...`, `asset/...`).

---

## Local High-Speed JSON-RPC 2.0 Daemon (Desktop / Host Integration)

```bash
# Unix Domain Socket (macOS / Linux) with NDJSON framing
afdec daemon --socket /tmp/afdec.sock

# Windows Named Pipe
afdec daemon --pipe afdec_engine

# TCP or stdio with optional LSP Content-Length framing
afdec daemon --tcp 127.0.0.1:9750 --framing ndjson
afdec daemon --stdio --framing lsp
```

Example NDJSON request / cancellation exchange:

```json
{"jsonrpc":"2.0","id":1,"method":"workspace.open","params":{"path":"/path/to/game.swf"}}
{"jsonrpc":"2.0","id":2,"method":"scene.get_symbol","params":{"uri":"swf://game/stage","detail_level":"standard"}}
{"jsonrpc":"2.0","id":3,"method":"code.verify","params":{"target":"all_movies"}}
{"jsonrpc":"2.0","method":"$/cancelRequest","params":{"id":3}}
```

---

## 28 Orthogonal Tools / RPC Methods

| Domain | JSON-RPC Methods (`MCP` uses `_`) |
| :--- | :--- |
| **Workspace & Tx (8)** | `workspace.open`, `workspace.create`, `workspace.status`, `workspace.save`, `workspace.close`, `tx.control`, `tx.apply_batch`, `tx.recipe` |
| **Graph & Impact (5)** | `graph.overview`, `graph.search`, `graph.xref`, `graph.diff_revisions`, `graph.impact` |
| **Scene & Assets (4)** | `scene.get_symbol`, `scene.get_timeline`, `scene.mutate_symbol`, `asset.manage` |
| **Dual-VM Code (6)** | `code.list_units`, `code.read`, `code.write`, `code.patch_structural`, `code.verify`, `author.compile_patch_swf` |
| **Visual & Render (5)** | `visual.read_vg`, `visual.write_vg`, `visual.render`, `visual.measure_bounds`, `visual.diff` |

### Editing & Saving Contracts

- Pass the `content_hash` from `code.read` as `expected_hash` to `code.write`. Fingerprints include AS3 defaults and referenced constants, and timeline fingerprints include effects such as blend modes.
- An AS3 method declaration must match the selected member. A compilation unit must contain the selected class and may introduce new companion classes. A target mismatch returns `-32011`; a stale hash returns `-32004`.
- Each `tx.apply_batch` input produces one step result. A symbol created earlier in a batch can be addressed by its export name in later steps. Asset and visual replacements preserve the target kind.
- `workspace.save` prepares every output beside its destination before replacing any file atomically.

---

## Architecture & Specification Index

- [ARCHITECTURE.md](./ARCHITECTURE.md) — Design Axioms, Crate DAG, Dependency Whitelist & Quality Gates
- [docs/spec/01-binary-container-and-dirty-patching.md](./docs/spec/01-binary-container-and-dirty-patching.md) — Layer 0 Span-Preserving SWF Container
- [docs/spec/02-semantic-scene-and-multi-swf-graph.md](./docs/spec/02-semantic-scene-and-multi-swf-graph.md) — Layer 1 Unified Scene, Timeline & Multi-SWF XrefGraph
- [docs/spec/03-dual-vm-ir-dialect-and-verifier.md](./docs/spec/03-dual-vm-ir-dialect-and-verifier.md) — Layer 2 Dual-VM IR, `Afdec-AS3`/`AS2` & `avmplus` Verifier
- [docs/spec/04-declarative-visual-dsl-and-renderer.md](./docs/spec/04-declarative-visual-dsl-and-renderer.md) — Layer 3 `Afdec-VG` DSL & `tiny-skia` Headless Renderer
- [docs/spec/05-daemon-transactions-and-protocol.md](./docs/spec/05-daemon-transactions-and-protocol.md) — Layer 4 MVCC CoW Transactions, Dual-Protocol Transport & 28-Tool Contract

---

## Related

[**FlashAIMaster**](https://xcil.cc/flashaimaster) is a commercial desktop workbench maintained by the author for end-to-end Flash game modding. **Afdec** is an independent, MIT-licensed open-source engine built for developers and AI agents (CLI / MCP).

## License

Licensed under the [MIT License](./LICENSE).
