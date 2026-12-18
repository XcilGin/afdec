# Afdec — AI-Native Flash/SWF Decompiler, Semantic Engine & Authoring Core

**Afdec** is a 100% pure-Rust, `#![forbid(unsafe_code)]` Flash/SWF semantic engine, dual-VM (`AVM2 / AS3` & `AVM1 / AS1-2`) compiler, declarative vector/UI authoring toolkit, headless CPU rasterizer, and dual-protocol (`MCP` + Local `JSON-RPC 2.0`) resident daemon.

It requires **zero JVM**, **zero Flex SDK**, and **zero GPU/windowing dependencies**, compiling into a single native `afdec` binary.

---

## Core Capabilities

- **Zero-Ripple Binary Preservation (`afdec-swf`)**: Lossless `FWS` / `CWS` / `ZWS` container codec preserving untouched tags, forced-long headers, and original `RECT` encodings verbatim.
- **Unified Scene, Impact & Multi-SWF Semantic Graph (`afdec-graph`)**: Projects single or multi-SWF game directories into `SymbolCard` prefabs, lifted `TimelineTrack`s, fine-grained incremental `XrefGraph`, cross-SWF `ApplicationDomainIndex`, canonical emit-and-reparse equivalence checks, and cross-layer `graph.impact` intent slicing (constants, allocations, bounds, loops, persistence, UI grids, and 9-slice coupling).
- **Bijective Dual-VM Dialects & Verifiers (`afdec-avm2`, `afdec-avm1`)**: Lossless `Afdec-AS3` & `Afdec-AS2` with inline `raw_bytecode` / `raw_actions` isolation for obfuscated/Tag-253 blocks, `avmplus`-aligned dataflow verification, and surgical single-method / structural micro-patching.
- **Declarative Vector/UI DSL, Headless Renderer & Visual Diff (`afdec-vg`, `afdec-render`)**: Planar half-edge `DefineShape1..4` ↔ `Afdec-VG` / SVG roundtrip, on-demand font table loading with LRU outline budgets, `tiny-skia` CPU rasterizer, multimodal `debug_overlay`, and component-level `visual.diff` (geometry, appearance, text overflow, and sibling occlusion changes).
- **MVCC Transactions, Replayable Semantic Recipes & Patch Compiler (`afdec-author`, `afdec-engine`)**: Multi-client MVCC `TxId` snapshot isolation & explicit collaboration, CoW `RevisionId` DAG with pin/retention pruning and pointer-deduplicated memory + process RSS stats, drift-resistant `SemanticPatchRecipe` export/relocation/replay across game updates, and millisecond host-linked standalone `Patch SWF` compilation.
- **Dual-Protocol Server (`afdec-proto`, `afdec-daemon`)**: 28 orthogonal tools exposed with a single `serde` + `schemars` source of truth over both **MCP (`stdio` / Streamable HTTP+SSE)** and **Local JSON-RPC 2.0 (`stdio` / Unix Socket / Windows Named Pipe / TCP, NDJSON or LSP `Content-Length` framing)**.

---

## Quick Start

### Build the Single Native Binary

```bash
cargo build --release --bin afdec
# Binary path: target/release/afdec
```

### Afdec Studio (End-User Client: BYOK API Key & Local CLI Bridge)

Launch the built-in local AI workbench directly from the single binary (cross-platform, zero Node/Python dependency):

```bash
# Open Afdec Studio in your default browser (auto-starts shared MCP server + local workbench)
afdec ui
afdec ui --workspace /path/to/game.swf
```

Or build the standalone native macOS desktop window app (`dist/Afdec Studio.app`):

```bash
./scripts/package-macos.sh
open "dist/Afdec Studio.app"
```

Or build the standalone native Windows x64 portable desktop app (`dist/AfdecStudio-Windows-x64/Afdec Studio.exe` + `.zip`):

```powershell
# On Windows (PowerShell, with MSVC / Zig / MinGW-w64):
.\scripts\package-windows.ps1
```

```bash
# Cross-compile Windows x64 directly from macOS/Linux (requires Zig + rustup target x86_64-pc-windows-gnu):
./scripts/package-windows-cross.sh
```

Inside **Afdec Studio**:
- **API Key Mode (BYOK)**: Configure your own API Key for OpenAI / OpenAI-compatible (DeepSeek, OpenRouter, SiliconFlow, Ollama, custom base URL), Anthropic Claude, or Google Gemini — with live connectivity testing, model list fetching, streaming tool calls across all 28 Afdec tools, and inline SWF render previews. Keys are stored locally with `0600` permissions in `~/.afdec/studio.json` (and support `env:VAR_NAME`).
- **Local CLI Mode**: Auto-detect and bridge your local AI CLI (`claude`, `codex`, `gemini`, `opencode`, or custom CLI templates) directly to Afdec Studio's live shared MCP server via `afdec mcp-proxy`, keeping open SWF workspaces, edits, and rendered previews synchronized in real time.

### CLI Subcommands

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
- Reuse the returned `Mcp-Session-Id` header on subsequent POST, GET and DELETE requests. Progress and cancellation are scoped to that session. An SSE POST streams progress on its own response. For JSON responses, open a GET stream in the same session to receive progress.
- Workspaces support multi-client MVCC snapshot isolation: `tx_control(begin)` returns a `tx_id` bound to the calling session. Uninvolved sessions observe committed `head` without dirty reads, while multiple agents can either open independent draft transactions or explicitly pass the same `tx_id` to collaborate on one transaction. If a movie alias appears in multiple workspaces, pass an explicit `workspace_id` to disambiguate it.
- Multimodal `visual_render` and `visual_diff(emit_diff_png=true)` return native MCP `{ "type": "image", "mimeType": "image/png", "data": "<base64>" }` blocks alongside structured component JSON.
- `resources/read` directly resolves any `swf://<movie>/...` URI (`stage`, `symbol/...`, `as3/...`, `as2/...`, `binary/...`, `asset/...`).

---

## Local High-Speed JSON-RPC 2.0 Daemon (Desktop / JVM 21 Host Integration)

```bash
# Unix Domain Socket (macOS / Linux) with NDJSON framing (default, optimal for JVM 21 streams)
afdec daemon --socket /tmp/afdec.sock

# Windows Named Pipe
afdec daemon --pipe afdec_engine

# TCP or stdio with optional LSP Content-Length framing
afdec daemon --tcp 127.0.0.1:9750 --framing ndjson
afdec daemon --stdio --framing lsp
```

Example NDJSON request / cancellation / progress exchange:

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

### Editing and saving

- Pass the `content_hash` from `code.read` as `expected_hash` to `code.write`. Refresh cached hashes after upgrading. Fingerprints now include AS3 defaults and referenced constants, and timeline fingerprints include effects such as blend modes.
- An AS3 method declaration must match the selected member. A compilation unit must contain the selected class and may introduce new companion classes. A target mismatch returns `-32011`. A stale hash returns `-32004`.
- Each `tx.apply_batch` input produces one step result. A symbol created earlier in a batch can be addressed by its export name in later steps. Asset and visual replacements preserve the target kind.
- `workspace.save` prepares every output beside its destination before replacing any file. Each replacement is atomic. An interruption during publication can leave a mix of old and new files in a multi-movie directory.

---

## Architecture & Specification Index

- [ARCHITECTURE.md](./ARCHITECTURE.md) — Design Axioms, 12-Crate DAG, Dependency Whitelist & M0–M6 Quality Gates
- [docs/spec/01-binary-container-and-dirty-patching.md](./docs/spec/01-binary-container-and-dirty-patching.md) — Layer 0 Span-Preserving SWF Container
- [docs/spec/02-semantic-scene-and-multi-swf-graph.md](./docs/spec/02-semantic-scene-and-multi-swf-graph.md) — Layer 1 Unified Scene, Timeline & Multi-SWF XrefGraph
- [docs/spec/03-dual-vm-ir-dialect-and-verifier.md](./docs/spec/03-dual-vm-ir-dialect-and-verifier.md) — Layer 2 Dual-VM IR, `Afdec-AS3`/`AS2` & `avmplus` Verifier
- [docs/spec/04-declarative-visual-dsl-and-renderer.md](./docs/spec/04-declarative-visual-dsl-and-renderer.md) — Layer 3 `Afdec-VG` DSL & `tiny-skia` Headless Renderer
- [docs/spec/05-daemon-transactions-and-protocol.md](./docs/spec/05-daemon-transactions-and-protocol.md) — Layer 4 MVCC CoW Transactions, Dual-Protocol Transport & 28-Tool Contract

---

## License

Licensed under the [MIT License](./LICENSE).
