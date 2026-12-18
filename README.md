<p align="center">
  <img src="docs/assets/hero-banner.png" alt="Afdec Studio — AI 原生 Flash/SWF 反编译引擎、语义编译内核与桌面工作台" width="100%" />
</p>

<p align="center">
  <a href="https://xcil.cc/flashaimaster"><img src="https://img.shields.io/badge/%E6%97%97%E8%88%B0%E6%A1%8C%E9%9D%A2%E7%AB%AF-FlashAIMaster%20%E2%86%97-d13415?style=flat-square&labelColor=1c1b18" alt="FlashAIMaster" /></a>
  <a href="https://github.com/XcilGin/afdec/releases/latest"><img src="https://img.shields.io/github/v/release/XcilGin/afdec?style=flat-square&color=1c1b18&label=Afdec%20Studio&labelColor=5c5b55" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Rust-Pure%20Safe-1c1b18?style=flat-square&labelColor=5c5b55" alt="Pure Rust" />
  <img src="https://img.shields.io/badge/VM-AVM2%20%2B%20AVM1-1c1b18?style=flat-square&labelColor=5c5b55" alt="Dual VM" />
  <img src="https://img.shields.io/badge/Protocol-MCP%20%2B%20JSON--RPC-1d7a5f?style=flat-square&labelColor=1c1b18" alt="MCP + JSON-RPC" />
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-5c5b55?style=flat-square&labelColor=1c1b18" alt="MIT License" /></a>
</p>

<p align="center">
  <strong>简体中文</strong> · <a href="./README.en.md">English</a>
</p>

# Afdec — AI 原生 Flash/SWF 反编译引擎、语义内核与 Studio 工作台

> [!TIP]
> **想直接用自然语言游玩并魔改经典 Flash 游戏，省去手动配置 CLI、MCP 和外部 Flash 播放器的繁琐步骤？**
> 欢迎体验由 Afdec 作者打造的官方开箱即用旗舰桌面端 [**FlashAIMaster**](https://xcil.cc/flashaimaster)（`拖入 .swf` · `应用内实时游玩` · `自然语言一键 AI 魔改` · `macOS & Windows`）。

**Afdec** 是一套 100% 纯 Rust、`#![forbid(unsafe_code)]` 从零构建的 Flash/SWF 语义引擎、双核虚拟机（`AVM2 / AS3` & `AVM1 / AS1-2`）反编译与编译器、声明式矢量/UI 创作工具链、无头 CPU 光栅化渲染器、双协议（`MCP` + 本地 `JSON-RPC 2.0`）常驻守护进程，以及内置的 **Afdec Studio** 终端工作台。

全栈**零 JVM**、**零 Flex SDK**、**零 Node/Python 运行时**、**零 GPU/窗口系统依赖**，可编译为单个原生 `afdec` 可执行文件，并提供原生的 macOS（`Afdec Studio.app`）与 Windows（`Afdec Studio.exe`）桌面客户端。

---

## Afdec Studio — 桌面工作台（自带 API Key & 一键复制 CLI 提示词）

<p align="center">
  <img src="docs/assets/studio-workbench.png" alt="Afdec Studio 实时 SWF AI 工作台" width="100%" />
</p>

可直接从 [**GitHub Releases（`v0.1.0`）**](https://github.com/XcilGin/afdec/releases/latest) 下载预构建桌面客户端，或通过单文件二进制直接启动（`afdec ui`）：

| 自带 API Key（BYOK） | 链接自己的 AI CLI（免填表单提示词） |
| :---: | :---: |
| <img src="docs/assets/studio-api-key.png" alt="Afdec Studio BYOK API Key 连接中心" width="100%" /> | <img src="docs/assets/studio-cli-bridge.png" alt="Afdec Studio 免填表单 CLI 提示词与共享 MCP" width="100%" /> |
| **多协议 API Key 直连**：支持 OpenAI / OpenAI 兼容接口（DeepSeek、OpenRouter、SiliconFlow、Ollama 及自定义 Base URL）、Anthropic Claude 与 Google Gemini——内置实时连通性测试、模型列表拉取、流式 28 工具调用闭环、多模态 PNG 渲染图回看，凭证仅以 `0600` 权限保存在本机（`~/.afdec/studio.json`）。 | **复制一段提示词，零表单配置**：无需手动填写二进制路径、启动参数或环境变量——一键复制预填好本机实时 `/mcp` 地址、`afdec mcp-proxy` stdio 桥接以及当前打开 SWF 工作区的接入提示词，直接发送给 **Claude Code**、**Codex CLI**、**Gemini CLI**、**Cursor** 或 **Antigravity**。外部 CLI 的每次工具调用与 `visual_render` 都会实时同步展示在 Studio 中。 |

---

## Afdec 与 FlashAIMaster — 该选哪一个？

<p align="center">
  <a href="https://xcil.cc/flashaimaster">
    <img src="docs/assets/flashaimaster-card.png" alt="FlashAIMaster — Afdec 作者打造的官方旗舰桌面端" width="100%" />
  </a>
</p>

| | **Afdec**（本仓库 · MIT 开源） | [**FlashAIMaster**](https://xcil.cc/flashaimaster)（官方旗舰桌面端） |
| :--- | :--- | :--- |
| **适用人群** | 开发者、逆向工程师、CI 流水线、MCP / CLI Coding Agent 重度用户 | 希望开箱即用、直接游玩并魔改经典 Flash 游戏的玩家与创作者 |
| **上手方式** | 编译或运行二进制，自带 API Key 或接入本机 CLI / MCP 客户端 | 安装即用——零 CLI、零 MCP 配置、零外部运行时依赖 |
| **Flash 游玩** | 无头静态帧 / 元件光栅化渲染（`tiny-skia`） | 内置实时交互式 Flash 游玩环境与即时试玩验证闭环 |
| **工作流** | 28 工具 MCP / JSON-RPC 引擎 + 轻量 BYOK / CLI 工作台（`afdec ui`） | 完整桌面游戏魔改工作台：拖入 `.swf`、实时试玩、自然语言让 AI 修改玩法/界面/数值 |
| **获取方式** | `cargo build --release` 或 [GitHub Releases](https://github.com/XcilGin/afdec/releases/latest) | [**xcil.cc/flashaimaster →**](https://xcil.cc/flashaimaster) |

---

## 无头矢量创作、Debug Overlay 与组件级视觉差分

<p align="center">
  <img src="docs/assets/render-and-diff.png" alt="Afdec 内置 tiny-skia 无头渲染、Debug Overlay 与组件级视觉差分实拍" width="100%" />
</p>

上方展示的每一张画面均由 Afdec 内置的 `afdec-vg` + `afdec-render`（`tiny-skia`）CPU 光栅化引擎直接渲染生成，全程不依赖 Flash Player、浏览器或 GPU。

---

## 全栈架构

<p align="center">
  <img src="docs/assets/architecture-overview.png" alt="Afdec 全栈架构总览" width="100%" />
</p>

### 核心能力

- **零涟漪二进制无损保真（`afdec-swf`）**：完整支持 `FWS` / `CWS` / `ZWS` 容器编解码，原样保留未改动 Tag 字节流、强制长头（Forced-Long Header）及原始 `RECT` 位编码。
- **统一场景、影响面与多 SWF 语义图（`afdec-graph`）**：将单个或多个 SWF 联合游戏目录投影为 `SymbolCard` 预制体、轨道化 `TimelineTrack`、细粒度增量 `XrefGraph` 与跨 SWF `ApplicationDomainIndex`；支持规范化写出重解析等价性校验，以及跨代码、常量、内存分配、边界检查、循环、持久化、UI 网格与九宫格耦合的 `graph.impact` 意图影响切片。
- **双射双核虚拟机方言与静态校验器（`afdec-avm2`、`afdec-avm1`）**：提供无损双射的 `Afdec-AS3` 与 `Afdec-AS2` 方言，对强混淆及 Tag-253 跨跳指令提供内联 `raw_bytecode` / `raw_actions` 隔离，内置对齐 `avmplus` 的数据流校验器，并支持手术级单方法与结构化微创补丁。
- **声明式矢量/UI DSL、无头渲染与视觉差分（`afdec-vg`、`afdec-render`）**：基于平面半边拓扑实现 `DefineShape1..4` ↔ `Afdec-VG` / SVG 双向无损往返；按需加载字体表并内置 LRU 轮廓缓存预算；集成 `tiny-skia` CPU 光栅化、多模态 `debug_overlay` 标注以及组件级 `visual.diff`（几何位置、外观样式、文本溢出与同级遮挡检测）。
- **MVCC 快照事务、可重放语义配方与 Patch SWF 编译器（`afdec-author`、`afdec-engine`）**：支持多客户端 MVCC `TxId` 快照隔离与显式协作、带 Pin / 保留策略裁剪和指针去重内存 + 进程 RSS 统计的 CoW `RevisionId` DAG、抗官方版本更新漂移的 `SemanticPatchRecipe` 导出/重定位/重放，以及毫秒级链接宿主域的独立 `Patch SWF` 编译。
- **双协议服务与内置工作台（`afdec-proto`、`afdec-daemon`、`afdec-studio`）**：基于 `serde` + `schemars` 单一契约源暴露 28 个正交工具，同时覆盖 **MCP（`stdio` / Streamable HTTP+SSE）**、**本地高速 JSON-RPC 2.0（`stdio` / Unix Socket / Windows Named Pipe / TCP，支持 NDJSON 与 LSP `Content-Length` 帧协议）**以及 **Afdec Studio（`afdec ui`）**。

---

## 快速开始

### 1. 启动 Afdec Studio（桌面应用或单文件二进制）

- **预构建桌面客户端**：前往 [**Releases**](https://github.com/XcilGin/afdec/releases/latest) 下载 `AfdecStudio-macOS-arm64.zip` 或 `AfdecStudio-Windows-x64.zip`。
- **从源码构建并运行**：

```bash
# 编译单个原生二进制文件
cargo build --release --bin afdec

# 在默认浏览器中启动 Afdec Studio（跨平台）
./target/release/afdec ui
./target/release/afdec ui --workspace /path/to/game.swf
```

- **打包独立桌面客户端**：

```bash
# macOS Apple Silicon / Intel -> dist/Afdec Studio.app
./scripts/package-macos.sh

# Windows x64（在 Windows PowerShell 原生打包）-> dist/AfdecStudio-Windows-x64.zip
.\scripts\package-windows.ps1

# Windows x64（在 macOS/Linux 上通过 Zig 交叉编译）-> dist/AfdecStudio-Windows-x64.zip
AFDEC_ZIG_BIN=/path/to/zig ./scripts/package-windows-cross.sh
```

### 2. CLI 子命令

```bash
# 检视单个 SWF 或多 SWF 游戏目录（总览或指定 swf:// URI）
afdec inspect game.swf
afdec inspect ./game_dir --uri swf://UI/symbol/1151 --json

# 运行全量静态校验（可选开启独立写出 -> 重解析语义图等价比对）
afdec verify game.swf --verify-reparse [--json]

# 按编辑意图分析跨代码、场景网格、九宫格与多 SWF 的影响面切片
afdec impact ./game_dir --keyword MAX_SLOTS --keyword bag --clue 30 [--json]

# 将舞台或元件无头渲染为 PNG，或计算结构化组件级视觉差分
afdec render game.swf --target stage --frame 1 --scale 1.0 --debug-overlay -o preview.png
afdec visual-diff v1.swf v1_mod.swf --target stage -o diff_overlay.png [--json]

# 导出并跨游戏版本重放抗漂移语义补丁配方
afdec recipe export v1_orig.swf v1_mod.swf --name bag_60_mod -o bag_60.recipe.json
afdec recipe apply v2_official_update.swf --recipe bag_60.recipe.json --verify-reparse -o v2_mod.swf

# 链接宿主 SWF / 游戏目录的 ApplicationDomain，编译独立 Patch SWF
afdec compile-patch --host game.swf --vm avm2 --entry-class patch.HotkeyMod --swf-version 14 patch/HotkeyMod.as -o patch.swf
```

---

## MCP 客户端集成

### 1. 本地 Coding Agent（`stdio` — Antigravity、Claude Code、Cursor）

将 `afdec` 添加到你的 MCP 客户端配置中（所有诊断日志严格输出至 `stderr`，`stdout` 为 100% 纯净 JSON-RPC 流）：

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

### 2. 远程 / 多客户端 Streamable HTTP + SSE

```bash
afdec mcp --http 127.0.0.1:8765
```

- `POST http://127.0.0.1:8765/mcp` — JSON-RPC 2.0 单条/批量请求（根据 `Accept` 请求头返回 `application/json` 或 `text/event-stream`）
- `GET http://127.0.0.1:8765/mcp` — 长连接 SSE 通知事件流
- 后续 `POST`、`GET` 与 `DELETE` 请求复用响应返回的 `Mcp-Session-Id` 请求头，进度通知与请求取消均按会话隔离。
- 多模态 `visual_render` 与 `visual_diff(emit_diff_png=true)` 会同时返回结构化组件 JSON 与原生 MCP `{ "type": "image", "mimeType": "image/png", "data": "<base64>" }` 图像块。
- `resources/read` 可直接解析任意 `swf://<movie>/...` URI（`stage`、`symbol/...`、`as3/...`、`as2/...`、`binary/...`、`asset/...`）。

---

## 本地高速 JSON-RPC 2.0 守护进程（桌面端 / 宿主集成）

```bash
# Unix Domain Socket（macOS / Linux），NDJSON 帧格式
afdec daemon --socket /tmp/afdec.sock

# Windows Named Pipe
afdec daemon --pipe afdec_engine

# TCP 或 stdio（可选 LSP Content-Length 帧格式）
afdec daemon --tcp 127.0.0.1:9750 --framing ndjson
afdec daemon --stdio --framing lsp
```

NDJSON 请求与取消交互示例：

```json
{"jsonrpc":"2.0","id":1,"method":"workspace.open","params":{"path":"/path/to/game.swf"}}
{"jsonrpc":"2.0","id":2,"method":"scene.get_symbol","params":{"uri":"swf://game/stage","detail_level":"standard"}}
{"jsonrpc":"2.0","id":3,"method":"code.verify","params":{"target":"all_movies"}}
{"jsonrpc":"2.0","method":"$/cancelRequest","params":{"id":3}}
```

---

## 28 个正交工具 / RPC 方法

| 能力域 | JSON-RPC 方法名（MCP 中将 `.` 替换为 `_`） |
| :--- | :--- |
| **工作区与事务（8）** | `workspace.open`, `workspace.create`, `workspace.status`, `workspace.save`, `workspace.close`, `tx.control`, `tx.apply_batch`, `tx.recipe` |
| **语义图与影响面（5）** | `graph.overview`, `graph.search`, `graph.xref`, `graph.diff_revisions`, `graph.impact` |
| **场景与资源（4）** | `scene.get_symbol`, `scene.get_timeline`, `scene.mutate_symbol`, `asset.manage` |
| **双核虚拟机代码（6）** | `code.list_units`, `code.read`, `code.write`, `code.patch_structural`, `code.verify`, `author.compile_patch_swf` |
| **矢量与视觉渲染（5）** | `visual.read_vg`, `visual.write_vg`, `visual.render`, `visual.measure_bounds`, `visual.diff` |

### 编辑与保存契约

- 调用 `code.write` 时，需将 `code.read` 返回的 `content_hash` 作为 `expected_hash` 传入；指纹涵盖 AS3 默认参数及引用常量，时间轴指纹涵盖混合模式（Blend Mode）等视觉效果。
- AS3 方法声明必须与目标成员匹配；编译单元必须包含所选类，并允许同时引入新的伴生类。目标不匹配返回 `-32011`，哈希过期冲突返回 `-32004`。
- `tx.apply_batch` 的每条输入均对应产出一条步骤结果；批次内前序步骤新建的元件可直接在后续步骤中通过导出名寻址；资源与矢量替换会严格保持目标类型不变。
- `workspace.save` 会先在目标路径旁完整准备好所有输出文件，再原子替换目标文件。

---

## 架构与技术规范索引

- [ARCHITECTURE.md](./ARCHITECTURE.md) — 设计公理、Crate 依赖 DAG、第三方依赖白名单与质量门禁
- [docs/spec/01-binary-container-and-dirty-patching.md](./docs/spec/01-binary-container-and-dirty-patching.md) — Layer 0 Span-Preserving 无损 SWF 二进制容器
- [docs/spec/02-semantic-scene-and-multi-swf-graph.md](./docs/spec/02-semantic-scene-and-multi-swf-graph.md) — Layer 1 统一场景、时间轴与多 SWF XrefGraph 语义图
- [docs/spec/03-dual-vm-ir-dialect-and-verifier.md](./docs/spec/03-dual-vm-ir-dialect-and-verifier.md) — Layer 2 双核虚拟机 IR、`Afdec-AS3`/`AS2` 方言与 `avmplus` 静态校验器
- [docs/spec/04-declarative-visual-dsl-and-renderer.md](./docs/spec/04-declarative-visual-dsl-and-renderer.md) — Layer 3 `Afdec-VG` 声明式矢量 DSL 与 `tiny-skia` 无头渲染器
- [docs/spec/05-daemon-transactions-and-protocol.md](./docs/spec/05-daemon-transactions-and-protocol.md) — Layer 4 MVCC CoW 事务、双协议传输层与 28 工具完整契约

---

## 相关项目

[**FlashAIMaster**](https://xcil.cc/flashaimaster) 是由作者维护的商业桌面工作台，面向开箱即用的端到端 Flash 游戏游玩与魔改体验；**Afdec** 则是独立的 MIT 开源语义引擎，面向开发者与 AI Agent（CLI / MCP）场景。

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源。
