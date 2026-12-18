# Layer 4：MVCC CoW 事务状态机、双协议守护进程传输层与 28 工具完整契约手册

> 对应 Crate：`crates/afdec-engine`、`crates/afdec-proto`、`crates/afdec-daemon`、`bins/afdec`。
> 核心目标：将底层双核编译与语义图引擎封装为**高并发、会话隔离、零污染、可瞬时回滚且内存预算可控的内存驻留守护进程**，并通过一套正交、Token 密度极高的 **28 工具语义契约**同时无缝服务通用 Coding Agent（MCP）与自研桌面工作台（本地高速 JSON-RPC 2.0）。

---

## 1. 会话、不可变快照 DAG 与 CoW 事务状态机

### 1.1 状态流转图

```mermaid
stateDiagram-v2
    [*] --> Idle: "workspace.open / workspace.create"
    Idle --> Committed: "初始化 RevisionId(0) 不可变快照"

    state Committed {
        [*] --> Ready
        Ready --> Ready: "只读查询 / 渲染 / O(1) checkout(rev)"
    }

    Committed --> TxPending: "tx.control(begin) 或隐式单步修改"
    TxPending --> TxPending: "追加代码/场景/矢量/资产变更"
    TxPending --> Verifying: "tx.control(verify) / commit"

    Verifying --> Committed: "校验通过 -> 生成新 RevisionId(n+1) + SemanticDiff"
    Verifying --> TxFailed: "校验失败 -> 生成因果 VerifyReport"

    TxFailed --> TxPending: "显式事务: 保持挂起待修复或继续编辑"
    TxFailed --> Committed: "隐式单步事务: 自动原子回滚至原 RevisionId"
    TxPending --> Committed: "tx.control(rollback): 丢弃暂存变更"
```

### 1.2 核心内存对象模型（`afdec-engine`）

```rust
pub struct Engine {
    workspaces: RwLock<FxHashMap<WorkspaceId, Arc<RwLock<WorkspaceState>>>>,
}

pub struct WorkspaceState {
    pub workspace_id: WorkspaceId,
    pub head: RevisionId,
    /// Append-only 不可变快照 DAG：每个 Revision 通过 Arc 共享未修改的 MovieSnapshot/TagSlot/MethodBody，
    /// 任意历史版本 checkout(revision_id) 为 O(1) 指针切换；支持 pin/unpin 与 RetentionPolicy 自动裁剪。
    pub revisions: FxHashMap<RevisionId, Arc<RevisionSnapshot>>,
    /// MVCC 多并发草稿事务表：按单调递增 TxId 索引并记录 owner_scope: Option<ClientScopeId>。
    /// 未绑定该 TxId 的其他客户端只读请求严格观察 committed head（零脏读泄漏）；显式传入 tx_id 可跨客户端协同编辑。
    pub transactions: FxHashMap<TxId, TransactionBuffer>,
    pub pinned_revisions: BTreeSet<RevisionId>,
    pub retention_policy: RetentionPolicy,
}

pub struct RevisionSnapshot {
    pub id: RevisionId,
    pub parent: Option<RevisionId>,
    pub timestamp_ms: u64,
    pub summary: String,
    pub graph: Arc<WorkspaceGraph>,
    pub diff_from_parent: Arc<SemanticDiff>,
}
```

### 1.3 两种事务使用模式

1. **隐式单步原子模式（默认 `auto_commit: true`）**：
   - 当无活跃显式事务时，调用任意写工具（如 `code.write`、`scene.mutate_symbol`、`tx.apply_batch`）自动开启瞬时事务 → 执行变更 → 运行完整 `VerifyPipeline`（SWF 拓扑 + AVM2 `avmplus` + AVM1 偏移/池校验）：
     - **通过**：提交为新 `RevisionId`，返回 `revision_id` 与结构化 `SemanticDiff`；
     - **失败**：原子回滚，工作区 `head` 纹丝不动，返回错误码 `-32030 VerificationFailed` 与完整 `VerifyReport`。
2. **显式多步事务模式（`tx.control { action: "begin" }`）**：
   - 适合跨类/跨组件协同改造（如先加新 Trait、再改调用方、再画新 UI 并调 `visual.render` 预览暂存态，全部满意后一次性 `tx.control { action: "commit" }`）；
   - 显式事务下允许中间步骤存在临时未闭环引用（延迟至 `verify` / `commit` 阶段统一全图校验）。

---

## 2. 双协议传输层与单二进制入口

单个原生可执行文件 `afdec`（无 JVM、无外部运行时依赖）内置三种运行模式：

| 启动命令 | 传输协议与帧格式 | 目标调用方 |
| :--- | :--- | :--- |
| `afdec mcp` | MCP over `stdio`（每行一条 JSON-RPC 2.0） | Antigravity、Claude Code、Cursor 等本地 Coding Agent |
| `afdec mcp --http 127.0.0.1:8765` | MCP Streamable HTTP（POST JSON-RPC + SSE 进度流） | 远程/多客户端通用 Agent |
| `afdec daemon --stdio` / `--socket <path>` / `--pipe <name>` / `--tcp 127.0.0.1:<port>` | 本地高速 JSON-RPC 2.0（默认 NDJSON 单行 UTF-8，可选 `--framing lsp` 开启 `Content-Length` 帧头） | 自研客户端桌面工作台（如 JVM 21 客户端驻留子进程毫秒级调用） |
| `afdec inspect / verify / impact / render / visual-diff / recipe / compile-patch ...` | 本地一次性 CLI 子命令（直调 `afdec-engine`） | 脚本自动化、CI 回归测试、跨版本语义补丁重放与本地排错 |

### 2.1 MCP 与 JSON-RPC 2.0 命名映射与多模态支持

- **方法名映射**：JSON-RPC 2.0 采用命名空间点分法（如 `scene.get_symbol`）；导出为 MCP Tool 时自动映射为下划线形式（如 `scene_get_symbol`），输入/输出 JSON Schema 由 `afdec-proto` 通过 `schemars` 单一数据源自动生成，**严格保证双协议语义 100% 一致**。
- **MCP Resources 只读投影**：同步开放 `resources/read` 支持直接读取任意 `AfdecUri`（`swf://...`）与渲染产物。
- **图像直传**：`visual.render` 在 MCP 模式下自动将 PNG 以标准 MCP `{ "type": "image", "mimeType": "image/png", "data": "<base64>" }` 与结构化坐标 JSON 合并返回；在本地 JSON-RPC 模式下支持返回 Base64 或直接写入调用方指定的临时文件路径（零 Base64 编码开销）。
- **取消与进度通知**：支持 JSON-RPC `$/cancelRequest` 协作式取消长耗时任务（如数百文件目录索引或全量验证）以及 `afdec/progress` 流式进度事件。

---

## 3. Token 预算控制与通用约定

所有读接口统一支持以下控制参数，彻底杜绝类似传统 `ffdec-mcp` 动辄倾泻数万 Token 撑爆上下文的问题：
- `detail_level`: `"summary"` | `"standard"`（默认） | `"full"`
- `cursor`: 不透明分页游标字符串；`limit`: 单页条数上限（默认 50，最大 200）
- `workspace_id`: 多工作区并发时显式指定；若守护进程仅打开 1 个工作区时可省略，默认路由至当前唯一工作区。

---

## 4. 28 个正交高密度工具 / RPC 方法完整契约表

### 4.1 工作区与事务域（8 个）

| # | RPC 方法 / MCP 工具名 | 核心入参 Schema 摘要 | 核心出参 Schema 摘要 |
| :---: | :--- | :--- | :--- |
| 1 | `workspace.open` / `workspace_open` | `{ path: String, mode?: "single_file" \| "directory", max_depth?: u8, warmup_index?: bool, alias?: String }` | `{ workspace_id, revision_id, movies: [{ alias, path, swf_version, vm, frame_count, size_bytes }], warnings }` |
| 2 | `workspace.create` / `workspace_create` | `{ alias?: String, vm: "avm1" \| "avm2", swf_version?: u8, width_px: f32, height_px: f32, fps: f32, bg_color?: RgbaHex, document_class?: String }` | `{ workspace_id, revision_id, movie_alias }` |
| 3 | `workspace.status` / `workspace_status` | `{ workspace_id?, tx_id? }` | `{ workspace_id, head_revision, active_tx?, active_transactions, pinned_revisions, retention_policy, revision_history, memory_bytes, memory_breakdown, render_memory, process_rss_bytes }` |
| 4 | `workspace.save` / `workspace_save` | `{ workspace_id?, target_revision?, movie?: String, out_path: String, compression?: "preserve" \| "fws" \| "cws" \| "zws", compact_pools?: bool, preserve_trailing_bytes?: bool, verify_before_save?: bool }` | `{ revision_id, out_path, bytes_written, dirty_tags_reencoded, untouched_tags_verbatim, sha256, saved_files }` |
| 5 | `workspace.close` / `workspace_close` | `{ workspace_id?, purge_render_caches?: bool }` | `{ closed_workspace_id, remaining_workspaces, render_cache_bytes_after, process_rss_bytes }` |
| 6 | `tx.control` / `tx_control` | `{ workspace_id?, tx_id?, action: "begin" \| "verify" \| "diff" \| "commit" \| "rollback" \| "checkout" \| "pin" \| "unpin" \| "prune" \| "set_retention", summary?: String, target_revision?: u64, spawn_independent_tx?: bool, verify_reparse?: bool, max_unpinned_revisions?: usize, max_workspace_memory_bytes?: usize, purge_render_caches?: bool }` | `{ tx_id?, status, revision_id, verify_report?, diff?: SemanticDiff, roundtrip_ok?, prune_result? }` |
| 7 | `tx.apply_batch` / `tx_apply_batch` | `{ workspace_id?, tx_id?, summary?: String, ops: Vec<BatchOp>, dry_run?: bool, verify_reparse?: bool, visual_diff_targets?: Vec<RenderTarget> }` | `{ tx_id?, applied_count, committed, dry_run, revision_id?, step_outputs, verify_report?, diff?, roundtrip_ok?, visual_diffs }` |
| 8 | `tx.recipe` / `tx_recipe` | `{ workspace_id?, tx_id?, action: "export" \| "relocate" \| "apply", from_revision?, to_revision?, recipe?: Value, recipe_path?: String, out_path?: String, parameters?: Map, min_confidence?: f64, dry_run?: bool, verify_reparse?: bool, visual_diff_targets?: Vec<RenderTarget> }` | `{ action, tx_id?, revision_id?, committed?, recipe?, relocation_plan?, execution_report?, verify_report?, roundtrip_ok?, diff?, visual_diffs }` |

### 4.2 全局检索、跨引用与影响切片域（5 个）

| # | RPC 方法 / MCP 工具名 | 核心入参 Schema 摘要 | 核心出参 Schema 摘要 |
| :---: | :--- | :--- | :--- |
| 9 | `graph.overview` / `graph_overview` | `{ workspace_id?, tx_id?, read_committed?, movie?: String, detail_level? }` | `{ vm, swf_version, stage_size_px, fps, document_class, symbol_counts_by_kind, top_packages_or_clusters, multi_file_links, protection_signals }` |
| 10 | `graph.search` / `graph_search` | `{ workspace_id?, tx_id?, read_committed?, query: String, regex?: bool, scope?, movie?: String, cursor?, limit? }` | `{ matches: [{ uri, kind, snippet, line_or_offset, score }], total_matches, next_cursor? }` |
| 11 | `graph.xref` / `graph_xref` | `{ workspace_id?, tx_id?, read_committed?, uri: AfdecUri, direction, edge_kinds?, depth?: u8, limit? }` | `{ root: uri, edges: [{ from, to, kind, hop, location_hint }], truncated: bool }` |
| 12 | `graph.diff_revisions` / `graph_diff_revisions` | `{ workspace_id?, tx_id?, from_revision?: u64, to_revision?: u64, movie?, compare_external_swf?: String, detail_level? }` | `{ unchanged_count, added_count, removed_count, modified_count, added, removed, modified }` |
| 13 | `graph.impact` / `graph_impact` | `{ workspace_id?, tx_id?, revision_id?, seed_uri?: AfdecUri, keywords?: Vec<String>, numeric_clues?: Vec<i64>, movie?, max_hops?: u8, detail_level? }` | `{ resolved_seeds, code_hits (按常量/分配/条件/循环/持久化/调用角色归类), symbols, grid_layouts (含九宫格耦合), assets, cross_swf (含断裂风险提示) }` |

### 4.3 场景、预制体与时间轴域（4 个）

| # | RPC 方法 / MCP 工具名 | 核心入参 Schema 摘要 | 核心出参 Schema 摘要 |
| :---: | :--- | :--- | :--- |
| 14 | `scene.get_symbol` / `scene_get_symbol` | `{ workspace_id?, tx_id?, read_committed?, uri: SymbolUri, detail_level? }` | 完整 `SymbolCard`（几何、九宫格、导出/类绑定、子节点层级、文本属性、全部绑定脚本入口、出入站引用摘要） |
| 15 | `scene.get_timeline` / `scene_get_timeline` | `{ workspace_id?, tx_id?, read_committed?, uri: SymbolUri, frame_range?: [u16, u16], include_raw_keyframes?: bool }` | `{ frame_count, labels, tracks: Vec<TimelineTrack>, frame_scripts }` |
| 16 | `scene.mutate_symbol` / `scene_mutate_symbol` | `{ workspace_id?, tx_id?, movie?: String, action: "create" \| "update" \| "delete", uri?: SymbolUri, spec: SymbolMutationSpec }` | `{ uri, character_id, tx_id?, revision_id?, committed, diff }` |
| 17 | `asset.manage` / `asset_manage` | `{ workspace_id?, tx_id?, read_committed?, action: "list" \| "read" \| "replace" \| "add" \| "remove", movie?: String, uri?: AfdecUri, payload_base64_or_utf8?: String, inflate_zlib?: bool, mime_hint?: String }` | `{ assets?, content_utf8_or_base64?, byte_len?, uri?, character_id?, tx_id?, revision_id? }` |

### 4.4 双核代码读写与微创手术域（6 个）

| # | RPC 方法 / MCP 工具名 | 核心入参 Schema 摘要 | 核心出参 Schema 摘要 |
| :---: | :--- | :--- | :--- |
| 18 | `code.list_units` / `code_list_units` | `{ workspace_id?, tx_id?, read_committed?, movie?: String, vm?: "avm1" \| "avm2", package_prefix?: String, filter_obfuscated?: bool, cursor?, limit? }` | `{ units: [{ uri, vm, name, content_hash, line_estimate, has_raw_blocks, protection_flags }], next_cursor? }` |
| 19 | `code.read` / `code_read` | `{ workspace_id?, tx_id?, read_committed?, uri: CodeUri, view?: "dialect" \| "ir" \| "bytecode", line_range?: [u32, u32], include_xref_hints?: bool }` | `{ uri, vm, content_hash, view, source: String, raw_block_count, diagnostics }` |
| 20 | `code.write` / `code_write` | `{ workspace_id?, tx_id?, uri: CodeUri, source: String, expected_hash?: String, deobfuscate_cluster?: bool, mode?: "replace_unit" \| "replace_member" }` | `{ uri, new_hash, tx_id?, revision_id?, committed, verify_report, compiled_bytes_delta }` |
| 21 | `code.patch_structural` / `code_patch_structural` | `{ workspace_id?, tx_id?, uri: AfdecUri, op: StructuralPatchOp }` | `{ uri, tx_id?, revision_id?, committed, verify_report, diff }` |
| 22 | `code.verify` / `code_verify` | `{ workspace_id?, tx_id?, read_committed?, target?: String, verify_reparse?: bool }` | 完整 `VerifyReport { ok: bool, checked_units: u32, diagnostics: Vec<Diagnostic> }`（含可选 `emit→reparse` 语义等价校验） |
| 23 | `author.compile_patch_swf` / `author_compile_patch_swf` | `{ workspace_id?, tx_id?, read_committed?, target_movie?: String, vm: "avm1" \| "avm2", swf_version?: u8, entry_class?: String, sources: Vec<{ name, source }>, out_path?: String }` | `{ swf_base64?, out_path?, byte_len, compile_ms, compiled_classes, verify_report }` |

### 4.5 视觉 DSL、无头渲染与结构化视觉差异域（5 个）

| # | RPC 方法 / MCP 工具名 | 核心入参 Schema 摘要 | 核心出参 Schema 摘要 |
| :---: | :--- | :--- | :--- |
| 24 | `visual.read_vg` / `visual_read_vg` | `{ workspace_id?, tx_id?, read_committed?, uri: SymbolUri, format?: "afdec_vg" \| "svg" }` | `{ uri, format, spec_or_svg, bounds_px, scaling_grid_px? }` |
| 25 | `visual.write_vg` / `visual_write_vg` | `{ workspace_id?, tx_id?, movie?: String, target_uri?: SymbolUri, format?: "afdec_vg" \| "svg", spec_or_svg, planar_weld?: bool }` | `{ uri, character_id, bounds_px, quad_curve_count, tx_id?, revision_id?, committed }` |
| 26 | `visual.render` / `visual_render` | `RenderRequest`（含 `tx_id?`, `read_committed?`, `target`, `scale`, `region_px`, `padding_px`, `background`, `isolate_child_path`, `debug_overlay`, `out_path?`） | `{ width_px, height_px, world_bounds_px, child_boxes, png_base64_or_path, render_ms }`（MCP 附原生 `image/png` 块） |
| 27 | `visual.measure_bounds` / `visual_measure_bounds` | `{ workspace_id?, tx_id?, read_committed?, uri: SymbolUri, frame?: u16, override_text?: String }` | `{ bounds_px, text_lines?: u32, text_overflows_box?: bool, child_boxes }` |
| 28 | `visual.diff` / `visual_diff` | `{ workspace_id?, tx_id?, from_revision?, to_revision?, from_tx_id?, to_tx_id?, target?, before_target?, after_target?, scale?, emit_diff_png?, out_path?, detail_level? }` | `{ identical_pixels, changed_pixel_count, changed_ratio, has_structural_changes, added_components, removed_components, geometry_changes, appearance_changes, text_changes, occlusion_and_order_changes, diff_png_base64_or_path? }`（MCP 可附高亮 `image/png` 块） |

---

## 5. 标准错误码与因果诊断体系（`-32001` .. `-32099`）

遵循 JSON-RPC 2.0 服务端保留错误码区间，所有错误均在 `error.data` 中携带强类型结构化载荷供 AI 一次性自愈：

| 错误码 | 名称 | 触发场景 | `error.data` 必含字段 |
| :---: | :--- | :--- | :--- |
| `-32001` | `ContainerCorrupt` | SWF 魔数非法、Zlib/LZMA 解压失败、Tag 越界截断 | `{ path, byte_offset, detail }` |
| `-32002` | `WorkspaceNotFound` | 无效 `workspace_id` 或未打开任何工作区 | `{ workspace_id }` |
| `-32003` | `UriNotFound` | `SymbolUri` / `CodeUri` 不存在 | `{ uri, suggestions: Vec<String> }` |
| `-32004` | `OptimisticLockMismatch` | `code.write` 传入的 `expected_hash` 与当前快照不匹配 | `{ uri, expected_hash, actual_hash }` |
| `-32005` | `AmbiguousUri` | 导出名或相对路径匹配到多个组件/影片 | `{ query, candidates: Vec<AfdecUri> }` |
| `-32010` | `DialectSyntaxError` | `Afdec-AS3` / `Afdec-AS2` / `Afdec-VG` 词法或语法错误 | `{ uri, line, column, expected, found, snippet }` |
| `-32011` | `SymbolResolutionError` | 未定义类/成员、命名空间歧义、类型不兼容 | `{ uri, line, symbol, candidate_namespaces }` |
| `-32020` | `TxStateConflict` | 重复 `tx.control(begin)` 或无活跃事务时执行 `commit`/`rollback` | `{ current_state, requested_action }` |
| `-32030` | `VerificationFailed` | AVM2 `avmplus` 数据流校验、AVM1 偏移/池校验或 SWF 拓扑校验未通过 | `{ verify_report: VerifyReport }`（含冲突前驱栈快照与精确修复提示） |
| `-32031` | `TopologyInvariantViolation` | `CharacterId` 环依赖、先用后定义或破坏跨 Tag 代码簇 | `{ cycle_or_conflict_ids, detail }` |
| `-32040` | `VisualGeometryError` | 非法 SVG 路径、退化变换矩阵或越界裁剪区 | `{ uri, primitive_index, detail }` |
| `-32050` | `RenderFailed` | 输出尺寸超限（默认单图上限 `4096x4096`）或缺失外部解码资源 | `{ target, reason }` |
| `-32099` | `Cancelled` | 客户端主动发送 `$/cancelRequest` 中止操作 | `{ request_id }` |

### 5.1 `VerifyReport` 与 `Diagnostic` 因果结构

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub checked_units: u32,
    pub duration_ms: u64,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diagnostic {
    pub severity: Severity, // Error | Warning | Info
    pub code: String,       // 例如 "AVM2_STACK_MISMATCH", "AVM2_CATCH_SCOPE_UNBALANCED", "AVM1_JUMP_OVERFLOW"
    pub uri: AfdecUri,
    pub message: String,
    pub source_span: Option<SourceSpan>,
    pub bytecode_offset: Option<u32>,
    /// 供 AI 直接理解根因的上下文载荷（例如冲突前驱块 A/B 的栈类型快照）
    pub causal_context: Option<serde_json::Value>,
    pub fix_hint: Option<String>,
}
```
