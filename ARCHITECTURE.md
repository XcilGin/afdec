# Afdec 终局架构与协议规范（Architecture Master Blueprint）

> **Afdec (AI-Native Flash Decompiler, Semantic Engine & Authoring Core)** 是一套以 **100% Rust** 从零构建的 AI 原生 Flash/SWF 引擎。
> 它不是传统反编译器（如 JPEXS FFDec）的命令行或 MCP 包装，而是将二进制交付态 `.swf`（乃至多 SWF 联合游戏目录）**双向无损投影为现代游戏引擎级声明式工程语义图**的内存驻留内核与全栈编译平台——同时覆盖 **AVM2 (AS3)** 与 **AVM1 (AS1/2 含强混淆对抗)** 双核、声明式矢量/UI/时间轴编辑、无头视觉闭环渲染，以及从零构建完整 SWF / 独立 Patch SWF 的能力。

---

## 1. 规范文档索引

本规范体系采用「总纲 + 五大分层技术规范」模块化组织，确保后续各阶段实现可直接以对应分册为唯一契约基准：

| 分册 | 路径 | 核心覆盖范围 |
| :--- | :--- | :--- |
| **总纲** | [`ARCHITECTURE.md`](./ARCHITECTURE.md) | 设计公理、12-Crate 依赖 DAG、端到端数据流、第三方依赖白名单、M0–M6 实施路线图 |
| **Layer 0** | [`docs/spec/01-binary-container-and-dirty-patching.md`](./docs/spec/01-binary-container-and-dirty-patching.md) | Span-Preserving SWF 容器（`FWS`/`CWS`/`ZWS`）、强制长头保真、Opaque Tag 透传与最小差分回写 |
| **Layer 1** | [`docs/spec/02-semantic-scene-and-multi-swf-graph.md`](./docs/spec/02-semantic-scene-and-multi-swf-graph.md) | 统一 URI 寻址、DisplayList 轨道化状态机、`SymbolCard` 预制体、9 类强类型 `XrefGraph`、多 SWF 联合工作区 |
| **Layer 2** | [`docs/spec/03-dual-vm-ir-dialect-and-verifier.md`](./docs/spec/03-dual-vm-ir-dialect-and-verifier.md) | AVM2 Append-Only 常量池与手术回写、AVM1 跨 Tag 字节簇与混淆对抗、`Afdec-AS3`/`Afdec-AS2` 双射方言、`avmplus` 对齐静态校验器、结构化微创原语与从零/Patch SWF 编译器 |
| **Layer 3** | [`docs/spec/04-declarative-visual-dsl-and-renderer.md`](./docs/spec/04-declarative-visual-dsl-and-renderer.md) | `DefineShape` 平面半边拓扑双向转换、`Afdec-VG` 声明式矢量/UI DSL、三次至二次贝塞尔亚 Twip 细分、无头 `tiny-skia` 渲染与多模态 `debug_overlay` |
| **Layer 4** | [`docs/spec/05-daemon-transactions-and-protocol.md`](./docs/spec/05-daemon-transactions-and-protocol.md) | MVCC 多客户端 CoW 快照事务状态机、MCP（`stdio`/Streamable HTTP）与本地高速 JSON-RPC 2.0 双协议传输层、28 个正交工具完整 Schema 与错误码表 |

---

## 2. 五大不可妥协的设计公理（Design Axioms）

以下五条公理贯穿所有 12 个 Crate 的接口与实现边界，任何阶段均不得违背：

1. **Zero-Ripple Byte Preservation（零涟漪字节保真）**
   - 未在当前事务中标记为脏（Dirty）的任何二进制区域——包括 SWF Header 原始 `RECT` 位宽编码、Tag 头部编码形式（2 字节短头 `Short` vs 对 `< 63` 字节载荷强制使用的 6 字节长头 `ForcedLong`）、Opaque Tag 原始载荷、未修改的 AVM2 `MethodBody` 字节码、未修改的 AVM1 时间轴字节簇——在写回 `.swf` 时必须 **100% 原字节直出**。
   - **设计收益**：对 20 MB 混淆商业游戏仅修改 1 个函数或 1 个 UI 面板时，其余 99.9% 的二进制布局与跨 Tag 相对偏移保持零漂移，彻底杜绝全量重序列化引发的连带破坏。

2. **Unified Authoring Projection（工程态语义升维）**
   - AI 面对的核心操作对象不是离散的 SWF Tag 编号流，而是对标 Godot `.tscn` / Unity Prefab 的**统一声明式工程图**：以 `SymbolCard`（预制体）为聚合中心，将子节点层级、实例名、聚合后的 `TimelineTrack` 关键帧轨道、九宫格、动态文本 `variable_name`、绑定类/帧脚本/事件处理器以及全局强类型跨引用（`XrefGraph`）融为一体。

3. **Bijective & Fault-Tolerant Code Representation（双射且局部容错的代码表示）**
   - 彻底抛弃传统反编译器“启发式有损还原纯 `.as` → 全量文本重编译”的脆弱路径。
   - `Afdec-AS3` 与 `Afdec-AS2` 在干净代码上输出零噪音的标准 ActionScript，在命名空间碰撞、关键字标识符、寄存器绑定或混淆不可规约基本块上精确附着消歧锚点或隔离为带栈/寄存器输入输出契约的 `raw_bytecode` / `raw_actions` 内联块。**任何合法或受保护的 SWF 字节码都存在 100% 可逆的局部可编辑表示**，且单个基本块混淆绝不阻断同文件正常代码的高层编辑。

4. **Static Verification Before Commit（提交前静态校验铁律）**
   - 所有修改均运行在基于 Copy-on-Write 的不可变快照事务之上。任何事务在提交（`commit`）或导出 `.swf` 之前，必须通过统一静态校验流水线：
     - AVM2 `avmplus` 对齐抽象解释数据流校验（操作数栈高、作用域栈平衡、异常处理器入口栈重置、局部变量类型与初始化、`max_stack`/`max_scope_depth` 自动推导）；
     - AVM1 边界与控制流校验（16 位有符号跳转边界与跳板合法性、常量池索引与溢出策略、版本规则一致性）；
     - SWF 结构拓扑校验（`CharacterId` 先定义后引用拓扑序、Depth 冲突、帧计数与 `ShowFrame` 对齐）。
   - 校验失败时原子回滚并返回带源码跨度、字节码偏移、冲突路径栈快照与修复建议的结构化 `VerifyReport`。

5. **Synchronous Deterministic Core, Thin Async Shell（同步确定性内核 + 薄异步外壳）**
   - 从 `afdec-core` 到 `afdec-engine` 的全部 9 个内核 Crate 严格保持**纯同步、无全局可变静态状态、全类型 `Send + Sync`**，彻底消除 FFDec `Configuration.*` 全局单例引发的线程不安全与不可复现行为。
   - 仅 `afdec-daemon` 层引入 `tokio` 运行时负责 `stdio`/Socket/Pipe/HTTP 传输调度，CPU 密集型编译与渲染任务通过 `rayon` 或阻塞线程池隔离执行。

---

## 3. 12-Crate 严格有向无环架构拓扑（DAG）

Workspace 采用 `crates/*` 与 `bins/afdec` 两级目录结构，严格遵循单向分层依赖，严禁任何跨层回环：

```mermaid
flowchart TD
    CORE["afdec-core (IDs, ByteSpan, Geometry, Diagnostics)"]

    SWF["afdec-swf (Layer 0: Span-Preserving SWF Codec)"]
    AVM1["afdec-avm1 (Layer 2: AVM1 Codec, Cluster CFG, Afdec-AS2, Verifier)"]
    AVM2["afdec-avm2 (Layer 2: DoABC CoW Pool, CFG/SSA, Afdec-AS3, avmplus Verifier)"]
    VG["afdec-vg (Layer 3: Half-Edge Shape Codec, Afdec-VG DSL, SVG Bridge)"]

    GRAPH["afdec-graph (Layer 1: Unified Semantic Scene, TimelineTrack, XrefGraph, Multi-SWF)"]
    RENDER["afdec-render (Layer 3: tiny-skia Headless Rasterizer, debug_overlay)"]
    AUTHOR["afdec-author (Layer 2/3: From-Scratch MovieBuilder & Patch SWF Compiler)"]

    ENGINE["afdec-engine (Layer 4: MVCC CoW Snapshot DAG, Retention & Memory Budget, VerifyPipeline)"]
    PROTO["afdec-proto (Layer 4: JSON-RPC/MCP Schemas, URI Grammar, 28 Tools Contract)"]
    DAEMON["afdec-daemon (Layer 4: MCP stdio/HTTP & Local JSON-RPC Socket/Pipe Server)"]
    BIN["bins/afdec (Single Binary CLI: mcp | daemon | inspect | verify | impact | render | visual-diff | recipe | compile-patch)"]

    SWF --> CORE
    AVM1 --> CORE
    AVM1 --> SWF
    AVM2 --> CORE
    AVM2 --> SWF
    VG --> CORE
    VG --> SWF

    GRAPH --> CORE
    GRAPH --> SWF
    GRAPH --> AVM1
    GRAPH --> AVM2
    GRAPH --> VG

    RENDER --> CORE
    RENDER --> SWF
    RENDER --> VG
    RENDER --> GRAPH

    AUTHOR --> CORE
    AUTHOR --> SWF
    AUTHOR --> AVM1
    AUTHOR --> AVM2
    AUTHOR --> VG
    AUTHOR --> GRAPH

    ENGINE --> CORE
    ENGINE --> SWF
    ENGINE --> AVM1
    ENGINE --> AVM2
    ENGINE --> VG
    ENGINE --> GRAPH
    ENGINE --> RENDER
    ENGINE --> AUTHOR

    PROTO --> CORE
    DAEMON --> PROTO
    DAEMON --> ENGINE
    BIN --> DAEMON
    BIN --> ENGINE
    BIN --> PROTO
```

### 3.1 Crate 职责与边界总表

| 层级 | Crate 路径 | 核心职责与对外边界 | 严格禁止事项 |
| :--- | :--- | :--- | :--- |
| 基础 | `crates/afdec-core` | 强类型 ID（`WorkspaceId`, `MovieId`, `RevisionId`, `TxId`, `ClientScopeId`, `CharacterId`, `AbcId`, `MethodId`, `SymbolUri`, `CodeUri`）、`ByteSpan`、几何/颜色原语（`Twips`, `Rect`, `Matrix2D`, `ColorTransform`, `Rgba`）、结构化 `Diagnostic` 与错误码 | 零 I/O、零异步、零 SWF 格式细节 |
| Layer 0 | `crates/afdec-swf` | `FWS`/`CWS`/`ZWS` 编解码、MSB/LSB BitStream、`RawSwfBuffer`、`TagSlot`（保留短/长头与原始 Span）、Tier-1 强类型 Tag、Tier-2 Opaque Tag 及 `CharacterId` 依赖提取、最小差分回写器 | 不包含字节码语义反编译或图索引 |
| Layer 2 | `crates/afdec-avm1` | AVM1 Action 编解码、跨 Tag `TimelineCodeCluster` 连续虚拟字节空间、抽象常量栈折叠、CFG/AST 还原、`Afdec-AS2` 消歧方言解析/编译、超距跳转跳板与常量池溢出降级、AVM1 静态校验 | 不直接操作多 SWF 图或磁盘 I/O |
| Layer 2 | `crates/afdec-avm2` | `DoABC`/`DoABC2` 解析、Append-Only CoW 常量池、Trait/Class/Script/MethodBody 建模、单方法体手术回写、CFG/SSA/AST 还原、`Afdec-AS3` 消歧方言解析/增量编译、`avmplus` 对齐静态数据流校验器 | 不耦合具体传输协议或渲染逻辑 |
| Layer 3 | `crates/afdec-vg` | `DefineShape1..4` 平面半边网格 ↔ 闭合路径双向转换、三次至二次贝塞尔亚 Twip 细分、`Afdec-VG` 矢量/九宫格/滤镜/EditText/SimpleButton DSL、SVG 双向桥接 | 不执行像素级光栅化 |
| Layer 1 | `crates/afdec-graph` | `WorkspaceGraph`、`MovieSnapshot`、`SymbolNode`/`SymbolCard`、DisplayList `TimelineTrack` 聚合与降级编译、细粒度增量 `XrefGraph`、跨代码/场景/多 SWF 影响分析与意图切片（`impact`）、正规化语义指纹与导出重解析一致性对照器（`canonical`） | 不负责外部会话生命周期或网络传输 |
| Layer 3 | `crates/afdec-render` | 基于 `tiny-skia` 的确定性无头 CPU 渲染器：按需字体表索引与 LRU 缓存预算、单 Symbol/Button 状态/嵌套 Sprite 帧渲染、`ColorTransform`、`clip_depth` 遮罩、核心滤镜、AI 多模态 `debug_overlay` 与组件级结构化视觉差异引擎（`diff`） | 不依赖 GPU/窗口系统（100% 无头可复现） |
| Layer 2/3 | `crates/afdec-author` | `MovieBuilder`（从零构建空白 AVM1/AVM2 SWF）、`PatchCompiler`（链接宿主 `WorkspaceGraph` 外部符号表毫秒级编译 `Patch SWF`）与抗游戏版本漂移的可重放语义编辑脚本（`SemanticPatchRecipe`） | 不绕过静态校验器直接发射未验字节码 |
| Layer 4 | `crates/afdec-engine` | 多工作区生命周期管理（含显式 `close` 与版本固定/保留预算裁剪）、MVCC 多客户端 `TxId` 快照隔离与显式协同、按共享缓冲区指针去重的分项内存与进程 RSS 统计、统一 `VerifyPipeline`、`SemanticDiff` 与同目录原子暂存导出 | 不感知 MCP 或 JSON-RPC 帧格式 |
| Layer 4 | `crates/afdec-proto` | 传输无关的 28 工具请求/响应/错误码 Schema（`serde` + `schemars`）、URI 语法解析器、Token 预算投影参数（`detail_level`, 游标分页）、批量微创 Patch 与语义配方操作模型 | 不依赖 `tokio` 或具体传输实现 |
| Layer 4 | `crates/afdec-daemon` | MCP Server（`stdio` + Streamable HTTP 会话级进度/取消路由）与本地高速 JSON-RPC 2.0 Server（`stdio` / Unix Domain Socket / Windows Named Pipe / TCP，支持 NDJSON 与 `Content-Length` 双帧协议） | 不在传输层编写业务逻辑或绕过 `afdec-engine` |
| 入口 | `bins/afdec` | 单二进制 CLI：`afdec mcp`、`afdec daemon`、`afdec inspect`、`afdec verify`、`afdec impact`、`afdec render`、`afdec visual-diff`、`afdec recipe`、`afdec compile-patch` | 仅做参数解析、日志初始化与调用 `afdec-daemon`/`afdec-engine` |

---

## 4. 端到端数据流与读写闭环

```mermaid
flowchart LR
    INPUT["输入: 单/多 .swf 文件 或 空白工程"] --> L0["Layer 0: afdec-swf (RawSwfBuffer + TagSlot)"]
    L0 --> L1["Layer 1: afdec-graph (SymbolCard + TimelineTrack + XrefIndex)"]
    L0 --> L2["Layer 2: afdec-avm1 / afdec-avm2 (双射方言 + 结构化 IR)"]
    L0 --> L3V["Layer 3: afdec-vg (Afdec-VG 声明式矢量/UI DSL)"]

    L1 --> ENGINE["Layer 4: afdec-engine (CoW Snapshot DAG + Transaction)"]
    L2 --> ENGINE
    L3V --> ENGINE

    ENGINE --> RENDER["afdec-render (PNG + debug_overlay)"]
    ENGINE --> VERIFY["VerifyPipeline (AVM2 + AVM1 + SWF 拓扑校验)"]

    AGENT["AI Agent (MCP) / 宿主工作台 (Local JSON-RPC)"] <--> DAEMON["afdec-daemon (28 正交语义工具)"]
    DAEMON <--> ENGINE

    VERIFY -- "通过: Commit 新 RevisionId" --> EMIT["最小差分回写器 / Patch SWF 编译器"]
    VERIFY -- "失败: 原子回滚 + 因果 VerifyReport" --> DAEMON
    EMIT --> OUT["输出: 保真 .mod.swf / 全新 .swf / 独立 Patch SWF"]
```

---

## 5. 第三方依赖严格白名单

为确保架构主权与二进制级保真度，**严禁引入 `ruffle` 的 `swf` crate、任何外部 ActionScript 编译器或 JVM 桥接**。全项目仅允许以下经过严格筛选的纯基础设施 Crate：

| 领域 | 允许引入的 Crate | 仅限作用域 | 选型理由 |
| :--- | :--- | :--- | :--- |
| 压缩/解压 | `flate2` | `afdec-swf` | Zlib (`CWS`)、`DefineBitsLossless` 与压缩二进制资源编解码 |
| LZMA | `lzma-rs`（或 `xz2` raw LZMA1 接口） | `afdec-swf` | `ZWS`（SWF 13+）raw LZMA1 流编解码（配合自研 Adobe ZWS 头部拼接逻辑） |
| 2D 光栅化 | `tiny-skia` | `afdec-render` | 纯 Rust、零系统依赖、确定性无头 CPU 矢量光栅化与混合/遮罩管线 |
| 字体解析 | `ttf-parser`、`ab_glyph` | `afdec-render` | 宿主机系统 CJK/拉丁字体回退与字形轮廓/度量计算 |
| 图像编解码 | `png`、`jpeg-decoder` | `afdec-render`, `afdec-swf` | 无头渲染 PNG 输出与 `DefineBits`/`DefineBitsJPEG2/3/4` 位图解码 |
| 序列化与 Schema | `serde`、`serde_json`、`schemars` | `afdec-core`, `afdec-proto`, `afdec-vg`, `afdec-daemon` | 零样板 JSON-RPC/MCP 序列化与自动导出 MCP Tool JSON Schema |
| 哈希与容器 | `blake3`、`rustc-hash`、`smallvec` | 内核各 Crate | 极速脚本/组件内容指纹（跨版本增量复用）、零堆分配小数组、高速内部哈希表 |
| 错误建模 | `thiserror` | 内核各 Crate | 强类型错误枚举与零开销透传 |
| 并行计算 | `rayon` | `afdec-graph`, `afdec-engine` | 大型 SWF 多核并行预热索引与批量方法校验 |
| 异步传输 | `tokio`（仅 `rt-multi-thread`, `io-std`, `net`, `sync`, `macros`）、`hyper`（Streamable HTTP MCP） | **仅限 `afdec-daemon`** | MCP Streamable HTTP 与本地 Socket/Pipe 异步连接管理 |

---

## 6. 分阶段实施路线图与验收标准（M0–M6）

> **环境前置说明**：经核查当前开发宿主机尚未安装 `rustup` / `rustc` 工具链；**安装最新 stable Rust 工具链将作为本规范获批后 M0 阶段的第 0 步执行**，本规范审阅阶段不改动系统环境。

| 里程碑 | 目标范围 | 涉及 Crate | 强制验收不变量（Zero-Regression Gate） |
| :--- | :--- | :--- | :--- |
| **M0：骨架与无损二进制底盘** | 安装 Rust stable 工具链、初始化 12-Crate Workspace；落地 `afdec-core` 与 `afdec-swf` 完整 `FWS`/`CWS`/`ZWS` + `TagSlot` 读写 | `afdec-core`, `afdec-swf` | 任意真实 AS2/AS3/混淆 SWF 执行 `parse -> emit`（零脏标记）达到 **100% 字节级一致**（解压载荷 SHA-256/BLAKE3 逐字节相等）；ZWS/CWS/FWS 互转及强制长头保真单元测试全绿 |
| **M1：AVM2 内核与 `avmplus` 静态校验** | `DoABC` 解析、Append-Only CoW 常量池、单方法体手术回写、CFG/SSA 还原、`Afdec-AS3` 双射方言、增量编译器与完整 `avmplus` 静态数据流校验器 | `afdec-avm2` | 大型商业 AS3 SWF 零修改往返字节保真；对碰撞私有命名空间/混淆标识符/`try-catch` 作用域恢复用例编译并通过 Flash Player 32 Debug 零 `VerifyError` 运行 |
| **M2：AVM1 内核与强混淆对抗** | AVM1 Action 编解码、跨 Tag `TimelineCodeCluster`（含 Tag 253 跨跳）、常量栈死分支消除、`Afdec-AS2` 双射方言、16 位跳转跳板与常量池溢出降级、AVM1 静态校验 | `afdec-avm1` | 含 Tag 253 跨区跳转与假常量分支的受保护 AVM1 SWF 正确构建 CFG、局部编辑不破坏未触碰字节簇；超过 32KB 跳转及 >255 常量池测试全部通过 |
| **M3：统一语义图与多 SWF 联合工作区** | `WorkspaceGraph`、`TimelineTrack` 聚合与回写、`SymbolCard` 预制体、9 类 `XrefGraph`、多 SWF `ImportAssets`/Loader 边与跨文件 `ApplicationDomain` 解析 | `afdec-graph` | 单次 `get_symbol` 聚合输出完整组件层级、轨道与绑定逻辑；多 SWF 目录挂载自动解析跨文件引用与内容指纹差分 |
| **M4：矢量 DSL、无头渲染与从零/Patch 编译** | `DefineShape1..4` 半边网格 ↔ `Afdec-VG` 双向转换、三次至二次贝塞尔细分、`tiny-skia` 渲染与 `debug_overlay`、`MovieBuilder` 与 `PatchCompiler` | `afdec-vg`, `afdec-render`, `afdec-author` | 复杂双侧填充矢量与带滤镜/九宫格 UI 往返无拓扑破损；`render` 毫秒级输出带标注 PNG；独立 `compile_patch_swf` 针对宿主类型表静态校验并在 <5ms 完成编译 |
| **M5：CoW 事务引擎与双协议守护进程** | `afdec-engine` 不可变快照 DAG 与 `VerifyPipeline`、`afdec-proto` 28 工具 Schema、`afdec-daemon` MCP + Local JSON-RPC 与 `bins/afdec` 单二进制集成 | `afdec-engine`, `afdec-proto`, `afdec-daemon`, `bins/afdec` | MCP `stdio`/HTTP 与本地 NDJSON/Socket 双端协议冒烟测试全通；MVCC `TxId` 隔离与原子回滚、`RevisionId` 历史自由 `checkout` |
| **M6：真实样本极限压测与性能定型** | 跨平台（macOS/Windows/Linux）单二进制构建、真实多 SWF 商业游戏端到端魔改回归集、Token 密度与延迟基准达标 | 全 Workspace | 20 MB SWF 冷启动索引 <200ms、单方法增量编译+校验 <10ms、单组件无头渲染 <30ms、按需字体空载 RSS <5 MiB、零内存泄漏与零未检出 VM 崩溃 |
| **M7：语义一致性、意图影响切片与可重放补丁终局** | MVCC 多客户端 `TxId` 归属隔离、版本保留裁剪与指针去重内存/RSS 计量、`emit→reparse` 正规化语义对照器、细粒度增量依赖图、跨代码/场景/多 SWF 影响分析、组件级结构化视觉差异、抗版本漂移的 `SemanticPatchRecipe` | 全 Workspace | 多会话零脏读泄漏与显式 `tx_id` 协同；`verify_reparse` 导出重解析 100% 语义等价；游戏更新 `CharacterId`/常量池/字节码偏移漂移后语义补丁精准重定位并通过 `avmplus` 静态校验 |
