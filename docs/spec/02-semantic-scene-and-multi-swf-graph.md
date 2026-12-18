# Layer 1：统一场景—时间轴—跨引用语义图与多 SWF 联合工作区规范

> 对应 Crate：`crates/afdec-graph`。
> 核心目标：将 Layer 0 扁平化的 SWF Tag 流升维为**现代游戏引擎级的声明式场景与跨引用语义图（Virtual Prefab & Scene Graph）**，使 AI 通过单次高密度查询即可洞察组件层级、时间轴轨道、绑定代码、动态文本变量以及多 SWF 联合加载关系。

---

## 1. 统一资源寻址协议（Afdec URI Grammar）

工作区内所有可检索、可引用、可修改的实体均通过确定性、人类与 LLM 皆可读的统一 URI 定位：

```text
AfdecUri := "swf://" MovieAlias "/" EntityPath

MovieAlias := [A-Za-z0-9._-]+      // 例如 "main", "ui_shop", "skill_10"（单文件默认 "main"）

EntityPath :=
    | "stage"                                       // 影片根时间轴（CharacterId = 0）
    | "symbol/" (CharId | ExportOrClassName)        // 组件预制体，例如 symbol/142 或 symbol/ui.ShopPanel
    | "as3/" QualifiedClassName ("#" MemberAnchor)? // AVM2 类或成员，例如 as3/game.Hero#takeDamage 或 as3/game.Hero#ns12::a
    | "as2/" As2TargetPath                          // AVM1 脚本入口，例如：
                                                    //   as2/root.frame[1].action[0]
                                                    //   as2/symbol[142].init
                                                    //   as2/symbol[142].frame[3].action[0]
                                                    //   as2/symbol[142].depth[4].on[press]
                                                    //   as2/button[87].cond[0]
    | "binary/" CharId                              // DefineBinaryData 内嵌资源
    | "asset/" ("bitmap"|"sound"|"font") "/" CharId // 多媒体资产节点
```

- **解析确定性规则**：当 `ExportOrClassName` 与多个 `CharacterId` 冲突（仅少数混淆/损坏 SWF 会出现）时，`afdec-graph` 优先按精确 `CharId` 匹配；若按名称查询发现歧义，返回 `-32005 AmbiguousUri` 并列出所有候选精确 URI。

---

## 2. DisplayList 时间轴状态机提升（Lifting）与降级编译（Lowering）

原始 SWF 的时间轴是由跨帧散布的 `PlaceObject` / `PlaceObject2` / `PlaceObject3` / `RemoveObject` / `RemoveObject2` / `FrameLabel` / `ShowFrame` 构成的命令式流。如果直接暴露给 AI，一个 60 帧的缓动按钮会变成 60 条充满噪声的原始 Tag。

### 2.1 状态机提升算法（Tag Stream → `TimelineTrack`）

`TimelineLifter` 对任意时间轴（主舞台 `CharacterId(0)` 或任意 `DefineSprite`）按帧号 `frame = 1..=frame_count` 执行单遍确定性模拟，维护活跃深度表 `active: FxHashMap<u16, ActiveTrackBuilder>`：

1. **事件分类**：
   - **Place（新建实例）**：`PlaceObject` 或 `PlaceObject2/3` 中 `has_character == true && is_move == false`。
     - 若该 `depth` 上存在残留未移除的活跃轨道（非规范 SWF 常见），先在 `frame - 1` 关闭旧轨道，再于 `frame` 创建新 `TimelineTrack`。
   - **Move（属性变更）**：`PlaceObject2/3` 中 `has_character == false && is_move == true`。
     - 向当前 `depth` 活跃轨道追加一条 `KeyframeDelta`（仅记录本帧变更的 `matrix` / `color_transform` / `ratio` / `filters` / `blend_mode` / `visible` / `name`）。
   - **Replace（同深度替换角色）**：`PlaceObject2/3` 中 `has_character == true && is_move == true`。
     - 保留现有显示属性继承（Flash Player 规范语义：未在新 Tag 中指定的矩阵/颜色变换沿用旧实例），关闭前一段 `CharacterId` 寿命或将其记为同轨道 `character_swap` 关键帧（默认按 `CharacterId` 变化切分为带 `replaced_from_track_id` 链接的新轨道，确保每个轨道对应单一确定的子组件类型）。
   - **Remove（移除实例）**：`RemoveObject` / `RemoveObject2(depth)`。
     - 将当前 `depth` 活跃轨道的 `end_frame` 闭合为 `frame - 1` 并迁入完成列表。
   - **`ShowFrame` 结算**：递增当前帧号；影片末尾尚未显式 `Remove` 的活跃轨道闭合为 `end_frame = frame_count`。

2. **补间语义压缩（Motion Segment Compaction）**：
   - 对每条轨道上连续的关键帧序列，识别**线性/二次近似仿射补间段**（如 `frames 1..=24: x 0 -> 240, alpha 0.0 -> 1.0`，最大逐帧残差 `<= 1.0 twip` / `0.01 alpha`）：
     - 在面向 AI 的 `summary` / `standard` 投影视图中折叠为紧凑的 `TweenSegment`（将 24 条矩阵记录压缩为 1 行可读描述，节省 >85% Token）；
     - 内部仍保留完整逐帧采样或原始 `TagSlotId` 映射，确保无损往返。

### 2.2 核心 Rust 数据结构

```rust
#[derive(Debug, Clone)]
pub struct TimelineModel {
    pub owner: CharacterId, // 0 表示主舞台
    pub frame_count: u16,
    pub labels: Vec<FrameLabelEntry>,
    pub tracks: Vec<TimelineTrack>,
    pub frame_scripts: Vec<FrameScriptBinding>,
    /// 若该时间轴未发生结构修改，直接保留原始 TagSlot 流零差分写出
    pub dirty: bool,
}

#[derive(Debug, Clone)]
pub struct FrameLabelEntry {
    pub frame: u16,
    pub name: String,
    pub is_anchor: bool,
}

#[derive(Debug, Clone)]
pub struct TimelineTrack {
    pub track_id: TrackId,
    pub depth: u16,
    pub character_id: CharacterId,
    pub instance_name: Option<String>,
    pub start_frame: u16,
    pub end_frame: u16,
    /// 若 Some(d)，表示该实例为裁剪遮罩层，遮罩覆盖 depth+1..=d
    pub clip_depth: Option<u16>,
    pub clip_actions: Vec<CodeUri>, // AVM1 PlaceObject2/3 ClipEvent 挂载脚本
    pub keyframes: Vec<TrackKeyframe>,
    pub motion_segments: Vec<MotionSegment>,
}

#[derive(Debug, Clone)]
pub struct TrackKeyframe {
    pub frame: u16,
    pub matrix: Option<Matrix2D>,
    pub color_transform: Option<ColorTransform>,
    pub ratio: Option<u16>,
    pub filters: Option<Vec<FilterSpec>>,
    pub blend_mode: Option<BlendMode>,
    pub cache_as_bitmap: Option<bool>,
    pub visible: Option<bool>,
}
```

### 2.3 降级编译（`TimelineModel` → 最小 `PlaceObject2/3` 流）

仅当 `timeline.dirty == true` 时触发降级器 `TimelineLowerer`：
1. 按帧号 `1..=frame_count` 逐帧扫描 `tracks` 的生命周期边界：
   - 轨道 `end_frame + 1 == f` 且该 `depth` 在帧 `f` 无新轨道替换 → 发射 `RemoveObject2 { depth }`；
   - 轨道 `start_frame == f` → 发射 `PlaceObject2`（若使用了 `filters` / `blend_mode` / `cache_as_bitmap` / `visible` / `background_color` / `class_name` 则自动升级为 `PlaceObject3`），`has_character = true`, `is_move = prev_occupied_at_depth`；
   - 轨道中间帧 `f` 存在 `TrackKeyframe` → 仅序列化相对前一有效帧发生变化的字段，发射 `PlaceObject2/3 { is_move: true, has_character: false, ... }`。
2. 同步插入对应帧的 `FrameLabel`、未修改的 `StartSound`/`SoundStreamBlock` 与关联的 `DoAction`（若存在跨 Tag `TimelineCodeCluster` 则保持簇连续性）。
3. 校验每帧内 `depth` 无重复占用、总 `ShowFrame` 数量等于 `frame_count`。

---

## 3. 统一组件预制体视图（`SymbolCard`）

`SymbolCard` 是 `Afdec` 对标 Godot `.tscn` 预制体的核心抽象，使 AI 单次调用 `scene.get_symbol` 即可获得组件全貌：

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolCard {
    pub uri: SymbolUri,
    pub movie_id: MovieId,
    pub character_id: CharacterId,
    pub kind: SymbolKind,
    /// 组件内容指纹（blake3），用于跨版本差异复用与缓存验证
    pub content_hash: String,
    pub bounds_twips: Option<Rect>,
    pub scaling_grid_twips: Option<Rect>,
    /// 符号绑定信息（AS3 类名、AS2 ExportAssets 导出名、跨文件 ImportAssets 来源）
    pub bindings: SymbolBindings,
    /// 若为 Sprite/Stage，列出其聚合后的子节点与轨道摘要；若为 Button，列出四态子项
    pub children: Vec<ChildInstanceSummary>,
    /// 若为 EditText/StaticText，直接附带文本内容、绑定 variable_name 与样式摘要
    pub text_info: Option<TextSymbolSummary>,
    /// 挂载在该组件上的全部代码入口（类、DoInitAction、帧脚本、按钮/ClipEvent 动作）
    pub attached_code: Vec<AttachedCodeRef>,
    /// 入站/出站跨引用摘要（谁实例化了它、谁访问了它的子节点或文本变量）
    pub xref_summary: XrefSummary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SymbolKind {
    Stage,
    Sprite,
    Button,
    Shape,
    MorphShape,
    EditText,
    StaticText,
    Bitmap,
    Sound,
    Font,
    BinaryData,
    Video,
    ImportedExternal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolBindings {
    pub as3_class: Option<String>,
    pub as2_export_names: Vec<String>,
    pub imported_from: Option<ExternalImportRef>,
}
```

---

## 4. 全局强类型跨引用图（`XrefGraph`）与增量指纹

传统 FFDec 的“全局文本搜索”在面对短变量名（如 `hp`、`x`、混淆名 `_a`）或动态文本 `variable_name` 时充满误报与漏报。`Afdec` 在 Layer 1 维护一张全工作区范围的**强类型有向跨引用索引**。

### 4.1 节点与 9 类有向语义边

```rust
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum XrefNodeId {
    Movie(MovieId),
    Symbol(MovieId, CharacterId),
    As3Class(MovieId, AbcId, ClassIdx),
    As3Method(MovieId, AbcId, MethodId),
    As3Slot(MovieId, AbcId, ClassIdx, String), // 属性/常量 Trait
    As2Unit(MovieId, As2UnitId),
    As2Identifier(String),                     // 动态原型/全局/实例路径符号
    TextVariable(MovieId, CharacterId, String),
    ExternalUrl(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum XrefEdgeKind {
    /// 父时间轴/Button 实例化子组件，或代码调用 new SymbolClass() / attachMovie("export")
    Instantiates,
    /// SymbolClass / ExportAssets / DoInitAction 将组件与类或初始化脚本绑定
    BindsClass,
    /// ExportAssets 导出链接名
    ExportsAs,
    /// ImportAssets / ImportAssets2 跨 SWF 导入符号
    ImportsFrom,
    /// 代码读取类属性、实例属性或全局符号
    ReadsProp,
    /// 代码写入类属性、实例属性或全局符号
    WritesProp,
    /// 代码调用类方法、全局函数或原型方法
    CallsMethod,
    /// DefineEditText.variable_name 与 AVM1 脚本同名变量读写建立的双向数据绑定
    BindsTextVar,
    /// loadMovie / loadMovieNum / MovieClipLoader.loadClip / Loader.load / URLLoader.load 引用的外部 SWF/XML/资源路径
    LoadsExternalSwf,
}
```

### 4.2 增量内容指纹（Content Fingerprinting）

每个代码单元（AS3 Class/Method、AS2 `As2Unit`）和每个 `SymbolNode` 均计算确定性的 `blake3` 规范化内容指纹：
- **单工作区热更新**：修改单个函数后，仅重算受影响节点的出边并局部更新 `XrefGraph` 邻接表，耗时 `< 1 ms`；
- **跨版本游戏对比（`graph.diff_revisions`）**：当用户打开同一游戏的 v1.0 与 v1.1 SWF 时，按组件与脚本的 `blake3` 指纹在毫秒级精准输出 `unchanged` / `modified` / `added` / `removed` 清单，直接支撑外部工作台的增量学习缓存复用。

---

## 5. 多 SWF 联合工作区（Multi-SWF Workspace）

真实商业 Flash 游戏常由 1 个入口 SWF 与数十至数百个子模块 SWF（如 `play.swf`, `ui/shop.swf`, `skill/10.swf`）组成。`Afdec` 从 Layer 1 原生支持多 SWF 联合建模：

```rust
#[derive(Debug, Clone)]
pub struct WorkspaceGraph {
    pub workspace_id: WorkspaceId,
    /// 按 MovieId 索引的各影片不可变快照
    pub movies: FxHashMap<MovieId, Arc<MovieSnapshot>>,
    /// 归一化相对路径（如 "skill/10.swf"）及唯一裸文件名别名到 MovieId 的映射
    pub path_aliases: FxHashMap<String, MovieId>,
    /// 跨所有已挂载 SWF 的全局 Xref 图
    pub xref: Arc<XrefGraph>,
    /// 多文件 AVM2 ApplicationDomain 继承与类符号解析表
    pub app_domains: Arc<ApplicationDomainIndex>,
    /// 挂载目录内的外部非 SWF 文本资源索引（如 config/*.xml, lang/*.json）
    pub sidecar_files: FxHashMap<String, SidecarFileRef>,
}
```

### 5.1 多 SWF 联合解析能力

1. **路径别名自动归一化**：与实际游戏加载行为一致，忽略 `?query` 参数、统一 `/` 分隔符、支持大小写不敏感后缀匹配（当工作区内仅唯一文件匹配裸文件名时自动关联，多匹配时标记为 `AmbiguousCandidate` 交由 AI 确认）。
2. **`ImportAssets` / `ImportAssets2` 跨文件符号打通**：自动将 `child.swf` 中的 `ImportAssets(url = "shared.swf", name = "IconSword")` 解析到 `shared.swf` 中对应的 `ExportAssets("IconSword") -> CharacterId`，使得 `scene.get_symbol` 与 `visual.render` 可无缝穿透跨文件资源。
3. **跨 SWF `ApplicationDomain` 类型环境**：
   - 将主 SWF 设为根 `ApplicationDomain`，子 SWF 或独立编译的 `Patch SWF` 挂接在其下作为子域（或同域合并）。
   - 当 AI 在 `child.swf` 修改代码、或调用 `author.compile_patch_swf` 为运行中主游戏编译注入补丁时，AVM2 编译器与静态校验器直接查询 `ApplicationDomainIndex` 解析主 SWF 的基类、接口、公开/受保护 Trait 签名与方法参数表，实现**跨文件零盲猜静态类型检查**。
