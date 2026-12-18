# Layer 3：声明式矢量/UI/时间轴双射 DSL (`Afdec-VG`) 与无头光栅化渲染管线规范

> 对应 Crate：`crates/afdec-vg` 与 `crates/afdec-render`。
> 核心目标：彻底打破 Flash 矢量与 UI 对 AI 的“黑盒壁垒”——把晦涩的双侧填充边流 `DefineShape` 双向映射为 LLM 易于读写的声明式矢量/UI 结构 `Afdec-VG`，并通过纯 Rust 无头确定性光栅化器提供毫秒级 PNG 视觉反馈闭环（含 AI 多模态专用坐标标注叠层）。

---

## 1. `DefineShape1..4` 双侧填充拓扑难题与双射解法

### 1.1 为什么朴素 SVG 导出/导入在 Flash 中必然破损？

- **SVG / Skia / Canvas 模型（Painter's Algorithm）**：图形是一组按先后顺序绘制的独立闭合/开放路径，每条路径至多绑定 1 个填充色与 1 个描边。
- **SWF `DefineShape1..4` 模型（Planar Winged-Edge Mesh）**：在每个 `StateNewStyles` 绘制组内部，图形是一张**平面剖分网格**——单条直线或二次贝塞尔边同时携带 `fillStyle0`（左侧填充索引）、`fillStyle1`（右侧填充索引）与 `lineStyle`（描边索引）。
- **核心痛点**：若相邻色块共享弯曲边界，直接按朴素顺序拆路径导入导出会导致：
  1. 导出时在多度顶点（一个点汇集 4 条以上同色边）处路径闭合错乱、自相交孔洞反转；
  2. 导入时若把画家序重叠形状塞进同一个 `DefineShape` 样式组而不隔离或平面化，Flash 渲染器的双侧绕组规则会使重叠区域产生反色或镂空破洞。

### 1.2 读取向：`DefineShape` → `Afdec-VG` 闭合轮廓与孔洞树提取

`ShapeExtractor` 按以下四步确定性重建闭合路径：

1. **按 `StateNewStyles` 切分绘制层（Draw Group）**：SWF 规范规定每次 `StateNewStyles` 开启独立的新绘制层，层间严格满足从底到顶的画家顺序（Painter's Order）。
2. **有向半边图（Directed Half-Edge Graph）构建**：
   - 在每个绘制层内，按 `fill_style_id` 分桶；
   - 每条边 `e = (A -> B)` 若 `fillStyle1 == k`，向桶 `k` 插入正向半边 `(A -> B)`；若 `fillStyle0 == k`，向桶 `k` 插入反向半边 `(B -> A)`；
   - 独立描边边按 `line_style_id` 分桶，串联为连续折线/曲线段（Polyline/Polycurve）。
3. **多度顶点极角排序闭合环提取**：
   - 在同一填充桶内，当顶点 `V` 存在多条出半边时，依据入半边在 `V` 处的切线方向，按**最小右转角（顺时针最紧贴极角）**选择下一条出半边，保证复杂自接触顶点拆解为无交叉简单环，算法复杂度 `O(E log E)`。
4. **外环与内孔（Hole）包含树重建**：
   - 计算各简单环的有向面积（Signed Area）确定绕向，利用扫描线点包含测试构建 `OuterContour -> Vec<HoleContour>` 包含树，输出标准 Even-Odd / Non-Zero 语义清晰的闭合路径。
   - 同时保留底层 `ShapeRecord` 原始 `ByteSpan`；当 AI 未修改该矢量时 100% 原字节写出。

### 1.3 写入向：`Afdec-VG` / SVG → `DefineShape3/4`

1. **三次至二次贝塞尔曲线亚 Twip 自适应细分**：
   - **关键格式约束**：SWF `CurvedEdgeRecord` **仅支持二次贝塞尔曲线（Quadratic Bézier `Q`）**，不支持 SVG/Canvas 常用的三次贝塞尔曲线（Cubic Bézier `C`）。
   - `CubicToQuadApproximator` 对每条三次曲线递归执行 de Casteljau 中点细分，直至近似二次曲线与原三次曲线的最大中点偏差满足平坦度阈值 **`<= 0.5 twip`（即 `0.025 px`）**，然后精确量化至整型 Twips 坐标（并维护累计端点坐标消除相对差分累积误差）。
2. **画家序防自消分层编译**：
   - 对于 AI 声明的多个重叠图元（如背景圆角矩形 + 高光渐变层 + 图标路径），`ShapeEmitter` 默认采用 **`StateNewStyles` 独立层隔离模式**（将互有包围盒重叠的填充图元发射为连续 `StateNewStyles` 子组，互不重叠的同样式图元合并至同组以减小体积），保证 Flash Player 渲染结果与 `tiny-skia` 预览图 **100% 像素级一致**，彻底消除绕组反色穿帮。
   - 若 AI 显式请求 `planar_weld: true`（如导出经典无接缝共享边角色矢量），先执行 Bentley-Ottmann 交点切分与共享边去重，再合并输出为紧凑单组双侧填充网格。

---

## 2. `Afdec-VG` 声明式矢量 / UI / 按钮 / 文本 DSL 规范

`Afdec-VG` 以强类型 JSON（兼支持紧凑 SVG Path 字符串 `M/L/Q/C/Z`）表达 Flash 全量视觉组件，既保留所有 Flash 专有语义，又对 LLM 极度友好：

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VisualAssetSpec {
    Shape(VgShapeSpec),
    MorphShape(VgMorphShapeSpec),
    EditText(VgEditTextSpec),
    SimpleButton(VgButtonSpec),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VgShapeSpec {
    /// 坐标单位统一采用像素（f32 px，内部精确换算 1.0 px = 20 twips），减少 LLM 乘 20 心智负担
    pub coordinate_unit: CoordUnit, // 默认 Px，可选 Twips
    /// 可选九宫格缩放区域（对应 DefineScalingGrid Tag 78）
    pub scaling_grid: Option<RectPx>,
    /// DefineShape4 标志：非缩放描边 / 缩放描边
    pub uses_non_scaling_strokes: bool,
    pub layers: Vec<VgLayer>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VgLayer {
    pub fill: Option<VgFill>,
    pub stroke: Option<VgStroke>,
    pub primitives: Vec<VgPrimitive>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VgPrimitive {
    Rect { x: f32, y: f32, w: f32, h: f32, rx: f32, ry: f32 },
    Ellipse { cx: f32, cy: f32, rx: f32, ry: f32 },
    Polygon { points: Vec<[f32; 2]> },
    /// 支持 M/L/H/V/Q/T/C/S/A/Z 全量 SVG 路径指令，自动细分转为二次贝塞尔
    Path { d: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VgFill {
    Solid { color: RgbaHex },
    LinearGradient { matrix: Matrix2D, spread: SpreadMode, stops: Vec<GradientStop> },
    RadialGradient { matrix: Matrix2D, spread: SpreadMode, stops: Vec<GradientStop> },
    FocalGradient { matrix: Matrix2D, focal_point: f32, spread: SpreadMode, stops: Vec<GradientStop> },
    Bitmap { bitmap_char_id: CharacterId, matrix: Matrix2D, repeat: bool, smoothed: bool },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VgStroke {
    pub width_px: f32,
    pub fill: VgFill, // 支持 DefineShape4 渐变/位图描边
    pub start_cap: LineCap,
    pub end_cap: LineCap,
    pub join: LineJoin,
    pub miter_limit: f32,
    pub no_hscale: bool,
    pub no_vscale: bool,
    pub pixel_hinting: bool,
}
```

### 2.1 `MorphShape`、`EditText`、`SimpleButton` 与滤镜栈声明

- **`VgMorphShapeSpec`**：成对声明 `start_layers` 与 `end_layers`（同构图元自动对齐顶点数量），编译为 `DefineMorphShape` / `DefineMorphShape2`。
- **`VgEditTextSpec`**（映射 `DefineEditText` Tag 37）：
  - 字段：`bounds_px`, `font_ref`（`CharacterId` 或设备字体名）, `font_size_px`, `color`, `align` (`Left|Right|Center|Justify`), `initial_text`, `variable_name`（AVM1 动态绑定变量名）, `html`, `multiline`, `word_wrap`, `selectable`, `read_only`, `border`, `auto_size`, `max_length`, `leading_px`, `indent_px`。
- **`VgButtonSpec`**（映射 `DefineButton2` Tag 34）：
  - 四态配置：`up`, `over`, `down`, `hit`（各包含子组件引用、矩阵、`ColorTransform` 与滤镜）；
  - **AI 友好自动补全规则**：若 AI 创建新按钮时省略 `hit` 态，`afdec-vg` 自动根据 `up` 态合并包围盒合成不可见的 `hit` 态矩形（或复用 `up` 态轮廓），杜绝出现“看得见但点不到”的按钮缺陷。
- **滤镜栈与混合模式（`PlaceObject3` / `DefineButton2` 共用）**：
  - 完整建模 `DropShadow`, `Blur`, `Glow`, `Bevel`, `GradientGlow`, `GradientBevel`, `Convolution`, `ColorMatrix` 8 种 SWF 滤镜与 14 种 `BlendMode`（`Normal`, `Layer`, `Multiply`, `Screen`, `Lighten`, `Darken`, `Difference`, `Add`, `Subtract`, `Invert`, `Alpha`, `Erase`, `Overlay`, `Hardlight`）。
- **SVG 双向桥接**：`visual.read_vg` 与 `visual.write_vg` 同时支持 `format: "afdec_vg" | "svg"`；SVG 导出时将 Flash 专有元数据（九宫格、滤镜参数）以 `data-afdec-*` 属性无损附着。

---

## 3. 无头确定性光栅化管线（`afdec-render`）

AI 修改或新画 UI 面板后，无需启动游戏、无需点击菜单进入对应界面，即可在 `< 30 ms` 内渲染出任意组件或任意帧的 PNG 图像进行多模态自检。

### 3.1 渲染管线核心架构（基于纯 Rust `tiny-skia`）

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderRequest {
    pub target: RenderTarget,
    /// 输出缩放倍率（0.25..=4.0，默认 1.0）
    pub scale: f32,
    /// 可选裁剪区域（像素）；为 None 时自动贴合目标包围盒并外扩 padding_px
    pub region_px: Option<RectPx>,
    pub padding_px: f32,
    /// 背景色（None 表示透明棋盘/纯透明 Alpha PNG）
    pub background: Option<RgbaHex>,
    /// 孤立渲染指定子实例（忽略父容器其余遮挡层）
    pub isolate_child_path: Option<String>,
    /// 多模态 AI 专用视觉辅助标注叠层
    pub debug_overlay: Option<DebugOverlayOptions>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RenderTarget {
    Stage { movie: String, frame: u16 },
    Symbol { uri: SymbolUri, frame: u16 },
    ButtonState { uri: SymbolUri, state: ButtonStateKind }, // Up | Over | Down | Hit
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugOverlayOptions {
    /// 绘制每个可见子实例的半透明包围盒边框
    pub show_bounds: bool,
    /// 在包围盒左上角标注实例名或 CharacterId 及 (x, y, w, h) 像素坐标
    pub show_labels: bool,
    /// 绘制组件 (0, 0) 注册点十字准星
    pub show_origin_crosshair: bool,
    /// 绘制像素标尺与辅助网格（间隔 px）
    pub grid_step_px: Option<u32>,
}
```

### 3.2 渲染管线确定性执行阶段

1. **显示列表求值（Display Tree Evaluation）**：
   - 从目标 `Symbol` / `Stage` 的指定 `frame` 出发，递归展开 `TimelineModel` 活跃轨道；
   - 对嵌套 `DefineSprite` 按 `(frame - track.start_frame) % child.frame_count + 1` 计算同步帧号，支持 `Button` 四态切换；
   - 累积 2D 仿射矩阵 `world_matrix = parent_matrix * local_matrix`（`1 px = 20 twips`）与乘加颜色变换 `ColorTransform`。
2. **光栅化与合成**：
   - **矢量**：将 `Afdec-VG` 路径直接转 `tiny_skia::Path`，应用纯色/渐变/位图 Shader 与反走样填充描边；
   - **位图**：解码 `DefineBitsJPEG2/3/4`（含 Alpha 通道解压）与 `DefineBitsLossless/2`（Zlib 索引色/ARGB 解码）缓存至 `Pixmap`；
   - **文本**：优先从 SWF 内嵌 `DefineFont2/3` 提取矢量字形轮廓绘制；若为设备字体（`use_outlines == false`）或缺失 CJK 字形，通过 `ttf-parser` / `ab_glyph` 回退至宿主机系统字体并精确执行换行、对齐与 `leading` 排版；
   - **遮罩（`clip_depth`）**：遇到带 `clip_depth = D` 的轨道时，将该轨道光栅化至离屏 `Mask` 缓冲，对 `depth + 1 ..= D` 的所有后续兄弟实例应用该裁剪遮罩；
   - **颜色变换与滤镜**：对启用了 `ColorTransform`、`BlendMode` 或核心滤镜（`Blur` 分离高斯卷积、`DropShadow`、`Glow`、`ColorMatrix` 5x4 矩阵）的节点分配离屏子 `Pixmap` 执行滤镜着色后再合成回主画布。
3. **AI 多模态 `debug_overlay` 叠层绘制**：
   - 在全部正式内容合成完成后，按 `DebugOverlayOptions` 绘制高对比度像素级标注（青/品红双色交替防重叠、注册点红十字、`btnBuy (#87) [120, 48, 96x32]` 紧凑标签），使视觉大模型无需猜测坐标即可精准调整 UI 像素布局。
4. **输出编码**：
   - 通过 `png` crate 编码为标准 RGBA8 PNG；在 MCP 模式下直接以原生 `image/png` Base64 内容块返回给大模型，同时附带 `image_width_px`, `image_height_px`, `world_bounds_px`, `child_boxes` 结构化 JSON 元数据（实现**视觉图 + 精确数值双重闭环**）。
