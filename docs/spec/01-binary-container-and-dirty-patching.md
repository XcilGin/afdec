# Layer 0：Span-Preserving 无损 SWF 二进制容器与最小差分回写规范

> 对应 Crate：`crates/afdec-core`（基础原语）与 `crates/afdec-swf`（无损容器层）。
> 核心目标：在**零外部 SWF 解析库依赖**的前提下，实现任意版本（SWF 1–43+）与任意野生/混淆保护 SWF 的 **100% 零涟漪字节保真读取与最小差分写回**。

---

## 1. 二进制容器结构与压缩格式精确规范

SWF 文件由 **8 字节未压缩前置头** + **（可能压缩的）载荷体**组成，字节序除显式大端位流（BitStream）外全部为小端（Little-Endian）。

### 1.1 三种压缩签名与关键陷阱规避

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    /// "FWS": bytes[8..] 未压缩
    None,
    /// "CWS": bytes[8..] 为标准 Zlib (RFC 1950) 压缩流（SWF 6+）
    Zlib,
    /// "ZWS": bytes[8..12] 为压缩数据长度 u32 LE，bytes[12..17] 为 5 字节 LZMA 属性，
    /// bytes[17..] 为 raw LZMA1 压缩流（SWF 13+）
    Lzma,
}
```

> [!IMPORTANT]
> **Adobe ZWS 头部缺失 8 字节未压缩长度陷阱（必须严格按以下规则编解码）**：
> 标准 `.lzma` 文件头为 13 字节：`[5B properties][8B uncompressed_size_u64_le]`。
> 但 Adobe SWF `ZWS` 规范将总长度放在 SWF 前置头 `bytes[4..8]`（`file_length: u32`，含前 8 字节），因此 `ZWS` 头内 **省略了这 8 字节**，其实际字节布局为：
> - `bytes[0..3]` = `b"ZWS"`
> - `bytes[3]` = `version: u8`
> - `bytes[4..8]` = `uncompressed_file_length: u32 LE`（总长，含 8 字节前置头）
> - `bytes[8..12]` = `compressed_data_length: u32 LE`（不含前 12 字节与 5 字节属性，仅指 `bytes[17..]` 长度）
> - `bytes[12..17]` = `lzma_props: [u8; 5]`
> - `bytes[17..]` = raw LZMA1 payload
>
> **解码步骤**：计算 `uncompressed_body_len = (uncompressed_file_length - 8) as u64`，在内存中拼接虚拟 13 字节头 `[lzma_props (5B)] + [uncompressed_body_len.to_le_bytes() (8B)]` 后送入 LZMA1 解码器。
> **编码步骤**：用标准 LZMA1 编码载荷后，提取前 5 字节作为 `lzma_props`，**剥离紧随其后的 8 字节长度字段**，将剩余压缩流长度写入 `bytes[8..12]`。

### 1.2 解压载荷头（`SwfHeader`）保真策略

解压后的字节缓冲区 `body_bytes`（对应逻辑偏移从 SWF 文件偏移 8 开始）以 `RECT frame_size`、`frame_rate: u16`（8.8 定点数）、`frame_count: u16` 开头：

```rust
#[derive(Debug, Clone)]
pub struct SwfHeader {
    pub compression: Compression,
    pub version: u8,
    pub frame_size: Rect,
    /// 原始 RECT 在解压载荷中的精确字节跨度（通常从偏移 0 开始，长度 1..=17 字节）。
    /// 当 frame_size 未修改时直接原字节写出，防止非最简 Nbits 位宽重编码导致全局偏移漂移。
    pub raw_frame_size_span: Option<ByteSpan>,
    /// 8.8 定点帧率（例如 24.0 fps = 0x1800 = 6144）
    pub frame_rate_fixed8: u16,
    pub frame_count: u16,
    /// 标记头字段是否被事务修改（true 时才按最简 Nbits 重编码 RECT）
    pub dirty: bool,
}
```

---

## 2. BitStream 与基础数值原语规范

SWF 广泛使用紧缩位流（MSB-first，高位优先）与定点数：

- **位流对齐规则**：`BitReader` / `BitWriter` 每次调用 `align_byte()` 时丢弃/补零当前字节剩余低位；所有 `RECT`、`MATRIX`、`CXFORM`、`CXFORMWITHALPHA`、`SHAPE` 均以字节边界结束。
- **有符号位域（`SB[n]`）**：当 `n == 0` 时值为 `0`；当 `n > 0` 时对 `n` 位无符号值执行算术符号扩展（最高位为 1 则高位全置 1）。编码 `SB[n]` 时所需最小位宽规则：`0` 占 `1` 位（在需要非零位宽场景）或 `0` 位（仅当全字段均为 0 时）；非零值 `v` 所需最小位宽为 `32 - (if v < 0 { !v } else { v }).leading_zeros() + 1`。
- **定点数**：
  - `FIXED`（16.16 有符号定点数，32 位）
  - `FIXED8`（8.8 有符号定点数，16 位）
  - `FB[n]`（`n` 位 16.16 截断有符号定点数，用于 `MATRIX` 的 `ScaleX/Y` 与 `RotateSkew0/1`）
- **字符串编码**：
  - SWF 5 及以下：默认按 ANSI/Shift-JIS/GBK 兼容字节流处理（内部保留原始字节 `RawBytes` + 解码后的 UTF-8 视图，修改时按配置编码回写，未修改原字节保真）；
  - SWF 6 及以上：严格 UTF-8 以 `\0` 结尾。

---

## 3. `RawSwfBuffer` 与 `TagSlot` 无损切片架构

### 3.1 不可变后备缓冲区与字节跨度

```rust
use std::sync::Arc;

/// 不可变解压后 SWF 载荷缓冲区，整个工作区生命周期内通过 Arc 零拷贝共享
#[derive(Debug, Clone)]
pub struct RawSwfBuffer {
    pub bytes: Arc<[u8]>,
    pub content_hash: [u8; 32], // blake3 hash of uncompressed body
}

/// 指向 RawSwfBuffer 的左闭右开字节区间 [start, end)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ByteSpan {
    pub start: u32,
    pub end: u32,
}

impl ByteSpan {
    #[inline]
    pub fn len(&self) -> u32 {
        self.end - self.start
    }

    #[inline]
    pub fn slice<'a>(&self, buf: &'a [u8]) -> &'a [u8] {
        &buf[self.start as usize..self.end as usize]
    }
}
```

### 3.2 `RecordHeader` 短/长头编码保真

SWF Tag 记录头格式为：`u16 tag_code_and_length = (code << 6) | short_len`。当 `short_len == 0x3F` 时紧跟 4 字节 `u32 long_len`。

**关键野生 SWF 不变量**：许多编译器（如 Adobe Animate 对 `DefineBits*`/`SoundStreamBlock`）及混淆器会对长度 `< 63` 字节的 Tag **故意使用 6 字节长头**（`short_len = 0x3F` + `u32 len`）。若回写时擅自将 6 字节长头压缩为 2 字节短头，会造成 4 字节前移，直接击穿受保护 AVM1 游戏的跨 Tag 相对跳转偏移。

因此每个 `TagSlot` 必须显式记录其原始头编码方式：

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderEncoding {
    /// 2 字节短头（仅 len < 63 时合法）
    Short,
    /// 6 字节长头（len >= 63 强制，或 len < 63 时原始文件显式使用长头）
    ForcedLong,
}

#[derive(Debug, Clone)]
pub struct TagSlot {
    /// 在所在时间轴（根影片或 DefineSprite）内的稳定逻辑槽位 ID
    pub slot_id: TagSlotId,
    /// SWF Tag 类型编号（0..=1023）
    pub code: u16,
    /// 若该 Tag 来自原始文件，记录其原始头与载荷的精确跨度
    pub origin: Option<TagOrigin>,
    /// 原始头编码形态；未标记 dirty 时原样复用
    pub header_encoding: HeaderEncoding,
    /// 解析载荷：核心 Tag 按需强类型化，冷门/未知 Tag 零拷贝 Opaque 保真
    pub payload: TagPayload,
    /// 脏标记：仅 dirty == true 时重新序列化；false 时 verbatim 拷贝 origin 字节
    pub dirty: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct TagOrigin {
    pub header_span: ByteSpan,
    pub body_span: ByteSpan,
}

#[derive(Debug, Clone)]
pub enum TagPayload {
    /// 已深度建模的强类型 Tag（支持语义图升维与局部编辑）
    Parsed(Box<TypedTag>),
    /// 尚未深度建模或未知/私有混淆 Tag（如 Tag 253）：
    /// 完整保留原始字节并记录其关联的 CharacterId 依赖以维护拓扑序
    Opaque {
        span: ByteSpan,
        /// 若该 Opaque Tag 被新写入或替换了字节，使用 owned 覆盖 span
        owned: Option<Arc<[u8]>>,
        /// 已知其定义或引用的 CharacterId 列表（用于拓扑校验与重排）
        defined_id: Option<CharacterId>,
        referenced_ids: Vec<CharacterId>,
    },
}
```

### 3.3 嵌套 `DefineSprite` 递归 Span-Preserving 建模

`DefineSprite`（Tag 39）内部本质上是一段子 Tag 流（以 `End` Tag `0x0000` 结尾）。其体内存放方式与根影片完全一致：

```rust
#[derive(Debug, Clone)]
pub struct DefineSpriteTag {
    pub id: CharacterId,
    pub frame_count: u16,
    /// 子 Tag 槽位列表，每个子 Tag 同样持有指向顶层 RawSwfBuffer 的 ByteSpan！
    pub sub_tags: Vec<TagSlot>,
    /// 内部是否有任意子 Tag 变脏；若为 false，整个 DefineSprite 外壳和内部字节 100% 原字节直出
    pub sub_tags_dirty: bool,
}
```

由此，哪怕修改了某个 100 帧复杂动画组件中的 1 帧脚本，其余未触碰的 99 帧 `PlaceObject2` 与嵌套子 Tag 仍保持逐字节原样拷贝。

---

## 4. 全量 SWF Tag 分级建模矩阵

| 分级 | 类别 | 具体 Tag（代码） | 处理策略 |
| :--- | :--- | :--- | :--- |
| **Tier-1（深度强类型建模 + 双向编辑）** | 控制与元信息 | `End(0)`, `ShowFrame(1)`, `SetBackgroundColor(9)`, `FrameLabel(43)`, `FileAttributes(69)`, `Metadata(77)`, `SetTabIndex(66)`, `EnableDebugger(58)`, `EnableDebugger2(64)`, `ScriptLimits(65)`, `ProductInfo(41)` | 全字段强类型解析与回写 |
| **Tier-1** | DisplayList | `PlaceObject(4)`, `RemoveObject(5)`, `PlaceObject2(26)`, `RemoveObject2(28)`, `PlaceObject3(70)` | 深度解析仿射矩阵、`CXFORM`、滤镜列表、混合模式、`ClipActions` 与实例化名，并升维为 Layer 1 `TimelineTrack` |
| **Tier-1** | 矢量与变形 | `DefineShape(2)`, `DefineShape2(22)`, `DefineShape3(32)`, `DefineShape4(83)`, `DefineMorphShape(46)`, `DefineMorphShape2(84)`, `DefineScalingGrid(78)` | 延迟按需解析至 `afdec-vg` 半边网格；未触碰时保留原始 Span |
| **Tier-1** | 文本与字体 | `DefineText(11)`, `DefineText2(33)`, `DefineEditText(37)`, `DefineFont(10)`, `DefineFontInfo(13)`, `DefineFont2(48)`, `DefineFontInfo2(62)`, `DefineFont3(75)`, `DefineFontAlignZones(73)`, `DefineFontName(88)`, `CSMTextSettings(74)` | 提取文本内容、HTML 标记、绑定 `variable_name` 与字形轮廓供渲染和编辑 |
| **Tier-1** | 交互与组件 | `DefineSprite(39)`, `DefineButton(7)`, `DefineButton2(34)`, `DefineButtonCxform(23)`, `DefineButtonSound(17)` | 完整建模四态与动作表；`DefineSprite` 递归使用 `TagSlot` |
| **Tier-1** | 资产链接与位图 | `ExportAssets(56)`, `ImportAssets(57)`, `ImportAssets2(71)`, `SymbolClass(76)`, `DefineBinaryData(87)`, `JPEGTables(8)`, `DefineBits(6)`, `DefineBitsJPEG2(21)`, `DefineBitsJPEG3(35)`, `DefineBitsJPEG4(90)`, `DefineBitsLossless(20)`, `DefineBitsLossless2(36)` | 全量进入语义图索引，支持替换、解码渲染与内置二进制读写 |
| **Tier-1** | 双核脚本 | AVM1：`DoAction(12)`, `DoInitAction(59)`；AVM2：`DoABC(72)`, `DoABC2(82)` | 接入 Layer 2 双核引擎，支持跨 Tag 字节簇（AVM1）与 Append-Only 手术回写（AVM2） |
| **Tier-2（元数据抽取 + Opaque 无损透传）** | 音频、视频与冷门/私有混淆 Tag | `DefineSound(14)`, `StartSound(15)`, `StartSound2(89)`, `SoundStreamHead(18)`, `SoundStreamHead2(45)`, `SoundStreamBlock(19)`, `DefineVideoStream(60)`, `VideoFrame(61)`, `DefineFont4(91)`, `Protect(24)`, `DefineSceneAndFrameLabelData(86)`, 未知私有 Tag（如 `Tag 253`） | 解析头部 `CharacterId` 依赖与基本元数据（用于资产表/替换/拓扑校验）；原始字节流作为 `TagPayload::Opaque` 100% 原样保真，支持整体替换但不做有损重编码 |

> **特殊说明**：当 `Tag 253` 等未知私有 Tag 位于某 AVM1 `TimelineCodeCluster` 覆盖范围内时，Layer 2 会将它与相邻 `DoAction` 绑定为一个原子字节簇，禁止拓扑重排器将其拆散（详见 [03-dual-vm-ir-dialect-and-verifier.md](./03-dual-vm-ir-dialect-and-verifier.md)）。

---

## 5. 拓扑不变量与最小差分回写算法（Dirty-Only Re-emission）

### 5.1 强制结构不变量（SWF Structural Invariants）

在写出任何修改后的 SWF 前，`afdec-swf` 的结构校验器强制检查以下不变量：

1. **前置头位置约束**：SWF 8+ 中若存在 `FileAttributes(69)`，其必须位于第 0 个 Tag 槽位。
2. **`CharacterId` 唯一性与定义先行拓扑序（Define-Before-Use）**：
   - 每个 `CharacterId`（`1..=65535`，`0` 保留给根主时间轴）在全局定义表中至多出现一次；
   - 任何引用 `CharacterId = X` 的 Tag（`PlaceObject*`、`DefineSprite` 内部引用、`DefineButton*`、`ExportAssets`、`SymbolClass`、`DefineScalingGrid`、`DoInitAction`）在最终输出流中的索引必须严格晚于定义 `X` 的 `Define*` 或 `ImportAssets*` Tag。
   - **注意例外**：`SymbolClass(76)` 引用 `CharacterId = 0` 表示主文档类（Document Class），无对应 `Define*` Tag，合法。
3. **跨 Tag AVM1 代码簇不可分割约束**：归属同一 `TimelineCodeCluster` 的相邻 Tag 槽位在拓扑插入新定义 Tag 时视为不可拆分的连续块，新插入的 `Define*` 只能放置在该簇之前或之后。
4. **帧数对齐约束**：根影片头部的 `frame_count` 必须等于根 Tag 流中 `ShowFrame(1)` 的数量；每个 `DefineSprite` 的 `frame_count` 必须等于其子 Tag 流中 `ShowFrame(1)` 的数量。
5. **终止符约束**：根流及每个 `DefineSprite` 子流必须以 `End(0)`（`0x00, 0x00`）结尾且之后无冗余有效 Tag（若原始未修改文件在 `End` 后存在尾随字节 `trailing_bytes`，无损模式下记录并原样保留）。

### 5.2 最小差分写出流水线

```rust
pub struct EmitOptions {
    /// 保持原压缩格式或显式切换为 FWS / CWS / ZWS
    pub target_compression: Option<Compression>,
    /// Zlib 压缩级别（默认 6）
    pub zlib_level: u32,
    /// 若为 true，保留原始文件 End Tag 之后的尾随非标字节（用于防校验和破坏）
    pub preserve_trailing_bytes: bool,
}
```

写出流程（纯同步、单遍线性缓冲写入）：
1. **Header 写入**：若 `!header.dirty` 且 `raw_frame_size_span.is_some()`，直接拷贝原始 `RECT` 字节；否则使用 `BitWriter` 按最小位宽重编码 `RECT`，随后写入 `frame_rate_fixed8` 与重算后的 `frame_count`。
2. **Tag 流遍历**：
   - 对每个 `TagSlot`：
     - **Fast Path（`!slot.dirty` 且存在 `origin`）**：直接 `out.extend_from_slice(origin.header_span.slice(&raw.bytes))` + `out.extend_from_slice(origin.body_span.slice(&raw.bytes))`——零解析、零编码、100% 字节级一致。
     - **Dirty Path（`slot.dirty` 或新增 Tag）**：将 `TypedTag`（或 `DefineSprite` 递归写出结果）编码至临时缓冲 `tag_buf`，依据 `slot.header_encoding` 与 `tag_buf.len()` 写出 2 字节或 6 字节 `RecordHeader`（若 `len >= 63` 自动升级为 6 字节长头），再追加 `tag_buf`。
3. **尾部与压缩封装**：追加 `End(0)`（及可选 `trailing_bytes`），回填准确 `uncompressed_file_length = 8 + uncompressed_body.len()`，按目标 `Compression` 封装最终字节流。

---

## 6. 字符 ID 分配与并发安全

- `CharacterIdAllocator` 维护一个 `BitSet`（8 KB 覆盖全部 `1..=65535`），在加载 SWF 时标记所有已占用的 ID（包括 Tier-2 Opaque Tag 中定义的音频/视频/字体 ID）。
- 新增组件优先分配高于当前最大占用 ID 的连续槽位；仅当达到 `65535` 时回绕复用已删除空洞，彻底避免新增组件覆盖隐藏引用。
- 整个 `SwfContainer` 结构不含内部可变锁，事务变更基于 CoW 替换 `Arc<TagSlot>` 向量切片实现快照隔离。
