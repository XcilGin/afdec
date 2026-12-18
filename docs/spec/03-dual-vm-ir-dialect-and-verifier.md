# Layer 2：AVM1/AVM2 双核 IR、双射消歧方言、增量/从零编译器与静态 VM 校验器规范

> 对应 Crate：`crates/afdec-avm2`、`crates/afdec-avm1`、`crates/afdec-author`。
> 核心目标：彻底终结 FFDec 在 ActionScript 编辑中的三大顽疾——**AS3 命名空间与重编译崩坏**、**AS1/2 混淆/跨 Tag 跳转/溢出不可编辑**、**运行期才暴露的 VM `VerifyError` 崩溃**；并支持针对宿主 `WorkspaceGraph` 毫秒级从零编译完整 SWF 与独立注入 `Patch SWF`。

---

## 1. AVM2 (`DoABC` / `DoABC2`) 内核架构

### 1.1 Append-Only CoW 常量池与单方法体手术回写

传统反编译器在修改 1 个函数后，往往会重编码整个 `AbcFile` 甚至所有未修改类，引发巨大的连带风险。`afdec-avm2` 采用 **Append-Only Pool + Surgical MethodBody Replacement** 模型：

```rust
#[derive(Debug, Clone)]
pub struct AbcFileSnapshot {
    pub abc_id: AbcId,
    pub tag_slot: TagSlotId,
    pub flags: u32, // DoABC2 lazy_initialize 等标志
    pub name: String,
    pub minor_version: u16,
    pub major_version: u16,
    /// Append-Only CoW 常量池：已有索引 [1..orig_len) 永不删除或移动，
    /// 新增常量严格追加至尾部，确保所有未修改 MethodBody 的 u30 操作数零漂移！
    pub cpool: Arc<ConstantPool>,
    pub methods: Vec<Arc<MethodInfo>>,
    pub metadata: Vec<Arc<MetadataInfo>>,
    pub instances: Vec<Arc<InstanceInfo>>,
    pub classes: Vec<Arc<ClassInfo>>,
    pub scripts: Vec<Arc<ScriptInfo>>,
    /// 每个 MethodBody 独立持有原始 bytecode ByteSpan 与脏标记
    pub bodies: Vec<Arc<MethodBodySlot>>,
}

#[derive(Debug, Clone)]
pub struct MethodBodySlot {
    pub method_idx: u32,
    pub max_stack: u32,
    pub local_count: u32,
    pub init_scope_depth: u32,
    pub max_scope_depth: u32,
    /// 未修改时直接 verbatim 输出原始 code 字节，零反编译/重编译风险
    pub code: MethodCodeStorage,
    pub exceptions: Vec<ExceptionInfo>,
    pub traits: Vec<TraitInfo>,
    pub dirty: bool,
}

#[derive(Debug, Clone)]
pub enum MethodCodeStorage {
    Original(ByteSpan),
    Compiled(Arc<[u8]>),
}
```

- **默认增量回写模式**：`cpool` 查找去重后仅在尾部追加新项；全部未修改 `MethodBodySlot` 直接原字节透传，仅脏方法体重新序列化。
- **可选全量紧缩模式（`compact_pools: true`）**：用于导出发布包时，执行可达性标记-清扫（Mark-and-Sweep）重编 `u30` 索引并重算指令长度与跳转偏移。

### 1.2 `Afdec-AS3` 双射消歧方言规范

`Afdec-AS3` 的设计哲学是：**「干净代码零噪音（标准 AS3），歧义/混淆处精准锚定（100% 双射可逆）」**。

#### 关键文法扩展规则

1. **碰撞命名空间显式锚点（解决同名多 `PrivateNamespace` / 自定义 Namespace 混淆）**：
   - 当某类内存在多个不同 `Namespace`（如 5 个不同的 `PrivateNamespace`）定义了同名属性 `"a"` 时，输出与编译同时支持命名空间索引锚点：
     ```actionscript
     // 声明处附带池级稳定命名空间锚点 ns#<id>
     private@ns#12 var a:int = 1;
     private@ns#19 var a:String = "gold";

     public function readBoth():void {
         var x:int = this.ns#12::a;
         var y:String = this.ns#19::a;
     }
     ```
   - 若类内不存在命名空间碰撞，省略 `@ns#<id>`，直接输出标准 `private var a:int = 1;`。
2. **关键字与不可打印混淆标识符原义转义**：
   - 合法 AS3 标识符直接输出；
   - 与关键字冲突或含非法字符（如控制字符、空格、Unicode 混淆串）的标识符使用反引号原义转义并允许 `\uXXXX` 转义序列：
     ```actionscript
     public function `if`(`class`:int):Vector.<`§\u0001_node§`> { ... }
     ```
3. **显式 `Multiname` 形态标注（按需发出）**：
   - 当字节码使用了普通 AS3 无法区隔的运行时限定名（`RTQName` / `RTQNameL` / `MultinameL`）或非默认开放命名空间集合时，支持显式限定表达式 `mn#45::prop` 或 `rtqname(nsExpr)::name`。
4. **局部混淆隔离块 `raw_bytecode`（容错铁律）**：
   - 当控制流分析器（CFG → Dominator Tree → Structured Region Tree）遇到不可规约循环、异常跳转表或强反编译混淆基本块时，仅将该局部区域隔离为带显式输入/输出契约的 `raw_bytecode` 块，绝不破坏所在方法其余语句与同文件其他方法的高层可读/可编辑性：
     ```actionscript
     public function decryptScore(raw:int):int {
         var acc:int = raw ^ 0x5A;
         raw_bytecode(in: [acc:int], out: [acc:int], stack_delta: 0) {
             getlocal        acc
             pushbyte        3
             lshift
             dup
             pushbyte        7
             bitxor
             setlocal        acc
         }
         return acc + 1;
     }
     ```
   - 编译器在编译包含 `raw_bytecode` 的方法时，将 `in`/`out` 变量名自动绑定至当前局部变量分配槽位，并对内联指令与外围高层编译生成的指令共同执行完整 `avmplus` 静态校验。

### 1.3 内置 `avmplus` 对齐静态数据流校验器（`afdec-avm2::verify`）

任何通过 `code.write`、`code.patch_structural` 或 `author.compile_patch_swf` 生成的 AVM2 `MethodBody`，在提交前必须通过确定性抽象解释校验器：

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifierFrameState {
    pub operand_stack: Vec<VerifierType>,
    pub scope_stack: Vec<ScopeEntry>,
    pub locals: Vec<VerifierType>,
    pub has_activation: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifierType {
    Uninit,
    Any,       // *
    Object,
    Null,
    Void,
    Int,
    Uint,
    Number,
    Boolean,
    String,
    Class(ResolvedClassId),
    Instance(ResolvedClassId),
    Vector(Box<VerifierType>),
    Function,
    Activation,
}
```

#### 强制校验不变量（精准对齐 Flash Player `avmplus::Verifier`）

1. **栈高与作用域深度平衡（防 `#1030 Stack depth is unbalanced` / `#1023 Stack overflow` / `#1024 Stack underflow`）**：
   - 所有汇聚至同一基本块入口的前驱边，必须拥有**完全相同的 `operand_stack.len()` 与 `scope_stack.len()`**；对应槽位类型按 AS3 类型格（Type Lattice）执行 LUB（Least Upper Bound）合并，迭代至不动点。
2. **异常处理器入口铁律（关键 `avmplus` 陷阱）**：
   - 对于每条 `ExceptionInfo { from, to, target, exc_type, var_name }`：
     - `target` 基本块入口处，**`operand_stack` 强制重置为单元素 `[resolve(exc_type)]`**（`catch` 异常对象）；
     - **`scope_stack` 强制重置为空**（即仅保留函数入参前已有的 `init_scope_depth`，`try` 块内所有 `pushscope` / `pushwith` 均在异常抛出时被 VM 弹出！）；
     - **`locals` 取受保护区间 `[from, to)` 内所有可能抛异常指令处的局部变量 LUB**。
   - **编译器协同保障**：`Afdec-AS3` 编译器在编译含 `try/catch/finally` 且方法存在 `newactivation` 或外层 `with` 作用域的代码时，自动在每个 `catch` 入口生成 `getlocal <activation>; pushscope`（及对应外层作用域恢复序列），彻底消灭手工/FFDec 编译中高频出现的 `#1030` 崩溃。
3. **局部变量与 `this` 初始化校验**：严禁在写入前读取 `VerifierType::Uninit` 局部槽位；验证 `getlocal_0`（`this`）类型合法性。
4. **精确头参数自动推导**：校验通过后，校验器直接计算出最小合法的 `max_stack`、`local_count`、`init_scope_depth`、`max_scope_depth` 回填至 `MethodBodySlot`，消除手工算错导致的验证失败。
5. **因果级结构化诊断**：任一不变量失败时，输出包含精确源码行号、字节码偏移、冲突前驱块 A 与前驱块 B 的完整栈类型快照对比及修复建议的 `Diagnostic`。

---

## 2. AVM1 (AS1/AS2) 内核架构与强混淆对抗

### 2.1 `TimelineCodeCluster`：跨 Tag 连续虚拟字节空间（根治 Tag 253 混淆）

在 Flash Player 的 AVM1 执行模型中，`DoAction` 与 `DoInitAction` 的指令指针直接运行在时间轴解压后的连续内存缓冲区上，遇到 `ActionEnd (0x00)` 才停止；商业混淆器常在 `DoAction` 末尾或中间使用 `ActionJump` / `ActionIf` 跳过 Tag 边界，直接跳入紧邻的未知私有 Tag（如 `Tag 253`）执行真正逻辑后再跳回。

`afdec-avm1` 原生将每个时间轴（根影片或 `DefineSprite`）建模为连续虚拟字节空间，并构造 **`TimelineCodeCluster`**：

```rust
#[derive(Debug, Clone)]
pub struct TimelineCodeCluster {
    pub cluster_id: ClusterId,
    /// 组成该连续执行簇的相邻 TagSlot 列表（例如 [DoAction, Opaque(Tag 253), DoAction]）
    pub member_slots: Vec<TagSlotId>,
    /// 该簇在原始 RawSwfBuffer 中的连续虚拟字节起止偏移
    pub base_offset: u32,
    pub total_len: u32,
    /// 簇内所有官方入口点（DoAction / DoInitAction 起始偏移）
    pub entries: Vec<ClusterEntry>,
    /// 经抽象常量栈传播解析后的可达指令与跨 Tag 跳转图
    pub cfg: Option<Arc<Avm1Cfg>>,
    pub dirty: bool,
}
```

#### 抗混淆 CFG 构建算法

1. **多入口广度优先解码 + 抽象常量栈传播**：
   - 从每个入口点出发维护轻量级抽象常量栈（追踪 `Push` 常量、`Not`、`Equals`/`StrictEquals`、`Add`/`BitXor` 等纯常量求值）。
   - 遇到 `ActionIf(offset)` 时，若栈顶可静态判定为恒真或恒假（典型花指令套路：`Push true; If +12; <12 bytes garbage opcodes>`），仅沿真实可达分支展开，将死分支与紧随无条件 `ActionJump` 后的垃圾填充字节标记为 **`UnreachableJunkSpan`**（既不毒化解码器，未修改时又能按原始字节无损保真！）。
2. **跨 Tag 跳转自动归簇**：
   - 若某 `ActionJump` / `ActionIf` 目标落在当前 Tag 载荷之外、且指向同一时间轴的后续相邻 Tag（如 `Tag 253`），自动将中间及目标 Tag 并入同一 `TimelineCodeCluster`，并在 Layer 0 锁定其相邻不可拆分约束。
3. **编辑与回写策略**：
   - 未触碰的 `TimelineCodeCluster` 100% 原始字节透传；
   - 一旦 AI 修改了簇内某个逻辑单元，支持两种模式：
     - **局部重定位模式（默认）**：对簇内所有可达块重新线性布局并自动修正跨块跳转偏移；
     - **去混淆净化模式（`deobfuscate: true`）**：丢弃不可达垃圾字节与寄生未知 Tag，将整个可达逻辑坍缩为单个干净 `DoAction` Tag。

### 2.2 SWF 版本语义感知与寄存器精确建模

`afdec-avm1` 在 IR 与编译器中严格携带 `swf_version: u8`：
- **SWF 6 vs SWF 7+**：准确区分标识符/变量名大小写不敏感（SWF ≤ 6）与大小写敏感（SWF ≥ 7）、`undefined` 算术/字符串拼接语义以及字符串转布尔规则；
- **`DefineFunction` vs `DefineFunction2`**：完整建模 256 个局部寄存器（`r0..=r255`）及全部 9 个预加载/抑制标志位（`preload_this`, `suppress_this`, `preload_arguments`, `suppress_arguments`, `preload_super`, `suppress_super`, `preload_root`, `preload_parent`, `preload_global`），杜绝 FFDec 常见的寄存器号错位与 `this`/`_root` 绑定丢失。

### 2.3 AVM1 编译边界保护（彻底消灭经典回写暗雷）

1. **16 位有符号跳转偏移溢出自动跳板化（`±32767` 字节边界）**：
   - AVM1 的 `ActionJump (0x99)` 与 `ActionIf (0x9D)` 偏移量均为 `i16`（最大前跳 `+32767` 字节，后跳 `-32768` 字节）。在大型合并脚本或插入补丁代码后极易溢出。
   - `afdec-avm1` 布局器执行多轮松弛（Branch Relaxation）：
     - 若 `ActionIf` 超距，自动反转为 `Not; If +5; Jump target`；
     - 若无条件 `ActionJump` 超距超过 `±32767` 字节，自动在每 `<= 28000` 字节的安全块间缝隙（或函数尾）插入**跳转跳板（Trampoline Island）**链式接力，并在静态校验中验证每条分支偏移严格落在 `i16::MIN..=i16::MAX`。
2. **`ActionConstantPool (0x88)` 容量溢出确定性降级**：
   - `ConstantPool` 总载荷受单条 Action 长度 `u16`（最大 65535 字节）限制，且 `Push` 索引在 `0..=255` 使用 `type = 8 (Constant8)`、`256..=65535` 必须切换为 `type = 9 (Constant16)`。
   - 编译器按字符串引用频次降序贪心装填 `ConstantPool`（总字节数严格控制 `<= 65530` 字节）：
     - 索引 `0..=255` 自动发射 1 字节 `Constant8`；
     - 索引 `256..=65535` 自动切换 2 字节 `Constant16`；
     - 超过池字节上限的低频长字符串自动退化为内联 `Push(type = 0 String)` 字面量，永不因常量池溢出导致编译失败或文件损坏。

### 2.4 `Afdec-AS2` 双射消歧方言

- 正常逻辑输出标准 AS1/AS2 语法（支持 `function`、`prototype`、`class`、`on(release)`、`onClipEvent(enterFrame)`、`tellTarget`、`with`）；
- 当需要精确保持原寄存器布局或混淆块时支持 `@reg(n)` 声明锚点与内联容错块：
  ```actionscript
  function calcDamage(atk, def) @fn2(preload: [this, _root], regs: 6) {
      @reg(3) var base = atk - def;
      raw_actions(stack_in: 0, stack_out: 0) {
          Push r:3, 0
          Less2
          If loc_zero
      }
      return base;
  }
  ```

---

## 3. 高频结构化微创原语（Structural Micro-Patch Ops）

除通过 `code.write` 编辑高层方言代码外，`Afdec` 为 AI 提供一组**零语法解析风险、事务级原子化、跨 AVM1/AVM2 统一抽象**的结构化微创原语（经由 `code.patch_structural` 调用）：

| 原语操作 | 支持 VM | 核心行为与不变量保障 |
| :--- | :--- | :--- |
| `wrap_method` | AVM2 & AVM1 | 将原方法自动重命名保留（如 AVM2 私有桥接名 `__afdec_orig_<name>_<n>`；AVM1 保存原函数引用至唯一槽位），在原入口生成前置/后置/环绕包装代码，自动透传所有参数（含 `...rest` / `arguments`）与返回值 |
| `add_trait` / `remove_trait` | AVM2 | 原子化向指定类/实例/脚本增删字段、常量、Getter/Setter 或方法 Trait，自动分配唯一 `slot_id` 并更新 `XrefGraph` |
| `patch_constant` | AVM2 & AVM1 | 按指令偏移或字面量锚点原地精准替换数值/字符串常量（如修改伤害倍率、商店价格、URL），不改动任何控制流结构 |
| `inject_frame_script` | AVM2 & AVM1 | 向指定 `Symbol` 的指定帧安全挂载或前置/后置注入初始化脚本（AVM2 自动合成/扩展 `addFrameScript`；AVM1 安全拼接至该帧 `DoAction`） |
| `replace_basic_block` | AVM2 & AVM1 | 针对反编译受阻的重度混淆函数，仅替换指定 CFG 基本块区间并自动重校验前驱/后继栈高契约 |

---

## 4. 从零构建与独立 `Patch SWF` 编译器（`afdec-author`）

为彻底取代 `ffdec_lib` 编译器与老旧 Flex SDK，`afdec-author` 提供两大核心构建能力：

### 4.1 空白工程从零构建（`MovieBuilder`）
- 支持通过 `workspace.create` 创建全新的空白 AVM2（SWF 10–43）或 AVM1（SWF 6–8）影片；
- 自动配置合法 `FileAttributes`（`use_direct_blit`, `use_gpu`, `has_metadata`, `action_script_3`, `use_network`）、`SetBackgroundColor`、`SymbolClass` 文档类绑定、组件定义与多帧时间轴，支持 AI 像使用现代引擎一样从零编写完整的 Flash 游戏或工具。

### 4.2 宿主上下文感知的毫秒级 `Patch SWF` 编译器（`PatchCompiler`）
- **核心场景**：对接实时运行时调试/热注入工作台（如向运行中的 Flash Player 进程通过 `Loader.loadBytes` 或 `loadMovie` 动态加载补丁逻辑，或生成热键/新 UI 浮层）。
- **相对 FFDec 的降维打击优势**：
  1. **外部类型表直连**：编译 `Patch SWF` 时直接挂载当前已打开宿主 `WorkspaceGraph` 的 `ApplicationDomainIndex` 作为只读外部符号环境——补丁代码引用主游戏的类、静态字段、方法签名或基类时，编译期即做完整类型检查，**无需把主游戏重新解析一遍**；
  2. **内置静态校验**：生成的 `Patch SWF` 在返回字节流前即通过完整 `avmplus` / AVM1 静态校验器，杜绝把有 `VerifyError` 的补丁加载进运行中游戏导致卡死；
  3. **极致延迟**：纯 Rust 内存编解码与增量编译，单次 `Patch SWF` 编译+校验目标耗时 **`< 5 ms`**（比 JVM + FFDec 启动/编译快 30 倍以上）。
