//! Unified bidirectional `Afdec-AS3` Abstract Syntax Tree and `raw_bytecode` inline IR.
//!
//! Represents clean ActionScript 3 alongside exact bijective disambiguation anchors:
//! - `@ns#<id>` declaration namespace anchors
//! - `ns#<id>::` qualified property/lexical access
//! - `mn#<id>::` explicit multiname pool anchors
//! - `rtqname(nsExpr)::` runtime namespace qualifiers
//! - Backtick-escaped identifiers preserving lossless `AbcString` raw wire bytes
//! - `raw_bytecode(in: [...], out: [...], stack_delta: N) { ... }` fault-tolerant inline blocks

use crate::pool::AbcString;
use afdec_core::SourceSpan;

// ============================================================================
// Identifiers & Literals
// ============================================================================

/// Lossless identifier wrapping `AbcString` (preserving arbitrary valid UTF-8, CESU-8,
/// control characters, keywords, and wild non-UTF-8 obfuscator bytes) plus source span.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Ident {
    pub raw: AbcString,
    pub span: SourceSpan,
}

impl Ident {
    #[inline]
    pub fn new(raw: impl Into<AbcString>, span: SourceSpan) -> Self {
        Self {
            raw: raw.into(),
            span,
        }
    }

    #[inline]
    pub fn synthetic(name: impl Into<AbcString>) -> Self {
        Self {
            raw: name.into(),
            span: SourceSpan::default(),
        }
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        self.raw.as_str()
    }
}

/// Compile-time constant literal used in parameter defaults and `TraitSlot`/`TraitConst` values.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConstLiteral {
    Int(i32),
    Uint(u32),
    /// Raw IEEE-754 little-endian `f64` bits for exact `-0.0` / `NaN` fidelity.
    Double(u64),
    String(AbcString),
    Bool(bool),
    Null,
    Undefined,
    Namespace(u32),
}

// ============================================================================
// Top-Level Compilation Unit, Package, Imports, Metadata, Classes & Traits
// ============================================================================

/// A complete `Afdec-AS3` compilation unit (one `package { ... }` block plus optional
/// file-private out-of-package declarations).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompilationUnit {
    pub package: PackageDecl,
    pub out_of_package_imports: Vec<ImportDecl>,
    pub out_of_package_use_namespaces: Vec<Ident>,
    pub out_of_package_items: Vec<TopLevelDecl>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageDecl {
    /// Package name (e.g. `Some("game.actors")` or `None` / empty for top-level package).
    pub name: Option<AbcString>,
    pub imports: Vec<ImportDecl>,
    pub use_namespaces: Vec<Ident>,
    pub items: Vec<TopLevelDecl>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportDecl {
    /// Dotted package/type path segments (e.g. `["flash", "display", "Sprite"]`).
    pub path: Vec<Ident>,
    /// `true` for wildcard imports like `import flash.display.*;`.
    pub wildcard: bool,
    pub span: SourceSpan,
}

impl ImportDecl {
    /// Returns the package prefix (all segments except the final class name for non-wildcard,
    /// or all segments for wildcard imports).
    pub fn package_uri(&self) -> String {
        if self.wildcard {
            self.path
                .iter()
                .map(Ident::as_str)
                .collect::<Vec<_>>()
                .join(".")
        } else if self.path.len() <= 1 {
            String::new()
        } else {
            self.path[..self.path.len() - 1]
                .iter()
                .map(Ident::as_str)
                .collect::<Vec<_>>()
                .join(".")
        }
    }

    pub fn imported_name(&self) -> Option<&str> {
        if self.wildcard {
            None
        } else {
            self.path.last().map(Ident::as_str)
        }
    }
}

/// Top-level declaration inside a `package` or file-private script section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopLevelDecl {
    Class(ClassDecl),
    Interface(InterfaceDecl),
    Function(MethodDecl),
    Var(FieldDecl),
    Namespace(NamespaceDecl),
    /// Non-boilerplate script initializer statements (`sinit`).
    ScriptInit(Vec<Stmt>),
}

/// Visibility modifier for classes, fields, methods, and top-level items.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum Visibility {
    #[default]
    Default,
    Public,
    Private,
    Protected,
    Internal,
    Custom(Ident),
}

/// Metadata annotation tag such as `[Embed(source="hero.png", mimeType="image/png")]` or `[Bindable]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataTag {
    pub name: Ident,
    pub items: Vec<MetadataArg>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetadataArg {
    /// `None` for positional metadata arguments (`key == 0` in ABC `MetadataItem`).
    pub key: Option<Ident>,
    pub value: AbcString,
}

/// Package- or class-level custom namespace declaration (`public namespace mx_internal = "uri";`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceDecl {
    pub metadata: Vec<MetadataTag>,
    pub visibility: Visibility,
    pub ns_anchor: Option<u32>,
    pub is_static: bool,
    pub name: Ident,
    pub uri: Option<AbcString>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassDecl {
    pub metadata: Vec<MetadataTag>,
    pub visibility: Visibility,
    pub ns_anchor: Option<u32>,
    pub is_final: bool,
    pub is_dynamic: bool,
    pub name: Ident,
    pub super_name: Option<TypeRef>,
    pub interfaces: Vec<TypeRef>,
    pub members: Vec<ClassMember>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceDecl {
    pub metadata: Vec<MetadataTag>,
    pub visibility: Visibility,
    pub ns_anchor: Option<u32>,
    pub name: Ident,
    pub extends: Vec<TypeRef>,
    pub members: Vec<ClassMember>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassMember {
    Field(FieldDecl),
    Method(MethodDecl),
    Namespace(NamespaceDecl),
    /// `use namespace foo;` directive scoped inside the class body.
    UseNamespace(Ident),
    /// Procedural static class initializer block (`static { ... }`, backed by `ClassInfo.cinit`).
    StaticInit(Vec<Stmt>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDecl {
    pub metadata: Vec<MetadataTag>,
    pub visibility: Visibility,
    pub ns_anchor: Option<u32>,
    pub is_static: bool,
    pub is_const: bool,
    pub name: Ident,
    pub ty: TypeRef,
    pub init: Option<Expr>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MethodKind {
    Normal,
    Constructor,
    Getter,
    Setter,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodDecl {
    pub metadata: Vec<MetadataTag>,
    pub visibility: Visibility,
    pub ns_anchor: Option<u32>,
    pub is_static: bool,
    pub is_final: bool,
    pub is_override: bool,
    pub is_native: bool,
    pub kind: MethodKind,
    pub name: Ident,
    pub params: Vec<ParamDecl>,
    pub rest_param: Option<Ident>,
    pub return_type: TypeRef,
    /// `None` for interface or `native` declarations.
    pub body: Option<Vec<Stmt>>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDecl {
    pub name: Ident,
    pub ty: TypeRef,
    pub default_val: Option<ConstLiteral>,
    pub span: SourceSpan,
}

// ============================================================================
// Type References & Property Qualifiers
// ============================================================================

/// Type annotation in `Afdec-AS3`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeRef {
    /// `*` (untyped / `multiname_idx = 0`)
    Any,
    /// `void`
    Void,
    /// Nominal type name (`int`, `Sprite`, `flash.events.Event`, `ns#12::Helper`, `mn#45::T`).
    Named {
        parts: Vec<Ident>,
        ns_anchor: Option<u32>,
        mn_anchor: Option<u32>,
    },
    /// Parameterized generic type (`Vector.<int>`, `Vector.<Vector.<String>>`, `Vector.<*>`).
    Parameterized {
        base: Box<TypeRef>,
        params: Vec<TypeRef>,
    },
}

impl TypeRef {
    pub fn simple(name: &str) -> Self {
        match name {
            "*" => Self::Any,
            "void" => Self::Void,
            _ => Self::Named {
                parts: vec![Ident::synthetic(name)],
                ns_anchor: None,
                mn_anchor: None,
            },
        }
    }

    pub fn is_void(&self) -> bool {
        matches!(self, Self::Void)
    }

    pub fn is_any(&self) -> bool {
        matches!(self, Self::Any)
    }

    /// Returns the simple name if this is a single-part unqualified named type.
    pub fn simple_name(&self) -> Option<&str> {
        match self {
            Self::Named {
                parts,
                ns_anchor: None,
                mn_anchor: None,
            } if parts.len() == 1 => Some(parts[0].as_str()),
            _ => None,
        }
    }
}

/// Namespace / Multiname disambiguation qualifier on a property or lexical access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PropQualifier {
    /// Standard unqualified / open lookup.
    None,
    /// Explicit constant-pool namespace anchor: `ns#<id>::`.
    NsId(u32),
    /// Explicit constant-pool multiname anchor: `mn#<id>::`.
    MnId(u32),
    /// Runtime namespace expression: `rtqname(nsExpr)::`.
    Rtqname(Box<Expr>),
    /// Declared static namespace identifier: `custom_ns::`.
    StaticNs(Ident),
}

/// Property name for member access, lexical lookup, `super` access, or `delete`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PropName {
    Ident {
        ns: PropQualifier,
        is_attr: bool,
        name: Ident,
    },
    Computed {
        ns: PropQualifier,
        is_attr: bool,
        expr: Box<Expr>,
    },
}

impl PropName {
    pub fn simple(name: impl Into<AbcString>) -> Self {
        Self::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name: Ident::synthetic(name),
        }
    }

    pub fn ns_ident(ns_id: u32, is_attr: bool, name: impl Into<AbcString>) -> Self {
        Self::Ident {
            ns: PropQualifier::NsId(ns_id),
            is_attr,
            name: Ident::synthetic(name),
        }
    }

    pub fn mn_ident(mn_id: u32, is_attr: bool, name: impl Into<AbcString>) -> Self {
        Self::Ident {
            ns: PropQualifier::MnId(mn_id),
            is_attr,
            name: Ident::synthetic(name),
        }
    }

    pub fn computed(expr: Expr) -> Self {
        Self::Computed {
            ns: PropQualifier::None,
            is_attr: false,
            expr: Box::new(expr),
        }
    }
}

// ============================================================================
// Statements
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarDeclarator {
    pub name: Ident,
    pub ty: TypeRef,
    pub init: Option<Expr>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForInBinding {
    Var {
        name: Ident,
        ty: TypeRef,
    },
    Target(Expr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchCase {
    /// Case label expressions; `None` represents `default:`.
    pub labels: Vec<Option<Expr>>,
    pub stmts: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatchClause {
    pub name: Ident,
    pub ty: TypeRef,
    pub body: Vec<Stmt>,
    pub span: SourceSpan,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Stmt {
    Block(Vec<Stmt>),
    VarDecl {
        is_const: bool,
        decls: Vec<VarDeclarator>,
    },
    Expr(Expr),
    If {
        cond: Expr,
        then_branch: Vec<Stmt>,
        else_branch: Option<Vec<Stmt>>,
    },
    While {
        label: Option<Ident>,
        cond: Expr,
        body: Vec<Stmt>,
    },
    DoWhile {
        label: Option<Ident>,
        body: Vec<Stmt>,
        cond: Expr,
    },
    For {
        label: Option<Ident>,
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        update: Option<Expr>,
        body: Vec<Stmt>,
    },
    ForIn {
        label: Option<Ident>,
        is_each: bool,
        binding: ForInBinding,
        object: Expr,
        body: Vec<Stmt>,
    },
    Switch {
        label: Option<Ident>,
        expr: Expr,
        cases: Vec<SwitchCase>,
    },
    Try {
        try_body: Vec<Stmt>,
        catches: Vec<CatchClause>,
        finally_body: Option<Vec<Stmt>>,
    },
    With {
        object: Expr,
        body: Vec<Stmt>,
    },
    Return(Option<Expr>),
    Throw(Expr),
    Break(Option<Ident>),
    Continue(Option<Ident>),
    DefaultXmlNamespace(Expr),
    UseNamespace(Ident),
    Labeled {
        label: Ident,
        stmt: Box<Stmt>,
    },
    RawBytecode(RawBytecodeBlock),
    Empty,
}

// ============================================================================
// Expressions
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectKey {
    Ident(Ident),
    String(AbcString),
    Int(i32),
    Double(u64),
    Computed(Expr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosureExpr {
    pub name: Option<Ident>,
    pub params: Vec<ParamDecl>,
    pub rest_param: Option<Ident>,
    pub return_type: TypeRef,
    pub body: Vec<Stmt>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Pos,
    Not,
    BitNot,
    TypeOf,
    Void,
    PreInc,
    PreDec,
    PostInc,
    PostDec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Shl,
    Shr,
    UShr,
    BitAnd,
    BitOr,
    BitXor,
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    InstanceOf,
    LogicalAnd,
    LogicalOr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    ModAssign,
    ShlAssign,
    ShrAssign,
    UShrAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
    LogicalAndAssign,
    LogicalOrAssign,
}

/// Low-level AVM2 intrinsic operations (Alchemy domain memory & XML escaping).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntrinsicKind {
    Li8,
    Li16,
    Li32,
    Lf32,
    Lf64,
    Lf32x4,
    Si8,
    Si16,
    Si32,
    Sf32,
    Sf64,
    Sf32x4,
    Sxi1,
    Sxi8,
    Sxi16,
    EscXElem,
    EscXAttr,
    CheckFilter,
    FindPropStrict,
    FindProperty,
    GetOuterScope,
    CoerceS,
    HasNext2,
    NextName,
    NextValue,
    HasNext,
}

impl IntrinsicKind {
    pub const fn as_name(self) -> &'static str {
        match self {
            Self::Li8 => "__avm2_li8",
            Self::Li16 => "__avm2_li16",
            Self::Li32 => "__avm2_li32",
            Self::Lf32 => "__avm2_lf32",
            Self::Lf64 => "__avm2_lf64",
            Self::Lf32x4 => "__avm2_lf32x4",
            Self::Si8 => "__avm2_si8",
            Self::Si16 => "__avm2_si16",
            Self::Si32 => "__avm2_si32",
            Self::Sf32 => "__avm2_sf32",
            Self::Sf64 => "__avm2_sf64",
            Self::Sf32x4 => "__avm2_sf32x4",
            Self::Sxi1 => "__avm2_sxi1",
            Self::Sxi8 => "__avm2_sxi8",
            Self::Sxi16 => "__avm2_sxi16",
            Self::EscXElem => "__avm2_esc_xelem",
            Self::EscXAttr => "__avm2_esc_xattr",
            Self::CheckFilter => "__avm2_checkfilter",
            Self::FindPropStrict => "__avm2_findpropstrict",
            Self::FindProperty => "__avm2_findproperty",
            Self::GetOuterScope => "__avm2_getouterscope",
            Self::CoerceS => "__avm2_coerce_s",
            Self::HasNext2 => "__hasnext2",
            Self::NextName => "__nextname",
            Self::NextValue => "__nextvalue",
            Self::HasNext => "__hasnext",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "__avm2_li8" => Some(Self::Li8),
            "__avm2_li16" => Some(Self::Li16),
            "__avm2_li32" => Some(Self::Li32),
            "__avm2_lf32" => Some(Self::Lf32),
            "__avm2_lf64" => Some(Self::Lf64),
            "__avm2_lf32x4" => Some(Self::Lf32x4),
            "__avm2_si8" => Some(Self::Si8),
            "__avm2_si16" => Some(Self::Si16),
            "__avm2_si32" => Some(Self::Si32),
            "__avm2_sf32" => Some(Self::Sf32),
            "__avm2_sf64" => Some(Self::Sf64),
            "__avm2_sf32x4" => Some(Self::Sf32x4),
            "__avm2_sxi1" => Some(Self::Sxi1),
            "__avm2_sxi8" => Some(Self::Sxi8),
            "__avm2_sxi16" => Some(Self::Sxi16),
            "__avm2_esc_xelem" => Some(Self::EscXElem),
            "__avm2_esc_xattr" => Some(Self::EscXAttr),
            "__avm2_checkfilter" => Some(Self::CheckFilter),
            "__avm2_findpropstrict" => Some(Self::FindPropStrict),
            "__avm2_findproperty" => Some(Self::FindProperty),
            "__avm2_getouterscope" => Some(Self::GetOuterScope),
            "__avm2_coerce_s" => Some(Self::CoerceS),
            "__hasnext2" => Some(Self::HasNext2),
            "__nextname" => Some(Self::NextName),
            "__nextvalue" => Some(Self::NextValue),
            "__hasnext" => Some(Self::HasNext),
            _ => None,
        }
    }
}

#[derive(Debug, Eq)]
pub enum Expr {
    Int(i32),
    Uint(u32),
    /// Raw IEEE-754 little-endian `f64` bits.
    Double(u64),
    String(AbcString),
    Bool(bool),
    Null,
    Undefined,
    Nan,
    NamespaceRef(u32),
    This,
    Local(Ident),
    Lexical(PropName),
    ArrayLit(Vec<Expr>),
    ObjectLit(Vec<(ObjectKey, Expr)>),
    VectorLit {
        elem_ty: TypeRef,
        elems: Vec<Expr>,
    },
    Function(Box<ClosureExpr>),
    Member {
        object: Box<Expr>,
        prop: PropName,
    },
    Descendants {
        object: Box<Expr>,
        prop: PropName,
    },
    SuperMember(PropName),
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    SuperCall(Vec<Expr>),
    SuperMethodCall {
        prop: PropName,
        args: Vec<Expr>,
    },
    New {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    ApplyType {
        base: Box<Expr>,
        params: Vec<TypeRef>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Delete(Box<Expr>),
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    IsType {
        expr: Box<Expr>,
        ty: TypeRef,
    },
    AsType {
        expr: Box<Expr>,
        ty: TypeRef,
    },
    IsLate {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    AsLate {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        target: Box<Expr>,
        value: Box<Expr>,
    },
    Comma(Vec<Expr>),
    Intrinsic {
        kind: IntrinsicKind,
        args: Vec<Expr>,
    },
    /// Explicit type conversion / cast (`int(x)`, `uint(x)`, `Number(x)`, `Boolean(x)`, `String(x)`, `Object(x)`).
    Coerce {
        ty: TypeRef,
        expr: Box<Expr>,
    },
}

// ============================================================================
// Fault-Tolerant Inline `raw_bytecode(...) { ... }` Block
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawVarBinding {
    pub name: Ident,
    pub ty: TypeRef,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawBytecodeBlock {
    pub inputs: Vec<RawVarBinding>,
    pub outputs: Vec<RawVarBinding>,
    pub stack_delta: i32,
    pub items: Vec<RawAsmItem>,
    pub span: SourceSpan,
}

/// Internal exception table entry scoped inside a `raw_bytecode` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawTryDirective {
    pub from_label: String,
    pub to_label: String,
    pub target_label: String,
    pub exc_type: RawPoolRef,
    pub var_name: RawPoolRef,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawAsmItem {
    /// Label definition (`L0:` or `@exit:`).
    Label(String),
    /// Internal exception table entry scoped inside the `raw_bytecode` block.
    TryDirective(Box<RawTryDirective>),
    /// Single AVM2 assembly instruction.
    Instr(RawInstr),
}

/// Symbolic or register-numbered local reference inside `raw_bytecode`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawLocalRef {
    Name(Ident),
    Reg(u32),
}

/// Pool reference or literal operand inside `raw_bytecode`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawPoolRef {
    /// Explicit pool index anchor (`mn#12`, `ns#5`, `str#7`, `int#3`, `uint#2`, `double#1`, `float#1`, `method#4`, `class#0`, `exc#0`).
    PoolIndex(u32),
    /// Literal integer value (interned on compile).
    IntLit(i32),
    /// Literal uint value (interned on compile).
    UintLit(u32),
    /// Literal double raw bits (interned on compile).
    DoubleBits(u64),
    /// Literal string value (interned on compile).
    StringLit(AbcString),
    /// Symbolic multiname / type name (resolved on compile).
    SymbolicName(PropName),
}

/// Operand to a `RawInstr` in `raw_bytecode`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawOperand {
    Local(RawLocalRef),
    Label(String),
    LabelList(Vec<String>),
    Int(i32),
    U32(u32),
    Pool(RawPoolRef),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawInstr {
    /// Lowercase canonical AVM2 mnemonic (e.g. `"getlocal"`, `"pushbyte"`, `"lookupswitch"`).
    pub mnemonic: String,
    pub operands: Vec<RawOperand>,
    pub span: SourceSpan,
}

// ============================================================================
// Stack-Safe Iterative Drop, Clone & PartialEq for Arbitrarily Deep ASTs
// ============================================================================

impl Stmt {
    #[inline]
    fn has_nested_stmts(&self) -> bool {
        match self {
            Self::Block(s)
            | Self::While { body: s, .. }
            | Self::DoWhile { body: s, .. }
            | Self::ForIn { body: s, .. }
            | Self::With { body: s, .. } => !s.is_empty(),
            Self::If {
                then_branch,
                else_branch,
                ..
            } => !then_branch.is_empty() || else_branch.as_ref().is_some_and(|e| !e.is_empty()),
            Self::For { init, body, .. } => init.is_some() || !body.is_empty(),
            Self::Switch { cases, .. } => cases.iter().any(|c| !c.stmts.is_empty()),
            Self::Try {
                try_body,
                catches,
                finally_body,
            } => {
                !try_body.is_empty()
                    || catches.iter().any(|c| !c.body.is_empty())
                    || finally_body.as_ref().is_some_and(|f| !f.is_empty())
            }
            Self::Labeled { stmt, .. } => !matches!(**stmt, Self::Empty),
            Self::VarDecl { .. }
            | Self::Expr(_)
            | Self::Return(_)
            | Self::Throw(_)
            | Self::Break(_)
            | Self::Continue(_)
            | Self::DefaultXmlNamespace(_)
            | Self::UseNamespace(_)
            | Self::RawBytecode(_)
            | Self::Empty => false,
        }
    }

    fn drain_child_stmts(&mut self, stack: &mut Vec<Stmt>) {
        match self {
            Self::Block(s)
            | Self::While { body: s, .. }
            | Self::DoWhile { body: s, .. }
            | Self::ForIn { body: s, .. }
            | Self::With { body: s, .. } => {
                stack.append(s);
            }
            Self::If {
                then_branch,
                else_branch,
                ..
            } => {
                stack.append(then_branch);
                if let Some(eb) = else_branch {
                    stack.append(eb);
                }
            }
            Self::For { init, body, .. } => {
                if let Some(init_box) = init.take() {
                    let inner = std::mem::replace(&mut { init_box }, Box::new(Self::Empty));
                    stack.push(*inner);
                }
                stack.append(body);
            }
            Self::Switch { cases, .. } => {
                for c in cases {
                    stack.append(&mut c.stmts);
                }
            }
            Self::Try {
                try_body,
                catches,
                finally_body,
            } => {
                stack.append(try_body);
                for c in catches {
                    stack.append(&mut c.body);
                }
                if let Some(fb) = finally_body {
                    stack.append(fb);
                }
            }
            Self::Labeled { stmt, .. } => {
                let inner = std::mem::replace(stmt.as_mut(), Self::Empty);
                if !matches!(inner, Self::Empty) {
                    stack.push(inner);
                }
            }
            _ => {}
        }
    }
}

impl Drop for Stmt {
    fn drop(&mut self) {
        if !self.has_nested_stmts() {
            return;
        }
        let mut stack = Vec::new();
        self.drain_child_stmts(&mut stack);
        while let Some(mut cur) = stack.pop() {
            if cur.has_nested_stmts() {
                cur.drain_child_stmts(&mut stack);
            }
        }
    }
}

impl Clone for Stmt {
    fn clone(&self) -> Self {
        match self {
            Self::Block(s) => Self::Block(s.clone()),
            Self::VarDecl { is_const, decls } => Self::VarDecl {
                is_const: *is_const,
                decls: decls.clone(),
            },
            Self::Expr(e) => Self::Expr(e.clone()),
            Self::If { .. } => {
                // Unroll arbitrarily deep single-stmt `then_branch` / `else_branch` `If` chains iteratively
                enum IfWrap<'a> {
                    ThenOnly {
                        cond: Expr,
                        else_branch: Option<&'a [Stmt]>,
                    },
                    ElseOnly {
                        cond: Expr,
                        then_branch: Vec<Stmt>,
                    },
                }
                let mut wraps: Vec<IfWrap<'_>> = Vec::new();
                let mut cur = self;
                let leaf_cloned = loop {
                    if let Self::If {
                        cond,
                        then_branch,
                        else_branch,
                    } = cur
                    {
                        if then_branch.len() == 1 && matches!(then_branch[0], Self::If { .. }) {
                            wraps.push(IfWrap::ThenOnly {
                                cond: cond.clone(),
                                else_branch: else_branch.as_deref(),
                            });
                            cur = &then_branch[0];
                            continue;
                        }
                        if let Some(eb) = else_branch {
                            if eb.len() == 1 && matches!(eb[0], Self::If { .. }) {
                                wraps.push(IfWrap::ElseOnly {
                                    cond: cond.clone(),
                                    then_branch: then_branch.clone(),
                                });
                                cur = &eb[0];
                                continue;
                            }
                        }
                        break Self::If {
                            cond: cond.clone(),
                            then_branch: then_branch.clone(),
                            else_branch: else_branch.clone(),
                        };
                    } else {
                        unreachable!()
                    }
                };
                let mut acc = leaf_cloned;
                for wrap in wraps.into_iter().rev() {
                    acc = match wrap {
                        IfWrap::ThenOnly { cond, else_branch } => Self::If {
                            cond,
                            then_branch: vec![acc],
                            else_branch: else_branch.map(<[Stmt]>::to_vec),
                        },
                        IfWrap::ElseOnly { cond, then_branch } => Self::If {
                            cond,
                            then_branch,
                            else_branch: Some(vec![acc]),
                        },
                    };
                }
                acc
            }
            Self::While { label, cond, body } => Self::While {
                label: label.clone(),
                cond: cond.clone(),
                body: body.clone(),
            },
            Self::DoWhile { label, body, cond } => Self::DoWhile {
                label: label.clone(),
                body: body.clone(),
                cond: cond.clone(),
            },
            Self::For {
                label,
                init,
                cond,
                update,
                body,
            } => Self::For {
                label: label.clone(),
                init: init.clone(),
                cond: cond.clone(),
                update: update.clone(),
                body: body.clone(),
            },
            Self::ForIn {
                label,
                is_each,
                binding,
                object,
                body,
            } => Self::ForIn {
                label: label.clone(),
                is_each: *is_each,
                binding: binding.clone(),
                object: object.clone(),
                body: body.clone(),
            },
            Self::Switch { label, expr, cases } => Self::Switch {
                label: label.clone(),
                expr: expr.clone(),
                cases: cases.clone(),
            },
            Self::Try {
                try_body,
                catches,
                finally_body,
            } => Self::Try {
                try_body: try_body.clone(),
                catches: catches.clone(),
                finally_body: finally_body.clone(),
            },
            Self::With { object, body } => Self::With {
                object: object.clone(),
                body: body.clone(),
            },
            Self::Return(e) => Self::Return(e.clone()),
            Self::Throw(e) => Self::Throw(e.clone()),
            Self::Break(l) => Self::Break(l.clone()),
            Self::Continue(l) => Self::Continue(l.clone()),
            Self::DefaultXmlNamespace(e) => Self::DefaultXmlNamespace(e.clone()),
            Self::UseNamespace(id) => Self::UseNamespace(id.clone()),
            Self::Labeled { label, stmt } => Self::Labeled {
                label: label.clone(),
                stmt: stmt.clone(),
            },
            Self::RawBytecode(rb) => Self::RawBytecode(rb.clone()),
            Self::Empty => Self::Empty,
        }
    }
}

impl Expr {
    #[inline]
    fn is_leaf(&self) -> bool {
        matches!(
            self,
            Self::Int(_)
                | Self::Uint(_)
                | Self::Double(_)
                | Self::String(_)
                | Self::Bool(_)
                | Self::Null
                | Self::Undefined
                | Self::Nan
                | Self::NamespaceRef(_)
                | Self::This
                | Self::Local(_)
        )
    }

    fn drain_prop_exprs(prop: &mut PropName, stack: &mut Vec<Expr>) {
        match prop {
            PropName::Ident { ns, .. } => {
                if let PropQualifier::Rtqname(ne) = ns {
                    let inner = std::mem::replace(ne.as_mut(), Self::Undefined);
                    if !inner.is_leaf() {
                        stack.push(inner);
                    }
                }
            }
            PropName::Computed { ns, expr, .. } => {
                if let PropQualifier::Rtqname(ne) = ns {
                    let inner = std::mem::replace(ne.as_mut(), Self::Undefined);
                    if !inner.is_leaf() {
                        stack.push(inner);
                    }
                }
                let inner = std::mem::replace(expr.as_mut(), Self::Undefined);
                if !inner.is_leaf() {
                    stack.push(inner);
                }
            }
        }
    }

    fn drain_child_exprs(&mut self, stack: &mut Vec<Expr>) {
        let mut take_box = |b: &mut Box<Expr>| {
            let inner = std::mem::replace(b.as_mut(), Self::Undefined);
            if !inner.is_leaf() {
                stack.push(inner);
            }
        };
        match self {
            Self::Lexical(prop) | Self::SuperMember(prop) => {
                Self::drain_prop_exprs(prop, stack);
            }
            Self::ArrayLit(es)
            | Self::VectorLit { elems: es, .. }
            | Self::SuperCall(es)
            | Self::Comma(es)
            | Self::Intrinsic { args: es, .. } => {
                for e in es.drain(..) {
                    if !e.is_leaf() {
                        stack.push(e);
                    }
                }
            }
            Self::ObjectLit(pairs) => {
                for (k, v) in pairs.drain(..) {
                    if let ObjectKey::Computed(ke) = k {
                        if !ke.is_leaf() {
                            stack.push(ke);
                        }
                    }
                    if !v.is_leaf() {
                        stack.push(v);
                    }
                }
            }
            Self::Function(_) => {}
            Self::Member { object, prop } | Self::Descendants { object, prop } => {
                take_box(object);
                Self::drain_prop_exprs(prop, stack);
            }
            Self::Call { callee, args } | Self::New { callee, args } => {
                take_box(callee);
                for a in args.drain(..) {
                    if !a.is_leaf() {
                        stack.push(a);
                    }
                }
            }
            Self::SuperMethodCall { prop, args } => {
                Self::drain_prop_exprs(prop, stack);
                for a in args.drain(..) {
                    if !a.is_leaf() {
                        stack.push(a);
                    }
                }
            }
            Self::ApplyType { base, .. }
            | Self::Unary { expr: base, .. }
            | Self::Delete(base)
            | Self::IsType { expr: base, .. }
            | Self::AsType { expr: base, .. }
            | Self::Coerce { expr: base, .. } => {
                take_box(base);
            }
            Self::Binary { lhs, rhs, .. }
            | Self::IsLate { lhs, rhs }
            | Self::AsLate { lhs, rhs }
            | Self::Assign {
                target: lhs,
                value: rhs,
                ..
            } => {
                take_box(lhs);
                take_box(rhs);
            }
            Self::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                take_box(cond);
                take_box(then_expr);
                take_box(else_expr);
            }
            _ => {}
        }
    }
}

impl Drop for Expr {
    fn drop(&mut self) {
        if self.is_leaf() {
            return;
        }
        let mut stack = Vec::new();
        self.drain_child_exprs(&mut stack);
        while let Some(mut cur) = stack.pop() {
            if !cur.is_leaf() {
                cur.drain_child_exprs(&mut stack);
            }
        }
    }
}

impl Clone for Expr {
    fn clone(&self) -> Self {
        match self {
            Self::Int(v) => Self::Int(*v),
            Self::Uint(v) => Self::Uint(*v),
            Self::Double(v) => Self::Double(*v),
            Self::String(s) => Self::String(s.clone()),
            Self::Bool(b) => Self::Bool(*b),
            Self::Null => Self::Null,
            Self::Undefined => Self::Undefined,
            Self::Nan => Self::Nan,
            Self::NamespaceRef(id) => Self::NamespaceRef(*id),
            Self::This => Self::This,
            Self::Local(id) => Self::Local(id.clone()),
            Self::Lexical(p) => Self::Lexical(p.clone()),
            Self::ArrayLit(es) => Self::ArrayLit(es.clone()),
            Self::ObjectLit(ps) => Self::ObjectLit(ps.clone()),
            Self::VectorLit { elem_ty, elems } => Self::VectorLit {
                elem_ty: elem_ty.clone(),
                elems: elems.clone(),
            },
            Self::Function(f) => Self::Function(f.clone()),
            Self::Member { .. } => {
                let mut props: Vec<&PropName> = Vec::new();
                let mut cur = self;
                while let Self::Member { object, prop } = cur {
                    props.push(prop);
                    cur = object.as_ref();
                }
                let mut acc = cur.clone();
                for prop in props.into_iter().rev() {
                    acc = Self::Member {
                        object: Box::new(acc),
                        prop: prop.clone(),
                    };
                }
                acc
            }
            Self::Descendants { object, prop } => Self::Descendants {
                object: object.clone(),
                prop: prop.clone(),
            },
            Self::SuperMember(p) => Self::SuperMember(p.clone()),
            Self::Call { callee, args } => Self::Call {
                callee: callee.clone(),
                args: args.clone(),
            },
            Self::SuperCall(args) => Self::SuperCall(args.clone()),
            Self::SuperMethodCall { prop, args } => Self::SuperMethodCall {
                prop: prop.clone(),
                args: args.clone(),
            },
            Self::New { callee, args } => Self::New {
                callee: callee.clone(),
                args: args.clone(),
            },
            Self::ApplyType { base, params } => Self::ApplyType {
                base: base.clone(),
                params: params.clone(),
            },
            Self::Unary { op, expr } => Self::Unary {
                op: *op,
                expr: expr.clone(),
            },
            Self::Delete(e) => Self::Delete(e.clone()),
            Self::Binary { .. } => {
                // Unroll arbitrarily deep left-associative binary spines iteratively!
                let mut spine: Vec<(BinaryOp, &Expr)> = Vec::new();
                let mut cur = self;
                while let Self::Binary { op, lhs, rhs } = cur {
                    spine.push((*op, rhs.as_ref()));
                    cur = lhs.as_ref();
                }
                let mut acc = cur.clone();
                for (op, rhs) in spine.into_iter().rev() {
                    acc = Self::Binary {
                        op,
                        lhs: Box::new(acc),
                        rhs: Box::new(rhs.clone()),
                    };
                }
                acc
            }
            Self::IsType { expr, ty } => Self::IsType {
                expr: expr.clone(),
                ty: ty.clone(),
            },
            Self::AsType { expr, ty } => Self::AsType {
                expr: expr.clone(),
                ty: ty.clone(),
            },
            Self::IsLate { lhs, rhs } => Self::IsLate {
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            },
            Self::AsLate { lhs, rhs } => Self::AsLate {
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            },
            Self::Ternary {
                cond,
                then_expr,
                else_expr,
            } => Self::Ternary {
                cond: cond.clone(),
                then_expr: then_expr.clone(),
                else_expr: else_expr.clone(),
            },
            Self::Assign { op, target, value } => Self::Assign {
                op: *op,
                target: target.clone(),
                value: value.clone(),
            },
            Self::Comma(es) => Self::Comma(es.clone()),
            Self::Intrinsic { kind, args } => Self::Intrinsic {
                kind: *kind,
                args: args.clone(),
            },
            Self::Coerce { ty, expr } => Self::Coerce {
                ty: ty.clone(),
                expr: expr.clone(),
            },
        }
    }
}

impl PartialEq for Expr {
    fn eq(&self, other: &Self) -> bool {
        let mut stack: Vec<(&Expr, &Expr)> = vec![(self, other)];
        while let Some((a, b)) = stack.pop() {
            match (a, b) {
                (Self::Int(x), Self::Int(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (Self::Uint(x), Self::Uint(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (Self::Double(x), Self::Double(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (Self::String(x), Self::String(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (Self::Bool(x), Self::Bool(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (Self::Null, Self::Null)
                | (Self::Undefined, Self::Undefined)
                | (Self::Nan, Self::Nan)
                | (Self::This, Self::This) => {}
                (Self::NamespaceRef(x), Self::NamespaceRef(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (Self::Local(x), Self::Local(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (Self::Lexical(x), Self::Lexical(y)) | (Self::SuperMember(x), Self::SuperMember(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (Self::ArrayLit(x), Self::ArrayLit(y))
                | (Self::SuperCall(x), Self::SuperCall(y))
                | (Self::Comma(x), Self::Comma(y)) => {
                    if x.len() != y.len() {
                        return false;
                    }
                    for (ex, ey) in x.iter().zip(y.iter()) {
                        stack.push((ex, ey));
                    }
                }
                (Self::ObjectLit(x), Self::ObjectLit(y)) => {
                    if x.len() != y.len() {
                        return false;
                    }
                    for ((kx, vx), (ky, vy)) in x.iter().zip(y.iter()) {
                        if kx != ky {
                            return false;
                        }
                        stack.push((vx, vy));
                    }
                }
                (
                    Self::VectorLit {
                        elem_ty: tx,
                        elems: ex,
                    },
                    Self::VectorLit {
                        elem_ty: ty,
                        elems: ey,
                    },
                ) => {
                    if tx != ty || ex.len() != ey.len() {
                        return false;
                    }
                    for (ix, iy) in ex.iter().zip(ey.iter()) {
                        stack.push((ix, iy));
                    }
                }
                (Self::Function(x), Self::Function(y)) => {
                    if x != y {
                        return false;
                    }
                }
                (
                    Self::Member {
                        object: ox,
                        prop: px,
                    },
                    Self::Member {
                        object: oy,
                        prop: py,
                    },
                )
                | (
                    Self::Descendants {
                        object: ox,
                        prop: px,
                    },
                    Self::Descendants {
                        object: oy,
                        prop: py,
                    },
                ) => {
                    if px != py {
                        return false;
                    }
                    stack.push((ox, oy));
                }
                (
                    Self::Call {
                        callee: cx,
                        args: ax,
                    },
                    Self::Call {
                        callee: cy,
                        args: ay,
                    },
                )
                | (
                    Self::New {
                        callee: cx,
                        args: ax,
                    },
                    Self::New {
                        callee: cy,
                        args: ay,
                    },
                ) => {
                    if ax.len() != ay.len() {
                        return false;
                    }
                    stack.push((cx, cy));
                    for (ix, iy) in ax.iter().zip(ay.iter()) {
                        stack.push((ix, iy));
                    }
                }
                (
                    Self::SuperMethodCall {
                        prop: px,
                        args: ax,
                    },
                    Self::SuperMethodCall {
                        prop: py,
                        args: ay,
                    },
                ) => {
                    if px != py || ax.len() != ay.len() {
                        return false;
                    }
                    for (ix, iy) in ax.iter().zip(ay.iter()) {
                        stack.push((ix, iy));
                    }
                }
                (
                    Self::ApplyType {
                        base: bx,
                        params: px,
                    },
                    Self::ApplyType {
                        base: by,
                        params: py,
                    },
                ) => {
                    if px != py {
                        return false;
                    }
                    stack.push((bx, by));
                }
                (
                    Self::Unary { op: ox, expr: ex },
                    Self::Unary { op: oy, expr: ey },
                ) => {
                    if ox != oy {
                        return false;
                    }
                    stack.push((ex, ey));
                }
                (Self::Delete(ex), Self::Delete(ey)) => {
                    stack.push((ex, ey));
                }
                (
                    Self::Binary {
                        op: ox,
                        lhs: lx,
                        rhs: rx,
                    },
                    Self::Binary {
                        op: oy,
                        lhs: ly,
                        rhs: ry,
                    },
                ) => {
                    if ox != oy {
                        return false;
                    }
                    stack.push((rx, ry));
                    stack.push((lx, ly));
                }
                (
                    Self::IsType { expr: ex, ty: ty_x },
                    Self::IsType { expr: ey, ty: ty_y },
                )
                | (
                    Self::AsType { expr: ex, ty: ty_x },
                    Self::AsType { expr: ey, ty: ty_y },
                )
                | (
                    Self::Coerce { ty: ty_x, expr: ex },
                    Self::Coerce { ty: ty_y, expr: ey },
                ) => {
                    if ty_x != ty_y {
                        return false;
                    }
                    stack.push((ex, ey));
                }
                (
                    Self::IsLate { lhs: lx, rhs: rx },
                    Self::IsLate { lhs: ly, rhs: ry },
                )
                | (
                    Self::AsLate { lhs: lx, rhs: rx },
                    Self::AsLate { lhs: ly, rhs: ry },
                ) => {
                    stack.push((rx, ry));
                    stack.push((lx, ly));
                }
                (
                    Self::Ternary {
                        cond: cx,
                        then_expr: tx,
                        else_expr: ex,
                    },
                    Self::Ternary {
                        cond: cy,
                        then_expr: ty,
                        else_expr: ey,
                    },
                ) => {
                    stack.push((ex, ey));
                    stack.push((tx, ty));
                    stack.push((cx, cy));
                }
                (
                    Self::Assign {
                        op: ox,
                        target: tx,
                        value: vx,
                    },
                    Self::Assign {
                        op: oy,
                        target: ty,
                        value: vy,
                    },
                ) => {
                    if ox != oy {
                        return false;
                    }
                    stack.push((vx, vy));
                    stack.push((tx, ty));
                }
                (
                    Self::Intrinsic {
                        kind: kx,
                        args: ax,
                    },
                    Self::Intrinsic {
                        kind: ky,
                        args: ay,
                    },
                ) => {
                    if kx != ky || ax.len() != ay.len() {
                        return false;
                    }
                    for (ix, iy) in ax.iter().zip(ay.iter()) {
                        stack.push((ix, iy));
                    }
                }
                _ => return false,
            }
        }
        true
    }
}
