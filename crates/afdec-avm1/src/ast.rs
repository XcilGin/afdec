//! Unified bidirectional `Afdec-AS2` Abstract Syntax Tree and `raw_actions` inline assembly IR.
//!
//! Represents clean ActionScript 1/2 alongside bijective disambiguation anchors:
//! - `@fn2(preload: [...], suppress: [...], regs: K)` for exact `ActionDefineFunction2` headers
//! - `@reg(n)` for exact register variable bindings and register expressions
//! - Backtick-escaped identifiers preserving lossless `Avm1String` raw wire bytes (GBK/control chars)
//! - `on(...)` and `onClipEvent(...)` event handler wrappers
//! - `raw_actions(stack_in: M, stack_out: N) { ... }` fault-tolerant local isolation blocks

use crate::action::{Function2Flags, ImplicitVar, TryCatchTarget};
use crate::string::Avm1String;
use afdec_core::SourceSpan;

/// Lossless identifier wrapping [`Avm1String`] plus source span.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Ident {
    pub raw: Avm1String,
    pub span: SourceSpan,
}

impl Ident {
    #[inline]
    pub fn new(raw: impl Into<Avm1String>, span: SourceSpan) -> Self {
        Self {
            raw: raw.into(),
            span,
        }
    }

    #[inline]
    pub fn synthetic(name: impl Into<Avm1String>) -> Self {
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

/// Top-level `Afdec-AS2` compilation unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct As2Program {
    pub items: Vec<As2Item>,
}

/// Top-level item inside an `Afdec-AS2` source unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum As2Item {
    Stmt(Stmt),
    EventHandler(EventHandlerDecl),
    Class(ClassDecl),
    Interface(InterfaceDecl),
}

/// Event trigger specification for `on(...)` (button) or `onClipEvent(...)` (MovieClip).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EventTrigger {
    /// `on(press, release, keyPress "<Space>") { ... }`
    ButtonCond(Vec<EventSpec>),
    /// `onClipEvent(load, enterFrame) { ... }`
    ClipEvent(Vec<EventSpec>),
}

/// Single event specifier inside `on(...)` or `onClipEvent(...)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EventSpec {
    Named(String),
    KeyPress(u8),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventHandlerDecl {
    pub trigger: EventTrigger,
    pub body: Vec<Stmt>,
    pub span: SourceSpan,
}

/// AS2 class declaration (`class pkg.Hero extends pkg.Actor implements IFighter { ... }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassDecl {
    pub is_dynamic: bool,
    pub is_intrinsic: bool,
    pub name: Vec<Ident>,
    pub extends: Option<Vec<Ident>>,
    pub implements: Vec<Vec<Ident>>,
    pub members: Vec<ClassMember>,
    pub span: SourceSpan,
}

/// AS2 interface declaration (`interface pkg.IFighter extends IBase { ... }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceDecl {
    pub name: Vec<Ident>,
    pub extends: Option<Vec<Ident>>,
    pub methods: Vec<InterfaceMethodSig>,
    pub span: SourceSpan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceMethodSig {
    pub name: Ident,
    pub params: Vec<ParamDecl>,
    pub return_type: Option<Vec<Ident>>,
    pub span: SourceSpan,
}

/// Visibility modifier in AS2 classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemberVisibility {
    #[default]
    Default,
    Public,
    Private,
}

/// Member inside an AS2 [`ClassDecl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassMember {
    Field {
        visibility: MemberVisibility,
        is_static: bool,
        name: Ident,
        ty: Option<Vec<Ident>>,
        init: Option<Expr>,
        span: SourceSpan,
    },
    Method {
        visibility: MemberVisibility,
        is_static: bool,
        kind: MethodKind,
        decl: FnDecl,
        span: SourceSpan,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MethodKind {
    #[default]
    Normal,
    Get,
    Set,
}

/// Explicit `@fn2(preload: [...], suppress: [...], regs: K)` bijective header anchor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fn2Annotation {
    pub preload: Vec<ImplicitVar>,
    pub suppress: Vec<ImplicitVar>,
    pub regs: u8,
    pub reserved_hi: u8,
}

impl Fn2Annotation {
    pub fn from_flags(flags: Function2Flags, regs: u8) -> Self {
        Self {
            preload: flags.preload_bindings().into_iter().map(|(_, v)| v).collect(),
            suppress: flags.suppressed_vars().into_iter().collect(),
            regs,
            reserved_hi: flags.reserved_hi,
        }
    }

    pub fn to_flags(&self) -> Function2Flags {
        let mut f = Function2Flags {
            reserved_hi: self.reserved_hi,
            ..Function2Flags::default()
        };
        for &v in &self.preload {
            match v {
                ImplicitVar::This => f.preload_this = true,
                ImplicitVar::Arguments => f.preload_arguments = true,
                ImplicitVar::Super => f.preload_super = true,
                ImplicitVar::Root => f.preload_root = true,
                ImplicitVar::Parent => f.preload_parent = true,
                ImplicitVar::Global => f.preload_global = true,
            }
        }
        for &v in &self.suppress {
            match v {
                ImplicitVar::This => f.suppress_this = true,
                ImplicitVar::Arguments => f.suppress_arguments = true,
                ImplicitVar::Super => f.suppress_super = true,
                ImplicitVar::Root | ImplicitVar::Parent | ImplicitVar::Global => {}
            }
        }
        f
    }
}

/// Function parameter with optional `@reg(n)` binding and optional `:Type` annotation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDecl {
    pub reg: Option<u8>,
    pub name: Ident,
    pub ty: Option<Vec<Ident>>,
}

/// Function declaration or expression body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnDecl {
    pub name: Option<Ident>,
    pub params: Vec<ParamDecl>,
    pub return_type: Option<Vec<Ident>>,
    pub fn2: Option<Fn2Annotation>,
    pub body: Vec<Stmt>,
    pub span: SourceSpan,
}

/// Local variable declarator inside a `var` statement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarDeclarator {
    pub reg: Option<u8>,
    pub name: Ident,
    pub ty: Option<Vec<Ident>>,
    pub init: Option<Expr>,
}

/// `switch` case arm (`case expr:` or `default:`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchCase {
    /// `None` represents `default:`.
    pub test: Option<Expr>,
    pub body: Vec<Stmt>,
}

/// `catch ([@reg(n)] e[:Type]) { ... }` clause inside `try`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatchClause {
    pub reg: Option<u8>,
    pub name: Ident,
    pub ty: Option<Vec<Ident>>,
    pub body: Vec<Stmt>,
}

/// `for (var k in obj)` or `for (lhs in obj)` binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForInBinding {
    Var {
        reg: Option<u8>,
        name: Ident,
        ty: Option<Vec<Ident>>,
    },
    Target(Expr),
}

/// `for (init; cond; update)` initializer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForInit {
    Var(Vec<VarDeclarator>),
    Expr(Expr),
}

/// `Afdec-AS2` statement AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stmt {
    Empty,
    Block(Vec<Stmt>),
    Var(Vec<VarDeclarator>),
    Expr(Expr),
    Function(FnDecl),
    If {
        cond: Expr,
        then_branch: Box<Stmt>,
        else_branch: Option<Box<Stmt>>,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
    },
    DoWhile {
        body: Box<Stmt>,
        cond: Expr,
    },
    For {
        init: Option<ForInit>,
        cond: Option<Expr>,
        update: Option<Expr>,
        body: Box<Stmt>,
    },
    ForIn {
        binding: ForInBinding,
        object: Expr,
        body: Box<Stmt>,
    },
    Switch {
        discriminant: Expr,
        cases: Vec<SwitchCase>,
    },
    Break,
    Continue,
    BreakLabel(Ident),
    ContinueLabel(Ident),
    Labeled {
        label: Ident,
        stmt: Box<Stmt>,
    },
    Return(Option<Expr>),
    Throw(Expr),
    Try {
        try_body: Vec<Stmt>,
        catch_clause: Option<CatchClause>,
        finally_body: Option<Vec<Stmt>>,
    },
    With {
        object: Expr,
        body: Vec<Stmt>,
    },
    TellTarget {
        target: Expr,
        body: Vec<Stmt>,
    },
    IfFrameLoaded {
        frame: Expr,
        body: Vec<Stmt>,
    },
    /// Fault-tolerant localized inline AVM1 assembly block for irreducible obfuscated regions.
    RawActions(RawActionsBlock),
}

/// Number literal stored losslessly as either exact `i32`, `f32`, or canonical IEEE-754 `f64` bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumberLit {
    Int(i32),
    Float32(u32),
    Double(u64),
}

impl NumberLit {
    #[inline]
    pub fn from_f64(v: f64) -> Self {
        Self::Double(v.to_bits())
    }
}

/// Key inside an object literal `{ k: v }`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectKey {
    Ident(Ident),
    String(Avm1String),
    Number(NumberLit),
}

/// Unary operators in `Afdec-AS2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Pos,
    Not,
    BitNot,
    TypeOf,
    Delete,
    Void,
}

/// Pre/post increment/decrement operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UpdateOp {
    Inc,
    Dec,
}

/// Binary operators in `Afdec-AS2` (covering SWF 4 string/legacy ops and SWF 5–8+ ECMA ops).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    StringAdd, // AS1 `add`
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    StringEq, // AS1 `eq`
    StringNe, // AS1 `ne`
    StringLt, // AS1 `lt`
    StringGt, // AS1 `gt`
    LogicalAnd,
    LogicalOr,
    InstanceOf,
}

/// Assignment operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    ModAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
    ShlAssign,
    ShrAssign,
    UShrAssign,
    LogicalAndAssign,
    LogicalOrAssign,
}

/// `Afdec-AS2` expression AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Null,
    Undefined,
    Bool(bool),
    Number(NumberLit),
    String(Avm1String),
    Ident(Ident),
    /// Explicit register reference `@reg(n)`.
    Register(u8),
    This,
    Super,
    Array(Vec<Expr>),
    Object(Vec<(ObjectKey, Expr)>),
    Member {
        object: Box<Expr>,
        property: Ident,
    },
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    New {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Update {
        op: UpdateOp,
        prefix: bool,
        target: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Conditional {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Function(Box<FnDecl>),
    /// Comma sequence expression (`a, b, c`).
    Seq(Vec<Expr>),
    /// Inline `raw_actions(stack_in: M, stack_out: N) { ... }` expression.
    RawActions(RawActionsBlock),
}

// ============================================================================
// Inline `raw_actions` Assembly Block IR
// ============================================================================

/// Fault-tolerant localized inline AVM1 assembly block (`raw_actions(stack_in: M, stack_out: N) { ... }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawActionsBlock {
    pub stack_in: u16,
    pub stack_out: u16,
    pub items: Vec<RawActionItem>,
}

/// Symbolic value inside a `raw_actions` `Push` instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawPushOperand {
    String(Avm1String),
    Float32(u32),
    Null,
    Undefined,
    Register(u8),
    Boolean(bool),
    Double(u64),
    Int(i32),
    Constant8(u8),
    Constant16(u16),
}

/// Symbolic item inside a [`RawActionsBlock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawActionItem {
    Label(String),
    /// Standard no-operand action (`Add2`, `GetMember`, `Return`, `Pop`, `Call`, etc.).
    Simple(String),
    Push(Vec<RawPushOperand>),
    Jump(String),
    If(String),
    StoreRegister(u8),
    GotoFrame(u16),
    GetUrl {
        url: Avm1String,
        target: Avm1String,
    },
    GetUrl2(u8),
    WaitForFrame {
        frame: u16,
        skip_count: u8,
    },
    WaitForFrame2(u8),
    SetTarget(Avm1String),
    GotoLabel(Avm1String),
    GotoFrame2 {
        flags: u8,
        scene_bias: Option<u16>,
    },
    StrictMode(u8),
    ConstantPool(Vec<Avm1String>),
    With(Vec<RawActionItem>),
    DefineFunction {
        name: Avm1String,
        params: Vec<Avm1String>,
        body: Vec<RawActionItem>,
    },
    DefineFunction2 {
        name: Avm1String,
        register_count: u8,
        flags: u16,
        params: Vec<(u8, Avm1String)>,
        body: Vec<RawActionItem>,
    },
    Try {
        reserved_flags: u8,
        catch_target: TryCatchTarget,
        try_body: Vec<RawActionItem>,
        catch_body: Option<Vec<RawActionItem>>,
        finally_body: Option<Vec<RawActionItem>>,
    },
    RawOp {
        opcode: u8,
        payload: Vec<u8>,
    },
}
