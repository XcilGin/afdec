//! Complete strongly-typed AVM2 bytecode instruction decoder, encoder, and symbolic relocator.
//!
//! Covers all ~160 standard AVM2 opcodes, Alchemy domain-memory opcodes (`li8..sf64`, `sxi1..sxi16`),
//! `applytype`, float/SIMD opcodes, and debug opcodes.
//!
//! # Branch Offset Base Invariant
//! - Regular branches (`jump`, `ifnlt`..`ifstrictne`): `s24` delta is relative to **`instr_end`**
//!   (start of the following instruction, i.e. `instr_start + 4`).
//! - `lookupswitch (0x1B)`: BOTH `default_offset` AND every entry of `case_offsets` are `s24` deltas
//!   relative to **`instr_start`** (the byte offset of the `0x1B` opcode itself).

use crate::error::AbcError;
use crate::io::{encoded_s32_len, encoded_u32_len, AbcReader, AbcWriter};
use crate::pool::{ConstantKind, PoolReachability, PoolRemap};
use crate::types::ExceptionInfo;
use rustc_hash::FxHashMap;

/// Strongly-typed AVM2 bytecode instruction covering the full `avmplus` opcode table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avm2Op {
    // 0x01..=0x0B
    Bkpt,
    Nop,
    Throw,
    GetSuper(u32),
    SetSuper(u32),
    Dxns(u32),
    DxnsLate,
    Kill(u32),
    Label,
    Lf32x4,
    Sf32x4,

    // 0x0C..=0x1A: Branches (s24 relative to instr_end)
    IfNlt(i32),
    IfNle(i32),
    IfNgt(i32),
    IfNge(i32),
    Jump(i32),
    IfTrue(i32),
    IfFalse(i32),
    IfEq(i32),
    IfNe(i32),
    IfLt(i32),
    IfLe(i32),
    IfGt(i32),
    IfGe(i32),
    IfStrictEq(i32),
    IfStrictNe(i32),

    // 0x1B: LookupSwitch (s24 deltas relative to instr_start!)
    LookupSwitch {
        default_offset: i32,
        case_offsets: Vec<i32>,
    },

    // 0x1C..=0x32: Scope, iteration, literals, stack
    PushWith,
    PopScope,
    NextName,
    HasNext,
    PushNull,
    PushUndefined,
    PushFloat(u32),
    NextValue,
    PushByte(i8),
    /// Variable-length `s32` immediate (preserving exact wire `i32` value).
    PushShort(i32),
    PushTrue,
    PushFalse,
    PushNan,
    Pop,
    Dup,
    Swap,
    PushString(u32),
    PushInt(u32),
    PushUint(u32),
    PushDouble(u32),
    PushScope,
    PushNamespace(u32),
    HasNext2 {
        object_reg: u32,
        index_reg: u32,
    },

    // 0x35..=0x3E: Alchemy fast memory loads/stores
    Li8,
    Li16,
    Li32,
    Lf32,
    Lf64,
    Si8,
    Si16,
    Si32,
    Sf32,
    Sf64,

    // 0x40..=0x4F: Calls, closures, returns
    NewFunction(u32),
    Call(u32),
    Construct(u32),
    CallMethod {
        disp_id: u32,
        arg_count: u32,
    },
    CallStatic {
        method: u32,
        arg_count: u32,
    },
    CallSuper {
        multiname: u32,
        arg_count: u32,
    },
    CallProperty {
        multiname: u32,
        arg_count: u32,
    },
    ReturnVoid,
    ReturnValue,
    ConstructSuper(u32),
    ConstructProp {
        multiname: u32,
        arg_count: u32,
    },
    CallSuperId,
    CallPropLex {
        multiname: u32,
        arg_count: u32,
    },
    CallInterface {
        method: u32,
        arg_count: u32,
    },
    CallSuperVoid {
        multiname: u32,
        arg_count: u32,
    },
    CallPropVoid {
        multiname: u32,
        arg_count: u32,
    },

    // 0x50..=0x5A: Sign extension, parameterized type, object/class/catch construction
    Sxi1,
    Sxi8,
    Sxi16,
    ApplyType(u32),
    NewObject(u32),
    NewArray(u32),
    NewActivation,
    NewClass(u32),
    GetDescendants(u32),
    NewCatch(u32),

    // 0x5B..=0x6F: Lexical lookup, properties, locals, scopes, slots
    FindPropGlobalStrict(u32),
    FindPropGlobal(u32),
    FindPropStrict(u32),
    FindProperty(u32),
    FindDef(u32),
    GetLex(u32),
    SetProperty(u32),
    GetLocal(u32),
    SetLocal(u32),
    GetGlobalScope,
    /// Note: operand is a 1-byte `u8` local scope index (NOT `u30`).
    GetScopeObject(u8),
    GetProperty(u32),
    GetOuterScope(u32),
    InitProperty(u32),
    DeleteProperty(u32),
    GetSlot(u32),
    SetSlot(u32),
    GetGlobalSlot(u32),
    SetGlobalSlot(u32),

    // 0x70..=0x89: Conversions and coercions
    ConvertS,
    EscXElem,
    EscXAttr,
    ConvertI,
    ConvertU,
    ConvertD,
    ConvertB,
    ConvertO,
    CheckFilter,
    ConvertF,
    Unplus,
    ConvertF4,
    Coerce(u32),
    CoerceB,
    CoerceA,
    CoerceI,
    CoerceD,
    CoerceS,
    AsType(u32),
    AsTypeLate,
    CoerceU,
    CoerceO,

    // 0x90..=0xB4: Unary, arithmetic, bitwise, relational, type tests
    Negate,
    Increment,
    IncLocal(u32),
    Decrement,
    DecLocal(u32),
    TypeOf,
    Not,
    BitNot,
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,
    LShift,
    RShift,
    URShift,
    BitAnd,
    BitOr,
    BitXor,
    Equals,
    StrictEquals,
    LessThan,
    LessEquals,
    GreaterThan,
    GreaterEquals,
    InstanceOf,
    IsType(u32),
    IsTypeLate,
    In,

    // 0xC0..=0xC7: Fast integer arithmetic
    IncrementI,
    DecrementI,
    IncLocalI(u32),
    DecLocalI(u32),
    NegateI,
    AddI,
    SubtractI,
    MultiplyI,

    // 0xD0..=0xD7: Short local register accessors
    GetLocal0,
    GetLocal1,
    GetLocal2,
    GetLocal3,
    SetLocal0,
    SetLocal1,
    SetLocal2,
    SetLocal3,

    // 0xEF..=0xF3: Debug & profiling
    Debug {
        debug_type: u8,
        name: u32,
        reg: u8,
        extra: u32,
    },
    DebugLine(u32),
    DebugFile(u32),
    BkptLine(u32),
    Timestamp,
}

impl Avm2Op {
    /// Returns the 1-byte wire opcode number.
    pub const fn opcode_byte(&self) -> u8 {
        match self {
            Self::Bkpt => 0x01,
            Self::Nop => 0x02,
            Self::Throw => 0x03,
            Self::GetSuper(_) => 0x04,
            Self::SetSuper(_) => 0x05,
            Self::Dxns(_) => 0x06,
            Self::DxnsLate => 0x07,
            Self::Kill(_) => 0x08,
            Self::Label => 0x09,
            Self::Lf32x4 => 0x0A,
            Self::Sf32x4 => 0x0B,
            Self::IfNlt(_) => 0x0C,
            Self::IfNle(_) => 0x0D,
            Self::IfNgt(_) => 0x0E,
            Self::IfNge(_) => 0x0F,
            Self::Jump(_) => 0x10,
            Self::IfTrue(_) => 0x11,
            Self::IfFalse(_) => 0x12,
            Self::IfEq(_) => 0x13,
            Self::IfNe(_) => 0x14,
            Self::IfLt(_) => 0x15,
            Self::IfLe(_) => 0x16,
            Self::IfGt(_) => 0x17,
            Self::IfGe(_) => 0x18,
            Self::IfStrictEq(_) => 0x19,
            Self::IfStrictNe(_) => 0x1A,
            Self::LookupSwitch { .. } => 0x1B,
            Self::PushWith => 0x1C,
            Self::PopScope => 0x1D,
            Self::NextName => 0x1E,
            Self::HasNext => 0x1F,
            Self::PushNull => 0x20,
            Self::PushUndefined => 0x21,
            Self::PushFloat(_) => 0x22,
            Self::NextValue => 0x23,
            Self::PushByte(_) => 0x24,
            Self::PushShort(_) => 0x25,
            Self::PushTrue => 0x26,
            Self::PushFalse => 0x27,
            Self::PushNan => 0x28,
            Self::Pop => 0x29,
            Self::Dup => 0x2A,
            Self::Swap => 0x2B,
            Self::PushString(_) => 0x2C,
            Self::PushInt(_) => 0x2D,
            Self::PushUint(_) => 0x2E,
            Self::PushDouble(_) => 0x2F,
            Self::PushScope => 0x30,
            Self::PushNamespace(_) => 0x31,
            Self::HasNext2 { .. } => 0x32,
            Self::Li8 => 0x35,
            Self::Li16 => 0x36,
            Self::Li32 => 0x37,
            Self::Lf32 => 0x38,
            Self::Lf64 => 0x39,
            Self::Si8 => 0x3A,
            Self::Si16 => 0x3B,
            Self::Si32 => 0x3C,
            Self::Sf32 => 0x3D,
            Self::Sf64 => 0x3E,
            Self::NewFunction(_) => 0x40,
            Self::Call(_) => 0x41,
            Self::Construct(_) => 0x42,
            Self::CallMethod { .. } => 0x43,
            Self::CallStatic { .. } => 0x44,
            Self::CallSuper { .. } => 0x45,
            Self::CallProperty { .. } => 0x46,
            Self::ReturnVoid => 0x47,
            Self::ReturnValue => 0x48,
            Self::ConstructSuper(_) => 0x49,
            Self::ConstructProp { .. } => 0x4A,
            Self::CallSuperId => 0x4B,
            Self::CallPropLex { .. } => 0x4C,
            Self::CallInterface { .. } => 0x4D,
            Self::CallSuperVoid { .. } => 0x4E,
            Self::CallPropVoid { .. } => 0x4F,
            Self::Sxi1 => 0x50,
            Self::Sxi8 => 0x51,
            Self::Sxi16 => 0x52,
            Self::ApplyType(_) => 0x53,
            Self::NewObject(_) => 0x55,
            Self::NewArray(_) => 0x56,
            Self::NewActivation => 0x57,
            Self::NewClass(_) => 0x58,
            Self::GetDescendants(_) => 0x59,
            Self::NewCatch(_) => 0x5A,
            Self::FindPropGlobalStrict(_) => 0x5B,
            Self::FindPropGlobal(_) => 0x5C,
            Self::FindPropStrict(_) => 0x5D,
            Self::FindProperty(_) => 0x5E,
            Self::FindDef(_) => 0x5F,
            Self::GetLex(_) => 0x60,
            Self::SetProperty(_) => 0x61,
            Self::GetLocal(_) => 0x62,
            Self::SetLocal(_) => 0x63,
            Self::GetGlobalScope => 0x64,
            Self::GetScopeObject(_) => 0x65,
            Self::GetProperty(_) => 0x66,
            Self::GetOuterScope(_) => 0x67,
            Self::InitProperty(_) => 0x68,
            Self::DeleteProperty(_) => 0x6A,
            Self::GetSlot(_) => 0x6C,
            Self::SetSlot(_) => 0x6D,
            Self::GetGlobalSlot(_) => 0x6E,
            Self::SetGlobalSlot(_) => 0x6F,
            Self::ConvertS => 0x70,
            Self::EscXElem => 0x71,
            Self::EscXAttr => 0x72,
            Self::ConvertI => 0x73,
            Self::ConvertU => 0x74,
            Self::ConvertD => 0x75,
            Self::ConvertB => 0x76,
            Self::ConvertO => 0x77,
            Self::CheckFilter => 0x78,
            Self::ConvertF => 0x79,
            Self::Unplus => 0x7A,
            Self::ConvertF4 => 0x7B,
            Self::Coerce(_) => 0x80,
            Self::CoerceB => 0x81,
            Self::CoerceA => 0x82,
            Self::CoerceI => 0x83,
            Self::CoerceD => 0x84,
            Self::CoerceS => 0x85,
            Self::AsType(_) => 0x86,
            Self::AsTypeLate => 0x87,
            Self::CoerceU => 0x88,
            Self::CoerceO => 0x89,
            Self::Negate => 0x90,
            Self::Increment => 0x91,
            Self::IncLocal(_) => 0x92,
            Self::Decrement => 0x93,
            Self::DecLocal(_) => 0x94,
            Self::TypeOf => 0x95,
            Self::Not => 0x96,
            Self::BitNot => 0x97,
            Self::Add => 0xA0,
            Self::Subtract => 0xA1,
            Self::Multiply => 0xA2,
            Self::Divide => 0xA3,
            Self::Modulo => 0xA4,
            Self::LShift => 0xA5,
            Self::RShift => 0xA6,
            Self::URShift => 0xA7,
            Self::BitAnd => 0xA8,
            Self::BitOr => 0xA9,
            Self::BitXor => 0xAA,
            Self::Equals => 0xAB,
            Self::StrictEquals => 0xAC,
            Self::LessThan => 0xAD,
            Self::LessEquals => 0xAE,
            Self::GreaterThan => 0xAF,
            Self::GreaterEquals => 0xB0,
            Self::InstanceOf => 0xB1,
            Self::IsType(_) => 0xB2,
            Self::IsTypeLate => 0xB3,
            Self::In => 0xB4,
            Self::IncrementI => 0xC0,
            Self::DecrementI => 0xC1,
            Self::IncLocalI(_) => 0xC2,
            Self::DecLocalI(_) => 0xC3,
            Self::NegateI => 0xC4,
            Self::AddI => 0xC5,
            Self::SubtractI => 0xC6,
            Self::MultiplyI => 0xC7,
            Self::GetLocal0 => 0xD0,
            Self::GetLocal1 => 0xD1,
            Self::GetLocal2 => 0xD2,
            Self::GetLocal3 => 0xD3,
            Self::SetLocal0 => 0xD4,
            Self::SetLocal1 => 0xD5,
            Self::SetLocal2 => 0xD6,
            Self::SetLocal3 => 0xD7,
            Self::Debug { .. } => 0xEF,
            Self::DebugLine(_) => 0xF0,
            Self::DebugFile(_) => 0xF1,
            Self::BkptLine(_) => 0xF2,
            Self::Timestamp => 0xF3,
        }
    }

    /// Exact canonical encoded byte length of this instruction.
    pub fn encoded_len(&self) -> u32 {
        match self {
            // 0-operand ops (1 byte)
            Self::Bkpt
            | Self::Nop
            | Self::Throw
            | Self::DxnsLate
            | Self::Label
            | Self::Lf32x4
            | Self::Sf32x4
            | Self::PushWith
            | Self::PopScope
            | Self::NextName
            | Self::HasNext
            | Self::PushNull
            | Self::PushUndefined
            | Self::NextValue
            | Self::PushTrue
            | Self::PushFalse
            | Self::PushNan
            | Self::Pop
            | Self::Dup
            | Self::Swap
            | Self::PushScope
            | Self::Li8
            | Self::Li16
            | Self::Li32
            | Self::Lf32
            | Self::Lf64
            | Self::Si8
            | Self::Si16
            | Self::Si32
            | Self::Sf32
            | Self::Sf64
            | Self::ReturnVoid
            | Self::ReturnValue
            | Self::CallSuperId
            | Self::Sxi1
            | Self::Sxi8
            | Self::Sxi16
            | Self::NewActivation
            | Self::GetGlobalScope
            | Self::ConvertS
            | Self::EscXElem
            | Self::EscXAttr
            | Self::ConvertI
            | Self::ConvertU
            | Self::ConvertD
            | Self::ConvertB
            | Self::ConvertO
            | Self::CheckFilter
            | Self::ConvertF
            | Self::Unplus
            | Self::ConvertF4
            | Self::CoerceB
            | Self::CoerceA
            | Self::CoerceI
            | Self::CoerceD
            | Self::CoerceS
            | Self::AsTypeLate
            | Self::CoerceU
            | Self::CoerceO
            | Self::Negate
            | Self::Increment
            | Self::Decrement
            | Self::TypeOf
            | Self::Not
            | Self::BitNot
            | Self::Add
            | Self::Subtract
            | Self::Multiply
            | Self::Divide
            | Self::Modulo
            | Self::LShift
            | Self::RShift
            | Self::URShift
            | Self::BitAnd
            | Self::BitOr
            | Self::BitXor
            | Self::Equals
            | Self::StrictEquals
            | Self::LessThan
            | Self::LessEquals
            | Self::GreaterThan
            | Self::GreaterEquals
            | Self::InstanceOf
            | Self::IsTypeLate
            | Self::In
            | Self::IncrementI
            | Self::DecrementI
            | Self::NegateI
            | Self::AddI
            | Self::SubtractI
            | Self::MultiplyI
            | Self::GetLocal0
            | Self::GetLocal1
            | Self::GetLocal2
            | Self::GetLocal3
            | Self::SetLocal0
            | Self::SetLocal1
            | Self::SetLocal2
            | Self::SetLocal3
            | Self::Timestamp => 1,

            // 1-byte immediate (2 bytes)
            Self::PushByte(_) | Self::GetScopeObject(_) => 2,

            // s24 branch immediate (4 bytes)
            Self::IfNlt(_)
            | Self::IfNle(_)
            | Self::IfNgt(_)
            | Self::IfNge(_)
            | Self::Jump(_)
            | Self::IfTrue(_)
            | Self::IfFalse(_)
            | Self::IfEq(_)
            | Self::IfNe(_)
            | Self::IfLt(_)
            | Self::IfLe(_)
            | Self::IfGt(_)
            | Self::IfGe(_)
            | Self::IfStrictEq(_)
            | Self::IfStrictNe(_) => 4,

            // PushShort (s32 varlen)
            Self::PushShort(v) => 1 + encoded_s32_len(*v),

            // Single u30 operand
            Self::GetSuper(a)
            | Self::SetSuper(a)
            | Self::Dxns(a)
            | Self::Kill(a)
            | Self::PushFloat(a)
            | Self::PushString(a)
            | Self::PushInt(a)
            | Self::PushUint(a)
            | Self::PushDouble(a)
            | Self::PushNamespace(a)
            | Self::NewFunction(a)
            | Self::Call(a)
            | Self::Construct(a)
            | Self::ConstructSuper(a)
            | Self::ApplyType(a)
            | Self::NewObject(a)
            | Self::NewArray(a)
            | Self::NewClass(a)
            | Self::GetDescendants(a)
            | Self::NewCatch(a)
            | Self::FindPropGlobalStrict(a)
            | Self::FindPropGlobal(a)
            | Self::FindPropStrict(a)
            | Self::FindProperty(a)
            | Self::FindDef(a)
            | Self::GetLex(a)
            | Self::SetProperty(a)
            | Self::GetLocal(a)
            | Self::SetLocal(a)
            | Self::GetProperty(a)
            | Self::GetOuterScope(a)
            | Self::InitProperty(a)
            | Self::DeleteProperty(a)
            | Self::GetSlot(a)
            | Self::SetSlot(a)
            | Self::GetGlobalSlot(a)
            | Self::SetGlobalSlot(a)
            | Self::Coerce(a)
            | Self::AsType(a)
            | Self::IncLocal(a)
            | Self::DecLocal(a)
            | Self::IsType(a)
            | Self::IncLocalI(a)
            | Self::DecLocalI(a)
            | Self::DebugLine(a)
            | Self::DebugFile(a)
            | Self::BkptLine(a) => 1 + encoded_u32_len(*a),

            // Two u30 operands
            Self::HasNext2 {
                object_reg: a,
                index_reg: b,
            }
            | Self::CallMethod {
                disp_id: a,
                arg_count: b,
            }
            | Self::CallStatic {
                method: a,
                arg_count: b,
            }
            | Self::CallSuper {
                multiname: a,
                arg_count: b,
            }
            | Self::CallProperty {
                multiname: a,
                arg_count: b,
            }
            | Self::ConstructProp {
                multiname: a,
                arg_count: b,
            }
            | Self::CallPropLex {
                multiname: a,
                arg_count: b,
            }
            | Self::CallInterface {
                method: a,
                arg_count: b,
            }
            | Self::CallSuperVoid {
                multiname: a,
                arg_count: b,
            }
            | Self::CallPropVoid {
                multiname: a,
                arg_count: b,
            } => 1 + encoded_u32_len(*a) + encoded_u32_len(*b),

            // Debug (u8, u30, u8, u30)
            Self::Debug { name, extra, .. } => {
                3 + encoded_u32_len(*name) + encoded_u32_len(*extra)
            }

            // LookupSwitch (1 + 3 + u30(cases.len() - 1) + 3 * cases.len())
            Self::LookupSwitch { case_offsets, .. } => {
                let case_max = case_offsets.len().saturating_sub(1) as u32;
                4 + encoded_u32_len(case_max) + 3 * (case_offsets.len() as u32)
            }
        }
    }

    /// Returns `true` if this instruction can throw a catchable AS3 exception at runtime.
    pub const fn can_throw(&self) -> bool {
        !matches!(
            self,
            Self::Bkpt
                | Self::Nop
                | Self::Label
                | Self::Jump(_)
                | Self::IfTrue(_)
                | Self::IfFalse(_)
                | Self::IfStrictEq(_)
                | Self::IfStrictNe(_)
                | Self::PopScope
                | Self::PushNull
                | Self::PushUndefined
                | Self::PushFloat(_)
                | Self::PushByte(_)
                | Self::PushShort(_)
                | Self::PushTrue
                | Self::PushFalse
                | Self::PushNan
                | Self::Pop
                | Self::Dup
                | Self::Swap
                | Self::PushString(_)
                | Self::PushInt(_)
                | Self::PushUint(_)
                | Self::PushDouble(_)
                | Self::PushNamespace(_)
                | Self::NewFunction(_)
                | Self::ReturnVoid
                | Self::NewActivation
                | Self::NewCatch(_)
                | Self::GetLocal(_)
                | Self::SetLocal(_)
                | Self::Kill(_)
                | Self::GetGlobalScope
                | Self::GetScopeObject(_)
                | Self::GetOuterScope(_)
                | Self::ConvertB
                | Self::CoerceB
                | Self::CoerceA
                | Self::CoerceO
                | Self::TypeOf
                | Self::Not
                | Self::StrictEquals
                | Self::GetLocal0
                | Self::GetLocal1
                | Self::GetLocal2
                | Self::GetLocal3
                | Self::SetLocal0
                | Self::SetLocal1
                | Self::SetLocal2
                | Self::SetLocal3
                | Self::Debug { .. }
                | Self::DebugLine(_)
                | Self::DebugFile(_)
                | Self::BkptLine(_)
                | Self::Timestamp
        )
    }

    /// If this is a regular single-target branch (`0x0C..=0x1A`), returns its signed `s24` delta.
    #[inline]
    pub const fn branch_delta(&self) -> Option<i32> {
        match *self {
            Self::IfNlt(d)
            | Self::IfNle(d)
            | Self::IfNgt(d)
            | Self::IfNge(d)
            | Self::Jump(d)
            | Self::IfTrue(d)
            | Self::IfFalse(d)
            | Self::IfEq(d)
            | Self::IfNe(d)
            | Self::IfLt(d)
            | Self::IfLe(d)
            | Self::IfGt(d)
            | Self::IfGe(d)
            | Self::IfStrictEq(d)
            | Self::IfStrictNe(d) => Some(d),
            _ => None,
        }
    }

    /// Returns `true` if this is a conditional branch (`if*`, excluding unconditional `jump`).
    #[inline]
    pub const fn is_conditional_branch(&self) -> bool {
        matches!(
            self,
            Self::IfNlt(_)
                | Self::IfNle(_)
                | Self::IfNgt(_)
                | Self::IfNge(_)
                | Self::IfTrue(_)
                | Self::IfFalse(_)
                | Self::IfEq(_)
                | Self::IfNe(_)
                | Self::IfLt(_)
                | Self::IfLe(_)
                | Self::IfGt(_)
                | Self::IfGe(_)
                | Self::IfStrictEq(_)
                | Self::IfStrictNe(_)
        )
    }

    /// Marks all constant pool indices referenced by this instruction into `reach`.
    pub fn mark_pool_refs(&self, reach: &mut PoolReachability) {
        match *self {
            Self::PushInt(idx) => reach.mark_int(idx),
            Self::PushUint(idx) => reach.mark_uint(idx),
            Self::PushDouble(idx) => reach.mark_double(idx),
            Self::PushString(idx) | Self::Dxns(idx) | Self::DebugFile(idx) => {
                reach.mark_string(idx);
            }
            Self::Debug { name, .. } => reach.mark_string(name),
            Self::PushNamespace(idx) => reach.mark_namespace(idx),
            Self::GetSuper(idx)
            | Self::SetSuper(idx)
            | Self::CallSuper { multiname: idx, .. }
            | Self::CallProperty { multiname: idx, .. }
            | Self::ConstructProp { multiname: idx, .. }
            | Self::CallPropLex { multiname: idx, .. }
            | Self::CallSuperVoid { multiname: idx, .. }
            | Self::CallPropVoid { multiname: idx, .. }
            | Self::GetDescendants(idx)
            | Self::FindPropGlobalStrict(idx)
            | Self::FindPropGlobal(idx)
            | Self::FindPropStrict(idx)
            | Self::FindProperty(idx)
            | Self::FindDef(idx)
            | Self::GetLex(idx)
            | Self::SetProperty(idx)
            | Self::GetProperty(idx)
            | Self::InitProperty(idx)
            | Self::DeleteProperty(idx)
            | Self::Coerce(idx)
            | Self::AsType(idx)
            | Self::IsType(idx) => reach.mark_multiname(idx),
            _ => {}
        }
    }

    /// Rewrites all constant pool indices referenced by this instruction using `remap`.
    pub fn remap_pool_refs(&mut self, remap: &PoolRemap) {
        match self {
            Self::PushInt(idx) => *idx = remap.remap_int(*idx),
            Self::PushUint(idx) => *idx = remap.remap_uint(*idx),
            Self::PushDouble(idx) => *idx = remap.remap_double(*idx),
            Self::PushString(idx) | Self::Dxns(idx) | Self::DebugFile(idx) => {
                *idx = remap.remap_string(*idx);
            }
            Self::Debug { name, .. } => *name = remap.remap_string(*name),
            Self::PushNamespace(idx) => *idx = remap.remap_namespace(*idx),
            Self::GetSuper(idx)
            | Self::SetSuper(idx)
            | Self::CallSuper { multiname: idx, .. }
            | Self::CallProperty { multiname: idx, .. }
            | Self::ConstructProp { multiname: idx, .. }
            | Self::CallPropLex { multiname: idx, .. }
            | Self::CallSuperVoid { multiname: idx, .. }
            | Self::CallPropVoid { multiname: idx, .. }
            | Self::GetDescendants(idx)
            | Self::FindPropGlobalStrict(idx)
            | Self::FindPropGlobal(idx)
            | Self::FindPropStrict(idx)
            | Self::FindProperty(idx)
            | Self::FindDef(idx)
            | Self::GetLex(idx)
            | Self::SetProperty(idx)
            | Self::GetProperty(idx)
            | Self::InitProperty(idx)
            | Self::DeleteProperty(idx)
            | Self::Coerce(idx)
            | Self::AsType(idx)
            | Self::IsType(idx) => *idx = remap.remap_multiname(*idx),
            _ => {}
        }
    }

    /// Encodes this instruction to `writer`.
    pub fn write(&self, writer: &mut AbcWriter) -> Result<(), AbcError> {
        writer.write_u8(self.opcode_byte());
        match self {
            Self::Bkpt
            | Self::Nop
            | Self::Throw
            | Self::DxnsLate
            | Self::Label
            | Self::Lf32x4
            | Self::Sf32x4
            | Self::PushWith
            | Self::PopScope
            | Self::NextName
            | Self::HasNext
            | Self::PushNull
            | Self::PushUndefined
            | Self::NextValue
            | Self::PushTrue
            | Self::PushFalse
            | Self::PushNan
            | Self::Pop
            | Self::Dup
            | Self::Swap
            | Self::PushScope
            | Self::Li8
            | Self::Li16
            | Self::Li32
            | Self::Lf32
            | Self::Lf64
            | Self::Si8
            | Self::Si16
            | Self::Si32
            | Self::Sf32
            | Self::Sf64
            | Self::ReturnVoid
            | Self::ReturnValue
            | Self::CallSuperId
            | Self::Sxi1
            | Self::Sxi8
            | Self::Sxi16
            | Self::NewActivation
            | Self::GetGlobalScope
            | Self::ConvertS
            | Self::EscXElem
            | Self::EscXAttr
            | Self::ConvertI
            | Self::ConvertU
            | Self::ConvertD
            | Self::ConvertB
            | Self::ConvertO
            | Self::CheckFilter
            | Self::ConvertF
            | Self::Unplus
            | Self::ConvertF4
            | Self::CoerceB
            | Self::CoerceA
            | Self::CoerceI
            | Self::CoerceD
            | Self::CoerceS
            | Self::AsTypeLate
            | Self::CoerceU
            | Self::CoerceO
            | Self::Negate
            | Self::Increment
            | Self::Decrement
            | Self::TypeOf
            | Self::Not
            | Self::BitNot
            | Self::Add
            | Self::Subtract
            | Self::Multiply
            | Self::Divide
            | Self::Modulo
            | Self::LShift
            | Self::RShift
            | Self::URShift
            | Self::BitAnd
            | Self::BitOr
            | Self::BitXor
            | Self::Equals
            | Self::StrictEquals
            | Self::LessThan
            | Self::LessEquals
            | Self::GreaterThan
            | Self::GreaterEquals
            | Self::InstanceOf
            | Self::IsTypeLate
            | Self::In
            | Self::IncrementI
            | Self::DecrementI
            | Self::NegateI
            | Self::AddI
            | Self::SubtractI
            | Self::MultiplyI
            | Self::GetLocal0
            | Self::GetLocal1
            | Self::GetLocal2
            | Self::GetLocal3
            | Self::SetLocal0
            | Self::SetLocal1
            | Self::SetLocal2
            | Self::SetLocal3
            | Self::Timestamp => {}

            Self::PushByte(v) => writer.write_i8(*v),
            Self::GetScopeObject(v) => writer.write_u8(*v),
            Self::PushShort(v) => writer.write_s32(*v),

            Self::IfNlt(d)
            | Self::IfNle(d)
            | Self::IfNgt(d)
            | Self::IfNge(d)
            | Self::Jump(d)
            | Self::IfTrue(d)
            | Self::IfFalse(d)
            | Self::IfEq(d)
            | Self::IfNe(d)
            | Self::IfLt(d)
            | Self::IfLe(d)
            | Self::IfGt(d)
            | Self::IfGe(d)
            | Self::IfStrictEq(d)
            | Self::IfStrictNe(d) => writer.write_s24(*d)?,

            Self::LookupSwitch {
                default_offset,
                case_offsets,
            } => {
                if case_offsets.is_empty() {
                    return Err(AbcError::MalformedAbc {
                        byte_offset: writer.len() as u32,
                        detail: "lookupswitch must contain at least one case offset".to_owned(),
                    });
                }
                writer.write_s24(*default_offset)?;
                let case_max = u32::try_from(case_offsets.len() - 1)
                    .map_err(|_| AbcError::U30Overflow(u32::MAX))?;
                writer.write_u30(case_max)?;
                for &c in case_offsets {
                    writer.write_s24(c)?;
                }
            }

            Self::GetSuper(a)
            | Self::SetSuper(a)
            | Self::Dxns(a)
            | Self::Kill(a)
            | Self::PushFloat(a)
            | Self::PushString(a)
            | Self::PushInt(a)
            | Self::PushUint(a)
            | Self::PushDouble(a)
            | Self::PushNamespace(a)
            | Self::NewFunction(a)
            | Self::Call(a)
            | Self::Construct(a)
            | Self::ConstructSuper(a)
            | Self::ApplyType(a)
            | Self::NewObject(a)
            | Self::NewArray(a)
            | Self::NewClass(a)
            | Self::GetDescendants(a)
            | Self::NewCatch(a)
            | Self::FindPropGlobalStrict(a)
            | Self::FindPropGlobal(a)
            | Self::FindPropStrict(a)
            | Self::FindProperty(a)
            | Self::FindDef(a)
            | Self::GetLex(a)
            | Self::SetProperty(a)
            | Self::GetLocal(a)
            | Self::SetLocal(a)
            | Self::GetProperty(a)
            | Self::GetOuterScope(a)
            | Self::InitProperty(a)
            | Self::DeleteProperty(a)
            | Self::GetSlot(a)
            | Self::SetSlot(a)
            | Self::GetGlobalSlot(a)
            | Self::SetGlobalSlot(a)
            | Self::Coerce(a)
            | Self::AsType(a)
            | Self::IncLocal(a)
            | Self::DecLocal(a)
            | Self::IsType(a)
            | Self::IncLocalI(a)
            | Self::DecLocalI(a)
            | Self::DebugLine(a)
            | Self::DebugFile(a)
            | Self::BkptLine(a) => writer.write_u30(*a)?,

            Self::HasNext2 {
                object_reg: a,
                index_reg: b,
            }
            | Self::CallMethod {
                disp_id: a,
                arg_count: b,
            }
            | Self::CallStatic {
                method: a,
                arg_count: b,
            }
            | Self::CallSuper {
                multiname: a,
                arg_count: b,
            }
            | Self::CallProperty {
                multiname: a,
                arg_count: b,
            }
            | Self::ConstructProp {
                multiname: a,
                arg_count: b,
            }
            | Self::CallPropLex {
                multiname: a,
                arg_count: b,
            }
            | Self::CallInterface {
                method: a,
                arg_count: b,
            }
            | Self::CallSuperVoid {
                multiname: a,
                arg_count: b,
            }
            | Self::CallPropVoid {
                multiname: a,
                arg_count: b,
            } => {
                writer.write_u30(*a)?;
                writer.write_u30(*b)?;
            }

            Self::Debug {
                debug_type,
                name,
                reg,
                extra,
            } => {
                writer.write_u8(*debug_type);
                writer.write_u30(*name)?;
                writer.write_u8(*reg);
                writer.write_u30(*extra)?;
            }
        }
        Ok(())
    }

    /// Decodes a single instruction from `reader`.
    pub fn read(reader: &mut AbcReader<'_>) -> Result<Self, AbcError> {
        let op_offset = reader.abs_pos();
        let opcode = reader.read_u8()?;
        let op = match opcode {
            0x01 => Self::Bkpt,
            0x02 => Self::Nop,
            0x03 => Self::Throw,
            0x04 => Self::GetSuper(reader.read_u30()?),
            0x05 => Self::SetSuper(reader.read_u30()?),
            0x06 => Self::Dxns(reader.read_u30()?),
            0x07 => Self::DxnsLate,
            0x08 => Self::Kill(reader.read_u30()?),
            0x09 => Self::Label,
            0x0A => Self::Lf32x4,
            0x0B => Self::Sf32x4,
            0x0C => Self::IfNlt(reader.read_s24()?),
            0x0D => Self::IfNle(reader.read_s24()?),
            0x0E => Self::IfNgt(reader.read_s24()?),
            0x0F => Self::IfNge(reader.read_s24()?),
            0x10 => Self::Jump(reader.read_s24()?),
            0x11 => Self::IfTrue(reader.read_s24()?),
            0x12 => Self::IfFalse(reader.read_s24()?),
            0x13 => Self::IfEq(reader.read_s24()?),
            0x14 => Self::IfNe(reader.read_s24()?),
            0x15 => Self::IfLt(reader.read_s24()?),
            0x16 => Self::IfLe(reader.read_s24()?),
            0x17 => Self::IfGt(reader.read_s24()?),
            0x18 => Self::IfGe(reader.read_s24()?),
            0x19 => Self::IfStrictEq(reader.read_s24()?),
            0x1A => Self::IfStrictNe(reader.read_s24()?),
            0x1B => {
                let default_offset = reader.read_s24()?;
                let case_max = reader.read_u30()? as usize;
                let count = case_max.checked_add(1).ok_or_else(|| AbcError::MalformedAbc {
                    byte_offset: op_offset,
                    detail: "lookupswitch case count overflow".to_owned(),
                })?;
                if count * 3 > reader.remaining() {
                    return Err(AbcError::UnexpectedEof {
                        byte_offset: reader.abs_pos(),
                        needed: count * 3,
                        remaining: reader.remaining(),
                    });
                }
                let mut case_offsets = Vec::with_capacity(count);
                for _ in 0..count {
                    case_offsets.push(reader.read_s24()?);
                }
                Self::LookupSwitch {
                    default_offset,
                    case_offsets,
                }
            }
            0x1C => Self::PushWith,
            0x1D => Self::PopScope,
            0x1E => Self::NextName,
            0x1F => Self::HasNext,
            0x20 => Self::PushNull,
            0x21 => Self::PushUndefined,
            0x22 => Self::PushFloat(reader.read_u30()?),
            0x23 => Self::NextValue,
            0x24 => Self::PushByte(reader.read_i8()?),
            0x25 => Self::PushShort(reader.read_s32()?),
            0x26 => Self::PushTrue,
            0x27 => Self::PushFalse,
            0x28 => Self::PushNan,
            0x29 => Self::Pop,
            0x2A => Self::Dup,
            0x2B => Self::Swap,
            0x2C => Self::PushString(reader.read_u30()?),
            0x2D => Self::PushInt(reader.read_u30()?),
            0x2E => Self::PushUint(reader.read_u30()?),
            0x2F => Self::PushDouble(reader.read_u30()?),
            0x30 => Self::PushScope,
            0x31 => Self::PushNamespace(reader.read_u30()?),
            0x32 => Self::HasNext2 {
                object_reg: reader.read_u30()?,
                index_reg: reader.read_u30()?,
            },
            0x35 => Self::Li8,
            0x36 => Self::Li16,
            0x37 => Self::Li32,
            0x38 => Self::Lf32,
            0x39 => Self::Lf64,
            0x3A => Self::Si8,
            0x3B => Self::Si16,
            0x3C => Self::Si32,
            0x3D => Self::Sf32,
            0x3E => Self::Sf64,
            0x40 => Self::NewFunction(reader.read_u30()?),
            0x41 => Self::Call(reader.read_u30()?),
            0x42 => Self::Construct(reader.read_u30()?),
            0x43 => Self::CallMethod {
                disp_id: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x44 => Self::CallStatic {
                method: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x45 => Self::CallSuper {
                multiname: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x46 => Self::CallProperty {
                multiname: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x47 => Self::ReturnVoid,
            0x48 => Self::ReturnValue,
            0x49 => Self::ConstructSuper(reader.read_u30()?),
            0x4A => Self::ConstructProp {
                multiname: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x4B => Self::CallSuperId,
            0x4C => Self::CallPropLex {
                multiname: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x4D => Self::CallInterface {
                method: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x4E => Self::CallSuperVoid {
                multiname: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x4F => Self::CallPropVoid {
                multiname: reader.read_u30()?,
                arg_count: reader.read_u30()?,
            },
            0x50 => Self::Sxi1,
            0x51 => Self::Sxi8,
            0x52 => Self::Sxi16,
            0x53 => Self::ApplyType(reader.read_u30()?),
            0x55 => Self::NewObject(reader.read_u30()?),
            0x56 => Self::NewArray(reader.read_u30()?),
            0x57 => Self::NewActivation,
            0x58 => Self::NewClass(reader.read_u30()?),
            0x59 => Self::GetDescendants(reader.read_u30()?),
            0x5A => Self::NewCatch(reader.read_u30()?),
            0x5B => Self::FindPropGlobalStrict(reader.read_u30()?),
            0x5C => Self::FindPropGlobal(reader.read_u30()?),
            0x5D => Self::FindPropStrict(reader.read_u30()?),
            0x5E => Self::FindProperty(reader.read_u30()?),
            0x5F => Self::FindDef(reader.read_u30()?),
            0x60 => Self::GetLex(reader.read_u30()?),
            0x61 => Self::SetProperty(reader.read_u30()?),
            0x62 => Self::GetLocal(reader.read_u30()?),
            0x63 => Self::SetLocal(reader.read_u30()?),
            0x64 => Self::GetGlobalScope,
            0x65 => Self::GetScopeObject(reader.read_u8()?),
            0x66 => Self::GetProperty(reader.read_u30()?),
            0x67 => Self::GetOuterScope(reader.read_u30()?),
            0x68 => Self::InitProperty(reader.read_u30()?),
            0x6A => Self::DeleteProperty(reader.read_u30()?),
            0x6C => Self::GetSlot(reader.read_u30()?),
            0x6D => Self::SetSlot(reader.read_u30()?),
            0x6E => Self::GetGlobalSlot(reader.read_u30()?),
            0x6F => Self::SetGlobalSlot(reader.read_u30()?),
            0x70 => Self::ConvertS,
            0x71 => Self::EscXElem,
            0x72 => Self::EscXAttr,
            0x73 => Self::ConvertI,
            0x74 => Self::ConvertU,
            0x75 => Self::ConvertD,
            0x76 => Self::ConvertB,
            0x77 => Self::ConvertO,
            0x78 => Self::CheckFilter,
            0x79 => Self::ConvertF,
            0x7A => Self::Unplus,
            0x7B => Self::ConvertF4,
            0x80 => Self::Coerce(reader.read_u30()?),
            0x81 => Self::CoerceB,
            0x82 => Self::CoerceA,
            0x83 => Self::CoerceI,
            0x84 => Self::CoerceD,
            0x85 => Self::CoerceS,
            0x86 => Self::AsType(reader.read_u30()?),
            0x87 => Self::AsTypeLate,
            0x88 => Self::CoerceU,
            0x89 => Self::CoerceO,
            0x90 => Self::Negate,
            0x91 => Self::Increment,
            0x92 => Self::IncLocal(reader.read_u30()?),
            0x93 => Self::Decrement,
            0x94 => Self::DecLocal(reader.read_u30()?),
            0x95 => Self::TypeOf,
            0x96 => Self::Not,
            0x97 => Self::BitNot,
            0xA0 => Self::Add,
            0xA1 => Self::Subtract,
            0xA2 => Self::Multiply,
            0xA3 => Self::Divide,
            0xA4 => Self::Modulo,
            0xA5 => Self::LShift,
            0xA6 => Self::RShift,
            0xA7 => Self::URShift,
            0xA8 => Self::BitAnd,
            0xA9 => Self::BitOr,
            0xAA => Self::BitXor,
            0xAB => Self::Equals,
            0xAC => Self::StrictEquals,
            0xAD => Self::LessThan,
            0xAE => Self::LessEquals,
            0xAF => Self::GreaterThan,
            0xB0 => Self::GreaterEquals,
            0xB1 => Self::InstanceOf,
            0xB2 => Self::IsType(reader.read_u30()?),
            0xB3 => Self::IsTypeLate,
            0xB4 => Self::In,
            0xC0 => Self::IncrementI,
            0xC1 => Self::DecrementI,
            0xC2 => Self::IncLocalI(reader.read_u30()?),
            0xC3 => Self::DecLocalI(reader.read_u30()?),
            0xC4 => Self::NegateI,
            0xC5 => Self::AddI,
            0xC6 => Self::SubtractI,
            0xC7 => Self::MultiplyI,
            0xD0 => Self::GetLocal0,
            0xD1 => Self::GetLocal1,
            0xD2 => Self::GetLocal2,
            0xD3 => Self::GetLocal3,
            0xD4 => Self::SetLocal0,
            0xD5 => Self::SetLocal1,
            0xD6 => Self::SetLocal2,
            0xD7 => Self::SetLocal3,
            0xEF => Self::Debug {
                debug_type: reader.read_u8()?,
                name: reader.read_u30()?,
                reg: reader.read_u8()?,
                extra: reader.read_u30()?,
            },
            0xF0 => Self::DebugLine(reader.read_u30()?),
            0xF1 => Self::DebugFile(reader.read_u30()?),
            0xF2 => Self::BkptLine(reader.read_u30()?),
            0xF3 => Self::Timestamp,
            other => {
                return Err(AbcError::UnknownOpcode {
                    byte_offset: op_offset,
                    opcode: other,
                });
            }
        };
        Ok(op)
    }
}

/// Decoded AVM2 instruction paired with its exact byte offset and wire length inside `MethodBody.code`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedInstr {
    pub offset: u32,
    pub len: u32,
    pub op: Avm2Op,
}

impl DecodedInstr {
    /// Byte offset immediately following this instruction (`offset + len`).
    #[inline]
    pub const fn end_offset(&self) -> u32 {
        self.offset + self.len
    }

    /// Resolves the absolute target byte offset for a regular branch (`0x0C..=0x1A`), anchored
    /// at **`self.end_offset()`** (`instr_end`).
    #[inline]
    pub fn branch_target_offset(&self) -> Option<i64> {
        self.op
            .branch_delta()
            .map(|delta| i64::from(self.end_offset()) + i64::from(delta))
    }

    /// Resolves `(default_target, case_targets)` for `LookupSwitch (0x1B)`, anchored
    /// at **`self.offset`** (`instr_start`).
    pub fn lookup_switch_targets(&self) -> Option<(i64, Vec<i64>)> {
        if let Avm2Op::LookupSwitch {
            default_offset,
            case_offsets,
        } = &self.op
        {
            let base = i64::from(self.offset);
            let default_target = base + i64::from(*default_offset);
            let cases = case_offsets
                .iter()
                .map(|&d| base + i64::from(d))
                .collect();
            Some((default_target, cases))
        } else {
            None
        }
    }
}

/// Decodes a complete `MethodBody.code` byte slice into a linear `Vec<DecodedInstr>`.
pub fn decode_instructions(code: &[u8]) -> Result<Vec<DecodedInstr>, AbcError> {
    let mut reader = AbcReader::new(code, 0);
    let mut out = Vec::with_capacity(code.len() / 2);
    while !reader.is_eof() {
        let start = reader.pos() as u32;
        let op = Avm2Op::read(&mut reader)?;
        let end = reader.pos() as u32;
        out.push(DecodedInstr {
            offset: start,
            len: end - start,
            op,
        });
    }
    Ok(out)
}

/// Zero-allocation streaming bytecode operand scanner.
///
/// Scans `code` directly from an [`AbcReader`] without allocating [`DecodedInstr`] vectors or
/// `LookupSwitch` case arrays, invoking:
/// - `on_multiname(opcode_byte, multiname_idx)` for every multiname-referencing instruction;
/// - `on_new_function(child_method_idx)` for every `newfunction (0x40)` instruction.
pub fn scan_bytecode_multinames_and_closures<FM, FF>(
    code: &[u8],
    mut on_multiname: FM,
    mut on_new_function: FF,
) -> Result<(), AbcError>
where
    FM: FnMut(u8, u32),
    FF: FnMut(u32),
{
    scan_bytecode_references(code, |reference| match reference {
        BytecodeReference::Multiname(op, mn) => on_multiname(op, mn),
        BytecodeReference::Closure(method) => on_new_function(method),
        BytecodeReference::Constant(..) => {}
    })
}

/// Referenced constant-pool entries and closures in bytecode order.
#[derive(Debug, Clone, Copy)]
pub enum BytecodeReference {
    Multiname(u8, u32),
    Closure(u32),
    Constant(ConstantKind, u32),
}

/// Visits operands in one pass without materializing an instruction vector.
pub fn scan_bytecode_references(
    code: &[u8],
    mut visit: impl FnMut(BytecodeReference),
) -> Result<(), AbcError> {
    let mut reader = AbcReader::new(code, 0);
    while !reader.is_eof() {
        let op_offset = reader.abs_pos();
        let opcode = reader.read_u8()?;
        match opcode {
            // 0-operand instructions
            0x01 | 0x02 | 0x03 | 0x07 | 0x09 | 0x0A | 0x0B | 0x1C..=0x21 | 0x23 | 0x26..=0x2B
            | 0x30 | 0x35..=0x3E | 0x47 | 0x48 | 0x4B | 0x50..=0x52 | 0x57 | 0x64
            | 0x70..=0x7B | 0x81..=0x85 | 0x87..=0x89 | 0x90 | 0x91 | 0x93 | 0x95..=0x97
            | 0xA0..=0xB1 | 0xB3 | 0xB4 | 0xC0 | 0xC1 | 0xC4..=0xC7 | 0xD0..=0xD7 | 0xF3 => {}

            // 1-byte fixed immediate (`pushbyte`, `getscopeobject`)
            0x24 | 0x65 => {
                let _ = reader.read_u8()?;
            }

            // 3-byte `s24` branch immediate (`ifnlt`..`ifstrictne`)
            0x0C..=0x1A => {
                let _ = reader.read_bytes(3)?;
            }

            // `lookupswitch` (`s24` default + `u30` case_max + `(case_max + 1) * 3` bytes)
            0x1B => {
                let _ = reader.read_bytes(3)?;
                let case_max = reader.read_u30()? as usize;
                let count = case_max.checked_add(1).ok_or_else(|| AbcError::MalformedAbc {
                    byte_offset: op_offset,
                    detail: "lookupswitch case count overflow".to_owned(),
                })?;
                let byte_len = count.checked_mul(3).ok_or_else(|| AbcError::MalformedAbc {
                    byte_offset: op_offset,
                    detail: "lookupswitch byte length overflow".to_owned(),
                })?;
                let _ = reader.read_bytes(byte_len)?;
            }

            // Variable-length `s32` (`pushshort`)
            0x25 => {
                let _ = reader.read_s32()?;
            }

            // `newfunction (u30 method_idx)`
            0x40 => {
                let child_method = reader.read_u30()?;
                visit(BytecodeReference::Closure(child_method));
            }

            // Pool-backed literals. The same index can refer to different values in
            // separately compiled ABC files or sibling revisions.
            0x06 | 0x2C..=0x2F | 0x31 | 0xF1 => {
                let kind = match opcode {
                    0x2D => ConstantKind::Int,
                    0x2E => ConstantKind::Uint,
                    0x2F => ConstantKind::Double,
                    0x31 => ConstantKind::Namespace,
                    _ => ConstantKind::Utf8,
                };
                visit(BytecodeReference::Constant(kind, reader.read_u30()?));
            }

            // Single `u30` non-multiname operand
            0x08 | 0x22 | 0x41 | 0x42 | 0x49 | 0x53 | 0x55 | 0x56
            | 0x58 | 0x5A | 0x62 | 0x63 | 0x67 | 0x6C..=0x6F | 0x92 | 0x94 | 0xC2 | 0xC3
            | 0xF0 | 0xF2 => {
                let _ = reader.read_u30()?;
            }

            // Single `u30` multiname operand
            0x04 | 0x05 | 0x59 | 0x5B..=0x61 | 0x66 | 0x68 | 0x6A | 0x80 | 0x86 | 0xB2 => {
                let mn = reader.read_u30()?;
                visit(BytecodeReference::Multiname(opcode, mn));
            }

            // Two `u30` non-multiname operands (`hasnext2`, `callmethod`, `callstatic`, `callinterface`)
            0x32 | 0x43 | 0x44 | 0x4D => {
                let _ = reader.read_u30()?;
                let _ = reader.read_u30()?;
            }

            // Two `u30` operands where first is `multiname` and second is `arg_count`
            0x45 | 0x46 | 0x4A | 0x4C | 0x4E | 0x4F => {
                let mn = reader.read_u30()?;
                let _ = reader.read_u30()?;
                visit(BytecodeReference::Multiname(opcode, mn));
            }

            // `debug (u8, u30, u8, u30)`
            0xEF => {
                let _ = reader.read_u8()?;
                let _ = reader.read_u30()?;
                let _ = reader.read_u8()?;
                let _ = reader.read_u30()?;
            }

            other => {
                return Err(AbcError::UnknownOpcode {
                    byte_offset: op_offset,
                    opcode: other,
                });
            }
        }
    }
    Ok(())
}

/// Zero-allocation streaming scanner over all multiname indices referenced in `code`.
#[inline]
pub fn scan_bytecode_multinames<F>(code: &[u8], mut on_multiname: F) -> Result<(), AbcError>
where
    F: FnMut(u32),
{
    scan_bytecode_multinames_and_closures(code, |_, mn| on_multiname(mn), |_| {})
}

/// Encodes a slice of wire-level [`Avm2Op`]s directly into AVM2 bytecode bytes.
pub fn encode_ops(ops: &[Avm2Op]) -> Result<Vec<u8>, AbcError> {
    let mut writer = AbcWriter::with_capacity(ops.len() * 2);
    for op in ops {
        op.write(&mut writer)?;
    }
    Ok(writer.into_bytes())
}

// ============================================================================
// Symbolic Instruction Relocator (handles instr_end vs lookupswitch instr_start)
// ============================================================================

/// Instruction-index label (`0..=instrs.len()`, where `instrs.len()` denotes `code_end`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RelocLabel(pub u32);

/// Branch target in [`RelocCode`]: either a symbolic instruction label or a preserved raw byte delta
/// (used only if dead/unreachable code jumped to a non-instruction offset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelocTarget {
    Label(RelocLabel),
    RawDelta(i32),
}

/// Symbolic representation of a single AVM2 instruction whose branch targets are instruction labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelocInstr {
    /// Non-branching instruction (encoded directly).
    Op(Avm2Op),
    /// Regular single-target branch (`0x0C..=0x1A`), relocated relative to `instr_end`.
    Branch { opcode: u8, target: RelocTarget },
    /// `lookupswitch (0x1B)`, relocated relative to `instr_start`!
    LookupSwitch {
        default_target: RelocTarget,
        case_targets: Vec<RelocTarget>,
    },
}

impl RelocInstr {
    /// Exact encoded byte length of this instruction (independent of branch target distances because
    /// every AVM2 `s24` branch delta is fixed 3 bytes!).
    pub fn encoded_len(&self) -> u32 {
        match self {
            Self::Op(op) => op.encoded_len(),
            Self::Branch { .. } => 4,
            Self::LookupSwitch { case_targets, .. } => {
                let case_max = case_targets.len().saturating_sub(1) as u32;
                4 + encoded_u32_len(case_max) + 3 * (case_targets.len() as u32)
            }
        }
    }

    pub fn mark_pool_refs(&self, reach: &mut PoolReachability) {
        if let Self::Op(op) = self {
            op.mark_pool_refs(reach);
        }
    }

    pub fn remap_pool_refs(&mut self, remap: &PoolRemap) {
        if let Self::Op(op) = self {
            op.remap_pool_refs(remap);
        }
    }
}

/// Exception table entry anchored to symbolic instruction labels (or raw byte offsets if misaligned).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelocException {
    pub from: RelocTarget,
    pub to: RelocTarget,
    pub target: RelocTarget,
    pub exc_type: u32,
    pub var_name: u32,
}

/// Relocatable instruction stream + exception table enabling O(N) exact single-pass re-encoding
/// whenever instructions are inserted/removed or constant pool `u30` operand widths change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocCode {
    pub instrs: Vec<RelocInstr>,
    pub exceptions: Vec<RelocException>,
}

impl RelocCode {
    /// Lifts decoded wire instructions and exception bounds into symbolic [`RelocCode`].
    pub fn from_decoded(
        decoded: &[DecodedInstr],
        code_len: u32,
        exceptions: &[ExceptionInfo],
    ) -> Self {
        let mut off_to_label: FxHashMap<i64, RelocLabel> = FxHashMap::default();
        for (i, ins) in decoded.iter().enumerate() {
            off_to_label.insert(i64::from(ins.offset), RelocLabel(i as u32));
        }
        // `code_len` maps to the sentinel end label `decoded.len()` (handles ASC dead `jump -> code_len`).
        off_to_label.insert(i64::from(code_len), RelocLabel(decoded.len() as u32));

        let resolve_branch = |abs_target: i64, raw_delta: i32| -> RelocTarget {
            match off_to_label.get(&abs_target) {
                Some(&label) => RelocTarget::Label(label),
                None => RelocTarget::RawDelta(raw_delta),
            }
        };

        let mut instrs = Vec::with_capacity(decoded.len());
        for ins in decoded {
            if let Some(delta) = ins.op.branch_delta() {
                let abs = i64::from(ins.end_offset()) + i64::from(delta);
                instrs.push(RelocInstr::Branch {
                    opcode: ins.op.opcode_byte(),
                    target: resolve_branch(abs, delta),
                });
            } else if let Avm2Op::LookupSwitch {
                default_offset,
                case_offsets,
            } = &ins.op
            {
                let base = i64::from(ins.offset);
                let default_target =
                    resolve_branch(base + i64::from(*default_offset), *default_offset);
                let case_targets = case_offsets
                    .iter()
                    .map(|&d| resolve_branch(base + i64::from(d), d))
                    .collect();
                instrs.push(RelocInstr::LookupSwitch {
                    default_target,
                    case_targets,
                });
            } else {
                instrs.push(RelocInstr::Op(ins.op.clone()));
            }
        }

        let resolve_exc_off = |off: u32| -> RelocTarget {
            match off_to_label.get(&i64::from(off)) {
                Some(&label) => RelocTarget::Label(label),
                None => RelocTarget::RawDelta(off as i32),
            }
        };

        let reloc_excs = exceptions
            .iter()
            .map(|e| RelocException {
                from: resolve_exc_off(e.from),
                to: resolve_exc_off(e.to),
                target: resolve_exc_off(e.target),
                exc_type: e.exc_type,
                var_name: e.var_name,
            })
            .collect();

        Self {
            instrs,
            exceptions: reloc_excs,
        }
    }

    /// Computes exact instruction start offsets in Pass 1 and emits relocated bytecode + updated
    /// `ExceptionInfo` entries in Pass 2.
    pub fn encode(&self) -> Result<(Vec<u8>, Vec<ExceptionInfo>), AbcError> {
        // Pass 1: exact linear byte offset table (length = instrs.len() + 1)
        let mut start_offsets = Vec::with_capacity(self.instrs.len() + 1);
        let mut cursor: u32 = 0;
        for ins in &self.instrs {
            start_offsets.push(cursor);
            cursor = cursor
                .checked_add(ins.encoded_len())
                .ok_or_else(|| AbcError::InvalidRelocationTarget {
                    detail: "relocated method bytecode exceeds u32::MAX bytes".to_owned(),
                })?;
        }
        start_offsets.push(cursor);

        let resolve_offset = |target: RelocTarget, base: u32| -> Result<i32, AbcError> {
            match target {
                RelocTarget::Label(RelocLabel(idx)) => {
                    let tgt = *start_offsets.get(idx as usize).ok_or_else(|| {
                        AbcError::InvalidRelocationTarget {
                            detail: format!(
                                "RelocLabel({idx}) out of bounds (max {})",
                                self.instrs.len()
                            ),
                        }
                    })?;
                    let delta = i64::from(tgt) - i64::from(base);
                    i32::try_from(delta).map_err(|_| AbcError::InvalidRelocationTarget {
                        detail: format!("branch delta {delta} overflows i32"),
                    })
                }
                RelocTarget::RawDelta(d) => Ok(d),
            }
        };

        // Pass 2: emit instructions with exact instr_end (branches) vs instr_start (lookupswitch) deltas
        let mut writer = AbcWriter::with_capacity(cursor as usize);
        for (i, ins) in self.instrs.iter().enumerate() {
            let instr_start = start_offsets[i];
            let instr_end = start_offsets[i + 1];
            match ins {
                RelocInstr::Op(op) => op.write(&mut writer)?,
                RelocInstr::Branch { opcode, target } => {
                    if !(0x0C..=0x1A).contains(opcode) {
                        return Err(AbcError::InvalidRelocationTarget {
                            detail: format!(
                                "RelocInstr::Branch carries non-branch opcode {opcode:#04x}"
                            ),
                        });
                    }
                    let delta = resolve_offset(*target, instr_end)?;
                    writer.write_u8(*opcode);
                    writer.write_s24(delta)?;
                }
                RelocInstr::LookupSwitch {
                    default_target,
                    case_targets,
                } => {
                    if case_targets.is_empty() {
                        return Err(AbcError::InvalidRelocationTarget {
                            detail: "LookupSwitch must have at least one case target".to_owned(),
                        });
                    }
                    let default_delta = resolve_offset(*default_target, instr_start)?;
                    writer.write_u8(0x1B);
                    writer.write_s24(default_delta)?;
                    let case_max = u32::try_from(case_targets.len() - 1)
                        .map_err(|_| AbcError::U30Overflow(u32::MAX))?;
                    writer.write_u30(case_max)?;
                    for &ct in case_targets {
                        let case_delta = resolve_offset(ct, instr_start)?;
                        writer.write_s24(case_delta)?;
                    }
                }
            }
        }

        let resolve_abs = |t: RelocTarget| -> Result<u32, AbcError> {
            match t {
                RelocTarget::Label(RelocLabel(idx)) => {
                    start_offsets
                        .get(idx as usize)
                        .copied()
                        .ok_or_else(|| AbcError::InvalidRelocationTarget {
                            detail: format!(
                                "exception RelocLabel({idx}) out of bounds (max {})",
                                self.instrs.len()
                            ),
                        })
                }
                RelocTarget::RawDelta(raw) => Ok(raw as u32),
            }
        };

        let mut new_excs = Vec::with_capacity(self.exceptions.len());
        for e in &self.exceptions {
            new_excs.push(ExceptionInfo {
                from: resolve_abs(e.from)?,
                to: resolve_abs(e.to)?,
                target: resolve_abs(e.target)?,
                exc_type: e.exc_type,
                var_name: e.var_name,
            });
        }

        Ok((writer.into_bytes(), new_excs))
    }
}
