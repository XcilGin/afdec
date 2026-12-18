//! Layer 2 (M1-A + M1-B): AVM2 (`DoABC` / `DoABC2`) binary kernel, Append-Only CoW constant pools,
//! full ~160-opcode codec & symbolic relocator, surgical `MethodBodySlot` re-emitter,
//! method-level CFG, `avmplus`-aligned static dataflow verifier, structured `Afdec-AS3` lifter,
//! bijective disambiguating printer, zero-dependency parser, and incremental surgical compiler.
//!
//! Design axioms: `#![forbid(unsafe_code)]`, 100% `Send + Sync`, pure synchronous deterministic
//! core, zero global mutable state, zero external SWF/ABC/AS3 parser crates.

#![forbid(unsafe_code)]

pub mod ast;
pub mod builtins;
pub mod cfg;
pub mod codec;
pub mod compile;
pub mod error;
pub mod index;
pub mod io;
pub mod lift;
pub mod op;
pub mod patch;
pub mod pool;
pub mod printer;
pub mod syntax;
pub mod types;
pub mod verify;

pub use ast::{
    AssignOp, BinaryOp, CatchClause, ClassDecl, ClassMember, ClosureExpr, CompilationUnit,
    ConstLiteral, Expr, FieldDecl, ForInBinding, Ident, InterfaceDecl, IntrinsicKind, MetadataArg,
    MetadataTag, MethodDecl, MethodKind, NamespaceDecl, ObjectKey, PackageDecl, ParamDecl,
    PropName, PropQualifier, RawAsmItem, RawBytecodeBlock, RawInstr, RawLocalRef, RawOperand,
    RawPoolRef, RawTryDirective, Stmt, TopLevelDecl, TypeRef, UnaryOp, VarDeclarator, Visibility,
};
pub use builtins::{
    BuiltinCatalog, BuiltinClassDef, ExternalMemberKind, ExternalMemberSig, ResolvedPropertyLookup,
};
pub use cfg::{
    build_cfg, Avm2Cfg, BasicBlock, BasicBlockId, BranchEdgeTarget, InvalidExceptionInfo,
    Terminator,
};
pub use codec::{
    emit_abc, extract_abcs_from_swf, parse_abc_from_backing, parse_abc_standalone,
    write_abc_to_swf, AbcEmitOptions, AbcEmitStats,
};
pub use compile::{
    compile_class_into_abc, compile_method_into_abc, compile_method_with_options,
    compile_parsed_unit_with_options, compile_unit_into_abc, compile_unit_with_options,
    Avm2CompileOptions, CompileMethodResult, CompileUnitResult,
};
pub use error::{AbcError, DialectError};
pub use index::{
    AbcIndexCache, AbcSemanticIndex, BodyMapIndex, ClassStructureLayout, MemberTraitEntry,
    MethodOwnerKind, PoolSymbolIndex, StructureOwnerIndex,
};
pub use io::{encoded_s32_len, encoded_u32_len, AbcReader, AbcWriter, S24_MAX, S24_MIN, U30_MAX};
pub use lift::{
    compute_class_unit_metrics, compute_script_unit_metrics, decompile_class, decompile_method,
    decompile_script, find_class_by_qname, inspect_class_outline_fast, inspect_script_outline_fast,
    lift_class, lift_method, lift_script, list_classes, Avm2OutlineMember, Avm2UnitMetrics,
    Avm2UnitOutline, ClassDescriptor, DecompileResult,
};
pub use op::{
    decode_instructions, encode_ops, scan_bytecode_multinames,
    scan_bytecode_multinames_and_closures, Avm2Op, DecodedInstr, RelocCode, RelocException,
    RelocInstr, RelocLabel, RelocTarget,
};
pub use patch::{
    avm2_add_trait, avm2_inject_frame_script, avm2_patch_constant, avm2_remove_trait,
    avm2_replace_basic_block, avm2_wrap_method, Avm2BlockPayload, Avm2BlockRange,
    Avm2ConstantSelector, Avm2ConstantTarget, Avm2ConstantValue, Avm2FrameInjectPlacement,
    Avm2PatchOutcome, Avm2WrapMode,
};
pub use pool::{
    AbcString, ConstantKind, ConstantPool, MultinameInfo, NamespaceInfo, NamespaceKind, NsSet,
    PoolReachability, PoolRemap,
};
pub use printer::{
    format_ident, format_string_lit, print_class_member_in_unit, print_compilation_unit,
    print_expr, print_method_decl, print_method_decl_in_unit, print_stmt, UnitPrintContext,
};
pub use syntax::{
    parse_class_decl, parse_compilation_unit, parse_expr, parse_method_decl, parse_stmts, tokenize,
    Token, TokenKind,
};
pub use types::{
    AbcFileSnapshot, ClassInfo, ExceptionInfo, InstanceFlags, InstanceInfo, MetadataInfo,
    MetadataItem, MethodBodySlot, MethodCodeStorage, MethodFlags, MethodInfo, OptionDetail,
    ScriptInfo, TraitAttr, TraitData, TraitInfo,
};
pub use verify::{
    inspect_class_binding, verify_abc, verify_and_autofill_body, verify_method_body,
    AbcClassHierarchy, ClassBindingInspection, ClassHierarchyProvider, ComputedBodyLimits,
    ResolvedClassId, ScopeEntry, VerifierFrameState, VerifierType,
};
