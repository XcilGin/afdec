//! Layer 2 (Milestone M2): AVM1 (AS1/AS2) full ~90-opcode codec, SWF version semantics,
//! cross-tag `TimelineCodeCluster` anti-obfuscation CFG (Tag 253 & opaque predicate resistance),
//! `Afdec-AS2` bijective disambiguating lifter/printer/parser/compiler (with 16-bit Trampoline
//! Island branch relaxation and 3-tier deterministic `ConstantPool` overflow degradation),
//! and static AVM1 verifier.
//!
//! Design axioms: `#![forbid(unsafe_code)]`, 100% `Send + Sync`, pure synchronous deterministic
//! core, zero global mutable state, zero external SWF/AS2 compiler crates.

#![forbid(unsafe_code)]

pub mod action;
pub mod ast;
pub mod cfg;
pub mod cluster;
pub mod compile;
pub mod error;
pub mod lift;
pub mod patch;
pub mod printer;
pub mod string;
pub mod syntax;
pub mod verify;
pub mod version;

pub use action::{
    button_cond, clip_event, decode_action_at, decode_actions_linear, encode_action,
    encode_actions, format_key_code, opcode, parse_key_code_str, Action, DecodedAction,
    DefineFunction2Header, Function2Flags, Function2Param, GetUrl2Flags, ImplicitVar,
    MovieProperty, PushValue, TryCatchTarget, TryHeader,
};
pub use ast::{
    As2Item, As2Program, AssignOp, BinaryOp, CatchClause, ClassDecl, ClassMember, EventHandlerDecl,
    EventSpec, EventTrigger, Expr, Fn2Annotation, FnDecl, ForInBinding, ForInit, Ident,
    InterfaceDecl, InterfaceMethodSig, MemberVisibility, MethodKind, NumberLit, ObjectKey,
    ParamDecl, RawActionItem, RawActionsBlock, RawPushOperand, Stmt, SwitchCase, UnaryOp,
    UpdateOp, VarDeclarator,
};
pub use cfg::{
    build_standalone_cfg, is_known_non_code_opaque_tag, is_unknown_opaque_code_tag, Avm1BasicBlock,
    Avm1BlockId, Avm1Cfg, Avm1Terminator, ClusterEntry, ClusterEntryKind, DeflattenedEntryTrace,
    NestedCodeRegion, NestedRegionKind, ProtectionSignals, UnreachableJunkSpan,
};
pub use cluster::{
    extract_clusters_from_swf, inspect_clusters_from_swf, relocate_multi_slot_cluster,
    write_entry_actions_to_swf, write_entry_bytes_to_swf, ClusterSlotSegment, ClusterSymItem,
    TimelineCodeCluster, WritebackOptions,
};
pub use compile::{
    compile_and_write_entry, compile_as2_program, compile_as2_source,
    cpool::{CPoolPlanStats, MAX_CPOOL_ENTRIES, MAX_CPOOL_PAYLOAD_BYTES, MAX_PUSH_PAYLOAD_BYTES},
    CompileAs2Result, CompileOptions,
};
pub use error::{As2DialectError, Avm1Error};
pub use lift::{
    compute_cluster_entry_metrics, decompile_actions, decompile_actions_with_codepage,
    decompile_cluster_entry, decompile_cluster_entry_with_codepage, lift_actions,
    lift_cluster_entry, lift_entry_from_cfg, As2DecompileResult,
};
pub use patch::{
    avm1_inject_frame_script, avm1_patch_constant, avm1_replace_basic_block, avm1_wrap_method,
    Avm1BlockPayload, Avm1BlockRange, Avm1ConstantSelector, Avm1ConstantValue,
    Avm1FrameInjectPlacement, Avm1PatchOutcome, Avm1WrapMode,
};
pub use printer::{
    format_as2_ident, format_as2_ident_with_codepage, format_as2_string_lit,
    format_as2_string_lit_with_codepage, print_as2_expr, print_as2_program,
    print_as2_program_with_codepage, print_as2_stmt,
};
pub use string::Avm1String;
pub use syntax::{
    parse_as2_expr, parse_as2_program, parse_as2_program_with_codepage, parse_as2_stmts,
    tokenize_as2, tokenize_as2_with_codepage, As2Token, As2TokenKind,
};
pub use verify::{verify_actions, verify_cluster, verify_swf_avm1};
pub use version::{ScalarConst, SwfVersionRules};
