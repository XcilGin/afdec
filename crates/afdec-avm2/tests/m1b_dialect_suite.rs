//! Comprehensive M1-B `Afdec-AS3` Lifter, Bijective Printer, Parser, and Incremental Compiler
//! acceptance suite.
//!
//! Covers all M1-B hard acceptance gates:
//! 1. Three colliding `PrivateNamespace` fields named `a` in the same class:
//!    decompile (`@ns#<id>` / `ns#<id>::a`) -> ambiguity rejection -> edit one -> incremental
//!    recompile (`compile_method_into_abc` & `compile_class_into_abc`) -> `verify_abc` passes
//!    with zero cross-talk and sibling methods 100% untouched.
//! 2. Reserved keyword identifiers (`` `if` ``, `` `class` ``, `` `return` ``, `` `function` ``),
//!    invisible control/zero-width Unicode characters, and wild non-UTF-8 obfuscator byte
//!    identifiers (`\xFF\x01A`) lossless round-trip.
//! 3. Complex method combining `newactivation` closure + outer `with` + `try / catch / finally`
//!    + nested `for each` + early `return` inside `try`: compile -> `verify_abc` (100% balanced
//!      `scope_stack`, 0 `AVM2_CATCH_SCOPE_UNBALANCED`) -> decompile -> parse cleanly.
//! 4. Hand-crafted irreducible 2-entry loop (`B1 <-> B2`) between clean outer statements:
//!    decompile produces partial `raw_bytecode(...)` block with outer high-level AS3 preserved
//!    -> edit outer high-level AS3 -> recompile -> `verify_abc` passes 100%.
//! 5. Full AS3 construct coverage (`if/else if/else`, `&&`/`||`/`?:`, `++`/`--`, compound assigns,
//!    `while`, `do-while`, `for`, `for-in`, `for-each`, labeled `break`/`continue`, `switch`,
//!    `Vector.<int>`, `Vector.<Vector.<String>>`, `new <int>[...]`, `[Embed(...)]`, getters/setters,
//!    optional default params, `...rest`, colliding imports, adding brand-new fields/methods/classes).

use afdec_avm2::{
    compile_class_into_abc, compile_method_into_abc, compile_unit_into_abc, decode_instructions,
    decompile_class, emit_abc, encode_ops, parse_abc_standalone, parse_compilation_unit,
    verify_abc, AbcClassHierarchy, AbcEmitOptions, AbcFileSnapshot, AbcString, Avm2Op, ClassInfo,
    DialectError, InstanceFlags, InstanceInfo, MethodBodySlot, MethodCodeStorage, MethodFlags,
    MethodInfo, MultinameInfo, NamespaceInfo, NamespaceKind, RelocCode, RelocInstr, RelocLabel,
    RelocTarget, ScriptInfo, TraitAttr, TraitData, TraitInfo,
};
use afdec_core::{AbcId, AfdecErrorCode, TagSlotId};
use std::sync::Arc;

// ============================================================================
// Helper: Build a minimal valid base class ABC fixture with custom members
// ============================================================================

struct CollidingVaultFixture {
    abc: AbcFileSnapshot,
    ns1: u32,
    ns2: u32,
    ns3: u32,
    mn_a1: u32,
    mn_a2: u32,
    mn_a3: u32,
    sum_all_midx: u32,
    bump_second_midx: u32,
    untouched_midx: u32,
}

fn build_colliding_private_vault_abc() -> CollidingVaultFixture {
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "vault");
    let pool = snap.cpool_mut();

    let s_empty = pool.intern_string("").unwrap();
    let s_pkg = pool.intern_string("pkg").unwrap();
    let s_vault = pool.intern_string("Vault").unwrap();
    let s_object = pool.intern_string("Object").unwrap();
    let s_int = pool.intern_string("int").unwrap();
    let s_a = pool.intern_string("a").unwrap();
    let s_sum_all = pool.intern_string("sumAll").unwrap();
    let s_bump_second = pool.intern_string("bumpSecond").unwrap();
    let s_untouched = pool.intern_string("untouchedHelper").unwrap();
    let s_priv_uri = pool.intern_string("pkg:Vault").unwrap();
    let s_delta = pool.intern_string("delta").unwrap();

    let ns_pub_empty = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_pub_pkg = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_pkg,
        })
        .unwrap();
    let ns_prot = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::ProtectedNamespace,
            name: s_priv_uri,
        })
        .unwrap();

    // Three DISTINCT PrivateNamespace pool indices sharing the exact same URI string!
    let ns1 = pool.alloc_private_namespace(s_priv_uri).unwrap();
    let ns2 = pool.alloc_private_namespace(s_priv_uri).unwrap();
    let ns3 = pool.alloc_private_namespace(s_priv_uri).unwrap();
    assert_ne!(ns1, ns2);
    assert_ne!(ns2, ns3);
    assert_ne!(ns1, ns3);

    let mn_object = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub_empty,
            name: s_object,
        })
        .unwrap();
    let mn_int = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub_empty,
            name: s_int,
        })
        .unwrap();
    let mn_vault = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub_pkg,
            name: s_vault,
        })
        .unwrap();

    let mn_a1 = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns1,
            name: s_a,
        })
        .unwrap();
    let mn_a2 = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns2,
            name: s_a,
        })
        .unwrap();
    let mn_a3 = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns3,
            name: s_a,
        })
        .unwrap();

    let mn_sum_all = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub_empty,
            name: s_sum_all,
        })
        .unwrap();
    let mn_bump_second = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub_empty,
            name: s_bump_second,
        })
        .unwrap();
    let mn_untouched = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub_empty,
            name: s_untouched,
        })
        .unwrap();

    // Methods:
    // 0: script init
    // 1: cinit
    // 2: iinit (ctor)
    // 3: sumAll():int
    // 4: bumpSecond(delta:int):int
    // 5: untouchedHelper():int
    let empty_sig = MethodInfo {
        param_types: vec![],
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    };
    snap.methods.push(Arc::new(empty_sig.clone())); // 0: script init
    snap.methods.push(Arc::new(empty_sig.clone())); // 1: cinit
    snap.methods.push(Arc::new(empty_sig)); // 2: iinit
    snap.methods.push(Arc::new(MethodInfo {
        param_types: vec![],
        return_type: mn_int,
        name: s_sum_all,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    })); // 3: sumAll
    snap.methods.push(Arc::new(MethodInfo {
        param_types: vec![mn_int],
        return_type: mn_int,
        name: s_bump_second,
        flags: MethodFlags(MethodFlags::HAS_PARAM_NAMES),
        options: None,
        param_names: Some(vec![s_delta]),
    })); // 4: bumpSecond
    snap.methods.push(Arc::new(MethodInfo {
        param_types: vec![],
        return_type: mn_int,
        name: s_untouched,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    })); // 5: untouchedHelper

    // Instance + Class + Script
    snap.instances.push(Arc::new(InstanceInfo {
        name: mn_vault,
        super_name: mn_object,
        flags: InstanceFlags(InstanceFlags::CLASS_PROTECTED_NS),
        protected_ns: Some(ns_prot),
        interfaces: vec![],
        iinit: 2,
        traits: vec![
            TraitInfo {
                name: mn_a1,
                attr: TraitAttr::empty(),
                data: TraitData::Slot {
                    slot_id: 1,
                    type_name: mn_int,
                    vindex: 0,
                    vkind: None,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_a2,
                attr: TraitAttr::empty(),
                data: TraitData::Slot {
                    slot_id: 2,
                    type_name: mn_int,
                    vindex: 0,
                    vkind: None,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_a3,
                attr: TraitAttr::empty(),
                data: TraitData::Slot {
                    slot_id: 3,
                    type_name: mn_int,
                    vindex: 0,
                    vkind: None,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_sum_all,
                attr: TraitAttr::empty(),
                data: TraitData::Method {
                    disp_id: 0,
                    method: 3,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_bump_second,
                attr: TraitAttr::empty(),
                data: TraitData::Method {
                    disp_id: 0,
                    method: 4,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_untouched,
                attr: TraitAttr::empty(),
                data: TraitData::Method {
                    disp_id: 0,
                    method: 5,
                },
                metadata: None,
            },
        ],
    }));

    snap.classes.push(Arc::new(ClassInfo {
        cinit: 1,
        traits: vec![],
    }));

    snap.scripts.push(Arc::new(ScriptInfo {
        init: 0,
        traits: vec![TraitInfo {
            name: mn_vault,
            attr: TraitAttr::empty(),
            data: TraitData::Class {
                slot_id: 1,
                class_idx: 0,
            },
            metadata: None,
        }],
    }));

    // Bodies
    let sinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetScopeObject(0),
        Avm2Op::GetLex(mn_object),
        Avm2Op::PushScope,
        Avm2Op::GetLex(mn_object),
        Avm2Op::NewClass(0),
        Avm2Op::PopScope,
        Avm2Op::InitProperty(mn_vault),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();
    let cinit_code =
        encode_ops(&[Avm2Op::GetLocal0, Avm2Op::PushScope, Avm2Op::ReturnVoid]).unwrap();
    let iinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetLocal0,
        Avm2Op::ConstructSuper(0),
        Avm2Op::GetLocal0,
        Avm2Op::PushByte(1),
        Avm2Op::InitProperty(mn_a1),
        Avm2Op::GetLocal0,
        Avm2Op::PushByte(2),
        Avm2Op::InitProperty(mn_a2),
        Avm2Op::GetLocal0,
        Avm2Op::PushByte(3),
        Avm2Op::InitProperty(mn_a3),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();
    let sum_all_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetLocal0,
        Avm2Op::GetProperty(mn_a1),
        Avm2Op::GetLocal0,
        Avm2Op::GetProperty(mn_a2),
        Avm2Op::AddI,
        Avm2Op::GetLocal0,
        Avm2Op::GetProperty(mn_a3),
        Avm2Op::AddI,
        Avm2Op::ReturnValue,
    ])
    .unwrap();
    let bump_second_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetLocal0,
        Avm2Op::GetLocal0,
        Avm2Op::GetProperty(mn_a2),
        Avm2Op::GetLocal1,
        Avm2Op::AddI,
        Avm2Op::SetProperty(mn_a2),
        Avm2Op::GetLocal0,
        Avm2Op::GetProperty(mn_a2),
        Avm2Op::ReturnValue,
    ])
    .unwrap();
    let untouched_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::PushByte(99),
        Avm2Op::ReturnValue,
    ])
    .unwrap();

    let raw_bodies = [
        (0u32, 2u32, 1u32, 1u32, 3u32, sinit_code),
        (1, 1, 1, 3, 4, cinit_code),
        (2, 2, 1, 4, 5, iinit_code),
        (3, 3, 1, 4, 5, sum_all_code),
        (4, 3, 2, 4, 5, bump_second_code),
        (5, 2, 1, 4, 5, untouched_code),
    ];
    for (midx, max_stack, local_count, init_sd, max_sd, code) in raw_bodies {
        snap.bodies.push(Arc::new(MethodBodySlot {
            method_idx: midx,
            max_stack,
            local_count,
            init_scope_depth: init_sd,
            max_scope_depth: max_sd,
            code: MethodCodeStorage::Compiled(Arc::from(code)),
            exceptions: vec![],
            traits: vec![],
            dirty: false,
        }));
    }

    // Round-trip through emit_abc + parse_abc_standalone so all bodies start as clean Original(ByteSpan)
    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let parsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let rep = verify_abc(&parsed, None, "vault");
    assert!(rep.ok, "initial vault ABC must verify: {:#?}", rep.diagnostics);

    CollidingVaultFixture {
        abc: parsed,
        ns1,
        ns2,
        ns3,
        mn_a1,
        mn_a2,
        mn_a3,
        sum_all_midx: 3,
        bump_second_midx: 4,
        untouched_midx: 5,
    }
}

// ============================================================================
// Gate 1: 3 Colliding PrivateNamespace Fields Named `a`
// ============================================================================

#[test]
fn colliding_three_private_namespaces_roundtrip_and_surgical_edit() {
    let mut fix = build_colliding_private_vault_abc();

    // 1. Decompile class and verify explicit `@ns#<id>` declarations and `ns#<id>::a` accesses
    let dec = decompile_class(&fix.abc, 0).expect("decompile Vault");
    assert_eq!(dec.raw_block_count, 0);
    assert!(
        dec.source.contains(&format!("private@ns#{} var a:int", fix.ns1)),
        "missing private@ns#{} anchor in:\n{}",
        fix.ns1,
        dec.source
    );
    assert!(
        dec.source.contains(&format!("private@ns#{} var a:int", fix.ns2)),
        "missing private@ns#{} anchor in:\n{}",
        fix.ns2,
        dec.source
    );
    assert!(
        dec.source.contains(&format!("private@ns#{} var a:int", fix.ns3)),
        "missing private@ns#{} anchor in:\n{}",
        fix.ns3,
        dec.source
    );
    assert!(
        dec.source.contains(&format!("ns#{}::a", fix.ns1))
            && dec.source.contains(&format!("ns#{}::a", fix.ns2))
            && dec.source.contains(&format!("ns#{}::a", fix.ns3)),
        "missing disambiguated ns#<id>::a accesses in:\n{}",
        dec.source
    );

    // 2. Unqualified `this.a` must be rejected with `DialectError::SymbolResolution`
    let ambig_src = "public function bumpSecond(delta:int):int { return this.a + delta; }";
    let ambig_err = compile_method_into_abc(
        &mut fix.abc,
        fix.bump_second_midx,
        ambig_src,
        None,
        "vault",
    )
    .expect_err("ambiguous `this.a` must fail symbol resolution");
    assert_eq!(ambig_err.error_code(), AfdecErrorCode::SymbolResolutionError);
    match &ambig_err {
        DialectError::SymbolResolution {
            candidate_namespaces,
            ..
        } => {
            assert!(
                candidate_namespaces.len() >= 3,
                "expected >= 3 colliding namespace candidates, got {:?}",
                candidate_namespaces
            );
        }
        other => panic!("expected SymbolResolution, got {other:?}"),
    }

    // 3. Surgical single-method edit targeting ONLY `ns2::a`
    let orig_sum_bytes = fix
        .abc
        .body_for_method(fix.sum_all_midx)
        .unwrap()
        .1
        .code_bytes(&fix.abc.backing_bytes)
        .to_vec();
    let orig_untouched_bytes = fix
        .abc
        .body_for_method(fix.untouched_midx)
        .unwrap()
        .1
        .code_bytes(&fix.abc.backing_bytes)
        .to_vec();

    let patched_method = format!(
        "public function bumpSecond(delta:int):int {{\n    this.ns#{}::a += delta * 10;\n    return this.ns#{}::a;\n}}",
        fix.ns2, fix.ns2
    );
    let mres = compile_method_into_abc(
        &mut fix.abc,
        fix.bump_second_midx,
        &patched_method,
        None,
        "vault",
    )
    .expect("surgical compile of bumpSecond");
    assert_eq!(mres.method_idx, fix.bump_second_midx);

    let rep = verify_abc(&fix.abc, None, "vault");
    assert!(
        rep.ok,
        "verify_abc failed after surgical edit: {:#?}",
        rep.diagnostics
    );

    // Verify zero cross-talk: compiled bytecode references `mn_a2` (ns2) ONLY, never `mn_a1` or `mn_a3`
    let (_, bumped_body) = fix.abc.body_for_method(fix.bump_second_midx).unwrap();
    let bumped_ops = decode_instructions(bumped_body.code_bytes(&fix.abc.backing_bytes)).unwrap();
    let mut touched_mns = Vec::new();
    for d in &bumped_ops {
        match d.op {
            Avm2Op::GetProperty(mn) | Avm2Op::SetProperty(mn) | Avm2Op::InitProperty(mn) => {
                touched_mns.push(mn);
            }
            _ => {}
        }
    }
    assert!(
        touched_mns.contains(&fix.mn_a2),
        "expected compiled bumpSecond to access mn_a2={}, touched={:?}",
        fix.mn_a2,
        touched_mns
    );
    assert!(
        !touched_mns.contains(&fix.mn_a1) && !touched_mns.contains(&fix.mn_a3),
        "cross-talk detected! touched={:?}, mn_a1={}, mn_a3={}",
        touched_mns,
        fix.mn_a1,
        fix.mn_a3
    );

    // Verify untouched sibling methods stayed 100% verbatim (`dirty == false`)
    let (_, sum_slot) = fix.abc.body_for_method(fix.sum_all_midx).unwrap();
    let (_, untouched_slot) = fix.abc.body_for_method(fix.untouched_midx).unwrap();
    assert!(!sum_slot.dirty);
    assert!(!untouched_slot.dirty);
    assert_eq!(
        sum_slot.code_bytes(&fix.abc.backing_bytes),
        orig_sum_bytes.as_slice()
    );
    assert_eq!(
        untouched_slot.code_bytes(&fix.abc.backing_bytes),
        orig_untouched_bytes.as_slice()
    );

    // 4. Whole-class round-trip edit via `compile_class_into_abc`: edit ONLY `untouchedHelper`
    let dec2 = decompile_class(&fix.abc, 0).expect("decompile Vault after surgical edit");
    let edited_class = dec2.source.replace("return 99;", "return 777;");
    assert_ne!(edited_class, dec2.source);
    let ures = compile_class_into_abc(&mut fix.abc, &edited_class, None, "vault")
        .expect("whole-class compile_class_into_abc");
    assert_eq!(ures.recompiled_methods, 1);
    assert!(
        ures.preserved_methods >= 2,
        "expected >= 2 preserved methods, got {}",
        ures.preserved_methods
    );
    let rep2 = verify_abc(&fix.abc, None, "vault");
    assert!(
        rep2.ok,
        "verify_abc failed after whole-class edit: {:#?}",
        rep2.diagnostics
    );
}

// ============================================================================
// Gate 2: Keywords, Invisible Control Chars, and Wild Non-UTF-8 Byte Identifiers
// ============================================================================

#[test]
fn keywords_control_chars_and_wild_bytes_identifiers_roundtrip() {
    let wild_bytes: &[u8] = &[0xFF, 0x01, 0x41];
    let hidden_utf8 = "\u{0001}\u{0007}\u{200B}_hidden";

    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "obf_ident");
    let pool = snap.cpool_mut();

    let s_empty = pool.intern_string("").unwrap();
    let s_pkg = pool.intern_string("obf").unwrap();
    let s_object = pool.intern_string("Object").unwrap();
    let s_int = pool.intern_string("int").unwrap();
    let s_cls_class = pool.intern_string("class").unwrap();
    let s_fn_if = pool.intern_string("if").unwrap();
    let s_param_ret = pool.intern_string("return").unwrap();
    let s_fld_hidden = pool.intern_string(hidden_utf8).unwrap();
    let s_fld_wild = pool
        .intern_string(AbcString::from_raw_bytes(wild_bytes))
        .unwrap();

    let ns_pub = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_pkg = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_pkg,
        })
        .unwrap();
    let mn_object = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_object,
        })
        .unwrap();
    let mn_int = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_int,
        })
        .unwrap();
    let mn_cls = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pkg,
            name: s_cls_class,
        })
        .unwrap();
    let mn_fn_if = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_fn_if,
        })
        .unwrap();
    let mn_fld_hidden = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_fld_hidden,
        })
        .unwrap();
    let mn_fld_wild = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_fld_wild,
        })
        .unwrap();

    let empty_sig = MethodInfo {
        param_types: vec![],
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    };
    snap.methods.push(Arc::new(empty_sig.clone())); // 0: sinit
    snap.methods.push(Arc::new(empty_sig.clone())); // 1: cinit
    snap.methods.push(Arc::new(empty_sig)); // 2: iinit
    snap.methods.push(Arc::new(MethodInfo {
        param_types: vec![mn_int],
        return_type: mn_int,
        name: s_fn_if,
        flags: MethodFlags(MethodFlags::HAS_PARAM_NAMES),
        options: None,
        param_names: Some(vec![s_param_ret]),
    })); // 3: `if`(`return`:int):int

    snap.instances.push(Arc::new(InstanceInfo {
        name: mn_cls,
        super_name: mn_object,
        flags: InstanceFlags::empty(),
        protected_ns: None,
        interfaces: vec![],
        iinit: 2,
        traits: vec![
            TraitInfo {
                name: mn_fld_hidden,
                attr: TraitAttr::empty(),
                data: TraitData::Slot {
                    slot_id: 1,
                    type_name: mn_int,
                    vindex: 0,
                    vkind: None,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_fld_wild,
                attr: TraitAttr::empty(),
                data: TraitData::Slot {
                    slot_id: 2,
                    type_name: mn_int,
                    vindex: 0,
                    vkind: None,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_fn_if,
                attr: TraitAttr::empty(),
                data: TraitData::Method {
                    disp_id: 0,
                    method: 3,
                },
                metadata: None,
            },
        ],
    }));
    snap.classes.push(Arc::new(ClassInfo {
        cinit: 1,
        traits: vec![],
    }));
    snap.scripts.push(Arc::new(ScriptInfo {
        init: 0,
        traits: vec![TraitInfo {
            name: mn_cls,
            attr: TraitAttr::empty(),
            data: TraitData::Class {
                slot_id: 1,
                class_idx: 0,
            },
            metadata: None,
        }],
    }));

    let sinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetScopeObject(0),
        Avm2Op::GetLex(mn_object),
        Avm2Op::PushScope,
        Avm2Op::GetLex(mn_object),
        Avm2Op::NewClass(0),
        Avm2Op::PopScope,
        Avm2Op::InitProperty(mn_cls),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();
    let cinit_code =
        encode_ops(&[Avm2Op::GetLocal0, Avm2Op::PushScope, Avm2Op::ReturnVoid]).unwrap();
    let iinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetLocal0,
        Avm2Op::ConstructSuper(0),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();
    let fn_if_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetLocal0,
        Avm2Op::GetProperty(mn_fld_hidden),
        Avm2Op::GetLocal0,
        Avm2Op::GetProperty(mn_fld_wild),
        Avm2Op::AddI,
        Avm2Op::GetLocal1,
        Avm2Op::AddI,
        Avm2Op::ReturnValue,
    ])
    .unwrap();

    for (midx, max_stack, local_count, init_sd, max_sd, code) in [
        (0u32, 2u32, 1u32, 1u32, 3u32, sinit_code),
        (1, 1, 1, 3, 4, cinit_code),
        (2, 2, 1, 4, 5, iinit_code),
        (3, 3, 2, 4, 5, fn_if_code),
    ] {
        snap.bodies.push(Arc::new(MethodBodySlot {
            method_idx: midx,
            max_stack,
            local_count,
            init_scope_depth: init_sd,
            max_scope_depth: max_sd,
            code: MethodCodeStorage::Compiled(Arc::from(code)),
            exceptions: vec![],
            traits: vec![],
            dirty: false,
        }));
    }

    // Decompile -> assert backtick escaping on keywords, invisible chars, and wild bytes
    let dec = decompile_class(&snap, 0).expect("decompile obfuscated ident class");
    assert!(dec.source.contains("class `class`"), "got:\n{}", dec.source);
    assert!(
        dec.source.contains("function `if`(`return`:int):int"),
        "got:\n{}",
        dec.source
    );
    assert!(
        dec.source.contains("`\\u0001\\u0007\\u200B_hidden`"),
        "expected lossless \\uXXXX control/zero-width escape in:\n{}",
        dec.source
    );
    assert!(
        dec.source.contains("`\\xFF\\x01A`"),
        "expected lossless \\xXX wild-byte escape in:\n{}",
        dec.source
    );

    // Parse back -> edit -> compile -> emit -> re-parse -> verify!
    let _parsed_ast =
        parse_compilation_unit(&dec.source).expect("parse decompiled obfuscated class");
    let edited = dec.source.replace(
        "return ",
        "var `function`:int = `return` + 1;\n            return `function` + ",
    );
    let mut fresh = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "obf_rebuilt");
    compile_unit_into_abc(&mut fresh, &edited, None, "obf_rebuilt")
        .expect("compile obfuscated class into fresh ABC");

    let (wire, _) = emit_abc(&fresh, &AbcEmitOptions::default()).unwrap();
    let reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let rep = verify_abc(&reparsed, None, "obf_rebuilt");
    assert!(
        rep.ok,
        "verify_abc failed on obfuscated ident class: {:#?}",
        rep.diagnostics
    );

    // Verify exact raw bytes `[0xFF, 0x01, 0x41]` and `\u{0001}\u{0007}\u{200B}_hidden` survived
    // wire round-trip untouched!
    let has_wild = reparsed
        .cpool
        .strings()
        .iter()
        .any(|s| s.raw_bytes() == wild_bytes);
    let has_hidden = reparsed
        .cpool
        .strings()
        .iter()
        .any(|s| s.as_str() == hidden_utf8);
    assert!(
        has_wild,
        "wild bytes [0xFF, 0x01, 0x41] lost during round-trip!"
    );
    assert!(
        has_hidden,
        "invisible Unicode identifier lost during round-trip!"
    );
}

// ============================================================================
// Gate 3: `newactivation` Closure + Outer `with` + `try/catch/finally` + `for each`
// ============================================================================

#[test]
fn activation_closure_try_catch_finally_foreach_and_with_scope_balance() {
    let source = r#"
package complex {
    public class ScopeStress {
        public var cleaned:Boolean = false;

        public function ScopeStress() {
            super();
        }

        public function runAll(ctx:Object, items:Array):int {
            var captured:int = 10;
            var total:int = 0;
            var fn:Function = function(v:int):int {
                captured = captured + v;
                return captured;
            };
            with (ctx) {
                try {
                    for each (var item:int in items) {
                        if (item < 0) {
                            throw new Error("neg");
                        }
                        total += fn(item);
                    }
                } catch (e:Error) {
                    total = -1;
                } finally {
                    this.cleaned = true;
                }
            }
            return total + captured;
        }

        public function earlyReturnWithTry(ctx:Object, flag:Boolean):int {
            var k:int = 5;
            var bump:Function = function():int {
                k += 1;
                return k;
            };
            with (ctx) {
                try {
                    if (flag) {
                        return bump();
                    }
                } catch (err:Error) {
                    return -99;
                } finally {
                    this.cleaned = true;
                }
            }
            return k;
        }
    }
}
"#;

    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "scope_stress");
    let ures =
        compile_unit_into_abc(&mut snap, source, None, "scope_stress").expect("compile ScopeStress");
    assert_eq!(ures.class_indices.len(), 1);

    assert!(
        snap.methods
            .iter()
            .any(|m| m.flags.contains(MethodFlags::NEED_ACTIVATION)),
        "expected NEED_ACTIVATION on closure-capturing methods"
    );

    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let hierarchy = AbcClassHierarchy::from_abc(&reparsed);
    let rep = verify_abc(&reparsed, Some(&hierarchy), "scope_stress");
    assert!(
        rep.ok,
        "verify_abc failed on activation+with+try/catch/finally+foreach: {:#?}",
        rep.diagnostics
    );

    let dec = decompile_class(&reparsed, 0).expect("decompile ScopeStress");
    let _reparsed_ast = parse_compilation_unit(&dec.source).unwrap_or_else(|e| {
        panic!(
            "decompiled ScopeStress failed to parse: {e}\nSource:\n{}",
            dec.source
        )
    });
}

// ============================================================================
// Gate 4: Irreducible 2-Entry Loop -> Partial `raw_bytecode` -> Edit Outer AS3 -> Recompile
// ============================================================================

#[test]
fn irreducible_cfg_partial_raw_bytecode_isolation_and_outer_edit_recompile() {
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "irred");
    let pool = snap.cpool_mut();

    let s_empty = pool.intern_string("").unwrap();
    let s_pkg = pool.intern_string("obf").unwrap();
    let s_cls = pool.intern_string("IrreducibleDemo").unwrap();
    let s_object = pool.intern_string("Object").unwrap();
    let s_int = pool.intern_string("int").unwrap();
    let s_bool = pool.intern_string("Boolean").unwrap();
    let s_run = pool.intern_string("run").unwrap();
    let s_seed = pool.intern_string("seed").unwrap();
    let s_flag = pool.intern_string("flag").unwrap();

    let ns_pub = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_pkg = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_pkg,
        })
        .unwrap();

    let mn_object = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_object,
        })
        .unwrap();
    let mn_int = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_int,
        })
        .unwrap();
    let mn_bool = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_bool,
        })
        .unwrap();
    let mn_cls = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pkg,
            name: s_cls,
        })
        .unwrap();
    let mn_run = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_run,
        })
        .unwrap();

    let empty_sig = MethodInfo {
        param_types: vec![],
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    };
    snap.methods.push(Arc::new(empty_sig.clone())); // 0: sinit
    snap.methods.push(Arc::new(empty_sig.clone())); // 1: cinit
    snap.methods.push(Arc::new(empty_sig)); // 2: iinit
    snap.methods.push(Arc::new(MethodInfo {
        param_types: vec![mn_int, mn_bool],
        return_type: mn_int,
        name: s_run,
        flags: MethodFlags(MethodFlags::HAS_PARAM_NAMES),
        options: None,
        param_names: Some(vec![s_seed, s_flag]),
    })); // 3: run(seed:int, flag:Boolean):int

    snap.instances.push(Arc::new(InstanceInfo {
        name: mn_cls,
        super_name: mn_object,
        flags: InstanceFlags::empty(),
        protected_ns: None,
        interfaces: vec![],
        iinit: 2,
        traits: vec![TraitInfo {
            name: mn_run,
            attr: TraitAttr::empty(),
            data: TraitData::Method {
                disp_id: 0,
                method: 3,
            },
            metadata: None,
        }],
    }));
    snap.classes.push(Arc::new(ClassInfo {
        cinit: 1,
        traits: vec![],
    }));
    snap.scripts.push(Arc::new(ScriptInfo {
        init: 0,
        traits: vec![TraitInfo {
            name: mn_cls,
            attr: TraitAttr::empty(),
            data: TraitData::Class {
                slot_id: 1,
                class_idx: 0,
            },
            metadata: None,
        }],
    }));

    // Build irreducible 2-entry loop (instruction-indexed RelocCode):
    // B0   [0..=8]:   acc = seed ^ 0x5A; if (flag) goto L_B2 else fallthrough L_B1
    // L_B1 [9..=16]:  acc += 3; if (acc < 100) goto L_B2 else goto L_B3
    // L_B2 [17..=23]: acc += 5; if (acc < 120) goto L_B1 else fallthrough L_B3
    // L_B3 [24..=27]: return acc + 1
    let l_b1 = RelocLabel(9);
    let l_b2 = RelocLabel(17);
    let l_b3 = RelocLabel(24);
    let rc = RelocCode {
        instrs: vec![
            // B0 [0..=8]
            RelocInstr::Op(Avm2Op::GetLocal0),      // 0
            RelocInstr::Op(Avm2Op::PushScope),      // 1
            RelocInstr::Op(Avm2Op::GetLocal1),      // 2: seed
            RelocInstr::Op(Avm2Op::PushByte(0x5A)), // 3
            RelocInstr::Op(Avm2Op::BitXor),         // 4
            RelocInstr::Op(Avm2Op::ConvertI),       // 5
            RelocInstr::Op(Avm2Op::SetLocal3),      // 6: acc = seed ^ 0x5A
            RelocInstr::Op(Avm2Op::GetLocal2),      // 7: flag
            RelocInstr::Branch {
                opcode: 0x11, // iftrue
                target: RelocTarget::Label(l_b2),
            }, // 8
            // L_B1 [9..=16]
            RelocInstr::Op(Avm2Op::GetLocal3),      // 9
            RelocInstr::Op(Avm2Op::PushByte(3)),    // 10
            RelocInstr::Op(Avm2Op::AddI),           // 11
            RelocInstr::Op(Avm2Op::SetLocal3),      // 12
            RelocInstr::Op(Avm2Op::GetLocal3),      // 13
            RelocInstr::Op(Avm2Op::PushByte(100)),  // 14
            RelocInstr::Branch {
                opcode: 0x15, // iflt
                target: RelocTarget::Label(l_b2),
            }, // 15
            RelocInstr::Branch {
                opcode: 0x10, // jump
                target: RelocTarget::Label(l_b3),
            }, // 16
            // L_B2 [17..=23]
            RelocInstr::Op(Avm2Op::GetLocal3),      // 17
            RelocInstr::Op(Avm2Op::PushByte(5)),    // 18
            RelocInstr::Op(Avm2Op::AddI),           // 19
            RelocInstr::Op(Avm2Op::SetLocal3),      // 20
            RelocInstr::Op(Avm2Op::GetLocal3),      // 21
            RelocInstr::Op(Avm2Op::PushByte(120)),  // 22
            RelocInstr::Branch {
                opcode: 0x15, // iflt
                target: RelocTarget::Label(l_b1),
            }, // 23
            // L_B3 [24..=27] (clean tail)
            RelocInstr::Op(Avm2Op::GetLocal3),      // 24
            RelocInstr::Op(Avm2Op::PushByte(1)),    // 25
            RelocInstr::Op(Avm2Op::AddI),           // 26
            RelocInstr::Op(Avm2Op::ReturnValue),    // 27
        ],
        exceptions: vec![],
    };

    let (irred_code, _) = rc.encode().unwrap();

    let sinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetScopeObject(0),
        Avm2Op::GetLex(mn_object),
        Avm2Op::PushScope,
        Avm2Op::GetLex(mn_object),
        Avm2Op::NewClass(0),
        Avm2Op::PopScope,
        Avm2Op::InitProperty(mn_cls),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();
    let cinit_code =
        encode_ops(&[Avm2Op::GetLocal0, Avm2Op::PushScope, Avm2Op::ReturnVoid]).unwrap();
    let iinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetLocal0,
        Avm2Op::ConstructSuper(0),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();

    for (midx, max_stack, local_count, init_sd, max_sd, code) in [
        (0u32, 2u32, 1u32, 1u32, 3u32, sinit_code),
        (1, 1, 1, 3, 4, cinit_code),
        (2, 2, 1, 4, 5, iinit_code),
        (3, 4, 4, 4, 5, irred_code),
    ] {
        snap.bodies.push(Arc::new(MethodBodySlot {
            method_idx: midx,
            max_stack,
            local_count,
            init_scope_depth: init_sd,
            max_scope_depth: max_sd,
            code: MethodCodeStorage::Compiled(Arc::from(code)),
            exceptions: vec![],
            traits: vec![],
            dirty: false,
        }));
    }

    let rep0 = verify_abc(&snap, None, "irred");
    assert!(
        rep0.ok,
        "handcrafted irreducible ABC must verify: {:#?}",
        rep0.diagnostics
    );

    // Decompile -> must emit partial `raw_bytecode(...)` while preserving outer high-level AS3!
    let dec = decompile_class(&snap, 0).expect("decompile irreducible class");
    assert_eq!(
        dec.raw_block_count, 1,
        "expected exactly 1 isolated raw_bytecode block in:\n{}",
        dec.source
    );
    assert!(
        dec.source.contains("raw_bytecode("),
        "expected raw_bytecode(...) in:\n{}",
        dec.source
    );
    let rb_pos = dec.source.find("raw_bytecode(").unwrap();
    let before_rb = &dec.source[..rb_pos];
    let after_rb = &dec.source[rb_pos..];
    assert!(
        before_rb.contains("seed ^ 90") || before_rb.contains("seed ^ 0x5A"),
        "expected high-level `seed ^ 90` setup preserved BEFORE raw_bytecode:\n{}",
        dec.source
    );
    assert!(
        after_rb.contains("return "),
        "expected high-level `return` preserved AFTER raw_bytecode:\n{}",
        dec.source
    );

    // Edit outer high-level AS3 BEFORE and AFTER the `raw_bytecode` block and recompile!
    let edited = dec
        .source
        .replace(
            "raw_bytecode(",
            "var bonus:int = 777;\n            raw_bytecode(",
        )
        .replace("return ", "return bonus + ");

    let ures = compile_class_into_abc(&mut snap, &edited, None, "irred")
        .expect("recompile irreducible class with edited outer AS3");
    assert_eq!(ures.recompiled_methods, 1);

    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let rep1 = verify_abc(&reparsed, None, "irred");
    assert!(
        rep1.ok,
        "verify_abc failed after outer edit around raw_bytecode: {:#?}",
        rep1.diagnostics
    );
}

// ============================================================================
// Gate 5: Full AS3 Language Constructs, Colliding Imports, and Adding New Members/Classes
// ============================================================================

#[test]
fn full_as3_language_constructs_and_new_member_addition() {
    let source = r#"
package game.core {
    import flash.events.Event;
    import starling.events.Event;

    [Embed(source="hero.png")]
    public class Hero extends Object {
        public static const MAX_HP:int = 100;
        private var _hp:int = 50;
        public var tags:Vector.<String>;
        public var grid:Vector.<Vector.<int>>;

        public function Hero(initialHp:int = 50, ...rest) {
            super();
            this._hp = initialHp;
            this.tags = new Vector.<String>();
            this.grid = new Vector.<Vector.<int>>();
        }

        public function get hp():int {
            return this._hp;
        }

        public function set hp(val:int):void {
            this._hp = val < 0 ? 0 : (val > Hero.MAX_HP ? Hero.MAX_HP : val);
        }

        public function dispatchEvents(a:flash.events.Event, b:starling.events.Event):Boolean {
            return a != null && b != null;
        }

        public function crunch(n:int, obj:Object, list:Array, mode:String):int {
            var acc:int = 0;
            var nums:Vector.<int> = new <int>[10, 20, 30];
            var arr:Array = [1, 2, 3];
            var meta:Object = { label: "hero", power: 7 };

            if (n < 0) {
                acc = -1;
            } else if (n == 0) {
                acc = 0;
            } else {
                acc = n;
            }

            var w:int = 0;
            while (w < 3) {
                acc += nums[w];
                w++;
            }

            do {
                acc--;
            } while (acc > 1000);

            outer: for (var i:int = 0; i < n; i++) {
                if (i == 2) {
                    continue outer;
                }
                if (i == 5) {
                    break outer;
                }
                acc += i;
            }

            for (var k:String in obj) {
                if (k in meta) {
                    acc += 1;
                }
            }

            for each (var v:* in list) {
                if (v is int) {
                    acc += int(v);
                }
            }

            switch (mode) {
                case "fast":
                case "turbo":
                    acc <<= 1;
                    break;
                case "slow":
                    acc >>= 1;
                    break;
                default:
                    acc ^= 3;
                    break;
            }

            acc |= 1;
            acc &= 0xFFFF;
            var t:String = typeof obj;
            if (t == "object" && arr.length > 0) {
                delete meta.label;
            }
            return acc;
        }
    }
}
"#;

    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "hero");
    let ures =
        compile_unit_into_abc(&mut snap, source, None, "hero").expect("compile full AS3 Hero class");
    assert_eq!(ures.class_indices.len(), 1);

    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let mut reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let hierarchy = AbcClassHierarchy::from_abc(&reparsed);
    let rep = verify_abc(&reparsed, Some(&hierarchy), "hero");
    assert!(
        rep.ok,
        "verify_abc failed on full AS3 Hero: {:#?}",
        rep.diagnostics
    );

    // Decompile Hero and confirm colliding imports, metadata, Vector.<Vector.<int>>, getters/setters
    let dec = decompile_class(&reparsed, 0).expect("decompile Hero");
    assert!(
        dec.source.contains("[Embed(source=\"hero.png\")]"),
        "missing [Embed] metadata in:\n{}",
        dec.source
    );
    assert!(
        dec.source.contains("Vector.<Vector.<int>>"),
        "missing nested Vector.<Vector.<int>> in:\n{}",
        dec.source
    );
    assert!(
        dec.source.contains("flash.events.Event") && dec.source.contains("starling.events.Event"),
        "missing package-qualified colliding imports in:\n{}",
        dec.source
    );
    assert!(
        dec.source.contains("function get hp") && dec.source.contains("function set hp"),
        "missing getter/setter in:\n{}",
        dec.source
    );
    let _parsed = parse_compilation_unit(&dec.source).unwrap_or_else(|e| {
        panic!(
            "decompiled Hero failed to parse: {e}\nSource:\n{}",
            dec.source
        )
    });

    // Add a brand-new field and a brand-new method to Hero via `compile_class_into_abc`!
    let insert_at = dec.source.rfind('}').unwrap(); // package closing brace
    let cls_close = dec.source[..insert_at].rfind('}').unwrap(); // class closing brace
    let mut extended = String::new();
    extended.push_str(&dec.source[..cls_close]);
    extended.push_str(
        "\n        private var extraScore:int = 42;\n        public function computeExtra(m:int):int {\n            return this.extraScore * m + this.hp;\n        }\n",
    );
    extended.push_str(&dec.source[cls_close..]);

    let ures2 = compile_class_into_abc(&mut reparsed, &extended, Some(&hierarchy), "hero")
        .expect("add new field & method to Hero");
    assert_eq!(ures2.added_fields, 1);
    assert_eq!(ures2.added_methods, 1);
    assert!(
        ures2.preserved_methods >= 3,
        "expected >= 3 preserved methods, got {}",
        ures2.preserved_methods
    );

    // Also add a brand-new sibling class into the same ABC snapshot!
    let sidekick = r#"
package game.core {
    public class Sidekick {
        public function assist(x:int):int {
            return x + 100;
        }
    }
}
"#;
    let ures3 = compile_unit_into_abc(&mut reparsed, sidekick, None, "hero")
        .expect("add brand-new Sidekick class");
    assert_eq!(ures3.class_indices.len(), 1);
    assert_eq!(reparsed.instances.len(), 2);

    let (wire2, _) = emit_abc(&reparsed, &AbcEmitOptions::default()).unwrap();
    let reparsed2 = parse_abc_standalone(AbcId(0), &wire2).unwrap();
    let hierarchy2 = AbcClassHierarchy::from_abc(&reparsed2);
    let rep2 = verify_abc(&reparsed2, Some(&hierarchy2), "hero");
    assert!(
        rep2.ok,
        "verify_abc failed after adding new field, method, and class: {:#?}",
        rep2.diagnostics
    );
}

// ============================================================================
// Red-Team Audit 6: Deeply Nested Generic `Vector.<Vector.<Vector.<T>>>`
// Right-Angle Bracket Token Splitting & Shift Operator Disambiguation
// ============================================================================

#[test]
fn redteam_nested_generic_vector_token_splitting_and_bijection() {
    let source = r#"
package audit.generics {
    public class MatrixCube {
        public var grid2:Vector.<Vector.<int>>;
        public var cube3:Vector.<Vector.<Vector.<String>>>;

        public function MatrixCube() {
            super();
            this.grid2 = new Vector.<Vector.<int>>();
            this.cube3 = new Vector.<Vector.<Vector.<String>>>();
        }

        public function transform(x:Object, mask:int, u:uint):int {
            var tight2:Vector.<Vector.<int>>=new <Vector.<int>>[new <int>[1, 2]];
            var tight3:Vector.<Vector.<Vector.<String>>>=null;
            if (x is Vector.<Vector.<int>>) {
                tight2 = x as Vector.<Vector.<int>>;
            }
            if (x is Vector.<Vector.<Vector.<String>>>) {
                tight3 = x as Vector.<Vector.<Vector.<String>>>;
            }
            var s1:int = mask >> 2;
            var s2:uint = u >>> 3;
            s1 >>= 1;
            s2 >>>= 1;
            if (s1 >= 0 && tight2 != null && tight3 == null) {
                return s1 + int(s2);
            }
            return 0;
        }
    }
}
"#;

    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "nested_vec");
    compile_unit_into_abc(&mut snap, source, None, "nested_vec")
        .expect("compile triple-nested Vector class");

    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let mut reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let hierarchy = AbcClassHierarchy::from_abc(&reparsed);
    let rep = verify_abc(&reparsed, Some(&hierarchy), "nested_vec");
    assert!(
        rep.ok,
        "verify_abc failed on MatrixCube: {:#?}",
        rep.diagnostics
    );

    let dec = decompile_class(&reparsed, 0).expect("decompile MatrixCube");
    assert!(
        dec.source.contains("Vector.<Vector.<int>>")
            && dec.source.contains("Vector.<Vector.<Vector.<String>>>"),
        "expected nested Vector types in decompiled output:\n{}",
        dec.source
    );
    parse_compilation_unit(&dec.source).unwrap_or_else(|e| {
        panic!(
            "re-parse failed on decompiled MatrixCube: {e}\nSource:\n{}",
            dec.source
        )
    });

    // Verbatim closed-loop class recompile preserves all methods without drift
    let res = compile_class_into_abc(&mut reparsed, &dec.source, Some(&hierarchy), "nested_vec")
        .expect("verbatim class recompile on MatrixCube");
    assert_eq!(res.recompiled_methods, 0);
    assert!(res.preserved_methods >= 2);
}

// ============================================================================
// Red-Team Audit 7: Complex LHS Single-Evaluation & Numeric `++`/`--` Semantics
// ============================================================================

#[test]
fn redteam_complex_lhs_single_eval_and_numeric_inc_dec_semantics() {
    let source = r#"
package audit.lhs {
    public class EvalProbe {
        private var calls:int = 0;

        public function EvalProbe() {
            super();
        }

        private function nextIdx():int {
            this.calls = this.calls + 1;
            return 0;
        }

        public function postInc(arr:Array):Number {
            return arr[this.nextIdx()]++;
        }

        public function preInc(arr:Array):Number {
            return ++arr[this.nextIdx()];
        }

        public function compoundAdd(arr:Array):int {
            arr[this.nextIdx()] += 10;
            return this.calls;
        }

        public function logicalAndAssign(arr:Array, rhs:Boolean):Boolean {
            return arr[this.nextIdx()] &&= rhs;
        }

        public function logicalOrAssign(arr:Array, rhs:Object):Object {
            return arr[this.nextIdx()] ||= rhs;
        }
    }
}
"#;

    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "lhs_probe");
    compile_unit_into_abc(&mut snap, source, None, "lhs_probe").expect("compile EvalProbe");

    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let mut reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let hierarchy = AbcClassHierarchy::from_abc(&reparsed);
    let rep = verify_abc(&reparsed, Some(&hierarchy), "lhs_probe");
    assert!(rep.ok, "verify_abc failed on EvalProbe: {:#?}", rep.diagnostics);

    // Helper: inspect compiled bytecode for a named instance method
    let inspect_method_ops = |abc: &AbcFileSnapshot, method_name: &str| -> Vec<Avm2Op> {
        for tr in &abc.instances[0].traits {
            let mname = match abc.cpool.get_multiname(tr.name).unwrap().unwrap() {
                MultinameInfo::QName { name, .. } => {
                    abc.cpool.get_string(*name).unwrap().unwrap().as_str()
                }
                _ => "",
            };
            if mname == method_name {
                if let TraitData::Method { method, .. } = tr.data {
                    let (_, body) = abc.body_for_method(method).unwrap();
                    let decoded =
                        decode_instructions(body.code_bytes(&abc.backing_bytes)).unwrap();
                    return decoded.into_iter().map(|d| d.op).collect();
                }
            }
        }
        panic!("method {method_name} not found");
    };

    for mname in [
        "postInc",
        "preInc",
        "compoundAdd",
        "logicalAndAssign",
        "logicalOrAssign",
    ] {
        let ops = inspect_method_ops(&reparsed, mname);
        let call_count = ops
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    Avm2Op::CallProperty { .. }
                        | Avm2Op::CallPropVoid { .. }
                        | Avm2Op::CallPropLex { .. }
                )
            })
            .count();
        assert_eq!(
            call_count, 1,
            "method `{mname}` must evaluate `this.nextIdx()` AT MOST ONCE, got {call_count} calls in ops: {ops:?}"
        );
    }

    for inc_m in ["postInc", "preInc"] {
        let ops = inspect_method_ops(&reparsed, inc_m);
        assert!(
            ops.iter().any(|op| matches!(op, Avm2Op::Increment)),
            "`{inc_m}` must emit numeric `Increment` opcode, got: {ops:?}"
        );
        assert!(
            !ops.iter().any(|op| matches!(op, Avm2Op::Add)),
            "`{inc_m}` must NOT emit string-concatenating `Add` opcode, got: {ops:?}"
        );
    }

    // Full decompile -> parse -> recompile closed loop
    let dec = decompile_class(&reparsed, 0).expect("decompile EvalProbe");
    parse_compilation_unit(&dec.source).expect("parse decompiled EvalProbe");
    compile_class_into_abc(&mut reparsed, &dec.source, Some(&hierarchy), "lhs_probe")
        .expect("recompile EvalProbe");
}

// ============================================================================
// Red-Team Audit 8: `with` + `try/catch/finally` Abrupt Unwind (`popscope`) &
// Multi-Catch Distinct Types Sharing Variable Name `e`
// ============================================================================

#[test]
fn redteam_with_try_catch_finally_abrupt_popscope_and_multicatch_types() {
    let source = r#"
package audit.scopes {
    public class ScopeMaze {
        public function ScopeMaze() {
            super();
        }

        public function runMaze(env1:Object, env2:Object, n:int):int {
            var total:int = 0;
            var bump:Function = function(d:int):int {
                total = total + d;
                return total;
            };
            with (env1) {
                outer: for (var i:int = 0; i < n; i++) {
                    try {
                        with (env2) {
                            if (i == 1) {
                                continue outer;
                            }
                            if (i == 2) {
                                break outer;
                            }
                            if (i == 3) {
                                return bump(77);
                            }
                            total = bump(1);
                        }
                    } catch (e:TypeError) {
                        total = bump(-10);
                    } catch (e:Error) {
                        total = bump(-20);
                    } finally {
                        total = total + 1;
                    }
                }
            }
            return total;
        }

        public function returnInsideFinally(ctx:Object, guard:Object, flag:Boolean):int {
            with (ctx) {
                try {
                    if (flag) {
                        return 10;
                    }
                } catch (e:RangeError) {
                    return 20;
                } catch (e:Error) {
                    return 30;
                } finally {
                    with (guard) {
                        if (!flag) {
                            return 99;
                        }
                    }
                }
            }
            return 0;
        }
    }
}
"#;

    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "scope_maze");
    compile_unit_into_abc(&mut snap, source, None, "scope_maze")
        .expect("compile ScopeMaze without infinite recursion or scope mismatch");

    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let mut reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let hierarchy = AbcClassHierarchy::from_abc(&reparsed);
    let rep = verify_abc(&reparsed, Some(&hierarchy), "scope_maze");
    assert!(
        rep.ok,
        "verify_abc failed on ScopeMaze (popscope / catch scope / multi-catch type): {:#?}",
        rep.diagnostics
    );

    // Decompile -> parse -> recompile every method in ScopeMaze and re-verify!
    let dec = decompile_class(&reparsed, 0).expect("decompile ScopeMaze");
    parse_compilation_unit(&dec.source).unwrap_or_else(|e| {
        panic!("failed to parse decompiled ScopeMaze: {e}\n{}", dec.source)
    });
    for tr in reparsed.instances[0].traits.clone() {
        if let TraitData::Method { method, .. } = tr.data {
            let mdec = afdec_avm2::decompile_method(&reparsed, method).unwrap();
            compile_method_into_abc(&mut reparsed, method, &mdec.source, Some(&hierarchy), "scope_maze")
                .unwrap_or_else(|e| {
                    panic!("closed-loop compile_method_into_abc failed on method#{method}: {e}\n{}", mdec.source)
                });
        }
    }
    let rep2 = verify_abc(&reparsed, Some(&hierarchy), "scope_maze");
    assert!(rep2.ok, "verify_abc failed after ScopeMaze closed-loop recompile: {:#?}", rep2.diagnostics);
}

// ============================================================================
// Red-Team Audit 9: Lexical Shadowing, Outer Activation Closure Capture vs
// Private Class Traits, & Local Variable Shadowing Package Name
// ============================================================================

#[test]
fn redteam_lexical_shadowing_closure_capture_and_package_name_collision() {
    let helper_pkg = r#"
package item {
    public class Helper {
        public static function ping():int {
            return 1;
        }
    }
}
"#;
    let game_src = r#"
package game {
    import item.Helper;

    public class Order {
        public var x:Number = 0;
        public var y:Number = 0;
        private var secret:int = 999;

        public function Order(x:Number = 1, y:Number = 2) {
            super();
            this.x = x;
            this.y = y;
        }

        public function moveTo(x:Number, y:Number):void {
            this.x = x;
            this.y = y;
        }

        public function makeCounter(secret:int):Function {
            return function(dx:int):int {
                secret += dx;
                return secret;
            };
        }

        public function sumBag(bag:Object):int {
            var item:Object = bag;
            return int(item.count) + Helper.ping();
        }
    }
}
"#;

    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "shadow");
    compile_unit_into_abc(&mut snap, helper_pkg, None, "shadow").expect("compile item.Helper");
    compile_unit_into_abc(&mut snap, game_src, None, "shadow").expect("compile game.Order");

    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let mut reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let hierarchy = AbcClassHierarchy::from_abc(&reparsed);
    let rep = verify_abc(&reparsed, Some(&hierarchy), "shadow");
    assert!(rep.ok, "verify_abc failed on game.Order: {:#?}", rep.diagnostics);

    // 1. Inspect `sumBag` bytecode: `item.count` MUST read local variable `item`, NOT `GetLex(QName("item", "count"))`!
    let order_inst = &reparsed.instances[1];
    let mut sum_bag_midx = None;
    let mut make_counter_midx = None;
    let mut move_to_midx = None;
    for tr in &order_inst.traits {
        if let MultinameInfo::QName { name, .. } =
            reparsed.cpool.get_multiname(tr.name).unwrap().unwrap()
        {
            let nm = reparsed.cpool.get_string(*name).unwrap().unwrap().as_str();
            if let TraitData::Method { method, .. } = tr.data {
                match nm {
                    "sumBag" => sum_bag_midx = Some(method),
                    "makeCounter" => make_counter_midx = Some(method),
                    "moveTo" => move_to_midx = Some(method),
                    _ => {}
                }
            }
        }
    }

    let (_, sum_body) = reparsed.body_for_method(sum_bag_midx.unwrap()).unwrap();
    let sum_ops = decode_instructions(sum_body.code_bytes(&reparsed.backing_bytes)).unwrap();
    for d in &sum_ops {
        if let Avm2Op::GetLex(mn) = d.op {
            if let MultinameInfo::QName { ns, name } =
                reparsed.cpool.get_multiname(mn).unwrap().unwrap()
            {
                let ns_uri = reparsed
                    .cpool
                    .get_namespace(*ns)
                    .unwrap()
                    .and_then(|n| reparsed.cpool.get_string(n.name).unwrap())
                    .map(|s| s.as_str())
                    .unwrap_or("");
                let sym = reparsed.cpool.get_string(*name).unwrap().unwrap().as_str();
                assert!(
                    !(ns_uri == "item" && sym == "count"),
                    "`item.count` was falsely hijacked as package QName `item::count`!"
                );
            }
        }
    }

    // 2. Inspect inner closure created by `makeCounter`: `secret` MUST resolve via `PackageNamespace("")`
    //    (matching outer activation slot), NEVER `PrivateNs("game:Order")`!
    let (_, mc_body) = reparsed.body_for_method(make_counter_midx.unwrap()).unwrap();
    let mc_ops = decode_instructions(mc_body.code_bytes(&reparsed.backing_bytes)).unwrap();
    let closure_midx = mc_ops
        .iter()
        .find_map(|d| match d.op {
            Avm2Op::NewFunction(m) => Some(m),
            _ => None,
        })
        .expect("makeCounter must emit NewFunction");
    let (_, cl_body) = reparsed.body_for_method(closure_midx).unwrap();
    let cl_ops = decode_instructions(cl_body.code_bytes(&reparsed.backing_bytes)).unwrap();
    for d in &cl_ops {
        let mn_opt = match d.op {
            Avm2Op::GetLex(mn)
            | Avm2Op::FindPropStrict(mn)
            | Avm2Op::FindProperty(mn)
            | Avm2Op::GetProperty(mn)
            | Avm2Op::SetProperty(mn) => Some(mn),
            _ => None,
        };
        if let Some(mn) = mn_opt {
            if let Some(MultinameInfo::QName { ns, name }) =
                reparsed.cpool.get_multiname(mn).unwrap()
            {
                let sym = reparsed.cpool.get_string(*name).unwrap().unwrap().as_str();
                if sym == "secret" {
                    let ns_info = reparsed.cpool.get_namespace(*ns).unwrap().unwrap();
                    assert_ne!(
                        ns_info.kind,
                        NamespaceKind::PrivateNs,
                        "captured outer activation variable `secret` was falsely hijacked by class PrivateNs!"
                    );
                }
            }
        }
    }

    // 3. Decompile `Order` and verify `moveTo(x:Number, y:Number)` preserves `this.x = x;` (no `x_2` desync!)
    let dec = decompile_class(&reparsed, 1).expect("decompile game.Order");
    assert!(
        !dec.source.contains("x_2") && !dec.source.contains("y_2"),
        "parameter sharing name with field must NOT desync to undeclared `x_2`:\n{}",
        dec.source
    );
    let mdec_move = afdec_avm2::decompile_method(&reparsed, move_to_midx.unwrap()).unwrap();
    compile_method_into_abc(
        &mut reparsed,
        move_to_midx.unwrap(),
        &mdec_move.source,
        Some(&hierarchy),
        "shadow",
    )
    .expect("verbatim recompile moveTo(x, y)");
    let mdec_counter = afdec_avm2::decompile_method(&reparsed, make_counter_midx.unwrap()).unwrap();
    compile_method_into_abc(
        &mut reparsed,
        make_counter_midx.unwrap(),
        &mdec_counter.source,
        Some(&hierarchy),
        "shadow",
    )
    .expect("verbatim recompile makeCounter closure");

    let rep2 = verify_abc(&reparsed, Some(&hierarchy), "shadow");
    assert!(rep2.ok, "verify_abc failed after Order closed-loop recompile: {:#?}", rep2.diagnostics);
}

// ============================================================================
// Red-Team Audit 10: `raw_bytecode` Extreme Pool Refs (`±Infinity`, `NaN`, `-0.0`,
// `.try` + `newcatch`) & Obfuscated Literal/Modifier Identifier Escaping
// ============================================================================

#[test]
fn redteam_raw_bytecode_extreme_pool_refs_and_reserved_literal_escaping() {
    let source = r#"
package audit.raw {
    public class ExtremeRaw {
        public var `NaN`:int = 1;
        public var `Infinity`:int = 2;
        public var `undefined`:int = 3;
        public var `static`:int = 4;
        public var `override`:int = 5;

        public function ExtremeRaw() {
            super();
        }

        public function `final`(seed:int):Number {
            var res:Number = 0;
            raw_bytecode(in: [seed:int], out: [res:Number], stack_delta: 0) {
                .try L_try_s..L_try_e catch L_catch type Error var err
            L_try_s:
                pushdouble bits#0x7FF0000000000000
                pushdouble bits#0xFFF0000000000000
                pushdouble bits#0x7FF8000000000000
                pushdouble bits#0x8000000000000000
                pop
                pop
                pop
                setlocal res
            L_try_e:
                jump L_done
            L_catch:
                getlocal_0
                pushscope
                newcatch exc#0
                pop
                pop
                pushdouble 0.0
                setlocal res
            L_done:
            }
            return res + this.`NaN` + this.`Infinity` + this.`undefined` + this.`static` + this.`override`;
        }
    }
}
"#;

    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "extreme_raw");
    compile_unit_into_abc(&mut snap, source, None, "extreme_raw")
        .expect("compile ExtremeRaw with ±Infinity/NaN/-0.0 and backtick literal identifiers");

    let (wire, _) = emit_abc(&snap, &AbcEmitOptions::default()).unwrap();
    let mut reparsed = parse_abc_standalone(AbcId(0), &wire).unwrap();
    let hierarchy = AbcClassHierarchy::from_abc(&reparsed);
    let rep = verify_abc(&reparsed, Some(&hierarchy), "extreme_raw");
    assert!(
        rep.ok,
        "verify_abc failed on ExtremeRaw: {:#?}",
        rep.diagnostics
    );

    let dec = decompile_class(&reparsed, 0).expect("decompile ExtremeRaw");
    for escaped in ["`NaN`", "`Infinity`", "`undefined`", "`static`", "`override`", "`final`"] {
        assert!(
            dec.source.contains(escaped),
            "expected backtick-escaped identifier {escaped} in:\n{}",
            dec.source
        );
    }
    parse_compilation_unit(&dec.source).unwrap_or_else(|e| {
        panic!("re-parse failed on decompiled ExtremeRaw: {e}\n{}", dec.source)
    });

    // Recompile the decompiled method verbatim and re-verify
    let final_midx = match reparsed.instances[0]
        .traits
        .iter()
        .find_map(|tr| match tr.data {
            TraitData::Method { method, .. } => Some(method),
            _ => None,
        }) {
        Some(m) => m,
        None => panic!("method `final` not found"),
    };
    let mdec = afdec_avm2::decompile_method(&reparsed, final_midx).unwrap();
    compile_method_into_abc(
        &mut reparsed,
        final_midx,
        &mdec.source,
        Some(&hierarchy),
        "extreme_raw",
    )
    .unwrap_or_else(|e| {
        panic!(
            "closed-loop recompile failed on ExtremeRaw.`final`: {e}\n{}",
            mdec.source
        )
    });
    let rep2 = verify_abc(&reparsed, Some(&hierarchy), "extreme_raw");
    assert!(rep2.ok, "verify_abc failed after ExtremeRaw closed-loop: {:#?}", rep2.diagnostics);
}

// ============================================================================
// Gate 9: 100-Method Class Zero-Truncation Open-NsSet & CoW Semantic Index Gates
// ============================================================================

#[test]
fn synthetic_100_method_class_late_frame95_open_nsset_zero_truncation() {
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "timeline_100");
    let pool = snap.cpool_mut();

    let s_empty = pool.intern_string("").unwrap();
    let s_object = pool.intern_string("Object").unwrap();
    let s_void = pool.intern_string("void").unwrap();
    let s_int = pool.intern_string("int").unwrap();
    let s_cls = pool.intern_string("Timeline100").unwrap();
    let s_late_pkg = pool.intern_string("com.late.frame95").unwrap();
    let s_late_sym = pool.intern_string("lateFrame95Api").unwrap();
    let s_probe_sym = pool.intern_string("lateFrame95DynamicCall").unwrap();

    let ns_root_pub = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_root_internal = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageInternalNs,
            name: s_empty,
        })
        .unwrap();
    let ns_prot = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::ProtectedNamespace,
            name: s_cls,
        })
        .unwrap();
    let ns_late_95 = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_late_pkg,
        })
        .unwrap();

    // Create 10 distinct early package open NsSets across methods 1..=20 and > 16 KiB of earlier
    // bytecode so ANY heuristic limit (12 methods / 8 KiB / 6 NsSets) would truncate well before #95!
    let mut early_open_mns: Vec<u32> = Vec::new();
    for k in 0..10 {
        let sp = pool.intern_string(format!("com.early.pkg{k}")).unwrap();
        let nsp = pool
            .intern_namespace(NamespaceInfo {
                kind: NamespaceKind::PackageNamespace,
                name: sp,
            })
            .unwrap();
        let set_k = pool
            .intern_ns_set(afdec_avm2::NsSet::new(vec![
                ns_root_pub,
                ns_root_internal,
                nsp,
            ]))
            .unwrap();
        let sym_k = pool.intern_string(format!("earlyHelper{k}")).unwrap();
        let mn_k = pool
            .intern_multiname(MultinameInfo::Multiname {
                name: sym_k,
                ns_set: set_k,
            })
            .unwrap();
        early_open_mns.push(mn_k);
    }

    // Open Multiname uniquely referenced ONLY inside method #95 (1-based frame95)!
    let set_95 = pool
        .intern_ns_set(afdec_avm2::NsSet::new(vec![
            ns_root_pub,
            ns_root_internal,
            ns_late_95,
        ]))
        .unwrap();
    let mn_late_95 = pool
        .intern_multiname(MultinameInfo::Multiname {
            name: s_late_sym,
            ns_set: set_95,
        })
        .unwrap();

    let mn_object = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_root_pub,
            name: s_object,
        })
        .unwrap();
    let mn_void = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_root_pub,
            name: s_void,
        })
        .unwrap();
    let mn_int = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_root_pub,
            name: s_int,
        })
        .unwrap();
    let mn_cls = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_root_pub,
            name: s_cls,
        })
        .unwrap();

    // Reserve method 0 = sinit, method 1 = cinit, method 2 = iinit
    for _ in 0..3 {
        snap.methods.push(Arc::new(MethodInfo {
            param_types: Vec::new(),
            return_type: mn_void,
            name: 0,
            flags: MethodFlags::empty(),
            options: None,
            param_names: None,
        }));
    }

    // Methods 1..=100 (method_idx = 2 + frame_no, so frame 10 -> midx 12, frame 95 -> midx 97)
    let mut inst_traits = Vec::with_capacity(100);
    for frame_no in 1..=100usize {
        let mname_s = snap
            .cpool_mut()
            .intern_string(format!("frame{frame_no}"))
            .unwrap();
        let mname_mn = snap
            .cpool_mut()
            .intern_multiname(MultinameInfo::QName {
                ns: ns_root_pub,
                name: mname_s,
            })
            .unwrap();
        let midx = snap.methods.len() as u32;
        snap.methods.push(Arc::new(MethodInfo {
            param_types: Vec::new(),
            return_type: mn_int,
            name: mname_s,
            flags: MethodFlags::empty(),
            options: None,
            param_names: None,
        }));
        inst_traits.push(TraitInfo {
            name: mname_mn,
            attr: TraitAttr::empty(),
            data: TraitData::Method {
                disp_id: 0,
                method: midx,
            },
            metadata: None,
        });

        let mut ops = vec![Avm2Op::GetLocal0, Avm2Op::PushScope];
        if frame_no <= 20 {
            let early_mn = early_open_mns[(frame_no - 1) % early_open_mns.len()];
            // Pad bytecode size (> 600 bytes per early method -> > 12 KiB before frame 21!)
            for _ in 0..120 {
                ops.push(Avm2Op::PushByte(1));
                ops.push(Avm2Op::Pop);
            }
            ops.push(Avm2Op::FindPropStrict(early_mn));
            ops.push(Avm2Op::CallPropVoid {
                multiname: early_mn,
                arg_count: 0,
            });
        } else if frame_no == 95 {
            // ONLY method #95 references `com.late.frame95` via an open Multiname!
            ops.push(Avm2Op::FindPropStrict(mn_late_95));
            ops.push(Avm2Op::CallPropVoid {
                multiname: mn_late_95,
                arg_count: 0,
            });
        }
        ops.push(Avm2Op::PushShort(frame_no as i32));
        ops.push(Avm2Op::ReturnValue);

        let code = encode_ops(&ops).unwrap();
        snap.bodies.push(Arc::new(MethodBodySlot {
            method_idx: midx,
            max_stack: 3,
            local_count: 1,
            init_scope_depth: 4,
            max_scope_depth: 5,
            code: MethodCodeStorage::Compiled(Arc::from(code)),
            exceptions: Vec::new(),
            traits: Vec::new(),
            dirty: false,
        }));
    }

    // Add sinit (0), cinit (1), iinit (2) bodies
    let sinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetScopeObject(0),
        Avm2Op::GetLex(mn_object),
        Avm2Op::PushScope,
        Avm2Op::GetLex(mn_object),
        Avm2Op::NewClass(0),
        Avm2Op::PopScope,
        Avm2Op::InitProperty(mn_cls),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();
    let cinit_code = encode_ops(&[Avm2Op::GetLocal0, Avm2Op::PushScope, Avm2Op::ReturnVoid]).unwrap();
    let iinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetLocal0,
        Avm2Op::ConstructSuper(0),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();

    for (midx, max_stack, init_d, max_d, code) in [
        (0u32, 2u32, 1u32, 3u32, sinit_code),
        (1u32, 1u32, 3u32, 4u32, cinit_code),
        (2u32, 1u32, 4u32, 5u32, iinit_code),
    ] {
        snap.bodies.push(Arc::new(MethodBodySlot {
            method_idx: midx,
            max_stack,
            local_count: 1,
            init_scope_depth: init_d,
            max_scope_depth: max_d,
            code: MethodCodeStorage::Compiled(Arc::from(code)),
            exceptions: Vec::new(),
            traits: Vec::new(),
            dirty: false,
        }));
    }

    snap.instances.push(Arc::new(InstanceInfo {
        name: mn_cls,
        super_name: mn_object,
        flags: InstanceFlags(InstanceFlags::CLASS_SEALED | InstanceFlags::CLASS_PROTECTED_NS),
        protected_ns: Some(ns_prot),
        interfaces: Vec::new(),
        iinit: 2,
        traits: inst_traits,
    }));
    snap.classes.push(Arc::new(ClassInfo {
        cinit: 1,
        traits: Vec::new(),
    }));
    snap.scripts.push(Arc::new(ScriptInfo {
        init: 0,
        traits: vec![TraitInfo {
            name: mn_cls,
            attr: TraitAttr::empty(),
            data: TraitData::Class {
                slot_id: 1,
                class_idx: 0,
            },
            metadata: None,
        }],
    }));

    assert!(verify_abc(&snap, None, "timeline_100").ok);

    // Helper: check that a compiled method's open Multiname for `target_sym` includes `ns_late_95`
    let has_late_ns_in_open_multiname = |abc: &AbcFileSnapshot, midx: u32, target_sym: u32| -> bool {
        let (_, body) = abc.body_for_method(midx).expect("method body exists");
        let instrs = decode_instructions(body.code_bytes(&abc.backing_bytes)).unwrap();
        instrs.iter().any(|ins| {
            let mn_opt = match ins.op {
                Avm2Op::FindPropStrict(m)
                | Avm2Op::FindProperty(m)
                | Avm2Op::GetLex(m)
                | Avm2Op::CallProperty { multiname: m, .. }
                | Avm2Op::CallPropVoid { multiname: m, .. } => Some(m),
                _ => None,
            };
            let Some(mn_id) = mn_opt else {
                return false;
            };
            let Some(MultinameInfo::Multiname { name, ns_set }) =
                abc.cpool.get_multiname(mn_id).ok().flatten()
            else {
                return false;
            };
            if *name != target_sym {
                return false;
            }
            abc.cpool
                .get_ns_set(*ns_set)
                .ok()
                .flatten()
                .is_some_and(|set| set.as_slice().contains(&ns_late_95))
        })
    };

    // 1. Decompile & recompile method #10 (midx = 12), calling an unqualified open symbol from frame95's package!
    let m10_idx = 2 + 10;
    let m10_dec = afdec_avm2::decompile_method(&snap, m10_idx).unwrap();
    let m10_edited = m10_dec.source.replace(
        "return 10;",
        "lateFrame95DynamicCall();\n    return 10;",
    );
    let mut working_10 = snap.clone();
    compile_method_into_abc(&mut working_10, m10_idx, &m10_edited, None, "timeline_100")
        .expect("compile method #10");
    assert!(
        has_late_ns_in_open_multiname(&working_10, m10_idx, s_probe_sym),
        "method #10 recompile MUST preserve method #95's unique PackageNamespace(\"com.late.frame95\") in open NsSet!"
    );
    assert!(verify_abc(&working_10, None, "timeline_100").ok);

    // 2. Decompile & recompile method #95 itself (midx = 97) and verify 100% open-NsSet preservation!
    let m95_idx = 2 + 95;
    let m95_dec = afdec_avm2::decompile_method(&snap, m95_idx).unwrap();
    let mut working_95 = snap.clone();
    compile_method_into_abc(&mut working_95, m95_idx, &m95_dec.source, None, "timeline_100")
        .expect("compile method #95");
    assert!(
        has_late_ns_in_open_multiname(&working_95, m95_idx, s_late_sym),
        "method #95 recompile MUST preserve its own PackageNamespace(\"com.late.frame95\") in open NsSet!"
    );
    assert!(verify_abc(&working_95, None, "timeline_100").ok);
}

#[test]
fn sequential_cow_mutations_semantic_index_100_percent_ground_truth_consistency() {
    use afdec_avm2::{avm2_add_trait, find_class_by_qname, list_classes};

    fn assert_semantic_index_matches_ground_truth(abc: &AbcFileSnapshot) {
        let sem = abc.semantic_index();

        // 1. O(1) `body_for_method` vs linear scan over `abc.bodies`
        for midx in 0..=(abc.methods.len() as u32 + 2) {
            let indexed = abc.body_for_method(midx).map(|(bi, b)| (bi, Arc::as_ptr(b)));
            let ground = abc
                .bodies
                .iter()
                .enumerate()
                .find(|(_, b)| b.method_idx == midx)
                .map(|(bi, b)| (bi, Arc::as_ptr(b)));
            assert_eq!(
                indexed, ground,
                "body_for_method({midx}) diverged from linear ground truth"
            );
        }

        // 2. O(1) `method_class_owner_flags` vs linear scan over `instances`/`classes`
        for midx in 0..=(abc.methods.len() as u32) {
            let mut ground_owner: (Option<usize>, bool, bool) = (None, false, false);
            'outer: for (cidx, (inst, cls)) in abc.instances.iter().zip(abc.classes.iter()).enumerate()
            {
                if inst.iinit == midx {
                    ground_owner = (Some(cidx), true, false);
                    break;
                }
                if cls.cinit == midx {
                    ground_owner = (Some(cidx), false, true);
                    break;
                }
                for tr in &inst.traits {
                    let m = match tr.data {
                        TraitData::Method { method, .. }
                        | TraitData::Getter { method, .. }
                        | TraitData::Setter { method, .. } => Some(method),
                        TraitData::Function { function, .. } => Some(function),
                        _ => None,
                    };
                    if m == Some(midx) {
                        ground_owner = (Some(cidx), false, false);
                        break 'outer;
                    }
                }
                for tr in &cls.traits {
                    let m = match tr.data {
                        TraitData::Method { method, .. }
                        | TraitData::Getter { method, .. }
                        | TraitData::Setter { method, .. } => Some(method),
                        TraitData::Function { function, .. } => Some(function),
                        _ => None,
                    };
                    if m == Some(midx) {
                        ground_owner = (Some(cidx), false, true);
                        break 'outer;
                    }
                }
            }
            assert_eq!(
                sem.method_class_owner_flags(midx),
                ground_owner,
                "method_class_owner_flags({midx}) diverged from ground truth"
            );
        }

        // 3. O(1) `find_class_by_qname` & `class_layouts` vs `instances`
        let listed = list_classes(abc);
        assert_eq!(listed.len(), abc.instances.len());
        for (cidx, desc) in listed.iter().enumerate() {
            assert_eq!(find_class_by_qname(abc, &desc.qname), Some(cidx));
            let layout = &sem.structure.class_layouts[cidx];
            let total_member_entries: usize = layout.member_traits.values().map(Vec::len).sum();
            let expected_traits =
                abc.instances[cidx].traits.len() + abc.classes[cidx].traits.len();
            assert_eq!(total_member_entries, expected_traits);
        }

        // 4. Incremental ConstantPool symbol index vs full pool scan
        for ns in abc.cpool.namespaces() {
            if matches!(
                ns.kind,
                NamespaceKind::PackageNamespace | NamespaceKind::PackageInternalNs
            ) {
                if let Ok(Some(uri)) = abc.cpool.get_string(ns.name) {
                    if !uri.is_empty() {
                        assert!(
                            sem.is_known_package_uri(uri.as_str()),
                            "missing package URI `{}` in PoolSymbolIndex",
                            uri.as_str()
                        );
                    }
                }
            }
        }
        for mn in abc.cpool.multinames() {
            if let MultinameInfo::QName { ns, name } | MultinameInfo::QNameA { ns, name } = mn {
                if let (Ok(Some(ns_info)), Ok(Some(sym))) =
                    (abc.cpool.get_namespace(*ns), abc.cpool.get_string(*name))
                {
                    if matches!(
                        ns_info.kind,
                        NamespaceKind::PackageNamespace | NamespaceKind::PackageInternalNs
                    ) {
                        if let Ok(Some(uri)) = abc.cpool.get_string(ns_info.name) {
                            if !uri.is_empty() && !sym.is_empty() {
                                assert!(
                                    sem.is_known_package_symbol(uri.as_str(), sym.as_str()),
                                    "missing package symbol `{}.{}` in PoolSymbolIndex",
                                    uri.as_str(),
                                    sym.as_str()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let base_src = r#"
package com.cow {
    public class Hero {
        public var hp:int = 100;

        public function Hero() {
            super();
        }

        public function damage(amount:int):int {
            this.hp = this.hp - amount;
            return this.hp;
        }
    }
}
"#;
    let mut raw = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "cow_seq");
    compile_unit_into_abc(&mut raw, base_src, None, "cow_seq").unwrap();
    let (wire0, _) = emit_abc(&raw, &AbcEmitOptions::default()).unwrap();
    let mut abc = parse_abc_standalone(AbcId(0), &wire0).unwrap();

    let orig_str_count = abc.cpool.orig_string_count();
    let orig_mn_count = abc.cpool.orig_multiname_count();
    assert!(!abc.cpool.is_appended());
    assert_semantic_index_matches_ground_truth(&abc);
    let snap_step0 = abc.clone();

    // Step 1: Add field (`avm2_add_trait`)
    avm2_add_trait(
        &mut abc,
        "com.cow.Hero",
        "public var shield:int = 45;",
        None,
        "cow_seq",
    )
    .expect("step 1: add field");
    assert_semantic_index_matches_ground_truth(&abc);
    assert_semantic_index_matches_ground_truth(&snap_step0);
    let snap_step1 = abc.clone();

    // Step 2: Add method (`avm2_add_trait`)
    let add_method_out = avm2_add_trait(
        &mut abc,
        "com.cow.Hero",
        "public function effectiveHp():int { return this.hp + this.shield; }",
        None,
        "cow_seq",
    )
    .expect("step 2: add method");
    let added_midx = add_method_out.touched_method_indices[0];
    assert_semantic_index_matches_ground_truth(&abc);
    assert_semantic_index_matches_ground_truth(&snap_step1);
    let snap_step2 = abc.clone();

    // Step 3: Replace method body (`compile_method_into_abc`) introducing a brand-new package QName
    compile_method_into_abc(
        &mut abc,
        added_midx,
        r#"
        public function effectiveHp():int {
            var pt:flash.geom.Point = new flash.geom.Point(this.hp, this.shield);
            return int(pt.x) + int(pt.y);
        }
        "#,
        None,
        "cow_seq",
    )
    .expect("step 3: replace method body");
    assert_semantic_index_matches_ground_truth(&abc);
    assert_semantic_index_matches_ground_truth(&snap_step2);
    let snap_step3 = abc.clone();

    // Step 4: Add brand-new class (`compile_unit_into_abc`)
    let new_cls_src = r#"
package com.cow.extra {
    public class SupportUnit {
        public var bonus:int = 15;

        public function SupportUnit() {
            super();
        }

        public function heal(baseHp:int):int {
            return baseHp + this.bonus;
        }
    }
}
"#;
    let ures = compile_unit_into_abc(&mut abc, new_cls_src, None, "cow_seq")
        .expect("step 4: add new class");
    assert_eq!(ures.class_indices, vec![1]);
    assert_eq!(find_class_by_qname(&abc, "com.cow.extra.SupportUnit"), Some(1));
    assert_eq!(find_class_by_qname(&snap_step3, "com.cow.extra.SupportUnit"), None);
    assert_semantic_index_matches_ground_truth(&abc);
    assert_semantic_index_matches_ground_truth(&snap_step0);
    assert_semantic_index_matches_ground_truth(&snap_step1);
    assert_semantic_index_matches_ground_truth(&snap_step2);
    assert_semantic_index_matches_ground_truth(&snap_step3);

    // Confirm baseline constant pool indices [1..=orig_count] never shifted!
    assert_eq!(abc.cpool.orig_string_count(), orig_str_count);
    assert_eq!(abc.cpool.orig_multiname_count(), orig_mn_count);
    assert!(abc.cpool.is_appended());
    for idx in 1..=orig_str_count {
        assert_eq!(abc.cpool.get_string(idx), snap_step0.cpool.get_string(idx));
    }
    for idx in 1..=orig_mn_count {
        assert_eq!(
            abc.cpool.get_multiname(idx),
            snap_step0.cpool.get_multiname(idx)
        );
    }

    // Step 5: Full static verification across all original, replaced, and newly added bodies
    let rep = verify_abc(&abc, None, "cow_seq");
    assert!(
        rep.ok,
        "verify_abc failed after sequential CoW mutations: {:#?}",
        rep.diagnostics
    );
}

#[test]
fn deep_600_nested_ifs_and_1000_term_binary_2mib_stack_safety() {
    let handle = std::thread::Builder::new()
        .name("stack_safety_2mib".to_owned())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let mut src = String::with_capacity(64 * 1024);
            src.push_str("package stress {\npublic class DeepStack {\npublic function DeepStack() { super(); }\n");
            src.push_str("public function compute(x:int):String {\n");
            for i in 0..600 {
                src.push_str(&format!("if (x > {i}) {{\n"));
            }
            src.push_str("var s:String = ");
            for i in 0..1_000 {
                if i > 0 {
                    src.push_str(" + ");
                }
                src.push_str(&format!("\"k{i}\""));
            }
            src.push_str(";\nreturn s;\n");
            for _ in 0..600 {
                src.push_str("}\n");
            }
            src.push_str("return \"fallback\";\n}\n}\n}\n");

            let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "deep_stack");
            compile_unit_into_abc(&mut abc, &src, None, "deep_stack")
                .expect("compile 600-deep nested if + 1000-term concat on 2 MiB stack");
            assert!(verify_abc(&abc, None, "deep_stack").ok);

            let dec = decompile_class(&abc, 0).expect("decompile 600-deep class on 2 MiB stack");
            let mut rebuilt = abc.clone();
            let res = compile_class_into_abc(&mut rebuilt, &dec.source, None, "deep_stack")
                .expect("recompile decompiled 600-deep class on 2 MiB stack");
            assert_eq!(res.recompiled_methods, 0);
            assert!(verify_abc(&rebuilt, None, "deep_stack").ok);
        })
        .expect("spawn 2 MiB thread");

    handle.join().expect("2 MiB stack thread must not overflow");
}

// ============================================================================
// Window 2 Audit Regression Tests (P0-1..P0-6, P1-2, P1-3)
// ============================================================================

fn trait_qname_str(abc: &AbcFileSnapshot, mn_idx: u32) -> Option<String> {
    let name_idx = match abc.cpool.get_multiname(mn_idx).ok().flatten()? {
        MultinameInfo::QName { name, .. }
        | MultinameInfo::QNameA { name, .. }
        | MultinameInfo::Multiname { name, .. }
        | MultinameInfo::MultinameA { name, .. } => *name,
        _ => return None,
    };
    abc.cpool
        .get_string(name_idx)
        .ok()
        .flatten()
        .map(|s| s.as_str().to_owned())
}

#[test]
fn w2_p0_1_const_initproperty_and_verifier_rejects_setproperty_on_const() {
    let source = r#"
package audit.w2 {
    public class ConstBox {
        public const tag:String;
        public static const PREFIX:String = "box:" + "v1";
        public function ConstBox(v:String) {
            super();
            this.tag = v;
        }
        public function readTag():String {
            return PREFIX + this.tag;
        }
    }
}
"#;
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "const_box");
    compile_unit_into_abc(&mut abc, source, None, "const_box").expect("compile ConstBox");
    let hierarchy = AbcClassHierarchy::from_abc(&abc);
    let rep = verify_abc(&abc, Some(&hierarchy), "const_box");
    assert!(rep.ok, "ConstBox verify_abc failed: {:#?}", rep.diagnostics);

    // Constructor must emit InitProperty (not SetProperty) for `this.tag = v`.
    let iinit = abc.instances[0].iinit;
    let (_, ibody) = abc.body_for_method(iinit).expect("iinit body");
    let iops = decode_instructions(ibody.code_bytes(&abc.backing_bytes)).unwrap();
    assert!(
        iops.iter().any(|ins| matches!(ins.op, Avm2Op::InitProperty(_))),
        "iinit must use InitProperty to initialize own `const` field: {iops:?}"
    );

    // Mutate `readTag` bytecode to illegally execute `SetProperty` on `this.tag` -> verifier MUST reject!
    let read_midx = abc.instances[0]
        .traits
        .iter()
        .find_map(|t| {
            if trait_qname_str(&abc, t.name).as_deref() == Some("readTag") {
                if let TraitData::Method { method, .. } = t.data {
                    return Some(method);
                }
            }
            None
        })
        .expect("readTag method");
    let tag_mn = abc.instances[0]
        .traits
        .iter()
        .find_map(|t| (trait_qname_str(&abc, t.name).as_deref() == Some("tag")).then_some(t.name))
        .expect("tag multiname");
    let s_bad = abc.cpool_mut().intern_string("bad").unwrap();
    let bad_ops = vec![
        Avm2Op::GetLocal0,
        Avm2Op::PushScope,
        Avm2Op::GetLocal0,
        Avm2Op::PushString(s_bad),
        Avm2Op::SetProperty(tag_mn),
        Avm2Op::PushString(s_bad),
        Avm2Op::ReturnValue,
    ];
    let bad_bytes = encode_ops(&bad_ops).unwrap();
    let (bi, bslot) = abc.body_for_method(read_midx).unwrap();
    let mut bad_body = (**bslot).clone();
    bad_body.code = MethodCodeStorage::Compiled(Arc::from(bad_bytes));
    bad_body.max_stack = 4;
    bad_body.local_count = 1;
    bad_body.max_scope_depth = bad_body.init_scope_depth + 1;
    abc.replace_method_body(bi, bad_body).unwrap();

    let h2 = AbcClassHierarchy::from_abc(&abc);
    let rep2 = verify_abc(&abc, Some(&h2), "const_box");
    assert!(
        !rep2.ok
            && rep2
                .diagnostics
                .iter()
                .any(|d| d.code == "AVM2_ILLEGAL_CONST_WRITE"),
        "expected AVM2_ILLEGAL_CONST_WRITE, got: {:#?}",
        rep2.diagnostics
    );
}

#[test]
fn w2_p0_2_implicit_ctor_runtime_field_inits_and_cleared_cinit() {
    let source = r#"
package audit.w2 {
    public class AutoInit {
        public var items:Array = [1, 2, 3];
        public static var shared:Array = ["a"];
    }
}
"#;
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "auto_init");
    compile_unit_into_abc(&mut abc, source, None, "auto_init").expect("compile AutoInit");
    let hierarchy = AbcClassHierarchy::from_abc(&abc);
    assert!(verify_abc(&abc, Some(&hierarchy), "auto_init").ok);

    // Implicit constructor must initialize `this.items = [1, 2, 3]`
    let iinit = abc.instances[0].iinit;
    let (_, ibody) = abc.body_for_method(iinit).expect("iinit body");
    let iops = decode_instructions(ibody.code_bytes(&abc.backing_bytes)).unwrap();
    assert!(
        iops.iter().any(|ins| matches!(ins.op, Avm2Op::NewArray(3))),
        "implicit constructor must run non-constant instance field initializers: {iops:?}"
    );

    // Recompile class removing the static initializer -> cinit must be cleared (no stale NewArray)
    let updated_source = r#"
package audit.w2 {
    public class AutoInit {
        public var items:Array = [1, 2, 3];
        public static var shared:Array;
    }
}
"#;
    compile_class_into_abc(&mut abc, updated_source, Some(&hierarchy), "auto_init")
        .expect("recompile AutoInit without static init");
    let h2 = AbcClassHierarchy::from_abc(&abc);
    assert!(verify_abc(&abc, Some(&h2), "auto_init").ok);
    let cinit = abc.classes[0].cinit;
    let (_, cbody) = abc.body_for_method(cinit).expect("cinit body");
    let cops = decode_instructions(cbody.code_bytes(&abc.backing_bytes)).unwrap();
    assert!(
        !cops.iter().any(|ins| matches!(ins.op, Avm2Op::NewArray(_))),
        "cinit must clear stale static runtime initializers when removed: {cops:?}"
    );
}

#[test]
fn w2_p0_3_string_converts_object_callproplex_and_coerce_lift_roundtrip() {
    let source = r#"
package audit.w2 {
    public class CastProbe {
        public function CastProbe() { super(); }
        public function toStr(x:*):String {
            return String(x);
        }
        public function toObj(x:*):Object {
            return Object(x);
        }
        public function coerceParam(x:Object):String {
            var s:String = String(x);
            return s;
        }
    }
}
"#;
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "cast_probe");
    compile_unit_into_abc(&mut abc, source, None, "cast_probe").expect("compile CastProbe");
    let h = AbcClassHierarchy::from_abc(&abc);
    assert!(verify_abc(&abc, Some(&h), "cast_probe").ok);

    let find_ops = |abc: &AbcFileSnapshot, mname: &str| {
        let midx = abc.instances[0]
            .traits
            .iter()
            .find_map(|t| {
                if trait_qname_str(abc, t.name).as_deref() == Some(mname) {
                    if let TraitData::Method { method, .. } = t.data {
                        return Some(method);
                    }
                }
                None
            })
            .unwrap();
        let (_, b) = abc.body_for_method(midx).unwrap();
        decode_instructions(b.code_bytes(&abc.backing_bytes)).unwrap()
    };

    let str_ops = find_ops(&abc, "toStr");
    assert!(
        str_ops.iter().any(|ins| matches!(ins.op, Avm2Op::ConvertS)),
        "String(x) must emit ConvertS (not CoerceS): {str_ops:?}"
    );
    let obj_ops = find_ops(&abc, "toObj");
    assert!(
        obj_ops
            .iter()
            .any(|ins| matches!(ins.op, Avm2Op::CallPropLex { arg_count: 1, .. })),
        "Object(x) must emit CallPropLex(Object, 1): {obj_ops:?}"
    );

    // Decompile & round-trip must preserve `String(x)` (ConvertS) without collapsing to `as`
    let dec = decompile_class(&abc, 0).expect("decompile CastProbe");
    assert!(
        !dec.source.contains(" as String"),
        "ConvertS/Coerce must not lift as `as String`:\n{}",
        dec.source
    );
    let mut rebuilt = abc.clone();
    compile_class_into_abc(&mut rebuilt, &dec.source, Some(&h), "cast_probe")
        .expect("roundtrip CastProbe");
    assert!(verify_abc(&rebuilt, Some(&h), "cast_probe").ok);
}

#[test]
fn w2_p0_4_verifier_avmplus_parity_checks() {
    // Helper to build a single-method ABC with custom ops and verify it
    let verify_ops_with_pool =
        |build: &dyn Fn(&mut AbcFileSnapshot) -> (Vec<Avm2Op>, Option<Vec<afdec_avm2::OptionDetail>>, u32)| {
            let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "vparity");
            let (ops, options, local_count) = build(&mut abc);
            let bytes = encode_ops(&ops).unwrap();
            let flags = if options.is_some() {
                MethodFlags(MethodFlags::HAS_OPTIONAL)
            } else {
                MethodFlags::empty()
            };
            let param_types = options
                .as_ref()
                .map(|o| vec![0u32; o.len()])
                .unwrap_or_default();
            abc.methods.push(Arc::new(MethodInfo {
                param_types,
                return_type: 0,
                name: 0,
                flags,
                options,
                param_names: None,
            }));
            abc.scripts.push(Arc::new(ScriptInfo {
                init: 0,
                traits: Vec::new(),
            }));
            abc.bodies.push(Arc::new(MethodBodySlot {
                method_idx: 0,
                max_stack: 8,
                local_count,
                init_scope_depth: 0,
                max_scope_depth: 4,
                code: MethodCodeStorage::Compiled(Arc::from(bytes)),
                exceptions: Vec::new(),
                traits: Vec::new(),
                dirty: true,
            }));
            verify_abc(&abc, None, "vparity")
        };

    // 1. LookupSwitch with non-Int (String) index -> rejected
    let rep_sw = verify_ops_with_pool(&|abc| {
        let s = abc.cpool_mut().intern_string("bad").unwrap();
        (
            vec![
                Avm2Op::PushString(s),
                Avm2Op::LookupSwitch {
                    default_offset: 7,
                    case_offsets: vec![7],
                },
                Avm2Op::ReturnVoid,
            ],
            None,
            1,
        )
    });
    assert!(
        !rep_sw.ok,
        "LookupSwitch with String index must be rejected: {:#?}",
        rep_sw.diagnostics
    );

    // 2. HasNext2 with non-Int (String) index_reg -> rejected
    let rep_hn = verify_ops_with_pool(&|abc| {
        let s = abc.cpool_mut().intern_string("idx").unwrap();
        (
            vec![
                Avm2Op::NewObject(0),
                Avm2Op::SetLocal1,
                Avm2Op::PushString(s),
                Avm2Op::SetLocal2,
                Avm2Op::HasNext2 {
                    object_reg: 1,
                    index_reg: 2,
                },
                Avm2Op::Pop,
                Avm2Op::ReturnVoid,
            ],
            None,
            3,
        )
    });
    assert!(
        !rep_hn.ok,
        "HasNext2 with String index_reg must be rejected: {:#?}",
        rep_hn.diagnostics
    );

    // 3. GetSlot on `Any` (`*`) receiver -> rejected
    let rep_slot = verify_ops_with_pool(&|_| {
        (
            vec![
                Avm2Op::PushUndefined,
                Avm2Op::GetSlot(1),
                Avm2Op::Pop,
                Avm2Op::ReturnVoid,
            ],
            None,
            1,
        )
    });
    assert!(
        !rep_slot.ok,
        "GetSlot on Void/Any receiver must be rejected: {:#?}",
        rep_slot.diagnostics
    );

    // 4. `is_with` scope mismatch at branch join -> rejected
    let rep_with = verify_ops_with_pool(&|_| {
        (
            vec![
                Avm2Op::PushTrue,
                Avm2Op::IfFalse(6), // jump over GetLocal0 + PushScope + Jump(2)
                Avm2Op::GetLocal0,
                Avm2Op::PushScope,
                Avm2Op::Jump(2),
                Avm2Op::GetLocal0,
                Avm2Op::PushWith,
                Avm2Op::PopScope,
                Avm2Op::ReturnVoid,
            ],
            None,
            1,
        )
    });
    assert!(
        !rep_with.ok
            && rep_with
                .diagnostics
                .iter()
                .any(|d| d.code == "AVM2_SCOPE_TYPE_MISMATCH"),
        "PushScope vs PushWith join mismatch must emit AVM2_SCOPE_TYPE_MISMATCH: {:#?}",
        rep_with.diagnostics
    );

    // 5. MethodInfo.options 1-based pool index out-of-bounds -> rejected
    let rep_opt = verify_ops_with_pool(&|_| {
        (
            vec![Avm2Op::ReturnVoid],
            Some(vec![afdec_avm2::OptionDetail {
                val: 99,
                kind: afdec_avm2::ConstantKind::Int,
            }]),
            2,
        )
    });
    assert!(
        !rep_opt.ok
            && rep_opt
                .diagnostics
                .iter()
                .any(|d| d.code == "AVM2_POOL_INDEX_OUT_OF_BOUNDS"),
        "Out-of-bounds MethodInfo.options pool index must emit AVM2_POOL_INDEX_OUT_OF_BOUNDS: {:#?}",
        rep_opt.diagnostics
    );
}

#[test]
fn w2_p0_5_try_catch_finally_unprotected_epilogue_and_single_coerce_roundtrip() {
    let source = r#"
package audit.w2 {
    public class FinallyProbe {
        public var cleaned:int = 0;
        public function FinallyProbe() { super(); }
        public function run(flag:Boolean):int {
            try {
                if (flag) {
                    return 42;
                }
            } catch (e:Error) {
                return -1;
            } finally {
                this.cleaned = this.cleaned + 1;
            }
            return 0;
        }
    }
}
"#;
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "fin_probe");
    compile_unit_into_abc(&mut abc, source, None, "fin_probe").expect("compile FinallyProbe");
    let h = AbcClassHierarchy::from_abc(&abc);
    let rep = verify_abc(&abc, Some(&h), "fin_probe");
    assert!(rep.ok, "FinallyProbe verify_abc failed: {:#?}", rep.diagnostics);

    // Early `return 42;` trampoline's `ReturnValue` MUST lie outside `[exc.from, exc.to)` of the try's catch handler!
    let run_midx = abc.instances[0]
        .traits
        .iter()
        .find_map(|t| {
            if trait_qname_str(&abc, t.name).as_deref() == Some("run") {
                if let TraitData::Method { method, .. } = t.data {
                    return Some(method);
                }
            }
            None
        })
        .unwrap();
    let (_, body) = abc.body_for_method(run_midx).unwrap();
    let ops = decode_instructions(body.code_bytes(&abc.backing_bytes)).unwrap();
    let try_exc = &body.exceptions[0];
    let ret_in_try = ops.iter().any(|ins| {
        matches!(ins.op, Avm2Op::ReturnValue)
            && ins.offset >= try_exc.from
            && ins.offset < try_exc.to
    });
    assert!(
        !ret_in_try,
        "deferred finally return trampoline must sit outside try range [{}..{}): {ops:?}",
        try_exc.from, try_exc.to
    );

    // Round-trip decompile -> recompile must pass verification cleanly
    let dec = decompile_class(&abc, 0).expect("decompile FinallyProbe");
    let mut rebuilt = abc.clone();
    compile_class_into_abc(&mut rebuilt, &dec.source, Some(&h), "fin_probe")
        .expect("roundtrip FinallyProbe");
    assert!(verify_abc(&rebuilt, Some(&h), "fin_probe").ok);
}

#[test]
fn w2_p0_6_outer_activation_closure_callproplex() {
    let source = r#"
package audit.w2 {
    public class ClosureProbe {
        public function ClosureProbe() { super(); }
        public function makeRunner(cb:Function):Function {
            var helper:Function = function(x:int):int {
                return x + 1;
            };
            return function():int {
                helper(1);
                return int(cb(helper(2)));
            };
        }
    }
}
"#;
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "closure_probe");
    compile_unit_into_abc(&mut abc, source, None, "closure_probe").expect("compile ClosureProbe");
    let h = AbcClassHierarchy::from_abc(&abc);
    let rep = verify_abc(&abc, Some(&h), "closure_probe");
    assert!(
        rep.ok,
        "ClosureProbe verify_abc failed: {:#?}",
        rep.diagnostics
    );

    // Innermost closure body must call `helper`/`cb` via CallPropLex (not CallProperty with activation as `this`)
    let mut saw_callproplex = false;
    for body in &abc.bodies {
        let ops = decode_instructions(body.code_bytes(&abc.backing_bytes)).unwrap();
        if ops
            .iter()
            .any(|ins| matches!(ins.op, Avm2Op::CallPropLex { arg_count: 1, .. }))
        {
            saw_callproplex = true;
        }
    }
    assert!(
        saw_callproplex,
        "nested closure calling outer activation Function variable must emit CallPropLex"
    );
}

#[test]
fn w2_p1_2_and_p1_3_fp32_builtins_and_single_sided_override_getter() {
    let source = r#"
package audit.w2 {
    import flash.display.Sprite;
    import flash.events.MouseEvent;
    import flash.ui.Keyboard;

    public class BuiltinAndOverrideProbe extends Sprite {
        public function BuiltinAndOverrideProbe() {
            super();
        }

        override public function get width():Number {
            return super.width + 10;
        }

        public function exercise():String {
            var e:MouseEvent = new MouseEvent(MouseEvent.CLICK, true, false, 1, 2, null, false, false, false, false, 0);
            var key:uint = Keyboard.NUMPAD_ADD;
            var v:Vector.<int> = new <int>[1, 2, 3];
            v.splice(1);
            var parsed:Object = JSON.parse("{\"k\":1}");
            var curW:Number = this.width;
            return JSON.stringify({w: curW, k: key, n: v.length, p: parsed, b: e.buttonDown});
        }
    }
}
"#;
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "fp32_probe");
    compile_unit_into_abc(&mut abc, source, None, "fp32_probe")
        .expect("compile BuiltinAndOverrideProbe");
    let h = AbcClassHierarchy::from_abc(&abc);
    let rep = verify_abc(&abc, Some(&h), "fp32_probe");
    assert!(
        rep.ok,
        "BuiltinAndOverrideProbe verify_abc failed: {:#?}",
        rep.diagnostics
    );
}

#[test]
fn full_surface_audit_roundtrip_companions_slots_finally_and_coerce() {
    // 1. Forward & mutual companion classes + companion interface + named recursive closure +
    //    regex right after `if (...)` + `__avm2_coerce` + `try / catch / finally`
    let source = r#"
package audit.full {
    public class MainService {
        public var a:int = 10;
        public var b:int = 20;
        public var c:int = 30;

        public function MainService() {
            super();
        }

        public function run(input:String, raw:*):int {
            if (input != null && (input.length > 0)) /^[a-z0-9_]+$/i.test(input);
            var factFn:Function = function fact(n:int):int {
                return n <= 1 ? 1 : n * fact(n - 1);
            };
            var helper:IHelper = new HelperA(this);
            var casted:HelperA = __avm2_coerce(raw, HelperA);
            var acc:int = factFn(4);
            try {
                if (casted != null) {
                    return casted.compute(acc);
                }
                acc = acc + helper.compute(this.a + this.c);
            } catch (err:Error) {
                acc = -1;
            } finally {
                this.c = this.c + 1;
            }
            return acc;
        }
    }
}

interface IHelper {
    function compute(seed:int):int;
}

class HelperA implements IHelper {
    private var owner:audit.full.MainService;
    private var peer:HelperB;

    public function HelperA(owner:audit.full.MainService) {
        this.owner = owner;
        this.peer = new HelperB(this);
    }

    public function compute(seed:int):int {
        return this.peer.adjust(seed);
    }
}

class HelperB {
    private var back:HelperA;

    public function HelperB(back:HelperA) {
        this.back = back;
    }

    public function adjust(v:int):int {
        return this.back != null ? v + 7 : v;
    }
}
"#;
    let mut abc = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "full_audit");
    let res = compile_unit_into_abc(&mut abc, source, None, "full_audit")
        .expect("compile multi-companion unit");
    assert_eq!(res.class_indices.len(), 4);
    let h = AbcClassHierarchy::from_abc(&abc);
    let rep = verify_abc(&abc, Some(&h), "full_audit");
    assert!(rep.ok, "verify_abc failed: {:#?}", rep.diagnostics);

    // Outline & fast metrics work without decompiling
    let metrics = afdec_avm2::compute_class_unit_metrics(&abc, 0);
    assert!(metrics.bytecode_bytes > 0 && metrics.instruction_count > 0);
    assert_eq!(metrics.field_count, 3);
    let outline = afdec_avm2::inspect_class_outline_fast(&abc, 0).expect("outline");
    assert_eq!(outline.unit_kind, "class");

    // Decompile MainService: verify `finally` & `__avm2_coerce` roundtrip cleanly
    let dec = decompile_class(&abc, 0).expect("decompile MainService");
    assert!(
        dec.source.contains("finally {"),
        "expected symmetric finally recovery:\n{}",
        dec.source
    );
    assert!(
        dec.source.contains("__avm2_coerce("),
        "expected bijective __avm2_coerce emission:\n{}",
        dec.source
    );

    // Assign explicit slot_ids 1, 2, 3 on MainService fields, delete middle field `b`, and recompile!
    {
        let inst = Arc::make_mut(&mut abc.instances[0]);
        let mut sid = 1u32;
        for tr in &mut inst.traits {
            if let TraitData::Slot { slot_id, .. } = &mut tr.data {
                *slot_id = sid;
                sid += 1;
            }
        }
        abc.structure_dirty = true;
    }
    let deleted_b = dec.source.replace("public var b:int = 20;", "");
    compile_unit_into_abc(&mut abc, &deleted_b, Some(&h), "full_audit")
        .expect("recompile after deleting middle explicit-slot field");
    let h2 = AbcClassHierarchy::from_abc(&abc);
    let rep2 = verify_abc(&abc, Some(&h2), "full_audit");
    assert!(
        rep2.ok,
        "verify_abc after field deletion & slot compaction failed: {:#?}",
        rep2.diagnostics
    );

    // Local `const` reassignment must be rejected at compile time
    let bad_const = r#"
package audit.full {
    public class BadConst {
        public function test():int {
            const k:int = 5;
            k = 6;
            return k;
        }
    }
}
"#;
    assert!(
        compile_unit_into_abc(&mut abc, bad_const, None, "full_audit").is_err(),
        "reassigning local const must fail compilation"
    );
}
