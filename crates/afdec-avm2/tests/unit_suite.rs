//! Comprehensive unit test suite for `crates/afdec-avm2` (M1-A).
//!
//! Covers:
//! 1. Exact `u30`/`u32`/`s32`/`s24`/`d64` boundary codecs;
//! 2. Lossless CESU-8/WTF-8/wild-byte `AbcString` & non-aliasing `PrivateNs` & nested `TypeName`;
//! 3. Planar `MetadataInfo` multi-item wire encoding;
//! 4. `lookupswitch` (`instr_start` base) vs regular branch (`instr_end` base) symmetry & relocation;
//! 5. Append-Only CoW `ConstantPool` + surgical 1-method replacement + `SwfContainer` writeback;
//! 6. `compact_pools: true` reachability Mark-and-Sweep GC & branch relocation;
//! 7. `avmplus` static dataflow verifier positive & negative cases (LUB, `AVM2_STACK_MISMATCH`,
//!    `AVM2_CATCH_SCOPE_UNBALANCED`, `AVM2_UNINIT_LOCAL`, `AVM2_INVALID_THIS`, autofill limits).

use afdec_avm2::{
    decode_instructions, emit_abc, encode_ops, extract_abcs_from_swf, parse_abc_standalone,
    verify_abc, verify_and_autofill_body, verify_method_body, write_abc_to_swf, AbcClassHierarchy,
    AbcEmitOptions, AbcError, AbcFileSnapshot, AbcReader, AbcString, AbcWriter, Avm2Op, ClassInfo,
    ConstantKind, ConstantPool, ExceptionInfo, InstanceFlags, InstanceInfo, MetadataInfo,
    MetadataItem, MethodBodySlot, MethodCodeStorage, MethodFlags, MethodInfo, MultinameInfo,
    NamespaceInfo, NamespaceKind, NsSet, OptionDetail, RelocCode, RelocInstr, RelocLabel,
    RelocTarget, ResolvedClassId, ScriptInfo, TraitAttr, TraitData, TraitInfo, VerifierType,
    S24_MAX, S24_MIN, U30_MAX,
};
use afdec_core::{AbcId, Rect, RectPx, TagSlotId};
use afdec_swf::tag::{DoAbc2Tag, FileAttributesTag};
use afdec_swf::{
    emit_swf, parse_swf, Compression, EmitOptions, PayloadSlice, RawSwfBuffer, SwfContainer,
    SwfHeader, SwfString, TagSlot, TypedTag,
};
use smallvec::smallvec;
use std::sync::Arc;

// ============================================================================
// 1. Primitive Codecs (u30 / u32 / s32 / s24 / d64)
// ============================================================================

#[test]
fn primitive_u30_u32_s32_s24_d64_roundtrip_and_boundaries() {
    let mut w = AbcWriter::new();

    let u30_vals = [0u32, 1, 127, 128, 16383, 16384, (1 << 21) - 1, (1 << 21), U30_MAX];
    for &v in &u30_vals {
        w.write_u30(v).expect("write u30");
    }
    assert_eq!(w.write_u30(U30_MAX + 1), Err(AbcError::U30Overflow(U30_MAX + 1)));

    let u32_vals = [0u32, 0x7F, 0x80, 0x1000_0000, u32::MAX];
    for &v in &u32_vals {
        w.write_u32(v);
    }

    // Critical avmplus s32 negative 5-byte encoding verification
    let s32_vals = [0i32, 127, 128, -1, -200, -10_000, i32::MIN, i32::MAX];
    let s32_start = w.len();
    for &v in &s32_vals {
        w.write_s32(v);
    }
    // Check `-200` specifically matches `b8 fe ff ff 0f` observed in commercial ABCs
    let mut w_neg = AbcWriter::new();
    w_neg.write_s32(-200);
    assert_eq!(w_neg.as_slice(), &[0xB8, 0xFE, 0xFF, 0xFF, 0x0F]);
    let mut w_127 = AbcWriter::new();
    w_127.write_s32(127);
    assert_eq!(w_127.as_slice(), &[0x7F]);
    let _ = s32_start;

    let s24_vals = [S24_MIN, -65536, -1, 0, 1, 65535, S24_MAX];
    for &v in &s24_vals {
        w.write_s24(v).expect("write s24");
    }
    assert_eq!(w.write_s24(S24_MIN - 1), Err(AbcError::S24Overflow(S24_MIN - 1)));
    assert_eq!(w.write_s24(S24_MAX + 1), Err(AbcError::S24Overflow(S24_MAX + 1)));

    let d64_bits = [
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        1.5f64.to_bits(),
        0x7FF8_0000_0000_0001u64, // custom quiet NaN payload
        0xFFF8_0000_0000_0042u64, // negative custom NaN payload
    ];
    for &bits in &d64_bits {
        w.write_d64_bits(bits);
    }

    let bytes = w.into_bytes();
    let mut r = AbcReader::new(&bytes, 0);
    for &expected in &u30_vals {
        assert_eq!(r.read_u30().expect("read u30"), expected);
    }
    for &expected in &u32_vals {
        assert_eq!(r.read_u32().expect("read u32"), expected);
    }
    for &expected in &s32_vals {
        assert_eq!(r.read_s32().expect("read s32"), expected);
    }
    for &expected in &s24_vals {
        assert_eq!(r.read_s24().expect("read s24"), expected);
    }
    for &expected in &d64_bits {
        assert_eq!(r.read_d64_bits().expect("read d64"), expected);
    }
    assert!(r.is_eof());
}

// ============================================================================
// 2. Lossless CESU-8/WTF-8 AbcString, All 7 NamespaceKinds, All 11 Multinames, MetadataInfo
// ============================================================================

#[test]
fn cpool_cesu8_wild_strings_all_namespaces_multinames_and_metadata() {
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "full_pool");
    let pool = snap.cpool_mut();

    // CESU-8 encoded U+1F600 (😀): ED A0 BD ED B8 80
    let cesu8_bytes = [0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80];
    let s_cesu = AbcString::from_raw_bytes(&cesu8_bytes);
    assert_eq!(s_cesu.as_str(), "😀");
    assert_eq!(s_cesu.raw_bytes(), &cesu8_bytes);

    // Distinct wild obfuscator bytes must NOT collide in pool deduplication!
    let s_wild_a = AbcString::from_raw_bytes(&[0xFF, 0x01, 0x41]);
    let s_wild_b = AbcString::from_raw_bytes(&[0xFE, 0x01, 0x41]);
    assert_ne!(s_wild_a, s_wild_b);

    let idx_cesu = pool.intern_string(s_cesu.clone()).unwrap();
    let idx_wild_a = pool.intern_string(s_wild_a.clone()).unwrap();
    let idx_wild_b = pool.intern_string(s_wild_b.clone()).unwrap();
    assert_ne!(idx_wild_a, idx_wild_b);
    assert_eq!(pool.intern_string(s_wild_a.clone()).unwrap(), idx_wild_a);

    // Distinct -0.0 vs +0.0 and NaN payloads in double pool
    let d_pos0 = pool.intern_double_bits(0.0f64.to_bits()).unwrap();
    let d_neg0 = pool.intern_double_bits((-0.0f64).to_bits()).unwrap();
    assert_ne!(d_pos0, d_neg0);

    let s_empty = pool.intern_string("").unwrap();
    let s_vec_pkg = pool.intern_string("__AS3__.vec").unwrap();
    let s_vec_name = pool.intern_string("Vector").unwrap();
    let s_int_name = pool.intern_string("int").unwrap();
    let s_md = pool.intern_string("SWF").unwrap();
    let s_k1 = pool.intern_string("width").unwrap();
    let s_k2 = pool.intern_string("height").unwrap();
    let s_v1 = pool.intern_string("800").unwrap();
    let s_v2 = pool.intern_string("600").unwrap();

    // All 7 NamespaceKinds + verify two PrivateNs with same name are NOT deduplicated
    let ns_priv_1 = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PrivateNs,
            name: s_empty,
        })
        .unwrap();
    let ns_priv_2 = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PrivateNs,
            name: s_empty,
        })
        .unwrap();
    assert_ne!(ns_priv_1, ns_priv_2, "PrivateNs entries must never alias");

    let ns_pub = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_vec = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_vec_pkg,
        })
        .unwrap();
    let ns_ns = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::Namespace,
            name: s_empty,
        })
        .unwrap();
    let ns_pkg_int = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageInternalNs,
            name: s_empty,
        })
        .unwrap();
    let ns_prot = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::ProtectedNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_expl = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::ExplicitNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_sprot = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::StaticProtectedNs,
            name: s_empty,
        })
        .unwrap();

    let nss = pool
        .intern_ns_set(NsSet::new(vec![
            ns_pub, ns_ns, ns_pkg_int, ns_prot, ns_expl, ns_sprot,
        ]))
        .unwrap();

    // All 11 MultinameInfo kinds including nested TypeName Vector.<Vector.<int>>
    let mn_vec_q = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_vec,
            name: s_vec_name,
        })
        .unwrap();
    let mn_int_q = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_int_name,
        })
        .unwrap();
    let _ = pool.intern_multiname(MultinameInfo::QNameA {
        ns: ns_pub,
        name: s_int_name,
    });
    let _ = pool.intern_multiname(MultinameInfo::RTQName { name: s_int_name });
    let _ = pool.intern_multiname(MultinameInfo::RTQNameA { name: s_int_name });
    let _ = pool.intern_multiname(MultinameInfo::RTQNameL);
    let _ = pool.intern_multiname(MultinameInfo::RTQNameLA);
    let _ = pool.intern_multiname(MultinameInfo::Multiname {
        name: s_int_name,
        ns_set: nss,
    });
    let _ = pool.intern_multiname(MultinameInfo::MultinameA {
        name: s_int_name,
        ns_set: nss,
    });
    let _ = pool.intern_multiname(MultinameInfo::MultinameL { ns_set: nss });
    let _ = pool.intern_multiname(MultinameInfo::MultinameLA { ns_set: nss });

    let mn_vec_int = pool
        .intern_multiname(MultinameInfo::TypeName {
            qname: mn_vec_q,
            params: smallvec![mn_int_q],
        })
        .unwrap();
    let mn_vec_vec_int = pool
        .intern_multiname(MultinameInfo::TypeName {
            qname: mn_vec_q,
            params: smallvec![mn_vec_int],
        })
        .unwrap();

    // Planar multi-item MetadataInfo
    snap.metadata.push(Arc::new(MetadataInfo {
        name: s_md,
        items: vec![
            MetadataItem {
                key: s_k1,
                value: s_v1,
            },
            MetadataItem {
                key: s_k2,
                value: s_v2,
            },
        ],
    }));

    // Exercise MethodInfo (HAS_OPTIONAL + HAS_PARAM_NAMES), InstanceInfo (protected_ns + interfaces),
    // ClassInfo, and TraitData (Const with vindex/vkind + Method + Class)
    let mut mflags = MethodFlags::empty();
    mflags.insert(MethodFlags::HAS_OPTIONAL);
    mflags.insert(MethodFlags::HAS_PARAM_NAMES);
    snap.methods.push(Arc::new(MethodInfo {
        param_types: vec![mn_int_q],
        return_type: 0,
        name: s_vec_name,
        flags: mflags,
        options: Some(vec![OptionDetail::true_val()]),
        param_names: Some(vec![s_k1]),
    }));
    snap.instances.push(Arc::new(InstanceInfo {
        name: mn_vec_q,
        super_name: 0,
        flags: InstanceFlags(InstanceFlags::CLASS_SEALED | InstanceFlags::CLASS_PROTECTED_NS),
        protected_ns: Some(ns_prot),
        interfaces: vec![mn_int_q],
        iinit: 0,
        traits: vec![TraitInfo {
            name: mn_int_q,
            attr: TraitAttr(TraitAttr::FINAL | TraitAttr::METADATA),
            data: TraitData::Const {
                slot_id: 1,
                type_name: mn_int_q,
                vindex: ConstantKind::True.to_u8() as u32,
                vkind: Some(ConstantKind::True),
            },
            metadata: Some(vec![0]),
        }],
    }));
    snap.classes.push(Arc::new(ClassInfo {
        cinit: 0,
        traits: vec![TraitInfo {
            name: mn_vec_q,
            attr: TraitAttr::empty(),
            data: TraitData::Method {
                disp_id: 0,
                method: 0,
            },
            metadata: None,
        }],
    }));

    // Emit and re-parse
    let (bytes, _) = emit_abc(&snap, &AbcEmitOptions::default()).expect("emit");
    let reparsed = parse_abc_standalone(AbcId(0), &bytes).expect("reparse");
    let (bytes2, _) = emit_abc(&reparsed, &AbcEmitOptions::default()).expect("emit2");
    assert_eq!(bytes, bytes2, "clean roundtrip must be byte-exact");

    assert_eq!(
        reparsed.cpool.get_string(idx_cesu).unwrap().unwrap().raw_bytes(),
        &cesu8_bytes
    );
    assert_eq!(
        reparsed.cpool.get_string(idx_wild_a).unwrap().unwrap().raw_bytes(),
        &[0xFF, 0x01, 0x41]
    );
    assert_eq!(
        reparsed.cpool.get_string(idx_wild_b).unwrap().unwrap().raw_bytes(),
        &[0xFE, 0x01, 0x41]
    );
    assert_eq!(
        afdec_avm2::verify::resolve_type_multiname(&reparsed, mn_vec_vec_int),
        VerifierType::Vector(Box::new(VerifierType::Vector(Box::new(VerifierType::Int))))
    );
    assert_eq!(reparsed.metadata[0].items.len(), 2);
    assert_eq!(reparsed.metadata[0].items[0].key, s_k1);
    assert_eq!(reparsed.metadata[0].items[0].value, s_v1);
    assert_eq!(reparsed.metadata[0].items[1].key, s_k2);
    assert_eq!(reparsed.metadata[0].items[1].value, s_v2);
}

// ============================================================================
// 3. LookupSwitch (instr_start) vs Regular Branch (instr_end) Relocation Symmetry
// ============================================================================

#[test]
fn lookupswitch_instr_start_vs_branch_instr_end_symmetry_and_relocation() {
    // Build a symbolic program featuring:
    //  0: getlocal_1
    //  1: pushbyte 0
    //  2: iflt -> label 8 (regular branch: s24 relative to instr_end!)
    //  3: label (loop target for negative lookupswitch case!)
    //  4: getlocal_1
    //  5: lookupswitch default -> label 8, cases [label 6, label 7, label 3] (relative to instr_start!)
    //  6: pushbyte 10; returnvalue
    //  8 (after 6,7): ...
    let mut reloc = RelocCode {
        instrs: vec![
            RelocInstr::Op(Avm2Op::GetLocal1),                        // 0
            RelocInstr::Op(Avm2Op::PushByte(0)),                      // 1
            RelocInstr::Branch {                                      // 2: iflt -> 10
                opcode: 0x15,
                target: RelocTarget::Label(RelocLabel(10)),
            },
            RelocInstr::Op(Avm2Op::Label),                            // 3 (backward target!)
            RelocInstr::Op(Avm2Op::GetLocal1),                        // 4
            RelocInstr::LookupSwitch {                                // 5
                default_target: RelocTarget::Label(RelocLabel(10)),
                case_targets: vec![
                    RelocTarget::Label(RelocLabel(6)),
                    RelocTarget::Label(RelocLabel(8)),
                    RelocTarget::Label(RelocLabel(3)), // negative offset back to label 3!
                ],
            },
            RelocInstr::Op(Avm2Op::PushByte(10)),                     // 6
            RelocInstr::Op(Avm2Op::ReturnValue),                      // 7
            RelocInstr::Op(Avm2Op::PushByte(20)),                     // 8
            RelocInstr::Op(Avm2Op::ReturnValue),                      // 9
            RelocInstr::Op(Avm2Op::PushByte(99)),                     // 10 (default / iflt target)
            RelocInstr::Op(Avm2Op::ReturnValue),                      // 11
        ],
        exceptions: Vec::new(),
    };

    let (code1, _) = reloc.encode().expect("encode initial reloc");
    let decoded1 = decode_instructions(&code1).expect("decode initial");
    assert_eq!(encode_ops(&decoded1.iter().map(|d| d.op.clone()).collect::<Vec<_>>()).unwrap(), code1);

    // Explicitly verify wire delta math!
    let iflt_ins = &decoded1[2];
    let sw_ins = &decoded1[5];
    let lbl3_off = decoded1[3].offset;
    let lbl6_off = decoded1[6].offset;
    let lbl8_off = decoded1[8].offset;
    let lbl10_off = decoded1[10].offset;

    // Regular branch: delta = target - instr_end
    assert_eq!(
        iflt_ins.op.branch_delta().unwrap(),
        lbl10_off as i32 - iflt_ins.end_offset() as i32
    );
    assert_eq!(iflt_ins.branch_target_offset(), Some(i64::from(lbl10_off)));

    // LookupSwitch: EVERY delta = target - instr_start (NOT instr_end!)
    if let Avm2Op::LookupSwitch {
        default_offset,
        case_offsets,
    } = &sw_ins.op
    {
        assert_eq!(*default_offset, lbl10_off as i32 - sw_ins.offset as i32);
        assert_eq!(case_offsets[0], lbl6_off as i32 - sw_ins.offset as i32);
        assert_eq!(case_offsets[1], lbl8_off as i32 - sw_ins.offset as i32);
        assert_eq!(case_offsets[2], lbl3_off as i32 - sw_ins.offset as i32);
        assert!(case_offsets[2] < 0, "backward case offset must be negative");
    } else {
        panic!("expected LookupSwitch at index 5");
    }

    // Now mutate instruction widths (widen GetLocal1 -> GetLocal(200) [3 bytes] and insert Nop)
    // and verify RelocCode re-relocates both regular branches and lookupswitch cleanly!
    reloc.instrs[4] = RelocInstr::Op(Avm2Op::GetLocal(200)); // 3 bytes instead of 1 byte!
    let (code2, _) = reloc.encode().expect("encode relocated");
    assert_eq!(code2.len(), code1.len() + 2);
    let decoded2 = decode_instructions(&code2).expect("decode relocated");
    assert_eq!(
        decoded2[2].branch_target_offset(),
        Some(i64::from(decoded2[10].offset))
    );
    assert_eq!(
        decoded2[5].lookup_switch_targets(),
        Some((
            i64::from(decoded2[10].offset),
            vec![
                i64::from(decoded2[6].offset),
                i64::from(decoded2[8].offset),
                i64::from(decoded2[3].offset),
            ]
        ))
    );
    // Lift back to RelocCode and re-encode -> 100% byte-identical
    let lifted = RelocCode::from_decoded(&decoded2, code2.len() as u32, &[]);
    let (code3, _) = lifted.encode().expect("re-encode lifted");
    assert_eq!(code2, code3);
}

// ============================================================================
// 4. Append-Only CoW Pool + Surgical 1-Method Replacement + SwfContainer Writeback
// ============================================================================

fn build_three_method_abc() -> AbcFileSnapshot {
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(1), "game_logic");
    let pool = snap.cpool_mut();
    let s_hello = pool.intern_string("hello").unwrap();
    let _mn_int = pool.intern_qname(NamespaceKind::PackageNamespace, "", "int").unwrap();
    let mn_str = pool.intern_qname(NamespaceKind::PackageNamespace, "", "String").unwrap();
    let mn_void = pool.intern_qname(NamespaceKind::PackageNamespace, "", "void").unwrap();

    // 3 methods: m0 (script init), m1 (to be surgically patched), m2 (untouched)
    for ret in [mn_void, mn_str, mn_void] {
        snap.methods.push(Arc::new(MethodInfo {
            param_types: Vec::new(),
            return_type: ret,
            name: 0,
            flags: MethodFlags::empty(),
            options: None,
            param_names: None,
        }));
    }
    snap.scripts.push(Arc::new(ScriptInfo {
        init: 0,
        traits: Vec::new(),
    }));

    // Put distinct recognizable bytecode sequences in m0, m1, m2 (including `nop; nop` in m0 & m2)
    let code0 = encode_ops(&[Avm2Op::Nop, Avm2Op::Nop, Avm2Op::ReturnVoid]).unwrap();
    let code1 = encode_ops(&[Avm2Op::PushString(s_hello), Avm2Op::ReturnValue]).unwrap();
    let code2 = encode_ops(&[Avm2Op::PushByte(7), Avm2Op::Pop, Avm2Op::ReturnVoid]).unwrap();

    for (idx, code) in [(0u32, code0), (1u32, code1), (2u32, code2)] {
        snap.bodies.push(Arc::new(MethodBodySlot {
            method_idx: idx,
            max_stack: 2,
            local_count: 1,
            init_scope_depth: 0,
            max_scope_depth: 1,
            code: MethodCodeStorage::Compiled(Arc::from(code)),
            exceptions: Vec::new(),
            traits: Vec::new(),
            dirty: false,
        }));
    }
    snap
}

fn wrap_abc_in_swf(abc_bytes: Vec<u8>) -> Vec<u8> {
    let container = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version: 15,
            frame_size: Rect::from_px(RectPx::new(0.0, 0.0, 800.0, 600.0)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 60 << 8,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: vec![
            TagSlot::new_parsed(
                TagSlotId(0),
                TypedTag::FileAttributes(FileAttributesTag {
                    action_script_3: true,
                    ..Default::default()
                }),
            ),
            TagSlot::new_parsed(
                TagSlotId(1),
                TypedTag::DoAbc2(DoAbc2Tag {
                    flags: 1,
                    name: SwfString::from_utf8("game_logic"),
                    abc_data: PayloadSlice::from_owned(abc_bytes),
                }),
            ),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: afdec_swf::CharacterIdAllocator::new(),
    };
    let (swf_bytes, _) = emit_swf(&container, &EmitOptions::default()).expect("emit swf");
    swf_bytes
}

#[test]
fn append_only_cow_pool_and_surgical_single_method_writeback() {
    let initial_abc = build_three_method_abc();
    let (initial_abc_bytes, _) = emit_abc(&initial_abc, &AbcEmitOptions::default()).unwrap();
    let swf_bytes = wrap_abc_in_swf(initial_abc_bytes);

    let mut container = parse_swf(&swf_bytes).expect("parse swf");
    let abcs = extract_abcs_from_swf(&container).expect("extract abcs");
    assert_eq!(abcs.len(), 1);
    let orig_snap = abcs[0].clone();
    let mut edited_snap = orig_snap.clone();

    // Capture exact original bytecode slices of untouched methods #0 and #2
    let orig_code0 = orig_snap.bodies[0].code_bytes(&orig_snap.backing_bytes).to_vec();
    let orig_code2 = orig_snap.bodies[2].code_bytes(&orig_snap.backing_bytes).to_vec();
    let orig_str_len = orig_snap.cpool.orig_string_count();
    let orig_mn_len = orig_snap.cpool.orig_multiname_count();

    // Intern an existing string -> returns existing index (no append!)
    let existing_hello = edited_snap.cpool_mut().intern_string("hello").unwrap();
    assert!(existing_hello <= orig_str_len);
    assert_eq!(edited_snap.cpool.string_len(), orig_str_len);

    // Intern a brand-new string & multiname -> strictly appended at tail; orig snapshot untouched (CoW!)
    let new_str_idx = edited_snap.cpool_mut().intern_string("patched_gold_999").unwrap();
    assert_eq!(new_str_idx, orig_str_len + 1);
    let new_mn_idx = edited_snap
        .cpool_mut()
        .intern_qname(NamespaceKind::PackageNamespace, "game.mod", "Boost")
        .unwrap();
    assert!(new_mn_idx > orig_mn_len);
    assert_eq!(
        orig_snap.cpool.string_len(),
        orig_str_len,
        "CoW isolation: original snapshot pool must be unchanged"
    );

    // Surgically replace ONLY MethodBodySlot #1
    let new_code1 = encode_ops(&[Avm2Op::PushString(new_str_idx), Avm2Op::ReturnValue]).unwrap();
    edited_snap.replace_method_code(1, new_code1.clone()).unwrap();

    // Verify all 3 methods before writing back
    let report = verify_abc(&edited_snap, None, "main");
    assert!(report.ok, "unexpected verify errors: {:#?}", report.diagnostics);

    // Write back into SwfContainer and emit SWF
    let abc_stats =
        write_abc_to_swf(&mut container, &edited_snap, &AbcEmitOptions::default()).unwrap();
    assert_eq!(abc_stats.dirty_bodies_emitted, 1);
    assert_eq!(abc_stats.untouched_bodies_verbatim, 2);
    assert!(abc_stats.swf_tag_marked_dirty);

    let (patched_swf, swf_stats) = emit_swf(&container, &EmitOptions::default()).unwrap();
    assert_eq!(
        swf_stats.dirty_tags_reencoded, 1,
        "only the single DoABC2 tag should be re-encoded"
    );

    // Re-parse SWF + ABC and verify untouched method byte slices are 100% verbatim identical
    let reparsed_swf = parse_swf(&patched_swf).unwrap();
    let reparsed_abcs = extract_abcs_from_swf(&reparsed_swf).unwrap();
    let reparsed = &reparsed_abcs[0];
    assert_eq!(
        reparsed.bodies[0].code_bytes(&reparsed.backing_bytes),
        orig_code0.as_slice()
    );
    assert_eq!(
        reparsed.bodies[1].code_bytes(&reparsed.backing_bytes),
        new_code1.as_slice()
    );
    assert_eq!(
        reparsed.bodies[2].code_bytes(&reparsed.backing_bytes),
        orig_code2.as_slice()
    );
    assert!(verify_abc(reparsed, None, "main").ok);
}

// ============================================================================
// 5. Optional `compact_pools: true` Reachability GC & Branch Relocation
// ============================================================================

#[test]
fn compact_pools_gc_purges_dead_entries_preserves_distinct_private_ns_and_relocates() {
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "gc_test");
    let pool = snap.cpool_mut();

    // Insert 140 dead strings so the live string lands at index > 128 (2-byte u30!)
    for i in 0..140 {
        pool.intern_string(format!("dead_unused_str_{i}")).unwrap();
    }
    let live_str = pool.intern_string("live_message").unwrap();
    assert!(live_str > 128);

    // Create two distinct reachable PrivateNs with identical name "" + one unreachable PrivateNs
    let s_empty = pool.intern_string("").unwrap();
    let priv_a = pool.alloc_private_namespace(s_empty).unwrap();
    let _priv_dead = pool.alloc_private_namespace(s_empty).unwrap();
    let priv_b = pool.alloc_private_namespace(s_empty).unwrap();
    let s_field = pool.intern_string("secret").unwrap();
    let mn_priv_a = pool
        .intern_multiname(MultinameInfo::QName {
            ns: priv_a,
            name: s_field,
        })
        .unwrap();
    let mn_priv_b = pool
        .intern_multiname(MultinameInfo::QName {
            ns: priv_b,
            name: s_field,
        })
        .unwrap();

    snap.methods.push(Arc::new(MethodInfo {
        param_types: Vec::new(),
        return_type: 0,
        name: 0,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));
    snap.scripts.push(Arc::new(ScriptInfo {
        init: 0,
        traits: vec![
            TraitInfo {
                name: mn_priv_a,
                attr: TraitAttr::empty(),
                data: TraitData::Slot {
                    slot_id: 1,
                    type_name: 0,
                    vindex: 0,
                    vkind: None,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_priv_b,
                attr: TraitAttr::empty(),
                data: TraitData::Slot {
                    slot_id: 2,
                    type_name: 0,
                    vindex: 0,
                    vkind: None,
                },
                metadata: None,
            },
        ],
    }));

    // Build method with a branch jumping over `pushstring live_str` (which will shrink from 3 bytes to 2 bytes!)
    let reloc = RelocCode {
        instrs: vec![
            RelocInstr::Op(Avm2Op::PushTrue),
            RelocInstr::Branch {
                opcode: 0x11, // iftrue -> label 4
                target: RelocTarget::Label(RelocLabel(4)),
            },
            RelocInstr::Op(Avm2Op::PushString(live_str)),
            RelocInstr::Op(Avm2Op::ReturnValue),
            RelocInstr::Op(Avm2Op::PushString(live_str)),
            RelocInstr::Op(Avm2Op::ReturnValue),
        ],
        exceptions: Vec::new(),
    };
    let (code, _) = reloc.encode().unwrap();
    snap.bodies.push(Arc::new(MethodBodySlot {
        method_idx: 0,
        max_stack: 1,
        local_count: 1,
        init_scope_depth: 0,
        max_scope_depth: 1,
        code: MethodCodeStorage::Compiled(Arc::from(code)),
        exceptions: Vec::new(),
        traits: Vec::new(),
        dirty: true,
    }));

    let (raw_uncompacted, _) = emit_abc(&snap, &AbcEmitOptions { compact_pools: false }).unwrap();
    let (raw_compacted, stats) = emit_abc(&snap, &AbcEmitOptions { compact_pools: true }).unwrap();
    assert!(stats.pools_compacted);
    assert!(
        raw_compacted.len() < raw_uncompacted.len(),
        "compacted ABC must shrink after purging 140 dead strings"
    );

    let reparsed = parse_abc_standalone(AbcId(0), &raw_compacted).expect("parse compacted");
    assert_eq!(reparsed.cpool.string_len(), 3, "only live_message, \"\", secret remain");
    assert_eq!(
        reparsed.cpool.namespace_len(),
        2,
        "both reachable PrivateNs entries must remain distinct (dead one dropped)"
    );
    assert_ne!(reparsed.scripts[0].traits[0].name, reparsed.scripts[0].traits[1].name);

    let report = verify_abc(&reparsed, None, "main");
    assert!(
        report.ok,
        "compacted & relocated bytecode must verify cleanly: {:#?}",
        report.diagnostics
    );
}

// ============================================================================
// 6. Static Verifier Dedicated Positive & Negative Tests
// ============================================================================

/// Helper to build a single-method ABC snapshot for verifier unit tests.
fn single_method_abc(
    param_types: Vec<u32>,
    flags: MethodFlags,
    code: Vec<u8>,
    exceptions: Vec<ExceptionInfo>,
    limits: (u32, u32, u32, u32),
    setup_pool: impl FnOnce(&mut ConstantPool),
) -> AbcFileSnapshot {
    let (max_stack, local_count, init_scope_depth, max_scope_depth) = limits;
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "verify_test");
    setup_pool(snap.cpool_mut());
    snap.methods.push(Arc::new(MethodInfo {
        param_types,
        return_type: 0,
        name: 0,
        flags,
        options: None,
        param_names: None,
    }));
    snap.scripts.push(Arc::new(ScriptInfo {
        init: 0,
        traits: Vec::new(),
    }));
    snap.bodies.push(Arc::new(MethodBodySlot {
        method_idx: 0,
        max_stack,
        local_count,
        init_scope_depth,
        max_scope_depth,
        code: MethodCodeStorage::Compiled(Arc::from(code)),
        exceptions,
        traits: Vec::new(),
        dirty: true,
    }));
    snap
}

#[test]
fn verifier_positive_loop_lub_hierarchy_and_autofill_limits() {
    // Test ClassHierarchyProvider LUB directly first:
    let mut hierarchy = AbcClassHierarchy::with_builtins();
    let actor = ResolvedClassId::new("game", "Actor");
    let player = ResolvedClassId::new("game", "Player");
    let enemy = ResolvedClassId::new("game", "Enemy");
    let obj = ResolvedClassId::new("", "Object");
    hierarchy.register_class(actor.clone(), obj, Vec::new());
    hierarchy.register_class(player.clone(), actor.clone(), Vec::new());
    hierarchy.register_class(enemy.clone(), actor.clone(), Vec::new());

    assert_eq!(
        VerifierType::Int.lub(&VerifierType::Uint, &hierarchy),
        VerifierType::Number
    );
    assert_eq!(
        VerifierType::Null.lub(&VerifierType::Instance(player.clone()), &hierarchy),
        VerifierType::Instance(player.clone())
    );
    assert_eq!(
        VerifierType::Instance(player.clone())
            .lub(&VerifierType::Instance(enemy.clone()), &hierarchy),
        VerifierType::Instance(actor.clone())
    );
    assert_eq!(
        VerifierType::Instance(ResolvedClassId::new("flash.display", "MovieClip")).lub(
            &VerifierType::Instance(ResolvedClassId::new("flash.display", "Shape")),
            &hierarchy
        ),
        VerifierType::Instance(ResolvedClassId::new("flash.display", "DisplayObject"))
    );

    // Loop + multi-branch method merging Int & Uint -> Number on stack and in local r2,
    // plus pushscope/popscope, with intentionally zeroed header limits to test `verify_and_autofill_body`!
    let mut mn_player = 0;
    let mut mn_enemy = 0;
    let mut snap = single_method_abc(
        Vec::new(),
        MethodFlags::empty(),
        Vec::new(),
        Vec::new(),
        (0, 0, 2, 0),
        |pool| {
            let _ = pool.intern_uint(42).unwrap();
            mn_player = pool
                .intern_qname(NamespaceKind::PackageNamespace, "game", "Player")
                .unwrap();
            mn_enemy = pool
                .intern_qname(NamespaceKind::PackageNamespace, "game", "Enemy")
                .unwrap();
        },
    );

    let reloc = RelocCode {
        instrs: vec![
            RelocInstr::Op(Avm2Op::GetLocal0),                  // 0
            RelocInstr::Op(Avm2Op::PushScope),                  // 1: local scope depth 1
            RelocInstr::Op(Avm2Op::PushByte(0)),                // 2
            RelocInstr::Op(Avm2Op::SetLocal1),                  // 3: r1 = int
            RelocInstr::Op(Avm2Op::Label),                      // 4: loop head
            RelocInstr::Op(Avm2Op::GetLocal1),                  // 5
            RelocInstr::Op(Avm2Op::PushByte(5)),                // 6
            RelocInstr::Branch {                                // 7: ifge -> 17 (exit)
                opcode: 0x18,
                target: RelocTarget::Label(RelocLabel(17)),
            },
            RelocInstr::Op(Avm2Op::PushTrue),                   // 8
            RelocInstr::Branch {                                // 9: iffalse -> 13
                opcode: 0x12,
                target: RelocTarget::Label(RelocLabel(13)),
            },
            RelocInstr::Op(Avm2Op::PushNull),                   // 10
            RelocInstr::Op(Avm2Op::Coerce(mn_player)),          // 11: stack = [Instance(Player)]
            RelocInstr::Branch {                                // 12: jump -> 15
                opcode: 0x10,
                target: RelocTarget::Label(RelocLabel(15)),
            },
            RelocInstr::Op(Avm2Op::PushNull),                   // 13
            RelocInstr::Op(Avm2Op::Coerce(mn_enemy)),           // 14: stack = [Instance(Enemy)]
            RelocInstr::Op(Avm2Op::SetLocal2),                  // 15: r2 = LUB(Player, Enemy) = Actor
            RelocInstr::Op(Avm2Op::IncLocalI(1)),               // 16: r1++
            RelocInstr::Op(Avm2Op::PopScope),                   // 17
            RelocInstr::Op(Avm2Op::GetLocal1),                  // 18
            RelocInstr::Op(Avm2Op::ReturnValue),                // 19
        ],
        exceptions: Vec::new(),
    };
    let (code, _) = reloc.encode().unwrap();
    let mut body = (*snap.bodies[0]).clone();
    body.replace_compiled_code(code);

    let rep = verify_and_autofill_body(&snap, &mut body, Some(&hierarchy), "main");
    assert!(rep.ok, "expected loop/branch LUB to verify cleanly: {:#?}", rep.diagnostics);
    assert_eq!(body.max_stack, 2, "peak operand stack is 2 (getlocal_1 + pushbyte 5)");
    assert_eq!(body.local_count, 3, "uses r0, r1, r2 -> local_count = 3");
    assert_eq!(body.init_scope_depth, 2);
    assert_eq!(body.max_scope_depth, 3, "init 2 + local scope 1 = 3");

    // Now verify in strict mode with backfilled limits
    snap.replace_method_body(0, body).unwrap();
    let strict_rep = verify_abc(&snap, Some(&hierarchy), "main");
    assert!(strict_rep.ok, "strict verify failed: {:#?}", strict_rep.diagnostics);
}

#[test]
fn verifier_rejects_branch_stack_height_mismatch_with_causal_context() {
    // iftrue -> label 4 (stack depth 1); fallthrough pushes 2 items -> join at 4 (depth 2 vs 1)!
    let reloc = RelocCode {
        instrs: vec![
            RelocInstr::Op(Avm2Op::PushByte(1)),        // 0: stack [int]
            RelocInstr::Op(Avm2Op::PushTrue),           // 1: stack [int, bool]
            RelocInstr::Branch {                        // 2: iftrue -> 4 (stack [int], depth 1)
                opcode: 0x11,
                target: RelocTarget::Label(RelocLabel(4)),
            },
            RelocInstr::Op(Avm2Op::PushByte(2)),        // 3: fallthrough stack [int, int], depth 2
            RelocInstr::Op(Avm2Op::ReturnValue),        // 4: JOIN POINT!
        ],
        exceptions: Vec::new(),
    };
    let (code, _) = reloc.encode().unwrap();
    let snap = single_method_abc(
        Vec::new(),
        MethodFlags::empty(),
        code,
        Vec::new(),
        (4, 1, 0, 1),
        |_| {},
    );

    let rep = verify_abc(&snap, None, "main");
    assert!(!rep.ok);
    let diag = rep
        .diagnostics
        .iter()
        .find(|d| d.code == "AVM2_STACK_MISMATCH")
        .expect("expected AVM2_STACK_MISMATCH diagnostic");
    assert!(diag.bytecode_offset.is_some());
    assert!(diag.fix_hint.is_some());
    let ctx = diag
        .causal_context
        .as_ref()
        .expect("expected causal_context with predecessor A/B stack snapshots");
    assert!(ctx.get("predecessor_a").is_some());
    assert!(ctx.get("predecessor_b").is_some());
}

#[test]
fn verifier_catch_scope_unbalanced_on_merge_and_outer_scope_access_and_fixed_when_restored() {
    // Case A: try pushes `this` scope before/inside try; catch does NOT restore scope and merges
    // with normal post-try block -> MUST report AVM2_CATCH_SCOPE_UNBALANCED!
    let build_try_catch = |restore_scope_in_catch: bool, access_scope_in_catch: bool| {
        let mut full = vec![
            RelocInstr::Op(Avm2Op::GetLocal0),       // 0
            RelocInstr::Op(Avm2Op::PushScope),       // 1: scope depth 1
            RelocInstr::Op(Avm2Op::PushTrue),        // 2 (try from)
            RelocInstr::Branch {                     // 3: iftrue -> 6 (normal exit jump)
                opcode: 0x11,
                target: RelocTarget::Label(RelocLabel(6)),
            },
            RelocInstr::Op(Avm2Op::PushByte(1)),     // 4
            RelocInstr::Op(Avm2Op::Throw),           // 5: throws inside [2..6)!
            RelocInstr::Branch {                     // 6 (try to): jump -> exit
                opcode: 0x10,
                target: RelocTarget::Label(RelocLabel(0)), // patched below
            },
        ];
        let c_start = full.len() as u32;
        if restore_scope_in_catch {
            full.push(RelocInstr::Op(Avm2Op::GetLocal0));
            full.push(RelocInstr::Op(Avm2Op::PushScope));
        }
        if access_scope_in_catch {
            full.push(RelocInstr::Op(Avm2Op::GetScopeObject(0)));
            full.push(RelocInstr::Op(Avm2Op::Pop));
        }
        full.push(RelocInstr::Op(Avm2Op::Pop)); // pop caught exception
        let exit_idx = full.len() as u32;
        full.push(RelocInstr::Op(Avm2Op::PopScope));
        full.push(RelocInstr::Op(Avm2Op::ReturnVoid));
        full[6] = RelocInstr::Branch {
            opcode: 0x10,
            target: RelocTarget::Label(RelocLabel(exit_idx)),
        };

        let reloc = RelocCode {
            instrs: full,
            exceptions: vec![afdec_avm2::RelocException {
                from: RelocTarget::Label(RelocLabel(2)),
                to: RelocTarget::Label(RelocLabel(6)),
                target: RelocTarget::Label(RelocLabel(c_start)),
                exc_type: 0,
                var_name: 0,
            }],
        };
        let (code, excs) = reloc.encode().unwrap();
        single_method_abc(
            Vec::new(),
            MethodFlags::empty(),
            code,
            excs,
            (4, 2, 1, 3),
            |_| {},
        )
    };

    // Case 1: catch does NOT restore scope and merges with normal post-try path -> AVM2_CATCH_SCOPE_UNBALANCED
    let snap_merge = build_try_catch(false, false);
    let rep_merge = verify_abc(&snap_merge, None, "main");
    assert!(!rep_merge.ok);
    let diag = rep_merge
        .diagnostics
        .iter()
        .find(|d| d.code == "AVM2_CATCH_SCOPE_UNBALANCED")
        .expect("expected AVM2_CATCH_SCOPE_UNBALANCED on catch/normal merge");
    let ctx = diag.causal_context.as_ref().expect("causal_context");
    assert!(ctx.get("predecessor_a").is_some());
    assert!(ctx.get("predecessor_b").is_some());

    // Case 2: catch does NOT restore scope and directly reads outer scope via getscopeobject(0) -> AVM2_CATCH_SCOPE_UNBALANCED
    let snap_access = build_try_catch(false, true);
    let rep_access = verify_abc(&snap_access, None, "main");
    assert!(!rep_access.ok);
    assert!(
        rep_access
            .diagnostics
            .iter()
            .any(|d| d.code == "AVM2_CATCH_SCOPE_UNBALANCED"),
        "expected AVM2_CATCH_SCOPE_UNBALANCED when catch accesses un-restored outer scope: {:#?}",
        rep_access.diagnostics
    );

    // Case 3: catch DOES restore scope via `getlocal_0; pushscope` -> PASSES!
    let snap_ok = build_try_catch(true, true);
    let rep_ok = verify_abc(&snap_ok, None, "main");
    assert!(
        rep_ok.ok,
        "expected catch with restored scope to pass verification: {:#?}",
        rep_ok.diagnostics
    );
}

#[test]
fn verifier_rejects_uninitialized_local_and_illegal_getlocal_0() {
    // 1. Direct read of uninitialized local r2
    let code_uninit = encode_ops(&[Avm2Op::GetLocal2, Avm2Op::ReturnValue]).unwrap();
    let snap_uninit = single_method_abc(
        Vec::new(),
        MethodFlags::empty(),
        code_uninit,
        Vec::new(),
        (2, 3, 0, 1),
        |_| {},
    );
    let rep = verify_abc(&snap_uninit, None, "main");
    assert!(!rep.ok);
    assert!(rep.diagnostics.iter().any(|d| d.code == "AVM2_UNINIT_LOCAL"));

    // 2. Local r1 initialized on ONLY one branch of if/else, then read after join -> AVM2_UNINIT_LOCAL
    let reloc_partial = RelocCode {
        instrs: vec![
            RelocInstr::Op(Avm2Op::PushTrue),
            RelocInstr::Branch {
                opcode: 0x11,
                target: RelocTarget::Label(RelocLabel(4)),
            },
            RelocInstr::Op(Avm2Op::PushByte(42)),
            RelocInstr::Op(Avm2Op::SetLocal1),
            RelocInstr::Op(Avm2Op::GetLocal1),
            RelocInstr::Op(Avm2Op::ReturnValue),
        ],
        exceptions: Vec::new(),
    };
    let (code_partial, _) = reloc_partial.encode().unwrap();
    let snap_partial = single_method_abc(
        Vec::new(),
        MethodFlags::empty(),
        code_partial,
        Vec::new(),
        (2, 2, 0, 1),
        |_| {},
    );
    let rep_partial = verify_abc(&snap_partial, None, "main");
    assert!(!rep_partial.ok);
    assert!(
        rep_partial
            .diagnostics
            .iter()
            .any(|d| d.code == "AVM2_UNINIT_LOCAL"),
        "expected AVM2_UNINIT_LOCAL on partially initialized local: {:#?}",
        rep_partial.diagnostics
    );

    // 3. Illegal `getlocal_0` after `kill 0` -> AVM2_INVALID_THIS
    let code_kill0 = encode_ops(&[Avm2Op::Kill(0), Avm2Op::GetLocal0, Avm2Op::ReturnValue]).unwrap();
    let snap_kill0 = single_method_abc(
        Vec::new(),
        MethodFlags::empty(),
        code_kill0,
        Vec::new(),
        (2, 1, 0, 1),
        |_| {},
    );
    let (diags_kill0, limits_kill0) =
        verify_method_body(&snap_kill0, 0, &AbcClassHierarchy::with_builtins(), "main");
    assert!(limits_kill0.is_none());
    assert!(
        diags_kill0.iter().any(|d| d.code == "AVM2_INVALID_THIS"),
        "expected AVM2_INVALID_THIS after kill 0: {:#?}",
        diags_kill0
    );

    // 4. Illegal `local_count == 0` -> AVM2_INVALID_THIS
    let code_zero_lc = encode_ops(&[Avm2Op::GetLocal0, Avm2Op::ReturnValue]).unwrap();
    let snap_zero_lc = single_method_abc(
        Vec::new(),
        MethodFlags::empty(),
        code_zero_lc,
        Vec::new(),
        (2, 0, 0, 1),
        |_| {},
    );
    let rep_zero_lc = verify_abc(&snap_zero_lc, None, "main");
    assert!(!rep_zero_lc.ok);
    assert!(rep_zero_lc.diagnostics.iter().any(|d| d.code == "AVM2_INVALID_THIS"));
}

// ============================================================================
// 7. Red Team Hardening Suite: All ~160 Opcodes, Runtime Multiname Stack Order,
//    Internal Opcode / Super / Type-Multiname Rejection, Catch Uninit LUB,
//    and Full-Schema `compact_pools: true` Remapping
// ============================================================================

#[test]
fn exhaustive_all_avm2_opcodes_codec_and_encoded_len_symmetry() {
    let all_ops = vec![
        Avm2Op::Bkpt,
        Avm2Op::Nop,
        Avm2Op::Throw,
        Avm2Op::GetSuper(1),
        Avm2Op::SetSuper(2),
        Avm2Op::Dxns(3),
        Avm2Op::DxnsLate,
        Avm2Op::Kill(4),
        Avm2Op::Label,
        Avm2Op::Lf32x4,
        Avm2Op::Sf32x4,
        Avm2Op::IfNlt(S24_MIN),
        Avm2Op::IfNle(-12345),
        Avm2Op::IfNgt(-1),
        Avm2Op::IfNge(0),
        Avm2Op::Jump(S24_MAX),
        Avm2Op::IfTrue(4),
        Avm2Op::IfFalse(-4),
        Avm2Op::IfEq(127),
        Avm2Op::IfNe(-128),
        Avm2Op::IfLt(1024),
        Avm2Op::IfLe(-1024),
        Avm2Op::IfGt(65535),
        Avm2Op::IfGe(-65536),
        Avm2Op::IfStrictEq(8),
        Avm2Op::IfStrictNe(-8),
        Avm2Op::LookupSwitch {
            default_offset: -16,
            case_offsets: vec![S24_MIN, -4, 0, 12, S24_MAX],
        },
        Avm2Op::PushWith,
        Avm2Op::PopScope,
        Avm2Op::NextName,
        Avm2Op::HasNext,
        Avm2Op::PushNull,
        Avm2Op::PushUndefined,
        Avm2Op::PushFloat(1),
        Avm2Op::NextValue,
        Avm2Op::PushByte(-128),
        Avm2Op::PushShort(-200_000),
        Avm2Op::PushTrue,
        Avm2Op::PushFalse,
        Avm2Op::PushNan,
        Avm2Op::Pop,
        Avm2Op::Dup,
        Avm2Op::Swap,
        Avm2Op::PushString(300),
        Avm2Op::PushInt(1),
        Avm2Op::PushUint(2),
        Avm2Op::PushDouble(3),
        Avm2Op::PushScope,
        Avm2Op::PushNamespace(4),
        Avm2Op::HasNext2 {
            object_reg: 1,
            index_reg: 200,
        },
        Avm2Op::Li8,
        Avm2Op::Li16,
        Avm2Op::Li32,
        Avm2Op::Lf32,
        Avm2Op::Lf64,
        Avm2Op::Si8,
        Avm2Op::Si16,
        Avm2Op::Si32,
        Avm2Op::Sf32,
        Avm2Op::Sf64,
        Avm2Op::NewFunction(15),
        Avm2Op::Call(3),
        Avm2Op::Construct(2),
        Avm2Op::CallMethod {
            disp_id: 1,
            arg_count: 2,
        },
        Avm2Op::CallStatic {
            method: 4,
            arg_count: 1,
        },
        Avm2Op::CallSuper {
            multiname: 129,
            arg_count: 2,
        },
        Avm2Op::CallProperty {
            multiname: 5,
            arg_count: 0,
        },
        Avm2Op::ReturnVoid,
        Avm2Op::ReturnValue,
        Avm2Op::ConstructSuper(1),
        Avm2Op::ConstructProp {
            multiname: 7,
            arg_count: 3,
        },
        Avm2Op::CallSuperId,
        Avm2Op::CallPropLex {
            multiname: 8,
            arg_count: 1,
        },
        Avm2Op::CallInterface {
            method: 9,
            arg_count: 2,
        },
        Avm2Op::CallSuperVoid {
            multiname: 10,
            arg_count: 0,
        },
        Avm2Op::CallPropVoid {
            multiname: 11,
            arg_count: 4,
        },
        Avm2Op::Sxi1,
        Avm2Op::Sxi8,
        Avm2Op::Sxi16,
        Avm2Op::ApplyType(1),
        Avm2Op::NewObject(2),
        Avm2Op::NewArray(3),
        Avm2Op::NewActivation,
        Avm2Op::NewClass(0),
        Avm2Op::GetDescendants(12),
        Avm2Op::NewCatch(0),
        Avm2Op::FindPropGlobalStrict(13),
        Avm2Op::FindPropGlobal(14),
        Avm2Op::FindPropStrict(15),
        Avm2Op::FindProperty(16),
        Avm2Op::FindDef(17),
        Avm2Op::GetLex(18),
        Avm2Op::SetProperty(19),
        Avm2Op::GetLocal(250),
        Avm2Op::SetLocal(251),
        Avm2Op::GetGlobalScope,
        Avm2Op::GetScopeObject(255),
        Avm2Op::GetProperty(20),
        Avm2Op::GetOuterScope(3),
        Avm2Op::InitProperty(21),
        Avm2Op::DeleteProperty(22),
        Avm2Op::GetSlot(1),
        Avm2Op::SetSlot(2),
        Avm2Op::GetGlobalSlot(3),
        Avm2Op::SetGlobalSlot(4),
        Avm2Op::ConvertS,
        Avm2Op::EscXElem,
        Avm2Op::EscXAttr,
        Avm2Op::ConvertI,
        Avm2Op::ConvertU,
        Avm2Op::ConvertD,
        Avm2Op::ConvertB,
        Avm2Op::ConvertO,
        Avm2Op::CheckFilter,
        Avm2Op::ConvertF,
        Avm2Op::Unplus,
        Avm2Op::ConvertF4,
        Avm2Op::Coerce(23),
        Avm2Op::CoerceB,
        Avm2Op::CoerceA,
        Avm2Op::CoerceI,
        Avm2Op::CoerceD,
        Avm2Op::CoerceS,
        Avm2Op::AsType(24),
        Avm2Op::AsTypeLate,
        Avm2Op::CoerceU,
        Avm2Op::CoerceO,
        Avm2Op::Negate,
        Avm2Op::Increment,
        Avm2Op::IncLocal(5),
        Avm2Op::Decrement,
        Avm2Op::DecLocal(6),
        Avm2Op::TypeOf,
        Avm2Op::Not,
        Avm2Op::BitNot,
        Avm2Op::Add,
        Avm2Op::Subtract,
        Avm2Op::Multiply,
        Avm2Op::Divide,
        Avm2Op::Modulo,
        Avm2Op::LShift,
        Avm2Op::RShift,
        Avm2Op::URShift,
        Avm2Op::BitAnd,
        Avm2Op::BitOr,
        Avm2Op::BitXor,
        Avm2Op::Equals,
        Avm2Op::StrictEquals,
        Avm2Op::LessThan,
        Avm2Op::LessEquals,
        Avm2Op::GreaterThan,
        Avm2Op::GreaterEquals,
        Avm2Op::InstanceOf,
        Avm2Op::IsType(25),
        Avm2Op::IsTypeLate,
        Avm2Op::In,
        Avm2Op::IncrementI,
        Avm2Op::DecrementI,
        Avm2Op::IncLocalI(7),
        Avm2Op::DecLocalI(8),
        Avm2Op::NegateI,
        Avm2Op::AddI,
        Avm2Op::SubtractI,
        Avm2Op::MultiplyI,
        Avm2Op::GetLocal0,
        Avm2Op::GetLocal1,
        Avm2Op::GetLocal2,
        Avm2Op::GetLocal3,
        Avm2Op::SetLocal0,
        Avm2Op::SetLocal1,
        Avm2Op::SetLocal2,
        Avm2Op::SetLocal3,
        Avm2Op::Debug {
            debug_type: 1,
            name: 300,
            reg: 2,
            extra: 99,
        },
        Avm2Op::DebugLine(1024),
        Avm2Op::DebugFile(1),
        Avm2Op::BkptLine(42),
        Avm2Op::Timestamp,
    ];

    assert_eq!(all_ops.len(), 177);
    let distinct_opcodes: std::collections::HashSet<u8> =
        all_ops.iter().map(Avm2Op::opcode_byte).collect();
    assert_eq!(
        distinct_opcodes.len(),
        177,
        "every Avm2Op variant must map to a unique wire opcode byte"
    );

    for op in &all_ops {
        let single = encode_ops(std::slice::from_ref(op)).expect("encode single op");
        assert_eq!(
            single.len() as u32,
            op.encoded_len(),
            "encoded_len() mismatch for {op:?}"
        );
    }

    let full_bytes = encode_ops(&all_ops).expect("encode all 166 ops");
    let decoded = decode_instructions(&full_bytes).expect("decode all 166 ops");
    assert_eq!(decoded.len(), all_ops.len());
    let mut expected_off = 0u32;
    for (dec, orig) in decoded.iter().zip(all_ops.iter()) {
        assert_eq!(&dec.op, orig);
        assert_eq!(dec.offset, expected_off);
        assert_eq!(dec.len, orig.encoded_len());
        expected_off += dec.len;
    }
}

#[test]
fn verifier_runtime_multiname_dynamic_stack_pops_and_type_multiname_rejection() {
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "rt_mn_audit");
    let pool = snap.cpool_mut();
    let s_empty = pool.intern_string("").unwrap();
    let s_prop = pool.intern_string("prop").unwrap();
    let s_cls = pool.intern_string("Child").unwrap();
    let s_base = pool.intern_string("Base").unwrap();
    let s_m = pool.intern_string("run").unwrap();
    let s_vec_pkg = pool.intern_string("__AS3__.vec").unwrap();
    let s_vec = pool.intern_string("Vector").unwrap();
    let s_int = pool.intern_string("int").unwrap();

    let ns_pub = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_vec = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_vec_pkg,
        })
        .unwrap();
    let nss = pool.intern_ns_set(NsSet::new(vec![ns_pub])).unwrap();

    let mn_cls = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_cls,
        })
        .unwrap();
    let mn_base = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_base,
        })
        .unwrap();
    let mn_run = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_m,
        })
        .unwrap();
    let mn_qname = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_prop,
        })
        .unwrap();
    let mn_qname_a = pool
        .intern_multiname(MultinameInfo::QNameA {
            ns: ns_pub,
            name: s_prop,
        })
        .unwrap();
    let mn_rtq = pool
        .intern_multiname(MultinameInfo::RTQName { name: s_prop })
        .unwrap();
    let mn_rtq_a = pool
        .intern_multiname(MultinameInfo::RTQNameA { name: s_prop })
        .unwrap();
    let mn_mnl = pool
        .intern_multiname(MultinameInfo::MultinameL { ns_set: nss })
        .unwrap();
    let mn_mnl_a = pool
        .intern_multiname(MultinameInfo::MultinameLA { ns_set: nss })
        .unwrap();
    let mn_rtql = pool.intern_multiname(MultinameInfo::RTQNameL).unwrap();
    let mn_rtql_a = pool.intern_multiname(MultinameInfo::RTQNameLA).unwrap();

    let mn_vec_q = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_vec,
            name: s_vec,
        })
        .unwrap();
    let mn_int_q = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_int,
        })
        .unwrap();
    let mn_vec_int = pool
        .intern_multiname(MultinameInfo::TypeName {
            qname: mn_vec_q,
            params: smallvec![mn_int_q],
        })
        .unwrap();

    // Methods: 0 = iinit, 1 = cinit, 2 = instance method `run(v:Vector.<int>):int`
    for _ in 0..2 {
        snap.methods.push(Arc::new(MethodInfo {
            param_types: Vec::new(),
            return_type: 0,
            name: 0,
            flags: MethodFlags::empty(),
            options: None,
            param_names: None,
        }));
    }
    snap.methods.push(Arc::new(MethodInfo {
        param_types: vec![mn_vec_int],
        return_type: mn_int_q,
        name: s_m,
        flags: MethodFlags::empty(),
        options: None,
        param_names: None,
    }));

    snap.instances.push(Arc::new(InstanceInfo {
        name: mn_cls,
        super_name: mn_base,
        flags: InstanceFlags(InstanceFlags::CLASS_SEALED),
        protected_ns: None,
        interfaces: Vec::new(),
        iinit: 0,
        traits: vec![TraitInfo {
            name: mn_run,
            attr: TraitAttr::empty(),
            data: TraitData::Method {
                disp_id: 0,
                method: 2,
            },
            metadata: None,
        }],
    }));
    snap.classes.push(Arc::new(ClassInfo {
        cinit: 1,
        traits: Vec::new(),
    }));

    // iinit (method 0) and cinit (method 1)
    let iinit_code = encode_ops(&[
        Avm2Op::GetLocal0,
        Avm2Op::ConstructSuper(0),
        Avm2Op::ReturnVoid,
    ])
    .unwrap();
    let cinit_code = encode_ops(&[Avm2Op::ReturnVoid]).unwrap();
    snap.bodies.push(Arc::new(MethodBodySlot {
        method_idx: 0,
        max_stack: 2,
        local_count: 1,
        init_scope_depth: 1,
        max_scope_depth: 2,
        code: MethodCodeStorage::Compiled(Arc::from(iinit_code)),
        exceptions: Vec::new(),
        traits: Vec::new(),
        dirty: true,
    }));
    snap.bodies.push(Arc::new(MethodBodySlot {
        method_idx: 1,
        max_stack: 1,
        local_count: 1,
        init_scope_depth: 1,
        max_scope_depth: 2,
        code: MethodCodeStorage::Compiled(Arc::from(cinit_code)),
        exceptions: Vec::new(),
        traits: Vec::new(),
        dirty: true,
    }));

    // Positive test on method 2 (`InstanceMember`): exercise ALL runtime multiname kinds (0, 1, 2 pops)
    // across property, lexical, call, construct, delete, descendants, and super instructions!
    let valid_ops = vec![
        // findpropstrict / findproperty with RTQName (+1), MultinameL (+1), RTQNameL (+2)
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::FindPropStrict(mn_rtq),
        Avm2Op::Pop,
        Avm2Op::PushString(s_prop),
        Avm2Op::FindProperty(mn_mnl),
        Avm2Op::Pop,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::PushString(s_prop),
        Avm2Op::FindPropStrict(mn_rtql),
        Avm2Op::Pop,
        // getproperty / setproperty / initproperty with RTQName (+1), MultinameLA (+1), RTQNameL (+2)
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::GetProperty(mn_rtq_a),
        Avm2Op::Pop,
        Avm2Op::GetLocal0,
        Avm2Op::PushString(s_prop),
        Avm2Op::PushByte(7),
        Avm2Op::SetProperty(mn_mnl_a),
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::PushString(s_prop),
        Avm2Op::PushByte(8),
        Avm2Op::InitProperty(mn_rtql_a),
        // deleteproperty & getdescendants with RTQNameL (+2)
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::PushString(s_prop),
        Avm2Op::DeleteProperty(mn_rtql),
        Avm2Op::Pop,
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::PushString(s_prop),
        Avm2Op::GetDescendants(mn_rtql_a),
        Avm2Op::Pop,
        // callproperty / callpropvoid / callproplex / constructprop with runtime multinames + args
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::PushByte(1),
        Avm2Op::CallProperty {
            multiname: mn_rtq,
            arg_count: 1,
        },
        Avm2Op::Pop,
        Avm2Op::GetLocal0,
        Avm2Op::PushString(s_prop),
        Avm2Op::PushByte(1),
        Avm2Op::PushByte(2),
        Avm2Op::CallPropVoid {
            multiname: mn_mnl,
            arg_count: 2,
        },
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::PushString(s_prop),
        Avm2Op::CallPropLex {
            multiname: mn_rtql,
            arg_count: 0,
        },
        Avm2Op::Pop,
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::PushString(s_prop),
        Avm2Op::PushByte(9),
        Avm2Op::ConstructProp {
            multiname: mn_rtql,
            arg_count: 1,
        },
        Avm2Op::Pop,
        // getsuper / setsuper / callsuper / callsupervoid with RTQName (+1), MultinameL (+1), RTQNameL (+2)
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::GetSuper(mn_rtq),
        Avm2Op::Pop,
        Avm2Op::GetLocal0,
        Avm2Op::PushString(s_prop),
        Avm2Op::PushByte(3),
        Avm2Op::SetSuper(mn_mnl),
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::PushString(s_prop),
        Avm2Op::PushByte(4),
        Avm2Op::CallSuper {
            multiname: mn_rtql,
            arg_count: 1,
        },
        Avm2Op::Pop,
        Avm2Op::GetLocal0,
        Avm2Op::PushNamespace(ns_pub),
        Avm2Op::CallSuperVoid {
            multiname: mn_rtq,
            arg_count: 0,
        },
        // Vector.<int>[0] via MultinameL -> pushes exact Int!
        Avm2Op::GetLocal1,
        Avm2Op::PushByte(0),
        Avm2Op::GetProperty(mn_mnl),
        Avm2Op::ReturnValue,
    ];
    snap.bodies.push(Arc::new(MethodBodySlot {
        method_idx: 2,
        max_stack: 6,
        local_count: 2,
        init_scope_depth: 1,
        max_scope_depth: 2,
        code: MethodCodeStorage::Compiled(Arc::from(encode_ops(&valid_ops).unwrap())),
        exceptions: Vec::new(),
        traits: Vec::new(),
        dirty: true,
    }));

    let rep_ok = verify_abc(&snap, None, "main");
    assert!(
        rep_ok.ok,
        "valid runtime multiname sequence must pass: {:#?}",
        rep_ok.diagnostics
    );

    // Negative helper: replace method 2 bytecode and assert expected diagnostic code!
    let check_bad = |bad_ops: &[Avm2Op], expected_code: &str| {
        let mut s = snap.clone();
        s.replace_method_code(2, encode_ops(bad_ops).unwrap())
            .unwrap();
        let rep = verify_abc(&s, None, "main");
        assert!(
            !rep.ok,
            "expected failure `{expected_code}` for ops {bad_ops:?}, but verifier passed!"
        );
        assert!(
            rep.diagnostics.iter().any(|d| d.code == expected_code),
            "expected diagnostic `{expected_code}` for ops {bad_ops:?}, got {:#?}",
            rep.diagnostics
        );
    };

    // Missing runtime key between object and value on `setproperty MultinameL` -> AVM2_STACK_UNDERFLOW
    check_bad(
        &[
            Avm2Op::GetLocal0,
            Avm2Op::PushByte(42),
            Avm2Op::SetProperty(mn_mnl),
            Avm2Op::PushByte(0),
            Avm2Op::ReturnValue,
        ],
        "AVM2_STACK_UNDERFLOW",
    );
    // Missing 2nd runtime part (`ns`) on `setproperty RTQNameL` (only pushed object, name, value = 3 instead of 4!)
    check_bad(
        &[
            Avm2Op::GetLocal0,
            Avm2Op::PushString(s_prop),
            Avm2Op::PushByte(42),
            Avm2Op::SetProperty(mn_rtql),
            Avm2Op::PushByte(0),
            Avm2Op::ReturnValue,
        ],
        "AVM2_STACK_UNDERFLOW",
    );
    // Missing runtime ns on `callproperty RTQName` -> AVM2_STACK_UNDERFLOW
    check_bad(
        &[
            Avm2Op::GetLocal0,
            Avm2Op::PushByte(1),
            Avm2Op::CallProperty {
                multiname: mn_rtq,
                arg_count: 1,
            },
            Avm2Op::ReturnValue,
        ],
        "AVM2_STACK_UNDERFLOW",
    );
    // Missing runtime part on `findpropstrict RTQNameL` (only 1 pushed instead of 2) -> AVM2_STACK_UNDERFLOW
    check_bad(
        &[
            Avm2Op::PushString(s_prop),
            Avm2Op::FindPropStrict(mn_rtql),
            Avm2Op::ReturnValue,
        ],
        "AVM2_STACK_UNDERFLOW",
    );
    // Missing runtime part on `getsuper RTQName` and `setsuper MultinameL` and `callsuper RTQNameL`
    check_bad(
        &[Avm2Op::GetLocal0, Avm2Op::GetSuper(mn_rtq), Avm2Op::ReturnValue],
        "AVM2_STACK_UNDERFLOW",
    );
    check_bad(
        &[
            Avm2Op::GetLocal0,
            Avm2Op::PushByte(1),
            Avm2Op::SetSuper(mn_mnl),
            Avm2Op::PushByte(0),
            Avm2Op::ReturnValue,
        ],
        "AVM2_STACK_UNDERFLOW",
    );
    check_bad(
        &[
            Avm2Op::GetLocal0,
            Avm2Op::PushString(s_prop),
            Avm2Op::CallSuper {
                multiname: mn_rtql,
                arg_count: 0,
            },
            Avm2Op::ReturnValue,
        ],
        "AVM2_STACK_UNDERFLOW",
    );

    // Runtime & attribute & zero multinames strictly rejected on `coerce`, `astype`, `istype`, `getlex`, `finddef`!
    for bad_type_op in [
        Avm2Op::Coerce(mn_rtq),
        Avm2Op::Coerce(mn_mnl),
        Avm2Op::Coerce(mn_qname_a),
        Avm2Op::AsType(mn_rtql),
        Avm2Op::AsType(mn_qname_a),
        Avm2Op::IsType(mn_mnl),
        Avm2Op::IsType(mn_qname_a),
    ] {
        check_bad(
            &[Avm2Op::GetLocal0, bad_type_op, Avm2Op::ReturnValue],
            "AVM2_ILLEGAL_OPCODE_CONTEXT",
        );
    }
    for zero_type_op in [Avm2Op::Coerce(0), Avm2Op::AsType(0), Avm2Op::IsType(0)] {
        check_bad(
            &[Avm2Op::GetLocal0, zero_type_op, Avm2Op::ReturnValue],
            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
        );
    }
    check_bad(
        &[Avm2Op::GetLex(mn_rtq), Avm2Op::ReturnValue],
        "AVM2_ILLEGAL_OPCODE_CONTEXT",
    );
    check_bad(
        &[Avm2Op::FindDef(mn_mnl), Avm2Op::ReturnValue],
        "AVM2_ILLEGAL_OPCODE_CONTEXT",
    );
    // Calling an XML attribute `@prop()` via `callproperty` is illegal in AVM2
    check_bad(
        &[
            Avm2Op::GetLocal0,
            Avm2Op::CallProperty {
                multiname: mn_qname_a,
                arg_count: 0,
            },
            Avm2Op::ReturnValue,
        ],
        "AVM2_ILLEGAL_OPCODE_CONTEXT",
    );
    // `constructsuper` inside an InstanceMember (non-constructor!) is illegal in AVM2
    check_bad(
        &[
            Avm2Op::GetLocal0,
            Avm2Op::ConstructSuper(0),
            Avm2Op::PushByte(0),
            Avm2Op::ReturnValue,
        ],
        "AVM2_ILLEGAL_OPCODE_CONTEXT",
    );
    let _ = mn_qname;
}

#[test]
fn verifier_rejects_internal_opcodes_zero_pool_indices_and_script_super() {
    let mut mn_prop = 0u32;
    let base_snap = single_method_abc(
        Vec::new(),
        MethodFlags(MethodFlags::SET_DXNS),
        encode_ops(&[Avm2Op::ReturnVoid]).unwrap(),
        Vec::new(),
        (4, 2, 1, 2),
        |pool| {
            let _ = pool.intern_int(10).unwrap();
            let _ = pool.intern_uint(20).unwrap();
            let _ = pool.intern_double(3.5).unwrap();
            mn_prop = pool
                .intern_qname(NamespaceKind::PackageNamespace, "", "foo")
                .unwrap();
        },
    );

    let assert_rejected = |ops: &[Avm2Op], expected_code: &str| {
        let mut s = base_snap.clone();
        s.replace_method_code(0, encode_ops(ops).unwrap()).unwrap();
        let rep = verify_abc(&s, None, "main");
        assert!(
            !rep.ok,
            "expected `{expected_code}` for {ops:?}, but verifier passed!"
        );
        assert!(
            rep.diagnostics.iter().any(|d| d.code == expected_code),
            "expected `{expected_code}` for {ops:?}, got {:#?}",
            rep.diagnostics
        );
    };

    // 1. Internal VM-only opcodes (including previously silent `CallSuperId`!)
    for internal_op in [
        Avm2Op::CallSuperId,
        Avm2Op::CallMethod {
            disp_id: 1,
            arg_count: 0,
        },
        Avm2Op::CallInterface {
            method: 0,
            arg_count: 0,
        },
        Avm2Op::FindPropGlobalStrict(mn_prop),
        Avm2Op::FindPropGlobal(mn_prop),
        Avm2Op::PushFloat(1),
    ] {
        assert_rejected(&[internal_op, Avm2Op::ReturnVoid], "AVM2_ILLEGAL_OPCODE_CONTEXT");
    }

    // 2. 1-based pool index 0 rejected on constant pushes, dxns, and debugfile
    for zero_pool_op in [
        Avm2Op::PushString(0),
        Avm2Op::PushInt(0),
        Avm2Op::PushUint(0),
        Avm2Op::PushDouble(0),
        Avm2Op::PushNamespace(0),
        Avm2Op::Dxns(0),
        Avm2Op::DebugFile(0),
    ] {
        assert_rejected(
            &[zero_pool_op, Avm2Op::ReturnVoid],
            "AVM2_POOL_INDEX_OUT_OF_BOUNDS",
        );
    }

    // 3. `super` opcodes rejected inside a Script method
    assert_rejected(
        &[Avm2Op::GetLocal0, Avm2Op::ConstructSuper(0), Avm2Op::ReturnVoid],
        "AVM2_ILLEGAL_OPCODE_CONTEXT",
    );
    assert_rejected(
        &[Avm2Op::GetLocal0, Avm2Op::GetSuper(mn_prop), Avm2Op::Pop, Avm2Op::ReturnVoid],
        "AVM2_ILLEGAL_OPCODE_CONTEXT",
    );
    assert_rejected(
        &[
            Avm2Op::GetLocal0,
            Avm2Op::CallSuperVoid {
                multiname: mn_prop,
                arg_count: 0,
            },
            Avm2Op::ReturnVoid,
        ],
        "AVM2_ILLEGAL_OPCODE_CONTEXT",
    );
}

#[test]
fn verifier_try_catch_locals_lub_uninit_propagation_and_empty_try_half_open_range() {
    let setup = |code: Vec<u8>, excs: Vec<ExceptionInfo>| {
        single_method_abc(
            Vec::new(),
            MethodFlags::empty(),
            code,
            excs,
            (4, 3, 1, 2),
            |pool| {
                let mn_fn = pool
                    .intern_qname(NamespaceKind::PackageNamespace, "", "mayThrow")
                    .unwrap();
                assert_eq!(mn_fn, 1);
            },
        )
    };

    // Inside try [0..7):
    // 0: pushTrue
    // 1: iffalse -> 4 (non-throwing! r1 is still Uninit here, must NOT pollute catch before throwing op!)
    // 2: pushbyte 10; 3: setlocal_1
    // 4: jump -> 6
    // 4..: else branch: pushbyte 20; setlocal_1
    // 6: getlocal_0; 7: callpropvoid mayThrow, 0 (FIRST throwing point -> r1 is Int, r2 is Uninit!)
    // 8: pushbyte 99; 9: setlocal_2
    // 10: getlocal_0; 11: callpropvoid mayThrow, 0 (SECOND throwing point -> r1 is Int, r2 is Int!)
    // 12 (try to): pushbyte 0; 13: returnvalue
    // 14 (catch target): pop; getlocal <read_reg>; returnvalue
    let build_case = |read_reg_in_catch: u32| {
        let read_op = if read_reg_in_catch == 1 {
            Avm2Op::GetLocal1
        } else {
            Avm2Op::GetLocal2
        };
        let reloc = RelocCode {
            instrs: vec![
                RelocInstr::Op(Avm2Op::PushTrue),                   // 0 (try from)
                RelocInstr::Branch {                                // 1: iffalse -> 5
                    opcode: 0x12,
                    target: RelocTarget::Label(RelocLabel(5)),
                },
                RelocInstr::Op(Avm2Op::PushByte(10)),               // 2
                RelocInstr::Op(Avm2Op::SetLocal1),                  // 3
                RelocInstr::Branch {                                // 4: jump -> 7
                    opcode: 0x10,
                    target: RelocTarget::Label(RelocLabel(7)),
                },
                RelocInstr::Op(Avm2Op::PushByte(20)),               // 5
                RelocInstr::Op(Avm2Op::SetLocal1),                  // 6
                RelocInstr::Op(Avm2Op::GetLocal0),                  // 7
                RelocInstr::Op(Avm2Op::CallPropVoid {               // 8: THROW POINT #1 (r1=Int, r2=Uninit)
                    multiname: 1,
                    arg_count: 0,
                }),
                RelocInstr::Op(Avm2Op::PushByte(99)),               // 9
                RelocInstr::Op(Avm2Op::SetLocal2),                  // 10
                RelocInstr::Op(Avm2Op::GetLocal0),                  // 11
                RelocInstr::Op(Avm2Op::CallPropVoid {               // 12: THROW POINT #2 (r1=Int, r2=Int)
                    multiname: 1,
                    arg_count: 0,
                }),
                RelocInstr::Op(Avm2Op::PushByte(0)),                // 13 (try to)
                RelocInstr::Op(Avm2Op::ReturnValue),                // 14
                RelocInstr::Op(Avm2Op::Pop),                        // 15 (catch target)
                RelocInstr::Op(read_op),                            // 16
                RelocInstr::Op(Avm2Op::ReturnValue),                // 17
            ],
            exceptions: vec![afdec_avm2::RelocException {
                from: RelocTarget::Label(RelocLabel(0)),
                to: RelocTarget::Label(RelocLabel(13)),
                target: RelocTarget::Label(RelocLabel(15)),
                exc_type: 0,
                var_name: 0,
            }],
        };
        let (code, excs) = reloc.encode().unwrap();
        setup(code, excs)
    };

    // Reading r1 in catch MUST PASS (initialized on all paths prior to first throwing instruction!)
    let rep_r1 = verify_abc(&build_case(1), None, "main");
    assert!(
        rep_r1.ok,
        "r1 initialized before first throwing op must be readable in catch: {:#?}",
        rep_r1.diagnostics
    );

    // Reading r2 in catch MUST FAIL with AVM2_UNINIT_LOCAL (`LUB(Uninit, Int) == Uninit`!)
    let rep_r2 = verify_abc(&build_case(2), None, "main");
    assert!(!rep_r2.ok);
    assert!(
        rep_r2
            .diagnostics
            .iter()
            .any(|d| d.code == "AVM2_UNINIT_LOCAL"),
        "expected AVM2_UNINIT_LOCAL for r2 initialized after first throw point: {:#?}",
        rep_r2.diagnostics
    );

    // Empty half-open try range `from == to` at label 2 MUST NOT cover throwing op at label 2!
    // (If it erroneously covered label 2, catch at label 5 with `getlocal_2` uninit would fire AVM2_UNINIT_LOCAL.)
    let empty_try_reloc = RelocCode {
        instrs: vec![
            RelocInstr::Op(Avm2Op::GetLocal0),                  // 0
            RelocInstr::Op(Avm2Op::PushScope),                  // 1
            RelocInstr::Op(Avm2Op::GetLocal0),                  // 2 (from = 2, to = 2: empty [2, 2)!)
            RelocInstr::Op(Avm2Op::CallPropVoid {               // 3: outside empty try!
                multiname: 1,
                arg_count: 0,
            }),
            RelocInstr::Op(Avm2Op::ReturnVoid),                 // 4
            RelocInstr::Op(Avm2Op::GetLocal2),                  // 5: unreachable catch reading uninit r2
            RelocInstr::Op(Avm2Op::ReturnValue),                // 6
        ],
        exceptions: vec![afdec_avm2::RelocException {
            from: RelocTarget::Label(RelocLabel(2)),
            to: RelocTarget::Label(RelocLabel(2)),
            target: RelocTarget::Label(RelocLabel(5)),
            exc_type: 0,
            var_name: 0,
        }],
    };
    let (et_code, et_excs) = empty_try_reloc.encode().unwrap();
    let rep_empty_try = verify_abc(&setup(et_code, et_excs), None, "main");
    assert!(
        rep_empty_try.ok,
        "empty half-open try [from, from) must cover 0 instructions: {:#?}",
        rep_empty_try.diagnostics
    );
}

#[test]
fn compact_pools_remaps_every_hidden_structural_and_exception_reference_and_nested_typename() {
    let mut snap = AbcFileSnapshot::new_empty(AbcId(0), TagSlotId(0), "compact_full_schema");
    let pool = snap.cpool_mut();

    // Pad all scalar & string pools past 130 so every live index shifts across 2-byte -> 1-byte u30!
    for i in 1..=135 {
        pool.intern_int(-10_000 - i).unwrap();
        pool.intern_uint(100_000 + i as u32).unwrap();
        pool.intern_double(1000.5 + f64::from(i)).unwrap();
        pool.intern_string(format!("dead_pad_str_{i}")).unwrap();
    }

    let i_opt = pool.intern_int(-777).unwrap();
    let i_slot = pool.intern_int(4242).unwrap();
    let u_opt = pool.intern_uint(8888).unwrap();
    let u_slot = pool.intern_uint(9999).unwrap();
    let d_opt = pool.intern_double(3.25).unwrap();
    let d_slot = pool.intern_double(-6.5).unwrap();

    let s_empty = pool.intern_string("").unwrap();
    let s_opt = pool.intern_string("opt_default").unwrap();
    let s_slot = pool.intern_string("slot_default").unwrap();
    let s_mname = pool.intern_string("compute").unwrap();
    let s_p0 = pool.intern_string("argA").unwrap();
    let s_p1 = pool.intern_string("argB").unwrap();
    let s_md = pool.intern_string("Inspectable").unwrap();
    let s_md_k = pool.intern_string("category").unwrap();
    let s_md_v0 = pool.intern_string("positional_val").unwrap();
    let s_md_v1 = pool.intern_string("combat").unwrap();
    let s_pkg = pool.intern_string("com.game").unwrap();
    let s_prot = pool.intern_string("com.game:Hero").unwrap();
    let s_hero = pool.intern_string("Hero").unwrap();
    let s_actor = pool.intern_string("Actor").unwrap();
    let s_ifight = pool.intern_string("IFighter").unwrap();
    let s_vec_pkg = pool.intern_string("__AS3__.vec").unwrap();
    let s_vec = pool.intern_string("Vector").unwrap();
    let s_int = pool.intern_string("int").unwrap();
    let s_err = pool.intern_string("Error").unwrap();
    let s_err_var = pool.intern_string("errObj").unwrap();
    let s_f_inst = pool.intern_string("instField").unwrap();
    let s_f_cls = pool.intern_string("clsConst").unwrap();
    let s_f_scr = pool.intern_string("scrSlot").unwrap();
    let s_f_act = pool.intern_string("actSlot").unwrap();

    for i in 0..130 {
        let ds = pool.intern_string(format!("dead_ns_{i}")).unwrap();
        pool.intern_namespace(NamespaceInfo {
            kind: NamespaceKind::Namespace,
            name: ds,
        })
        .unwrap();
    }

    let ns_pub = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_empty,
        })
        .unwrap();
    let ns_game = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_pkg,
        })
        .unwrap();
    let ns_prot = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::ProtectedNamespace,
            name: s_prot,
        })
        .unwrap();
    let ns_custom_opt = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::ExplicitNamespace,
            name: s_pkg,
        })
        .unwrap();
    let ns_vec = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::PackageNamespace,
            name: s_vec_pkg,
        })
        .unwrap();
    let ns_iface = pool
        .intern_namespace(NamespaceInfo {
            kind: NamespaceKind::Namespace,
            name: s_ifight,
        })
        .unwrap();

    let nss_iface = pool.intern_ns_set(NsSet::new(vec![ns_game, ns_iface])).unwrap();

    // Pad multinames > 130
    for i in 0..130 {
        let ds = pool.intern_string(format!("dead_mn_{i}")).unwrap();
        pool.intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: ds,
        })
        .unwrap();
    }

    let mn_vec_q = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_vec,
            name: s_vec,
        })
        .unwrap();
    let mn_int_q = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_int,
        })
        .unwrap();
    let mn_vec_int = pool
        .intern_multiname(MultinameInfo::TypeName {
            qname: mn_vec_q,
            params: smallvec![mn_int_q],
        })
        .unwrap();
    let mn_vec_vec_int = pool
        .intern_multiname(MultinameInfo::TypeName {
            qname: mn_vec_q,
            params: smallvec![mn_vec_int],
        })
        .unwrap();

    let mn_hero = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_game,
            name: s_hero,
        })
        .unwrap();
    let mn_actor = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_game,
            name: s_actor,
        })
        .unwrap();
    let mn_ifight = pool
        .intern_multiname(MultinameInfo::Multiname {
            name: s_ifight,
            ns_set: nss_iface,
        })
        .unwrap();
    let mn_err = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_err,
        })
        .unwrap();
    let mn_err_var = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_err_var,
        })
        .unwrap();
    let mn_f_inst = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_f_inst,
        })
        .unwrap();
    let mn_f_cls = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_f_cls,
        })
        .unwrap();
    let mn_f_scr = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_f_scr,
        })
        .unwrap();
    let mn_f_act = pool
        .intern_multiname(MultinameInfo::QName {
            ns: ns_pub,
            name: s_f_act,
        })
        .unwrap();

    // MetadataInfo (with key == 0 positional item + named key/value item)
    snap.metadata.push(Arc::new(MetadataInfo {
        name: s_md,
        items: vec![
            MetadataItem {
                key: 0,
                value: s_md_v0,
            },
            MetadataItem {
                key: s_md_k,
                value: s_md_v1,
            },
        ],
    }));

    // Method 0: sinit, Method 1: cinit, Method 2: iinit, Method 3: full-featured method with options + param_names + activation + try/catch + backward lookupswitch
    for _ in 0..3 {
        snap.methods.push(Arc::new(MethodInfo {
            param_types: Vec::new(),
            return_type: 0,
            name: 0,
            flags: MethodFlags::empty(),
            options: None,
            param_names: None,
        }));
    }
    snap.methods.push(Arc::new(MethodInfo {
        param_types: vec![
            mn_int_q,
            mn_int_q,
            mn_int_q,
            mn_int_q,
            mn_int_q,
            mn_int_q,
            mn_vec_int,
        ],
        return_type: mn_vec_vec_int,
        name: s_mname,
        flags: MethodFlags(
            MethodFlags::NEED_ACTIVATION | MethodFlags::HAS_OPTIONAL | MethodFlags::HAS_PARAM_NAMES,
        ),
        options: Some(vec![
            OptionDetail {
                val: i_opt,
                kind: ConstantKind::Int,
            },
            OptionDetail {
                val: u_opt,
                kind: ConstantKind::Uint,
            },
            OptionDetail {
                val: d_opt,
                kind: ConstantKind::Double,
            },
            OptionDetail {
                val: s_opt,
                kind: ConstantKind::Utf8,
            },
            OptionDetail {
                val: ns_custom_opt,
                kind: ConstantKind::ExplicitNamespace,
            },
            OptionDetail::true_val(),
            OptionDetail::null_val(),
        ]),
        param_names: Some(vec![s_p0, s_p1, s_p0, s_p1, s_p0, s_p1, s_p0]),
    }));

    snap.instances.push(Arc::new(InstanceInfo {
        name: mn_hero,
        super_name: mn_actor,
        flags: InstanceFlags(InstanceFlags::CLASS_SEALED | InstanceFlags::CLASS_PROTECTED_NS),
        protected_ns: Some(ns_prot),
        interfaces: vec![mn_ifight],
        iinit: 2,
        traits: vec![
            TraitInfo {
                name: mn_f_inst,
                attr: TraitAttr(TraitAttr::METADATA),
                data: TraitData::Slot {
                    slot_id: 1,
                    type_name: mn_int_q,
                    vindex: i_slot,
                    vkind: Some(ConstantKind::Int),
                },
                metadata: Some(vec![0]),
            },
            TraitInfo {
                name: mn_f_act,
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
        traits: vec![TraitInfo {
            name: mn_f_cls,
            attr: TraitAttr::empty(),
            data: TraitData::Const {
                slot_id: 1,
                type_name: mn_int_q,
                vindex: u_slot,
                vkind: Some(ConstantKind::Uint),
            },
            metadata: None,
        }],
    }));
    snap.scripts.push(Arc::new(ScriptInfo {
        init: 0,
        traits: vec![
            TraitInfo {
                name: mn_hero,
                attr: TraitAttr::empty(),
                data: TraitData::Class {
                    slot_id: 1,
                    class_idx: 0,
                },
                metadata: None,
            },
            TraitInfo {
                name: mn_f_scr,
                attr: TraitAttr::empty(),
                data: TraitData::Slot {
                    slot_id: 2,
                    type_name: 0,
                    vindex: d_slot,
                    vkind: Some(ConstantKind::Double),
                },
                metadata: None,
            },
        ],
    }));

    let trivial_ret = encode_ops(&[Avm2Op::ReturnVoid]).unwrap();
    let iinit_bytes =
        encode_ops(&[Avm2Op::GetLocal0, Avm2Op::ConstructSuper(0), Avm2Op::ReturnVoid]).unwrap();
    for (midx, code) in [(0u32, trivial_ret.clone()), (1, trivial_ret), (2, iinit_bytes)] {
        snap.bodies.push(Arc::new(MethodBodySlot {
            method_idx: midx,
            max_stack: 2,
            local_count: 1,
            init_scope_depth: 1,
            max_scope_depth: 2,
            code: MethodCodeStorage::Compiled(Arc::from(code)),
            exceptions: Vec::new(),
            traits: Vec::new(),
            dirty: true,
        }));
    }

    // Method 3 body: activation + backward-looping lookupswitch inside try/catch referencing >128 pool indices
    let reloc3 = RelocCode {
        instrs: vec![
            RelocInstr::Op(Avm2Op::GetLocal0),                  // 0
            RelocInstr::Op(Avm2Op::PushScope),                  // 1
            RelocInstr::Op(Avm2Op::NewActivation),              // 2
            RelocInstr::Op(Avm2Op::Pop),                        // 3
            RelocInstr::Op(Avm2Op::Label),                      // 4: backward loop head (try from)
            RelocInstr::Op(Avm2Op::PushString(s_slot)),         // 5: 3-byte -> 2-byte shrink!
            RelocInstr::Op(Avm2Op::Pop),                        // 6
            RelocInstr::Op(Avm2Op::GetLocal1),                  // 7
            RelocInstr::LookupSwitch {                          // 8: backward case -> 4!
                default_target: RelocTarget::Label(RelocLabel(9)),
                case_targets: vec![
                    RelocTarget::Label(RelocLabel(9)),
                    RelocTarget::Label(RelocLabel(4)),
                ],
            },
            RelocInstr::Op(Avm2Op::PushNull),                   // 9
            RelocInstr::Op(Avm2Op::Coerce(mn_vec_vec_int)),     // 10: 3-byte -> 2-byte shrink!
            RelocInstr::Op(Avm2Op::ReturnValue),                // 11
            RelocInstr::Op(Avm2Op::GetLocal0),                  // 12 (try to & catch target)
            RelocInstr::Op(Avm2Op::PushScope),                  // 13
            RelocInstr::Op(Avm2Op::Pop),                        // 14: pop caught Error
            RelocInstr::Op(Avm2Op::PopScope),                   // 15
            RelocInstr::Op(Avm2Op::PushNull),                   // 16
            RelocInstr::Op(Avm2Op::ReturnValue),                // 17
        ],
        exceptions: vec![afdec_avm2::RelocException {
            from: RelocTarget::Label(RelocLabel(4)),
            to: RelocTarget::Label(RelocLabel(12)),
            target: RelocTarget::Label(RelocLabel(12)),
            exc_type: mn_err,
            var_name: mn_err_var,
        }],
    };
    let (code3, excs3) = reloc3.encode().unwrap();
    snap.bodies.push(Arc::new(MethodBodySlot {
        method_idx: 3,
        max_stack: 3,
        local_count: 8,
        init_scope_depth: 1,
        max_scope_depth: 3,
        code: MethodCodeStorage::Compiled(Arc::from(code3)),
        exceptions: excs3,
        traits: vec![TraitInfo {
            name: mn_f_act,
            attr: TraitAttr::empty(),
            data: TraitData::Slot {
                slot_id: 1,
                type_name: mn_vec_int,
                vindex: ns_prot,
                vkind: Some(ConstantKind::ProtectedNamespace),
            },
            metadata: None,
        }],
        dirty: true,
    }));

    assert!(verify_abc(&snap, None, "before_compact").ok);

    let (compacted_bytes, stats) =
        emit_abc(&snap, &AbcEmitOptions { compact_pools: true }).expect("emit compacted");
    assert!(stats.pools_compacted);

    let reparsed = parse_abc_standalone(AbcId(0), &compacted_bytes).expect("reparse compacted");
    let verify_rep = verify_abc(&reparsed, None, "after_compact");
    assert!(
        verify_rep.ok,
        "compacted full-schema ABC must verify cleanly: {:#?}",
        verify_rep.diagnostics
    );

    // Dead padding purged across all pools!
    assert_eq!(reparsed.cpool.int_len(), 2);
    assert_eq!(reparsed.cpool.uint_len(), 2);
    assert_eq!(reparsed.cpool.double_len(), 2);
    assert!(reparsed.cpool.string_len() < 30);
    assert_eq!(reparsed.cpool.namespace_len(), 6);
    assert_eq!(reparsed.cpool.ns_set_len(), 1);

    // 1. MethodInfo remapped fields: return_type (`Vector.<Vector.<int>>`), options, param_names
    let m3 = &reparsed.methods[3];
    assert_eq!(
        afdec_avm2::verify::resolve_type_multiname(&reparsed, m3.return_type),
        VerifierType::Vector(Box::new(VerifierType::Vector(Box::new(VerifierType::Int))))
    );
    assert_eq!(
        reparsed.cpool.get_string(m3.name).unwrap().unwrap().as_str(),
        "compute"
    );
    let opts = m3.options.as_ref().unwrap();
    assert_eq!(reparsed.cpool.get_int(opts[0].val).unwrap(), -777);
    assert_eq!(reparsed.cpool.get_uint(opts[1].val).unwrap(), 8888);
    assert_eq!(reparsed.cpool.get_double(opts[2].val).unwrap(), 3.25);
    assert_eq!(
        reparsed.cpool.get_string(opts[3].val).unwrap().unwrap().as_str(),
        "opt_default"
    );
    assert_eq!(
        reparsed
            .cpool
            .get_namespace(opts[4].val)
            .unwrap()
            .unwrap()
            .kind,
        NamespaceKind::ExplicitNamespace
    );
    assert_eq!(opts[5], OptionDetail::true_val());
    assert_eq!(opts[6], OptionDetail::null_val());
    let pnames = m3.param_names.as_ref().unwrap();
    assert_eq!(
        reparsed.cpool.get_string(pnames[0]).unwrap().unwrap().as_str(),
        "argA"
    );
    assert_eq!(
        reparsed.cpool.get_string(pnames[1]).unwrap().unwrap().as_str(),
        "argB"
    );

    // 2. MetadataInfo remapped fields
    let md0 = &reparsed.metadata[0];
    assert_eq!(
        reparsed.cpool.get_string(md0.name).unwrap().unwrap().as_str(),
        "Inspectable"
    );
    assert_eq!(md0.items[0].key, 0);
    assert_eq!(
        reparsed.cpool.get_string(md0.items[0].value).unwrap().unwrap().as_str(),
        "positional_val"
    );
    assert_eq!(
        reparsed.cpool.get_string(md0.items[1].key).unwrap().unwrap().as_str(),
        "category"
    );
    assert_eq!(
        reparsed.cpool.get_string(md0.items[1].value).unwrap().unwrap().as_str(),
        "combat"
    );

    // 3. InstanceInfo (name, super_name, protected_ns, interfaces) & TraitSlot/Const vindex/vkind
    let inst0 = &reparsed.instances[0];
    assert_eq!(
        afdec_avm2::verify::resolve_multiname_to_class_id(&reparsed, inst0.name).unwrap(),
        ResolvedClassId::new("com.game", "Hero")
    );
    assert_eq!(
        afdec_avm2::verify::resolve_multiname_to_class_id(&reparsed, inst0.super_name).unwrap(),
        ResolvedClassId::new("com.game", "Actor")
    );
    let pns = reparsed
        .cpool
        .get_namespace(inst0.protected_ns.unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(pns.kind, NamespaceKind::ProtectedNamespace);
    assert_eq!(
        reparsed.cpool.get_string(pns.name).unwrap().unwrap().as_str(),
        "com.game:Hero"
    );
    assert_eq!(inst0.interfaces.len(), 1);
    assert_eq!(
        afdec_avm2::verify::resolve_multiname_to_class_id(&reparsed, inst0.interfaces[0])
            .unwrap()
            .name
            .as_ref(),
        "IFighter"
    );

    if let TraitData::Slot { vindex, vkind, .. } = inst0.traits[0].data {
        assert_eq!(vkind, Some(ConstantKind::Int));
        assert_eq!(reparsed.cpool.get_int(vindex).unwrap(), 4242);
    } else {
        panic!("expected instance TraitData::Slot");
    }
    if let TraitData::Const { vindex, vkind, .. } = reparsed.classes[0].traits[0].data {
        assert_eq!(vkind, Some(ConstantKind::Uint));
        assert_eq!(reparsed.cpool.get_uint(vindex).unwrap(), 9999);
    } else {
        panic!("expected class TraitData::Const");
    }
    if let TraitData::Slot { vindex, vkind, .. } = reparsed.scripts[0].traits[1].data {
        assert_eq!(vkind, Some(ConstantKind::Double));
        assert_eq!(reparsed.cpool.get_double(vindex).unwrap(), -6.5);
    } else {
        panic!("expected script TraitData::Slot");
    }

    // 4. MethodBodySlot activation traits + ExceptionInfo exc_type & var_name + negative LookupSwitch
    let b3 = &reparsed.bodies[3];
    if let TraitData::Slot {
        type_name,
        vindex,
        vkind,
        ..
    } = b3.traits[0].data
    {
        assert_eq!(
            afdec_avm2::verify::resolve_type_multiname(&reparsed, type_name),
            VerifierType::Vector(Box::new(VerifierType::Int))
        );
        assert_eq!(vkind, Some(ConstantKind::ProtectedNamespace));
        assert_eq!(vindex, inst0.protected_ns.unwrap());
    } else {
        panic!("expected activation TraitData::Slot");
    }
    assert_eq!(
        afdec_avm2::verify::resolve_type_multiname(&reparsed, b3.exceptions[0].exc_type),
        VerifierType::Instance(ResolvedClassId::new("", "Error"))
    );
    assert_eq!(
        afdec_avm2::verify::resolve_multiname_to_class_id(&reparsed, b3.exceptions[0].var_name)
            .unwrap()
            .name
            .as_ref(),
        "errObj"
    );
    let b3_decoded = decode_instructions(b3.code_bytes(&reparsed.backing_bytes)).unwrap();
    let (_, sw_cases) = b3_decoded[8].lookup_switch_targets().unwrap();
    assert_eq!(sw_cases[1], i64::from(b3_decoded[4].offset));
}
