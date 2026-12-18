//! Adversarial, boundary, dialect, and static-verifier test suite for `crates/afdec-avm1`.

use afdec_avm1::{
    avm1_patch_constant, compile_and_write_entry, compile_as2_source, decode_actions_linear,
    decompile_actions, decompile_cluster_entry, encode_actions, extract_clusters_from_swf,
    parse_as2_program, relocate_multi_slot_cluster, verify_actions, verify_cluster,
    verify_swf_avm1, Action, Avm1ConstantSelector, Avm1ConstantValue, Avm1String,
    ClusterSlotSegment, ClusterSymItem, CompileOptions, DefineFunction2Header, Function2Flags,
    Function2Param, GetUrl2Flags, ImplicitVar, PushValue, ScalarConst, SwfVersionRules,
    TryCatchTarget, TryHeader, MAX_CPOOL_PAYLOAD_BYTES,
};
use afdec_core::{AfdecUri, As2Target, Rect, Rgb, TagSlotId, Twips};
use afdec_swf::{
    emit_swf, parse_swf, verify_container, Compression, EmitOptions, HeaderEncoding, PayloadSlice,
    RawSwfBuffer, SwfContainer, SwfHeader, TagSlot, TypedTag,
};
use std::sync::Arc;

fn build_swf_from_tags(version: u8, tags: Vec<TagSlot>) -> Vec<u8> {
    let container = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version,
            frame_size: Rect {
                x_min: Twips(0),
                x_max: Twips(11000),
                y_min: Twips(0),
                y_max: Twips(8000),
            },
            raw_frame_size_span: None,
            frame_rate_fixed8: 0x1800,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags,
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: afdec_swf::CharacterIdAllocator::new(),
    };
    emit_swf(&container, &EmitOptions::default())
        .expect("emit synthetic SWF")
        .0
}

#[test]
fn full_action_codec_and_swf_version_semantics() {
    // 1. Verify AVM1 Push Type 6 Double middle-endian wire order (`0.5` == `00 00 e0 3f 00 00 00 00`)
    let push_double = Action::Push(vec![PushValue::from_f64(0.5)]);
    let mut enc = Vec::new();
    afdec_avm1::encode_action(&push_double, &mut enc).expect("encode double");
    assert_eq!(
        enc,
        vec![0x96, 0x09, 0x00, 0x06, 0x00, 0x00, 0xe0, 0x3f, 0x00, 0x00, 0x00, 0x00]
    );
    let dec = decode_actions_linear(&enc).expect("decode double");
    assert_eq!(dec[0].action, push_double);

    // 2. Verify ActionCall (0x9E >= 0x80) encodes to exact 3 bytes `[0x9E, 0x00, 0x00]`
    let mut call_bytes = Vec::new();
    afdec_avm1::encode_action(&Action::Call, &mut call_bytes).expect("encode Call");
    assert_eq!(call_bytes, vec![0x9E, 0x00, 0x00]);
    let dec_call = decode_actions_linear(&call_bytes).expect("decode Call");
    assert_eq!(dec_call[0].action, Action::Call);
    assert_eq!(dec_call[0].byte_len, 3);

    // 3. Round-trip all ~90 AVM1 actions including Push 0..=9, DefineFunction2 (9 flags), Try (var & reg)
    let fn2_flags = Function2Flags {
        preload_this: true,
        suppress_this: false,
        preload_arguments: true,
        suppress_arguments: false,
        preload_super: false,
        suppress_super: true,
        preload_root: true,
        preload_parent: true,
        preload_global: true,
        reserved_hi: 0,
    };
    let bindings = fn2_flags.preload_bindings();
    assert_eq!(
        bindings.as_slice(),
        &[
            (1, ImplicitVar::This),
            (2, ImplicitVar::Arguments),
            (3, ImplicitVar::Root),
            (4, ImplicitVar::Parent),
            (5, ImplicitVar::Global),
        ]
    );

    let all_actions = vec![
        Action::ConstantPool(vec![Avm1String::from_utf8("hp"), Avm1String::from_utf8("mp")]),
        Action::Push(vec![
            PushValue::String(Avm1String::from_raw_bytes(&[0xB9, 0xFA, 0x01])),
            PushValue::from_f32(1.25),
            PushValue::Null,
            PushValue::Undefined,
            PushValue::Register(7),
            PushValue::Boolean(true),
            PushValue::Boolean(false),
            PushValue::from_f64(-0.35),
            PushValue::Int(-123456),
            PushValue::Constant8(0),
            PushValue::Constant16(1),
        ]),
        Action::NextFrame,
        Action::PrevFrame,
        Action::Play,
        Action::Stop,
        Action::ToggleQuality,
        Action::StopSounds,
        Action::GotoFrame(4),
        Action::GetUrl {
            url: Avm1String::from_utf8("https://example.com"),
            target: Avm1String::from_utf8("_blank"),
        },
        Action::WaitForFrame {
            frame: 10,
            skip_count: 1,
        },
        Action::SetTarget(Avm1String::from_utf8("hero")),
        Action::GotoLabel(Avm1String::from_utf8("boss")),
        Action::Add,
        Action::Subtract,
        Action::Multiply,
        Action::Divide,
        Action::Equals,
        Action::Less,
        Action::And,
        Action::Or,
        Action::Not,
        Action::StringEquals,
        Action::StringLength,
        Action::StringExtract,
        Action::Pop,
        Action::ToInteger,
        Action::GetVariable,
        Action::SetVariable,
        Action::SetTarget2,
        Action::StringAdd,
        Action::GetProperty,
        Action::SetProperty,
        Action::CloneSprite,
        Action::RemoveSprite,
        Action::Trace,
        Action::StartDrag,
        Action::EndDrag,
        Action::StringLess,
        Action::RandomNumber,
        Action::MbStringLength,
        Action::CharToAscii,
        Action::AsciiToChar,
        Action::GetTime,
        Action::MbStringExtract,
        Action::MbCharToAscii,
        Action::MbAsciiToChar,
        Action::WaitForFrame2 { skip_count: 2 },
        Action::Jump(0),
        Action::GetUrl2(GetUrl2Flags::from_parts(2, true, false)),
        Action::If(0),
        Action::Call,
        Action::GotoFrame2 {
            flags: 3,
            scene_bias: Some(5),
        },
        Action::Delete,
        Action::Delete2,
        Action::DefineLocal,
        Action::CallFunction,
        Action::Return,
        Action::Modulo,
        Action::NewObject,
        Action::DefineLocal2,
        Action::InitArray,
        Action::InitObject,
        Action::TypeOf,
        Action::TargetPath,
        Action::Enumerate,
        Action::Add2,
        Action::Less2,
        Action::Equals2,
        Action::ToNumber,
        Action::ToString,
        Action::PushDuplicate,
        Action::StackSwap,
        Action::GetMember,
        Action::SetMember,
        Action::Increment,
        Action::Decrement,
        Action::CallMethod,
        Action::NewMethod,
        Action::BitAnd,
        Action::BitOr,
        Action::BitXor,
        Action::BitLShift,
        Action::BitRShift,
        Action::BitURShift,
        Action::StoreRegister(12),
        Action::StrictMode(1),
        Action::With { size: 0 },
        Action::DefineFunction {
            name: Avm1String::from_utf8("f1"),
            params: vec![Avm1String::from_utf8("a")],
            code_size: 0,
        },
        Action::InstanceOf,
        Action::Enumerate2,
        Action::StrictEquals,
        Action::Greater,
        Action::StringGreater,
        Action::Throw,
        Action::CastOp,
        Action::ImplementsOp,
        Action::FsCommand2,
        Action::Extends,
        Action::DefineFunction2(DefineFunction2Header {
            name: Avm1String::from_utf8("f2"),
            register_count: 16,
            flags: fn2_flags,
            params: vec![Function2Param {
                register: 6,
                name: Avm1String::from_utf8("dmg"),
            }],
            code_size: 0,
        }),
        Action::Try(TryHeader {
            reserved_flags: 0,
            has_catch: true,
            has_finally: true,
            try_size: 0,
            catch_size: 0,
            finally_size: 0,
            catch_target: TryCatchTarget::Register(8),
        }),
        Action::Try(TryHeader {
            reserved_flags: 0,
            has_catch: true,
            has_finally: false,
            try_size: 0,
            catch_size: 0,
            finally_size: 0,
            catch_target: TryCatchTarget::Variable(Avm1String::from_utf8("err")),
        }),
        Action::Unknown {
            opcode: 0xAA,
            payload: Arc::from([0xDE, 0xAD]),
        },
        Action::End,
    ];

    let encoded = encode_actions(&all_actions).expect("encode all actions");
    let decoded = decode_actions_linear(&encoded).expect("decode all actions");
    let roundtripped: Vec<Action> = decoded.into_iter().map(|d| d.action).collect();
    assert_eq!(roundtripped, all_actions);

    // 4. Verify SWF <= 6 vs SWF >= 7 version semantics
    let v6 = SwfVersionRules::new(6);
    let v7 = SwfVersionRules::new(7);
    assert!(v6.ident_eq(&Avm1String::from_utf8("HeroHP"), &Avm1String::from_utf8("herohp")));
    assert!(!v7.ident_eq(&Avm1String::from_utf8("HeroHP"), &Avm1String::from_utf8("herohp")));
    // String -> bool: "abc" is false in SWF 6 (NaN), true in SWF 7+ (non-empty); "1" is true in both
    assert!(!v6.string_to_bool(&Avm1String::from_utf8("abc")));
    assert!(v7.string_to_bool(&Avm1String::from_utf8("abc")));
    assert!(v6.string_to_bool(&Avm1String::from_utf8("1")));
    assert!(!v6.string_to_bool(&Avm1String::from_utf8("0")));
    assert!(v7.string_to_bool(&Avm1String::from_utf8("0")));
    // undefined + 10: 10.0 in SWF 6, NaN in SWF 7+
    assert_eq!(
        v6.eval_add2(&ScalarConst::Undefined, &ScalarConst::Number(10.0)),
        ScalarConst::Number(10.0)
    );
    match v7.eval_add2(&ScalarConst::Undefined, &ScalarConst::Number(10.0)) {
        ScalarConst::Number(n) => assert!(n.is_nan()),
        other => panic!("expected NaN in SWF 7, got {other:?}"),
    }
    // "hp:" + undefined: "hp:" in SWF 6, "hp:undefined" in SWF 7+
    assert_eq!(
        v6.eval_add2(
            &ScalarConst::String(Avm1String::from_utf8("hp:")),
            &ScalarConst::Undefined
        ),
        ScalarConst::String(Avm1String::from_utf8("hp:"))
    );
    assert_eq!(
        v7.eval_add2(
            &ScalarConst::String(Avm1String::from_utf8("hp:")),
            &ScalarConst::Undefined
        ),
        ScalarConst::String(Avm1String::from_utf8("hp:undefined"))
    );
}

#[test]
fn adversarial_doaction_tag253_cross_jump_junk_and_three_writeback_modes() {
    // Construct a protected SWF where:
    //   Slot 0: SetBackgroundColor (untouched)
    //   Slot 1: DoAction (protected):
    //       ConstantPool ["atk", "def", "dmg"]
    //       Push true
    //       If +12                   <-- constant-true opaque predicate!
    //       <12 bytes illegal junk>  <-- UnreachableJunkSpan (must NOT poison decoder!)
    //       Jump -> Tag 253 body+4   <-- jumps across DoAction tail + Tag 253 RecordHeader + `fc 00 00 00`!
    //     ret_here:
    //       SetVariable              <-- stores dmg = atk - def
    //       End
    //   Slot 2: Opaque Tag 253 (`fc 00 00 00` + core calc `Push "dmg", "atk"; GetVariable; Push "def"; GetVariable; Subtract; Jump ret_here`)
    //   Slot 3: Untouched sibling DoAction (`x = 999;`)
    //   Slot 4: ShowFrame
    //   Slot 5: End
    let cpool = Action::ConstantPool(vec![
        Avm1String::from_utf8("atk"),
        Avm1String::from_utf8("def"),
        Avm1String::from_utf8("dmg"),
    ]);
    let junk: [u8; 12] = [0x96, 0xFF, 0xFF, 0xFF, 0x8E, 0xFE, 0xFF, 0x00, 0x99, 0x12, 0x34, 0x56];

    // Assemble DoAction body:
    //   cpool | Push(true) | If(+12) | junk(12B) | Jump(to_tag253) | SetVariable(1B) | End(1B)
    // Notice after Jump(5B) there are 2 bytes in DoAction (`SetVariable`, `End`), followed by
    // Tag 253 ForcedLong header (6B) + Tag 253 `fc 00 00 00` prefix (4B) => delta = 2 + 6 + 4 = +12!
    let mut do_action_bytes = Vec::new();
    afdec_avm1::encode_action(&cpool, &mut do_action_bytes).unwrap();
    afdec_avm1::encode_action(&Action::Push(vec![PushValue::Boolean(true)]), &mut do_action_bytes)
        .unwrap();
    afdec_avm1::encode_action(&Action::If(12), &mut do_action_bytes).unwrap();
    do_action_bytes.extend_from_slice(&junk);
    afdec_avm1::encode_action(&Action::Jump(12), &mut do_action_bytes).unwrap();
    let ret_in_doaction = do_action_bytes.len();
    afdec_avm1::encode_action(&Action::SetVariable, &mut do_action_bytes).unwrap();
    afdec_avm1::encode_action(&Action::End, &mut do_action_bytes).unwrap();
    let do_tail_from_ret = do_action_bytes.len() - ret_in_doaction; // 2 bytes

    // Assemble Tag 253 body:
    let mut tag253_body = vec![0xFC, 0x00, 0x00, 0x00];
    let core_ops = vec![
        Action::Push(vec![PushValue::Constant8(2), PushValue::Constant8(0)]), // "dmg", "atk"
        Action::GetVariable,
        Action::Push(vec![PushValue::Constant8(1)]), // "def"
        Action::GetVariable,
        Action::Subtract,
    ];
    for a in &core_ops {
        afdec_avm1::encode_action(a, &mut tag253_body).unwrap();
    }
    // Jump back to `ret_in_doaction`:
    // Distance from end of this Jump in Tag 253 back to `ret_in_doaction` in DoAction:
    //   -(do_tail_from_ret + 6 (Tag 253 ForcedLong hdr) + tag253_body.len() + 5 (Jump))
    let back_dist = -((do_tail_from_ret + 6 + tag253_body.len() + 5) as i16);
    afdec_avm1::encode_action(&Action::Jump(back_dist), &mut tag253_body).unwrap();

    // Untouched sibling DoAction: `x = 999;`
    let sibling_bytes = compile_as2_source(
        "x = 999;",
        CompileOptions {
            swf_version: 8,
            ..Default::default()
        },
        &AfdecUri::as2(
            "test",
            As2Target::RootFrameAction {
                frame: 1,
                action_index: 1,
            },
        ),
    )
    .expect("compile sibling")
    .bytes;

    let raw_swf = build_swf_from_tags(
        8,
        vec![
            TagSlot::new_parsed(TagSlotId(0), TypedTag::SetBackgroundColor(Rgb::new(0, 0, 0))),
            TagSlot::new_parsed(
                TagSlotId(1),
                TypedTag::DoAction(PayloadSlice::from_owned(do_action_bytes)),
            ),
            TagSlot::new_opaque(TagSlotId(2), 253, tag253_body, HeaderEncoding::ForcedLong),
            TagSlot::new_parsed(
                TagSlotId(3),
                TypedTag::DoAction(PayloadSlice::from_owned(sibling_bytes)),
            ),
            TagSlot::new_parsed(TagSlotId(4), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(5), TypedTag::End),
        ],
    );

    // Parse back from wire bytes so TagOrigins point into RawSwfBuffer!
    let mut container = parse_swf(&raw_swf).expect("parse protected SWF");
    let orig_body_hash = container.raw.content_hash;

    let mut clusters = extract_clusters_from_swf(&mut container).expect("extract clusters");
    assert_eq!(clusters.len(), 2, "expected 1 cross-tag cluster + 1 sibling cluster");

    let prot_cluster = clusters
        .iter()
        .find(|c| c.is_cross_tag())
        .expect("must detect cross-tag [DoAction, Tag 253] cluster");
    assert_eq!(prot_cluster.member_slots.len(), 2);
    assert!(prot_cluster.protection.has_cross_tag_jumps);
    assert!(prot_cluster.protection.has_tag253);
    assert!(prot_cluster.protection.has_opaque_predicates);
    assert!(prot_cluster.protection.has_junk_spans);

    let cfg = prot_cluster.cfg.as_ref().expect("CFG built");
    assert!(
        cfg.junk_spans.iter().any(|j| j.span.len() == 12),
        "must isolate exact 12-byte UnreachableJunkSpan"
    );

    // Verify Layer 0 ClusterConstraint prevents splitting [DoAction, Tag 253]
    assert_eq!(container.cluster_constraints.len(), 1);
    assert!(verify_container(&container, "test").ok);
    assert!(verify_cluster(prot_cluster, "test", true).ok);

    // Decompile protected cross-tag cluster -> must recover clean `dmg = atk - def;`!
    let dec = decompile_cluster_entry(prot_cluster, &prot_cluster.entries[0]);
    assert_eq!(dec.raw_block_count, 0, "clean cross-tag logic must not need raw_actions");
    assert!(
        dec.source.contains("dmg = atk - def;"),
        "expected lifted `dmg = atk - def;`, got:\n{}",
        dec.source
    );
    parse_as2_program(&dec.source).expect("decompiled cross-tag source must parse cleanly");

    // === Writeback Mode 1: Zero-Edit -> 100% original bytes verbatim ===
    let (emitted_clean, stats_clean) = emit_swf(&container, &EmitOptions::default()).unwrap();
    assert_eq!(stats_clean.dirty_tags_reencoded, 0);
    let reparsed_clean = parse_swf(&emitted_clean).unwrap();
    assert_eq!(reparsed_clean.raw.content_hash, orig_body_hash);

    // === Writeback Mode 2: Local Relocation (`deobfuscate: false`) ===
    let mut local_container = container.clone();
    let mut local_clusters = clusters.clone();
    let untouched_hash_before = local_clusters[1].content_hash(&local_container);
    let p_cl = &mut local_clusters[0];
    let do_slot_id = p_cl.member_slots[0];
    let tag253_slot_id = p_cl.member_slots[1];

    // Modify Tag 253 core logic to `(atk * 2) - def` (larger bytecode!) and relocate cross-tag jumps!
    relocate_multi_slot_cluster(
        &mut local_container,
        p_cl,
        &[
            ClusterSlotSegment {
                slot_id: do_slot_id,
                prefix_bytes: Vec::new(),
                items: vec![
                    ClusterSymItem::Action(cpool.clone()),
                    ClusterSymItem::Jump(100), // cross-tag jump into Tag 253!
                    ClusterSymItem::Label(200),
                    ClusterSymItem::Action(Action::SetVariable),
                    ClusterSymItem::Action(Action::End),
                ],
            },
            ClusterSlotSegment {
                slot_id: tag253_slot_id,
                prefix_bytes: vec![0xFC, 0x00, 0x00, 0x00],
                items: vec![
                    ClusterSymItem::Label(100),
                    ClusterSymItem::Action(Action::Push(vec![
                        PushValue::Constant8(2),
                        PushValue::Constant8(0),
                    ])),
                    ClusterSymItem::Action(Action::GetVariable),
                    ClusterSymItem::Action(Action::Push(vec![PushValue::Int(2)])),
                    ClusterSymItem::Action(Action::Multiply),
                    ClusterSymItem::Action(Action::Push(vec![PushValue::Constant8(1)])),
                    ClusterSymItem::Action(Action::GetVariable),
                    ClusterSymItem::Action(Action::Subtract),
                    ClusterSymItem::Jump(200), // cross-tag jump back into DoAction!
                ],
            },
        ],
    )
    .expect("local multi-slot relocation must succeed");

    assert!(verify_container(&local_container, "test").ok);
    let (emitted_local, stats_local) = emit_swf(&local_container, &EmitOptions::default()).unwrap();
    assert_eq!(stats_local.dirty_tags_reencoded, 2); // ONLY DoAction + Tag 253!
    let mut reparsed_local = parse_swf(&emitted_local).unwrap();
    assert!(verify_swf_avm1(&reparsed_local, "test").ok);
    let reparsed_local_clusters = extract_clusters_from_swf(&mut reparsed_local).unwrap();
    assert!(reparsed_local_clusters[0].is_cross_tag());
    let dec_local = decompile_cluster_entry(
        &reparsed_local_clusters[0],
        &reparsed_local_clusters[0].entries[0],
    );
    assert!(
        dec_local.source.contains("dmg = atk * 2 - def;"),
        "expected relocated `dmg = atk * 2 - def;`, got:\n{}",
        dec_local.source
    );
    assert_eq!(
        reparsed_local_clusters[1].content_hash(&reparsed_local),
        untouched_hash_before,
        "untouched sibling cluster must have zero byte drift"
    );

    // === Writeback Mode 3: Deobfuscate Collapse (`deobfuscate: true`) ===
    let mut deob_container = container;
    let target = clusters[0].entries[0].target.clone();
    let untouched_hash_before_deob = clusters[1].content_hash(&deob_container);
    let compiled = compile_and_write_entry(
        &mut deob_container,
        &mut clusters[0],
        &target,
        "dmg = (atk * 3) - def;",
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: true,
        },
        "test",
    )
    .expect("deobfuscate compile & write");
    assert!(compiled.verify_report.ok);
    assert_eq!(clusters[0].member_slots.len(), 1, "must collapse to single clean DoAction");
    assert!(
        !deob_container.tags.iter().any(|t| t.code == 253),
        "parasitic Tag 253 must be purged on deobfuscate: true"
    );
    assert!(verify_container(&deob_container, "test").ok);
    assert!(verify_swf_avm1(&deob_container, "test").ok);

    let (emitted_deob, _) = emit_swf(&deob_container, &EmitOptions::default()).unwrap();
    let mut reparsed_deob = parse_swf(&emitted_deob).unwrap();
    assert!(verify_swf_avm1(&reparsed_deob, "test").ok);
    let reparsed_deob_clusters = extract_clusters_from_swf(&mut reparsed_deob).unwrap();
    assert_eq!(reparsed_deob_clusters.len(), 2);
    assert!(!reparsed_deob_clusters[0].is_cross_tag());
    let dec_deob = decompile_cluster_entry(
        &reparsed_deob_clusters[0],
        &reparsed_deob_clusters[0].entries[0],
    );
    assert!(
        dec_deob.source.contains("dmg = atk * 3 - def;"),
        "expected purified `dmg = atk * 3 - def;`, got:\n{}",
        dec_deob.source
    );
    assert_eq!(
        reparsed_deob_clusters[1].content_hash(&reparsed_deob),
        untouched_hash_before_deob,
        "untouched sibling cluster must remain byte-identical after deobfuscate collapse"
    );
}

#[test]
fn huge_45kb_single_function_cross_span_jump_synthesizes_trampoline_islands() {
    // Construct a single function > 42 KB (exceeding i16::MAX = 32767 while < u16::MAX = 65535)
    // containing BOTH a forward `if` jump over >42 KB AND a backward `while` loop jump over >42 KB!
    let mut src = String::from("function giant(flag) {\n    var acc = 0;\n    while (flag) {\n        if (flag) {\n");
    // Each `acc = acc + 123456;` compiles to ~18 bytes -> 2500 repetitions ~= 45 KB!
    for i in 0..2500 {
        src.push_str(&format!("            acc = acc + {};\n", 100000 + i));
    }
    src.push_str("        }\n        flag = false;\n    }\n    return acc;\n}\n");

    let uri = AfdecUri::as2(
        "huge",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );
    let compiled = compile_as2_source(
        &src,
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("compile >42 KB single function with trampoline islands");

    assert!(
        compiled.bytes.len() > 40_000,
        "expected >40 KB compiled bytecode, got {} bytes",
        compiled.bytes.len()
    );
    assert!(
        compiled.relaxed_ifs >= 1,
        "expected ActionIf relaxation across >32 KB span"
    );
    assert!(
        compiled.trampolines_inserted >= 2,
        "expected >= 2 Trampoline Islands (forward + backward), got {}",
        compiled.trampolines_inserted
    );
    assert!(compiled.verify_report.ok);

    // Independently verify every instruction, block boundary, and i16 branch offset!
    let report = verify_actions(&compiled.bytes, 8, uri);
    assert!(report.ok, "independent verify_actions failed: {:#?}", report.diagnostics);
}

#[test]
fn constant_pool_800_strings_75kb_three_tier_degradation_zero_overflow() {
    // 800 distinct strings totaling > 75 KB:
    // - 256 high-frequency short strings (referenced 3x each -> indices 0..=255 -> Constant8)
    // - 280 medium-frequency strings (~40B each, referenced 2x each -> indices 256.. -> Constant16)
    // - 264 low-frequency long strings (~280B each, referenced 1x each -> total >73 KB -> overflows 65530B cap -> inline Push!)
    let mut src = String::new();
    for i in 0..256 {
        let s = format!("hi_{i:03}");
        src.push_str(&format!("a = \"{s}\"; b = \"{s}\"; c = \"{s}\";\n"));
    }
    for i in 0..280 {
        let pad = "M".repeat(30);
        let s = format!("med_{i:03}_{pad}");
        src.push_str(&format!("a = \"{s}\"; b = \"{s}\";\n"));
    }
    for i in 0..264 {
        let pad = "L".repeat(270);
        let s = format!("long_{i:03}_{pad}");
        src.push_str(&format!("a = \"{s}\";\n"));
    }

    let uri = AfdecUri::as2(
        "cpool",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );
    let compiled = compile_as2_source(
        &src,
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("compile 800-string >75 KB script with 3-tier constant pool degradation");

    assert!(compiled.verify_report.ok);
    assert!(
        compiled.cpool_stats.pool_payload_bytes <= MAX_CPOOL_PAYLOAD_BYTES,
        "ConstantPool payload {} exceeded cap {}",
        compiled.cpool_stats.pool_payload_bytes,
        MAX_CPOOL_PAYLOAD_BYTES
    );
    assert!(
        compiled.cpool_stats.constant8_refs >= 256 * 3,
        "expected Constant8 refs for top 256 strings, got {}",
        compiled.cpool_stats.constant8_refs
    );
    assert!(
        compiled.cpool_stats.constant16_refs >= 280 * 2,
        "expected Constant16 refs for indices >= 256, got {}",
        compiled.cpool_stats.constant16_refs
    );
    assert!(
        compiled.cpool_stats.inline_string_refs > 0,
        "expected overflowing low-frequency long strings to degrade to inline Push"
    );

    // Decode linear actions and verify all 3 PushValue tiers physically exist on the wire!
    let decoded = decode_actions_linear(&compiled.bytes).expect("decode 800-string script");
    let mut saw_c8 = false;
    let mut saw_c16 = false;
    let mut saw_inline_str = false;
    let mut cpool_count = 0usize;
    for d in &decoded {
        match &d.action {
            Action::ConstantPool(pool) => {
                cpool_count += 1;
                let wire_payload: usize = 2 + pool.iter().map(|s| s.byte_len() + 1).sum::<usize>();
                assert!(wire_payload <= MAX_CPOOL_PAYLOAD_BYTES);
            }
            Action::Push(vals) => {
                for pv in vals {
                    match pv {
                        PushValue::Constant8(_) => saw_c8 = true,
                        PushValue::Constant16(_) => saw_c16 = true,
                        PushValue::String(_) => saw_inline_str = true,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    assert_eq!(cpool_count, 1);
    assert!(saw_c8 && saw_c16 && saw_inline_str);
}

#[test]
fn afdec_as2_full_dialect_roundtrip_and_negative_verifier_checks() {
    let source = r#"
function calcDamage(@reg(3) atk:Number, @reg(4) def:Number):Number @fn2(preload: [this, _root], suppress: [arguments, super], regs: 6) {
    @reg(5) var base = atk - def;
    raw_actions(stack_in: 0, stack_out: 0) {
        Push r:5, 0
        Less2
        If loc_zero
        Jump loc_done
        loc_zero:
        Push 0
        StoreRegister 5
        Pop
        loc_done:
    }
    try {
        if (base > 100) {
            throw "cap";
        }
    } catch (@reg(5) err) {
        trace(err);
    } finally {
        trace("ok");
    }
    return base;
}

class game.Hero extends game.Actor implements game.IFighter {
    static var MAX_HP:Number = 999;
    var hp:Number = 100;
    function Hero(startHp:Number) {
        this.hp = startHp;
    }
    function heal(n:Number):Void {
        this.hp = this.hp + n;
    }
}

switch (mode) {
    case 1:
        with (hero) {
            hp = hp + 10;
        }
        break;
    default:
        tellTarget ("hud") {
            gotoAndStop(2);
        }
        break;
}
"#;

    let uri = AfdecUri::as2(
        "dialect",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );
    let compiled = compile_as2_source(
        source,
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("compile full Afdec-AS2 dialect");
    assert!(compiled.verify_report.ok);

    // Decompile back and verify bijective re-parsing!
    let decomp = decompile_actions(&compiled.bytes, 8);
    assert!(
        decomp.source.contains("@fn2(preload: [this, _root], suppress: [arguments, super], regs: 6)"),
        "expected @fn2 annotation preserved, got:\n{}",
        decomp.source
    );
    parse_as2_program(&decomp.source).expect("decompiled dialect must re-parse cleanly");

    // Verify on(...) and onClipEvent(...) parse & compile cleanly
    let ev_src = r#"
on(press, release, keyPress "<Space>") {
    play();
}
onClipEvent(load, enterFrame) {
    _x = _x + 1;
}
"#;
    let ev_compiled = compile_as2_source(ev_src, CompileOptions::default(), &uri)
        .expect("compile event handlers");
    assert!(ev_compiled.verify_report.ok);

    // === Negative Static Verifier Checks ===
    // 1. Mid-instruction branch target
    let mid_jump = encode_actions(&[
        Action::Jump(1), // lands inside the 5-byte Push instruction!
        Action::Push(vec![PushValue::Int(42)]),
        Action::End,
    ])
    .unwrap();
    let rep_mid = verify_actions(&mid_jump, 8, uri.clone());
    assert!(!rep_mid.ok);
    assert!(rep_mid
        .diagnostics
        .iter()
        .any(|d| d.code == "AVM1_INVALID_BRANCH_TARGET"));

    // 2. Misaligned With block boundary
    let bad_with = encode_actions(&[
        Action::With { size: 2 }, // lands mid-way inside 8-byte Push(Int(1))
        Action::Push(vec![PushValue::Int(1)]),
        Action::End,
    ])
    .unwrap();
    let rep_with = verify_actions(&bad_with, 8, uri.clone());
    assert!(!rep_with.ok);
    assert!(rep_with
        .diagnostics
        .iter()
        .any(|d| d.code == "AVM1_INVALID_BLOCK_BOUNDARY"));

    // 3. ConstantPool index out of bounds
    let bad_cpool = encode_actions(&[
        Action::ConstantPool(vec![Avm1String::from_utf8("only_one")]),
        Action::Push(vec![PushValue::Constant16(5)]),
        Action::Pop,
        Action::End,
    ])
    .unwrap();
    let rep_cpool = verify_actions(&bad_cpool, 8, uri.clone());
    assert!(!rep_cpool.ok);
    assert!(rep_cpool
        .diagnostics
        .iter()
        .any(|d| d.code == "AVM1_CPOOL_INDEX_OUT_OF_BOUNDS"));

    // 4. DefineFunction2 register >= register_count
    let fn_body = encode_actions(&[
        Action::Push(vec![PushValue::Register(6)]), // r:6 >= register_count(4)!
        Action::Return,
    ])
    .unwrap();
    let mut bad_fn2 = Vec::new();
    afdec_avm1::encode_action(
        &Action::DefineFunction2(DefineFunction2Header {
            name: Avm1String::from_utf8("badReg"),
            register_count: 4,
            flags: Function2Flags::default(),
            params: Vec::new(),
            code_size: fn_body.len() as u16,
        }),
        &mut bad_fn2,
    )
    .unwrap();
    bad_fn2.extend_from_slice(&fn_body);
    afdec_avm1::encode_action(&Action::End, &mut bad_fn2).unwrap();
    let rep_reg = verify_actions(&bad_fn2, 8, uri);
    assert!(!rep_reg.ok);
    assert!(rep_reg
        .diagnostics
        .iter()
        .any(|d| d.code == "AVM1_REGISTER_OUT_OF_BOUNDS"));
}

#[test]
fn redteam_multi_entry_cross_tag_short_to_long_record_header_relocation() {
    // Construct a 3-slot cross-tag cluster:
    //   Slot 0: Opaque Tag 253 (`fc 00 00 00` + shared/entry1 logic jumping forward OVER Slot 1 back to Slot 2!)
    //   Slot 1: DoAction_0 (initially 15 bytes -> 2-byte Short RecordHeader! Jumps backward into Slot 0)
    //   Slot 2: DoAction_1 (jumps backward OVER Slot 1 + Slot 1's RecordHeader into Slot 0, receives return jump!)
    // Then recompile DoAction_0 to a >100-byte payload so Slot 1's RecordHeader auto-upgrades from
    // 2-byte Short to 6-byte ForcedLong (+4 header bytes + payload delta), verifying DoAction_1 <-> Tag 253
    // cross-tag i16 jumps relocate with 0-byte error under BOTH `deobfuscate: false` and `deobfuscate: true`!

    // DoAction_0 initial body (12 bytes < 63 -> 2-byte Short RecordHeader!):
    //   Push "a", 1; SetVariable; Jump(to_tag253_end); End
    let mut da0 = Vec::new();
    afdec_avm1::encode_action(
        &Action::Push(vec![
            PushValue::String(Avm1String::from_utf8("a")),
            PushValue::Int(1),
        ]),
        &mut da0,
    )
    .unwrap(); // 3 + (1+1+1) + 5 = 11 bytes
    afdec_avm1::encode_action(&Action::SetVariable, &mut da0).unwrap(); // 1 byte (12)
    // Jump backward to Tag 253's `Action::End` byte (which will sit right at end of Tag 253 body,
    // i.e., 2 bytes before DoAction_0's body start because DoAction_0 has a 2-byte Short header!):
    // At end of Jump (offset 17 inside da0), delta to (da0_start - 2 - 1) = -17 - 3 = -20!
    afdec_avm1::encode_action(&Action::Jump(-20), &mut da0).unwrap(); // 5 bytes (17)
    afdec_avm1::encode_action(&Action::End, &mut da0).unwrap(); // 1 byte (18 < 63 -> Short 2B header!)
    assert_eq!(da0.len(), 18);

    // DoAction_1 body (<63 bytes -> 2-byte Short RecordHeader):
    //   Jump(to_tag253_calc) [5B]; ret_da1: SetVariable [1B]; End [1B] (total 7 bytes)
    // Tag 253 body:
    //   `fc 00 00 00` (4B)
    //   calc_entry: Push "res", 77 (13B); Jump(ret_da1) (5B); da0_end_landing: End (1B) (total 23 bytes)
    let mut tag253_prefix = vec![0xFC, 0x00, 0x00, 0x00];
    afdec_avm1::encode_action(
        &Action::Push(vec![
            PushValue::String(Avm1String::from_utf8("res")),
            PushValue::Int(77),
        ]),
        &mut tag253_prefix,
    )
    .unwrap(); // 4 + 13 = 17 bytes
    // After `Jump(ret_da1)` (5B -> offset 22 in tag253) + `End` (1B -> offset 23 = end of tag253):
    // Between tag253_off_22 and `ret_da1` (offset 5 inside da1):
    //   1B (tag253 trailing End) + 2B (da0 Short header) + 18B (da0 body) + 2B (da1 Short header) + 5B (da1 Jump) = +28!
    afdec_avm1::encode_action(&Action::Jump(28), &mut tag253_prefix).unwrap(); // offset 22
    afdec_avm1::encode_action(&Action::End, &mut tag253_prefix).unwrap(); // offset 23 (landing for da0's Jump(-20)!)
    assert_eq!(tag253_prefix.len(), 23);

    // From end of da1's initial Jump (offset 5 inside da1) back to `calc_entry` (offset 4 inside tag253):
    //   -(5 [da1 Jump] + 2 [da1 Short hdr] + 18 [da0 body] + 2 [da0 Short hdr] + (23 - 4) [tag253 tail]) = -46!
    let mut da1 = Vec::new();
    afdec_avm1::encode_action(&Action::Jump(-46), &mut da1).unwrap();
    afdec_avm1::encode_action(&Action::SetVariable, &mut da1).unwrap();
    afdec_avm1::encode_action(&Action::End, &mut da1).unwrap();

    let raw_swf = build_swf_from_tags(
        8,
        vec![
            TagSlot::new_opaque(TagSlotId(0), 253, tag253_prefix, HeaderEncoding::ForcedLong),
            TagSlot::new_parsed(
                TagSlotId(1),
                TypedTag::DoAction(PayloadSlice::from_owned(da0)),
            ),
            TagSlot::new_parsed(
                TagSlotId(2),
                TypedTag::DoAction(PayloadSlice::from_owned(da1)),
            ),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(4), TypedTag::End),
        ],
    );

    let base_container = parse_swf(&raw_swf).expect("parse 3-slot cross-tag SWF");
    assert_eq!(
        base_container.tags[1].origin.unwrap().header_span.len(),
        2,
        "DoAction_0 must start with a 2-byte Short RecordHeader"
    );

    // Large replacement source (>100 bytes compiled -> forces DoAction_0 to upgrade to 6-byte Long RecordHeader!)
    let big_da0_src = r#"
        alpha_one = "long_payload_forcing_6_byte_record_header_upgrade_0123456789";
        beta_two = "second_string_ensuring_doaction_exceeds_63_bytes_threshold";
        gamma_three = 12345;
    "#;

    for deobfuscate in [false, true] {
        let mut container = base_container.clone();
        let mut clusters = extract_clusters_from_swf(&mut container).expect("extract clusters");
        assert_eq!(clusters.len(), 1, "all 3 slots must merge into 1 atomic cluster");
        assert_eq!(clusters[0].entries.len(), 2);

        let target0 = clusters[0].entries[0].target.clone();
        let target1 = clusters[0].entries[1].target.clone();

        // Confirm DoAction_1 initially lifts across DoAction_0 into Tag 253 as `res = 77;`
        let before_da1 = decompile_cluster_entry(&clusters[0], &clusters[0].entries[1]);
        assert!(
            before_da1.source.contains("res = 77;"),
            "initial DoAction_1 must lift `res = 77;`, got:\n{}",
            before_da1.source
        );

        let compiled0 = compile_and_write_entry(
            &mut container,
            &mut clusters[0],
            &target0,
            big_da0_src,
            CompileOptions {
                swf_version: 8,
                use_constant_pool: true,
                deobfuscate,
            },
            "reloc_test",
        )
        .expect("compile & relocate DoAction_0 across Short->Long RecordHeader boundary");
        assert!(compiled0.bytes.len() > 80, "must exceed 63-byte short-header threshold");

        // In-place cluster refresh must immediately pass strict verification!
        let inplace_rep = verify_cluster(&clusters[0], "reloc_test", true);
        assert!(
            inplace_rep.ok,
            "in-place refreshed cluster failed verify_cluster (deobfuscate={deobfuscate}): {:#?}",
            inplace_rep.diagnostics
        );

        // Emit SWF, re-parse, verify 6-byte Long RecordHeader on DoAction_0, and verify DoAction_1 <-> Tag 253!
        let (emitted, _) = emit_swf(&container, &EmitOptions::default()).unwrap();
        let mut reparsed = parse_swf(&emitted).unwrap();
        assert_eq!(
            reparsed.tags[1].origin.unwrap().header_span.len(),
            6,
            "DoAction_0 must have upgraded from 2-byte Short to 6-byte Long RecordHeader"
        );
        let full_rep = verify_swf_avm1(&reparsed, "reloc_test");
        assert!(
            full_rep.ok,
            "verify_swf_avm1 failed after 2B->6B RecordHeader cross-tag relocation (deobfuscate={deobfuscate}): {:#?}",
            full_rep.diagnostics
        );

        let mut rep_clusters = extract_clusters_from_swf(&mut reparsed).unwrap();
        let da1_cl = rep_clusters
            .iter()
            .find(|c| c.entries.iter().any(|e| e.target == target1))
            .expect("find DoAction_1 cluster");
        let da1_entry = da1_cl.entries.iter().find(|e| e.target == target1).unwrap();
        let after_da1 = decompile_cluster_entry(da1_cl, da1_entry);
        assert!(
            after_da1.source.contains("res = 77;"),
            "relocated DoAction_1 must still lift `res = 77;` after +4B RecordHeader shift, got:\n{}",
            after_da1.source
        );

        // Finally, if deobfuscate == true, deobfuscating DoAction_1 as well must now purge Tag 253!
        if deobfuscate {
            let da1_idx = rep_clusters
                .iter()
                .position(|c| c.entries.iter().any(|e| e.target == target1))
                .unwrap();
            compile_and_write_entry(
                &mut reparsed,
                &mut rep_clusters[da1_idx],
                &target1,
                "res = 88;",
                CompileOptions {
                    swf_version: 8,
                    use_constant_pool: true,
                    deobfuscate: true,
                },
                "reloc_test",
            )
            .expect("deobfuscate second entry");
            assert!(
                !reparsed.tags.iter().any(|t| t.code == 253),
                "once last dependent entry is deobfuscated, Tag 253 must be purged"
            );
            assert!(verify_container(&reparsed, "reloc_test").ok);
            assert!(verify_swf_avm1(&reparsed, "reloc_test").ok);
        }
    }
}

#[test]
fn redteam_cascading_branch_relaxation_nested_u16_block_update_and_64kb_overflow_diag() {
    let uri = AfdecUri::as2(
        "cascade",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );

    // 1. TRUE Secondary Cascading Overflow inside nested `DefineFunction2 -> Try -> With`:
    //    `while (flag)` with 2,978 `x = N;` statements (2,978 * 11B = 32,758B):
    //    - Pass 1: forward `JumpIf(exit)` is +32,763B (<= 32,767, NOT overflowing yet!),
    //      while backward `Jump(head)` is -32,774B (< -32,768 -> inserts +10B Self-Guarded Trampoline Island!).
    //    - Pass 2: the +10B trampoline inflates the loop body to 32,768B, pushing `JumpIf(exit)` to +32,773B
    //      (> 32,767 -> SECONDARY OVERFLOW! Relaxes `JumpIf(exit)` into `Not; If(+5); Jump(exit)`).
    //    - Pass 3: `Jump(exit)` (+32,773B) inserts a 2nd Trampoline Island.
    //    - Pass 4: global fixed point reached, cascading exact u16 sizes to `With`, `Try`, and `DefineFunction2`!
    let mut src = String::from(
        "function nestedCascade(@reg(2) flag) @fn2(preload: [this], regs: 5) {\n    try {\n        with (this) {\n            while (flag) {\n",
    );
    for i in 0..2978 {
        src.push_str(&format!("                x = {};\n", 10_000 + i));
    }
    src.push_str(
        "            }\n        }\n    } catch (@reg(3) err) {\n        trace(err);\n    } finally {\n        y = 1;\n    }\n    return x;\n}\n",
    );

    let compiled = compile_as2_source(
        &src,
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("cascading relaxation inside DefineFunction2 + Try + With must converge and update all u16 headers");
    assert_eq!(
        compiled.relaxed_ifs, 1,
        "expected secondary-overflow JumpIf relaxation triggered by backward trampoline inflation"
    );
    assert_eq!(
        compiled.trampolines_inserted, 2,
        "expected 2 trampoline islands (backward + secondary forward)"
    );
    assert!(
        compiled.relax_passes >= 4,
        "expected >= 4 relaxation passes for true secondary cascading convergence, got {}",
        compiled.relax_passes
    );
    assert!(compiled.verify_report.ok);
    assert!(verify_actions(&compiled.bytes, 8, uri.clone()).ok);

    // 2. High-fanout switch (>80 long-range `break` jumps > 64 passes!) in top-level script:
    let mut big_switch = String::from("switch (cmd) {\n");
    for arm in 0..75 {
        big_switch.push_str(&format!("    case {arm}:\n"));
        for j in 0..90 {
            big_switch.push_str(&format!("        acc = acc + {};\n", arm * 100 + j));
        }
        big_switch.push_str("        break;\n");
    }
    big_switch.push_str("    default:\n        acc = 0;\n        break;\n}\n");
    let switch_res = compile_as2_source(&big_switch, CompileOptions::default(), &uri)
        .expect("high-fanout >100 KB switch with >75 trampolines must converge");
    assert!(switch_res.bytes.len() > 90_000);
    assert!(
        switch_res.relax_passes > 64,
        "expected >64 passes to prove dynamic pass budget, got {}",
        switch_res.relax_passes
    );
    assert!(switch_res.verify_report.ok);

    // 3. >65,535-byte single function body MUST return explicit compile error (never `as u16` silent truncation!):
    let mut overflow_fn = String::from("function tooBig() {\n");
    for i in 0..6200 {
        overflow_fn.push_str(&format!("    x = {};\n", 100_000 + i));
    }
    overflow_fn.push_str("}\n");
    let err = compile_as2_source(&overflow_fn, CompileOptions::default(), &uri)
        .expect_err(">65535-byte function body must fail cleanly instead of truncating u16");
    let msg = err.to_string();
    assert!(
        msg.contains("65535"),
        "expected explicit 65535 u16 block limit error, got: {msg}"
    );
}

#[test]
fn redteam_cpool_exact_header_nul_accounting_and_gbk_utf8_chinese_fidelity() {
    let uri = AfdecUri::as2(
        "chinese",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );

    // 1. Exact 65,530-byte ConstantPool boundary test (2B count header + sum(len + 1)):
    //    655 strings of 99 ASCII bytes each => each entry = 99 + 1 (\0) = 100 bytes.
    //    655 * 100 = 65,500 bytes + 2B count header = 65,502 bytes!
    //    Add "v" (1 + 1 = 2B) + 1 string of 25 bytes (25 + 1 = 26B) => 65,502 + 2 + 26 = EXACTLY 65,530 bytes!
    //    Add 1 low-freq 1-byte string `"Z"` => needs +2 bytes (65,532 > 65,530) -> MUST degrade to inline Push!
    let mut exact_src = String::new();
    for i in 0..655 {
        let s = format!("s{i:03}_{}", "B".repeat(94));
        assert_eq!(s.len(), 99);
        exact_src.push_str(&format!("v = \"{s}\"; v = \"{s}\";\n"));
    }
    let fit25 = "F".repeat(25); // 25 + 1 = 26B; plus "v" (1 + 1 = 2B) => 2 (count) + 65500 + 26 + 2 = 65,530B!
    exact_src.push_str(&format!("v = \"{fit25}\"; v = \"{fit25}\";\n"));
    exact_src.push_str("v = \"Z\";\n"); // "Z" (freq 1, 2B) would push total to 65,532 > 65,530 -> degrades!

    let exact_res = compile_as2_source(&exact_src, CompileOptions::default(), &uri)
        .expect("exact 65,530B boundary compile");
    assert_eq!(
        exact_res.cpool_stats.pool_payload_bytes, MAX_CPOOL_PAYLOAD_BYTES,
        "pool payload must hit exact 65,530B cap including 2B count header and NUL bytes"
    );
    assert_eq!(exact_res.cpool_stats.pool_entries, 657); // "v" + 655*99B + fit25
    assert_eq!(exact_res.cpool_stats.inline_string_refs, 1); // "Z" degraded cleanly!
    assert!(exact_res.verify_report.ok);

    // 2. SWF 5 legacy GBK raw bytes lossless round-trip (ZERO U+FFFD ``!):
    //    GBK for "金庸群侠传" = BD F0 D3 CE C8 BA CF C0 B4 AB; GBK var "门派" = C3 C5 C5 C9
    let gbk_title = Avm1String::from_raw_bytes(&[
        0xBD, 0xF0, 0xD3, 0xCE, 0xC8, 0xBA, 0xCF, 0xC0, 0xB4, 0xAB,
    ]);
    let gbk_var = Avm1String::from_raw_bytes(&[0xC3, 0xC5, 0xC5, 0xC9]);
    let gbk_actions = encode_actions(&[
        Action::ConstantPool(vec![gbk_var.clone(), gbk_title.clone()]),
        Action::Push(vec![PushValue::Constant8(0), PushValue::Constant8(1)]),
        Action::SetVariable,
        Action::End,
    ])
    .unwrap();

    let decomp_gbk = decompile_actions(&gbk_actions, 5);
    assert!(
        !decomp_gbk.source.contains('\u{FFFD}'),
        "SWF 5 GBK decompilation MUST NEVER emit U+FFFD replacement char: {}",
        decomp_gbk.source
    );
    let recomp_gbk = compile_as2_source(
        &decomp_gbk.source,
        CompileOptions {
            swf_version: 5,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("recompile SWF 5 GBK decompiled source");
    let decoded_gbk = decode_actions_linear(&recomp_gbk.bytes).unwrap();
    let Action::ConstantPool(ref roundtrip_pool) = decoded_gbk[0].action else {
        panic!("expected ConstantPool in recompiled GBK bytecode");
    };
    assert!(
        roundtrip_pool.iter().any(|s| s.raw_bytes() == gbk_title.raw_bytes()),
        "recompiled SWF 5 GBK dialogue bytes must match original GBK wire bytes 100%"
    );
    assert!(
        roundtrip_pool.iter().any(|s| s.raw_bytes() == gbk_var.raw_bytes()),
        "recompiled SWF 5 GBK variable bytes must match original GBK wire bytes 100%"
    );

    // 3. SWF 8 UTF-8 Chinese identifiers & dialogue natural printing + bijective round-trip:
    let utf8_src = "\u{FEFF}function 计算伤害(攻击力, 防御力) {\n    var 最终伤害 = 攻击力 - 防御力;\n    trace(\"少林武当：降龙十八掌\");\n    return 最终伤害;\n}\n";
    let comp_utf8 = compile_as2_source(utf8_src, CompileOptions::default(), &uri)
        .expect("compile UTF-8 Chinese source with leading BOM");
    let decomp_utf8 = decompile_actions(&comp_utf8.bytes, 8);
    assert!(!decomp_utf8.source.contains('\u{FFFD}'));
    assert!(
        decomp_utf8.source.contains("function 计算伤害(攻击力, 防御力)"),
        "UTF-8 Chinese identifiers must print cleanly without garbling:\n{}",
        decomp_utf8.source
    );
    assert!(decomp_utf8.source.contains("\"少林武当：降龙十八掌\""));
    let recomp_utf8 = compile_as2_source(&decomp_utf8.source, CompileOptions::default(), &uri)
        .expect("recompile UTF-8 Chinese output");
    assert_eq!(recomp_utf8.bytes, comp_utf8.bytes);

    // 4. Stray non-identifier Unicode punctuation outside quotes must return clean Syntax error (never hang!):
    let bad_punct = parse_as2_program("var x = 1；");
    assert!(bad_punct.is_err(), "fullwidth semicolon must fail cleanly without looping");
}

#[test]
fn redteam_afdec_as2_full_bijective_recompile_symmetry() {
    let uri = AfdecUri::as2(
        "bijective",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );

    // Test every high-risk dialect construct through full `compile -> decompile -> recompile -> verify_actions`!
    let dialect_src = r#"
function heroStep(@reg(4) dx, @reg(5) dy) @fn2(preload: [this, arguments, _root], suppress: [super], regs: 8) {
    this = _root.activeHero;
    @reg(6) = -(-dx) + +(+dy) - -(-5);
    var inst = new (getFactory(1))(2);
    ({ tmp: 1 }).tmp = 2;
    `NaN` = NaN;
    `Infinity` = Infinity;
    var dynVal = eval("hp_" + dx);
    var mlen = mbstrlen("侠客") + mbord("侠") + length(mbchr(20384) + mbsubstring("金庸群侠", 1, 2));
    startDrag(this, true, 0, 0, 640, 480);
    stopDrag();
    ifFrameLoaded (10) {
        a = 1;
        b = 2;
        c = a + b;
    }
    with (this) {
        x = x + @reg(6);
    }
    tellTarget ("/hud") {
        gotoAndPlay("ready");
    }
    raw_actions(stack_in: 0, stack_out: 0) {
        Push r:6
        With {
            Jump loc_out_with
        }
        loc_out_with:
        Pop
    }
    return inst;
}
"#;

    let pass1 = compile_as2_source(dialect_src, CompileOptions::default(), &uri)
        .expect("pass1 compile full bijective dialect");
    assert!(pass1.verify_report.ok);

    let lifted1 = decompile_actions(&pass1.bytes, 8);
    assert!(
        !lifted1.source.contains("--dx") && !lifted1.source.contains("++dy") && !lifted1.source.contains("--5"),
        "printer must never fuse nested unary `-(-x)` or `+(+y)` into `--`/`++`:\n{}",
        lifted1.source
    );
    assert!(
        lifted1.source.contains("new (getFactory(1))(2)"),
        "printer must preserve parens around Call callee inside `new`:\n{}",
        lifted1.source
    );

    let pass2 = compile_as2_source(&lifted1.source, CompileOptions::default(), &uri)
        .unwrap_or_else(|e| {
            panic!(
                "pass2 recompile of decompiled dialect failed: {e}\n--- DECOMPILED ---\n{}",
                lifted1.source
            )
        });
    assert!(pass2.verify_report.ok);
    assert!(verify_actions(&pass2.bytes, 8, uri.clone()).ok);

    // Also verify `@reg(255)` inside DefineFunction2 produces a deterministic compile error:
    let bad_r255 = "function f(@reg(255) x) { return x; }";
    assert!(compile_as2_source(bad_r255, CompileOptions::default(), &uri).is_err());

    // Verify `on(...)` and `onClipEvent(...)` event trigger + body bijective edit on real SWF tags!
    let btn_swf = build_swf_from_tags(
        8,
        vec![
            TagSlot::new_parsed(
                TagSlotId(0),
                TypedTag::DefineButton2(afdec_swf::tag::types::DefineButton2Tag {
                    id: afdec_core::CharacterId(1),
                    flags: 0,
                    characters: vec![afdec_swf::tag::types::ButtonRecord2 {
                        flags: 0x0F,
                        character_id: afdec_core::CharacterId(1),
                        depth: 1,
                        matrix: afdec_core::Matrix2D::IDENTITY,
                        color_transform: afdec_core::ColorTransform::IDENTITY,
                        filter_list: None,
                        blend_mode: None,
                    }],
                    actions: vec![afdec_swf::tag::types::ButtonCondAction {
                        conditions: afdec_avm1::button_cond::OVER_UP_TO_OVER_DOWN, // press
                        action_bytes: PayloadSlice::from_owned(
                            encode_actions(&[Action::Stop, Action::End]).unwrap(),
                        ),
                    }],
                }),
            ),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::End),
        ],
    );
    let mut btn_container = parse_swf(&btn_swf).unwrap();
    let mut btn_clusters = extract_clusters_from_swf(&mut btn_container).unwrap();
    let btn_entry = btn_clusters[0].entries[0].clone();
    let btn_dec = decompile_cluster_entry(&btn_clusters[0], &btn_entry);
    assert!(btn_dec.source.contains("on(press)"), "got:\n{}", btn_dec.source);

    // Edit `on(press)` -> `on(release, keyPress "<Space>")` and recompile into container!
    compile_and_write_entry(
        &mut btn_container,
        &mut btn_clusters[0],
        &btn_entry.target,
        "on(release, keyPress \"<Space>\") {\n    play();\n}\n",
        CompileOptions::default(),
        "btn_test",
    )
    .expect("compile & update DefineButton2 event trigger + body");

    let (btn_emitted, _) = emit_swf(&btn_container, &EmitOptions::default()).unwrap();
    let mut btn_reparsed = parse_swf(&btn_emitted).unwrap();
    let btn_rep_clusters = extract_clusters_from_swf(&mut btn_reparsed).unwrap();
    let btn_dec2 = decompile_cluster_entry(&btn_rep_clusters[0], &btn_rep_clusters[0].entries[0]);
    assert!(
        btn_dec2.source.contains("on(release, keyPress \"<Space>\")")
            && btn_dec2.source.contains("play();"),
        "expected updated DefineButton2 conditions + body, got:\n{}",
        btn_dec2.source
    );
}

#[test]
fn audit_regression_geturl2_hex_intrinsics_asi_roundtrip_and_cross_tag_patch_constant() {
    let uri = AfdecUri::as2(
        "audit",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );

    // 1. Exact wire hex bytes for GetUrl2Flags (Flash Player 32 truth: 0x03=method, 0x40=target, 0x80=vars)
    assert_eq!(GetUrl2Flags::from_parts(0, false, false).0, 0x00);
    assert_eq!(GetUrl2Flags::from_parts(1, false, false).0, 0x01);
    assert_eq!(GetUrl2Flags::from_parts(2, false, false).0, 0x02);
    assert_eq!(GetUrl2Flags::from_parts(0, true, false).0, 0x40);
    assert_eq!(GetUrl2Flags::from_parts(0, false, true).0, 0x80);
    assert_eq!(GetUrl2Flags::from_parts(0, true, true).0, 0xC0);
    assert_eq!(GetUrl2Flags::from_parts(2, true, true).0, 0xC2);
    assert_eq!(GetUrl2Flags(0xC2).send_vars_method(), 2);
    assert!(GetUrl2Flags(0xC2).load_target());
    assert!(GetUrl2Flags(0xC2).load_variables());

    // 2. All AVM1 compiler intrinsics (statement & expression context, SWF 6 case-insensitivity)
    let intrinsics_src = r#"
        var v = getVersion();
        loadMovieNum(u, lv);
        loadMovieNum("a.swf", 9001);
        loadMovieNum(u, lv, "POST");
        unloadMovieNum(lv);
        unloadMovieNum(9001);
        unloadMovie(mc);
        loadMovie(u, mc);
        loadVariables(u, mc);
        loadVariablesNum(u, lv, "GET");
        fscommand("quit");
        fscommand(cmd, arg);
        print(mc, "bmax");
        printNum(2, "bframe");
        printAsBitmap(mc, "bmovie");
        printAsBitmapNum(lv, "bmax");
        startDrag(mc);
        duplicateMovieClip("m0", "m1", 5);
        duplicateMovieClip("m0", "m2", i);
        var exprStop = flag && stop();
        gotoAndStop("Scene 2", 4);
    "#;
    let comp_intr = compile_as2_source(intrinsics_src, CompileOptions::default(), &uri)
        .expect("compile all AVM1 intrinsics");
    assert!(comp_intr.verify_report.ok);
    let intr_actions = decode_actions_linear(&comp_intr.bytes).unwrap();
    // NONE of the compiler intrinsics may compile to CallFunction!
    assert!(
        !intr_actions
            .iter()
            .any(|d| matches!(d.action, Action::CallFunction)),
        "compiler intrinsics must NEVER compile to CallFunction: {intr_actions:#?}"
    );
    // Verify exact GetUrl2 flag bytes emitted:
    let gu2_flags: Vec<u8> = intr_actions
        .iter()
        .filter_map(|d| match d.action {
            Action::GetUrl2(f) => Some(f.0),
            _ => None,
        })
        .collect();
    assert!(gu2_flags.contains(&0x00), "loadMovieNum/unloadMovieNum/fscommand/printNum -> 0x00");
    assert!(gu2_flags.contains(&0x02), "loadMovieNum POST -> 0x02");
    assert!(gu2_flags.contains(&0x40), "loadMovie/unloadMovie/print -> 0x40");
    assert!(gu2_flags.contains(&0xC0), "loadVariables(clip) -> 0xC0");
    assert!(gu2_flags.contains(&0x81), "loadVariablesNum GET -> 0x81");
    // Verify getVersion() -> "/:$version" + GetVariable
    let cpool_has_version = intr_actions.iter().any(|d| match &d.action {
        Action::ConstantPool(p) => p.iter().any(|s| s.as_str() == "/:$version"),
        _ => false,
    });
    assert!(cpool_has_version, "getVersion() must reference \"/:$version\"");
    // Verify duplicateMovieClip("m0", "m1", 5) pushed 16384 + 5 = 16389 before CloneSprite
    let has_16389 = intr_actions.iter().any(|d| match &d.action {
        Action::Push(vs) => vs.contains(&PushValue::Int(16389)),
        _ => false,
    });
    assert!(has_16389, "duplicateMovieClip literal depth 5 must emit 16389 (5 + 16384)");
    let decomp_intr = decompile_actions(&comp_intr.bytes, 8);
    assert!(
        decomp_intr.source.contains("duplicateMovieClip(\"m0\", \"m1\", 5)"),
        "decompiling CloneSprite must strip +16384 bias:\n{}",
        decomp_intr.source
    );

    // SWF 6 case-insensitive intrinsics (`FSCommand`, `Random`, `GetTimer`)
    let swf6_ci = compile_as2_source(
        "var r = Random(10) + GetTimer(); FSCommand(\"allowscale\", \"false\");",
        CompileOptions {
            swf_version: 6,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("compile SWF 6 case-insensitive intrinsics");
    let swf6_ops = decode_actions_linear(&swf6_ci.bytes).unwrap();
    assert!(!swf6_ops.iter().any(|d| matches!(d.action, Action::CallFunction)));

    // 3. ASI (`return\nfoo();` and `a = b\n++c;`)
    let asi_prog = parse_as2_program("function f() {\n    return\n    foo();\n}\na = b\n++c;\n")
        .expect("parse ASI");
    assert_eq!(asi_prog.items.len(), 3);
    if let afdec_avm1::As2Item::Stmt(afdec_avm1::Stmt::Function(fn_decl)) = &asi_prog.items[0] {
        assert_eq!(fn_decl.body.len(), 2, "return\\nfoo() must be 2 statements");
        assert!(matches!(fn_decl.body[0], afdec_avm1::Stmt::Return(None)));
    } else {
        panic!("expected Function item");
    }

    // 4. Interior NUL string literal `"abc\x00def"` compiles and passes verify_actions cleanly!
    let nul_res = compile_as2_source("var s = \"abc\\x00def\";", CompileOptions::default(), &uri)
        .expect("compile interior-NUL string via chr(0) concatenation");
    assert!(nul_res.verify_report.ok);
    let nul_ops = decode_actions_linear(&nul_res.bytes).unwrap();
    assert!(nul_ops.iter().any(|d| matches!(d.action, Action::AsciiToChar)));

    // 5. AS2 class getter/setter emits `addProperty`
    let cls_res = compile_as2_source(
        "class Hero { var _hp = 10; public function get hp() { return this._hp; } public function set hp(v) { this._hp = v; } }",
        CompileOptions::default(),
        &uri,
    )
    .expect("compile class getter/setter");
    assert!(cls_res.verify_report.ok);
    let cls_ops = decode_actions_linear(&cls_res.bytes).unwrap();
    assert!(cls_ops.iter().any(|d| match &d.action {
        Action::ConstantPool(p) => p.iter().any(|s| s.as_str() == "addProperty"),
        _ => false,
    }));

    // 6. Structurer roundtrip: &&, ||, ?:, switch, for..in (with break & continue), WaitForFrame skip_count=2,
    //    and Adobe Flash `__Packages` empty-stack Pop guard — ZERO raw_actions, ZERO `!true`!
    let complex_src = r#"
function testAll(a, b, obj) {
    var x = a && b;
    var y = a || b;
    var z = a ? 10 : 20;
    if (a > 1 && b < 10 && obj.ok) {
        z = 5;
    }
    switch (a) {
        case 1:
            z = 100;
            break;
        case 2:
            z = 200;
            break;
        default:
            z = 300;
            break;
    }
    for (var k in obj) {
        if (k == "skip") {
            continue;
        }
        if (k == "stop") {
            break;
        }
        trace(obj[k]);
    }
    return x + y + z;
}
"#;
    let c1 = compile_as2_source(complex_src, CompileOptions::default(), &uri)
        .expect("compile complex_src");
    let d1 = decompile_actions(&c1.bytes, 8);
    assert_eq!(
        d1.raw_block_count, 0,
        "clean AS2 constructs must decompile with 0 raw_actions:\n{}",
        d1.source
    );
    assert!(
        !d1.source.contains("!true"),
        "must never synthesize `if (!true)` or `while (!true)`:\n{}",
        d1.source
    );
    assert!(d1.source.contains("&&") && d1.source.contains("||") && d1.source.contains("? 10 : 20"));
    assert!(d1.source.contains("switch (a)") && d1.source.contains("for (var k in obj)"));
    assert!(d1.source.contains("break;") && d1.source.contains("continue;"));
    let c2 = compile_as2_source(&d1.source, CompileOptions::default(), &uri)
        .expect("recompile decompiled complex_src");
    assert!(c2.verify_report.ok);

    // WaitForFrame { frame: 9, skip_count: 2 } followed by GotoFrame(2); Play -> clean ifFrameLoaded(10)
    let wff_bytes = encode_actions(&[
        Action::WaitForFrame {
            frame: 9,
            skip_count: 2,
        },
        Action::GotoFrame(2),
        Action::Play,
        Action::End,
    ])
    .unwrap();
    let wff_dec = decompile_actions(&wff_bytes, 5);
    assert_eq!(wff_dec.raw_block_count, 0);
    assert!(wff_dec.source.contains("ifFrameLoaded (10)") && wff_dec.source.contains("gotoAndPlay(3)"));

    // Adobe Flash `__Packages` empty-stack Pop guard -> clean if (!_global.mx), zero raw_actions, zero !true
    let pkg_then_actions = [
        Action::Push(vec![PushValue::Constant8(0)]),
        Action::GetVariable,
        Action::Push(vec![
            PushValue::Constant8(1),
            PushValue::Int(0),
            PushValue::Constant8(2),
        ]),
        Action::NewObject,
        Action::SetMember,
    ];
    let pkg_then_len: i16 = pkg_then_actions
        .iter()
        .map(Action::encoded_len)
        .sum::<usize>() as i16;
    let mut pkg_actions = vec![
        Action::ConstantPool(vec![
            Avm1String::from_utf8("_global"),
            Avm1String::from_utf8("mx"),
            Avm1String::from_utf8("Object"),
        ]),
        Action::Push(vec![PushValue::Constant8(0)]),
        Action::GetVariable,
        Action::Push(vec![PushValue::Constant8(1)]),
        Action::GetMember,
        Action::Not,
        Action::Not,
        Action::If(pkg_then_len),
    ];
    pkg_actions.extend(pkg_then_actions);
    pkg_actions.extend([
        Action::Pop, // Adobe Flash empty-stack Pop at join point!
        Action::Push(vec![PushValue::Constant8(0)]),
        Action::GetVariable,
        Action::Push(vec![PushValue::Constant8(1)]),
        Action::GetMember,
        Action::Trace,
        Action::End,
    ]);
    let pkg_bytes = encode_actions(&pkg_actions).unwrap();
    let pkg_dec = decompile_actions(&pkg_bytes, 8);
    assert_eq!(pkg_dec.raw_block_count, 0, "got:\n{}", pkg_dec.source);
    assert!(!pkg_dec.source.contains("!true"), "got:\n{}", pkg_dec.source);

    // 7. SWF 5 switch & for..in emit zero SWF 6+ opcodes (verify_actions(v5) passes!)
    let swf5_res = compile_as2_source(
        "switch (x) { case 1: a = 2; break; } for (var k in obj.sub) { a = k; }",
        CompileOptions {
            swf_version: 5,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("compile SWF 5 switch & for..in");
    assert!(swf5_res.verify_report.ok);

    // 8. try/finally inlining on return/break/continue
    let try_fin_res = compile_as2_source(
        "function tf() { for (var i = 0; i < 3; i++) { try { if (i == 1) continue; if (i == 2) break; return i; } finally { cleanup(); } } }",
        CompileOptions::default(),
        &uri,
    )
    .expect("compile try/finally return/break/continue");
    assert!(try_fin_res.verify_report.ok);
    let tf_ops = decode_actions_linear(&try_fin_res.bytes).unwrap();
    let cleanup_calls = tf_ops
        .iter()
        .filter(|d| matches!(d.action, Action::CallFunction))
        .count();
    assert!(
        cleanup_calls >= 4,
        "expected cleanup() inlined for continue, break, return, plus normal finally (got {cleanup_calls})"
    );

    // 9. Cross-tag [DoAction, Tag 253] `avm1_patch_constant` patches constant inside Tag 253!
    let mut da = Vec::new();
    afdec_avm1::encode_action(&Action::Jump(12), &mut da).unwrap(); // jumps over SetVariable(1)+End(1)+Tag253LongHdr(6)+Prefix(4)=12
    afdec_avm1::encode_action(&Action::SetVariable, &mut da).unwrap();
    afdec_avm1::encode_action(&Action::End, &mut da).unwrap();
    let mut t253 = vec![0xFC, 0x00, 0x00, 0x00];
    afdec_avm1::encode_action(
        &Action::Push(vec![
            PushValue::String(Avm1String::from_utf8("gold")),
            PushValue::Int(100),
        ]),
        &mut t253,
    )
    .unwrap();
    let back_d = -((2 + 6 + t253.len() + 5) as i16);
    afdec_avm1::encode_action(&Action::Jump(back_d), &mut t253).unwrap();
    let raw_ct = build_swf_from_tags(
        8,
        vec![
            TagSlot::new_parsed(TagSlotId(0), TypedTag::DoAction(PayloadSlice::from_owned(da))),
            TagSlot::new_opaque(TagSlotId(1), 253, t253, HeaderEncoding::ForcedLong),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
        ],
    );
    let mut ct_container = parse_swf(&raw_ct).unwrap();
    let mut ct_clusters = extract_clusters_from_swf(&mut ct_container).unwrap();
    assert!(ct_clusters[0].is_cross_tag());
    let ct_target = ct_clusters[0].entries[0].target.clone();
    let patched = avm1_patch_constant(
        &mut ct_container,
        &mut ct_clusters,
        &ct_target,
        &Avm1ConstantSelector::MatchValue {
            expected: Avm1ConstantValue::Int(100),
            occurrence: None,
        },
        &Avm1ConstantValue::Int(99999),
        "ct_patch",
    )
    .expect("avm1_patch_constant must succeed on cross-tag [DoAction, Tag 253] cluster");
    assert!(patched.verify_report.ok);
    let dec_patched = decompile_cluster_entry(&ct_clusters[0], &ct_clusters[0].entries[0]);
    assert!(
        dec_patched.source.contains("gold = 99999;"),
        "expected patched `gold = 99999;`, got:\n{}",
        dec_patched.source
    );

    // 10. Ground-truth verification on optional external AS2 bridge scripts (set AFDEC_BRIDGE_AS2_DIR)
    if let Some(bridge_dir) = std::env::var_os("AFDEC_BRIDGE_AS2_DIR").map(std::path::PathBuf::from).filter(|p| p.is_dir()) {
        let forbidden_call_fns = [
            "loadMovieNum",
            "unloadMovieNum",
            "unloadMovie",
            "loadVariablesNum",
            "getVersion",
            "fscommand",
            "startDrag",
            "duplicateMovieClip",
        ];
        for fname in ["rt.as", "bridge.as", "shot.as", "pack.as"] {
            let p = bridge_dir.join(fname);
            if !p.is_file() {
                continue;
            }
            let raw_src = std::fs::read_to_string(&p).expect("read bridge as2 script");
            let templated = raw_src
                .replace("__FAM_PORT__", "19527")
                .replace("__FAM_SHOT__", "_global.__fam.shot")
                .replace("__FAM_TABLE__", "{}")
                .replace("__FAM_WILD__", "[]");
            for swf_ver in [6u8, 8u8] {
                let res = compile_as2_source(
                    &templated,
                    CompileOptions {
                        swf_version: swf_ver,
                        use_constant_pool: true,
                        deobfuscate: false,
                    },
                    &uri,
                )
                .unwrap_or_else(|e| panic!("compile {fname} (SWF {swf_ver}) failed: {e}"));
                assert!(res.verify_report.ok, "{fname} (SWF {swf_ver}) failed verify_actions");
                let acts = decode_actions_linear(&res.bytes).unwrap();
                let mut cpool: Vec<String> = Vec::new();
                let mut last_pushed_str: Option<String> = None;
                for d in &acts {
                    match &d.action {
                        Action::ConstantPool(pool) => {
                            cpool = pool.iter().map(|s| s.as_str().to_owned()).collect();
                        }
                        Action::Push(vs) => {
                            last_pushed_str = vs.last().and_then(|pv| match pv {
                                PushValue::String(s) => Some(s.as_str().to_owned()),
                                PushValue::Constant8(i) => cpool.get(usize::from(*i)).cloned(),
                                PushValue::Constant16(i) => cpool.get(usize::from(*i)).cloned(),
                                _ => None,
                            });
                        }
                        Action::CallFunction => {
                            if let Some(ref name) = last_pushed_str {
                                assert!(
                                    !forbidden_call_fns
                                        .iter()
                                        .any(|f| f.eq_ignore_ascii_case(name)),
                                    "{fname} (SWF {swf_ver}) emitted forbidden CallFunction({name:?}) instead of intrinsic opcode!"
                                );
                            }
                            last_pushed_str = None;
                        }
                        _ => {
                            last_pushed_str = None;
                        }
                    }
                }
            }
        }
    }

    // 11. Ground-truth verification on optional commercial SWF corpus units (set AFDEC_CORPUS_DIR)
    if let Some(game_dir) = std::env::var_os("AFDEC_CORPUS_DIR").map(std::path::PathBuf::from).filter(|p| p.is_dir()) {
        let cases: &[(&str, As2Target)] = &[
            (
                "华纳史诗冒险连载二十三.swf",
                As2Target::RootFrameAction {
                    frame: 1,
                    action_index: 1,
                },
            ),
            (
                "3D曲道赛车.swf",
                As2Target::RootFrameAction {
                    frame: 3,
                    action_index: 0,
                },
            ),
            (
                "魔域.swf",
                As2Target::SymbolInit {
                    symbol: afdec_core::CharacterId(4155),
                },
            ),
            (
                "魔域.swf",
                As2Target::SymbolInit {
                    symbol: afdec_core::CharacterId(4630),
                },
            ),
            (
                "金庸群侠传3加强版/root.swf",
                As2Target::RootFrameAction {
                    frame: 1396,
                    action_index: 0,
                },
            ),
        ];
        for (rel_path, target) in cases {
            let swf_path = game_dir.join(rel_path);
            if !swf_path.is_file() {
                continue;
            }
            let bytes = std::fs::read(&swf_path).expect("read commercial SWF");
            let mut c = parse_swf(&bytes).expect("parse commercial SWF");
            let swf_ver = c.header.version;
            let clusters = extract_clusters_from_swf(&mut c).expect("extract clusters");
            let (cl, entry) = clusters
                .iter()
                .find_map(|cl| {
                    cl.entries
                        .iter()
                        .find(|e| &e.target == target)
                        .map(|e| (cl, e))
                })
                .unwrap_or_else(|| panic!("target {target} not found in {rel_path}"));
            let dec = decompile_cluster_entry(cl, entry);
            assert!(
                !dec.source.contains("!true"),
                "{rel_path} `{target}` still synthesized `!true`:\n{}",
                &dec.source[..dec.source.len().min(1200)]
            );
            let recomp = compile_as2_source(
                &dec.source,
                CompileOptions {
                    swf_version: swf_ver,
                    use_constant_pool: swf_ver >= 5,
                    deobfuscate: false,
                },
                &AfdecUri::as2("real", target.clone()),
            )
            .unwrap_or_else(|e| panic!("recompile {rel_path} `{target}` failed: {e}"));
            assert!(
                recomp.verify_report.ok,
                "verify_actions failed after recompiling {rel_path} `{target}`"
            );
        }
    }
}

#[test]
fn test_try_catch_does_not_fallthrough_and_unpopped_add_property_and_large_guard_roundtrip() {
    let uri = AfdecUri::as2(
        "main",
        As2Target::RootFrameAction {
            frame: 1,
            action_index: 0,
        },
    );

    // 1. `try { okCall(); } catch (e) { errCall(e); } afterTry();` MUST emit a trailing Jump at the
    //    end of `try_body` jumping to `catch_end`, so Flash Player's AVM1 interpreter never falls
    //    through into `catch`, and must round-trip cleanly through `decompile_actions`.
    let try_src = "try {\n    okCall();\n} catch (e) {\n    errCall(e);\n}\nafterTry();\n";
    let compiled_try = compile_as2_source(
        try_src,
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("compile try/catch");
    assert!(compiled_try.verify_report.ok);
    let ops = decode_actions_linear(&compiled_try.bytes).expect("decode try/catch");
    let try_dec = ops
        .iter()
        .find(|d| matches!(d.action, Action::Try(_)))
        .expect("Action::Try present");
    let Action::Try(ref hdr) = try_dec.action else {
        unreachable!();
    };
    let try_start = try_dec.end_offset();
    let catch_start = try_start + u32::from(hdr.try_size);
    let catch_end = catch_start + u32::from(hdr.catch_size);
    let last_in_try = ops
        .iter()
        .rfind(|d| d.offset >= try_start && d.offset < catch_start)
        .expect("non-empty try body");
    match last_in_try.action {
        Action::Jump(rel) => {
            let target = (i64::from(last_in_try.end_offset()) + i64::from(rel)) as u32;
            assert_eq!(
                target, catch_end,
                "last instruction of try_body must jump across catch_body to catch_end"
            );
        }
        ref other => panic!("expected Action::Jump at end of try_body, got {other:?}"),
    }
    let lifted_try = decompile_actions(&compiled_try.bytes, 8);
    assert!(
        lifted_try.source.contains("okCall();")
            && lifted_try.source.contains("errCall(e);")
            && lifted_try.source.contains("afterTry();")
            && lifted_try.raw_block_count == 0,
        "unexpected lifted try/catch:\n{}",
        lifted_try.source
    );

    // 2. Unpopped Flash-8 `prototype.addProperty(...)` calls + `ASSetPropFlags` inside an >80-block
    //    `if (!_global.RoleMC)` class guard must preserve every `addProperty` call before `ASSetPropFlags`.
    let eighty_ifs = compile_as2_source(
        &"if (flag) { g = 1; }\n".repeat(80),
        CompileOptions {
            swf_version: 8,
            use_constant_pool: false,
            deobfuscate: false,
        },
        &uri,
    )
    .unwrap();
    let mut body_bytes = eighty_ifs.bytes;
    if body_bytes.last() == Some(&0x00) {
        body_bytes.pop();
    }
    let mut body_actions = Vec::new();
    for prop in ["life", "mp", "levels"] {
        body_actions.push(Action::Push(vec![
            PushValue::Null,
            PushValue::Null,
            PushValue::String(Avm1String::from_utf8(prop)),
            PushValue::Int(3),
            PushValue::Register(2),
            PushValue::String(Avm1String::from_utf8("addProperty")),
        ]));
        body_actions.push(Action::CallMethod);
    }
    body_actions.push(Action::Push(vec![
        PushValue::Int(1),
        PushValue::Null,
        PushValue::Register(2),
        PushValue::Int(3),
        PushValue::String(Avm1String::from_utf8("ASSetPropFlags")),
    ]));
    body_actions.push(Action::CallFunction);
    let mut tail_bytes = encode_actions(&body_actions).unwrap();
    if tail_bytes.last() == Some(&0x00) {
        tail_bytes.pop();
    }
    body_bytes.extend_from_slice(&tail_bytes);

    let mut raw_bytes = encode_actions(&[
        Action::Push(vec![PushValue::String(Avm1String::from_utf8("_global"))]),
        Action::GetVariable,
        Action::Push(vec![PushValue::String(Avm1String::from_utf8("RoleMC"))]),
        Action::GetMember,
        Action::Not,
        Action::Not,
        Action::If(body_bytes.len() as i16),
    ])
    .unwrap();
    if raw_bytes.last() == Some(&0x00) {
        raw_bytes.pop();
    }
    raw_bytes.extend_from_slice(&body_bytes);
    afdec_avm1::encode_action(&Action::Pop, &mut raw_bytes).unwrap();
    raw_bytes.push(0x00);

    let dec = decompile_actions(&raw_bytes, 8);
    for prop in ["\"life\"", "\"mp\"", "\"levels\""] {
        assert!(
            dec.source.contains(&format!("addProperty({prop}")),
            "missing unpopped addProperty({prop}) in lifted source:\n{}",
            dec.source
        );
    }
    let idx_levels = dec.source.find("addProperty(\"levels\"").unwrap();
    let idx_flags = dec.source.find("ASSetPropFlags(").unwrap();
    assert!(
        idx_levels < idx_flags,
        "addProperty calls must precede ASSetPropFlags:\n{}",
        dec.source
    );

    // 3. Relaxed >32KB `if (!_global.RoleMC) { ... }` round-trip must NOT collapse into `if (_global.RoleMC) {}`.
    let mut big_guard = String::from("if (!_global.RoleMC) {\n");
    for i in 0..3100 {
        big_guard.push_str(&format!("    prop_{} = {};\n", i % 16, 10_000 + i));
    }
    big_guard.push_str("}\n_global.Extra = 1;\n");
    let big_comp = compile_as2_source(
        &big_guard,
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("compile >32KB guard");
    assert!(big_comp.relaxed_ifs >= 1);
    let dec2 = decompile_actions(&big_comp.bytes, 8);
    assert!(
        dec2.source.starts_with("if (!_global.RoleMC) {\n    prop_0 = 10000;"),
        "relaxed >32KB guard must decompile cleanly back to `if (!_global.RoleMC) {{ prop_0 = ... }}`, got:\n{}",
        &dec2.source[..dec2.source.len().min(300)]
    );

    // 4. `for` loop containing `if (cond) continue;` MUST NOT mis-lift inner `if` as an infinite `while (cond) {}`!
    let loop_cont_src = "function scan(arr) {\n    var i = 0;\n    for (i = 0; i < arr.length; i++) {\n        var m = arr[i];\n        if (m == undefined) {\n            continue;\n        }\n        if (m.isAlive != true) {\n            continue;\n        }\n        m.hit = 1;\n    }\n}\n";
    let loop_comp = compile_as2_source(
        loop_cont_src,
        CompileOptions {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        },
        &uri,
    )
    .expect("compile for+continue");
    let loop_dec = decompile_actions(&loop_comp.bytes, 8);
    assert!(
        !loop_dec.source.contains("while (m.isAlive != true)"),
        "inner `if (m.isAlive != true) continue;` was mis-lifted as an infinite `while` loop:\n{}",
        loop_dec.source
    );
    assert!(
        loop_dec.source.contains("if (m.isAlive != true)"),
        "expected `if (m.isAlive != true)` in decompiled loop:\n{}",
        loop_dec.source
    );

    // 5. Macromedia Flash MX (SWF 6) `DefineFunction` caller-saved register prologue/epilogue
    //    (`Push [r:1, r:2, ...] ... StoreRegister 2; Pop; StoreRegister 1; Pop`) + nested `else if`
    //    converging at shared `local_stop` epilogue must lift with ZERO `raw_actions` and preserve
    //    caller `@reg(1)`/`@reg(2)`!
    let mid_if = compile_as2_source(
        "if (@reg(1) == 1) { @reg(2) = 10; } else if (@reg(1) == 2) { @reg(2) = 20; } else { @reg(2) = 30; }",
        CompileOptions {
            swf_version: 6,
            use_constant_pool: false,
            deobfuscate: false,
        },
        &uri,
    )
    .unwrap();
    let mid_bytes = &mid_if.bytes[..mid_if.bytes.len() - 1];
    let head_bytes = encode_actions(&[
        Action::Push(vec![
            PushValue::Register(1),
            PushValue::Register(2),
            PushValue::String(Avm1String::from_utf8("arg")),
        ]),
        Action::GetVariable,
        Action::StoreRegister(1),
        Action::Pop,
    ])
    .unwrap();
    let tail_epilogue = encode_actions(&[
        Action::StoreRegister(2),
        Action::Pop,
        Action::StoreRegister(1),
        Action::Pop,
    ])
    .unwrap();
    let mut fn1_code = Vec::new();
    fn1_code.extend_from_slice(&head_bytes);
    fn1_code.extend_from_slice(mid_bytes);
    fn1_code.extend_from_slice(&tail_epilogue);

    let mut fn1_wrap = Vec::new();
    afdec_avm1::encode_action(
        &Action::DefineFunction {
            name: Avm1String::from_utf8("f_Mx6Saved"),
            params: vec![Avm1String::from_utf8("arg")],
            code_size: fn1_code.len() as u16,
        },
        &mut fn1_wrap,
    )
    .unwrap();
    fn1_wrap.extend_from_slice(&fn1_code);
    fn1_wrap.push(0x00);

    let fn1_dec = decompile_actions(&fn1_wrap, 6);
    assert_eq!(
        fn1_dec.raw_block_count, 0,
        "Flash MX 6 caller-saved register epilogue must lift with 0 raw_actions, got:\n{}",
        fn1_dec.source
    );
    assert!(
        fn1_dec.source.contains("var __afdec_sr1 = @reg(1);")
            && fn1_dec.source.contains("var __afdec_sr2 = @reg(2);")
            && fn1_dec.source.contains("@reg(2) = __afdec_sr2;")
            && fn1_dec.source.contains("@reg(1) = __afdec_sr1;")
            && fn1_dec.source.contains("else if (@reg(1) == 2)"),
        "expected clean saved-register prologue/epilogue and `else if` in:\n{}",
        fn1_dec.source
    );

    // Multi-exit Flash MX 6 function where a nested `if (pickup)` inside a sequential block
    // jumps directly to the shared trailing register-restore epilogue (must emit restore + `return;`
    // inside the early-exit branch AND still emit the trailing restore at the end of the function).
    // Bytecode layout: `if (@reg(1) == 1) { if (@reg(2) == 9) Jump(epilogue); @reg(2) = 11; } @reg(2) = 22; epilogue:`
    let inner_after_pickup = encode_actions(&[
        Action::Push(vec![PushValue::Int(11)]),
        Action::StoreRegister(2),
        Action::Pop,
    ])
    .unwrap();
    let after_outer_if = encode_actions(&[
        Action::Push(vec![PushValue::Int(22)]),
        Action::StoreRegister(2),
        Action::Pop,
    ])
    .unwrap();
    let jump_to_epilogue = encode_actions(&[Action::Jump(
        (inner_after_pickup.len() + after_outer_if.len()) as i16,
    )])
    .unwrap();
    let inner_if_check = encode_actions(&[
        Action::Push(vec![PushValue::Register(2), PushValue::Int(9)]),
        Action::Equals2,
        Action::Not,
        Action::If(jump_to_epilogue.len() as i16),
    ])
    .unwrap();
    let outer_then_len = inner_if_check.len() + jump_to_epilogue.len() + inner_after_pickup.len();
    let outer_if_check = encode_actions(&[
        Action::Push(vec![PushValue::Register(1), PushValue::Int(1)]),
        Action::Equals2,
        Action::Not,
        Action::If(outer_then_len as i16),
    ])
    .unwrap();
    let mut fn2_code = Vec::new();
    fn2_code.extend_from_slice(&head_bytes);
    fn2_code.extend_from_slice(&outer_if_check);
    fn2_code.extend_from_slice(&inner_if_check);
    fn2_code.extend_from_slice(&jump_to_epilogue);
    fn2_code.extend_from_slice(&inner_after_pickup);
    fn2_code.extend_from_slice(&after_outer_if);
    fn2_code.extend_from_slice(&tail_epilogue);
    let mut fn2_wrap = Vec::new();
    afdec_avm1::encode_action(
        &Action::DefineFunction {
            name: Avm1String::from_utf8("f_Mx6NestedEarlyReturn"),
            params: vec![Avm1String::from_utf8("arg")],
            code_size: fn2_code.len() as u16,
        },
        &mut fn2_wrap,
    )
    .unwrap();
    fn2_wrap.extend_from_slice(&fn2_code);
    fn2_wrap.push(0x00);

    let fn2_dec = decompile_actions(&fn2_wrap, 6);
    assert_eq!(fn2_dec.raw_block_count, 0, "got:\n{}", fn2_dec.source);
    let restore_occurrences = fn2_dec.source.matches("@reg(1) = __afdec_sr1;").count();
    assert_eq!(
        restore_occurrences, 2,
        "expected restore at BOTH early-exit return and function end, got:\n{}",
        fn2_dec.source
    );
    assert!(
        fn2_dec.source.contains("return;"),
        "expected `return;` after nested early-exit restore, got:\n{}",
        fn2_dec.source
    );

    // `for (i = min; i <= max; i = i + 1)` with nested early `continue;` jumping across a sibling
    // statement (`f_HitWallGroup` geometry) must preserve `i = i + 1` in `for (; i <= max; i = i + 1)`
    // rather than consuming the shared step block inside the early `continue` branch!
    let for_src = r#"
        function f_HitLoop(vert, diag, min_i, max_i) {
            i = min_i;
            for (; i <= max_i; i = i + 1) {
                if (vert) {
                    if (diag) {
                        hit = 1;
                        continue;
                    }
                    check_a();
                }
                check_b();
            }
            return hit;
        }
    "#;
    let for_compiled = compile_as2_source(
        for_src,
        CompileOptions {
            swf_version: 6,
            use_constant_pool: false,
            ..CompileOptions::default()
        },
        &uri,
    )
    .unwrap();
    let for_dec = decompile_actions(&for_compiled.bytes, 6);
    assert_eq!(for_dec.raw_block_count, 0, "got:\n{}", for_dec.source);
    assert!(
        for_dec
            .source
            .contains("for (; i <= max_i; i = i + 1)")
            && for_dec.source.contains("continue;")
            && for_dec.source.contains("check_a();")
            && for_dec.source.contains("check_b();"),
        "expected `for (; i <= max_i; i = i + 1)` with `continue;` and intact post-if body, got:\n{}",
        for_dec.source
    );
    let for_recompiled = compile_as2_source(
        &for_dec.source,
        CompileOptions {
            swf_version: 6,
            use_constant_pool: false,
            ..CompileOptions::default()
        },
        &uri,
    )
    .unwrap();
    let for_redec = decompile_actions(&for_recompiled.bytes, 6);
    assert_eq!(
        for_dec.source, for_redec.source,
        "idempotent for-loop roundtrip failed:\nLEFT:\n{}\nRIGHT:\n{}",
        for_dec.source, for_redec.source
    );
}
