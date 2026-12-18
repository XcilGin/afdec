//! Hard acceptance & commercial-host benchmark suite for `crates/afdec-author`
//! (`MovieBuilder` + `PatchCompiler`).

use afdec_author::{
    AuthorCompression, AuthorError, AuthorSourceUnit, AuthorVmKind, MovieBuildSpec, MovieBuilder,
    PatchCompileRequest, PatchCompiler, PatchSourceFile,
};
use afdec_avm2::verify::verify_abc;
use afdec_avm2::{extract_abcs_from_swf, BuiltinCatalog, ClassHierarchyProvider, ResolvedClassId};
use afdec_core::{MovieId, Rgb};
use afdec_graph::{DomainMemberKind, WorkspaceGraph, WorkspaceOpenOptions};
use afdec_swf::{parse_swf, verify_container};
use std::path::PathBuf;

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

#[test]
fn movie_builder_avm2_and_avm1_blank_and_seeded_roundtrip() {
    // 1. Blank AVM2 movie (verifies script_count >= 1 invariant)
    let blank_avm2_spec = MovieBuildSpec::avm2(640.0, 480.0, 60.0);
    let blank_bytes = MovieBuilder::build_swf_bytes(&blank_avm2_spec).expect("blank avm2");
    let container = parse_swf(&blank_bytes).expect("reparse blank avm2");
    assert!(verify_container(&container, "main").ok);
    let abcs = extract_abcs_from_swf(&container).expect("extract blank abc");
    assert_eq!(abcs.len(), 1);
    assert!(
        !abcs[0].scripts.is_empty(),
        "blank AVM2 DoABC2 must satisfy avmplus script_count >= 1"
    );
    assert!(verify_abc(&abcs[0], None, "main").ok);

    // 2. Seeded AVM2 movie with auto-synthesized document_class + custom helper class
    let mut seeded_avm2 = MovieBuildSpec::avm2(800.0, 600.0, 30.0);
    seeded_avm2.bg_color = Rgb::new(0x18, 0x20, 0x30);
    seeded_avm2.document_class = Some("app.MainStage".to_owned());
    seeded_avm2.initial_sources.push(AuthorSourceUnit {
        virtual_path: "app/Helper.as".to_owned(),
        source: r#"
            package app {
                import flash.display.Sprite;
                import flash.events.Event;
                import flash.utils.ByteArray;
                public class Helper extends Sprite {
                    public var score:int = 10;
                    public function Helper() {
                        super();
                        this.x = 12.5;
                        this.addEventListener(Event.ENTER_FRAME, this.onTick);
                    }
                    public function onTick(e:Event):void {
                        var buf:ByteArray = new ByteArray();
                        buf.writeInt(this.score);
                        this.score = this.score + 1;
                    }
                }
            }
        "#
        .to_owned(),
    });
    let movie = MovieBuilder::build_movie(MovieId(0), &seeded_avm2).expect("seeded avm2 movie");
    assert_eq!(
        movie.as3_symbol_bindings.get(&afdec_core::CharacterId::STAGE).map(String::as_str),
        Some("app.MainStage")
    );
    assert!(movie.find_as3_class("app.MainStage").is_some());
    assert!(movie.find_as3_class("app.Helper").is_some());

    // 3. Blank and seeded AVM1 movie
    let mut seeded_avm1 = MovieBuildSpec::avm1(550.0, 400.0, 24.0);
    seeded_avm1.initial_sources.push(AuthorSourceUnit {
        virtual_path: "frame1.as".to_owned(),
        source: "var score = 100; score += 25; stop();".to_owned(),
    });
    let avm1_movie = MovieBuilder::build_movie(MovieId(0), &seeded_avm1).expect("seeded avm1");
    assert!(!avm1_movie.as2_units.is_empty());
    assert!(verify_container(&avm1_movie.container, "main").ok);
}

#[test]
fn patch_compiler_static_disambiguation_and_negative_type_checks() {
    // Build a synthetic host workspace with a sealed host class + read-only const + final class
    let mut host_spec = MovieBuildSpec::avm2(800.0, 600.0, 60.0);
    host_spec.alias = "host_game".to_owned();
    host_spec.document_class = Some("game.GameRoot".to_owned());
    host_spec.initial_sources.push(AuthorSourceUnit {
        virtual_path: "game/Hero.as".to_owned(),
        source: r#"
            package game {
                import flash.display.Sprite;
                public class Hero extends Sprite {
                    public var hp:int = 100;
                    public const MAX_HP:int = 999;
                    public static var instance:Hero;
                    public function Hero() {
                        super();
                    }
                    public function heal(amount:int, clamp:Boolean = true):int {
                        this.hp = this.hp + amount;
                        return this.hp;
                    }
                }
            }
        "#
        .to_owned(),
    });
    host_spec.initial_sources.push(AuthorSourceUnit {
        virtual_path: "game/SealedConfig.as".to_owned(),
        source: r#"
            package game {
                public final class SealedConfig {
                    public static const VERSION:String = "1.0";
                    public function SealedConfig() {}
                }
            }
        "#
        .to_owned(),
    });
    let host_ws = MovieBuilder::build_workspace(afdec_core::WorkspaceId(1), &host_spec)
        .expect("build host workspace");

    // Verify BuiltinCatalog + ApplicationDomainIndex wiring directly
    let sprite_id = ResolvedClassId::new("flash.display", "Sprite");
    assert!(BuiltinCatalog::global().has_class(&sprite_id));
    let add_child = host_ws
        .app_domains
        .resolve_member(&ResolvedClassId::new("game", "Hero"), "addChild", false)
        .expect("Hero inherits DisplayObjectContainer.addChild");
    assert_eq!(add_child.primary_sig.min_args, 1);

    // 1. Positive multi-file Patch SWF referencing host Hero + Flash Sprite/KeyboardEvent
    let req_ok = PatchCompileRequest {
        vm: AuthorVmKind::Avm2,
        sources: vec![
            PatchSourceFile {
                virtual_path: "patch/Utils.as".to_owned(),
                source: r#"
                    package patch {
                        import game.Hero;
                        public class Utils {
                            public static function boostHero(h:Hero):int {
                                return h.heal(50);
                            }
                        }
                    }
                "#
                .to_owned(),
            },
            PatchSourceFile {
                virtual_path: "patch/HotkeyMod.as".to_owned(),
                source: r#"
                    package patch {
                        import flash.display.Sprite;
                        import flash.events.KeyboardEvent;
                        import flash.ui.Keyboard;
                        import game.Hero;
                        public class HotkeyMod extends Sprite {
                            public function HotkeyMod() {
                                super();
                            }
                            public function attach(target:Sprite):void {
                                target.addEventListener(KeyboardEvent.KEY_DOWN, this.onKey);
                            }
                            private function onKey(e:KeyboardEvent):void {
                                if (e.keyCode == Keyboard.F1 && Hero.instance != null) {
                                    Utils.boostHero(Hero.instance);
                                    Hero.instance.hp = Hero.instance.MAX_HP;
                                }
                            }
                        }
                    }
                "#
                .to_owned(),
            },
        ],
        entry_class: Some("patch.HotkeyMod".to_owned()),
        swf_version: 14,
        compression: AuthorCompression::Zlib,
        target_movie: Some("host_game".to_owned()),
        abc_name: Some("hotkey_patch".to_owned()),
    };

    let out = PatchCompiler::compile_patch_swf(&req_ok, Some(&host_ws))
        .expect("valid host-linked patch must compile and verify");
    assert!(out.verify_report.ok);
    assert_eq!(out.compiled_classes.len(), 2);
    assert!(out.compiled_classes.contains(&"patch.HotkeyMod".to_owned()));
    let reparsed = parse_swf(&out.swf_bytes).expect("reparse patch swf");
    assert!(verify_container(&reparsed, "hotkey_patch").ok);

    // 2. Negative: undefined property on sealed host class `Hero`
    let req_bad_prop = PatchCompileRequest::avm2_single(
        "patch/BadProp.as",
        r#"
            package patch {
                import game.Hero;
                public class BadProp {
                    public function run(h:Hero):int {
                        return h.nonExistentGoldField;
                    }
                }
            }
        "#,
        Some("patch.BadProp".to_owned()),
    );
    let err = PatchCompiler::compile_patch_swf(&req_bad_prop, Some(&host_ws))
        .expect_err("undefined field on sealed host class must be rejected");
    assert!(matches!(err, AuthorError::As3Dialect(_)), "got {err:?}");

    // 3. Negative: writing to read-only `const` field `Hero.MAX_HP`
    let req_readonly = PatchCompileRequest::avm2_single(
        "patch/BadConstWrite.as",
        r#"
            package patch {
                import game.Hero;
                public class BadConstWrite {
                    public function run(h:Hero):void {
                        h.MAX_HP = 1234;
                    }
                }
            }
        "#,
        Some("patch.BadConstWrite".to_owned()),
    );
    assert!(
        PatchCompiler::compile_patch_swf(&req_readonly, Some(&host_ws)).is_err(),
        "writing to const field must be rejected"
    );

    // 4. Negative: wrong arity on host method `Hero.heal(amount, clamp=true)` (3 args > max 2)
    let req_arity = PatchCompileRequest::avm2_single(
        "patch/BadArity.as",
        r#"
            package patch {
                import game.Hero;
                public class BadArity {
                    public function run(h:Hero):void {
                        h.heal(1, true, 999);
                    }
                }
            }
        "#,
        Some("patch.BadArity".to_owned()),
    );
    assert!(
        PatchCompiler::compile_patch_swf(&req_arity, Some(&host_ws)).is_err(),
        "wrong method arity must be rejected"
    );

    // 5. Negative: extending `final` host class `SealedConfig`
    let req_final = PatchCompileRequest::avm2_single(
        "patch/BadFinal.as",
        r#"
            package patch {
                import game.SealedConfig;
                public class BadFinal extends SealedConfig {
                    public function BadFinal() { super(); }
                }
            }
        "#,
        Some("patch.BadFinal".to_owned()),
    );
    assert!(
        PatchCompiler::compile_patch_swf(&req_final, Some(&host_ws)).is_err(),
        "extending final host class must be rejected"
    );

    // 6. Positive AVM1 Patch SWF
    let req_avm1 = PatchCompileRequest::avm1_single(
        "patch/hook.as",
        r#"
            var bonus = 500;
            _root.gold = _root.gold + bonus;
        "#,
    );
    let avm1_out = PatchCompiler::compile_patch_swf(&req_avm1, None).expect("avm1 patch");
    assert!(avm1_out.verify_report.ok);
    let reparsed_avm1 = parse_swf(&avm1_out.swf_bytes).expect("reparse avm1 patch");
    assert!(verify_container(&reparsed_avm1, "avm1_patch").ok);
}

#[test]
fn real_commercial_host_patch_compiler_sub_5ms_gate() {
    let Some(corpus_dir) = resolve_corpus_dir() else {
        eprintln!(
            "[author_and_corpus_patch] Skipping commercial host benchmark: AFDEC_CORPUS_DIR not present"
        );
        return;
    };

    // Pick a real commercial AS3 game SWF (strictly read-only!)
    let mut chosen_swf = None;
    for candidate in [
        "超时空战士.swf",
        "传动DNF.swf",
        "3D曲道赛车.swf",
        "魔域.swf",
        "雷炎之怒1.1无敌版.swf",
    ] {
        let p = corpus_dir.join(candidate);
        if p.is_file() {
            chosen_swf = Some(p);
            break;
        }
    }
    let Some(swf_path) = chosen_swf else {
        eprintln!(
            "[author_and_corpus_patch] Skipping: no matching AS3 host SWF in {}",
            corpus_dir.display()
        );
        return;
    };
    let host_ws = WorkspaceGraph::open_file(&swf_path, WorkspaceOpenOptions::default())
        .expect("read-only open real commercial AS3 host");
    assert!(
        host_ws.app_domains.class_count() > 0,
        "commercial AS3 host `{}` must contain indexed classes",
        swf_path.display()
    );

    struct PickedHostClass {
        pkg: String,
        cls: String,
        field: Option<String>,
        method: Option<String>,
    }

    // Select a real non-private, non-interface class from the commercial host (prefer one with a public method or field)
    let mut picked: Option<PickedHostClass> = None;
    for entry in host_ws.app_domains.all_classes() {
        if entry.class_id.private_discriminator.is_some()
            || entry.is_interface
            || entry.is_final
            || entry.class_id.name.is_empty()
            || !entry
                .class_id
                .name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
            || !entry
                .class_id
                .ns_uri
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        {
            continue;
        }
        let pub_field = entry.instance_members.values().flatten().find(|s| {
            s.ns_uri.is_empty()
                && matches!(s.kind, DomainMemberKind::Slot | DomainMemberKind::Getter)
                && s.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        });
        let pub_zero_arg_method = entry.instance_members.values().flatten().find(|s| {
            s.ns_uri.is_empty()
                && s.kind == DomainMemberKind::Method
                && s.min_args == 0
                && s.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        });
        if pub_field.is_some() || pub_zero_arg_method.is_some() {
            picked = Some(PickedHostClass {
                pkg: entry.class_id.ns_uri.as_ref().to_owned(),
                cls: entry.class_id.name.as_ref().to_owned(),
                field: pub_field.map(|f| f.name.clone()),
                method: pub_zero_arg_method.map(|m| m.name.clone()),
            });
            break;
        }
    }
    let PickedHostClass {
        pkg: host_pkg,
        cls: host_cls,
        field: host_field,
        method: host_method,
    } = picked.expect("expected a real inspectable public AS3 class in commercial host");

    let import_line = if host_pkg.is_empty() {
        String::new()
    } else {
        format!("import {host_pkg}.{host_cls};")
    };
    let mut body_ops = String::new();
    if let Some(ref f) = host_field {
        body_ops.push_str(&format!("var _v:* = this.target.{f};\n"));
    }
    if let Some(ref m) = host_method {
        body_ops.push_str(&format!("this.target.{m}();\n"));
    }

    let patch_src = format!(
        r#"
        package afdec_hotpatch {{
            import flash.display.Sprite;
            import flash.events.KeyboardEvent;
            import flash.ui.Keyboard;
            {import_line}
            public class CommercialHotkeyPatch extends Sprite {{
                public var target:{host_cls};
                public var enabled:Boolean = true;
                public function CommercialHotkeyPatch() {{
                    super();
                }}
                public function install(hostTarget:{host_cls}):void {{
                    this.target = hostTarget;
                    if (this.stage != null) {{
                        this.stage.addEventListener(KeyboardEvent.KEY_DOWN, this.onKeyDown);
                    }}
                }}
                private function onKeyDown(e:KeyboardEvent):void {{
                    if (this.enabled && e.keyCode == Keyboard.F2 && this.target != null) {{
                        {body_ops}
                    }}
                }}
            }}
        }}
        "#
    );

    let req = PatchCompileRequest {
        vm: AuthorVmKind::Avm2,
        sources: vec![PatchSourceFile {
            virtual_path: "afdec_hotpatch/CommercialHotkeyPatch.as".to_owned(),
            source: patch_src,
        }],
        entry_class: Some("afdec_hotpatch.CommercialHotkeyPatch".to_owned()),
        swf_version: 14,
        compression: AuthorCompression::None,
        target_movie: None,
        abc_name: Some("commercial_hotkey_patch".to_owned()),
    };

    // Warm up OnceLock BuiltinCatalog on first call
    let warm = PatchCompiler::compile_patch_swf(&req, Some(&host_ws))
        .expect("commercial host patch compile (warm)");
    assert!(warm.verify_report.ok);

    // Measure hot single compile + static verify + SWF emit latency
    let hot = PatchCompiler::compile_patch_swf(&req, Some(&host_ws))
        .expect("commercial host patch compile (hot)");
    assert!(hot.verify_report.ok);
    assert_eq!(
        hot.compiled_classes,
        vec!["afdec_hotpatch.CommercialHotkeyPatch".to_owned()]
    );

    // Re-parse emitted Patch SWF and independently verify both SWF container and AVM2 ABC
    let reparsed = parse_swf(&hot.swf_bytes).expect("reparse commercial patch swf");
    assert!(verify_container(&reparsed, "commercial_hotkey_patch").ok);
    let patch_abcs = extract_abcs_from_swf(&reparsed).expect("extract commercial patch abc");
    assert_eq!(patch_abcs.len(), 1);
    assert!(
        verify_abc(&patch_abcs[0], Some(host_ws.app_domains.as_ref()), "commercial_hotkey_patch").ok
    );

    eprintln!(
        "[PatchCompiler Commercial Gate] host={} ({} classes), target={}.{}, hot compile+verify+emit = {:.3} ms ({} us), swf_bytes = {}B",
        swf_path.file_name().unwrap().to_string_lossy(),
        host_ws.app_domains.class_count(),
        host_pkg,
        host_cls,
        hot.compile_and_verify_ms,
        hot.compile_and_verify_us,
        hot.swf_bytes.len(),
    );
    assert!(
        hot.compile_and_verify_ms < 5.0,
        "HOT PatchCompiler latency {:.3} ms exceeded < 5.0 ms hard gate!",
        hot.compile_and_verify_ms
    );
}

#[test]
fn red_team_symbol_class_0_contract_and_sinit_self_bootstrap() {
    use afdec_avm2::op::{decode_instructions, Avm2Op};
    use afdec_swf::{tag_code, TagPayload, TypedTag};

    // 1. Plain Object-subclass utility `entry_class` (in reverse file order `[Bootstrap.as, Helper.as]`):
    // MUST NOT emit `SymbolClass(0)` (which crashes Flash Player 32 with Error #2023),
    // MUST emit `DoABC2.flags == 0` (eager), order `Helper` script before `Bootstrap`,
    // and inject `ConstructProp(Bootstrap, 0)` at the end of `Bootstrap`'s `sinit`!
    let req_utility_entry = PatchCompileRequest {
        vm: AuthorVmKind::Avm2,
        sources: vec![
            PatchSourceFile {
                virtual_path: "patch/Bootstrap.as".to_owned(),
                source: r#"
                    package patch {
                        public class Bootstrap {
                            public static var booted:Boolean = false;
                            public function Bootstrap() {
                                Bootstrap.booted = Helper.ping() == 42;
                            }
                        }
                    }
                "#
                .to_owned(),
            },
            PatchSourceFile {
                virtual_path: "patch/Helper.as".to_owned(),
                source: r#"
                    package patch {
                        public class Helper {
                            public static function ping():int {
                                return 42;
                            }
                        }
                    }
                "#
                .to_owned(),
            },
        ],
        entry_class: Some("patch.Bootstrap".to_owned()),
        swf_version: 14,
        compression: AuthorCompression::None,
        target_movie: None,
        abc_name: Some("utility_bootstrap".to_owned()),
    };

    let out_util = PatchCompiler::compile_patch_swf(&req_utility_entry, None)
        .expect("non-Sprite utility entry_class must self-bootstrap via eager sinit");
    assert!(out_util.verify_report.ok);
    let container = parse_swf(&out_util.swf_bytes).expect("reparse utility patch swf");
    assert!(verify_container(&container, "utility_bootstrap").ok);

    // Slot 0 MUST be FileAttributes(action_script_3 = true)
    assert_eq!(container.tags[0].code, tag_code::FILE_ATTRIBUTES);
    if let TagPayload::Parsed(ref t) = container.tags[0].payload {
        if let TypedTag::FileAttributes(ref fa) = **t {
            assert!(fa.action_script_3);
        } else {
            panic!("expected FileAttributes");
        }
    }
    // MUST NOT contain any SymbolClass(0) tag!
    assert!(
        !container
            .tags
            .iter()
            .any(|s| s.code == tag_code::SYMBOL_CLASS),
        "non-Sprite entry_class must NOT emit SymbolClass(0) (#2023 prevention)"
    );
    // DoABC2 MUST have flags == 0 (eager script execution on Loader.loadBytes)
    let do_abc_flags = container
        .tags
        .iter()
        .find_map(|s| match &s.payload {
            TagPayload::Parsed(t) => match &**t {
                TypedTag::DoAbc2(d) => Some(d.flags),
                _ => None,
            },
            _ => None,
        })
        .expect("DoABC2 tag");
    assert_eq!(do_abc_flags, 0, "eager DoABC2.flags == 0 required");
    // Trailing ShowFrame + End
    let n = container.tags.len();
    assert_eq!(container.tags[n - 2].code, tag_code::SHOW_FRAME);
    assert_eq!(container.tags[n - 1].code, tag_code::END);

    // Inspect ABC: Helper script must precede Bootstrap script, and Bootstrap's sinit must ConstructProp!
    let abcs = extract_abcs_from_swf(&container).expect("extract utility abc");
    assert_eq!(abcs.len(), 1);
    let abc = &abcs[0];
    assert!(verify_abc(abc, None, "utility_bootstrap").ok);
    assert_eq!(abc.scripts.len(), 2);
    let last_sinit = abc.scripts.last().unwrap().init;
    let (_, sinit_body) = abc.body_for_method(last_sinit).expect("last sinit body");
    let ops: Vec<Avm2Op> = decode_instructions(sinit_body.code_bytes(&abc.backing_bytes))
        .unwrap()
        .into_iter()
        .map(|d| d.op)
        .collect();
    assert!(
        ops.iter()
            .any(|op| matches!(op, Avm2Op::ConstructProp { arg_count: 0, .. })),
        "Bootstrap sinit must self-instantiate via ConstructProp(0), got {ops:?}"
    );

    // 2. Reject interface or >0 required-arg constructor as `entry_class`
    let req_iface_entry = PatchCompileRequest::avm2_single(
        "patch/IHook.as",
        "package patch { public interface IHook { function go():void; } }",
        Some("patch.IHook".to_owned()),
    );
    assert!(matches!(
        PatchCompiler::compile_patch_swf(&req_iface_entry, None),
        Err(AuthorError::InvalidSpec(_))
    ));

    let req_reqarg_entry = PatchCompileRequest::avm2_single(
        "patch/NeedsArgs.as",
        "package patch { public class NeedsArgs { public function NeedsArgs(x:int) {} } }",
        Some("patch.NeedsArgs".to_owned()),
    );
    assert!(matches!(
        PatchCompiler::compile_patch_swf(&req_reqarg_entry, None),
        Err(AuthorError::InvalidSpec(_))
    ));

    // 3. MovieBuilder MUST reject user-supplied root `document_class` that does NOT inherit from Sprite (#2023)
    let mut bad_doc_spec = MovieBuildSpec::avm2(400.0, 300.0, 60.0);
    bad_doc_spec.document_class = Some("app.PlainObjectRoot".to_owned());
    bad_doc_spec.initial_sources.push(AuthorSourceUnit {
        virtual_path: "app/PlainObjectRoot.as".to_owned(),
        source: "package app { public class PlainObjectRoot { public function PlainObjectRoot() {} } }"
            .to_owned(),
    });
    match MovieBuilder::build_movie(MovieId(0), &bad_doc_spec) {
        Err(AuthorError::VerificationFailed { report }) => {
            assert!(
                report
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "SWF_INVALID_DOCUMENT_CLASS"),
                "expected SWF_INVALID_DOCUMENT_CLASS (#2023), got {:?}",
                report.diagnostics
            );
        }
        other => panic!("expected VerificationFailed(#2023), got {other:?}"),
    }

    // 4. AVM1 SWF 4 (no FileAttributes, no ConstantPool) vs SWF 8 (FileAttributes(AS3=false) at slot 0 + ConstantPool)
    let mut req_avm1_v4 = PatchCompileRequest::avm1_single("p.as", "var x = 10; _root.hp = x + 5;");
    req_avm1_v4.swf_version = 4;
    let out_v4 = PatchCompiler::compile_patch_swf(&req_avm1_v4, None).expect("avm1 swf4 patch");
    let c_v4 = parse_swf(&out_v4.swf_bytes).unwrap();
    assert_eq!(c_v4.header.version, 4);
    assert_ne!(c_v4.tags[0].code, tag_code::FILE_ATTRIBUTES);
    assert!(verify_container(&c_v4, "swf4").ok);

    let mut req_avm1_bad_entry = req_avm1_v4.clone();
    req_avm1_bad_entry.entry_class = Some("Nope".to_owned());
    assert!(matches!(
        PatchCompiler::compile_patch_swf(&req_avm1_bad_entry, None),
        Err(AuthorError::InvalidSpec(_))
    ));
}

#[test]
fn red_team_cross_swf_multilevel_inheritance_newclass_scope_depths() {
    use afdec_avm2::lift::extract_qname_parts;
    use afdec_avm2::op::{decode_instructions, Avm2Op};
    use afdec_swf::TagPayload;

    // Host workspace with 2-level Sprite subclass chain:
    // Object -> EventDispatcher -> DisplayObject -> InteractiveObject -> DisplayObjectContainer -> Sprite -> BasePanel -> HostDialog
    let mut host_spec = MovieBuildSpec::avm2(800.0, 600.0, 60.0);
    host_spec.alias = "host_ui".to_owned();
    host_spec.document_class = Some("host.ui.HostRoot".to_owned());
    // Deliberately pass child `HostDialog` BEFORE base `BasePanel` to test MovieBuilder topological unit sorting too!
    host_spec.initial_sources.push(AuthorSourceUnit {
        virtual_path: "host/ui/HostDialog.as".to_owned(),
        source: r#"
            package host.ui {
                public class HostDialog extends BasePanel {
                    public var dialogId:int = 7;
                    public function HostDialog() { super(); }
                    protected function onDialogReady():int { return this.dialogId + 100; }
                }
            }
        "#
        .to_owned(),
    });
    host_spec.initial_sources.push(AuthorSourceUnit {
        virtual_path: "host/ui/BasePanel.as".to_owned(),
        source: r#"
            package host.ui {
                import flash.display.Sprite;
                public class BasePanel extends Sprite {
                    public var panelScale:Number = 1.0;
                    public function BasePanel() { super(); }
                }
            }
        "#
        .to_owned(),
    });
    let host_ws =
        MovieBuilder::build_workspace(afdec_core::WorkspaceId(9), &host_spec).expect("build host");

    // Patch SWF with reverse-ordered units + wildcard import + intra-patch base class + new interface:
    // MyPatchPanel -> PatchDialogBase -> HostDialog -> BasePanel -> Sprite -> DisplayObjectContainer -> InteractiveObject -> DisplayObject -> EventDispatcher -> Object
    // Ancestor count (`super_depth`) for MyPatchPanel = 9!
    // Canonical Adobe `mxmlc` / `avmplus` scope depths:
    //   sinit: init_scope_depth = 1, max_scope_depth = 2 + 9 = 11 (10 PushScopes: global + 9 ancestors; 9 PopScopes)
    //   cinit: init_scope_depth = 2 + 9 = 11, max_scope_depth = 12
    //   iinit & instance methods: init_scope_depth = 3 + 9 = 12, max_scope_depth >= 13
    let req = PatchCompileRequest {
        vm: AuthorVmKind::Avm2,
        sources: vec![
            PatchSourceFile {
                virtual_path: "patch/ui/MyPatchPanel.as".to_owned(),
                source: r#"
                    package patch.ui {
                        public class MyPatchPanel extends PatchDialogBase implements IPatchWidget {
                            public function MyPatchPanel() {
                                super();
                            }
                            public function widgetCode():int {
                                return this.onDialogReady() + this.patchExtra;
                            }
                        }
                    }
                "#
                .to_owned(),
            },
            PatchSourceFile {
                virtual_path: "patch/ui/PatchDialogBase.as".to_owned(),
                source: r#"
                    package patch.ui {
                        import host.ui.*;
                        public class PatchDialogBase extends HostDialog {
                            protected var patchExtra:int = 23;
                            public function PatchDialogBase() {
                                super();
                            }
                        }
                    }
                "#
                .to_owned(),
            },
            PatchSourceFile {
                virtual_path: "patch/ui/IPatchWidget.as".to_owned(),
                source: r#"
                    package patch.ui {
                        public interface IPatchWidget {
                            function widgetCode():int;
                        }
                    }
                "#
                .to_owned(),
            },
        ],
        entry_class: Some("patch.ui.MyPatchPanel".to_owned()),
        swf_version: 14,
        compression: AuthorCompression::Zlib,
        target_movie: Some("host_ui".to_owned()),
        abc_name: Some("multilevel_patch".to_owned()),
    };

    let out = PatchCompiler::compile_patch_swf(&req, Some(&host_ws))
        .expect("multi-level cross-SWF + intra-patch inheritance must compile & verify");
    assert!(out.verify_report.ok);

    let container = parse_swf(&out.swf_bytes).expect("reparse multilevel patch");
    assert!(verify_container(&container, "multilevel_patch").ok);
    // Because MyPatchPanel inherits transitively from flash.display.Sprite, it MUST bind SymbolClass(0) with lazy DoABC2.flags == 1!
    assert!(
        container.tags.iter().any(|s| matches!(
            &s.payload,
            TagPayload::Parsed(t) if matches!(&**t, afdec_swf::TypedTag::SymbolClass(sc)
                if sc.symbols.iter().any(|e| e.id.0 == 0 && e.name.raw_bytes() == b"patch.ui.MyPatchPanel"))
        )),
        "Sprite-descendant entry_class must bind SymbolClass(0)"
    );

    let abcs = extract_abcs_from_swf(&container).expect("extract multilevel abc");
    let abc = &abcs[0];
    assert!(
        verify_abc(abc, Some(host_ws.app_domains.as_ref()), "multilevel_patch").ok,
        "strict avmplus verifier must pass on multi-level cross-SWF ABC"
    );

    let panel_cidx = abc
        .instances
        .iter()
        .position(|inst| extract_qname_parts(abc, inst.name).1.as_str() == "MyPatchPanel")
        .expect("MyPatchPanel class index");
    let (_, cinit_body) = abc
        .body_for_method(abc.classes[panel_cidx].cinit)
        .expect("MyPatchPanel cinit");
    let (_, iinit_body) = abc
        .body_for_method(abc.instances[panel_cidx].iinit)
        .expect("MyPatchPanel iinit");
    assert_eq!(
        cinit_body.init_scope_depth, 11,
        "cinit init_scope_depth must equal 2 + super_depth (2 + 9 = 11)"
    );
    assert_eq!(cinit_body.max_scope_depth, 12);
    assert_eq!(
        iinit_body.init_scope_depth, 12,
        "iinit init_scope_depth must equal 3 + super_depth (3 + 9 = 12)"
    );
    assert_eq!(iinit_body.max_scope_depth, 13);

    // Verify sinit pushes all 9 ancestors + global = 10 PushScopes and pops 9 ancestors around NewClass!
    let panel_sinit = abc
        .scripts
        .iter()
        .find_map(|sc| {
            sc.traits.iter().find_map(|tr| match tr.data {
                afdec_avm2::TraitData::Class { class_idx, .. }
                    if class_idx as usize == panel_cidx =>
                {
                    Some(sc.init)
                }
                _ => None,
            })
        })
        .expect("MyPatchPanel ScriptInfo.init");
    let (_, sinit_body) = abc.body_for_method(panel_sinit).unwrap();
    assert_eq!(sinit_body.init_scope_depth, 1);
    assert_eq!(sinit_body.max_scope_depth, 11);
    let sinit_ops: Vec<Avm2Op> = decode_instructions(sinit_body.code_bytes(&abc.backing_bytes))
        .unwrap()
        .into_iter()
        .map(|d| d.op)
        .collect();
    let push_scopes = sinit_ops
        .iter()
        .filter(|op| matches!(op, Avm2Op::PushScope))
        .count();
    let pop_scopes = sinit_ops
        .iter()
        .filter(|op| matches!(op, Avm2Op::PopScope))
        .count();
    assert_eq!(push_scopes, 10, "expected 1 global + 9 ancestor PushScopes");
    assert_eq!(pop_scopes, 9, "expected 9 ancestor PopScopes after newclass");
}
