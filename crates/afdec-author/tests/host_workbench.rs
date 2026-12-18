//! End-to-end integration tests for FlashAIMaster workbench host primitives (`host_bundle`,
//! `mark_abc_method_entries`, `prepare_host_swf`, `export_host_bundle`, and `combine_multi_swf`).

use afdec_author::{
    combine_multi_swf, export_host_bundle, prepare_host_swf, AuthorSourceUnit, AuthorVmKind,
    CombineSwfItem, HostCombineSwfRequest, HostExportBundleRequest, HostPrepareSwfRequest,
    HostStartupPatch, MovieBuildSpec, MovieBuilder,
};
use afdec_graph::{WorkspaceGraph, WorkspaceOpenOptions};
use serde_json::json;
use std::fs;

#[test]
fn prepare_and_export_avm2_bundle_with_fdb_markers_and_fam_meta_roundtrip() {
    let dir = std::env::temp_dir().join(format!("afdec_host_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let base_swf_path = dir.join("game.swf");
    let mut spec = MovieBuildSpec {
        alias: "game".to_owned(),
        vm: AuthorVmKind::Avm2,
        swf_version: 14,
        width_px: 640.0,
        height_px: 480.0,
        fps: 60.0,
        frame_count: 1,
        document_class: Some("MainGame".to_owned()),
        initial_sources: vec![AuthorSourceUnit {
            virtual_path: "MainGame.as".to_owned(),
            source: "package { import flash.display.Sprite; public class MainGame extends Sprite { private var hp:int = 100; public function MainGame() { super(); } public function damage(n:int):void { this.hp = this.hp - n; } } }".to_owned(),
        }],
        ..MovieBuildSpec::default()
    };
    let swf_bytes = MovieBuilder::build_swf_bytes(&spec).unwrap();
    fs::write(&base_swf_path, &swf_bytes).unwrap();

    let prep0 = prepare_host_swf(&HostPrepareSwfRequest {
        input_path: base_swf_path.display().to_string(),
        clean_out_path: None,
    })
    .unwrap();
    assert!(!prep0.stripped_fam_meta);
    assert!(prep0.is_as3);
    assert_eq!(prep0.stage_width_px, 640);
    assert_eq!(prep0.stage_height_px, 480);

    let ws = WorkspaceGraph::open_file(&base_swf_path, WorkspaceOpenOptions::default()).unwrap();

    // Exercise EventPhase, XMLSocket, Stage, Sprite, and dbgProbe in FamRT stand-in
    let rt_src = r#"
package {
    import flash.display.Sprite;
    import flash.events.Event;
    import flash.events.EventPhase;
    import flash.net.XMLSocket;
    public class FamRT extends Sprite {
        private var sock:XMLSocket;
        public function FamRT() {
            super();
            this.sock = new XMLSocket();
            addEventListener(Event.ADDED_TO_STAGE, onAdded);
        }
        private function onAdded(e:Event):void {
            if (e.eventPhase == EventPhase.AT_TARGET && !this.sock.connected) {
                return;
            }
        }
        public static function dbgProbe(target:*, rest:String):void {}
    }
}
"#;

    let live_out = dir.join("live.swf");
    let live_res = export_host_bundle(
        &ws,
        &HostExportBundleRequest {
            movie_alias: None,
            out_path: live_out.display().to_string(),
            live: true,
            bridge_port: Some(19555),
            enable_fdb: true,
            compress: false,
            rt_source: Some(rt_src.to_owned()),
            startup_patches: vec![HostStartupPatch {
                title: "God mode".to_owned(),
                code: "var g:MainGame = root as MainGame; if (g != null) { g.damage(0); }".to_owned(),
            }],
            fam_meta_extra: Some(json!({ "surgeries": [{ "id": 1, "title": "Init HP" }] })),
        },
    )
    .unwrap();
    assert!(live_res.fdb_marked_bodies >= 4);
    assert_eq!(live_res.generated_tags, 6); // DefineSprite, fam, famcfg, famp1, SymbolClass, PlaceObject2

    // Reopening the saved/live SWF via `prepare_host_swf` must strip FAM_META + generated tags cleanly!
    let mod_out = dir.join("game.mod.swf");
    let _ = export_host_bundle(
        &ws,
        &HostExportBundleRequest {
            movie_alias: None,
            out_path: mod_out.display().to_string(),
            live: false,
            bridge_port: None,
            enable_fdb: false,
            compress: true,
            rt_source: Some(rt_src.to_owned()),
            startup_patches: vec![HostStartupPatch {
                title: "God mode".to_owned(),
                code: "var g:MainGame = root as MainGame;".to_owned(),
            }],
            fam_meta_extra: Some(json!({ "surgeries": [{ "id": 2, "title": "Direct edit" }] })),
        },
    )
    .unwrap();

    let stripped_out = dir.join("stripped.swf");
    let prep1 = prepare_host_swf(&HostPrepareSwfRequest {
        input_path: mod_out.display().to_string(),
        clean_out_path: Some(stripped_out.display().to_string()),
    })
    .unwrap();
    assert!(prep1.stripped_fam_meta);
    assert_eq!(prep1.fws_sha1, prep0.fws_sha1, "stripped SWF must match original clean FWS SHA-1");
    let meta = prep1.fam_meta.unwrap();
    assert_eq!(meta["patches"][0]["title"], "God mode");
    assert_eq!(meta["surgeries"][0]["title"], "Direct edit");

    // Combine AVM2 entry (using Loader) + child SWF
    spec.alias = "entry".to_owned();
    spec.document_class = Some("EntryDoc".to_owned());
    spec.initial_sources = vec![AuthorSourceUnit {
        virtual_path: "EntryDoc.as".to_owned(),
        source: "package { import flash.display.Sprite; import flash.display.Loader; import flash.net.URLRequest; public class EntryDoc extends Sprite { public function EntryDoc() { var l:Loader = new Loader(); l.load(new URLRequest(\"sub/child.swf\")); addChild(l); } } }".to_owned(),
    }];
    let entry_path = dir.join("entry.swf");
    fs::write(&entry_path, &MovieBuilder::build_swf_bytes(&spec).unwrap()).unwrap();

    let loader_tpl = r#"
package {
    import flash.display.Loader;
    import flash.net.URLRequest;
    import flash.system.LoaderContext;
    import flash.utils.ByteArray;
    import flash.utils.getDefinitionByName;
    public class FamLoader__N__ extends Loader {
        public function FamLoader__N__() { super(); }
        public static function find(url:String):ByteArray {
            var c:Class = getDefinitionByName("FamData") as Class;
            return c["find"](url) as ByteArray;
        }
        override public function load(request:URLRequest, context:LoaderContext = null):void {
            var b:ByteArray = request != null ? find(request.url) : null;
            if (b != null) { super.loadBytes(b, context); return; }
            super.load(request, context);
        }
    }
}
"#;
    let urlloader_tpl = r#"
package {
    import flash.net.URLLoader;
    import flash.net.URLRequest;
    import flash.utils.ByteArray;
    public class FamURLLoader__N__ extends URLLoader {
        public function FamURLLoader__N__(req:URLRequest = null) { super(req); }
        override public function load(request:URLRequest):void {
            var b:ByteArray = request != null ? FamLoader__N__.find(request.url) : null;
            if (b == null) { super.load(request); }
        }
    }
}
"#;
    let combined_out = dir.join("entry.combined.swf");
    let comb = combine_multi_swf(&HostCombineSwfRequest {
        entry_path: entry_path.display().to_string(),
        items: vec![CombineSwfItem {
            path: base_swf_path.display().to_string(),
            rel: "sub/child.swf".to_owned(),
            aliases: vec!["levels/*.swf".to_owned()],
        }],
        out_path: combined_out.display().to_string(),
        fam_loader_template: Some(loader_tpl.to_owned()),
        fam_url_loader_template: Some(urlloader_tpl.to_owned()),
        pack_as2_template: None,
    })
    .unwrap();
    assert!(comb.is_as3);
    assert_eq!(comb.embedded, 1);
    assert!(comb.hooks >= 1);

    let _ = fs::remove_dir_all(&dir);
}
