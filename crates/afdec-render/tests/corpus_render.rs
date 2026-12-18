//! Real commercial AS2/AS3 game corpus headless render & `Afdec-VG` extraction gate test.
//!
//! **STRICT READ-ONLY POLICY**:
//! - Never writes, modifies, or deletes anything inside `AFDEC_CORPUS_DIR`.
//! - Temporary PNG roundtrip verification writes strictly inside a unique folder under
//!   `std::env::temp_dir()` and deletes it immediately via RAII `Drop` (even on panic).

use afdec_core::{CharacterId, SymbolSelector, SymbolTarget, SymbolUri};
use afdec_graph::{SymbolKind, WorkspaceGraph, WorkspaceOpenOptions};
use afdec_render::{
    decode_movie_bitmap, ButtonStateKind, DebugOverlayOptions, EmbeddedFontCache, HeadlessRenderer,
    MeasureBoundsRequest, RenderRequest, RenderTarget,
};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

fn resolve_corpus_dir() -> Option<PathBuf> {
    let raw = std::env::var_os("AFDEC_CORPUS_DIR")?;
    let p = PathBuf::from(raw);
    p.is_dir().then_some(p)
}

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn verify_png_bytes(bytes: &[u8], ctx: &str) -> (u32, u32, usize) {
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let mut reader = decoder
        .read_info()
        .unwrap_or_else(|e| panic!("{ctx}: invalid PNG header: {e}"));
    let buf_size = reader
        .output_buffer_size()
        .unwrap_or_else(|| panic!("{ctx}: PNG output_buffer_size failed"));
    let mut buf = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut buf)
        .unwrap_or_else(|e| panic!("{ctx}: PNG frame decode failed: {e}"));
    assert_eq!(info.color_type, png::ColorType::Rgba, "{ctx}: expected RGBA8");
    assert_eq!(info.bit_depth, png::BitDepth::Eight, "{ctx}: expected 8-bit");
    let raw = &buf[..info.buffer_size()];
    let non_empty = raw.chunks_exact(4).filter(|p| p[3] > 0).count();
    (info.width, info.height, non_empty)
}

#[test]
fn commercial_as2_as3_corpus_vg_extract_and_headless_render_gate() {
    let Some(corpus_dir) = resolve_corpus_dir() else {
        eprintln!("[corpus_render] Skipping: AFDEC_CORPUS_DIR not present");
        return;
    };
    let corpus_dir = corpus_dir.as_path();

    let tmp_guard = TempDirGuard::new("afdec_m4a_corpus_render");
    let mut renderer = HeadlessRenderer::new();
    assert!(
        renderer.system_fonts().face_count() > 0,
        "host must provide system fonts for CJK/Latin fallback"
    );

    let mut total_vg_extracted = 0usize;
    let mut total_renders = 0usize;
    let mut total_render_ms = 0.0f64;
    let mut total_non_empty_renders = 0usize;
    let mut sample_png_written = false;

    // ------------------------------------------------------------------------
    // Part A: Multi-SWF commercial AS2 RPG (`金庸群侠传3加强版`: UI, play, war, map)
    // ------------------------------------------------------------------------
    let jy3_dir = corpus_dir.join("金庸群侠传3加强版");
    if jy3_dir.is_dir() {
        let mut named_files: Vec<(String, Vec<u8>)> = Vec::new();
        for fname in ["UI.swf", "play.swf", "war.swf", "map.swf"] {
            let p = jy3_dir.join(fname);
            if p.is_file() {
                named_files.push((fname.to_owned(), fs::read(&p).expect("read jy3 swf")));
            }
        }
        if !named_files.is_empty() {
            let refs: Vec<(&str, &[u8])> = named_files
                .iter()
                .map(|(n, b)| (n.as_str(), b.as_slice()))
                .collect();
            let ws = WorkspaceGraph::from_named_swf_bytes(refs).expect("mount multi-SWF jy3");

            for &mid in &ws.movie_order {
                let movie = &ws.movies[&mid];
                exercise_movie(
                    &ws,
                    &movie.alias,
                    &mut renderer,
                    &tmp_guard.dir,
                    &mut sample_png_written,
                    &mut total_vg_extracted,
                    &mut total_renders,
                    &mut total_render_ms,
                    &mut total_non_empty_renders,
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part B: Commercial single-file AS2 & AS3 games
    // ------------------------------------------------------------------------
    let commercial_swfs = [
        "3D曲道赛车.swf",
        "魔域.swf",
        "超时空战士.swf",
        "雷炎之怒1.1无敌版.swf",
        "狂扁小朋友.swf",
        "华纳史诗冒险连载二十三.swf",
    ];
    for fname in commercial_swfs {
        let path = corpus_dir.join(fname);
        if !path.is_file() {
            continue;
        }
        let ws = WorkspaceGraph::open_file(&path, WorkspaceOpenOptions::default())
            .unwrap_or_else(|e| panic!("open_file({fname}) failed: {e}"));
        let alias = ws.movies[&ws.movie_order[0]].alias.clone();
        exercise_movie(
            &ws,
            &alias,
            &mut renderer,
            &tmp_guard.dir,
            &mut sample_png_written,
            &mut total_vg_extracted,
            &mut total_renders,
            &mut total_render_ms,
            &mut total_non_empty_renders,
        );
    }

    if total_renders == 0 {
        return;
    }

    let avg_ms = total_render_ms / (total_renders.max(1) as f64);
    eprintln!(
        "[corpus_render] PASSED: vg_extracted={total_vg_extracted}, renders={total_renders}, \
         non_empty_renders={total_non_empty_renders}, total_render_ms={total_render_ms:.1} ms, \
         avg_per_component={avg_ms:.2} ms"
    );

    assert!(
        total_vg_extracted >= 100,
        "expected >= 100 commercial Afdec-VG extractions, got {total_vg_extracted}"
    );
    assert!(
        total_renders >= 60,
        "expected >= 60 commercial component/stage renders, got {total_renders}"
    );
    assert!(
        total_non_empty_renders > total_renders / 2,
        "expected majority of commercial renders to contain visible pixels ({total_non_empty_renders}/{total_renders})"
    );
    assert!(sample_png_written, "expected temp PNG disk roundtrip verification");
    assert!(
        avg_ms < 30.0,
        "average per-component render latency {avg_ms:.2} ms exceeded millisecond gate (< 30 ms)"
    );
}

#[allow(clippy::too_many_arguments)]
fn exercise_movie(
    ws: &WorkspaceGraph,
    alias: &str,
    renderer: &mut HeadlessRenderer,
    tmp_dir: &Path,
    sample_png_written: &mut bool,
    total_vg_extracted: &mut usize,
    total_renders: &mut usize,
    total_render_ms: &mut f64,
    total_non_empty_renders: &mut usize,
) {
    let movie = ws.movie_by_alias(alias).expect("movie by alias");

    // 0. Audit real commercial Bitmaps (DefineBits* / Lossless*) & Embedded Fonts (DefineFont1/2/3)
    let mut bmp_ids: Vec<CharacterId> = movie
        .symbols
        .iter()
        .filter(|(_, e)| e.kind == SymbolKind::Bitmap)
        .map(|(&cid, _)| cid)
        .collect();
    bmp_ids.sort_by_key(|c| c.0);
    for &cid in bmp_ids.iter().take(15) {
        if let Some(pix) = decode_movie_bitmap(movie, cid) {
            assert!(pix.width() > 0 && pix.height() > 0);
        }
    }

    let mut font_cache = EmbeddedFontCache::new();
    let raw_swf = movie.container.raw.as_slice();
    let mut font_ids: Vec<CharacterId> = movie
        .symbols
        .iter()
        .filter(|(_, e)| e.kind == SymbolKind::Font)
        .map(|(&cid, _)| cid)
        .collect();
    font_ids.sort_by_key(|c| c.0);
    for &fid in font_ids.iter().take(8) {
        if let Some(ef) = font_cache.get_or_load(movie, fid) {
            // Exercise extracting up to 8 embedded glyph outlines (verifies V1/V2 1024 EM & V3 20480 EM slicing)
            for gidx in 0..8 {
                let _ = ef.glyph_path(gidx, raw_swf);
            }
        }
    }

    // 1. Batch-extract Afdec-VG across shapes, edit texts, and buttons (up to 35 per movie)
    let mut vg_ids: Vec<(CharacterId, SymbolKind)> = movie
        .symbols
        .iter()
        .filter(|(_, e)| {
            matches!(
                e.kind,
                SymbolKind::Shape
                    | SymbolKind::MorphShape
                    | SymbolKind::EditText
                    | SymbolKind::Button
            )
        })
        .map(|(&cid, e)| (cid, e.kind))
        .collect();
    vg_ids.sort_by_key(|(cid, _)| cid.0);

    for &(cid, _) in vg_ids.iter().take(35) {
        let uri = SymbolUri {
            movie: alias.to_owned(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(cid)),
        };
        let spec = ws
            .read_vg(&uri)
            .unwrap_or_else(|e| panic!("read_vg({uri}) failed: {e}"));
        // Verify SymbolCard linkage agrees
        let card = ws.symbol_card(&uri).expect("symbol_card");
        assert!(card.is_visual_vg_editable());
        if let afdec_vg::VisualAssetSpec::Shape(ref sh) = spec {
            let _svg = afdec_vg::shape_to_svg(sh, None);
        }
        *total_vg_extracted += 1;
    }

    // 2. Render root Stage (frame 1) at scale 0.5 (keeps large stages well within 4096 & fast)
    {
        let mut req = RenderRequest::new(RenderTarget::Stage {
            movie: alias.to_owned(),
            frame: 1,
        });
        req.scale = 0.5;
        let out = renderer
            .render(ws, &req)
            .unwrap_or_else(|e| panic!("stage render({alias}) failed: {e}"));
        let (w, h, non_empty) = verify_png_bytes(&out.png_bytes, &format!("stage:{alias}"));
        assert!(w > 0 && h > 0);
        *total_renders += 1;
        *total_render_ms += out.render_ms;
        if non_empty > 0 {
            *total_non_empty_renders += 1;
        }
    }

    // 3. Pick the top 5 most complex DefineSprites (character sprites & UI panels ranked by tracks)
    let mut sprites: Vec<(CharacterId, usize)> = movie
        .symbols
        .iter()
        .filter(|(_, e)| e.kind == SymbolKind::Sprite)
        .filter_map(|(&cid, _)| {
            let tl = movie.timelines.get(&cid)?;
            if tl.tracks.is_empty() {
                None
            } else {
                Some((cid, tl.tracks.len()))
            }
        })
        .collect();
    sprites.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0 .0.cmp(&b.0 .0)));

    for (idx, &(cid, _track_cnt)) in sprites.iter().take(5).enumerate() {
        let uri = SymbolUri {
            movie: alias.to_owned(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(cid)),
        };
        let mut req = RenderRequest::new(RenderTarget::Symbol {
            uri: uri.clone(),
            frame: 1,
        });
        // Enable multimodal debug_overlay on the top 2 most complex sprites of each game!
        if idx < 2 {
            req.debug_overlay = Some(DebugOverlayOptions {
                show_bounds: true,
                show_labels: true,
                show_origin_crosshair: true,
                grid_step_px: Some(64),
            });
        }
        // Guard extremely huge panoramic scrolling map sprites (e.g. >16,000px wide)
        let mb = renderer
            .measure_bounds(
                ws,
                &MeasureBoundsRequest {
                    uri: uri.clone(),
                    frame: Some(1),
                    override_text: None,
                },
            )
            .expect("measure_bounds sprite");
        let max_side = mb.bounds_px.w.max(mb.bounds_px.h);
        if max_side > 1600.0 {
            req.scale = (1024.0 / max_side).clamp(0.25, 1.0);
        }
        if mb.bounds_px.w * req.scale > 3800.0 || mb.bounds_px.h * req.scale > 3800.0 {
            let max_world = 3800.0 / req.scale;
            req.region_px = Some(afdec_core::RectPx::new(
                mb.bounds_px.x,
                mb.bounds_px.y,
                mb.bounds_px.w.min(max_world),
                mb.bounds_px.h.min(max_world),
            ));
        }

        let out = renderer
            .render(ws, &req)
            .unwrap_or_else(|e| panic!("sprite render({uri}) failed: {e}"));
        let (w, h, non_empty) = verify_png_bytes(&out.png_bytes, &format!("sprite:{uri}"));
        assert!(w > 0 && h > 0);
        *total_renders += 1;
        *total_render_ms += out.render_ms;
        if non_empty > 0 {
            *total_non_empty_renders += 1;
        }

        // Verify writing & re-reading one PNG in std::env::temp_dir() (auto-cleaned on Drop)
        if !*sample_png_written && non_empty > 100 {
            let sample_path = tmp_dir.join("sample_overlay.png");
            fs::write(&sample_path, &out.png_bytes).expect("write temp PNG");
            let reread = fs::read(&sample_path).expect("read temp PNG");
            let (rw, rh, _) = verify_png_bytes(&reread, "temp_disk_roundtrip");
            assert_eq!((rw, rh), (w, h));
            *sample_png_written = true;
        }
    }

    // 4. Render up to 2 SimpleButtons (`Up` state) + 2 DefineEditTexts (with measure_bounds) + 2 Shapes
    let mut buttons: Vec<CharacterId> = movie
        .symbols
        .iter()
        .filter(|(_, e)| e.kind == SymbolKind::Button)
        .map(|(&cid, _)| cid)
        .collect();
    buttons.sort_by_key(|c| c.0);
    for &cid in buttons.iter().take(2) {
        let uri = SymbolUri {
            movie: alias.to_owned(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(cid)),
        };
        let mut req = RenderRequest::new(RenderTarget::ButtonState {
            uri: uri.clone(),
            state: ButtonStateKind::Up,
        });
        clamp_panoramic_viewport(renderer, ws, &uri, &mut req);
        let out = renderer
            .render(ws, &req)
            .unwrap_or_else(|e| panic!("button render({uri}) failed: {e}"));
        let (w, h, non_empty) = verify_png_bytes(&out.png_bytes, &format!("button:{uri}"));
        assert!(w > 0 && h > 0);
        *total_renders += 1;
        *total_render_ms += out.render_ms;
        if non_empty > 0 {
            *total_non_empty_renders += 1;
        }
    }

    let mut edit_texts: Vec<CharacterId> = movie
        .symbols
        .iter()
        .filter(|(_, e)| e.kind == SymbolKind::EditText)
        .map(|(&cid, _)| cid)
        .collect();
    edit_texts.sort_by_key(|c| c.0);
    for &cid in edit_texts.iter().take(2) {
        let uri = SymbolUri {
            movie: alias.to_owned(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(cid)),
        };
        let mb = renderer
            .measure_bounds(
                ws,
                &MeasureBoundsRequest {
                    uri: uri.clone(),
                    frame: Some(1),
                    override_text: None,
                },
            )
            .expect("measure_bounds edit_text");
        assert!(mb.text_lines.is_some());
        let mut req = RenderRequest::new(RenderTarget::Symbol {
            uri: uri.clone(),
            frame: 1,
        });
        clamp_panoramic_viewport(renderer, ws, &uri, &mut req);
        let out = renderer
            .render(ws, &req)
            .unwrap_or_else(|e| panic!("edit_text render({uri}) failed: {e}"));
        let (w, h, non_empty) = verify_png_bytes(&out.png_bytes, &format!("edit_text:{uri}"));
        assert!(w > 0 && h > 0);
        *total_renders += 1;
        *total_render_ms += out.render_ms;
        if non_empty > 0 {
            *total_non_empty_renders += 1;
        }
    }

    let mut shapes: Vec<CharacterId> = movie
        .symbols
        .iter()
        .filter(|(_, e)| e.kind == SymbolKind::Shape)
        .map(|(&cid, _)| cid)
        .collect();
    shapes.sort_by_key(|c| c.0);
    for &cid in shapes.iter().take(2) {
        let uri = SymbolUri {
            movie: alias.to_owned(),
            target: SymbolTarget::Symbol(SymbolSelector::Id(cid)),
        };
        let mut req = RenderRequest::new(RenderTarget::Symbol {
            uri: uri.clone(),
            frame: 1,
        });
        clamp_panoramic_viewport(renderer, ws, &uri, &mut req);
        let out = renderer
            .render(ws, &req)
            .unwrap_or_else(|e| panic!("shape render({uri}) failed: {e}"));
        let (w, h, non_empty) = verify_png_bytes(&out.png_bytes, &format!("shape:{uri}"));
        assert!(w > 0 && h > 0);
        *total_renders += 1;
        *total_render_ms += out.render_ms;
        if non_empty > 0 {
            *total_non_empty_renders += 1;
        }
    }
}

fn clamp_panoramic_viewport(
    renderer: &mut HeadlessRenderer,
    ws: &WorkspaceGraph,
    uri: &SymbolUri,
    req: &mut RenderRequest,
) {
    if let Ok(mb) = renderer.measure_bounds(
        ws,
        &MeasureBoundsRequest {
            uri: uri.clone(),
            frame: Some(1),
            override_text: None,
        },
    ) {
        let max_side = mb.bounds_px.w.max(mb.bounds_px.h);
        if max_side > 1600.0 {
            req.scale = (1024.0 / max_side).clamp(0.25, 1.0);
        }
        if mb.bounds_px.w * req.scale > 3800.0 || mb.bounds_px.h * req.scale > 3800.0 {
            let max_world = 3800.0 / req.scale;
            req.region_px = Some(afdec_core::RectPx::new(
                mb.bounds_px.x,
                mb.bounds_px.y,
                mb.bounds_px.w.min(max_world),
                mb.bounds_px.h.min(max_world),
            ));
        }
    }
}

#[test]
fn synthetic_in_memory_vg_extract_and_headless_render_gate() {
    use afdec_core::{Matrix2D, Rect, Rgb, TagSlotId, Twips};
    use afdec_graph::TrackKeyframe;
    use afdec_swf::tag::FileAttributesTag;
    use afdec_swf::{
        emit_swf, CharacterIdAllocator, Compression, EmitOptions, RawSwfBuffer, SwfContainer,
        SwfHeader, TagSlot, TypedTag,
    };

    let blank = SwfContainer {
        header: SwfHeader {
            compression: Compression::None,
            version: 10,
            frame_size: Rect::new(Twips(0), Twips(4000), Twips(0), Twips(3000)),
            raw_frame_size_span: None,
            frame_rate_fixed8: 30 << 8,
            frame_count: 1,
            dirty: true,
        },
        raw: RawSwfBuffer::empty(),
        tags: vec![
            TagSlot::new_parsed(
                TagSlotId(0),
                TypedTag::FileAttributes(FileAttributesTag {
                    action_script_3: false,
                    ..Default::default()
                }),
            ),
            TagSlot::new_parsed(TagSlotId(1), TypedTag::SetBackgroundColor(Rgb::new(20, 24, 36))),
            TagSlot::new_parsed(TagSlotId(2), TypedTag::ShowFrame),
            TagSlot::new_parsed(TagSlotId(3), TypedTag::End),
        ],
        cluster_constraints: Vec::new(),
        trailing_bytes: None,
        allocator: CharacterIdAllocator::new(),
    };
    let (raw_swf, _) = emit_swf(&blank, &EmitOptions::default()).unwrap();
    let mut ws = WorkspaceGraph::from_swf_bytes("main", &raw_swf).unwrap();

    let svg = "<svg viewBox=\"0 0 120 80\"><rect x=\"10\" y=\"10\" width=\"100\" height=\"60\" fill=\"#ff5533\"/></svg>";
    let written = ws.write_svg("main", None, svg, true).expect("write synthetic SVG");
    let spec = ws.read_vg(&written.uri).expect("read_vg back");
    assert!(matches!(spec, afdec_vg::VisualAssetSpec::Shape(_)));

    ws.mutate_timeline(&SymbolUri::stage("main"), |tl| {
        let mut kf = TrackKeyframe::empty(1);
        kf.matrix = Some(Matrix2D::IDENTITY);
        tl.add_track(
            1,
            written.character_id,
            Some("card_shape".to_owned()),
            1,
            1,
            None,
            kf,
        )?;
        Ok(())
    })
    .expect("place shape on synthetic stage");

    let mut renderer = HeadlessRenderer::new();
    let mut req = RenderRequest::new(RenderTarget::Stage {
        movie: "main".to_owned(),
        frame: 1,
    });
    req.debug_overlay = Some(DebugOverlayOptions::default());
    let out = renderer.render(&ws, &req).expect("render synthetic stage");
    let (w, h, non_empty) = verify_png_bytes(&out.png_bytes, "synthetic_stage");
    assert!(w > 0 && h > 0);
    assert!(non_empty > 100);
}
