//! Afdec unified single-binary CLI entrypoint:
//! - `afdec ui [--addr <host:port>] [--port <n>] [--no-open] [--workspace <swf_or_dir>]`
//! - `afdec mcp [--http <addr>]`
//! - `afdec mcp-proxy --url <http://host:port/mcp>`
//! - `afdec daemon (--stdio | --socket <path> | --pipe <name> | --tcp <addr>) [--framing ndjson|lsp]`
//! - `afdec inspect <swf_or_dir> [--uri <swf://...>] [--json]`
//! - `afdec verify <swf_or_dir> [--verify-reparse] [--json]`
//! - `afdec impact <swf_or_dir> [--uri <swf://...>] [--keyword <kw>...] [--clue <int>...] [--hops <n>] [--json]`
//! - `afdec render <swf> --target <stage|symbol_uri> [--frame <n>] [--scale <f>] [--debug-overlay] -o <out.png>`
//! - `afdec visual-diff <before_swf> <after_swf> [--target <stage|symbol_uri>] [--frame <n>] [--scale <f>] [-o <diff.png>] [--json]`
//! - `afdec recipe (export <base> <modified> [--name <n>] [-o <recipe.json>] | apply <target> --recipe <recipe.json> [--param <k=v>...] [--verify-reparse] -o <out_swf_or_dir> [--json])`
//! - `afdec compile-patch [--host <swf_or_dir>] --vm <avm1|avm2> [--entry-class <cls>] [--swf-version <v>] <src.as...> -o <patch.swf>`

#![forbid(unsafe_code)]

use afdec_daemon::{run_mcp_http, run_mcp_stdio, run_rpc_daemon, DaemonCore, DaemonTransport};
use afdec_studio::{run_mcp_proxy, run_studio, StudioOptions};
use afdec_engine::afdec_author::{
    extract_recipe, AuthorCompression, AuthorVmKind, PatchCompileRequest, PatchSourceFile,
    RecipeApplyOptions, RecipeMetadata, RecipeParamValue, SemanticPatchRecipe,
};
use afdec_engine::afdec_core::{AfdecUri, CodeUri, Diagnostic, EntityTarget, SymbolUri};
use afdec_engine::afdec_graph::ImpactQuery;
use afdec_engine::afdec_render::{
    diff_workspace_renders, DebugOverlayOptions, RenderRequest, RenderTarget, VisualDiffOptions,
};
use afdec_engine::{
    ApplyBatchOptions, CodeReadFormat, Engine, TxContext, WorkspaceOpenRequest,
    WorkspaceSaveRequest,
};
use afdec_proto::{serde_json, FramingMode};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("afdec {VERSION}");
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "ui" | "studio" => cmd_ui(&args[1..]),
        "mcp" => cmd_mcp(&args[1..]),
        "mcp-proxy" => cmd_mcp_proxy(&args[1..]),
        "daemon" => cmd_daemon(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "impact" => cmd_impact(&args[1..]),
        "render" => cmd_render(&args[1..]),
        "visual-diff" => cmd_visual_diff(&args[1..]),
        "recipe" => cmd_recipe(&args[1..]),
        "compile-patch" => cmd_compile_patch(&args[1..]),
        other => Err(format!(
            "unknown subcommand `{other}` (run `afdec --help` for usage)"
        )),
    };

    match res {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!(
        "afdec {VERSION} — AI-Native Flash/SWF Semantic Engine, Compiler & Headless Renderer\n\n\
         USAGE:\n  \
           afdec ui [--addr <host:port>] [--port <n>] [--no-open] [--workspace <swf_or_dir>]\n  \
           afdec mcp [--http <host:port>]\n  \
           afdec mcp-proxy --url <http://127.0.0.1:port/mcp>\n  \
           afdec daemon (--stdio | --socket <path> | --pipe <name> | --tcp <addr>) [--framing ndjson|lsp]\n  \
           afdec inspect <swf_or_dir> [--uri <swf://...>] [--json]\n  \
           afdec verify <swf_or_dir> [--verify-reparse] [--json]\n  \
           afdec impact <swf_or_dir> [--uri <swf://...>] [--keyword <kw>...] [--clue <int>...] [--hops <n>] [--json]\n  \
           afdec render <swf> --target <stage|symbol_uri> [--frame <n>] [--scale <f>] [--debug-overlay] -o <out.png>\n  \
           afdec visual-diff <before_swf> <after_swf> [--target <stage|symbol_uri>] [--frame <n>] [--scale <f>] [-o <diff.png>] [--json]\n  \
           afdec recipe export <base_swf_or_dir> <modified_swf_or_dir> [--name <n>] [-o <recipe.json>]\n  \
           afdec recipe apply <target_swf_or_dir> --recipe <recipe.json> [--param <k=v>...] [--verify-reparse] -o <out_swf_or_dir> [--json]\n  \
           afdec compile-patch [--host <swf_or_dir>] --vm <avm1|avm2> [--entry-class <qname>] [--swf-version <n>] <src.as...> -o <patch.swf>\n"
    );
}

fn build_tokio_runtime() -> Result<afdec_daemon::tokio::runtime::Runtime, String> {
    afdec_daemon::tokio::runtime::Builder::new_multi_thread()
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .map_err(|e| format!("failed to start tokio runtime: {e}"))
}

fn cmd_ui(args: &[String]) -> Result<ExitCode, String> {
    let mut opts = StudioOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: afdec ui [--addr <host:port>] [--port <n>] [--no-open] [--print-url-json] [--no-auth] [--workspace <swf_or_dir>]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--addr" => {
                i += 1;
                opts.addr = args
                    .get(i)
                    .ok_or_else(|| "--addr requires `<host:port>`".to_owned())?
                    .clone();
            }
            "--port" => {
                i += 1;
                let port_str = args
                    .get(i)
                    .ok_or_else(|| "--port requires `<u16>`".to_owned())?;
                let port = port_str
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port `{port_str}`"))?;
                opts.addr = format!("127.0.0.1:{port}");
            }
            "--no-open" => opts.open_browser = false,
            "--print-url-json" => opts.print_url_json = true,
            "--no-auth" => opts.auth_required = false,
            "--workspace" | "-w" => {
                i += 1;
                let p = args
                    .get(i)
                    .ok_or_else(|| "--workspace requires `<swf_or_dir>`".to_owned())?;
                opts.initial_workspace = Some(PathBuf::from(p));
            }
            arg if !arg.starts_with('-') && opts.initial_workspace.is_none() => {
                opts.initial_workspace = Some(PathBuf::from(arg));
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec ui`")),
        }
        i += 1;
    }

    let rt = build_tokio_runtime()?;
    rt.block_on(run_studio(opts))
        .map_err(|e| format!("Studio server error: {e}"))?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_mcp_proxy(args: &[String]) -> Result<ExitCode, String> {
    let mut url: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("USAGE: afdec mcp-proxy --url <http://127.0.0.1:port/mcp>");
                return Ok(ExitCode::SUCCESS);
            }
            "--url" => {
                i += 1;
                url = Some(
                    args.get(i)
                        .ok_or_else(|| "--url requires `<http://host:port/mcp>`".to_owned())?
                        .clone(),
                );
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec mcp-proxy`")),
        }
        i += 1;
    }
    let url = url.ok_or_else(|| "afdec mcp-proxy requires `--url <http://...>`".to_owned())?;
    let rt = build_tokio_runtime()?;
    rt.block_on(run_mcp_proxy(&url))
        .map_err(|e| format!("MCP proxy error: {e}"))?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_mcp(args: &[String]) -> Result<ExitCode, String> {
    let mut http_addr: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("USAGE: afdec mcp [--http <host:port>]");
                return Ok(ExitCode::SUCCESS);
            }
            "--http" => {
                i += 1;
                let addr = args
                    .get(i)
                    .ok_or_else(|| "--http requires `<host:port>`".to_owned())?;
                http_addr = Some(addr.clone());
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec mcp`")),
        }
        i += 1;
    }

    let rt = build_tokio_runtime()?;
    let core = DaemonCore::new(Arc::new(Engine::new()));
    let io_res = match http_addr {
        Some(addr) => rt.block_on(run_mcp_http(core, &addr)),
        None => rt.block_on(run_mcp_stdio(core)),
    };
    io_res.map_err(|e| format!("MCP server error: {e}"))?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_daemon(args: &[String]) -> Result<ExitCode, String> {
    let mut transport: Option<DaemonTransport> = None;
    let mut framing = FramingMode::Ndjson;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: afdec daemon (--stdio | --socket <path> | --pipe <name> | --tcp <addr>) [--framing ndjson|lsp]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--stdio" => transport = Some(DaemonTransport::Stdio),
            "--socket" => {
                i += 1;
                let p = args
                    .get(i)
                    .ok_or_else(|| "--socket requires `<path>`".to_owned())?;
                transport = Some(DaemonTransport::Socket(PathBuf::from(p)));
            }
            "--pipe" => {
                i += 1;
                let name = args
                    .get(i)
                    .ok_or_else(|| "--pipe requires `<name>`".to_owned())?;
                transport = Some(DaemonTransport::Pipe(name.clone()));
            }
            "--tcp" => {
                i += 1;
                let addr = args
                    .get(i)
                    .ok_or_else(|| "--tcp requires `<host:port>`".to_owned())?;
                transport = Some(DaemonTransport::Tcp(addr.clone()));
            }
            "--framing" => {
                i += 1;
                let mode = args
                    .get(i)
                    .ok_or_else(|| "--framing requires `ndjson` or `lsp`".to_owned())?;
                framing = match mode.to_ascii_lowercase().as_str() {
                    "ndjson" => FramingMode::Ndjson,
                    "lsp" => FramingMode::Lsp,
                    other => {
                        return Err(format!(
                            "invalid --framing `{other}`; expected `ndjson` or `lsp`"
                        ));
                    }
                };
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec daemon`")),
        }
        i += 1;
    }

    let transport = transport.ok_or_else(|| {
        "afdec daemon requires one of: --stdio | --socket <path> | --pipe <name> | --tcp <addr>"
            .to_owned()
    })?;

    let rt = build_tokio_runtime()?;
    let core = DaemonCore::new(Arc::new(Engine::new()));
    rt.block_on(run_rpc_daemon(core, transport, framing))
        .map_err(|e| format!("daemon error: {e}"))?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_inspect(args: &[String]) -> Result<ExitCode, String> {
    let mut target_path: Option<PathBuf> = None;
    let mut uri_str: Option<String> = None;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("USAGE: afdec inspect <swf_or_dir> [--uri <swf://...>] [--json]");
                return Ok(ExitCode::SUCCESS);
            }
            "--uri" => {
                i += 1;
                uri_str = Some(
                    args.get(i)
                        .ok_or_else(|| "--uri requires `<swf://...>`".to_owned())?
                        .clone(),
                );
            }
            "--json" => as_json = true,
            arg if !arg.starts_with('-') && target_path.is_none() => {
                target_path = Some(PathBuf::from(arg));
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec inspect`")),
        }
        i += 1;
    }

    let path = target_path.ok_or_else(|| "afdec inspect requires `<swf_or_dir>`".to_owned())?;
    let parsed_uri: Option<AfdecUri> = match &uri_str {
        Some(raw) => Some(raw.parse().map_err(|e| format!("invalid --uri `{raw}`: {e}"))?),
        None => None,
    };

    let engine = Engine::new();
    let alias_hint = if !path.is_dir() {
        parsed_uri.as_ref().map(|u| u.movie.clone())
    } else {
        None
    };
    let handle = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path,
                max_depth: 8,
                alias: alias_hint,
            },
            None,
        )
        .map_err(|e| e.to_string())?;
    let ws_id = handle.workspace_id;

    match parsed_uri {
        None => {
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&handle.overview).map_err(|e| e.to_string())?
                );
            } else {
                let ov = &handle.overview;
                println!(
                    "Workspace {} | movies={} sidecars={} symbols={} as3_classes={} as2_units={} xref_edges={}",
                    ws_id,
                    ov.movie_count,
                    ov.sidecar_file_count,
                    ov.total_symbols,
                    ov.total_as3_classes,
                    ov.total_as2_units,
                    ov.total_xref_edges
                );
                if !ov.protection_signals.is_empty() {
                    println!("Protection signals: {:?}", ov.protection_signals);
                }
                for m in &ov.movies {
                    println!(
                        "  - {} (SWF {}, {:?}, {:.0}x{:.0} @ {:.1}fps, {} frames, {} bytes, {} classes, {} as2 units)",
                        m.alias,
                        m.swf_version,
                        m.vm,
                        m.stage_size_px.w,
                        m.stage_size_px.h,
                        m.fps,
                        m.frame_count,
                        m.size_bytes,
                        m.as3_class_count,
                        m.as2_unit_count
                    );
                }
            }
        }
        Some(uri) => match &uri.entity {
            EntityTarget::Stage | EntityTarget::Symbol(_) => {
                let sym_uri = SymbolUri::try_from(uri).map_err(|e| e.to_string())?;
                let card = engine
                    .scene_inspect_symbol(ws_id, &sym_uri)
                    .map_err(|e| e.to_string())?;
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&card).map_err(|e| e.to_string())?
                    );
                } else {
                    println!(
                        "Symbol {} | kind={:?} char_id={} children={} attached_code={} hash={}..",
                        card.uri,
                        card.kind,
                        card.character_id.0,
                        card.children.len(),
                        card.attached_code.len(),
                        &card.content_hash[..card.content_hash.len().min(16)]
                    );
                }
            }
            EntityTarget::As3 { .. } | EntityTarget::As2(_) => {
                let code_uri = CodeUri::try_from(uri).map_err(|e| e.to_string())?;
                let out = engine
                    .code_read(ws_id, &code_uri, CodeReadFormat::Decompiled)
                    .map_err(|e| e.to_string())?;
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
                    );
                } else {
                    println!("{}", out.content);
                }
            }
            EntityTarget::Binary(_) | EntityTarget::Asset { .. } => {
                let asset = engine
                    .asset_read(ws_id, &uri, false)
                    .map_err(|e| e.to_string())?;
                if as_json {
                    let obj = serde_json::json!({
                        "uri": asset.uri,
                        "character_id": asset.character_id,
                        "mime_type": asset.mime_type,
                        "byte_len": asset.bytes.len(),
                    });
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&obj).map_err(|e| e.to_string())?
                    );
                } else {
                    println!(
                        "Asset {} | char_id={} mime={} size={} bytes",
                        asset.uri,
                        asset.character_id.0,
                        asset.mime_type,
                        asset.bytes.len()
                    );
                }
            }
        },
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_verify(args: &[String]) -> Result<ExitCode, String> {
    let mut target_path: Option<PathBuf> = None;
    let mut as_json = false;
    let mut verify_reparse = false;
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("USAGE: afdec verify <swf_or_dir> [--verify-reparse] [--json]");
                return Ok(ExitCode::SUCCESS);
            }
            "--json" => as_json = true,
            "--verify-reparse" => verify_reparse = true,
            s if !s.starts_with('-') && target_path.is_none() => {
                target_path = Some(PathBuf::from(s));
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec verify`")),
        }
    }
    let path = target_path.ok_or_else(|| "afdec verify requires `<swf_or_dir>`".to_owned())?;
    let engine = Engine::new();
    let handle = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path,
                max_depth: 8,
                alias: None,
            },
            None,
        )
        .map_err(|e| e.to_string())?;
    let mut report = engine
        .verify_workspace(handle.workspace_id, None, None)
        .map_err(|e| e.to_string())?;
    if report.ok && verify_reparse {
        let rt = engine
            .verify_workspace_roundtrip(handle.workspace_id, TxContext::default())
            .map_err(|e| e.to_string())?;
        if !rt.ok {
            report.ok = false;
            for m in &rt.mismatches {
                let uri = m
                    .uri
                    .parse::<AfdecUri>()
                    .unwrap_or_else(|_| AfdecUri::stage("main"));
                report.diagnostics.push(Diagnostic::error(
                    "SWF_ROUNDTRIP_MISMATCH",
                    uri,
                    format!(
                        "round-trip semantic mismatch on `{}` ({:?}): expected {}, actual {}",
                        m.field, m.category, m.expected, m.actual
                    ),
                ));
            }
        }
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Verify: ok={} checked_units={} errors={} warnings={} duration={}ms",
            report.ok,
            report.checked_units,
            report.error_count(),
            report.warning_count(),
            report.duration_ms
        );
        for d in &report.diagnostics {
            println!("  [{:?}] {} @ {}: {}", d.severity, d.code, d.uri, d.message);
            if let Some(ref hint) = d.fix_hint {
                println!("    hint: {hint}");
            }
        }
    }
    Ok(if report.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn cmd_impact(args: &[String]) -> Result<ExitCode, String> {
    let mut target_path: Option<PathBuf> = None;
    let mut seed_uri: Option<AfdecUri> = None;
    let mut keywords: Vec<String> = Vec::new();
    let mut clues: Vec<i64> = Vec::new();
    let mut max_hops: u8 = 3;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: afdec impact <swf_or_dir> [--uri <swf://...>] [--keyword <kw>...] [--clue <int>...] [--hops <n>] [--json]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--uri" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "--uri requires `<swf://...>`".to_owned())?;
                seed_uri = Some(raw.parse().map_err(|e| format!("invalid --uri `{raw}`: {e}"))?);
            }
            "--keyword" | "-k" => {
                i += 1;
                keywords.push(
                    args.get(i)
                        .ok_or_else(|| "--keyword requires `<kw>`".to_owned())?
                        .clone(),
                );
            }
            "--clue" | "-c" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "--clue requires `<int>`".to_owned())?;
                clues.push(
                    raw.parse::<i64>()
                        .map_err(|_| format!("invalid --clue `{raw}`"))?,
                );
            }
            "--hops" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "--hops requires `<u8>`".to_owned())?;
                max_hops = raw
                    .parse::<u8>()
                    .map_err(|_| format!("invalid --hops `{raw}`"))?
                    .max(1);
            }
            "--json" => as_json = true,
            s if !s.starts_with('-') && target_path.is_none() => {
                target_path = Some(PathBuf::from(s));
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec impact`")),
        }
        i += 1;
    }

    let path = target_path.ok_or_else(|| "afdec impact requires `<swf_or_dir>`".to_owned())?;
    let engine = Engine::new();
    let alias_hint = if !path.is_dir() {
        seed_uri.as_ref().map(|u| u.movie.clone())
    } else {
        None
    };
    let handle = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path,
                max_depth: 8,
                alias: alias_hint,
            },
            None,
        )
        .map_err(|e| e.to_string())?;
    let query = ImpactQuery {
        seed_uri,
        keywords,
        numeric_clues: clues,
        movie_filter: None,
        max_hops,
        case_insensitive_keywords: true,
    };
    let report = engine
        .graph_impact(handle.workspace_id, &query)
        .map_err(|e| e.to_string())?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Impact Slice | seeds={} code_hits={} symbols={} grid_layouts={} assets={} affected_movies={:?}",
            report.resolved_seeds.len(),
            report.code_hits.len(),
            report.symbols.len(),
            report.grid_layouts.len(),
            report.assets.len(),
            report.cross_swf.affected_movies
        );
        for hit in report.code_hits.iter().take(24) {
            println!("  [{:?}] {} — {}", hit.role, hit.uri, hit.snippet);
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_render(args: &[String]) -> Result<ExitCode, String> {
    let mut swf_path: Option<PathBuf> = None;
    let mut target_str: Option<String> = None;
    let mut frame: u16 = 1;
    let mut scale: f32 = 1.0;
    let mut debug_overlay = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: afdec render <swf> --target <stage|symbol_uri> [--frame <n>] [--scale <f>] [--debug-overlay] -o <out.png>"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--target" => {
                i += 1;
                target_str = Some(
                    args.get(i)
                        .ok_or_else(|| "--target requires `<stage|symbol_uri>`".to_owned())?
                        .clone(),
                );
            }
            "--frame" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--frame requires a positive integer".to_owned())?;
                frame = v
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --frame `{v}`"))?
                    .max(1);
            }
            "--scale" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--scale requires a float".to_owned())?;
                scale = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --scale `{v}`"))?;
            }
            "--debug-overlay" => debug_overlay = true,
            "-o" | "--output" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "-o requires `<out.png>`".to_owned())?,
                ));
            }
            arg if !arg.starts_with('-') && swf_path.is_none() => {
                swf_path = Some(PathBuf::from(arg));
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec render`")),
        }
        i += 1;
    }

    let swf_path = swf_path.ok_or_else(|| "afdec render requires `<swf>`".to_owned())?;
    let target_raw = target_str.unwrap_or_else(|| "stage".to_owned());
    let out_path = out_path.ok_or_else(|| "afdec render requires `-o <out.png>`".to_owned())?;

    let explicit_sym_uri: Option<SymbolUri> = if target_raw.starts_with("swf://") {
        Some(
            target_raw
                .parse()
                .map_err(|e| format!("invalid --target URI `{target_raw}`: {e}"))?,
        )
    } else {
        None
    };

    let engine = Engine::new();
    let handle = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: swf_path,
                max_depth: 1,
                alias: explicit_sym_uri.as_ref().map(|u| u.movie.clone()),
            },
            None,
        )
        .map_err(|e| e.to_string())?;
    let movie_alias = handle
        .overview
        .movies
        .first()
        .map(|m| m.alias.clone())
        .ok_or_else(|| "no SWF movie mounted".to_owned())?;

    let target = if let Some(uri) = explicit_sym_uri {
        match uri.target {
            afdec_engine::afdec_core::SymbolTarget::Stage => RenderTarget::Stage {
                movie: uri.movie,
                frame,
            },
            afdec_engine::afdec_core::SymbolTarget::Symbol(_) => {
                RenderTarget::Symbol { uri, frame }
            }
        }
    } else if target_raw.eq_ignore_ascii_case("stage") {
        RenderTarget::Stage {
            movie: movie_alias,
            frame,
        }
    } else if let Some(rest) = target_raw.strip_prefix("symbol/") {
        let uri: SymbolUri = format!("swf://{movie_alias}/symbol/{rest}")
            .parse()
            .map_err(|e| format!("invalid --target `{target_raw}`: {e}"))?;
        RenderTarget::Symbol { uri, frame }
    } else {
        let uri: SymbolUri = format!("swf://{movie_alias}/symbol/{target_raw}")
            .parse()
            .map_err(|e| format!("invalid --target `{target_raw}`: {e}"))?;
        RenderTarget::Symbol { uri, frame }
    };

    let render_out = engine
        .visual_render(
            handle.workspace_id,
            &RenderRequest {
                target,
                scale,
                region_px: None,
                padding_px: 4.0,
                background: None,
                isolate_child_path: None,
                debug_overlay: debug_overlay.then(DebugOverlayOptions::default),
            },
        )
        .map_err(|e| e.to_string())?;

    write_file_atomic_parent(&out_path, &render_out.png_bytes)?;
    println!(
        "Rendered {}x{} PNG ({} bytes, {} child box(es)) in {:.2} ms -> {}",
        render_out.width_px,
        render_out.height_px,
        render_out.png_bytes.len(),
        render_out.child_boxes.len(),
        render_out.render_ms,
        out_path.display()
    );
    Ok(ExitCode::SUCCESS)
}

fn resolve_cli_render_target(
    target_raw: &str,
    movie_alias: &str,
    frame: u16,
) -> Result<RenderTarget, String> {
    if target_raw.starts_with("swf://") {
        let uri: SymbolUri = target_raw
            .parse()
            .map_err(|e| format!("invalid --target URI `{target_raw}`: {e}"))?;
        match uri.target {
            afdec_engine::afdec_core::SymbolTarget::Stage => Ok(RenderTarget::Stage {
                movie: uri.movie,
                frame,
            }),
            afdec_engine::afdec_core::SymbolTarget::Symbol(_) => {
                Ok(RenderTarget::Symbol { uri, frame })
            }
        }
    } else if target_raw.eq_ignore_ascii_case("stage") {
        Ok(RenderTarget::Stage {
            movie: movie_alias.to_owned(),
            frame,
        })
    } else if let Some(rest) = target_raw.strip_prefix("symbol/") {
        let uri: SymbolUri = format!("swf://{movie_alias}/symbol/{rest}")
            .parse()
            .map_err(|e| format!("invalid --target `{target_raw}`: {e}"))?;
        Ok(RenderTarget::Symbol { uri, frame })
    } else {
        let uri: SymbolUri = format!("swf://{movie_alias}/symbol/{target_raw}")
            .parse()
            .map_err(|e| format!("invalid --target `{target_raw}`: {e}"))?;
        Ok(RenderTarget::Symbol { uri, frame })
    }
}

fn cmd_visual_diff(args: &[String]) -> Result<ExitCode, String> {
    let mut before_path: Option<PathBuf> = None;
    let mut after_path: Option<PathBuf> = None;
    let mut target_str: Option<String> = None;
    let mut frame: u16 = 1;
    let mut scale: f32 = 1.0;
    let mut out_path: Option<PathBuf> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: afdec visual-diff <before_swf> <after_swf> [--target <stage|symbol_uri>] [--frame <n>] [--scale <f>] [-o <diff.png>] [--json]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--target" => {
                i += 1;
                target_str = Some(
                    args.get(i)
                        .ok_or_else(|| "--target requires `<stage|symbol_uri>`".to_owned())?
                        .clone(),
                );
            }
            "--frame" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--frame requires a positive integer".to_owned())?;
                frame = v
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --frame `{v}`"))?
                    .max(1);
            }
            "--scale" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--scale requires a float".to_owned())?;
                scale = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --scale `{v}`"))?;
            }
            "-o" | "--output" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "-o requires `<diff.png>`".to_owned())?,
                ));
            }
            "--json" => as_json = true,
            arg if !arg.starts_with('-') => {
                if before_path.is_none() {
                    before_path = Some(PathBuf::from(arg));
                } else if after_path.is_none() {
                    after_path = Some(PathBuf::from(arg));
                } else {
                    return Err(format!(
                        "unexpected positional argument `{arg}` for `afdec visual-diff`"
                    ));
                }
            }
            other => return Err(format!("unexpected argument `{other}` for `afdec visual-diff`")),
        }
        i += 1;
    }

    let before_path =
        before_path.ok_or_else(|| "afdec visual-diff requires `<before_swf> <after_swf>`".to_owned())?;
    let after_path =
        after_path.ok_or_else(|| "afdec visual-diff requires `<after_swf>`".to_owned())?;
    let target_raw = target_str.unwrap_or_else(|| "stage".to_owned());

    let engine = Engine::new();
    let h_before = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: before_path,
                max_depth: 8,
                alias: None,
            },
            None,
        )
        .map_err(|e| e.to_string())?;
    let h_after = engine
        .workspace_open(
            &WorkspaceOpenRequest {
                path: after_path,
                max_depth: 8,
                alias: None,
            },
            None,
        )
        .map_err(|e| e.to_string())?;

    let alias_before = h_before
        .overview
        .movies
        .first()
        .map(|m| m.alias.clone())
        .ok_or_else(|| "no movie in before workspace".to_owned())?;
    let alias_after = h_after
        .overview
        .movies
        .first()
        .map(|m| m.alias.clone())
        .ok_or_else(|| "no movie in after workspace".to_owned())?;

    let g_before = engine
        .snapshot_graph(h_before.workspace_id)
        .map_err(|e| e.to_string())?;
    let g_after = engine
        .snapshot_graph(h_after.workspace_id)
        .map_err(|e| e.to_string())?;

    let req_before = RenderRequest {
        target: resolve_cli_render_target(&target_raw, &alias_before, frame)?,
        scale,
        region_px: None,
        padding_px: 4.0,
        background: None,
        isolate_child_path: None,
        debug_overlay: None,
    };
    let req_after = RenderRequest {
        target: resolve_cli_render_target(&target_raw, &alias_after, frame)?,
        scale,
        region_px: None,
        padding_px: 4.0,
        background: None,
        isolate_child_path: None,
        debug_overlay: None,
    };

    let mut opts = VisualDiffOptions::default();
    opts.emit_diff_png = out_path.is_some();
    let mut report = diff_workspace_renders(&g_before, &req_before, &g_after, &req_after, &opts)
        .map_err(|e| e.to_string())?;

    if let (Some(ref p), Some(ref bytes)) = (&out_path, &report.diff_png_bytes) {
        write_file_atomic_parent(p, bytes)?;
    }
    report.diff_png_bytes = None;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "VisualDiff {}x{} | identical_pixels={} changed_pixels={} ({:.2}%) structural_changes={} (added={} removed={} geom={} appear={} text={} occlusion={}) in {:.2}ms",
            report.width_px,
            report.height_px,
            report.identical_pixels,
            report.changed_pixel_count,
            report.changed_ratio * 100.0,
            report.has_structural_changes,
            report.added_components.len(),
            report.removed_components.len(),
            report.geometry_changes.len(),
            report.appearance_changes.len(),
            report.text_changes.len(),
            report.occlusion_and_order_changes.len(),
            report.diff_ms
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn parse_cli_param_value(raw: &str) -> RecipeParamValue {
    if let Ok(v) = raw.parse::<i64>() {
        RecipeParamValue::Int(v)
    } else if let Ok(b) = raw.parse::<bool>() {
        RecipeParamValue::Bool(b)
    } else if let Ok(f) = raw.parse::<f64>() {
        RecipeParamValue::Float(f)
    } else {
        RecipeParamValue::String(raw.to_owned())
    }
}

fn cmd_recipe(args: &[String]) -> Result<ExitCode, String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        println!(
            "USAGE:\n  \
               afdec recipe export <base_swf_or_dir> <modified_swf_or_dir> [--name <n>] [-o <recipe.json>]\n  \
               afdec recipe apply <target_swf_or_dir> --recipe <recipe.json> [--param <k=v>...] [--verify-reparse] -o <out_swf_or_dir> [--json]"
        );
        return Ok(ExitCode::SUCCESS);
    }
    match args[0].as_str() {
        "export" => {
            let mut base_path: Option<PathBuf> = None;
            let mut mod_path: Option<PathBuf> = None;
            let mut name = "afdec_semantic_patch".to_owned();
            let mut out_path: Option<PathBuf> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--name" => {
                        i += 1;
                        name = args
                            .get(i)
                            .ok_or_else(|| "--name requires `<name>`".to_owned())?
                            .clone();
                    }
                    "-o" | "--output" => {
                        i += 1;
                        out_path = Some(PathBuf::from(
                            args.get(i)
                                .ok_or_else(|| "-o requires `<recipe.json>`".to_owned())?,
                        ));
                    }
                    arg if !arg.starts_with('-') => {
                        if base_path.is_none() {
                            base_path = Some(PathBuf::from(arg));
                        } else if mod_path.is_none() {
                            mod_path = Some(PathBuf::from(arg));
                        } else {
                            return Err(format!("unexpected argument `{arg}` for `afdec recipe export`"));
                        }
                    }
                    other => {
                        return Err(format!(
                            "unexpected argument `{other}` for `afdec recipe export`"
                        ));
                    }
                }
                i += 1;
            }
            let bp = base_path.ok_or_else(|| "afdec recipe export requires `<base> <modified>`".to_owned())?;
            let mp = mod_path.ok_or_else(|| "afdec recipe export requires `<modified>`".to_owned())?;
            let engine = Engine::new();
            let hb = engine
                .workspace_open(
                    &WorkspaceOpenRequest {
                        path: bp,
                        max_depth: 8,
                        alias: if mp.is_dir() { None } else { Some("main".to_owned()) },
                    },
                    None,
                )
                .map_err(|e| e.to_string())?;
            let hm = engine
                .workspace_open(
                    &WorkspaceOpenRequest {
                        path: mp,
                        max_depth: 8,
                        alias: if hb.overview.movie_count > 1 {
                            None
                        } else {
                            Some("main".to_owned())
                        },
                    },
                    None,
                )
                .map_err(|e| e.to_string())?;
            let gb = engine.snapshot_graph(hb.workspace_id).map_err(|e| e.to_string())?;
            let gm = engine.snapshot_graph(hm.workspace_id).map_err(|e| e.to_string())?;
            let recipe = extract_recipe(&gb, &gm, RecipeMetadata::new(name)).map_err(|e| e.to_string())?;
            let json_text = recipe.to_json_pretty().map_err(|e| e.to_string())?;
            if let Some(p) = out_path {
                write_file_atomic_parent(&p, json_text.as_bytes())?;
                println!(
                    "Exported SemanticPatchRecipe `{}` ({} step(s), {} symbol anchor(s)) -> {}",
                    recipe.metadata.name,
                    recipe.steps.len(),
                    recipe.symbol_anchors.len(),
                    p.display()
                );
            } else {
                println!("{json_text}");
            }
            Ok(ExitCode::SUCCESS)
        }
        "apply" => {
            let mut target_path: Option<PathBuf> = None;
            let mut recipe_path: Option<PathBuf> = None;
            let mut out_path: Option<PathBuf> = None;
            let mut apply_opts = RecipeApplyOptions::default();
            let mut verify_reparse = false;
            let mut as_json = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--recipe" => {
                        i += 1;
                        recipe_path = Some(PathBuf::from(
                            args.get(i)
                                .ok_or_else(|| "--recipe requires `<recipe.json>`".to_owned())?,
                        ));
                    }
                    "--param" => {
                        i += 1;
                        let kv = args
                            .get(i)
                            .ok_or_else(|| "--param requires `<key=value>`".to_owned())?;
                        let (k, v) = kv
                            .split_once('=')
                            .ok_or_else(|| format!("invalid --param `{kv}`; expected `key=value`"))?;
                        apply_opts
                            .parameters
                            .insert(k.trim().to_owned(), parse_cli_param_value(v.trim()));
                    }
                    "--verify-reparse" => verify_reparse = true,
                    "--json" => as_json = true,
                    "-o" | "--output" => {
                        i += 1;
                        out_path = Some(PathBuf::from(
                            args.get(i)
                                .ok_or_else(|| "-o requires `<out_swf_or_dir>`".to_owned())?,
                        ));
                    }
                    arg if !arg.starts_with('-') && target_path.is_none() => {
                        target_path = Some(PathBuf::from(arg));
                    }
                    other => {
                        return Err(format!(
                            "unexpected argument `{other}` for `afdec recipe apply`"
                        ));
                    }
                }
                i += 1;
            }
            let tp = target_path.ok_or_else(|| "afdec recipe apply requires `<target_swf_or_dir>`".to_owned())?;
            let rp = recipe_path.ok_or_else(|| "afdec recipe apply requires `--recipe <recipe.json>`".to_owned())?;
            let op = out_path.ok_or_else(|| "afdec recipe apply requires `-o <out_swf_or_dir>`".to_owned())?;
            let recipe_json = fs::read_to_string(&rp)
                .map_err(|e| format!("failed to read recipe `{}`: {e}", rp.display()))?;
            let recipe = SemanticPatchRecipe::from_json_str(&recipe_json).map_err(|e| e.to_string())?;
            let engine = Engine::new();
            let h = engine
                .workspace_open(
                    &WorkspaceOpenRequest {
                        path: tp,
                        max_depth: 8,
                        alias: None,
                    },
                    None,
                )
                .map_err(|e| e.to_string())?;
            let res = engine
                .recipe_apply(
                    h.workspace_id,
                    TxContext::default(),
                    &recipe,
                    &apply_opts,
                    ApplyBatchOptions {
                        dry_run: false,
                        verify_reparse,
                        description: None,
                    },
                    &[],
                    &VisualDiffOptions::default(),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let saved = engine
                .workspace_save(
                    h.workspace_id,
                    &WorkspaceSaveRequest {
                        output_path: op.clone(),
                        movie_alias: None,
                        compression: None,
                        compact_pools: false,
                        preserve_trailing_bytes: true,
                    },
                )
                .map_err(|e| e.to_string())?;
            if as_json {
                let payload = serde_json::json!({
                    "revision_id": res.revision_id,
                    "executed_steps": res.execution_report.executed_steps,
                    "verify_ok": res.verify_report.ok,
                    "saved_files": saved.saved_files,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Applied recipe `{}` ({} step(s), verify_ok={}) -> {} file(s) at {}",
                    recipe.metadata.name,
                    res.execution_report.executed_steps.len(),
                    res.verify_report.ok,
                    saved.saved_files.len(),
                    op.display()
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!(
            "unknown `afdec recipe` subcommand `{other}`; expected `export` or `apply`"
        )),
    }
}

fn cmd_compile_patch(args: &[String]) -> Result<ExitCode, String> {
    let mut host_path: Option<PathBuf> = None;
    let mut vm: Option<AuthorVmKind> = None;
    let mut entry_class: Option<String> = None;
    let mut swf_version: Option<u8> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut src_paths: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: afdec compile-patch [--host <swf_or_dir>] --vm <avm1|avm2> [--entry-class <qname>] [--swf-version <n>] <src.as...> -o <patch.swf>"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--host" => {
                i += 1;
                host_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "--host requires `<swf_or_dir>`".to_owned())?,
                ));
            }
            "--vm" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--vm requires `avm1` or `avm2`".to_owned())?;
                vm = Some(match v.to_ascii_lowercase().as_str() {
                    "avm1" | "as1" | "as2" => AuthorVmKind::Avm1,
                    "avm2" | "as3" => AuthorVmKind::Avm2,
                    other => return Err(format!("invalid --vm `{other}`; expected `avm1` or `avm2`")),
                });
            }
            "--entry-class" => {
                i += 1;
                entry_class = Some(
                    args.get(i)
                        .ok_or_else(|| "--entry-class requires `<qname>`".to_owned())?
                        .clone(),
                );
            }
            "--swf-version" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "--swf-version requires a u8".to_owned())?;
                swf_version = Some(
                    v.parse::<u8>()
                        .map_err(|_| format!("invalid --swf-version `{v}`"))?,
                );
            }
            "-o" | "--output" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "-o requires `<patch.swf>`".to_owned())?,
                ));
            }
            arg if !arg.starts_with('-') => src_paths.push(PathBuf::from(arg)),
            other => {
                return Err(format!(
                    "unexpected argument `{other}` for `afdec compile-patch`"
                ));
            }
        }
        i += 1;
    }

    let vm = vm.ok_or_else(|| "afdec compile-patch requires `--vm <avm1|avm2>`".to_owned())?;
    let out_path =
        out_path.ok_or_else(|| "afdec compile-patch requires `-o <patch.swf>`".to_owned())?;
    if src_paths.is_empty() {
        return Err("afdec compile-patch requires at least one `<src.as>` file".to_owned());
    }

    let mut sources = Vec::with_capacity(src_paths.len());
    for sp in &src_paths {
        let src = fs::read_to_string(sp)
            .map_err(|e| format!("failed to read `{}`: {e}", sp.display()))?;
        sources.push(PatchSourceFile {
            virtual_path: sp.display().to_string(),
            source: src,
        });
    }

    let engine = Engine::new();
    let host_ws_id = if let Some(hp) = host_path {
        let h = engine
            .workspace_open(
                &WorkspaceOpenRequest {
                    path: hp,
                    max_depth: 8,
                    alias: None,
                },
                None,
            )
            .map_err(|e| e.to_string())?;
        Some(h.workspace_id)
    } else {
        None
    };

    let req = PatchCompileRequest {
        vm,
        sources,
        entry_class,
        swf_version: swf_version.unwrap_or(0),
        compression: AuthorCompression::Zlib,
        target_movie: None,
        abc_name: None,
    };

    let out = engine
        .compile_patch_swf(host_ws_id, &req)
        .map_err(|e| e.to_string())?;
    write_file_atomic_parent(&out_path, &out.swf_bytes)?;
    println!(
        "Compiled {:?} Patch SWF ({} bytes, {} unit(s), verify_ok={}) in {:.2} ms -> {}",
        out.vm,
        out.swf_bytes.len(),
        out.compiled_units,
        out.verify_report.ok,
        out.compile_and_verify_ms,
        out_path.display()
    );
    Ok(ExitCode::SUCCESS)
}

fn write_file_atomic_parent(path: &Path, bytes: &[u8]) -> Result<(), String> {
    afdec_engine::afdec_author::output::write_atomic(path, bytes)
        .map_err(|e| format!("failed to write `{}`: {e}", path.display()))
}
