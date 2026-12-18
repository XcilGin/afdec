//! End-to-end `Afdec-AS2` compiler pipeline:
//! `parse -> codegen -> 3-tier ConstantPool planner -> Branch Relaxation & Trampoline Islands -> mandatory AVM1 static verification`.

pub mod codegen;
pub mod cpool;
pub mod relax;

use crate::ast::As2Program;
use crate::cluster::{TimelineCodeCluster, WritebackOptions};
use crate::compile::codegen::Codegen;
use crate::compile::cpool::{plan_and_lower_constant_pool_with_version, CPoolPlanStats};
use crate::compile::relax::relax_and_encode;
use crate::error::As2DialectError;
use crate::syntax::parse_as2_program_with_codepage;
use crate::verify::verify_actions;
use afdec_core::{AfdecUri, As2Target, VerifyReport};
use afdec_swf::{SwfCodepage, SwfContainer};

/// Compilation options for `Afdec-AS2` -> AVM1 bytecode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileOptions {
    pub swf_version: u8,
    pub use_constant_pool: bool,
    pub deobfuscate: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            swf_version: 8,
            use_constant_pool: true,
            deobfuscate: false,
        }
    }
}

/// Output of [`compile_as2_program`] or [`compile_as2_source`].
#[derive(Debug, Clone)]
pub struct CompileAs2Result {
    pub bytes: Vec<u8>,
    pub cpool_stats: CPoolPlanStats,
    pub relaxed_ifs: usize,
    pub trampolines_inserted: usize,
    pub relax_passes: usize,
    pub verify_report: VerifyReport,
}

/// Compiles a parsed [`As2Program`] to verified AVM1 bytecode.
pub fn compile_as2_program(
    program: &As2Program,
    options: CompileOptions,
    uri: &AfdecUri,
) -> Result<CompileAs2Result, As2DialectError> {
    let pre_pool = Codegen::new(options.swf_version).compile_program(program)?;
    let use_cpool = options.use_constant_pool && options.swf_version >= 5;
    let (sym_items, cpool_stats) =
        plan_and_lower_constant_pool_with_version(pre_pool, use_cpool, options.swf_version);
    let relaxed = relax_and_encode(sym_items)?;

    let verify_report = verify_actions(&relaxed.bytes, options.swf_version, uri.clone());
    if !verify_report.ok {
        return Err(As2DialectError::VerificationFailed {
            report: verify_report,
        });
    }

    Ok(CompileAs2Result {
        bytes: relaxed.bytes,
        cpool_stats,
        relaxed_ifs: relaxed.relaxed_ifs,
        trampolines_inserted: relaxed.trampolines_inserted,
        relax_passes: relaxed.passes,
        verify_report,
    })
}

/// Parses and compiles `Afdec-AS2` source text to verified AVM1 bytecode.
pub fn compile_as2_source(
    source: &str,
    options: CompileOptions,
    uri: &AfdecUri,
) -> Result<CompileAs2Result, As2DialectError> {
    compile_as2_source_with_codepage(source, options, SwfCodepage::Utf8, uri)
}

/// Parses and compiles `Afdec-AS2` source text using `codepage` for unescaped non-ASCII literals in SWF `<= 5`.
pub fn compile_as2_source_with_codepage(
    source: &str,
    options: CompileOptions,
    codepage: SwfCodepage,
    uri: &AfdecUri,
) -> Result<CompileAs2Result, As2DialectError> {
    let effective_cp = if options.swf_version <= 5 {
        codepage
    } else {
        SwfCodepage::Utf8
    };
    let program = parse_as2_program_with_codepage(source, effective_cp)?;
    compile_as2_program(&program, options, uri)
}

/// Parses, compiles, statically verifies, and surgically writes `source` into `target` within
/// `cluster` & `container` (honoring `options.deobfuscate` and syncing `on`/`onClipEvent` triggers).
pub fn compile_and_write_entry(
    container: &mut SwfContainer,
    cluster: &mut TimelineCodeCluster,
    target: &As2Target,
    source: &str,
    options: CompileOptions,
    movie_alias: &str,
) -> Result<CompileAs2Result, As2DialectError> {
    let uri = AfdecUri::as2(movie_alias, target.clone());
    let mut opts = options;
    if opts.swf_version == 0 {
        opts.swf_version = container.header.version;
    }
    let effective_cp = if opts.swf_version <= 5 {
        container.detect_legacy_codepage()
    } else {
        SwfCodepage::Utf8
    };
    let program = parse_as2_program_with_codepage(source, effective_cp)?;
    let event_trigger = if program.items.len() == 1 {
        match &program.items[0] {
            crate::ast::As2Item::EventHandler(ev) => Some(&ev.trigger),
            _ => None,
        }
    } else {
        None
    };
    let compiled = compile_as2_program(&program, opts, &uri)?;
    crate::cluster::write_entry_bytes_with_trigger_to_swf(
        container,
        cluster,
        target,
        compiled.bytes.clone(),
        event_trigger,
        WritebackOptions {
            deobfuscate: opts.deobfuscate,
        },
    )?;
    Ok(compiled)
}
