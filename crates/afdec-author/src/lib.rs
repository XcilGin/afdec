//! Layer 4 (Milestone M4-B): Native SWF From-Scratch Authoring (`MovieBuilder`) and
//! Host-Context-Aware Millisecond `Patch SWF` Compiler (`PatchCompiler`), replacing `ffdec_lib`
//! and Flex SDK (`docs/spec/03-dual-vm-ir-dialect-and-verifier.md` §4).
//!
//! Design axioms: `#![forbid(unsafe_code)]`, 100% synchronous `Send + Sync`, zero global mutable
//! state, mandatory `avmplus` / AVM1 / SWF container verification before emitting any SWF bytes.

#![forbid(unsafe_code)]

pub mod asset_bundle;
pub mod builder;
pub mod combiner;
pub mod error;
pub mod host_bundle;
pub mod output;
pub mod patch_compiler;
pub mod recipe;

pub use asset_bundle::{
    build_define_sound_tag, export_asset_bundle, AssetBundleExportOptions, AssetBundleExportOutput,
    EncodedSoundMeta,
};
pub use builder::{
    AuthorCompression, AuthorSourceUnit, AuthorVmKind, MovieBuildSpec, MovieBuilder,
};
pub use combiner::{
    combine_multi_swf, CombineSwfItem, HostCombineSwfOutput, HostCombineSwfRequest,
};
pub use error::AuthorError;
pub use host_bundle::{
    export_host_bundle, mark_abc_method_entries, prepare_host_swf, HostExportBundleOutput,
    HostExportBundleRequest, HostPrepareSwfOutput, HostPrepareSwfRequest, HostStartupPatch,
    FAM_META_TAG_CODE, FDB_LABEL_PREFIX,
};
pub use patch_compiler::{
    PatchCompileOutput, PatchCompileRequest, PatchCompiler, PatchDomainEnv, PatchSourceFile,
};
pub use recipe::{
    apply_recipe_to_graph, extract_recipe, relocate_recipe, relocate_recipe_with_options,
    As2UnitAnchorKind, BitmapAssetPayload, CodeMemberKind, CodeTargetAnchor,
    DeclarativeTimelineOp, ExecutedRecipeStepSummary, LogicalSymbolEntry, LogicalSymbolId,
    MovieTargetAnchor, RecipeApplyOptions, RecipeExecutionReport, RecipeMetadata, RecipeParamValue,
    RecipeStep, RecipeStepOp, RelocatedRecipePlan, RelocatedStepTarget, RelocatedSymbolBinding,
    SemanticPatchRecipe, SemanticTargetAnchor, SymbolGeometrySignature, SymbolTargetAnchor,
    VgButtonStateKind, VgSymbolRefBinding, SEMANTIC_RECIPE_SCHEMA_VERSION,
};

// Compile-time `Send + Sync` guarantee across all public authoring types.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MovieBuilder>();
    assert_send_sync::<MovieBuildSpec>();
    assert_send_sync::<PatchCompiler>();
    assert_send_sync::<PatchCompileRequest>();
    assert_send_sync::<PatchCompileOutput>();
    assert_send_sync::<AuthorError>();
};
