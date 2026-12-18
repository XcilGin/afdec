//! Cross-VM Structural Micro-Patch Orchestrator (`docs/spec/03-dual-vm-ir-dialect-and-verifier.md` §3):
//! unifies `wrap_method`, `add_trait`, `remove_trait`, `patch_constant`, `inject_frame_script`,
//! and `replace_basic_block` over both AVM1 and AVM2 with static verification, `ApplicationDomainIndex`
//! hierarchy injection, `blake3` fingerprint updates, and `< 1 ms` incremental `XrefGraph` hot-updates.

use crate::domain::ApplicationDomainIndex;
use crate::error::GraphError;
use crate::movie::{MovieSnapshot, VmKind};
use crate::workspace::{ExternalUrlResolution, WorkspaceGraph};
use crate::xref::{
    index_movie_xrefs, refresh_as2_unit_xrefs, refresh_as3_method_xrefs, XrefDepKey,
    XrefExtractContext, XrefNodeId,
};
use afdec_avm1::patch::{
    avm1_inject_frame_script, avm1_patch_constant, avm1_replace_basic_block, avm1_wrap_method,
    Avm1BlockPayload, Avm1BlockRange, Avm1ConstantSelector, Avm1ConstantValue,
    Avm1FrameInjectPlacement, Avm1WrapMode,
};
use afdec_avm2::codec::{write_abc_to_swf, AbcEmitOptions};
use afdec_avm2::patch::{
    avm2_add_trait, avm2_inject_frame_script, avm2_patch_constant, avm2_remove_trait,
    avm2_replace_basic_block, avm2_wrap_method, Avm2BlockPayload, Avm2BlockRange,
    Avm2ConstantSelector, Avm2ConstantTarget, Avm2ConstantValue, Avm2FrameInjectPlacement,
    Avm2WrapMode,
};
use afdec_core::{
    AfdecUri, As2Target, CharacterId, EntityTarget, MethodId, MovieId, SymbolTarget, VerifyReport,
};
use afdec_swf::verify_container;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Wrapping mode for `StructuralPatchOp::WrapMethod` across AVM1 & AVM2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum MethodWrapMode {
    Before {
        before_stmts: String,
    },
    After {
        #[serde(skip_serializing_if = "Option::is_none")]
        result_var: Option<String>,
        after_stmts: String,
    },
    Around {
        #[serde(skip_serializing_if = "Option::is_none")]
        orig_alias: Option<String>,
        wrapper_body: String,
    },
}

/// Scalar/string constant literal for `StructuralPatchOp::PatchConstant`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum ConstantValue {
    Int(i32),
    Uint(u32),
    Number(f64),
    String(String),
    Bool(bool),
}

/// Selector locating constant(s) to replace in `StructuralPatchOp::PatchConstant`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "by", rename_all = "snake_case")]
pub enum ConstantSelector {
    BytecodeOffset {
        offset: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        push_item_index: Option<usize>,
    },
    MatchValue {
        expected: ConstantValue,
        #[serde(skip_serializing_if = "Option::is_none")]
        occurrence: Option<usize>,
    },
}

/// Injection placement for `StructuralPatchOp::InjectFrameScript`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FrameInjectPlacement {
    Prepend,
    Append,
    Replace,
}

/// CFG basic-block range selector for `StructuralPatchOp::ReplaceBasicBlock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "by", rename_all = "snake_case")]
pub enum BlockRangeSelector {
    BlockIds {
        start_block: u32,
        end_block: u32,
    },
    BytecodeSpan {
        start_offset: u32,
        end_offset: u32,
    },
}

/// Replacement payload for `StructuralPatchOp::ReplaceBasicBlock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "source", rename_all = "snake_case")]
pub enum BlockReplacementPayload {
    Asm(String),
    Statements(String),
}

/// High-frequency dual-VM structural micro-patch operations (`docs/spec/03` §3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum StructuralPatchOp {
    /// Wraps an AVM2 method (`swf://<m>/as3/<Class>#<member>`) or AVM1 function/method
    /// (`swf://<m>/as2/<target>` + `function_name`), preserving the original under `__afdec_orig_*`.
    WrapMethod {
        #[serde(skip_serializing_if = "Option::is_none")]
        function_name: Option<String>,
        mode: MethodWrapMode,
    },
    /// Adds a field/const/getter/setter/method trait to an AVM2 class (`swf://<m>/as3/<Class>`).
    AddTrait { member_source: String },
    /// Removes a trait from an AVM2 class (`swf://<m>/as3/<Class>` or `swf://<m>/as3/<Class>#<member>`).
    RemoveTrait {
        #[serde(skip_serializing_if = "Option::is_none")]
        member_name: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_static: Option<bool>,
    },
    /// Replaces scalar/string constant(s) in-place inside an AVM2 method/slot or AVM1 unit.
    PatchConstant {
        selector: ConstantSelector,
        new_value: ConstantValue,
    },
    /// Injects a frame script on a Stage or `DefineSprite` symbol (`swf://<m>/stage` or `swf://<m>/symbol/<id|name>`).
    InjectFrameScript {
        frame: u16,
        placement: FrameInjectPlacement,
        source: String,
    },
    /// Replaces a single-entry CFG basic-block range inside an AVM2 method or AVM1 unit.
    ReplaceBasicBlock {
        range: BlockRangeSelector,
        payload: BlockReplacementPayload,
    },
}

/// Structured result of applying a [`StructuralPatchOp`] to a [`WorkspaceGraph`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct StructuralPatchResult {
    pub target_uri: AfdecUri,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_bridge_name: Option<String>,
    pub detail: String,
    pub verify_report: VerifyReport,
    pub refreshed_xref_owners: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_content_hash: Option<String>,
}

impl WorkspaceGraph {
    /// Applies a verified structural micro-patch (`wrap_method`, `add_trait`, `remove_trait`,
    /// `patch_constant`, `inject_frame_script`, `replace_basic_block`) atomically to `uri`,
    /// synchronizing SWF bytes, `ApplicationDomainIndex`, `blake3` hashes, and `XrefGraph`.
    pub fn apply_structural_patch(
        &mut self,
        uri: &AfdecUri,
        op: StructuralPatchOp,
    ) -> Result<StructuralPatchResult, GraphError> {
        let mid = self.movie_id_by_alias(&uri.movie)?;
        let movie_arc = self
            .movies
            .get(&mid)
            .ok_or_else(|| GraphError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            })?
            .clone();

        match op {
            StructuralPatchOp::WrapMethod {
                function_name,
                mode,
            } => self.apply_wrap_method(mid, movie_arc, uri, function_name, &mode),
            StructuralPatchOp::AddTrait { member_source } => {
                self.apply_add_trait(mid, movie_arc, uri, &member_source)
            }
            StructuralPatchOp::RemoveTrait {
                member_name,
                is_static,
            } => self.apply_remove_trait(mid, movie_arc, uri, member_name, is_static),
            StructuralPatchOp::PatchConstant {
                selector,
                new_value,
            } => self.apply_patch_constant(mid, movie_arc, uri, &selector, &new_value),
            StructuralPatchOp::InjectFrameScript {
                frame,
                placement,
                source,
            } => self.apply_inject_frame_script(mid, movie_arc, uri, frame, placement, &source),
            StructuralPatchOp::ReplaceBasicBlock { range, payload } => {
                self.apply_replace_basic_block(mid, movie_arc, uri, &range, &payload)
            }
        }
    }

    fn apply_wrap_method(
        &mut self,
        mid: MovieId,
        movie_arc: Arc<MovieSnapshot>,
        uri: &AfdecUri,
        function_name: Option<String>,
        mode: &MethodWrapMode,
    ) -> Result<StructuralPatchResult, GraphError> {
        match &uri.entity {
            EntityTarget::As3 { class_name, member } => {
                let anchor = member
                    .as_deref()
                    .or(function_name.as_deref())
                    .ok_or_else(|| {
                        GraphError::InvalidOperation(
                            "wrap_method on AS3 URI requires `#member` anchor or `function_name`"
                                .to_owned(),
                        )
                    })?;
                let (member_name, ns_anchor) = MovieSnapshot::parse_member_anchor(anchor);
                let (abc_idx, cidx) = movie_arc.find_as3_class(class_name).ok_or_else(|| {
                    GraphError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: Vec::new(),
                    }
                })?;

                let mut working = (*movie_arc).clone();
                let avm2_mode = to_avm2_wrap_mode(mode);
                let outcome = avm2_wrap_method(
                    &mut working.abcs[abc_idx],
                    class_name,
                    member_name,
                    ns_anchor,
                    &avm2_mode,
                    Some(self.app_domains.as_ref()),
                    &working.alias,
                )?;
                write_abc_to_swf(
                    &mut working.container,
                    &working.abcs[abc_idx],
                    &AbcEmitOptions::default(),
                )?;
                verify_swf_ok(&working)?;

                let mut extra_methods = outcome.touched_method_indices.clone();
                if let Some(orig_midx) = outcome.replaced_method_idx {
                    if !extra_methods.contains(&orig_midx) {
                        extra_methods.push(orig_midx);
                    }
                }

                working.refresh_abc_classes_hashes(
                    abc_idx,
                    &[cidx],
                    movie_arc.abcs.get(abc_idx),
                );
                let new_hash = working
                    .entity_hashes
                    .get(uri)
                    .map(|fp| fp.content_hash.clone());
                let updated = Arc::new(working);
                self.movies.insert(mid, updated);

                let refreshed = self.sync_after_as3_class_or_abc_edit(
                    mid,
                    abc_idx,
                    &[cidx],
                    &extra_methods,
                    movie_arc.abcs.get(abc_idx),
                );
                Ok(StructuralPatchResult {
                    target_uri: uri.clone(),
                    created_bridge_name: outcome.created_bridge_name,
                    detail: outcome.detail,
                    verify_report: outcome.verify_report,
                    refreshed_xref_owners: refreshed,
                    new_content_hash: new_hash,
                })
            }
            EntityTarget::As2(target) => {
                let fn_name = function_name.as_deref().ok_or_else(|| {
                    GraphError::InvalidOperation(
                        "wrap_method on AS2 URI requires `function_name`".to_owned(),
                    )
                })?;
                let prev_cpool = Self::movie_fallback_cpool(&movie_arc);
                let prev_as2_count = movie_arc.as2_units.len();
                let mut working = (*movie_arc).clone();
                let avm1_mode = to_avm1_wrap_mode(mode);
                let outcome = avm1_wrap_method(
                    &mut working.container,
                    &mut working.avm1_clusters,
                    target,
                    fn_name,
                    &avm1_mode,
                    &working.alias,
                )?;
                verify_swf_ok(&working)?;

                let owner = as2_target_owner(target);
                working.refresh_after_avm1_mutation(Some(owner));
                let new_hash = working
                    .entity_hashes
                    .get(uri)
                    .map(|fp| fp.content_hash.clone());
                let updated = Arc::new(working);
                self.movies.insert(mid, updated);

                let refreshed = self.sync_after_avm1_edit(
                    mid,
                    Some(target),
                    &prev_cpool,
                    false,
                    prev_as2_count,
                    Some(owner),
                );
                Ok(StructuralPatchResult {
                    target_uri: uri.clone(),
                    created_bridge_name: outcome.created_bridge_name,
                    detail: outcome.detail,
                    verify_report: outcome.verify_report,
                    refreshed_xref_owners: refreshed,
                    new_content_hash: new_hash,
                })
            }
            _ => Err(GraphError::InvalidOperation(format!(
                "wrap_method requires an `as3/` or `as2/` URI, got `{uri}`"
            ))),
        }
    }

    fn apply_add_trait(
        &mut self,
        mid: MovieId,
        movie_arc: Arc<MovieSnapshot>,
        uri: &AfdecUri,
        member_source: &str,
    ) -> Result<StructuralPatchResult, GraphError> {
        let EntityTarget::As3 { class_name, .. } = &uri.entity else {
            return Err(GraphError::InvalidOperation(format!(
                "add_trait requires an `as3/<Class>` URI, got `{uri}`"
            )));
        };
        let (abc_idx, cidx) = movie_arc.find_as3_class(class_name).ok_or_else(|| {
            GraphError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            }
        })?;

        let mut working = (*movie_arc).clone();
        let outcome = avm2_add_trait(
            &mut working.abcs[abc_idx],
            class_name,
            member_source,
            Some(self.app_domains.as_ref()),
            &working.alias,
        )?;
        write_abc_to_swf(
            &mut working.container,
            &working.abcs[abc_idx],
            &AbcEmitOptions::default(),
        )?;
        verify_swf_ok(&working)?;

        working.refresh_abc_classes_hashes(
            abc_idx,
            &[cidx],
            movie_arc.abcs.get(abc_idx),
        );
        let class_uri = AfdecUri::as3(&working.alias, class_name, None);
        let new_hash = working
            .entity_hashes
            .get(&class_uri)
            .map(|fp| fp.content_hash.clone());
        let updated = Arc::new(working);
        self.movies.insert(mid, updated);

        let refreshed = self.sync_after_as3_class_or_abc_edit(
            mid,
            abc_idx,
            &[cidx],
            &outcome.touched_method_indices,
            movie_arc.abcs.get(abc_idx),
        );
        Ok(StructuralPatchResult {
            target_uri: uri.clone(),
            created_bridge_name: outcome.created_bridge_name,
            detail: outcome.detail,
            verify_report: outcome.verify_report,
            refreshed_xref_owners: refreshed,
            new_content_hash: new_hash,
        })
    }

    fn apply_remove_trait(
        &mut self,
        mid: MovieId,
        movie_arc: Arc<MovieSnapshot>,
        uri: &AfdecUri,
        member_name_opt: Option<String>,
        is_static: Option<bool>,
    ) -> Result<StructuralPatchResult, GraphError> {
        let EntityTarget::As3 { class_name, member } = &uri.entity else {
            return Err(GraphError::InvalidOperation(format!(
                "remove_trait requires an `as3/<Class>[#<member>]` URI, got `{uri}`"
            )));
        };
        let anchor = member
            .as_deref()
            .or(member_name_opt.as_deref())
            .ok_or_else(|| {
                GraphError::InvalidOperation(
                    "remove_trait requires `#member` anchor or `member_name`".to_owned(),
                )
            })?;
        let (member_name, ns_anchor) = MovieSnapshot::parse_member_anchor(anchor);
        let (abc_idx, cidx) = movie_arc.find_as3_class(class_name).ok_or_else(|| {
            GraphError::UriNotFound {
                uri: uri.to_string(),
                suggestions: Vec::new(),
            }
        })?;

        let mut working = (*movie_arc).clone();
        let outcome = avm2_remove_trait(
            &mut working.abcs[abc_idx],
            class_name,
            member_name,
            ns_anchor,
            is_static,
            Some(self.app_domains.as_ref()),
            &working.alias,
        )?;
        write_abc_to_swf(
            &mut working.container,
            &working.abcs[abc_idx],
            &AbcEmitOptions::default(),
        )?;
        verify_swf_ok(&working)?;

        working.refresh_abc_classes_hashes(
            abc_idx,
            &[cidx],
            movie_arc.abcs.get(abc_idx),
        );
        let class_uri = AfdecUri::as3(&working.alias, class_name, None);
        let new_hash = working
            .entity_hashes
            .get(&class_uri)
            .map(|fp| fp.content_hash.clone());
        let updated = Arc::new(working);
        self.movies.insert(mid, updated);

        let refreshed = self.sync_after_as3_class_or_abc_edit(
            mid,
            abc_idx,
            &[cidx],
            &outcome.touched_method_indices,
            movie_arc.abcs.get(abc_idx),
        );
        Ok(StructuralPatchResult {
            target_uri: uri.clone(),
            created_bridge_name: outcome.created_bridge_name,
            detail: outcome.detail,
            verify_report: outcome.verify_report,
            refreshed_xref_owners: refreshed,
            new_content_hash: new_hash,
        })
    }

    fn apply_patch_constant(
        &mut self,
        mid: MovieId,
        movie_arc: Arc<MovieSnapshot>,
        uri: &AfdecUri,
        selector: &ConstantSelector,
        new_value: &ConstantValue,
    ) -> Result<StructuralPatchResult, GraphError> {
        match &uri.entity {
            EntityTarget::As3 { class_name, member } => {
                let anchor = member.as_deref().ok_or_else(|| {
                    GraphError::InvalidOperation(
                        "patch_constant on AS3 URI requires `#member` anchor".to_owned(),
                    )
                })?;
                let (member_name, ns_anchor) = MovieSnapshot::parse_member_anchor(anchor);
                let (abc_idx, cidx) = movie_arc.find_as3_class(class_name).ok_or_else(|| {
                    GraphError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: Vec::new(),
                    }
                })?;

                let mut working = (*movie_arc).clone();
                let target = Avm2ConstantTarget::ClassMember {
                    class_qname: class_name.clone(),
                    member_name: member_name.to_owned(),
                    ns_anchor,
                };
                let avm2_sel = to_avm2_const_selector(selector);
                let avm2_val = to_avm2_const_value(new_value);
                let outcome = avm2_patch_constant(
                    &mut working.abcs[abc_idx],
                    target,
                    &avm2_sel,
                    &avm2_val,
                    Some(self.app_domains.as_ref()),
                    &working.alias,
                )?;
                let abc_id = working.abcs[abc_idx].abc_id;
                write_abc_to_swf(
                    &mut working.container,
                    &working.abcs[abc_idx],
                    &AbcEmitOptions::default(),
                )?;
                verify_swf_ok(&working)?;

                if outcome.touched_method_indices.len() == 1 {
                    working.refresh_as3_method_hash(
                        abc_idx,
                        cidx,
                        outcome.touched_method_indices[0],
                    );
                } else {
                    working.refresh_abc_classes_hashes(
                        abc_idx,
                        &[cidx],
                        movie_arc.abcs.get(abc_idx),
                    );
                }
                let new_hash = working
                    .entity_hashes
                    .get(uri)
                    .map(|fp| fp.content_hash.clone());
                let updated = Arc::new(working);
                self.movies.insert(mid, updated.clone());

                let refreshed = self.hot_refresh_as3_methods(
                    &updated,
                    abc_id,
                    &outcome.touched_method_indices,
                );
                Ok(StructuralPatchResult {
                    target_uri: uri.clone(),
                    created_bridge_name: outcome.created_bridge_name,
                    detail: outcome.detail,
                    verify_report: outcome.verify_report,
                    refreshed_xref_owners: refreshed,
                    new_content_hash: new_hash,
                })
            }
            EntityTarget::As2(target) => {
                let prev_cpool = Self::movie_fallback_cpool(&movie_arc);
                let prev_as2_count = movie_arc.as2_units.len();
                let mut working = (*movie_arc).clone();
                let avm1_sel = to_avm1_const_selector(selector);
                let avm1_val = to_avm1_const_value(new_value);
                let outcome = avm1_patch_constant(
                    &mut working.container,
                    &mut working.avm1_clusters,
                    target,
                    &avm1_sel,
                    &avm1_val,
                    &working.alias,
                )?;
                verify_swf_ok(&working)?;

                let owner = as2_target_owner(target);
                working.refresh_after_avm1_mutation(Some(owner));
                let new_hash = working
                    .entity_hashes
                    .get(uri)
                    .map(|fp| fp.content_hash.clone());
                let updated = Arc::new(working);
                self.movies.insert(mid, updated);

                let refreshed = self.sync_after_avm1_edit(
                    mid,
                    Some(target),
                    &prev_cpool,
                    false,
                    prev_as2_count,
                    Some(owner),
                );
                Ok(StructuralPatchResult {
                    target_uri: uri.clone(),
                    created_bridge_name: outcome.created_bridge_name,
                    detail: outcome.detail,
                    verify_report: outcome.verify_report,
                    refreshed_xref_owners: refreshed,
                    new_content_hash: new_hash,
                })
            }
            _ => Err(GraphError::InvalidOperation(format!(
                "patch_constant requires an `as3/` or `as2/` URI, got `{uri}`"
            ))),
        }
    }

    fn apply_inject_frame_script(
        &mut self,
        mid: MovieId,
        movie_arc: Arc<MovieSnapshot>,
        uri: &AfdecUri,
        frame: u16,
        placement: FrameInjectPlacement,
        source: &str,
    ) -> Result<StructuralPatchResult, GraphError> {
        let sym_target = match &uri.entity {
            EntityTarget::Stage => SymbolTarget::Stage,
            EntityTarget::Symbol(sel) => SymbolTarget::Symbol(sel.clone()),
            _ => {
                return Err(GraphError::InvalidOperation(format!(
                    "inject_frame_script requires a `stage` or `symbol/` URI, got `{uri}`"
                )));
            }
        };
        let char_id = movie_arc.resolve_symbol_target(&sym_target)?;
        let use_avm2 = movie_arc.vm == VmKind::Avm2
            || movie_arc.as3_symbol_bindings.contains_key(&char_id);

        let mut working = (*movie_arc).clone();
        if use_avm2 {
            let old_binding = movie_arc.as3_symbol_bindings.get(&char_id).cloned();
            let avm2_place = match placement {
                FrameInjectPlacement::Prepend => Avm2FrameInjectPlacement::Prepend,
                FrameInjectPlacement::Append => Avm2FrameInjectPlacement::Append,
                FrameInjectPlacement::Replace => Avm2FrameInjectPlacement::Replace,
            };
            let outcome = avm2_inject_frame_script(
                &mut working.container,
                &mut working.abcs,
                char_id,
                frame,
                avm2_place,
                source,
                Some(self.app_domains.as_ref()),
                &working.alias,
            )?;
            working.rescan_as3_symbol_bindings();
            let new_binding = working.as3_symbol_bindings.get(&char_id).cloned();

            let located = new_binding
                .as_deref()
                .and_then(|q| working.find_as3_class(q))
                .or_else(|| {
                    outcome
                        .touched_class_idx
                        .and_then(|ci| working.abcs.len().checked_sub(1).map(|ai| (ai, ci)))
                });
            if let Some((abc_idx, cidx)) = located {
                working.refresh_abc_classes_hashes(
                    abc_idx,
                    &[cidx],
                    movie_arc.abcs.get(abc_idx),
                );
            } else {
                working.refresh_after_avm2_mutation(None);
            }
            working.refresh_symbol_hash(char_id);
            let sym_uri = if char_id.is_stage() {
                AfdecUri::stage(&working.alias)
            } else {
                AfdecUri::symbol_id(&working.alias, char_id)
            };
            let new_hash = working
                .entity_hashes
                .get(&sym_uri)
                .map(|fp| fp.content_hash.clone());
            let updated = Arc::new(working);
            self.movies.insert(mid, updated.clone());

            let refreshed = if let Some((abc_idx, cidx)) = located {
                let mut count = self.sync_after_as3_class_or_abc_edit(
                    mid,
                    abc_idx,
                    &[cidx],
                    &outcome.touched_method_indices,
                    movie_arc.abcs.get(abc_idx),
                );
                if old_binding != new_binding {
                    let mut changed_cls: Vec<String> =
                        old_binding.into_iter().chain(new_binding).collect();
                    changed_cls.sort();
                    changed_cls.dedup();
                    count += self.sync_after_symbol_configured(mid, char_id, &changed_cls, &[]);
                } else {
                    count += self.refresh_dependent_xref_owners(
                        &[],
                        &[XrefNodeId::Symbol(mid, char_id)],
                        &[],
                    );
                }
                count
            } else {
                self.rebuild_app_domains();
                self.reindex_single_movie_xrefs(&updated)
            };

            Ok(StructuralPatchResult {
                target_uri: uri.clone(),
                created_bridge_name: outcome.created_bridge_name,
                detail: outcome.detail,
                verify_report: outcome.verify_report,
                refreshed_xref_owners: refreshed,
                new_content_hash: new_hash,
            })
        } else {
            let prev_cpool = Self::movie_fallback_cpool(&movie_arc);
            let prev_as2_count = movie_arc.as2_units.len();
            let prev_targets: Vec<As2Target> =
                movie_arc.as2_units.iter().map(|u| u.target.clone()).collect();
            let avm1_place = match placement {
                FrameInjectPlacement::Prepend => Avm1FrameInjectPlacement::Prepend,
                FrameInjectPlacement::Append => Avm1FrameInjectPlacement::Append,
                FrameInjectPlacement::Replace => Avm1FrameInjectPlacement::Replace,
            };
            let outcome = avm1_inject_frame_script(
                &mut working.container,
                &mut working.avm1_clusters,
                char_id,
                frame,
                avm1_place,
                source,
                &working.alias,
            )?;
            working.refresh_after_avm1_mutation(Some(char_id));
            let sym_uri = if char_id.is_stage() {
                AfdecUri::stage(&working.alias)
            } else {
                AfdecUri::symbol_id(&working.alias, char_id)
            };
            let new_hash = working
                .entity_hashes
                .get(&sym_uri)
                .map(|fp| fp.content_hash.clone());
            let structure_reindexed = working.as2_units.len() != prev_as2_count
                || working
                    .as2_units
                    .iter()
                    .zip(prev_targets.iter())
                    .any(|(u, t)| &u.target != t);
            let frame_owners: Vec<XrefNodeId> = if !structure_reindexed {
                working
                    .as2_units
                    .iter()
                    .filter(|u| match u.target {
                        As2Target::RootFrameAction { frame: f, .. } => {
                            char_id.is_stage() && f == frame
                        }
                        As2Target::SymbolFrameAction {
                            symbol: s,
                            frame: f,
                            ..
                        } => s == char_id && f == frame,
                        _ => false,
                    })
                    .map(|u| XrefNodeId::As2Unit(mid, u.unit_id))
                    .collect()
            } else {
                Vec::new()
            };
            let updated = Arc::new(working);
            self.movies.insert(mid, updated.clone());

            let refreshed = if structure_reindexed {
                self.sync_after_avm1_edit(
                    mid,
                    None,
                    &prev_cpool,
                    true,
                    prev_as2_count,
                    Some(char_id),
                )
            } else {
                let mut dep_keys = Vec::new();
                if Self::movie_fallback_cpool(&updated) != prev_cpool {
                    dep_keys.push(XrefDepKey::MovieFallbackCpool(mid));
                }
                self.refresh_dependent_xref_owners(&dep_keys, &frame_owners, &[])
            };

            Ok(StructuralPatchResult {
                target_uri: uri.clone(),
                created_bridge_name: outcome.created_bridge_name,
                detail: outcome.detail,
                verify_report: outcome.verify_report,
                refreshed_xref_owners: refreshed,
                new_content_hash: new_hash,
            })
        }
    }

    fn apply_replace_basic_block(
        &mut self,
        mid: MovieId,
        movie_arc: Arc<MovieSnapshot>,
        uri: &AfdecUri,
        range: &BlockRangeSelector,
        payload: &BlockReplacementPayload,
    ) -> Result<StructuralPatchResult, GraphError> {
        match &uri.entity {
            EntityTarget::As3 { class_name, member } => {
                let (abc_idx, cidx, method_idx) = movie_arc
                    .resolve_as3_method(class_name, member.as_deref())
                    .ok_or_else(|| GraphError::UriNotFound {
                        uri: uri.to_string(),
                        suggestions: Vec::new(),
                    })?;

                let mut working = (*movie_arc).clone();
                let avm2_range = match range {
                    BlockRangeSelector::BlockIds {
                        start_block,
                        end_block,
                    } => Avm2BlockRange::BlockIds {
                        start_block: *start_block,
                        end_block: *end_block,
                    },
                    BlockRangeSelector::BytecodeSpan {
                        start_offset,
                        end_offset,
                    } => Avm2BlockRange::BytecodeSpan {
                        start_offset: *start_offset,
                        end_offset: *end_offset,
                    },
                };
                let avm2_payload = match payload {
                    BlockReplacementPayload::Asm(s) => Avm2BlockPayload::Asm(s.clone()),
                    BlockReplacementPayload::Statements(s) => {
                        Avm2BlockPayload::Statements(s.clone())
                    }
                };
                let outcome = avm2_replace_basic_block(
                    &mut working.abcs[abc_idx],
                    method_idx,
                    &avm2_range,
                    &avm2_payload,
                    Some(self.app_domains.as_ref()),
                    &working.alias,
                )?;
                let abc_id = working.abcs[abc_idx].abc_id;
                write_abc_to_swf(
                    &mut working.container,
                    &working.abcs[abc_idx],
                    &AbcEmitOptions::default(),
                )?;
                verify_swf_ok(&working)?;

                working.refresh_as3_method_hash(abc_idx, cidx, method_idx);
                let new_hash = working
                    .entity_hashes
                    .get(uri)
                    .map(|fp| fp.content_hash.clone());
                let updated = Arc::new(working);
                self.movies.insert(mid, updated.clone());

                let refreshed = self.hot_refresh_as3_methods(
                    &updated,
                    abc_id,
                    &outcome.touched_method_indices,
                );
                Ok(StructuralPatchResult {
                    target_uri: uri.clone(),
                    created_bridge_name: outcome.created_bridge_name,
                    detail: outcome.detail,
                    verify_report: outcome.verify_report,
                    refreshed_xref_owners: refreshed,
                    new_content_hash: new_hash,
                })
            }
            EntityTarget::As2(target) => {
                let prev_cpool = Self::movie_fallback_cpool(&movie_arc);
                let prev_as2_count = movie_arc.as2_units.len();
                let mut working = (*movie_arc).clone();
                let avm1_range = match range {
                    BlockRangeSelector::BlockIds {
                        start_block,
                        end_block,
                    } => Avm1BlockRange::BlockIds {
                        start_block: *start_block,
                        end_block: *end_block,
                    },
                    BlockRangeSelector::BytecodeSpan {
                        start_offset,
                        end_offset,
                    } => Avm1BlockRange::BytecodeSpan {
                        start_offset: *start_offset,
                        end_offset: *end_offset,
                    },
                };
                let avm1_payload = match payload {
                    BlockReplacementPayload::Asm(s) => Avm1BlockPayload::Asm(s.clone()),
                    BlockReplacementPayload::Statements(s) => {
                        Avm1BlockPayload::Statements(s.clone())
                    }
                };
                let outcome = avm1_replace_basic_block(
                    &mut working.container,
                    &mut working.avm1_clusters,
                    target,
                    &avm1_range,
                    &avm1_payload,
                    &working.alias,
                )?;
                verify_swf_ok(&working)?;

                let owner = as2_target_owner(target);
                working.refresh_after_avm1_mutation(Some(owner));
                let new_hash = working
                    .entity_hashes
                    .get(uri)
                    .map(|fp| fp.content_hash.clone());
                let updated = Arc::new(working);
                self.movies.insert(mid, updated);

                let refreshed = self.sync_after_avm1_edit(
                    mid,
                    Some(target),
                    &prev_cpool,
                    false,
                    prev_as2_count,
                    Some(owner),
                );
                Ok(StructuralPatchResult {
                    target_uri: uri.clone(),
                    created_bridge_name: outcome.created_bridge_name,
                    detail: outcome.detail,
                    verify_report: outcome.verify_report,
                    refreshed_xref_owners: refreshed,
                    new_content_hash: new_hash,
                })
            }
            _ => Err(GraphError::InvalidOperation(format!(
                "replace_basic_block requires an `as3/` or `as2/` URI, got `{uri}`"
            ))),
        }
    }

    pub fn rebuild_app_domains(&mut self) {
        let mut idx = ApplicationDomainIndex::new();
        for &mid in &self.movie_order {
            if let Some(m) = self.movies.get(&mid) {
                idx.add_movie_abcs(mid, &m.abcs);
            }
        }
        self.app_domains = Arc::new(idx);
    }

    pub fn hot_refresh_as3_methods(
        &mut self,
        movie: &MovieSnapshot,
        abc_id: afdec_core::AbcId,
        method_indices: &[u32],
    ) -> usize {
        if method_indices.is_empty() {
            return 0;
        }
        let mut xref = (*self.xref).clone();
        let resolve_url = |caller_mid: MovieId, raw: &str| -> Option<MovieId> {
            match self.resolve_external_url(Some(caller_mid), raw) {
                ExternalUrlResolution::Resolved(target) => Some(target),
                _ => None,
            }
        };
        let ctx = XrefExtractContext {
            app_domains: &self.app_domains,
            resolved_imports: &self.resolved_imports,
            resolve_url_to_movie: &resolve_url,
        };
        for &midx in method_indices {
            refresh_as3_method_xrefs(movie, abc_id, MethodId(midx), &ctx, &mut xref);
        }
        self.xref = Arc::new(xref);
        method_indices.len()
    }

    pub fn hot_refresh_as2_target(&mut self, movie: &MovieSnapshot, target: &As2Target) -> usize {
        let Some(&uid) = movie.as2_target_to_unit.get(target) else {
            return self.reindex_single_movie_xrefs(movie);
        };
        let mut xref = (*self.xref).clone();
        let resolve_url = |caller_mid: MovieId, raw: &str| -> Option<MovieId> {
            match self.resolve_external_url(Some(caller_mid), raw) {
                ExternalUrlResolution::Resolved(target) => Some(target),
                _ => None,
            }
        };
        let ctx = XrefExtractContext {
            app_domains: &self.app_domains,
            resolved_imports: &self.resolved_imports,
            resolve_url_to_movie: &resolve_url,
        };
        refresh_as2_unit_xrefs(movie, uid, &ctx, &mut xref);
        self.xref = Arc::new(xref);
        1
    }

    pub fn reindex_single_movie_xrefs(&mut self, movie: &MovieSnapshot) -> usize {
        let mut xref = (*self.xref).clone();
        let resolve_url = |caller_mid: MovieId, raw: &str| -> Option<MovieId> {
            match self.resolve_external_url(Some(caller_mid), raw) {
                ExternalUrlResolution::Resolved(target) => Some(target),
                _ => None,
            }
        };
        let ctx = XrefExtractContext {
            app_domains: &self.app_domains,
            resolved_imports: &self.resolved_imports,
            resolve_url_to_movie: &resolve_url,
        };
        index_movie_xrefs(movie, &ctx, &mut xref);
        self.xref = Arc::new(xref);
        1 + movie.symbols.len() + movie.as2_units.len()
    }
}

fn verify_swf_ok(movie: &MovieSnapshot) -> Result<(), GraphError> {
    let report = verify_container(&movie.container, &movie.alias);
    if !report.ok {
        return Err(GraphError::VerificationFailed { report });
    }
    Ok(())
}

fn to_avm2_wrap_mode(m: &MethodWrapMode) -> Avm2WrapMode {
    match m {
        MethodWrapMode::Before { before_stmts } => Avm2WrapMode::Before {
            before_stmts: before_stmts.clone(),
        },
        MethodWrapMode::After {
            result_var,
            after_stmts,
        } => Avm2WrapMode::After {
            result_var: result_var.clone(),
            after_stmts: after_stmts.clone(),
        },
        MethodWrapMode::Around {
            orig_alias,
            wrapper_body,
        } => Avm2WrapMode::Around {
            orig_alias: orig_alias.clone(),
            wrapper_body: wrapper_body.clone(),
        },
    }
}

fn to_avm1_wrap_mode(m: &MethodWrapMode) -> Avm1WrapMode {
    match m {
        MethodWrapMode::Before { before_stmts } => Avm1WrapMode::Before {
            before_stmts: before_stmts.clone(),
        },
        MethodWrapMode::After {
            result_var,
            after_stmts,
        } => Avm1WrapMode::After {
            result_var: result_var.clone(),
            after_stmts: after_stmts.clone(),
        },
        MethodWrapMode::Around {
            orig_alias,
            wrapper_body,
        } => Avm1WrapMode::Around {
            orig_alias: orig_alias.clone(),
            wrapper_body: wrapper_body.clone(),
        },
    }
}

fn to_avm2_const_value(v: &ConstantValue) -> Avm2ConstantValue {
    match v {
        ConstantValue::Int(i) => Avm2ConstantValue::Int(*i),
        ConstantValue::Uint(u) => Avm2ConstantValue::Uint(*u),
        ConstantValue::Number(n) => Avm2ConstantValue::Number(*n),
        ConstantValue::String(s) => Avm2ConstantValue::String(s.clone()),
        ConstantValue::Bool(b) => Avm2ConstantValue::Bool(*b),
    }
}

fn to_avm1_const_value(v: &ConstantValue) -> Avm1ConstantValue {
    match v {
        ConstantValue::Int(i) => Avm1ConstantValue::Int(*i),
        ConstantValue::Uint(u) => {
            if let Ok(i) = i32::try_from(*u) {
                Avm1ConstantValue::Int(i)
            } else {
                Avm1ConstantValue::Number(f64::from(*u))
            }
        }
        ConstantValue::Number(n) => Avm1ConstantValue::Number(*n),
        ConstantValue::String(s) => Avm1ConstantValue::String(s.clone()),
        ConstantValue::Bool(b) => Avm1ConstantValue::Bool(*b),
    }
}

fn to_avm2_const_selector(s: &ConstantSelector) -> Avm2ConstantSelector {
    match s {
        ConstantSelector::BytecodeOffset { offset, .. } => {
            Avm2ConstantSelector::BytecodeOffset(*offset)
        }
        ConstantSelector::MatchValue {
            expected,
            occurrence,
        } => Avm2ConstantSelector::MatchValue {
            expected: to_avm2_const_value(expected),
            occurrence: *occurrence,
        },
    }
}

fn to_avm1_const_selector(s: &ConstantSelector) -> Avm1ConstantSelector {
    match s {
        ConstantSelector::BytecodeOffset {
            offset,
            push_item_index,
        } => Avm1ConstantSelector::BytecodeOffset {
            offset: *offset,
            push_item_index: *push_item_index,
        },
        ConstantSelector::MatchValue {
            expected,
            occurrence,
        } => Avm1ConstantSelector::MatchValue {
            expected: to_avm1_const_value(expected),
            occurrence: *occurrence,
        },
    }
}

fn as2_target_owner(target: &As2Target) -> CharacterId {
    match target {
        As2Target::RootFrameAction { .. } | As2Target::RootClipEvent { .. } => CharacterId::STAGE,
        As2Target::SymbolInit { symbol }
        | As2Target::SymbolFrameAction { symbol, .. }
        | As2Target::SymbolClipEvent { symbol, .. } => *symbol,
        As2Target::ButtonCond { button, .. } => *button,
    }
}
