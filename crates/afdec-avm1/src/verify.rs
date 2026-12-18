//! AVM1 static bytecode & cluster verifier (`afdec-avm1::verify`).
//!
//! Enforces every static safety invariant before commit or SWF emission:
//! 1. All branch targets (`ActionJump`, `ActionIf`, `WaitForFrame*`) lie in bounds and land
//!    strictly on valid instruction start offsets (zero mid-instruction jumps, zero `i16` overflow);
//! 2. All scoped block boundaries (`DefineFunction`, `DefineFunction2`, `With`, `Try` try/catch/finally)
//!    lie in bounds and land strictly on valid instruction start offsets (or exact region end);
//! 3. All `Constant8` / `Constant16` indices lie within the active `ActionConstantPool` bounds
//!    and no `ActionConstantPool` payload exceeds `u16::MAX`;
//! 4. All `DefineFunction2` register accesses (`Push r:N`, `StoreRegister N`, `Try` catch-in-register,
//!    parameter bindings, and preload count) satisfy `reg < register_count`.

use crate::action::{decode_action_at, Action, DecodedAction, PushValue, TryCatchTarget};
use crate::cfg::{Avm1Cfg, NestedRegionKind};
use crate::cluster::{inspect_clusters_from_swf, TimelineCodeCluster};
use afdec_core::{AfdecUri, Diagnostic, JsonMap, JsonValue, VerifyReport};
use afdec_swf::SwfContainer;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::time::Instant;

/// Verifies a standalone AVM1 action byte slice (e.g., freshly compiled by `Afdec-AS2` or a clean
/// `DoAction`/`DoInitAction` payload).
pub fn verify_actions(bytes: &[u8], swf_version: u8, uri: AfdecUri) -> VerifyReport {
    let started = Instant::now();
    let mut diagnostics = Vec::new();
    let mut ctx = LinearVerifyCtx {
        bytes,
        swf_version,
        uri,
        diagnostics: &mut diagnostics,
        checked_units: 1,
    };
    ctx.verify_region(0, bytes.len(), None, None);
    let checked = ctx.checked_units;
    let duration_ms = started.elapsed().as_millis() as u64;
    VerifyReport::from_diagnostics(checked, duration_ms, diagnostics)
}

/// Verifies a [`TimelineCodeCluster`] across all of its reachable CFG instructions (spanning
/// cross-tag `DoAction`/`Tag 253` jumps while ignoring dead `UnreachableJunkSpan` bytes).
pub fn verify_cluster(
    cluster: &TimelineCodeCluster,
    movie_alias: &str,
    strict_cpool: bool,
) -> VerifyReport {
    let started = Instant::now();
    let uri = cluster
        .entries
        .first()
        .map(|e| AfdecUri::as2(movie_alias, e.target.clone()))
        .unwrap_or_else(|| AfdecUri::stage(movie_alias));

    let Some(ref cfg) = cluster.cfg else {
        return VerifyReport::from_diagnostics(1, 0, Vec::new());
    };

    let mut diagnostics = Vec::new();
    verify_cfg_invariants(cfg, cluster, &uri, strict_cpool, None, &mut diagnostics);

    let duration_ms = started.elapsed().as_millis() as u64;
    VerifyReport::from_diagnostics(
        cluster.entries.len().max(1) as u32,
        duration_ms,
        diagnostics,
    )
}

/// Verifies all AVM1 clusters across an entire [`SwfContainer`].
pub fn verify_swf_avm1(container: &SwfContainer, movie_alias: &str) -> VerifyReport {
    let started = Instant::now();
    let clusters = match inspect_clusters_from_swf(container) {
        Ok(c) => c,
        Err(e) => {
            return VerifyReport::from_diagnostics(
                1,
                started.elapsed().as_millis() as u64,
                vec![Diagnostic::error(
                    "AVM1_CLUSTER_EXTRACT_FAILED",
                    AfdecUri::stage(movie_alias),
                    e.to_string(),
                )],
            );
        }
    };

    // Compute movie-wide maximum ConstantPool length as fallback for untouched legacy frames
    // that rely on a ConstantPool set by an earlier frame.
    let mut max_movie_cpool: usize = 0;
    for cl in &clusters {
        if let Some(ref cfg) = cl.cfg {
            for dec in cfg.instructions.values() {
                if let Action::ConstantPool(ref p) = dec.action {
                    max_movie_cpool = max_movie_cpool.max(p.len());
                }
            }
        }
    }

    let mut diagnostics = Vec::new();
    let mut checked_units: u32 = 0;
    for cl in &clusters {
        checked_units = checked_units.saturating_add(cl.entries.len().max(1) as u32);
        let uri = cl
            .entries
            .first()
            .map(|e| AfdecUri::as2(movie_alias, e.target.clone()))
            .unwrap_or_else(|| AfdecUri::stage(movie_alias));
        if let Some(ref cfg) = cl.cfg {
            let strict = cl.dirty;
            let movie_fallback = (!strict && max_movie_cpool > 0).then_some(max_movie_cpool);
            verify_cfg_invariants(cfg, cl, &uri, strict, movie_fallback, &mut diagnostics);
        }
    }

    let duration_ms = started.elapsed().as_millis() as u64;
    VerifyReport::from_diagnostics(checked_units.max(1), duration_ms, diagnostics)
}

// ============================================================================
// Linear / Scoped Standalone Verifier (for compiled & self-contained buffers)
// ============================================================================

struct LinearVerifyCtx<'a> {
    bytes: &'a [u8],
    swf_version: u8,
    uri: AfdecUri,
    diagnostics: &'a mut Vec<Diagnostic>,
    checked_units: u32,
}

impl<'a> LinearVerifyCtx<'a> {
    fn verify_region(
        &mut self,
        start: usize,
        end: usize,
        inherited_cpool_len: Option<usize>,
        fn2_reg_count: Option<u8>,
    ) {
        if start > end || end > self.bytes.len() {
            self.diagnostics.push(
                Diagnostic::error(
                    "AVM1_INVALID_BLOCK_BOUNDARY",
                    self.uri.clone(),
                    format!(
                        "region bounds [{start}..{end}) exceed buffer length {}",
                        self.bytes.len()
                    ),
                )
                .with_bytecode_offset(start as u32),
            );
            return;
        }

        // Pass 1: Decode all top-level instructions in [start..end) skipping over nested function bodies.
        let mut instrs: Vec<DecodedAction> = Vec::new();
        let mut valid_starts: FxHashSet<u32> = FxHashSet::default();
        let mut pos = start;

        while pos < end {
            match decode_action_at(self.bytes, pos, end, 0) {
                Ok(dec) => {
                    valid_starts.insert(dec.offset);
                    let epc = dec.end_offset() as usize;
                    let skip_body = match &dec.action {
                        Action::DefineFunction { code_size, .. } => usize::from(*code_size),
                        Action::DefineFunction2(h) => usize::from(h.code_size),
                        _ => 0,
                    };
                    if skip_body > 0 {
                        if epc + skip_body > end {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "AVM1_INVALID_BLOCK_BOUNDARY",
                                    self.uri.clone(),
                                    format!(
                                        "function at offset {} declares code_size={} exceeding enclosing end {}",
                                        dec.offset, skip_body, end
                                    ),
                                )
                                .with_bytecode_offset(dec.offset),
                            );
                            instrs.push(dec);
                            break;
                        }
                        pos = epc + skip_body;
                    } else {
                        pos = epc;
                    }
                    instrs.push(dec);
                }
                Err(e) => {
                    self.diagnostics.push(
                        Diagnostic::error("AVM1_MALFORMED_ACTION", self.uri.clone(), e.to_string())
                            .with_bytecode_offset(pos as u32),
                    );
                    break;
                }
            }
        }

        // Pass 2: Check all branch targets, block boundaries, ConstantPool indices, and DefineFunction2 registers.
        let mut active_cpool: Option<usize> = inherited_cpool_len;

        for (idx, dec) in instrs.iter().enumerate() {
            let epc = dec.end_offset();
            if self.swf_version > 0 && self.swf_version <= 5 {
                let min_ver = min_swf_version_for_action(&dec.action);
                if min_ver > self.swf_version {
                    self.diagnostics.push(
                        Diagnostic::error(
                            "AVM1_OPCODE_VERSION_MISMATCH",
                            self.uri.clone(),
                            format!(
                                "opcode 0x{:02X} at offset {} requires SWF >= {min_ver}, but target SWF version is {}",
                                dec.action.opcode(),
                                dec.offset,
                                self.swf_version
                            ),
                        )
                        .with_bytecode_offset(dec.offset),
                    );
                }
            }
            match &dec.action {
                Action::ConstantPool(pool) => {
                    let payload_bytes: usize =
                        2 + pool.iter().map(|s| s.byte_len() + 1).sum::<usize>();
                    if payload_bytes > usize::from(u16::MAX) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "AVM1_CPOOL_PAYLOAD_OVERFLOW",
                                self.uri.clone(),
                                format!(
                                    "ActionConstantPool at offset {} has payload {} bytes > 65535",
                                    dec.offset, payload_bytes
                                ),
                            )
                            .with_bytecode_offset(dec.offset),
                        );
                    }
                    active_cpool = Some(pool.len());
                }
                Action::Jump(off) | Action::If(off) => {
                    let tgt = i64::from(epc) + i64::from(*off);
                    if tgt < start as i64 || tgt > end as i64 {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "AVM1_INVALID_BRANCH_TARGET",
                                self.uri.clone(),
                                format!(
                                    "branch at offset {} jumps to {tgt}, outside region [{start}..={end}]",
                                    dec.offset
                                ),
                            )
                            .with_bytecode_offset(dec.offset)
                            .with_fix_hint("Ensure all Jump/If targets land on a valid instruction offset inside the enclosing block."),
                        );
                    } else if (tgt as usize) < end && !valid_starts.contains(&(tgt as u32)) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "AVM1_INVALID_BRANCH_TARGET",
                                self.uri.clone(),
                                format!(
                                    "branch at offset {} jumps to mid-instruction offset {tgt}",
                                    dec.offset
                                ),
                            )
                            .with_bytecode_offset(dec.offset)
                            .with_fix_hint("Branch target must align with an instruction start offset."),
                        );
                    }
                }
                Action::WaitForFrame { skip_count, .. } | Action::WaitForFrame2 { skip_count } => {
                    if idx + 1 + usize::from(*skip_count) > instrs.len() {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "AVM1_INVALID_BRANCH_TARGET",
                                self.uri.clone(),
                                format!(
                                    "WaitForFrame at offset {} skips {} actions past end of block",
                                    dec.offset, skip_count
                                ),
                            )
                            .with_bytecode_offset(dec.offset),
                        );
                    }
                }
                Action::With { size } => {
                    let with_end = epc as usize + usize::from(*size);
                    if with_end > end || (with_end < end && !valid_starts.contains(&(with_end as u32))) {
                        self.diagnostics.push(
                            Diagnostic::error(
                                "AVM1_INVALID_BLOCK_BOUNDARY",
                                self.uri.clone(),
                                format!(
                                    "ActionWith at offset {} ends at {with_end}, which is out of bounds or mid-instruction",
                                    dec.offset
                                ),
                            )
                            .with_bytecode_offset(dec.offset),
                        );
                    }
                }
                Action::Try(hdr) => {
                    let try_end = epc as usize + usize::from(hdr.try_size);
                    let catch_end = if hdr.has_catch {
                        try_end + usize::from(hdr.catch_size)
                    } else {
                        try_end
                    };
                    let finally_end = if hdr.has_finally {
                        catch_end + usize::from(hdr.finally_size)
                    } else {
                        catch_end
                    };
                    for (part_name, boundary) in [
                        ("try_end", try_end),
                        ("catch_end", catch_end),
                        ("finally_end", finally_end),
                    ] {
                        if boundary > end
                            || (boundary < end && !valid_starts.contains(&(boundary as u32)))
                        {
                            self.diagnostics.push(
                                Diagnostic::error(
                                    "AVM1_INVALID_BLOCK_BOUNDARY",
                                    self.uri.clone(),
                                    format!(
                                        "ActionTry at offset {} has misaligned/out-of-bounds {part_name}={boundary}",
                                        dec.offset
                                    ),
                                )
                                .with_bytecode_offset(dec.offset),
                            );
                        }
                    }
                    if let TryCatchTarget::Register(reg) = hdr.catch_target {
                        if let Some(limit) = fn2_reg_count {
                            if reg >= limit {
                                self.push_reg_oob(dec.offset, reg, limit, "ActionTry catch register");
                            }
                        }
                    }
                }
                Action::DefineFunction { code_size, .. } => {
                    let bstart = epc as usize;
                    let bend = bstart + usize::from(*code_size);
                    if bend <= end {
                        self.checked_units = self.checked_units.saturating_add(1);
                        self.verify_region(bstart, bend, active_cpool, None);
                    }
                }
                Action::DefineFunction2(hdr) => {
                    let preload_cnt = hdr.flags.preload_count();
                    if preload_cnt > 0 && preload_cnt >= hdr.register_count {
                        self.push_reg_oob(
                            dec.offset,
                            preload_cnt,
                            hdr.register_count,
                            "DefineFunction2 preload register allocation",
                        );
                    }
                    for p in &hdr.params {
                        if p.register != 0 && p.register >= hdr.register_count {
                            self.push_reg_oob(
                                dec.offset,
                                p.register,
                                hdr.register_count,
                                "DefineFunction2 parameter register",
                            );
                        }
                    }
                    let bstart = epc as usize;
                    let bend = bstart + usize::from(hdr.code_size);
                    if bend <= end {
                        self.checked_units = self.checked_units.saturating_add(1);
                        self.verify_region(bstart, bend, active_cpool, Some(hdr.register_count));
                    }
                }
                Action::StoreRegister(reg) => {
                    if let Some(limit) = fn2_reg_count {
                        if *reg >= limit {
                            self.push_reg_oob(dec.offset, *reg, limit, "ActionStoreRegister");
                        }
                    }
                }
                Action::Push(vals) => {
                    for pv in vals {
                        match pv {
                            PushValue::Constant8(i) => {
                                self.check_cpool_idx(dec.offset, usize::from(*i), active_cpool);
                            }
                            PushValue::Constant16(i) => {
                                self.check_cpool_idx(dec.offset, usize::from(*i), active_cpool);
                            }
                            PushValue::Register(reg) => {
                                if let Some(limit) = fn2_reg_count {
                                    if *reg >= limit {
                                        self.push_reg_oob(
                                            dec.offset,
                                            *reg,
                                            limit,
                                            "ActionPush Register",
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn check_cpool_idx(&mut self, offset: u32, idx: usize, active_cpool: Option<usize>) {
        match active_cpool {
            Some(len) if idx < len => {}
            Some(len) => {
                let mut ctx = JsonMap::new();
                ctx.insert("index".to_owned(), JsonValue::from(idx));
                ctx.insert("active_pool_len".to_owned(), JsonValue::from(len));
                self.diagnostics.push(
                    Diagnostic::error(
                        "AVM1_CPOOL_INDEX_OUT_OF_BOUNDS",
                        self.uri.clone(),
                        format!(
                            "constant pool index {idx} at offset {offset} is out of bounds (active pool has {len} entries)"
                        ),
                    )
                    .with_bytecode_offset(offset)
                    .with_causal_context(JsonValue::Object(ctx))
                    .with_fix_hint("Ensure Constant8/Constant16 index < active ActionConstantPool length."),
                );
            }
            None => {
                self.diagnostics.push(
                    Diagnostic::error(
                        "AVM1_CPOOL_INDEX_OUT_OF_BOUNDS",
                        self.uri.clone(),
                        format!(
                            "constant pool index {idx} referenced at offset {offset} with no active ActionConstantPool"
                        ),
                    )
                    .with_bytecode_offset(offset)
                    .with_fix_hint("Emit ActionConstantPool before referencing Constant8/Constant16."),
                );
            }
        }
    }

    fn push_reg_oob(&mut self, offset: u32, reg: u8, limit: u8, what: &str) {
        let mut ctx = JsonMap::new();
        ctx.insert("register".to_owned(), JsonValue::from(reg));
        ctx.insert("register_count".to_owned(), JsonValue::from(limit));
        self.diagnostics.push(
            Diagnostic::error(
                "AVM1_REGISTER_OUT_OF_BOUNDS",
                self.uri.clone(),
                format!(
                    "{what} at offset {offset} uses register r:{reg} >= DefineFunction2 register_count ({limit})"
                ),
            )
            .with_bytecode_offset(offset)
            .with_causal_context(JsonValue::Object(ctx))
            .with_fix_hint(format!(
                "Increase DefineFunction2 register_count to at least {} or use a register < {limit}.",
                u16::from(reg) + 1
            )),
        );
    }
}

// ============================================================================
// CFG-Level Verifier (handles Cross-Tag TimelineCodeCluster + UnreachableJunkSpan)
// ============================================================================

fn verify_cfg_invariants(
    cfg: &Avm1Cfg,
    cluster: &TimelineCodeCluster,
    uri: &AfdecUri,
    strict_cpool: bool,
    movie_cpool_fallback: Option<usize>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    // 1. Check invalid branch targets (for dirty clusters -> Error; for untouched obfuscated SWFs -> Warning).
    for (&pc, &bad_tgt) in &cfg.invalid_targets {
        if cluster.dirty {
            diagnostics.push(
                Diagnostic::error(
                    "AVM1_INVALID_BRANCH_TARGET",
                    uri.clone(),
                    format!(
                        "dirty cluster branch at offset {pc} jumps to invalid target {bad_tgt}"
                    ),
                )
                .with_bytecode_offset(pc),
            );
        } else {
            diagnostics.push(
                Diagnostic::warning(
                    "AVM1_UNTOUCHED_WILD_BRANCH_TARGET",
                    uri.clone(),
                    format!(
                        "untouched wild SWF branch at offset {pc} targets non-code offset {bad_tgt}"
                    ),
                )
                .with_bytecode_offset(pc),
            );
        }
    }

    // 2. Verify all reachable outgoing edges land on valid decoded instruction starts.
    for (&from_pc, succs) in &cfg.folded_edges {
        for &tgt in succs {
            if !cfg.instructions.contains_key(&tgt) {
                // Allow DefineFunction/With/Try ending right at exact end of cluster/slot.
                let is_region_end = cfg.nested_regions.iter().any(|r| r.body_end == tgt)
                    || cluster
                        .entries
                        .iter()
                        .any(|e| e.declared_span.end == tgt);
                if !is_region_end {
                    diagnostics.push(
                        Diagnostic::error(
                            "AVM1_INVALID_BRANCH_TARGET",
                            uri.clone(),
                            format!(
                                "instruction at offset {from_pc} targets non-instruction offset {tgt}"
                            ),
                        )
                        .with_bytecode_offset(from_pc),
                    );
                }
            }
        }
    }

    // 3. Propagate active ConstantPool lengths across reachable CFG edges.
    let mut cpool_at: FxHashMap<u32, usize> = FxHashMap::default();
    let mut q: VecDeque<(u32, Option<usize>)> = VecDeque::new();
    for e in &cluster.entries {
        if cfg.instructions.contains_key(&e.entry_offset) {
            q.push_back((e.entry_offset, None));
        }
    }
    let mut seen_prop: FxHashSet<(u32, Option<usize>)> = FxHashSet::default();
    while let Some((pc, cur_pool)) = q.pop_front() {
        if !seen_prop.insert((pc, cur_pool)) {
            continue;
        }
        let Some(dec) = cfg.instructions.get(&pc) else {
            continue;
        };
        let next_pool = match &dec.action {
            Action::ConstantPool(p) => Some(p.len()),
            _ => cur_pool,
        };
        if let Some(len) = next_pool {
            cpool_at
                .entry(pc)
                .and_modify(|e| *e = (*e).max(len))
                .or_insert(len);
        }
        if let Action::DefineFunction { .. } | Action::DefineFunction2(_) = dec.action {
            if cfg.instructions.contains_key(&dec.end_offset()) {
                q.push_back((dec.end_offset(), next_pool));
            }
        }
        if let Some(succs) = cfg.folded_edges.get(&pc) {
            for &s in succs {
                q.push_back((s, next_pool));
            }
        }
    }

    // 4. Verify Constant8/Constant16 bounds on every reachable Push instruction.
    for (&pc, dec) in &cfg.instructions {
        if let Action::Push(ref vals) = dec.action {
            let active = cpool_at.get(&pc).copied();
            for pv in vals {
                let idx_opt = match pv {
                    PushValue::Constant8(i) => Some(usize::from(*i)),
                    PushValue::Constant16(i) => Some(usize::from(*i)),
                    _ => None,
                };
                if let Some(idx) = idx_opt {
                    match active {
                        Some(len) if idx < len => {}
                        Some(len) => {
                            diagnostics.push(
                                Diagnostic::error(
                                    "AVM1_CPOOL_INDEX_OUT_OF_BOUNDS",
                                    uri.clone(),
                                    format!(
                                        "constant pool index {idx} at offset {pc} exceeds active pool length {len}"
                                    ),
                                )
                                .with_bytecode_offset(pc),
                            );
                        }
                        None => {
                            if !strict_cpool
                                && movie_cpool_fallback.is_some_and(|mlen| idx < mlen)
                            {
                                diagnostics.push(
                                    Diagnostic::warning(
                                        "AVM1_CROSS_FRAME_CPOOL_REF",
                                        uri.clone(),
                                        format!(
                                            "untouched script at offset {pc} references cross-frame ConstantPool index {idx}"
                                        ),
                                    )
                                    .with_bytecode_offset(pc),
                                );
                            } else {
                                diagnostics.push(
                                    Diagnostic::error(
                                        "AVM1_CPOOL_INDEX_OUT_OF_BOUNDS",
                                        uri.clone(),
                                        format!(
                                            "constant pool index {idx} at offset {pc} referenced without active ActionConstantPool"
                                        ),
                                    )
                                    .with_bytecode_offset(pc),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Verify DefineFunction2 register bounds across nested regions.
    // Map each offset to its innermost enclosing DefineFunction2 register_count.
    let mut fn2_regions: Vec<(u32, u32, u8)> = Vec::new();
    for reg in &cfg.nested_regions {
        if let NestedRegionKind::Function2(ref hdr) = reg.kind {
            let preload_cnt = hdr.flags.preload_count();
            if preload_cnt > 0 && preload_cnt >= hdr.register_count {
                diagnostics.push(
                    Diagnostic::error(
                        "AVM1_REGISTER_OUT_OF_BOUNDS",
                        uri.clone(),
                        format!(
                            "DefineFunction2 at offset {} preloads {preload_cnt} registers but register_count={}",
                            reg.header_offset, hdr.register_count
                        ),
                    )
                    .with_bytecode_offset(reg.header_offset),
                );
            }
            for p in &hdr.params {
                if p.register != 0 && p.register >= hdr.register_count {
                    diagnostics.push(
                        Diagnostic::error(
                            "AVM1_REGISTER_OUT_OF_BOUNDS",
                            uri.clone(),
                            format!(
                                "DefineFunction2 at offset {} binds parameter `{}` to r:{} >= register_count({})",
                                reg.header_offset,
                                p.name.as_str(),
                                p.register,
                                hdr.register_count
                            ),
                        )
                        .with_bytecode_offset(reg.header_offset),
                    );
                }
            }
            fn2_regions.push((reg.body_start, reg.body_end, hdr.register_count));
        }
    }

    if !fn2_regions.is_empty() {
        for (&pc, dec) in &cfg.instructions {
            // Find innermost enclosing DefineFunction2 region containing `pc`.
            let innermost = fn2_regions
                .iter()
                .filter(|&&(s, e, _)| pc >= s && pc < e)
                .min_by_key(|&&(s, e, _)| e.saturating_sub(s));
            let Some(&(_, _, reg_limit)) = innermost else {
                continue;
            };
            match &dec.action {
                Action::StoreRegister(r) if *r >= reg_limit => {
                    diagnostics.push(
                        Diagnostic::error(
                            "AVM1_REGISTER_OUT_OF_BOUNDS",
                            uri.clone(),
                            format!(
                                "StoreRegister r:{r} at offset {pc} >= DefineFunction2 register_count({reg_limit})"
                            ),
                        )
                        .with_bytecode_offset(pc),
                    );
                }
                Action::Push(vals) => {
                    for pv in vals {
                        if let PushValue::Register(r) = *pv {
                            if r >= reg_limit {
                                diagnostics.push(
                                    Diagnostic::error(
                                        "AVM1_REGISTER_OUT_OF_BOUNDS",
                                        uri.clone(),
                                        format!(
                                            "Push r:{r} at offset {pc} >= DefineFunction2 register_count({reg_limit})"
                                        ),
                                    )
                                    .with_bytecode_offset(pc),
                                );
                            }
                        }
                    }
                }
                Action::Try(hdr) => {
                    if let TryCatchTarget::Register(r) = hdr.catch_target {
                        if r >= reg_limit {
                            diagnostics.push(
                                Diagnostic::error(
                                    "AVM1_REGISTER_OUT_OF_BOUNDS",
                                    uri.clone(),
                                    format!(
                                        "ActionTry catch register r:{r} at offset {pc} >= DefineFunction2 register_count({reg_limit})"
                                    ),
                                )
                                .with_bytecode_offset(pc),
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Minimum SWF file version required for SWF 5/6/7-only AVM1 opcodes.
fn min_swf_version_for_action(action: &Action) -> u8 {
    match action {
        Action::DefineLocal
        | Action::DefineLocal2
        | Action::DefineFunction { .. }
        | Action::CallFunction
        | Action::CallMethod
        | Action::Return
        | Action::InitArray
        | Action::InitObject
        | Action::NewObject
        | Action::NewMethod
        | Action::GetMember
        | Action::SetMember
        | Action::TypeOf
        | Action::TargetPath
        | Action::Enumerate
        | Action::Add2
        | Action::Less2
        | Action::Equals2
        | Action::ToNumber
        | Action::ToString
        | Action::PushDuplicate
        | Action::StackSwap
        | Action::Modulo
        | Action::BitAnd
        | Action::BitOr
        | Action::BitXor
        | Action::BitLShift
        | Action::BitRShift
        | Action::BitURShift
        | Action::Delete
        | Action::Delete2
        | Action::Increment
        | Action::Decrement
        | Action::StoreRegister(_)
        | Action::ConstantPool(_)
        | Action::With { .. } => 5,
        Action::InstanceOf
        | Action::Enumerate2
        | Action::StrictEquals
        | Action::Greater
        | Action::StringGreater => 6,
        Action::Throw
        | Action::CastOp
        | Action::ImplementsOp
        | Action::Extends
        | Action::DefineFunction2(_)
        | Action::Try(_) => 7,
        _ => 4,
    }
}
