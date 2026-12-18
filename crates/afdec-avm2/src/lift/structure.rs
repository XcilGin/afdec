//! Region-based reducible control-flow structurer with local SESE `raw_bytecode` isolation.
//!
//! Converts `LiftedMethodIr` + `CfgAnalysis` into structured `Afdec-AS3` statements:
//! - `if / else if / else`
//! - `while`, `do-while`, `for`
//! - `for (k in obj)` and `for each (v in obj)` (from `hasnext2` + `nextname`/`nextvalue`)
//! - `switch / case / default` (both ASC two-stage dispatch and direct integer `lookupswitch`)
//! - `try / catch / finally`
//! - `with (obj)`
//! - Labeled `break` / `continue`
//! - Local `raw_bytecode(in: [...], out: [...], stack_delta: N) { ... }` for irreducible cycles
//!   and malformed exception subgraphs.

use crate::ast::{
    AssignOp, CatchClause, Expr, ForInBinding, Ident, PropName, RawAsmItem, RawBytecodeBlock,
    RawInstr, RawLocalRef, RawOperand, RawPoolRef, RawTryDirective, Stmt, SwitchCase, TypeRef,
    UnaryOp, VarDeclarator,
};
use crate::cfg::{Avm2Cfg, BasicBlockId, BranchEdgeTarget};
use crate::lift::dom::{CfgAnalysis, IsolatedRawRegion};
use crate::lift::stack::{LiftedMethodIr, LiftedTerminator, multiname_to_typeref};
use crate::op::Avm2Op;
use crate::pool::AbcString;
use crate::types::{AbcFileSnapshot, MethodBodySlot};
use rustc_hash::{FxHashMap, FxHashSet};

/// Active loop/switch frame for resolving `break` and `continue` targets.
#[derive(Debug, Clone)]
struct ControlFrame {
    break_target: Option<BasicBlockId>,
    continue_target: Option<BasicBlockId>,
    label: Option<Ident>,
    used_label: bool,
}

#[derive(Debug, Clone)]
struct TryGroup {
    from: u32,
    to: u32,
    exc_indices: Vec<usize>,
}

struct Structurer<'a> {
    abc: &'a AbcFileSnapshot,
    body: &'a MethodBodySlot,
    cfg: &'a Avm2Cfg,
    analysis: &'a CfgAnalysis,
    ir: &'a LiftedMethodIr,
    try_groups_by_start: FxHashMap<BasicBlockId, Vec<TryGroup>>,
    entered_try_ranges: FxHashSet<(u32, u32)>,
    entered_loop_headers: FxHashSet<BasicBlockId>,
    frames: Vec<ControlFrame>,
    next_label_id: u32,
    step_budget: usize,
    budget_exhausted: bool,
    raw_block_count: usize,
}

/// Structures a lifted method IR into high-level `Afdec-AS3` statements plus the number of
/// local `raw_bytecode` fallback blocks emitted.
pub fn structure_method(
    abc: &AbcFileSnapshot,
    body: &MethodBodySlot,
    cfg: &Avm2Cfg,
    analysis: &CfgAnalysis,
    ir: &LiftedMethodIr,
    is_void_return: bool,
) -> (Vec<Stmt>, usize) {
    if cfg.blocks.is_empty() {
        return (Vec::new(), 0);
    }

    // Group valid, non-isolated exception handlers by `(from, to)` sorted outermost-first
    let mut grouped: FxHashMap<(u32, u32), Vec<usize>> = FxHashMap::default();
    for (ei, exc) in body.exceptions.iter().enumerate() {
        if let Some(BranchEdgeTarget::Block(tgt)) = cfg.exception_targets.get(ei) {
            if !analysis.reachable[tgt.0 as usize] || analysis.is_isolated(*tgt) {
                continue;
            }
            if let Some(from_bid) = cfg.block_by_offset(exc.from) {
                if !analysis.is_isolated(from_bid) && exc.from < exc.to {
                    grouped.entry((exc.from, exc.to)).or_default().push(ei);
                }
            }
        }
    }

    let mut try_groups_by_start: FxHashMap<BasicBlockId, Vec<TryGroup>> = FxHashMap::default();
    for ((from, to), mut exc_indices) in grouped {
        exc_indices.sort_unstable();
        if let Some(from_bid) = cfg.block_by_offset(from) {
            try_groups_by_start.entry(from_bid).or_default().push(TryGroup {
                from,
                to,
                exc_indices,
            });
        }
    }
    for groups in try_groups_by_start.values_mut() {
        // Outermost (largest `to`) first
        groups.sort_by_key(|a| std::cmp::Reverse(a.to));
    }

    let step_budget = (cfg.blocks.len() * 64).max(4096);
    let mut st = Structurer {
        abc,
        body,
        cfg,
        analysis,
        ir,
        try_groups_by_start,
        entered_try_ranges: FxHashSet::default(),
        entered_loop_headers: FxHashSet::default(),
        frames: Vec::new(),
        next_label_id: 0,
        step_budget,
        budget_exhausted: false,
        raw_block_count: 0,
    };

    let mut stmts = st.structure_region(Some(BasicBlockId(0)), None);
    if st.budget_exhausted {
        let whole = st.emit_whole_method_raw_fallback();
        return (vec![whole], 1);
    }

    // Post-pass 1: upgrade `for-in` / `for-each` (`hasnext2`) & `for (init; cond; update)` loops
    upgrade_for_loops(&mut stmts, ir);

    // Post-pass 2: prepend or merge `var` declarations for user & synthetic locals
    insert_var_declarations(&mut stmts, ir);

    // Post-pass 3: remove redundant trailing `return;` at end of void methods
    if is_void_return && matches!(stmts.last(), Some(Stmt::Return(None))) {
        stmts.pop();
    }

    (stmts, st.raw_block_count)
}

impl<'a> Structurer<'a> {
    fn structure_region(
        &mut self,
        mut curr: Option<BasicBlockId>,
        stop: Option<BasicBlockId>,
    ) -> Vec<Stmt> {
        let mut out = Vec::new();
        let mut local_visited: FxHashSet<BasicBlockId> = FxHashSet::default();
        // Heap stack for nested single-arm `if (c) { ... }` guards whose skip-edge goes straight to
        // `stop` — avoids call-stack recursion even for 500+ nested `if (c1) { if (c2) { ... } }`!
        let mut nested_if_wraps: Vec<(Vec<Stmt>, Expr)> = Vec::new();

        while let Some(bid) = curr {
            if self.budget_exhausted || Some(bid) == stop {
                break;
            }
            if self.step_budget == 0 {
                self.budget_exhausted = true;
                break;
            }
            self.step_budget -= 1;

            // Check control frames for `continue` / `break`
            if let Some(jump_stmt) = self.check_control_jump(bid) {
                out.push(jump_stmt);
                break;
            }

            if !local_visited.insert(bid) {
                // Defensive cycle guard: never loop infinitely during structuring
                break;
            }

            // 1. Check for Isolated SESE `raw_bytecode` Region
            if let Some(region) = self.analysis.isolated_regions.get(&bid).cloned() {
                // Emit clean high-level prefix statements of `bid` before raw tail (if split!)
                if !region.entry_has_internal_pred
                    && self.ir.blocks[bid.0 as usize].raw_tail_start_instr.is_some()
                {
                    out.extend(self.ir.blocks[bid.0 as usize].stmts.clone());
                }
                let raw_block = self.synthesize_raw_bytecode(&region);
                self.raw_block_count += 1;
                out.push(Stmt::RawBytecode(raw_block));
                curr = region.exit;
                continue;
            }

            // 2. Check for `try / catch / finally` entry at `bid`
            if let Some(try_group) = self.next_unentered_try_group(bid) {
                self.entered_try_ranges.insert((try_group.from, try_group.to));
                let (try_stmt, next_after) = self.structure_try_group(bid, &try_group, stop);
                out.push(try_stmt);
                curr = next_after;
                continue;
            }

            // 3. Check for Natural Loop header at `bid`
            if let Some(nloop) = self.analysis.natural_loops.get(&bid).cloned() {
                if !self.entered_loop_headers.contains(&bid) {
                    self.entered_loop_headers.insert(bid);
                    let (loop_stmt, next_after) = self.structure_loop(bid, &nloop, stop);
                    self.entered_loop_headers.remove(&bid);
                    out.push(loop_stmt);
                    curr = next_after;
                    continue;
                }
            }

            let blk = &self.ir.blocks[bid.0 as usize];
            if blk.folded_away {
                break;
            }

            // Emit block statements (handling `with (obj) { ... }` if opened here)
            if !blk.with_opens.is_empty() {
                curr = self.structure_with_block(bid, stop, &mut out);
                continue;
            }

            out.extend(blk.stmts.clone());

            // Fast iterative tail-wrap for single-arm `if (c) { <rest_up_to_stop> }` (no else!)
            if let LiftedTerminator::CondBranch {
                cond,
                taken,
                fallthrough,
            } = self.ir.blocks[bid.0 as usize].terminator.clone()
            {
                let early_t = taken.and_then(|t| self.check_control_jump(t)).is_some();
                let early_f = fallthrough.and_then(|f| self.check_control_jump(f)).is_some();
                if !early_t && !early_f {
                    let outer_join = self.compute_branch_join(bid, taken, fallthrough, stop);
                    let branch_stop = outer_join.or(stop);
                    if outer_join == stop && branch_stop.is_some() {
                        if taken == branch_stop && fallthrough != branch_stop {
                            nested_if_wraps
                                .push((std::mem::take(&mut out), cond.fallthrough_cond));
                            curr = fallthrough;
                            continue;
                        }
                        if fallthrough == branch_stop && taken != branch_stop {
                            nested_if_wraps.push((std::mem::take(&mut out), cond.taken_cond));
                            curr = taken;
                            continue;
                        }
                    }
                }
            }

            curr = self.advance_terminator(bid, stop, &mut out);
        }

        while let Some((mut prev_out, cond)) = nested_if_wraps.pop() {
            prev_out.push(Stmt::If {
                cond,
                then_branch: out,
                else_branch: None,
            });
            out = prev_out;
        }

        out
    }

    #[inline(never)]
    fn structure_with_block(
        &mut self,
        bid: BasicBlockId,
        stop: Option<BasicBlockId>,
        out: &mut Vec<Stmt>,
    ) -> Option<BasicBlockId> {
        let blk = &self.ir.blocks[bid.0 as usize];
        let (first_pos, obj_expr) = blk.with_opens[0].clone();
        let pre = blk.stmts[..first_pos.min(blk.stmts.len())].to_vec();
        let post = blk.stmts[first_pos.min(blk.stmts.len())..].to_vec();
        let closes_here = blk.with_closes > 0;
        out.extend(pre);
        if closes_here {
            out.push(Stmt::With {
                object: obj_expr,
                body: post,
            });
            return self.advance_terminator(bid, stop, out);
        }
        let with_end = self.find_with_close_block(bid, stop);
        let mut with_body = post;
        let after_first = self.advance_terminator(bid, with_end, &mut with_body);
        if after_first != with_end {
            with_body.extend(self.structure_region(after_first, with_end));
        }
        if let Some(we) = with_end {
            with_body.extend(self.ir.blocks[we.0 as usize].stmts.clone());
            out.push(Stmt::With {
                object: obj_expr,
                body: with_body,
            });
            self.advance_terminator(we, stop, out)
        } else {
            out.push(Stmt::With {
                object: obj_expr,
                body: with_body,
            });
            None
        }
    }

    fn advance_terminator(
        &mut self,
        bid: BasicBlockId,
        stop: Option<BasicBlockId>,
        out: &mut Vec<Stmt>,
    ) -> Option<BasicBlockId> {
        let term = self.ir.blocks[bid.0 as usize].terminator.clone();
        match term {
            LiftedTerminator::ReturnVoid => {
                out.push(Stmt::Return(None));
                None
            }
            LiftedTerminator::ReturnValue(e) => {
                out.push(Stmt::Return(Some(e)));
                None
            }
            LiftedTerminator::Throw(e) => {
                out.push(Stmt::Throw(e));
                None
            }
            LiftedTerminator::Fallthrough(next) | LiftedTerminator::Jump(next) => next,
            LiftedTerminator::CondBranch {
                cond,
                taken,
                fallthrough,
            } => self.advance_cond_branch(bid, cond, taken, fallthrough, stop, out),
            LiftedTerminator::LookupSwitch {
                expr,
                default_target,
                case_targets,
                two_stage_cases,
                two_stage_default,
            } => {
                let (sw_stmt, next_after) = self.structure_switch(
                    bid,
                    expr,
                    default_target,
                    &case_targets,
                    two_stage_cases,
                    two_stage_default,
                    stop,
                );
                out.push(sw_stmt);
                next_after
            }
        }
    }

    #[inline(never)]
    fn advance_cond_branch(
        &mut self,
        bid: BasicBlockId,
        cond: crate::lift::stack::BranchCond,
        taken: Option<BasicBlockId>,
        fallthrough: Option<BasicBlockId>,
        stop: Option<BasicBlockId>,
        out: &mut Vec<Stmt>,
    ) -> Option<BasicBlockId> {
                // Early `if (cond) break/continue;` detection
                if let Some(t) = taken {
                    if let Some(jmp) = self.check_control_jump(t) {
                        out.push(Stmt::If {
                            cond: cond.taken_cond,
                            then_branch: vec![jmp],
                            else_branch: None,
                        });
                        return fallthrough;
                    }
                }
                if let Some(f) = fallthrough {
                    if let Some(jmp) = self.check_control_jump(f) {
                        out.push(Stmt::If {
                            cond: cond.fallthrough_cond,
                            then_branch: vec![jmp],
                            else_branch: None,
                        });
                        return taken;
                    }
                }

                // Compute merge point `outer_join` via post-dominator clamped to `stop` / active break/continue.
                let outer_join = self.compute_branch_join(bid, taken, fallthrough, stop);
                let branch_stop = outer_join.or(stop);

                // Guard-clause flattening: when `ipdom[bid]` is `None`, at least one branch exits
                // early (`return`/`throw`) without rejoining the other before virtual `EXIT`.
                // Structure the smaller dominated subtree FIRST; if it always terminates abruptly,
                // emit a flat `if (guard_cond) { ... }` and return the larger continuation directly
                // to `structure_region`'s outer `while` loop — producing idiomatic flat AS3 with
                // O(1) recursion depth even for 350+ sequential early-return guard clauses!
                if self.analysis.ipdom[bid.0 as usize].is_none() {
                    if let (Some(t), Some(f)) = (taken, fallthrough) {
                        if Some(t) != branch_stop && Some(f) != branch_stop && t != f {
                            let t_size = self.analysis.dom_subtree_size(t);
                            let f_size = self.analysis.dom_subtree_size(f);
                            let (small_bid, small_cond, large_bid, large_cond, small_is_taken) =
                                if t_size <= f_size {
                                    (
                                        t,
                                        cond.taken_cond.clone(),
                                        f,
                                        cond.fallthrough_cond.clone(),
                                        true,
                                    )
                                } else {
                                    (
                                        f,
                                        cond.fallthrough_cond.clone(),
                                        t,
                                        cond.taken_cond.clone(),
                                        false,
                                    )
                                };
                            let small_stmts = self.structure_region(Some(small_bid), branch_stop);
                            if !small_stmts.is_empty() && stmts_always_abrupt(&small_stmts) {
                                out.push(Stmt::If {
                                    cond: small_cond,
                                    then_branch: small_stmts,
                                    else_branch: None,
                                });
                                return Some(large_bid);
                            }
                            let large_stmts = self.structure_region(Some(large_bid), branch_stop);
                            if !large_stmts.is_empty() && stmts_always_abrupt(&large_stmts) {
                                out.push(Stmt::If {
                                    cond: large_cond,
                                    then_branch: large_stmts,
                                    else_branch: None,
                                });
                                out.extend(small_stmts);
                                return branch_stop;
                            }
                            let (then_stmts, else_stmts) = if small_is_taken {
                                (large_stmts, small_stmts)
                            } else {
                                (small_stmts, large_stmts)
                            };
                            if then_stmts.is_empty() && !else_stmts.is_empty() {
                                out.push(Stmt::If {
                                    cond: cond.taken_cond,
                                    then_branch: else_stmts,
                                    else_branch: None,
                                });
                            } else {
                                out.push(Stmt::If {
                                    cond: cond.fallthrough_cond,
                                    then_branch: then_stmts,
                                    else_branch: if else_stmts.is_empty() {
                                        None
                                    } else {
                                        Some(else_stmts)
                                    },
                                });
                            }
                            return outer_join;
                        }
                    }
                }

                // Structure `if / else if / ...` cascades ITERATIVELY so even 1,000-branch dispatch tables
                // consume O(1) call-stack frames!

                struct IfChainArm {
                    pre_stmts: Vec<Stmt>,
                    cond: Expr,
                    then_branch: Vec<Stmt>,
                }

                let mut arms: Vec<IfChainArm> = Vec::new();
                let mut cur_pre: Vec<Stmt> = Vec::new();
                let mut cur_cond = cond;
                let mut cur_taken = taken;
                let mut cur_fallthrough = fallthrough;
                let mut final_else: Option<Vec<Stmt>> = None;

                loop {
                    let then_stmts = if cur_fallthrough == branch_stop {
                        Vec::new()
                    } else {
                        self.structure_region(cur_fallthrough, branch_stop)
                    };

                    if cur_taken == branch_stop || cur_taken.is_none() {
                        arms.push(IfChainArm {
                            pre_stmts: cur_pre,
                            cond: cur_cond.fallthrough_cond,
                            then_branch: then_stmts,
                        });
                        break;
                    }

                    // Check if `cur_taken` starts a linear prefix leading into another `CondBranch`
                    // targeting the same `outer_join` / `branch_stop` (i.e. an `else if` arm).
                    let mut next_curr = cur_taken;
                    let mut next_pre: Vec<Stmt> = Vec::new();
                    let mut chained_next: Option<(
                        crate::lift::stack::BranchCond,
                        Option<BasicBlockId>,
                        Option<BasicBlockId>,
                    )> = None;
                    let mut fell_through_to_stop = false;
                    let mut step_fallback_entry = cur_taken;

                    while let Some(ebid) = next_curr {
                        if Some(ebid) == branch_stop {
                            fell_through_to_stop = true;
                            break;
                        }
                        if self.analysis.is_isolated(ebid)
                            || self.next_unentered_try_group(ebid).is_some()
                            || (self.analysis.natural_loops.contains_key(&ebid)
                                && !self.entered_loop_headers.contains(&ebid))
                            || self.is_control_target(ebid)
                        {
                            step_fallback_entry = Some(ebid);
                            break;
                        }
                        let eblk = &self.ir.blocks[ebid.0 as usize];
                        if eblk.folded_away || !eblk.with_opens.is_empty() {
                            step_fallback_entry = Some(ebid);
                            break;
                        }
                        match &eblk.terminator {
                            LiftedTerminator::Fallthrough(nxt) | LiftedTerminator::Jump(nxt) => {
                                if self.step_budget == 0 {
                                    step_fallback_entry = Some(ebid);
                                    break;
                                }
                                self.step_budget -= 1;
                                next_pre.extend(eblk.stmts.clone());
                                next_curr = *nxt;
                                step_fallback_entry = *nxt;
                            }
                            LiftedTerminator::CondBranch {
                                cond: c2,
                                taken: t2,
                                fallthrough: f2,
                            } => {
                                let early_t = t2.and_then(|t| self.check_control_jump(t)).is_some();
                                let early_f = f2.and_then(|f| self.check_control_jump(f)).is_some();
                                let j2 = self.compute_branch_join(ebid, *t2, *f2, branch_stop);
                                if !early_t
                                    && !early_f
                                    && (j2 == outer_join || j2 == branch_stop)
                                    && self.step_budget > 0
                                {
                                    self.step_budget -= 1;
                                    next_pre.extend(eblk.stmts.clone());
                                    chained_next = Some((c2.clone(), *t2, *f2));
                                } else {
                                    step_fallback_entry = Some(ebid);
                                }
                                break;
                            }
                            _ => {
                                step_fallback_entry = Some(ebid);
                                break;
                            }
                        }
                    }

                    if let Some((c2, t2, f2)) = chained_next {
                        arms.push(IfChainArm {
                            pre_stmts: cur_pre,
                            cond: cur_cond.fallthrough_cond,
                            then_branch: then_stmts,
                        });
                        cur_pre = next_pre;
                        cur_cond = c2;
                        cur_taken = t2;
                        cur_fallthrough = f2;
                        continue;
                    }

                    // Not a chained `else if`: structure final `else` branch once
                    let mut else_stmts = next_pre;
                    if !fell_through_to_stop && step_fallback_entry != branch_stop {
                        else_stmts.extend(self.structure_region(step_fallback_entry, branch_stop));
                    }

                    if then_stmts.is_empty() && !else_stmts.is_empty() && arms.is_empty() {
                        out.push(Stmt::If {
                            cond: cur_cond.taken_cond,
                            then_branch: else_stmts,
                            else_branch: None,
                        });
                        return outer_join;
                    }

                    arms.push(IfChainArm {
                        pre_stmts: cur_pre,
                        cond: cur_cond.fallthrough_cond,
                        then_branch: then_stmts,
                    });
                    if !else_stmts.is_empty() {
                        final_else = Some(else_stmts);
                    }
                    break;
                }

                // Fold `arms` right-to-left into nested `Stmt::If`
                let mut acc_else = final_else;
                while let Some(arm) = arms.pop() {
                    let if_stmt = Stmt::If {
                        cond: arm.cond,
                        then_branch: arm.then_branch,
                        else_branch: acc_else,
                    };
                    if arms.is_empty() {
                        out.extend(arm.pre_stmts);
                        out.push(if_stmt);
                        break;
                    } else {
                        let mut block = arm.pre_stmts;
                        block.push(if_stmt);
                        acc_else = Some(block);
                    }
                }
                outer_join
    }

    fn compute_branch_join(
        &self,
        bid: BasicBlockId,
        taken: Option<BasicBlockId>,
        fallthrough: Option<BasicBlockId>,
        stop: Option<BasicBlockId>,
    ) -> Option<BasicBlockId> {
        if taken == fallthrough {
            return taken;
        }
        let ipd = self.analysis.ipdom[bid.0 as usize];
        if let Some(j) = ipd {
            // Do not pick a join that is outside the current `stop` region or is a loop header above us
            if Some(j) == stop {
                return stop;
            }
            if self.is_control_target(j) {
                return Some(j);
            }
            return Some(j);
        }
        stop
    }

    fn check_control_jump(&mut self, target: BasicBlockId) -> Option<Stmt> {
        let total = self.frames.len();
        for idx in (0..total).rev() {
            let is_innermost = idx + 1 == total;
            if self.frames[idx].continue_target == Some(target) {
                let lbl = if is_innermost {
                    None
                } else {
                    let l = self.ensure_frame_label(idx);
                    Some(l)
                };
                return Some(Stmt::Continue(lbl));
            }
            if self.frames[idx].break_target == Some(target) {
                let lbl = if is_innermost {
                    None
                } else {
                    let l = self.ensure_frame_label(idx);
                    Some(l)
                };
                return Some(Stmt::Break(lbl));
            }
        }
        None
    }

    fn is_control_target(&self, target: BasicBlockId) -> bool {
        self.frames
            .iter()
            .any(|f| f.break_target == Some(target) || f.continue_target == Some(target))
    }

    fn ensure_frame_label(&mut self, idx: usize) -> Ident {
        if let Some(lbl) = self.frames[idx].label.clone() {
            self.frames[idx].used_label = true;
            return lbl;
        }
        let lbl = Ident::synthetic(format!("loop_{}", self.next_label_id));
        self.next_label_id += 1;
        self.frames[idx].label = Some(lbl.clone());
        self.frames[idx].used_label = true;
        lbl
    }

    fn next_unentered_try_group(&self, bid: BasicBlockId) -> Option<TryGroup> {
        let groups = self.try_groups_by_start.get(&bid)?;
        groups
            .iter()
            .find(|g| !self.entered_try_ranges.contains(&(g.from, g.to)))
            .cloned()
    }

    #[inline(never)]
    fn structure_try_group(
        &mut self,
        from_bid: BasicBlockId,
        group: &TryGroup,
        stop: Option<BasicBlockId>,
    ) -> (Stmt, Option<BasicBlockId>) {
        let to_bid = self.cfg.block_by_offset(group.to);

        // Determine merge block `after_try` after normal `try` completion and `catch` blocks
        let mut after_try: Option<BasicBlockId> = None;
        // Look at the last block inside `[from, to)` that jumps past `to`
        for blk in &self.cfg.blocks {
            if blk.start_offset >= group.from && blk.start_offset < group.to {
                if let LiftedTerminator::Jump(Some(tgt)) = &self.ir.blocks[blk.id.0 as usize].terminator
                {
                    let tgt_off = self.cfg.blocks[tgt.0 as usize].start_offset;
                    if tgt_off >= group.to {
                        // Prefer target not equal to any catch target of this group
                        let is_catch = group.exc_indices.iter().any(|&ei| {
                            self.cfg.exception_targets.get(ei)
                                == Some(&BranchEdgeTarget::Block(*tgt))
                        });
                        if !is_catch {
                            after_try = Some(*tgt);
                        }
                    }
                }
            }
        }
        if after_try.is_none() {
            after_try = to_bid.and_then(|tb| {
                let is_catch = group.exc_indices.iter().any(|&ei| {
                    self.cfg.exception_targets.get(ei) == Some(&BranchEdgeTarget::Block(tb))
                });
                if is_catch {
                    self.analysis.ipdom[from_bid.0 as usize]
                } else {
                    Some(tb)
                }
            });
        }
        if after_try.is_none() {
            after_try = stop;
        }

        let try_stop = after_try.or(to_bid).or(stop);
        let mut try_body = self.structure_region(Some(from_bid), try_stop);

        let mut catches = Vec::new();
        for &ei in &group.exc_indices {
            let Some(exc) = self.body.exceptions.get(ei) else {
                continue;
            };
            let Some(BranchEdgeTarget::Block(catch_bid)) = self.cfg.exception_targets.get(ei) else {
                continue;
            };
            let (cname, cty) = self.ir.blocks[catch_bid.0 as usize]
                .catch_var
                .clone()
                .unwrap_or_else(|| {
                    let vn = if exc.var_name != 0 {
                        self.abc
                            .cpool
                            .get_multiname(exc.var_name)
                            .ok()
                            .flatten()
                            .and_then(|mn| match mn {
                                crate::pool::MultinameInfo::QName { name, .. }
                                | crate::pool::MultinameInfo::Multiname { name, .. } => {
                                    self.abc.cpool.get_string(*name).ok().flatten().cloned()
                                }
                                _ => None,
                            })
                            .map(Ident::synthetic)
                    } else {
                        None
                    };
                    (
                        vn.unwrap_or_else(|| Ident::synthetic(format!("err_{ei}"))),
                        multiname_to_typeref(self.abc, exc.exc_type),
                    )
                });
            let cbody = self.structure_region(Some(*catch_bid), after_try.or(stop));
            catches.push(CatchClause {
                name: cname,
                ty: cty,
                body: cbody,
                span: Default::default(),
            });
        }

        // Recover symmetric `avmplus` / ASC `try / [catch /] finally` when the group is an outer
        // catch-all (`exc_type == 0, var_name == 0`) whose handler executes `<F>` and rethrows
        // its synthetic catch variable, paired with an identical normal-path `<F>` at `after_try`
        // and clean inlined `<F>` suffixes on any early `return`/`break`/`continue` exits!
        if group.exc_indices.len() == 1 && catches.len() == 1 {
            let ei = group.exc_indices[0];
            if let Some(exc) = self.body.exceptions.get(ei) {
                if exc.exc_type == 0 && exc.var_name == 0 {
                    let rethrow_clause = &catches[0];
                    if let Some((Stmt::Throw(Expr::Local(thrown_id)), fin_prefix)) =
                        rethrow_clause.body.split_last()
                    {
                        if !fin_prefix.is_empty()
                            && thrown_id.raw == rethrow_clause.name.raw
                            && !stmts_reference_ident(fin_prefix, &rethrow_clause.name.raw)
                        {
                            if let Some((matched_next_after, stripped_try, inner_catches)) =
                                self.try_recover_symmetric_finally(
                                    &try_body,
                                    fin_prefix,
                                    after_try,
                                    stop,
                                )
                            {
                                let fin_stmts = fin_prefix.to_vec();
                                try_body = stripped_try;
                                catches = inner_catches;
                                return (
                                    Stmt::Try {
                                        try_body,
                                        catches,
                                        finally_body: Some(fin_stmts),
                                    },
                                    matched_next_after,
                                );
                            }
                        }
                    }
                }
            }
        }

        let stmt = Stmt::Try {
            try_body,
            catches,
            finally_body: None,
        };
        (stmt, after_try)
    }

    fn compute_block0_post_prologue_instr(&self) -> Option<usize> {
        let blk0 = self.cfg.blocks.first()?;
        let instrs = self.cfg.block_instrs(blk0);
        let mut ii = 0usize;
        if instrs.len() >= 2
            && matches!(instrs[0].op, Avm2Op::GetLocal0 | Avm2Op::GetLocal(0))
            && matches!(instrs[1].op, Avm2Op::PushScope)
        {
            ii = 2;
        }
        if ii + 4 <= instrs.len()
            && matches!(instrs[ii].op, Avm2Op::NewActivation)
            && matches!(instrs[ii + 1].op, Avm2Op::Dup)
            && matches!(
                (&instrs[ii + 2].op, self.ir.activation_reg),
                (Avm2Op::SetLocal0, Some(0))
                    | (Avm2Op::SetLocal1, Some(1))
                    | (Avm2Op::SetLocal2, Some(2))
                    | (Avm2Op::SetLocal3, Some(3))
            )
            && matches!(instrs[ii + 3].op, Avm2Op::PushScope)
        {
            ii += 4;
        } else if ii + 4 <= instrs.len()
            && matches!(instrs[ii].op, Avm2Op::NewActivation)
            && matches!(instrs[ii + 1].op, Avm2Op::Dup)
            && matches!(
                (&instrs[ii + 2].op, self.ir.activation_reg),
                (Avm2Op::SetLocal(r), Some(ar)) if *r == ar
            )
            && matches!(instrs[ii + 3].op, Avm2Op::PushScope)
        {
            ii += 4;
        }
        (ii > 0).then_some(blk0.instr_range.start + ii)
    }

    fn emit_whole_method_raw_fallback(&mut self) -> Stmt {
        let mut blocks: Vec<BasicBlockId> = (0..self.cfg.blocks.len())
            .filter(|&bidx| self.analysis.reachable[bidx])
            .map(|bidx| BasicBlockId(bidx as u32))
            .collect();
        if blocks.is_empty() {
            blocks.push(BasicBlockId(0));
        }
        let entry_has_internal_pred = self
            .analysis
            .normal_preds
            .first()
            .is_some_and(|p| !p.is_empty());
        let block_set: FxHashSet<BasicBlockId> = blocks.iter().copied().collect();
        let region = IsolatedRawRegion {
            entry: BasicBlockId(0),
            blocks,
            block_set,
            exit: None,
            entry_has_internal_pred,
        };
        let rb = self.synthesize_raw_bytecode(&region);
        self.raw_block_count = 1;
        Stmt::RawBytecode(rb)
    }

    fn try_recover_symmetric_finally(
        &self,
        raw_try_body: &[Stmt],
        fin_stmts: &[Stmt],
        after_try: Option<BasicBlockId>,
        stop: Option<BasicBlockId>,
    ) -> Option<(Option<BasicBlockId>, Vec<Stmt>, Vec<CatchClause>)> {
        // 1. Check normal-path `after_try` linear block chain starts with exact `fin_stmts`
        let next_after = if let Some(norm_start) = after_try {
            if Some(norm_start) == stop {
                return None;
            }
            let mut acc: Vec<Stmt> = Vec::new();
            let mut cur = Some(norm_start);
            let mut steps = 0usize;
            while let Some(b) = cur {
                if Some(b) == stop || steps > 16 || self.analysis.is_isolated(b) {
                    return None;
                }
                steps += 1;
                let ir_blk = &self.ir.blocks[b.0 as usize];
                acc.extend(ir_blk.stmts.iter().cloned());
                match &ir_blk.terminator {
                    LiftedTerminator::Jump(nxt) | LiftedTerminator::Fallthrough(nxt) => {
                        cur = *nxt;
                    }
                    LiftedTerminator::ReturnVoid => {
                        acc.push(Stmt::Return(None));
                        cur = None;
                    }
                    LiftedTerminator::ReturnValue(e) => {
                        acc.push(Stmt::Return(Some(e.clone())));
                        cur = None;
                    }
                    LiftedTerminator::Throw(e) => {
                        acc.push(Stmt::Throw(e.clone()));
                        cur = None;
                    }
                    _ => return None,
                }
                if acc.len() >= fin_stmts.len() {
                    break;
                }
            }
            if acc.as_slice() != fin_stmts {
                return None;
            }
            cur
        } else {
            None
        };

        // 2. Unwrap single inner `Stmt::Try { finally_body: None, .. }` if this outer catch-all
        //    wraps a `try { ... } catch (...) { ... }` block
        let (mut cand_try, mut cand_catches) = if raw_try_body.len() == 1 {
            if let Stmt::Try {
                try_body: inner_t,
                catches: inner_c,
                finally_body: None,
            } = &raw_try_body[0]
            {
                (inner_t.clone(), inner_c.clone())
            } else {
                (raw_try_body.to_vec(), Vec::new())
            }
        } else {
            (raw_try_body.to_vec(), Vec::new())
        };

        // 3. Verify and strip trailing `fin_stmts` immediately preceding every early `return`,
        //    outer `break`, or outer `continue` inside `cand_try` and `cand_catches`.
        if !strip_inlined_finally_before_abrupt(&mut cand_try, fin_stmts, 0, 0) {
            return None;
        }
        for c in &mut cand_catches {
            if !strip_inlined_finally_before_abrupt(&mut c.body, fin_stmts, 0, 0) {
                return None;
            }
        }

        Some((next_after, cand_try, cand_catches))
    }

    #[inline(never)]
    fn structure_loop(
        &mut self,
        header: BasicBlockId,
        nloop: &crate::lift::dom::NaturalLoop,
        stop: Option<BasicBlockId>,
    ) -> (Stmt, Option<BasicBlockId>) {
        let loop_exit = nloop
            .exits
            .first()
            .copied()
            .or_else(|| self.analysis.ipdom[header.0 as usize])
            .or(stop);

        let hblk = &self.ir.blocks[header.0 as usize];

        // Pattern A: Top-tested `while (cond)` (also matches ASC's `jump L_cond; L_body: ...; L_cond: iftrue L_body`!)
        if let LiftedTerminator::CondBranch {
            cond,
            taken,
            fallthrough,
        } = &hblk.terminator
        {
            let taken_in = taken.is_some_and(|t| nloop.body.contains(&t));
            let fall_in = fallthrough.is_some_and(|f| nloop.body.contains(&f));
            if taken_in != fall_in && hblk.stmts.is_empty() {
                let (body_entry, exit_target, loop_cond) = if taken_in {
                    (*taken, *fallthrough, cond.taken_cond.clone())
                } else {
                    (*fallthrough, *taken, cond.fallthrough_cond.clone())
                };
                self.frames.push(ControlFrame {
                    break_target: exit_target.or(loop_exit),
                    continue_target: Some(header),
                    label: None,
                    used_label: false,
                });
                let body = if body_entry == Some(header) {
                    Vec::new()
                } else {
                    self.structure_region(body_entry, Some(header))
                };
                let frame = self.frames.pop().unwrap();
                let label = if frame.used_label { frame.label } else { None };
                return (
                    Stmt::While {
                        label,
                        cond: loop_cond,
                        body,
                    },
                    exit_target.or(loop_exit),
                );
            }
        }

        // Pattern B: `do { body } while (cond);` (single latch != header with CondBranch back to header)
        if nloop.latches.len() == 1 && nloop.latches[0] != header {
            let latch = nloop.latches[0];
            if let LiftedTerminator::CondBranch {
                cond,
                taken,
                fallthrough,
            } = &self.ir.blocks[latch.0 as usize].terminator
            {
                let taken_back = *taken == Some(header);
                let fall_back = *fallthrough == Some(header);
                if taken_back != fall_back {
                    let (exit_target, loop_cond) = if taken_back {
                        (*fallthrough, cond.taken_cond.clone())
                    } else {
                        (*taken, cond.fallthrough_cond.clone())
                    };
                    self.frames.push(ControlFrame {
                        break_target: exit_target.or(loop_exit),
                        continue_target: Some(latch),
                        label: None,
                        used_label: false,
                    });
                    let mut body = self.structure_region(Some(header), Some(latch));
                    body.extend(self.ir.blocks[latch.0 as usize].stmts.clone());
                    let frame = self.frames.pop().unwrap();
                    let label = if frame.used_label { frame.label } else { None };
                    return (
                        Stmt::DoWhile {
                            label,
                            body,
                            cond: loop_cond,
                        },
                        exit_target.or(loop_exit),
                    );
                }
            }
        }

        // Pattern C: General `while (true) { ... }` (handles mid-tested, multi-exit, or header-with-stmts loops)
        self.frames.push(ControlFrame {
            break_target: loop_exit,
            continue_target: Some(header),
            label: None,
            used_label: false,
        });
        let mut body = hblk.stmts.clone();
        let next_in_loop = self.advance_terminator(header, Some(header), &mut body);
        if next_in_loop != Some(header) && next_in_loop != loop_exit {
            body.extend(self.structure_region(next_in_loop, Some(header)));
        }
        let frame = self.frames.pop().unwrap();
        let label = if frame.used_label { frame.label } else { None };
        (
            Stmt::While {
                label,
                cond: Expr::Bool(true),
                body,
            },
            loop_exit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn structure_switch(
        &mut self,
        bid: BasicBlockId,
        expr: Expr,
        default_target: Option<BasicBlockId>,
        case_targets: &[Option<BasicBlockId>],
        two_stage_cases: Option<Vec<(Vec<Expr>, BasicBlockId)>>,
        two_stage_default: Option<BasicBlockId>,
        stop: Option<BasicBlockId>,
    ) -> (Stmt, Option<BasicBlockId>) {
        let def_t = two_stage_default.or(default_target);
        let mut switch_exit = self.analysis.ipdom[bid.0 as usize].or(stop);
        if switch_exit.is_none() {
            // When one or more `case` arms `return`/`throw`, `ipdom[bid]` is `None` (EXIT).
            // Recover post-switch convergence block from `def_t` (if case arms `break;` to it)
            // or from common jump targets leaving case arms outside this switch's own case targets.
            let mut case_set: FxHashSet<BasicBlockId> = FxHashSet::default();
            if let Some(ref ts) = two_stage_cases {
                for (_, tgt) in ts {
                    case_set.insert(*tgt);
                }
            } else {
                for ct in case_targets.iter().flatten() {
                    case_set.insert(*ct);
                }
            }
            if let Some(dt) = def_t {
                if !case_set.contains(&dt)
                    && self.analysis.normal_preds[dt.0 as usize].len() > 1
                {
                    switch_exit = Some(dt);
                }
            }
            if switch_exit.is_none() {
                let mut exit_counts: FxHashMap<BasicBlockId, usize> = FxHashMap::default();
                let mut all_arms: Vec<BasicBlockId> = case_set.iter().copied().collect();
                if let Some(dt) = def_t {
                    if !case_set.contains(&dt) {
                        all_arms.push(dt);
                    }
                }
                for arm in &all_arms {
                    let mut work = vec![*arm];
                    let mut seen: FxHashSet<BasicBlockId> = FxHashSet::default();
                    let mut steps = 0usize;
                    while let Some(cur) = work.pop() {
                        if steps >= 64 || !seen.insert(cur) {
                            continue;
                        }
                        steps += 1;
                        let blk = &self.ir.blocks[cur.0 as usize];
                        match &blk.terminator {
                            LiftedTerminator::Jump(Some(t))
                            | LiftedTerminator::Fallthrough(Some(t)) => {
                                if !case_set.contains(t)
                                    && Some(*t) != def_t
                                    && self.analysis.rpo_idx[t.0 as usize]
                                        > self.analysis.rpo_idx[bid.0 as usize]
                                    && !self.is_control_target(*t)
                                {
                                    *exit_counts.entry(*t).or_insert(0) += 1;
                                }
                                work.push(*t);
                            }
                            LiftedTerminator::CondBranch {
                                taken, fallthrough, ..
                            } => {
                                if let Some(t) = taken {
                                    work.push(*t);
                                }
                                if let Some(f) = fallthrough {
                                    work.push(*f);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if let Some((&best_exit, _)) = exit_counts
                    .iter()
                    .max_by(|(b1, c1), (b2, c2)| {
                        c1.cmp(c2).then_with(|| {
                            self.analysis.rpo_idx[b2.0 as usize]
                                .cmp(&self.analysis.rpo_idx[b1.0 as usize])
                        })
                    })
                {
                    if exit_counts[&best_exit] >= 1 {
                        switch_exit = Some(best_exit);
                    }
                }
            }
        }

        // Build ordered unique `(target_block, Vec<Option<Expr>>)` where `None` = `default:`
        let mut ordered_cases: Vec<(BasicBlockId, Vec<Option<Expr>>)> = Vec::new();
        let mut add_case = |target: BasicBlockId, label_expr: Option<Expr>| {
            if let Some((_, labels)) = ordered_cases.iter_mut().find(|(t, _)| *t == target) {
                labels.push(label_expr);
            } else {
                ordered_cases.push((target, vec![label_expr]));
            }
        };

        if let Some(ts_cases) = two_stage_cases {
            for (vals, tgt) in ts_cases {
                for v in vals {
                    add_case(tgt, Some(v));
                }
            }
            if let Some(dt) = def_t {
                if Some(dt) != switch_exit {
                    add_case(dt, None);
                }
            }
        } else {
            for (i, ct) in case_targets.iter().enumerate() {
                if let Some(tgt) = *ct {
                    add_case(tgt, Some(Expr::Int(i as i32)));
                }
            }
            if let Some(dt) = def_t {
                if Some(dt) != switch_exit {
                    add_case(dt, None);
                }
            }
        }

        // Order cases by bytecode start_offset so intentional fallthrough matches physical order!
        ordered_cases.sort_by_key(|(tgt, _)| self.cfg.blocks[tgt.0 as usize].start_offset);

        // Push switch frame (break jumps to `switch_exit`; continue is NOT captured by switch)
        self.frames.push(ControlFrame {
            break_target: switch_exit,
            continue_target: None,
            label: None,
            used_label: false,
        });

        let mut cases = Vec::with_capacity(ordered_cases.len());
        for i in 0..ordered_cases.len() {
            let (tgt, labels) = ordered_cases[i].clone();
            let next_case_tgt = ordered_cases.get(i + 1).map(|(t, _)| *t);
            // Stop either at `switch_exit` OR at the next case's target (fallthrough!)
            let case_stop = next_case_tgt.or(switch_exit);
            let stmts = if Some(tgt) == switch_exit {
                vec![Stmt::Break(None)]
            } else {
                self.structure_region(Some(tgt), case_stop)
            };
            cases.push(SwitchCase { labels, stmts });
        }

        let frame = self.frames.pop().unwrap();
        let label = if frame.used_label { frame.label } else { None };
        (
            Stmt::Switch { label, expr, cases },
            switch_exit,
        )
    }

    fn find_with_close_block(
        &self,
        start: BasicBlockId,
        stop: Option<BasicBlockId>,
    ) -> Option<BasicBlockId> {
        self.analysis
            .rpo
            .iter()
            .find(|&&bid| {
                bid != start
                    && Some(bid) != stop
                    && self.analysis.dominates(start, bid)
                    && self.ir.blocks[bid.0 as usize].with_closes > 0
            })
            .copied()
    }

    /// Synthesizes a lossless, self-contained `raw_bytecode(in: [...], out: [...], stack_delta: 0) { ... }`
    /// block from a Single-Entry Single-Exit `IsolatedRawRegion`.
    #[inline(never)]
    fn synthesize_raw_bytecode(&self, region: &IsolatedRawRegion) -> RawBytecodeBlock {
        // Build offset -> label map for all blocks inside the region + `@exit`
        let mut offset_to_label: FxHashMap<u32, String> = FxHashMap::default();
        for &bid in &region.blocks {
            let blk = &self.cfg.blocks[bid.0 as usize];
            let lbl = format!("L_{}", bid.0);
            offset_to_label.insert(blk.start_offset, lbl.clone());
            if bid == region.entry && !region.entry_has_internal_pred {
                let split_opt = self.ir.blocks[bid.0 as usize]
                    .raw_tail_start_instr
                    .or_else(|| (bid.0 == 0).then(|| self.compute_block0_post_prologue_instr()).flatten());
                if let Some(split_start) = split_opt {
                    if split_start < blk.instr_range.end {
                        offset_to_label.insert(self.cfg.instrs[split_start].offset, lbl);
                    }
                }
            }
        }
        for (pos, &bid) in region.blocks.iter().enumerate() {
            let blk = &self.cfg.blocks[bid.0 as usize];
            let next_lbl = region
                .blocks
                .get(pos + 1)
                .map(|nb| format!("L_{}", nb.0))
                .unwrap_or_else(|| "@exit".to_owned());
            offset_to_label.entry(blk.end_offset).or_insert(next_lbl);
        }
        if let Some(exit_bid) = region.exit {
            let exit_off = self.cfg.blocks[exit_bid.0 as usize].start_offset;
            offset_to_label.insert(exit_off, "@exit".to_owned());
        }

        // Collect all instructions belonging to this region & track local reads/writes
        let mut items: Vec<RawAsmItem> = Vec::new();
        let mut read_before_write: FxHashSet<u32> = FxHashSet::default();
        let mut written_locals: FxHashSet<u32> = FxHashSet::default();
        let mut used_labels: FxHashSet<String> = FxHashSet::default();
        let mut raw_instr_entries: Vec<(Option<String>, RawInstr)> = Vec::new();
        let mut exc_idx_remap: FxHashMap<u32, u32> = FxHashMap::default();

        // First collect internal exception directives whose bounds lie inside this region
        for (orig_ei, exc) in self.body.exceptions.iter().enumerate() {
            if let (Some(from_lbl), Some(tgt_lbl)) = (
                offset_to_label.get(&exc.from),
                offset_to_label.get(&exc.target),
            ) {
                if let Some(to_lbl) = offset_to_label.get(&exc.to) {
                    let local_ei = exc_idx_remap.len() as u32;
                    exc_idx_remap.insert(orig_ei as u32, local_ei);
                    used_labels.insert(from_lbl.clone());
                    used_labels.insert(to_lbl.clone());
                    used_labels.insert(tgt_lbl.clone());
                    items.push(RawAsmItem::TryDirective(Box::new(RawTryDirective {
                        from_label: from_lbl.clone(),
                        to_label: to_lbl.clone(),
                        target_label: tgt_lbl.clone(),
                        exc_type: RawPoolRef::PoolIndex(exc.exc_type),
                        var_name: RawPoolRef::PoolIndex(exc.var_name),
                    })));
                }
            }
        }

        for (pos, &bid) in region.blocks.iter().enumerate() {
            let blk = &self.cfg.blocks[bid.0 as usize];
            let range_start = if bid == region.entry && !region.entry_has_internal_pred {
                self.ir.blocks[bid.0 as usize]
                    .raw_tail_start_instr
                    .or_else(|| (bid.0 == 0).then(|| self.compute_block0_post_prologue_instr()).flatten())
                    .unwrap_or(blk.instr_range.start)
            } else {
                blk.instr_range.start
            };
            let blk_label = format!("L_{}", bid.0);
            let mut attach_label = Some(blk_label);

            for ins in &self.cfg.instrs[range_start..blk.instr_range.end] {
                track_raw_local_io(&ins.op, &mut read_before_write, &mut written_locals);
                let raw_ins = op_to_raw_instr(
                    self.abc,
                    ins,
                    &self.ir.local_names,
                    &offset_to_label,
                    &exc_idx_remap,
                    &mut used_labels,
                );
                raw_instr_entries.push((attach_label.take(), raw_ins));
            }

            // If a block falls through to a non-adjacent block in `region.blocks` (or to `@exit`),
            // emit an explicit `jump` so reordered RPO blocks preserve exact fallthrough semantics!
            let next_rpo_bid = region.blocks.get(pos + 1).copied();
            if let crate::cfg::Terminator::Fallthrough(BranchEdgeTarget::Block(ft)) = &blk.terminator
            {
                if Some(*ft) != next_rpo_bid {
                    let ft_off = self.cfg.blocks[ft.0 as usize].start_offset;
                    if let Some(lbl) = offset_to_label.get(&ft_off) {
                        used_labels.insert(lbl.clone());
                        raw_instr_entries.push((
                            attach_label.take(),
                            RawInstr {
                                mnemonic: "jump".to_owned(),
                                operands: vec![RawOperand::Label(lbl.clone())],
                                span: Default::default(),
                            },
                        ));
                    }
                }
            } else if let crate::cfg::Terminator::CondBranch {
                fallthrough: BranchEdgeTarget::Block(ft),
                ..
            } = &blk.terminator
            {
                if Some(*ft) != next_rpo_bid {
                    let ft_off = self.cfg.blocks[ft.0 as usize].start_offset;
                    if let Some(lbl) = offset_to_label.get(&ft_off) {
                        used_labels.insert(lbl.clone());
                        raw_instr_entries.push((
                            None,
                            RawInstr {
                                mnemonic: "jump".to_owned(),
                                operands: vec![RawOperand::Label(lbl.clone())],
                                span: Default::default(),
                            },
                        ));
                    }
                }
            }
        }

        for (opt_lbl, raw_ins) in raw_instr_entries {
            if let Some(lbl) = opt_lbl {
                if used_labels.contains(&lbl) {
                    items.push(RawAsmItem::Label(lbl));
                }
            }
            items.push(RawAsmItem::Instr(raw_ins));
        }

        if used_labels.contains("@exit") {
            items.push(RawAsmItem::Label("@exit".to_owned()));
        }

        let make_bindings = |regs: FxHashSet<u32>| -> Vec<crate::ast::RawVarBinding> {
            let mut sorted: Vec<u32> = regs
                .into_iter()
                .filter(|&r| r != 0 && Some(r) != self.ir.activation_reg)
                .collect();
            sorted.sort_unstable();
            sorted
                .into_iter()
                .map(|r| crate::ast::RawVarBinding {
                    name: self
                        .ir
                        .local_names
                        .get(r as usize)
                        .cloned()
                        .unwrap_or_else(|| Ident::synthetic(format!("loc{r}"))),
                    ty: self
                        .ir
                        .local_types
                        .get(r as usize)
                        .cloned()
                        .unwrap_or(TypeRef::Any),
                })
                .collect()
        };

        RawBytecodeBlock {
            inputs: make_bindings(read_before_write),
            outputs: make_bindings(written_locals),
            stack_delta: 0,
            items,
            span: Default::default(),
        }
    }
}

// ============================================================================
// Post-Passes: `for-in` / `for-each`, `for (init; cond; update)`, `var` Decls
// ============================================================================

fn build_local_type_map(ir: &LiftedMethodIr) -> FxHashMap<&AbcString, &TypeRef> {
    let mut map = FxHashMap::with_capacity_and_hasher(ir.local_names.len(), Default::default());
    for (idx, id) in ir.local_names.iter().enumerate() {
        if let Some(ty) = ir.local_types.get(idx) {
            map.entry(&id.raw).or_insert(ty);
        }
    }
    map
}

fn upgrade_for_loops(root_stmts: &mut Vec<Stmt>, ir: &LiftedMethodIr) {
    let local_types = build_local_type_map(ir);
    // Iterative worklist over `&mut Vec<Stmt>` -> O(1) call-stack depth!
    let mut work: Vec<&mut Vec<Stmt>> = vec![root_stmts];
    while let Some(stmts) = work.pop() {
        upgrade_for_loops_local(stmts, &local_types);
        for st in stmts.iter_mut() {
            match st {
                Stmt::Block(s) | Stmt::With { body: s, .. } => work.push(s),
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    work.push(then_branch);
                    if let Some(eb) = else_branch {
                        work.push(eb);
                    }
                }
                Stmt::While { body, .. }
                | Stmt::DoWhile { body, .. }
                | Stmt::For { body, .. }
                | Stmt::ForIn { body, .. } => work.push(body),
                Stmt::Switch { cases, .. } => {
                    for c in cases {
                        work.push(&mut c.stmts);
                    }
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    work.push(try_body);
                    for c in catches {
                        work.push(&mut c.body);
                    }
                    if let Some(fb) = finally_body {
                        work.push(fb);
                    }
                }
                _ => {}
            }
        }
    }
}

fn upgrade_for_loops_local(
    stmts: &mut Vec<Stmt>,
    local_types: &FxHashMap<&AbcString, &TypeRef>,
) {
    if stmts.len() < 2 {
        return;
    }

    // 1. Fold `idx = 0; obj = coll; while (__hasnext2(obj, idx, o_reg, i_reg)) { k = __nextname/__nextvalue(obj, idx); ... }`
    //    in strictly linear O(S) time using a single forward output buffer (only tail pops/removals).
    let input = std::mem::take(stmts);
    let mut pass1: Vec<Stmt> = Vec::with_capacity(input.len());

    for st in input {
        let hasnext_match = if let Stmt::While {
            ref label,
            ref cond,
            ..
        } = st
        {
            match cond {
                Expr::Call { callee, args } if args.len() >= 2 => {
                    if let Expr::Lexical(PropName::Ident { name, .. }) = callee.as_ref() {
                        if name.as_str() == "__hasnext2" {
                            if let (Expr::Local(obj_id), Expr::Local(idx_id)) = (&args[0], &args[1]) {
                                Some((label.clone(), obj_id.clone(), idx_id.clone()))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                Expr::Intrinsic {
                    kind: crate::ast::IntrinsicKind::HasNext2,
                    args,
                } if args.len() >= 2 => {
                    if let (Expr::Local(obj_id), Expr::Local(idx_id)) = (&args[0], &args[1]) {
                        Some((label.clone(), obj_id.clone(), idx_id.clone()))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        if let Some((label, obj_id, idx_id)) = hasnext_match {
            let mut st = st;
            let (orig_cond, mut body) = match &mut st {
                Stmt::While { cond, body, .. } => (
                    std::mem::replace(cond, Expr::Undefined),
                    std::mem::take(body),
                ),
                _ => unreachable!(),
            };
            // Look back up to 2 tail statements in `pass1` for `idx = 0` and `obj = coll`
            let mut coll_expr: Option<Expr> = None;
            let mut remove_offsets: Vec<usize> = Vec::new();
            let cur_len = pass1.len();
            for back in 1..=2 {
                if cur_len < back {
                    break;
                }
                let prev_idx = cur_len - back;
                if let Stmt::Expr(Expr::Assign {
                    op: AssignOp::Assign,
                    target,
                    value,
                }) = &pass1[prev_idx]
                {
                    if matches!(target.as_ref(), Expr::Local(id) if id.raw == idx_id.raw) {
                        remove_offsets.push(prev_idx);
                    } else if matches!(target.as_ref(), Expr::Local(id) if id.raw == obj_id.raw) {
                        coll_expr = Some((**value).clone());
                        remove_offsets.push(prev_idx);
                    }
                }
            }

            let mut for_in_info: Option<(bool, ForInBinding, bool)> = None;
            if let Some(Stmt::Expr(Expr::Assign {
                op: AssignOp::Assign,
                target,
                value,
            })) = body.first()
            {
                if let Some(is_each) = match_next_call(value) {
                    let binding = match target.as_ref() {
                        Expr::Local(var_id) => {
                            let ty = local_types
                                .get(&var_id.raw)
                                .copied()
                                .cloned()
                                .unwrap_or(TypeRef::Any);
                            ForInBinding::Var {
                                name: var_id.clone(),
                                ty,
                            }
                        }
                        other => ForInBinding::Target(other.clone()),
                    };
                    for_in_info = Some((is_each, binding, true));
                }
            } else if let Some(first_stmt) = body.first_mut() {
                if let Some((is_each, var_id)) =
                    extract_nested_next_assign_in_stmt(first_stmt, &obj_id, &idx_id)
                {
                    let ty = local_types
                        .get(&var_id.raw)
                        .copied()
                        .cloned()
                        .unwrap_or(TypeRef::Any);
                    for_in_info = Some((is_each, ForInBinding::Var { name: var_id, ty }, false));
                }
            }

            if let (Some(object), Some((is_each, binding, remove_first))) = (coll_expr, for_in_info) {
                if remove_first {
                    body.remove(0);
                }
                remove_offsets.sort_unstable();
                for ridx in remove_offsets.into_iter().rev() {
                    // `ridx >= pass1.len() - 2`, so this shifts at most 1 element ($O(1)$).
                    pass1.remove(ridx);
                }
                pass1.push(Stmt::ForIn {
                    label,
                    is_each,
                    binding,
                    object,
                    body,
                });
                continue;
            }
            pass1.push(Stmt::While {
                label,
                cond: orig_cond,
                body,
            });
            continue;
        }

        pass1.push(st);
    }

    // 2. Fold `init; while (cond) { ...; update; }` into clean `for (init; cond; update) { ... }`
    //    in strictly linear O(S) time using tail `out.pop()` instead of middle-of-Vec shifts!
    let mut out: Vec<Stmt> = Vec::with_capacity(pass1.len());
    for st in pass1 {
        let can_fold = matches!(
            out.last(),
            Some(Stmt::Expr(Expr::Assign {
                op: AssignOp::Assign,
                ..
            }))
        ) && matches!(
            &st,
            Stmt::While { body, .. }
                if !body.is_empty()
                    && !stmts_contain_continue(body)
                    && is_for_update_stmt(body.last().unwrap())
        );

        if can_fold {
            let init_stmt = out.pop().unwrap();
            let mut st = st;
            let (label, cond, mut body) = match &mut st {
                Stmt::While { label, cond, body } => (
                    label.take(),
                    std::mem::replace(cond, Expr::Undefined),
                    std::mem::take(body),
                ),
                _ => unreachable!(),
            };
            let mut popped_last = body.pop().unwrap();
            let update_expr = match &mut popped_last {
                Stmt::Expr(e) => std::mem::replace(e, Expr::Undefined),
                _ => unreachable!(),
            };
            out.push(Stmt::For {
                label,
                init: Some(Box::new(init_stmt)),
                cond: Some(cond),
                update: Some(update_expr),
                body,
            });
        } else {
            out.push(st);
        }
    }

    *stmts = out;
}

fn match_next_call(expr: &Expr) -> Option<bool> {
    let inner = match expr {
        Expr::Coerce { expr, .. } | Expr::AsType { expr, .. } => expr.as_ref(),
        Expr::Intrinsic {
            kind: crate::ast::IntrinsicKind::CoerceS,
            args,
        } if args.len() == 1 => &args[0],
        other => other,
    };
    match inner {
        Expr::Call { callee, .. } => {
            if let Expr::Lexical(PropName::Ident { name, .. }) = callee.as_ref() {
                if name.as_str() == "__nextname" {
                    return Some(false);
                }
                if name.as_str() == "__nextvalue" {
                    return Some(true);
                }
            }
            None
        }
        Expr::Intrinsic {
            kind: crate::ast::IntrinsicKind::NextName,
            ..
        } => Some(false),
        Expr::Intrinsic {
            kind: crate::ast::IntrinsicKind::NextValue,
            ..
        } => Some(true),
        _ => None,
    }
}

fn match_next_call_for_pair(expr: &Expr, obj_id: &Ident, idx_id: &Ident) -> Option<bool> {
    let inner = match expr {
        Expr::Coerce { expr, .. } | Expr::AsType { expr, .. } => expr.as_ref(),
        Expr::Intrinsic {
            kind: crate::ast::IntrinsicKind::CoerceS,
            args,
        } if args.len() == 1 => &args[0],
        other => other,
    };
    let (is_each, args) = match inner {
        Expr::Call { callee, args } => {
            let Expr::Lexical(PropName::Ident { name, .. }) = callee.as_ref() else {
                return None;
            };
            match name.as_str() {
                "__nextname" => (false, args.as_slice()),
                "__nextvalue" => (true, args.as_slice()),
                _ => return None,
            }
        }
        Expr::Intrinsic {
            kind: crate::ast::IntrinsicKind::NextName,
            args,
        } => (false, args.as_slice()),
        Expr::Intrinsic {
            kind: crate::ast::IntrinsicKind::NextValue,
            args,
        } => (true, args.as_slice()),
        _ => return None,
    };
    if args.len() >= 2
        && matches!(&args[0], Expr::Local(o) if o.raw == obj_id.raw)
        && matches!(&args[1], Expr::Local(i) if i.raw == idx_id.raw)
    {
        Some(is_each)
    } else {
        None
    }
}

fn extract_nested_next_assign_in_expr(
    e: &mut Expr,
    obj_id: &Ident,
    idx_id: &Ident,
) -> Option<(bool, Ident)> {
    match e {
        Expr::Assign {
            op: AssignOp::Assign,
            target,
            value,
        } => {
            if let Expr::Local(var_id) = target.as_ref() {
                if let Some(is_each) = match_next_call_for_pair(value, obj_id, idx_id) {
                    let var_clone = var_id.clone();
                    *e = Expr::Local(var_clone.clone());
                    return Some((is_each, var_clone));
                }
            }
            None
        }
        Expr::Unary { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::AsType { expr, .. }
        | Expr::IsType { expr, .. } => extract_nested_next_assign_in_expr(expr, obj_id, idx_id),
        Expr::Binary { lhs, .. } => extract_nested_next_assign_in_expr(lhs, obj_id, idx_id),
        Expr::Ternary { cond, .. } => extract_nested_next_assign_in_expr(cond, obj_id, idx_id),
        _ => None,
    }
}

fn extract_nested_next_assign_in_stmt(
    stmt: &mut Stmt,
    obj_id: &Ident,
    idx_id: &Ident,
) -> Option<(bool, Ident)> {
    match stmt {
        Stmt::If { cond, .. } => extract_nested_next_assign_in_expr(cond, obj_id, idx_id),
        Stmt::Expr(e) => extract_nested_next_assign_in_expr(e, obj_id, idx_id),
        _ => None,
    }
}

fn is_for_update_stmt(st: &Stmt) -> bool {
    matches!(
        st,
        Stmt::Expr(
            Expr::Unary {
                op: UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec,
                ..
            } | Expr::Assign { .. }
        )
    )
}

fn stmts_always_abrupt(stmts: &[Stmt]) -> bool {
    let mut cur = stmts;
    for _ in 0..16 {
        let Some(last) = cur.last() else {
            return false;
        };
        match last {
            Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_) => return true,
            Stmt::Block(inner) => cur = inner,
            Stmt::If {
                then_branch,
                else_branch: Some(eb),
                ..
            } => {
                return stmts_always_abrupt_leaf(then_branch) && stmts_always_abrupt_leaf(eb);
            }
            _ => return false,
        }
    }
    false
}

fn stmts_always_abrupt_leaf(stmts: &[Stmt]) -> bool {
    matches!(
        stmts.last(),
        Some(Stmt::Return(_) | Stmt::Throw(_) | Stmt::Break(_) | Stmt::Continue(_))
    )
}

fn stmts_contain_continue(stmts: &[Stmt]) -> bool {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = stack.pop() {
        for s in slice {
            match s {
                Stmt::Continue(_) => return true,
                Stmt::Block(ss) | Stmt::With { body: ss, .. } => stack.push(ss),
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    stack.push(then_branch);
                    if let Some(eb) = else_branch {
                        stack.push(eb);
                    }
                }
                Stmt::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.stmts);
                    }
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    stack.push(try_body);
                    for c in catches {
                        stack.push(&c.body);
                    }
                    if let Some(fb) = finally_body {
                        stack.push(fb);
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn insert_var_declarations(stmts: &mut Vec<Stmt>, ir: &LiftedMethodIr) {
    // Collect function-scoped inline declarations (`var ...` / `for (var k in ...)`) separately
    // from block-scoped `catch (e:T)` bindings, because a `catch` parameter only binds inside its
    // own catch body and MUST still be declared as a function-scoped `var` if referenced outside.
    let mut already_declared: FxHashSet<AbcString> = FxHashSet::default();
    let mut catch_vars: FxHashSet<AbcString> = FxHashSet::default();
    collect_inline_declared_vars(stmts, &mut already_declared, &mut catch_vars);
    let local_types = build_local_type_map(ir);

    let mut referenced_locals: Vec<Ident> = Vec::new();
    collect_referenced_local_idents(stmts, &mut referenced_locals);
    let outside_catch_names: FxHashSet<AbcString> = referenced_locals
        .iter()
        .map(|id| id.raw.clone())
        .collect();

    let mut needed: Vec<(Ident, TypeRef)> = Vec::new();
    let mut seen: FxHashSet<AbcString> = FxHashSet::default();

    for &r in &ir.user_local_regs {
        if let Some(name) = ir.local_names.get(r as usize) {
            let is_catch_only =
                catch_vars.contains(&name.raw) && !outside_catch_names.contains(&name.raw);
            if !already_declared.contains(&name.raw)
                && !is_catch_only
                && seen.insert(name.raw.clone())
            {
                let ty = ir
                    .local_types
                    .get(r as usize)
                    .cloned()
                    .unwrap_or(TypeRef::Any);
                needed.push((name.clone(), ty));
            }
        }
    }
    for (name, ty) in &ir.synthetic_locals {
        let is_catch_only =
            catch_vars.contains(&name.raw) && !outside_catch_names.contains(&name.raw);
        if !already_declared.contains(&name.raw)
            && !is_catch_only
            && !ir.excluded_decl_names.contains(&name.raw)
            && seen.insert(name.raw.clone())
        {
            needed.push((name.clone(), ty.clone()));
        }
    }
    for id in referenced_locals {
        if !already_declared.contains(&id.raw)
            && !ir.excluded_decl_names.contains(&id.raw)
            && seen.insert(id.raw.clone())
        {
            let ty = local_types
                .get(&id.raw)
                .copied()
                .cloned()
                .unwrap_or(TypeRef::Any);
            needed.push((id, ty));
        }
    }

    if needed.is_empty() {
        return;
    }

    // Try to merge leading top-level `x = init;` into `var x:T = init;` cleanly!
    let mut hoisted: Vec<Stmt> = Vec::new();
    let mut merged: FxHashSet<AbcString> = FxHashSet::default();
    let needed_map: FxHashMap<AbcString, TypeRef> = needed
        .iter()
        .map(|(id, ty)| (id.raw.clone(), ty.clone()))
        .collect();

    for st in stmts.iter_mut() {
        if let Stmt::Expr(Expr::Assign {
            op: AssignOp::Assign,
            target,
            value,
        }) = st
        {
            if let Expr::Local(id) = target.as_ref() {
                if let Some(ty) = needed_map.get(&id.raw) {
                    if !merged.contains(&id.raw) && !expr_uses_ident(value, &id.raw) {
                        merged.insert(id.raw.clone());
                        *st = Stmt::VarDecl {
                            is_const: false,
                            decls: vec![VarDeclarator {
                                name: id.clone(),
                                ty: ty.clone(),
                                init: Some((**value).clone()),
                                span: Default::default(),
                            }],
                        };
                    }
                }
            }
        } else if let Stmt::For {
            init: Some(init_box),
            ..
        } = st
        {
            if let Stmt::Expr(Expr::Assign {
                op: AssignOp::Assign,
                target,
                value,
            }) = init_box.as_ref()
            {
                if let Expr::Local(id) = target.as_ref() {
                    if let Some(ty) = needed_map.get(&id.raw) {
                        if !merged.contains(&id.raw) {
                            merged.insert(id.raw.clone());
                            **init_box = Stmt::VarDecl {
                                is_const: false,
                                decls: vec![VarDeclarator {
                                    name: id.clone(),
                                    ty: ty.clone(),
                                    init: Some((**value).clone()),
                                    span: Default::default(),
                                }],
                            };
                        }
                    }
                }
            }
        }
    }

    for (name, ty) in needed {
        if !merged.contains(&name.raw) {
            hoisted.push(Stmt::VarDecl {
                is_const: false,
                decls: vec![VarDeclarator {
                    name,
                    ty,
                    init: None,
                    span: Default::default(),
                }],
            });
        }
    }

    if !hoisted.is_empty() {
        hoisted.append(stmts);
        *stmts = hoisted;
    }
}

fn collect_inline_declared_vars(
    stmts: &[Stmt],
    out: &mut FxHashSet<AbcString>,
    catch_vars: &mut FxHashSet<AbcString>,
) {
    let mut stack: Vec<&[Stmt]> = vec![stmts];
    while let Some(slice) = stack.pop() {
        for st in slice {
            match st {
                Stmt::VarDecl { decls, .. } => {
                    for d in decls {
                        out.insert(d.name.raw.clone());
                    }
                }
                Stmt::ForIn { binding, body, .. } => {
                    if let ForInBinding::Var { name, .. } = binding {
                        out.insert(name.raw.clone());
                    }
                    stack.push(body);
                }
                Stmt::Try {
                    try_body,
                    catches,
                    finally_body,
                } => {
                    stack.push(try_body);
                    for c in catches {
                        catch_vars.insert(c.name.raw.clone());
                        stack.push(&c.body);
                    }
                    if let Some(fb) = finally_body {
                        stack.push(fb);
                    }
                }
                Stmt::Block(ss) | Stmt::With { body: ss, .. } => stack.push(ss),
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    stack.push(then_branch);
                    if let Some(eb) = else_branch {
                        stack.push(eb);
                    }
                }
                Stmt::While { body, .. }
                | Stmt::DoWhile { body, .. }
                | Stmt::For { body, .. } => {
                    if let Stmt::For {
                        init: Some(init_s), ..
                    } = st
                    {
                        stack.push(std::slice::from_ref(init_s.as_ref()));
                    }
                    stack.push(body);
                }
                Stmt::Labeled { stmt, .. } => stack.push(std::slice::from_ref(stmt.as_ref())),
                Stmt::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.stmts);
                    }
                }
                _ => {}
            }
        }
    }
}

fn collect_referenced_local_idents(stmts: &[Stmt], out: &mut Vec<Ident>) {
    let mut stmt_stack: Vec<(&[Stmt], Vec<AbcString>)> = vec![(stmts, Vec::new())];
    let mut expr_stack: Vec<(&Expr, Vec<AbcString>)> = Vec::new();
    loop {
        if let Some((e, catches)) = expr_stack.pop() {
            match e {
                Expr::Local(id) => {
                    if !catches.contains(&id.raw) {
                        out.push(id.clone());
                    }
                }
                Expr::Function(_) => {} // inner closure manages its own locals
                Expr::ArrayLit(es)
                | Expr::SuperCall(es)
                | Expr::Comma(es)
                | Expr::VectorLit { elems: es, .. } => {
                    for sub in es {
                        expr_stack.push((sub, catches.clone()));
                    }
                }
                Expr::ObjectLit(pairs) => {
                    for (k, v) in pairs {
                        if let crate::ast::ObjectKey::Computed(ke) = k {
                            expr_stack.push((ke, catches.clone()));
                        }
                        expr_stack.push((v, catches.clone()));
                    }
                }
                Expr::Member { object, prop } | Expr::Descendants { object, prop } => {
                    expr_stack.push((object, catches.clone()));
                    if let PropName::Computed { expr, .. } = prop {
                        expr_stack.push((expr, catches));
                    }
                }
                Expr::Lexical(PropName::Computed { expr, .. })
                | Expr::SuperMember(PropName::Computed { expr, .. }) => {
                    expr_stack.push((expr, catches));
                }
                Expr::Call { callee, args } | Expr::New { callee, args } => {
                    expr_stack.push((callee, catches.clone()));
                    for sub in args {
                        expr_stack.push((sub, catches.clone()));
                    }
                }
                Expr::SuperMethodCall { args, .. } | Expr::Intrinsic { args, .. } => {
                    for sub in args {
                        expr_stack.push((sub, catches.clone()));
                    }
                }
                Expr::Unary { expr, .. }
                | Expr::Delete(expr)
                | Expr::IsType { expr, .. }
                | Expr::AsType { expr, .. }
                | Expr::Coerce { expr, .. }
                | Expr::ApplyType { base: expr, .. } => expr_stack.push((expr, catches)),
                Expr::Binary { lhs, rhs, .. }
                | Expr::IsLate { lhs, rhs }
                | Expr::AsLate { lhs, rhs }
                | Expr::Assign {
                    target: lhs,
                    value: rhs,
                    ..
                } => {
                    expr_stack.push((lhs, catches.clone()));
                    expr_stack.push((rhs, catches));
                }
                Expr::Ternary {
                    cond,
                    then_expr,
                    else_expr,
                } => {
                    expr_stack.push((cond, catches.clone()));
                    expr_stack.push((then_expr, catches.clone()));
                    expr_stack.push((else_expr, catches));
                }
                _ => {}
            }
        } else if let Some((slice, catches)) = stmt_stack.pop() {
            for st in slice {
                match st {
                    Stmt::VarDecl { decls, .. } => {
                        for d in decls {
                            if let Some(ref init) = d.init {
                                expr_stack.push((init, catches.clone()));
                            }
                        }
                    }
                    Stmt::Expr(e) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => {
                        expr_stack.push((e, catches.clone()));
                    }
                    Stmt::Return(Some(e)) => expr_stack.push((e, catches.clone())),
                    Stmt::Block(ss) => stmt_stack.push((ss, catches.clone())),
                    Stmt::With { object, body } => {
                        expr_stack.push((object, catches.clone()));
                        stmt_stack.push((body, catches.clone()));
                    }
                    Stmt::If {
                        cond,
                        then_branch,
                        else_branch,
                    } => {
                        expr_stack.push((cond, catches.clone()));
                        stmt_stack.push((then_branch, catches.clone()));
                        if let Some(eb) = else_branch {
                            stmt_stack.push((eb, catches.clone()));
                        }
                    }
                    Stmt::While { cond, body, .. } | Stmt::DoWhile { cond, body, .. } => {
                        expr_stack.push((cond, catches.clone()));
                        stmt_stack.push((body, catches.clone()));
                    }
                    Stmt::For {
                        init,
                        cond,
                        update,
                        body,
                        ..
                    } => {
                        if let Some(i) = init {
                            stmt_stack.push((std::slice::from_ref(i.as_ref()), catches.clone()));
                        }
                        if let Some(c) = cond {
                            expr_stack.push((c, catches.clone()));
                        }
                        if let Some(u) = update {
                            expr_stack.push((u, catches.clone()));
                        }
                        stmt_stack.push((body, catches.clone()));
                    }
                    Stmt::ForIn {
                        binding,
                        object,
                        body,
                        ..
                    } => {
                        if let ForInBinding::Target(te) = binding {
                            expr_stack.push((te, catches.clone()));
                        }
                        expr_stack.push((object, catches.clone()));
                        stmt_stack.push((body, catches.clone()));
                    }
                    Stmt::Switch { expr, cases, .. } => {
                        expr_stack.push((expr, catches.clone()));
                        for c in cases {
                            for l in c.labels.iter().flatten() {
                                expr_stack.push((l, catches.clone()));
                            }
                            stmt_stack.push((&c.stmts, catches.clone()));
                        }
                    }
                    Stmt::Try {
                        try_body,
                        catches: try_catches,
                        finally_body,
                    } => {
                        stmt_stack.push((try_body, catches.clone()));
                        for c in try_catches {
                            let mut child_catches = catches.clone();
                            child_catches.push(c.name.raw.clone());
                            stmt_stack.push((&c.body, child_catches));
                        }
                        if let Some(fb) = finally_body {
                            stmt_stack.push((fb, catches.clone()));
                        }
                    }
                    Stmt::Labeled { stmt, .. } => {
                        stmt_stack.push((std::slice::from_ref(stmt.as_ref()), catches.clone()));
                    }
                    _ => {}
                }
            }
        } else {
            break;
        }
    }
}

fn expr_uses_ident(root: &Expr, name: &AbcString) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(e) = stack.pop() {
        match e {
            Expr::Local(id) if &id.raw == name => return true,
            Expr::Binary { lhs, rhs, .. }
            | Expr::Assign {
                target: lhs,
                value: rhs,
                ..
            } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            Expr::Unary { expr, .. }
            | Expr::Coerce { expr, .. }
            | Expr::AsType { expr, .. }
            | Expr::IsType { expr, .. } => stack.push(expr),
            Expr::Call { callee, args } | Expr::New { callee, args } => {
                stack.push(callee);
                stack.extend(args.iter());
            }
            Expr::Member { object, .. } => stack.push(object),
            _ => {}
        }
    }
    false
}

// ============================================================================
// Raw Bytecode Synthesis Helpers (All ~160 `Avm2Op`s -> Canonical Mnemonics)
// ============================================================================

fn track_raw_local_io(
    op: &Avm2Op,
    read_before_write: &mut FxHashSet<u32>,
    written: &mut FxHashSet<u32>,
) {
    let mut note_read = |r: u32| {
        if !written.contains(&r) {
            read_before_write.insert(r);
        }
    };
    match *op {
        Avm2Op::GetLocal0 => note_read(0),
        Avm2Op::GetLocal1 => note_read(1),
        Avm2Op::GetLocal2 => note_read(2),
        Avm2Op::GetLocal3 => note_read(3),
        Avm2Op::GetLocal(r) => note_read(r),
        Avm2Op::SetLocal0 => {
            written.insert(0);
        }
        Avm2Op::SetLocal1 => {
            written.insert(1);
        }
        Avm2Op::SetLocal2 => {
            written.insert(2);
        }
        Avm2Op::SetLocal3 => {
            written.insert(3);
        }
        Avm2Op::SetLocal(r) | Avm2Op::Kill(r) => {
            written.insert(r);
        }
        Avm2Op::IncLocal(r)
        | Avm2Op::DecLocal(r)
        | Avm2Op::IncLocalI(r)
        | Avm2Op::DecLocalI(r) => {
            note_read(r);
            written.insert(r);
        }
        Avm2Op::HasNext2 {
            object_reg,
            index_reg,
        } => {
            note_read(object_reg);
            note_read(index_reg);
            written.insert(object_reg);
            written.insert(index_reg);
        }
        _ => {}
    }
}

fn local_operand(r: u32, local_names: &[Ident]) -> RawOperand {
    if r == 0 {
        return RawOperand::Local(RawLocalRef::Reg(0));
    }
    if let Some(name) = local_names.get(r as usize) {
        RawOperand::Local(RawLocalRef::Name(name.clone()))
    } else {
        RawOperand::Local(RawLocalRef::Reg(r))
    }
}

fn resolve_raw_branch_label(
    abs: i64,
    offset_to_label: &FxHashMap<u32, String>,
    used_labels: &mut FxHashSet<String>,
) -> String {
    if let Ok(off) = u32::try_from(abs) {
        if let Some(lbl) = offset_to_label.get(&off) {
            used_labels.insert(lbl.clone());
            return lbl.clone();
        }
    }
    used_labels.insert("@exit".to_owned());
    "@exit".to_owned()
}

fn op_to_raw_instr(
    abc: &AbcFileSnapshot,
    ins: &crate::op::DecodedInstr,
    local_names: &[Ident],
    offset_to_label: &FxHashMap<u32, String>,
    exc_idx_remap: &FxHashMap<u32, u32>,
    used_labels: &mut FxHashSet<String>,
) -> RawInstr {
    let mk = |mnemonic: &str, operands: Vec<RawOperand>| RawInstr {
        mnemonic: mnemonic.to_owned(),
        operands,
        span: Default::default(),
    };

    if let Some(abs) = ins.branch_target_offset() {
        let lbl = resolve_raw_branch_label(abs, offset_to_label, used_labels);
        let mnem = match ins.op {
            Avm2Op::IfNlt(_) => "ifnlt",
            Avm2Op::IfNle(_) => "ifnle",
            Avm2Op::IfNgt(_) => "ifngt",
            Avm2Op::IfNge(_) => "ifnge",
            Avm2Op::Jump(_) => "jump",
            Avm2Op::IfTrue(_) => "iftrue",
            Avm2Op::IfFalse(_) => "iffalse",
            Avm2Op::IfEq(_) => "ifeq",
            Avm2Op::IfNe(_) => "ifne",
            Avm2Op::IfLt(_) => "iflt",
            Avm2Op::IfLe(_) => "ifle",
            Avm2Op::IfGt(_) => "ifgt",
            Avm2Op::IfGe(_) => "ifge",
            Avm2Op::IfStrictEq(_) => "ifstricteq",
            Avm2Op::IfStrictNe(_) => "ifstrictne",
            _ => "jump",
        };
        return mk(mnem, vec![RawOperand::Label(lbl)]);
    }

    if let Some((def_abs, cases_abs)) = ins.lookup_switch_targets() {
        let def_lbl = resolve_raw_branch_label(def_abs, offset_to_label, used_labels);
        let case_lbls: Vec<String> = cases_abs
            .into_iter()
            .map(|c| resolve_raw_branch_label(c, offset_to_label, used_labels))
            .collect();
        return mk(
            "lookupswitch",
            vec![RawOperand::Label(def_lbl), RawOperand::LabelList(case_lbls)],
        );
    }

    match &ins.op {
        Avm2Op::Bkpt => mk("bkpt", vec![]),
        Avm2Op::Nop => mk("nop", vec![]),
        Avm2Op::Throw => mk("throw", vec![]),
        Avm2Op::GetSuper(m) => mk("getsuper", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))]),
        Avm2Op::SetSuper(m) => mk("setsuper", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))]),
        Avm2Op::Dxns(s) => mk("dxns", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*s))]),
        Avm2Op::DxnsLate => mk("dxnslate", vec![]),
        Avm2Op::Kill(r) => mk("kill", vec![local_operand(*r, local_names)]),
        Avm2Op::Label => mk("label", vec![]),
        Avm2Op::Lf32x4 => mk("lf32x4", vec![]),
        Avm2Op::Sf32x4 => mk("sf32x4", vec![]),
        Avm2Op::PushWith => mk("pushwith", vec![]),
        Avm2Op::PopScope => mk("popscope", vec![]),
        Avm2Op::NextName => mk("nextname", vec![]),
        Avm2Op::HasNext => mk("hasnext", vec![]),
        Avm2Op::PushNull => mk("pushnull", vec![]),
        Avm2Op::PushUndefined => mk("pushundefined", vec![]),
        Avm2Op::PushFloat(i) => mk("pushfloat", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*i))]),
        Avm2Op::NextValue => mk("nextvalue", vec![]),
        Avm2Op::PushByte(b) => mk("pushbyte", vec![RawOperand::Int(i32::from(*b))]),
        Avm2Op::PushShort(v) => mk("pushshort", vec![RawOperand::Int(*v)]),
        Avm2Op::PushTrue => mk("pushtrue", vec![]),
        Avm2Op::PushFalse => mk("pushfalse", vec![]),
        Avm2Op::PushNan => mk("pushnan", vec![]),
        Avm2Op::Pop => mk("pop", vec![]),
        Avm2Op::Dup => mk("dup", vec![]),
        Avm2Op::Swap => mk("swap", vec![]),
        Avm2Op::PushString(i) => {
            let s = abc
                .cpool
                .get_string(*i)
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| AbcString::from_utf8(""));
            mk("pushstring", vec![RawOperand::Pool(RawPoolRef::StringLit(s))])
        }
        Avm2Op::PushInt(i) => {
            let v = abc.cpool.get_int(*i).unwrap_or(0);
            mk("pushint", vec![RawOperand::Pool(RawPoolRef::IntLit(v))])
        }
        Avm2Op::PushUint(i) => {
            let v = abc.cpool.get_uint(*i).unwrap_or(0);
            mk("pushuint", vec![RawOperand::Pool(RawPoolRef::UintLit(v))])
        }
        Avm2Op::PushDouble(i) => {
            let bits = abc.cpool.get_double_bits(*i).unwrap_or(f64::NAN.to_bits());
            mk(
                "pushdouble",
                vec![RawOperand::Pool(RawPoolRef::DoubleBits(bits))],
            )
        }
        Avm2Op::PushScope => mk("pushscope", vec![]),
        Avm2Op::PushNamespace(i) => {
            mk("pushnamespace", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*i))])
        }
        Avm2Op::HasNext2 {
            object_reg,
            index_reg,
        } => mk(
            "hasnext2",
            vec![
                local_operand(*object_reg, local_names),
                local_operand(*index_reg, local_names),
            ],
        ),
        Avm2Op::Li8 => mk("li8", vec![]),
        Avm2Op::Li16 => mk("li16", vec![]),
        Avm2Op::Li32 => mk("li32", vec![]),
        Avm2Op::Lf32 => mk("lf32", vec![]),
        Avm2Op::Lf64 => mk("lf64", vec![]),
        Avm2Op::Si8 => mk("si8", vec![]),
        Avm2Op::Si16 => mk("si16", vec![]),
        Avm2Op::Si32 => mk("si32", vec![]),
        Avm2Op::Sf32 => mk("sf32", vec![]),
        Avm2Op::Sf64 => mk("sf64", vec![]),
        Avm2Op::NewFunction(m) => {
            mk("newfunction", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::Call(a) => mk("call", vec![RawOperand::U32(*a)]),
        Avm2Op::Construct(a) => mk("construct", vec![RawOperand::U32(*a)]),
        Avm2Op::CallMethod { disp_id, arg_count } => {
            mk("callmethod", vec![RawOperand::U32(*disp_id), RawOperand::U32(*arg_count)])
        }
        Avm2Op::CallStatic { method, arg_count } => mk(
            "callstatic",
            vec![
                RawOperand::Pool(RawPoolRef::PoolIndex(*method)),
                RawOperand::U32(*arg_count),
            ],
        ),
        Avm2Op::CallSuper {
            multiname,
            arg_count,
        } => mk(
            "callsuper",
            vec![
                RawOperand::Pool(RawPoolRef::PoolIndex(*multiname)),
                RawOperand::U32(*arg_count),
            ],
        ),
        Avm2Op::CallProperty {
            multiname,
            arg_count,
        } => mk(
            "callproperty",
            vec![
                RawOperand::Pool(RawPoolRef::PoolIndex(*multiname)),
                RawOperand::U32(*arg_count),
            ],
        ),
        Avm2Op::ReturnVoid => mk("returnvoid", vec![]),
        Avm2Op::ReturnValue => mk("returnvalue", vec![]),
        Avm2Op::ConstructSuper(a) => mk("constructsuper", vec![RawOperand::U32(*a)]),
        Avm2Op::ConstructProp {
            multiname,
            arg_count,
        } => mk(
            "constructprop",
            vec![
                RawOperand::Pool(RawPoolRef::PoolIndex(*multiname)),
                RawOperand::U32(*arg_count),
            ],
        ),
        Avm2Op::CallSuperId => mk("callsuperid", vec![]),
        Avm2Op::CallPropLex {
            multiname,
            arg_count,
        } => mk(
            "callproplex",
            vec![
                RawOperand::Pool(RawPoolRef::PoolIndex(*multiname)),
                RawOperand::U32(*arg_count),
            ],
        ),
        Avm2Op::CallInterface { method, arg_count } => mk(
            "callinterface",
            vec![
                RawOperand::Pool(RawPoolRef::PoolIndex(*method)),
                RawOperand::U32(*arg_count),
            ],
        ),
        Avm2Op::CallSuperVoid {
            multiname,
            arg_count,
        } => mk(
            "callsupervoid",
            vec![
                RawOperand::Pool(RawPoolRef::PoolIndex(*multiname)),
                RawOperand::U32(*arg_count),
            ],
        ),
        Avm2Op::CallPropVoid {
            multiname,
            arg_count,
        } => mk(
            "callpropvoid",
            vec![
                RawOperand::Pool(RawPoolRef::PoolIndex(*multiname)),
                RawOperand::U32(*arg_count),
            ],
        ),
        Avm2Op::Sxi1 => mk("sxi1", vec![]),
        Avm2Op::Sxi8 => mk("sxi8", vec![]),
        Avm2Op::Sxi16 => mk("sxi16", vec![]),
        Avm2Op::ApplyType(a) => mk("applytype", vec![RawOperand::U32(*a)]),
        Avm2Op::NewObject(a) => mk("newobject", vec![RawOperand::U32(*a)]),
        Avm2Op::NewArray(a) => mk("newarray", vec![RawOperand::U32(*a)]),
        Avm2Op::NewActivation => mk("newactivation", vec![]),
        Avm2Op::NewClass(c) => mk("newclass", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*c))]),
        Avm2Op::GetDescendants(m) => {
            mk("getdescendants", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::NewCatch(e) => {
            let mapped = exc_idx_remap.get(e).copied().unwrap_or(0);
            mk("newcatch", vec![RawOperand::U32(mapped)])
        }
        Avm2Op::FindPropGlobalStrict(m) => {
            mk("findpropglobalstrict", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::FindPropGlobal(m) => {
            mk("findpropglobal", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::FindPropStrict(m) => {
            mk("findpropstrict", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::FindProperty(m) => {
            mk("findproperty", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::FindDef(m) => mk("finddef", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))]),
        Avm2Op::GetLex(m) => mk("getlex", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))]),
        Avm2Op::SetProperty(m) => {
            mk("setproperty", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::GetLocal0 => mk("getlocal_0", vec![]),
        Avm2Op::GetLocal1 => mk("getlocal", vec![local_operand(1, local_names)]),
        Avm2Op::GetLocal2 => mk("getlocal", vec![local_operand(2, local_names)]),
        Avm2Op::GetLocal3 => mk("getlocal", vec![local_operand(3, local_names)]),
        Avm2Op::GetLocal(r) => mk("getlocal", vec![local_operand(*r, local_names)]),
        Avm2Op::SetLocal0 => mk("setlocal_0", vec![]),
        Avm2Op::SetLocal1 => mk("setlocal", vec![local_operand(1, local_names)]),
        Avm2Op::SetLocal2 => mk("setlocal", vec![local_operand(2, local_names)]),
        Avm2Op::SetLocal3 => mk("setlocal", vec![local_operand(3, local_names)]),
        Avm2Op::SetLocal(r) => mk("setlocal", vec![local_operand(*r, local_names)]),
        Avm2Op::GetGlobalScope => mk("getglobalscope", vec![]),
        Avm2Op::GetScopeObject(i) => mk("getscopeobject", vec![RawOperand::U32(u32::from(*i))]),
        Avm2Op::GetProperty(m) => {
            mk("getproperty", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::GetOuterScope(i) => mk("getouterscope", vec![RawOperand::U32(*i)]),
        Avm2Op::InitProperty(m) => {
            mk("initproperty", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::DeleteProperty(m) => {
            mk("deleteproperty", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))])
        }
        Avm2Op::GetSlot(s) => mk("getslot", vec![RawOperand::U32(*s)]),
        Avm2Op::SetSlot(s) => mk("setslot", vec![RawOperand::U32(*s)]),
        Avm2Op::GetGlobalSlot(s) => mk("getglobalslot", vec![RawOperand::U32(*s)]),
        Avm2Op::SetGlobalSlot(s) => mk("setglobalslot", vec![RawOperand::U32(*s)]),
        Avm2Op::ConvertS => mk("convert_s", vec![]),
        Avm2Op::EscXElem => mk("esc_xelem", vec![]),
        Avm2Op::EscXAttr => mk("esc_xattr", vec![]),
        Avm2Op::ConvertI => mk("convert_i", vec![]),
        Avm2Op::ConvertU => mk("convert_u", vec![]),
        Avm2Op::ConvertD => mk("convert_d", vec![]),
        Avm2Op::ConvertB => mk("convert_b", vec![]),
        Avm2Op::ConvertO => mk("convert_o", vec![]),
        Avm2Op::CheckFilter => mk("checkfilter", vec![]),
        Avm2Op::ConvertF => mk("convert_f", vec![]),
        Avm2Op::Unplus => mk("unplus", vec![]),
        Avm2Op::ConvertF4 => mk("convert_f4", vec![]),
        Avm2Op::Coerce(m) => mk("coerce", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))]),
        Avm2Op::CoerceB => mk("coerce_b", vec![]),
        Avm2Op::CoerceA => mk("coerce_a", vec![]),
        Avm2Op::CoerceI => mk("coerce_i", vec![]),
        Avm2Op::CoerceD => mk("coerce_d", vec![]),
        Avm2Op::CoerceS => mk("coerce_s", vec![]),
        Avm2Op::AsType(m) => mk("astype", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))]),
        Avm2Op::AsTypeLate => mk("astypelate", vec![]),
        Avm2Op::CoerceU => mk("coerce_u", vec![]),
        Avm2Op::CoerceO => mk("coerce_o", vec![]),
        Avm2Op::Negate => mk("negate", vec![]),
        Avm2Op::Increment => mk("increment", vec![]),
        Avm2Op::IncLocal(r) => mk("inclocal", vec![local_operand(*r, local_names)]),
        Avm2Op::Decrement => mk("decrement", vec![]),
        Avm2Op::DecLocal(r) => mk("declocal", vec![local_operand(*r, local_names)]),
        Avm2Op::TypeOf => mk("typeof", vec![]),
        Avm2Op::Not => mk("not", vec![]),
        Avm2Op::BitNot => mk("bitnot", vec![]),
        Avm2Op::Add => mk("add", vec![]),
        Avm2Op::Subtract => mk("subtract", vec![]),
        Avm2Op::Multiply => mk("multiply", vec![]),
        Avm2Op::Divide => mk("divide", vec![]),
        Avm2Op::Modulo => mk("modulo", vec![]),
        Avm2Op::LShift => mk("lshift", vec![]),
        Avm2Op::RShift => mk("rshift", vec![]),
        Avm2Op::URShift => mk("urshift", vec![]),
        Avm2Op::BitAnd => mk("bitand", vec![]),
        Avm2Op::BitOr => mk("bitor", vec![]),
        Avm2Op::BitXor => mk("bitxor", vec![]),
        Avm2Op::Equals => mk("equals", vec![]),
        Avm2Op::StrictEquals => mk("strictequals", vec![]),
        Avm2Op::LessThan => mk("lessthan", vec![]),
        Avm2Op::LessEquals => mk("lessequals", vec![]),
        Avm2Op::GreaterThan => mk("greaterthan", vec![]),
        Avm2Op::GreaterEquals => mk("greaterequals", vec![]),
        Avm2Op::InstanceOf => mk("instanceof", vec![]),
        Avm2Op::IsType(m) => mk("istype", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*m))]),
        Avm2Op::IsTypeLate => mk("istypelate", vec![]),
        Avm2Op::In => mk("in", vec![]),
        Avm2Op::IncrementI => mk("increment_i", vec![]),
        Avm2Op::DecrementI => mk("decrement_i", vec![]),
        Avm2Op::IncLocalI(r) => mk("inclocal_i", vec![local_operand(*r, local_names)]),
        Avm2Op::DecLocalI(r) => mk("declocal_i", vec![local_operand(*r, local_names)]),
        Avm2Op::NegateI => mk("negate_i", vec![]),
        Avm2Op::AddI => mk("add_i", vec![]),
        Avm2Op::SubtractI => mk("subtract_i", vec![]),
        Avm2Op::MultiplyI => mk("multiply_i", vec![]),
        Avm2Op::Debug {
            debug_type,
            name,
            reg,
            extra,
        } => mk(
            "debug",
            vec![
                RawOperand::U32(u32::from(*debug_type)),
                RawOperand::Pool(RawPoolRef::PoolIndex(*name)),
                RawOperand::U32(u32::from(*reg)),
                RawOperand::U32(*extra),
            ],
        ),
        Avm2Op::DebugLine(l) => mk("debugline", vec![RawOperand::U32(*l)]),
        Avm2Op::DebugFile(s) => mk("debugfile", vec![RawOperand::Pool(RawPoolRef::PoolIndex(*s))]),
        Avm2Op::BkptLine(l) => mk("bkptline", vec![RawOperand::U32(*l)]),
        Avm2Op::Timestamp => mk("timestamp", vec![]),
        _ => mk("nop", vec![]),
    }
}

fn stmts_reference_ident(stmts: &[Stmt], target: &AbcString) -> bool {
    let mut stmt_stack: Vec<&Stmt> = stmts.iter().collect();
    let mut expr_stack: Vec<&Expr> = Vec::new();
    while let Some(st) = stmt_stack.pop() {
        match st {
            Stmt::Empty | Stmt::Break(_) | Stmt::Continue(_) | Stmt::UseNamespace(_) => {}
            Stmt::Block(ss) => stmt_stack.extend(ss.iter()),
            Stmt::Labeled { stmt, .. } => stmt_stack.push(stmt),
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if &d.name.raw == target {
                        return true;
                    }
                    if let Some(ref e) = d.init {
                        expr_stack.push(e);
                    }
                }
            }
            Stmt::Expr(e) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => expr_stack.push(e),
            Stmt::Return(Some(e)) => expr_stack.push(e),
            Stmt::Return(None) => {}
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                expr_stack.push(cond);
                stmt_stack.extend(then_branch.iter());
                if let Some(eb) = else_branch {
                    stmt_stack.extend(eb.iter());
                }
            }
            Stmt::While { cond, body, .. } | Stmt::DoWhile { cond, body, .. } => {
                expr_stack.push(cond);
                stmt_stack.extend(body.iter());
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
                ..
            } => {
                if let Some(i) = init {
                    stmt_stack.push(i);
                }
                if let Some(c) = cond {
                    expr_stack.push(c);
                }
                if let Some(u) = update {
                    expr_stack.push(u);
                }
                stmt_stack.extend(body.iter());
            }
            Stmt::ForIn {
                binding,
                object,
                body,
                ..
            } => {
                match binding {
                    ForInBinding::Var { name, .. } => {
                        if &name.raw == target {
                            return true;
                        }
                    }
                    ForInBinding::Target(te) => expr_stack.push(te),
                }
                expr_stack.push(object);
                stmt_stack.extend(body.iter());
            }
            Stmt::Switch { expr, cases, .. } => {
                expr_stack.push(expr);
                for c in cases {
                    for lbl in &c.labels {
                        if let Some(le) = lbl {
                            expr_stack.push(le);
                        }
                    }
                    stmt_stack.extend(c.stmts.iter());
                }
            }
            Stmt::Try {
                try_body,
                catches,
                finally_body,
            } => {
                stmt_stack.extend(try_body.iter());
                for c in catches {
                    if &c.name.raw == target {
                        return true;
                    }
                    stmt_stack.extend(c.body.iter());
                }
                if let Some(fb) = finally_body {
                    stmt_stack.extend(fb.iter());
                }
            }
            Stmt::With { object, body } => {
                expr_stack.push(object);
                stmt_stack.extend(body.iter());
            }
            Stmt::RawBytecode(rb) => {
                if rb
                    .inputs
                    .iter()
                    .chain(rb.outputs.iter())
                    .any(|b| &b.name.raw == target)
                {
                    return true;
                }
            }
        }
        while let Some(e) = expr_stack.pop() {
            match e {
                Expr::Local(id) if &id.raw == target => return true,
                Expr::Lexical(PropName::Ident { name, .. }) if &name.raw == target => return true,
                Expr::ArrayLit(es)
                | Expr::SuperCall(es)
                | Expr::Comma(es)
                | Expr::VectorLit { elems: es, .. } => expr_stack.extend(es.iter()),
                Expr::ObjectLit(pairs) => {
                    for (_, v) in pairs {
                        expr_stack.push(v);
                    }
                }
                Expr::Function(c) => {
                    stmt_stack.extend(c.body.iter());
                }
                Expr::Member { object, prop } | Expr::Descendants { object, prop } => {
                    expr_stack.push(object);
                    if let PropName::Computed { expr: ke, .. } = prop {
                        expr_stack.push(ke);
                    }
                }
                Expr::Lexical(PropName::Computed { expr: ke, .. })
                | Expr::SuperMember(PropName::Computed { expr: ke, .. }) => {
                    expr_stack.push(ke);
                }
                Expr::SuperMethodCall { prop, args } => {
                    if let PropName::Computed { expr: ke, .. } = prop {
                        expr_stack.push(ke);
                    }
                    expr_stack.extend(args.iter());
                }
                Expr::ApplyType { base, params } => {
                    expr_stack.push(base);
                    for p in params {
                        if let TypeRef::Named { parts, .. } = p {
                            if parts.iter().any(|id| &id.raw == target) {
                                return true;
                            }
                        }
                    }
                }
                Expr::Call { callee, args } | Expr::New { callee, args } => {
                    expr_stack.push(callee);
                    expr_stack.extend(args.iter());
                }
                Expr::Intrinsic { args, .. } => expr_stack.extend(args.iter()),
                Expr::Unary { expr: inner, .. }
                | Expr::Delete(inner)
                | Expr::IsType { expr: inner, .. }
                | Expr::AsType { expr: inner, .. }
                | Expr::Coerce { expr: inner, .. } => expr_stack.push(inner),
                Expr::Binary { lhs, rhs, .. }
                | Expr::IsLate { lhs, rhs }
                | Expr::AsLate { lhs, rhs }
                | Expr::Assign {
                    target: lhs,
                    value: rhs,
                    ..
                } => {
                    expr_stack.push(lhs);
                    expr_stack.push(rhs);
                }
                Expr::Ternary {
                    cond,
                    then_expr,
                    else_expr,
                } => {
                    expr_stack.push(cond);
                    expr_stack.push(then_expr);
                    expr_stack.push(else_expr);
                }
                _ => {}
            }
        }
    }
    false
}

/// Checks that every abrupt exit (`return`, or `break`/`continue` leaving the enclosing `try`)
/// inside `stmts` is immediately preceded by an inlined copy of `fin_stmts`, and strips that
/// duplicate copy in-place so lifting into `finally { ... }` never double-executes `fin_stmts`.
fn strip_inlined_finally_before_abrupt(
    stmts: &mut Vec<Stmt>,
    fin_stmts: &[Stmt],
    loop_depth: usize,
    switch_depth: usize,
) -> bool {
    let mut i = 0usize;
    while i < stmts.len() {
        let needs_strip = match &stmts[i] {
            Stmt::Return(_) => true,
            Stmt::Break(None) => loop_depth == 0 && switch_depth == 0,
            Stmt::Continue(None) => loop_depth == 0,
            Stmt::Break(Some(_)) | Stmt::Continue(Some(_)) => {
                // Labeled break/continue crossing `finally`: only strip if immediately preceded by `fin_stmts`
                i >= fin_stmts.len() && &stmts[i - fin_stmts.len()..i] == fin_stmts
            }
            _ => false,
        };
        if needs_strip {
            if i < fin_stmts.len() || &stmts[i - fin_stmts.len()..i] != fin_stmts {
                return false;
            }
            let start = i - fin_stmts.len();
            stmts.drain(start..i);
            i = start + 1;
            continue;
        }
        let ok = match &mut stmts[i] {
            Stmt::Block(ss) | Stmt::With { body: ss, .. } => {
                strip_inlined_finally_before_abrupt(ss, fin_stmts, loop_depth, switch_depth)
            }
            Stmt::Labeled { stmt, .. } => match stmt.as_mut() {
                Stmt::Block(ss) => {
                    strip_inlined_finally_before_abrupt(ss, fin_stmts, loop_depth, switch_depth)
                }
                other => {
                    let mut tmp = vec![std::mem::replace(other, Stmt::Empty)];
                    let res = strip_inlined_finally_before_abrupt(
                        &mut tmp,
                        fin_stmts,
                        loop_depth,
                        switch_depth,
                    );
                    *other = if tmp.len() == 1 {
                        tmp.pop().unwrap()
                    } else {
                        Stmt::Block(tmp)
                    };
                    res
                }
            },
            Stmt::If {
                then_branch,
                else_branch,
                ..
            } => {
                strip_inlined_finally_before_abrupt(then_branch, fin_stmts, loop_depth, switch_depth)
                    && else_branch.as_mut().map_or(true, |eb| {
                        strip_inlined_finally_before_abrupt(eb, fin_stmts, loop_depth, switch_depth)
                    })
            }
            Stmt::While { body, .. }
            | Stmt::DoWhile { body, .. }
            | Stmt::For { body, .. }
            | Stmt::ForIn { body, .. } => {
                strip_inlined_finally_before_abrupt(body, fin_stmts, loop_depth + 1, switch_depth)
            }
            Stmt::Switch { cases, .. } => cases.iter_mut().all(|c| {
                strip_inlined_finally_before_abrupt(&mut c.stmts, fin_stmts, loop_depth, switch_depth + 1)
            }),
            Stmt::Try {
                try_body,
                catches,
                finally_body,
            } => {
                strip_inlined_finally_before_abrupt(try_body, fin_stmts, loop_depth, switch_depth)
                    && catches.iter_mut().all(|c| {
                        strip_inlined_finally_before_abrupt(&mut c.body, fin_stmts, loop_depth, switch_depth)
                    })
                    && finally_body.as_mut().map_or(true, |fb| {
                        strip_inlined_finally_before_abrupt(fb, fin_stmts, loop_depth, switch_depth)
                    })
            }
            _ => true,
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}
