//! Structured CFG region lifter for `Afdec-AS2`.
//!
//! Converts an [`Avm1Cfg`] (including cross-tag `Tag 253` clusters and DoSWF-flattened scripts)
//! into clean nested `if`/`else`, `while`, `for..in`, `switch`, short-circuit `&&`/`||`,
//! ternary `?:`, `break`/`continue`, sequential blocks, functions, `try`/`with`/`tellTarget`,
//! and unified region-consistent `raw_actions` blocks for truly irreducible control flow.

use crate::action::{Action, PushValue};
use crate::ast::{AssignOp, BinaryOp, Expr, ForInBinding, Ident, Stmt, SwitchCase, UnaryOp};
use crate::cfg::{Avm1BasicBlock, Avm1BlockId, Avm1Cfg, Avm1Terminator};
use crate::lift::expr_lift::{
    emit_raw_actions_region, flush_discarded_stack, lift_instruction_seq_ex, negate_expr,
    RegisterScope,
};
use crate::string::Avm1String;
use afdec_core::SourceSpan;
use rustc_hash::FxHashSet;
use std::collections::{BTreeSet, VecDeque};

const MAX_LIFT_DEPTH: usize = 24;
const MAX_REGION_STEPS: usize = 4_096;

/// Lifts a top-level script entry from `cfg` starting at `entry_offset`.
pub fn lift_cfg_entry(cfg: &Avm1Cfg, entry_offset: u32) -> Vec<Stmt> {
    // If DoSWF control-flow flattening with Tag 253 payload was detected, strip the synthetic
    // dispatcher shell and lift the real game blocks directly using the active constant pool!
    if let Some(df) = cfg.deflattened_entries.get(&entry_offset) {
        let mut cpool = df.initial_cpool.clone();
        let reg_scope = RegisterScope::default();
        let mut all_stmts = Vec::new();
        let mut visited_blocks = FxHashSet::default();

        for &real_entry in &df.real_entry_offsets {
            let mut ctx = LiftCtx {
                cfg,
                stop_offset: None,
                allowed_offsets: Some(&df.real_instr_offsets),
                visited: &mut visited_blocks,
                depth: 0,
                steps: 0,
                loop_scopes: Vec::new(),
                in_nested_branch: false,
                hit_raw_fallback: false,
            };
            let mut live_stack = Vec::new();
            let mut suppress = 0usize;
            ctx.lift_from_offset_with_stack(
                real_entry,
                None,
                &mut cpool,
                &reg_scope,
                &mut all_stmts,
                &mut live_stack,
                &mut suppress,
            );
            flush_discarded_stack(&mut live_stack, &mut all_stmts);
        }
        if !all_stmts.is_empty() {
            return all_stmts;
        }
    }

    let mut cpool = Vec::new();
    let reg_scope = RegisterScope::default();
    lift_region_with_context(cfg, entry_offset, None, &mut cpool, &reg_scope, 0)
}

/// Lifts a bounded region `[start_offset .. stop_offset)` (such as a function, `with`, or `try` body).
pub fn lift_region_with_context(
    cfg: &Avm1Cfg,
    start_offset: u32,
    stop_offset: Option<u32>,
    cpool: &mut Vec<Avm1String>,
    reg_scope: &RegisterScope,
    depth: usize,
) -> Vec<Stmt> {
    if depth >= MAX_LIFT_DEPTH {
        let fallback_offs: Vec<u32> = match stop_offset {
            Some(end) => cfg
                .instructions
                .range(start_offset..end)
                .map(|(&k, _)| k)
                .collect(),
            None => Vec::new(),
        };
        if fallback_offs.is_empty() {
            return Vec::new();
        }
        return vec![Stmt::RawActions(emit_raw_actions_region(
            cfg,
            &fallback_offs,
            stop_offset,
            cpool,
        ))];
    }

    let mut visited = FxHashSet::default();
    let mut out = Vec::new();
    let mut ctx = LiftCtx {
        cfg,
        stop_offset,
        allowed_offsets: None,
        visited: &mut visited,
        depth,
        steps: 0,
        loop_scopes: Vec::new(),
        in_nested_branch: false,
        hit_raw_fallback: false,
    };
    let mut live_stack = Vec::new();
    let mut suppress = 0usize;
    ctx.lift_from_offset_with_stack(
        start_offset,
        stop_offset,
        cpool,
        reg_scope,
        &mut out,
        &mut live_stack,
        &mut suppress,
    );
    flush_discarded_stack(&mut live_stack, &mut out);
    out
}

#[derive(Debug, Clone)]
struct LoopScope {
    /// Loop header offset (`None` for `switch` scopes).
    header: Option<u32>,
    /// Target offsets where `continue` transfers control (`[latch_off, header_off]` for `for`
    /// loops, `[header_off]` for `while` / `for..in`, empty for `switch`).
    continue_targets: Vec<u32>,
    /// Exit/drain target offsets for `break`.
    break_targets: Vec<u32>,
}

#[derive(Debug)]
enum DetectedLoopLatch {
    EmptyTrampoline {
        latch_off: u32,
        latch_bid: Avm1BlockId,
        end_offset: u32,
    },
    ForUpdate {
        latch_off: u32,
        latch_bid: Avm1BlockId,
        end_offset: u32,
        update_expr: Expr,
    },
}

struct LiftCtx<'a> {
    cfg: &'a Avm1Cfg,
    stop_offset: Option<u32>,
    allowed_offsets: Option<&'a BTreeSet<u32>>,
    visited: &'a mut FxHashSet<Avm1BlockId>,
    depth: usize,
    steps: usize,
    loop_scopes: Vec<LoopScope>,
    in_nested_branch: bool,
    hit_raw_fallback: bool,
}

impl<'a> LiftCtx<'a> {
    fn in_bounds(&self, offset: u32, local_stop: Option<u32>) -> bool {
        if let Some(s) = local_stop {
            if offset == s {
                return false;
            }
        }
        if let Some(s) = self.stop_offset {
            if offset >= s {
                return false;
            }
        }
        if let Some(allowed) = self.allowed_offsets {
            if !allowed.contains(&offset) {
                return false;
            }
        }
        true
    }

    fn lift_from_offset(
        &mut self,
        start_offset: u32,
        local_stop: Option<u32>,
        cpool: &mut Vec<Avm1String>,
        reg_scope: &RegisterScope,
        out: &mut Vec<Stmt>,
    ) -> Option<u32> {
        let mut live_stack = Vec::new();
        let mut suppress = 0usize;
        let res = self.lift_from_offset_with_stack(
            start_offset,
            local_stop,
            cpool,
            reg_scope,
            out,
            &mut live_stack,
            &mut suppress,
        );
        flush_discarded_stack(&mut live_stack, out);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn lift_from_offset_with_stack(
        &mut self,
        start_offset: u32,
        local_stop: Option<u32>,
        cpool: &mut Vec<Avm1String>,
        reg_scope: &RegisterScope,
        out: &mut Vec<Stmt>,
        live_stack: &mut Vec<Expr>,
        suppress_leading_pops: &mut usize,
    ) -> Option<u32> {
        if self.depth >= MAX_LIFT_DEPTH {
            self.emit_region_fallback(start_offset, local_stop, cpool, out);
            return local_stop;
        }
        let mut cur_off = start_offset;

        while self.steps < MAX_REGION_STEPS {
            self.steps += 1;
            if local_stop == Some(cur_off) {
                return Some(cur_off);
            }
            if !self.in_bounds(cur_off, local_stop) {
                return Some(cur_off);
            }
            let Some(&bid) = self.cfg.offset_to_block.get(&cur_off) else {
                return None;
            };
            if !self.visited.insert(bid) {
                return Some(cur_off);
            }
            let Some(block) = self.cfg.block(bid) else {
                return None;
            };

            let outcome = lift_instruction_seq_ex(
                self.cfg,
                &block.instr_offsets,
                live_stack,
                cpool,
                reg_scope,
                self.depth,
                suppress_leading_pops,
            );
            if outcome.had_raw_fallback {
                self.hit_raw_fallback = true;
            }
            out.extend(outcome.stmts);

            if let Some(next_off) = outcome.jump_override {
                cur_off = next_off;
                continue;
            }

            // 1. Handle `for..in` (`Action::Enumerate` / `Action::Enumerate2`).
            if let Some(enum_obj) = outcome.enumerate_target {
                let header_opt = match block.terminator {
                    Avm1Terminator::Fallthrough(n) | Avm1Terminator::Jump(n) => Some(n),
                    _ => None,
                };
                if let Some(header_off) = header_opt {
                    if let Some((after_off, next_suppress)) = self.try_lift_for_in(
                        header_off,
                        enum_obj,
                        local_stop,
                        cpool,
                        reg_scope,
                        out,
                    ) {
                        *suppress_leading_pops = next_suppress;
                        cur_off = after_off;
                        continue;
                    }
                }
                // Fallback: emit contiguous region as unified raw_actions rather than losing loop.
                self.emit_region_fallback(cur_off, local_stop, cpool, out);
                return local_stop;
            }

            match &block.terminator {
                Avm1Terminator::End | Avm1Terminator::Return | Avm1Terminator::Throw => return None,
                Avm1Terminator::InvalidTarget(_) => return None,
                Avm1Terminator::Fallthrough(next) => {
                    if self.handle_loop_jump_edge(*next, false, local_stop, out) {
                        return Some(*next);
                    }
                    cur_off = *next;
                }
                Avm1Terminator::Jump(next) => {
                    if self.handle_loop_jump_edge(*next, true, local_stop, out) {
                        return Some(*next);
                    }
                    if reg_scope.fn_end_offset == Some(*next)
                        && local_stop.is_some_and(|ls| ls != *next)
                    {
                        flush_discarded_stack(live_stack, out);
                        for &r in reg_scope.saved_regs.iter().rev() {
                            out.push(Stmt::Expr(Expr::Assign {
                                op: AssignOp::Assign,
                                lhs: Box::new(reg_scope.resolve_reg_expr(r)),
                                rhs: Box::new(Expr::Ident(Ident::synthetic(format!(
                                    "__afdec_sr{r}"
                                )))),
                            }));
                        }
                        out.push(Stmt::Return(None));
                        return Some(*next);
                    }
                    cur_off = *next;
                }
                Avm1Terminator::Branch { taken, fallthrough } => {
                    let Some(raw_cond) = outcome.branch_cond else {
                        // Never fabricate `if (!true)` or `while (!true)`! Emit one unified
                        // region `raw_actions` block preserving true branch targets.
                        let fb_start = outcome.fallback_start_offset.unwrap_or(cur_off);
                        self.emit_region_fallback(fb_start, local_stop, cpool, out);
                        return local_stop;
                    };

                    // 2. Try folding short-circuit `&&` / `||` across branch while keeping `live_stack`.
                    if !live_stack.is_empty() {
                        if let Some(next_off) = self.try_fold_short_circuit(
                            &raw_cond,
                            *fallthrough,
                            *taken,
                            local_stop,
                            cpool,
                            reg_scope,
                            live_stack,
                        ) {
                            cur_off = next_off;
                            continue;
                        }
                    }

                    if reg_scope.fn_end_offset == Some(*taken)
                        && local_stop.is_some_and(|ls| ls != *taken)
                    {
                        flush_discarded_stack(live_stack, out);
                        let mut ret_stmts = Vec::with_capacity(reg_scope.saved_regs.len() + 1);
                        for &r in reg_scope.saved_regs.iter().rev() {
                            ret_stmts.push(Stmt::Expr(Expr::Assign {
                                op: AssignOp::Assign,
                                lhs: Box::new(reg_scope.resolve_reg_expr(r)),
                                rhs: Box::new(Expr::Ident(Ident::synthetic(format!(
                                    "__afdec_sr{r}"
                                )))),
                            }));
                        }
                        ret_stmts.push(Stmt::Return(None));
                        out.push(Stmt::If {
                            cond: raw_cond,
                            then_branch: Box::new(Stmt::Block(ret_stmts)),
                            else_branch: None,
                        });
                        cur_off = *fallthrough;
                        continue;
                    }

                    // 3. Try lifting `switch (discrim)` dispatch chain (both `PushDuplicate` and `r:0` styles).
                    if let Some(after_switch) = self.try_lift_switch(
                        &raw_cond,
                        *fallthrough,
                        *taken,
                        local_stop,
                        cpool,
                        reg_scope,
                        live_stack,
                        out,
                    ) {
                        cur_off = after_switch;
                        continue;
                    }

                    if self.depth + 1 >= MAX_LIFT_DEPTH {
                        live_stack.clear();
                        let fb_start = outcome.fallback_start_offset.unwrap_or(cur_off);
                        self.emit_region_fallback(fb_start, local_stop, cpool, out);
                        return local_stop;
                    }

                    // 4. Detect `for` / `while` loop: back-edge from fallthrough path returning to `cur_off`.
                    if self.has_back_edge_to(*fallthrough, cur_off, *taken) {
                        flush_discarded_stack(live_stack, out);
                        let mut body_stmts = Vec::new();
                        let loop_cond = negate_expr(raw_cond);
                        let latch = self.detect_loop_latch(
                            cur_off,
                            *fallthrough,
                            *taken,
                            cpool,
                            reg_scope,
                        );
                        let (continue_targets, body_stop, for_update) = match latch {
                            Some(DetectedLoopLatch::ForUpdate {
                                latch_off,
                                latch_bid,
                                end_offset,
                                update_expr,
                            }) => {
                                self.visited.insert(latch_bid);
                                let stop = if end_offset == *taken {
                                    Some(latch_off)
                                } else {
                                    Some(*taken)
                                };
                                (vec![latch_off, cur_off], stop, Some(update_expr))
                            }
                            Some(DetectedLoopLatch::EmptyTrampoline {
                                latch_off,
                                latch_bid,
                                end_offset,
                            }) => {
                                self.visited.insert(latch_bid);
                                let stop = if end_offset == *taken {
                                    Some(latch_off)
                                } else {
                                    Some(*taken)
                                };
                                (vec![latch_off, cur_off], stop, None)
                            }
                            None => (vec![cur_off], Some(*taken), None),
                        };
                        self.loop_scopes.push(LoopScope {
                            header: Some(cur_off),
                            continue_targets,
                            break_targets: vec![*taken],
                        });
                        let prev_nested = self.in_nested_branch;
                        self.in_nested_branch = false;
                        self.depth += 1;
                        self.lift_from_offset(
                            *fallthrough,
                            body_stop,
                            cpool,
                            reg_scope,
                            &mut body_stmts,
                        );
                        self.depth -= 1;
                        self.in_nested_branch = prev_nested;
                        self.loop_scopes.pop();
                        if let Some(update_expr) = for_update {
                            out.push(Stmt::For {
                                init: None,
                                cond: Some(loop_cond),
                                update: Some(update_expr),
                                body: Box::new(Stmt::Block(body_stmts)),
                            });
                        } else {
                            out.push(Stmt::While {
                                cond: loop_cond,
                                body: Box::new(Stmt::Block(body_stmts)),
                            });
                        }
                        cur_off = *taken;
                        continue;
                    }

                    // 5. Try folding value-context ternary `cond ? then_expr : else_expr`.
                    let allow_stop_merge = reg_scope.has_split_epilogue
                        && (local_stop.is_none() || local_stop == self.stop_offset);
                    let merge =
                        self.find_branch_merge(*fallthrough, *taken, local_stop, allow_stop_merge);
                    if let Some(m) = merge {
                        if *taken != m
                            && self.in_bounds(*taken, local_stop)
                            && self.in_bounds(m, local_stop)
                            && self.try_fold_ternary(
                                &raw_cond,
                                *fallthrough,
                                *taken,
                                m,
                                cpool,
                                reg_scope,
                                live_stack,
                            )
                        {
                            cur_off = m;
                            continue;
                        }
                    }

                    // 5b. Direct conditional `break` / `continue` jump out of the current block or nested branch.
                    if self.is_innermost_loop_break_target(*taken)
                        || (self.is_innermost_switch_break_target(*taken)
                            && local_stop.is_some_and(|ls| ls != *taken))
                    {
                        flush_discarded_stack(live_stack, out);
                        out.push(Stmt::If {
                            cond: raw_cond,
                            then_branch: Box::new(Stmt::Block(vec![Stmt::Break])),
                            else_branch: None,
                        });
                        cur_off = *fallthrough;
                        continue;
                    }
                    if self.is_innermost_continue_target(*taken)
                        && local_stop.is_some_and(|ls| ls != *taken)
                    {
                        flush_discarded_stack(live_stack, out);
                        out.push(Stmt::If {
                            cond: raw_cond,
                            then_branch: Box::new(Stmt::Block(vec![Stmt::Continue])),
                            else_branch: None,
                        });
                        cur_off = *fallthrough;
                        continue;
                    }

                    // 6. Standard structured `if (cond) { then } else { else }`.
                    flush_discarded_stack(live_stack, out);
                    let cond = negate_expr(raw_cond.clone());

                    let mut then_stmts = Vec::new();
                    let prev_nested = self.in_nested_branch;
                    self.in_nested_branch = true;
                    self.depth += 1;
                    self.lift_from_offset(
                        *fallthrough,
                        merge.or(Some(*taken)),
                        cpool,
                        reg_scope,
                        &mut then_stmts,
                    );
                    self.depth -= 1;

                    let else_branch = if let Some(m) = merge {
                        if *taken != m && self.in_bounds(*taken, local_stop) {
                            let mut else_stmts = Vec::new();
                            self.depth += 1;
                            self.lift_from_offset(
                                *taken,
                                Some(m),
                                cpool,
                                reg_scope,
                                &mut else_stmts,
                            );
                            self.depth -= 1;
                            if else_stmts.is_empty() {
                                None
                            } else if else_stmts.len() == 1
                                && matches!(else_stmts[0], Stmt::If { .. })
                            {
                                Some(Box::new(else_stmts.pop().unwrap()))
                            } else {
                                Some(Box::new(Stmt::Block(else_stmts)))
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    self.in_nested_branch = prev_nested;

                    if then_stmts.is_empty() {
                        if let Some(else_blk) = else_branch {
                            out.push(Stmt::If {
                                cond: raw_cond,
                                then_branch: else_blk,
                                else_branch: None,
                            });
                        } else {
                            out.push(Stmt::If {
                                cond,
                                then_branch: Box::new(Stmt::Block(then_stmts)),
                                else_branch: None,
                            });
                        }
                    } else {
                        out.push(Stmt::If {
                            cond,
                            then_branch: Box::new(Stmt::Block(then_stmts)),
                            else_branch,
                        });
                    }

                    if let Some(m) = merge {
                        if self.handle_loop_jump_edge(m, false, local_stop, out) {
                            return Some(m);
                        }
                        cur_off = m;
                    } else {
                        if self.handle_loop_jump_edge(*taken, false, local_stop, out) {
                            return Some(*taken);
                        }
                        cur_off = *taken;
                    }
                }
            }
        }
        if local_stop != Some(cur_off)
            && self.in_bounds(cur_off, local_stop)
            && self
                .cfg
                .offset_to_block
                .get(&cur_off)
                .is_some_and(|bid| !self.visited.contains(bid))
        {
            live_stack.clear();
            self.emit_region_fallback(cur_off, local_stop, cpool, out);
            return local_stop;
        }
        None
    }

    /// Checks whether transitioning to `target` represents a `break` or `continue` edge for an
    /// active enclosing loop or `switch`. Returns `true` if handled (caller should stop lifting
    /// the current sub-path).
    fn handle_loop_jump_edge(
        &self,
        target: u32,
        is_explicit_jump: bool,
        local_stop: Option<u32>,
        out: &mut Vec<Stmt>,
    ) -> bool {
        if self.loop_scopes.is_empty() {
            return false;
        }
        // Check innermost break target (loop or switch).
        if let Some(inner) = self.loop_scopes.last() {
            if inner.break_targets.contains(&target) {
                if is_explicit_jump {
                    out.push(Stmt::Break);
                    return true;
                }
                if local_stop == Some(target) {
                    return true;
                }
            }
        }
        // Check innermost loop continue targets (`continue`).
        for scope in self.loop_scopes.iter().rev() {
            if scope.continue_targets.contains(&target) {
                if is_explicit_jump && self.in_nested_branch {
                    out.push(Stmt::Continue);
                }
                return true;
            }
            if scope.header.is_some() {
                break;
            }
        }
        false
    }

    fn is_enclosing_loop_boundary(&self, off: u32) -> bool {
        self.loop_scopes.iter().any(|s| {
            s.header == Some(off)
                || s.continue_targets.contains(&off)
                || s.break_targets.contains(&off)
        })
    }

    fn is_innermost_loop_break_target(&self, off: u32) -> bool {
        self.loop_scopes
            .last()
            .is_some_and(|inner| inner.header.is_some() && inner.break_targets.contains(&off))
    }

    fn is_innermost_switch_break_target(&self, off: u32) -> bool {
        self.loop_scopes
            .last()
            .is_some_and(|inner| inner.header.is_none() && inner.break_targets.contains(&off))
    }

    fn is_innermost_continue_target(&self, off: u32) -> bool {
        for scope in self.loop_scopes.iter().rev() {
            if scope.continue_targets.contains(&off) {
                return true;
            }
            if scope.header.is_some() {
                break;
            }
        }
        false
    }

    /// Emits a unified, self-consistent `raw_actions` block covering all reachable instructions
    /// from `start_off` within `[start_off .. region_end)`, marking all covered blocks visited.
    fn emit_region_fallback(
        &mut self,
        start_off: u32,
        local_stop: Option<u32>,
        cpool: &mut Vec<Avm1String>,
        out: &mut Vec<Stmt>,
    ) {
        let region_end = local_stop.or(self.stop_offset);
        let mut offs_set: BTreeSet<u32> = BTreeSet::new();
        let mut q = VecDeque::new();
        let mut seen_blocks = FxHashSet::default();
        if let Some(&start_bid) = self.cfg.offset_to_block.get(&start_off) {
            q.push_back(start_bid);
        } else if let Some((&first_pc, _)) = self.cfg.instructions.range(start_off..).next() {
            if let Some(&bid) = self.cfg.offset_to_block.get(&first_pc) {
                q.push_back(bid);
            }
        }

        while let Some(bid) = q.pop_front() {
            if !seen_blocks.insert(bid) {
                continue;
            }
            let Some(b) = self.cfg.block(bid) else {
                continue;
            };
            if let Some(end) = region_end {
                if b.start_offset >= end {
                    continue;
                }
            }
            if let Some(allowed) = self.allowed_offsets {
                if !allowed.contains(&b.start_offset) {
                    continue;
                }
            }
            self.visited.insert(bid);
            for &pc in &b.instr_offsets {
                if pc >= start_off && region_end.map_or(true, |e| pc < e) {
                    offs_set.insert(pc);
                }
            }
            match b.terminator {
                Avm1Terminator::Fallthrough(n) | Avm1Terminator::Jump(n) => {
                    if self.in_bounds(n, region_end) {
                        if let Some(&nbid) = self.cfg.offset_to_block.get(&n) {
                            q.push_back(nbid);
                        }
                    }
                }
                Avm1Terminator::Branch { taken, fallthrough } => {
                    for n in [fallthrough, taken] {
                        if self.in_bounds(n, region_end) {
                            if let Some(&nbid) = self.cfg.offset_to_block.get(&n) {
                                q.push_back(nbid);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let offs: Vec<u32> = offs_set.into_iter().collect();
        if !offs.is_empty() {
            // If any branch inside this unified fallback region jumps outside `offs_set`
            // (e.g. to `region_end` or a trailing `Action::End` outside `allowed_offsets`),
            // ensure its exit label is cleanly closed at the end of the fallback region so
            // the emitted `raw_actions` block is always 100% self-contained and compilable.
            let raw = emit_raw_actions_region(self.cfg, &offs, region_end, cpool);
            for pc in &offs {
                if let Some(d) = self.cfg.instructions.get(pc) {
                    if let Action::ConstantPool(ref p) = d.action {
                        *cpool = p.clone();
                    }
                }
            }
            out.push(Stmt::RawActions(raw));
        }
        self.hit_raw_fallback = true;
    }

    /// Speculatively folds short-circuit `&&` (`PushDuplicate; Not; If(join); Pop; <rhs>`) and
    /// `||` (`PushDuplicate; If(join); Pop; <rhs>`) while keeping the expression on `live_stack`.
    #[allow(clippy::too_many_arguments)]
    fn try_fold_short_circuit(
        &mut self,
        raw_cond: &Expr,
        fallthrough: u32,
        taken: u32,
        local_stop: Option<u32>,
        cpool: &mut Vec<Avm1String>,
        reg_scope: &RegisterScope,
        live_stack: &mut Vec<Expr>,
    ) -> Option<u32> {
        if fallthrough == taken
            || (local_stop != Some(taken) && !self.in_bounds(taken, local_stop))
        {
            return None;
        }
        let lhs = live_stack.last()?;
        let logic_op = if raw_cond == lhs {
            BinaryOp::LogicalOr
        } else if *raw_cond == negate_expr(lhs.clone())
            || matches!(raw_cond, Expr::Unary { op: UnaryOp::Not, expr } if expr.as_ref() == lhs)
        {
            BinaryOp::LogicalAnd
        } else {
            return None;
        };

        // The fallthrough path MUST start with `Action::Pop` (discarding the duplicated `lhs`).
        let fall_first = self.cfg.instructions.get(&fallthrough)?;
        if !matches!(fall_first.action, Action::Pop) {
            return None;
        }

        let mut spec_visited = self.visited.clone();
        let mut spec_cpool = cpool.clone();
        let mut spec_stmts = Vec::new();
        let mut spec_stack = live_stack.clone();
        let mut suppress = 1usize;
        let mut spec_ctx = LiftCtx {
            cfg: self.cfg,
            stop_offset: self.stop_offset,
            allowed_offsets: self.allowed_offsets,
            visited: &mut spec_visited,
            depth: self.depth + 1,
            steps: self.steps,
            loop_scopes: self.loop_scopes.clone(),
            in_nested_branch: self.in_nested_branch,
            hit_raw_fallback: false,
        };
        let stopped = spec_ctx.lift_from_offset_with_stack(
            fallthrough,
            Some(taken),
            &mut spec_cpool,
            reg_scope,
            &mut spec_stmts,
            &mut spec_stack,
            &mut suppress,
        );
        let new_steps = spec_ctx.steps;
        let hit_fb = spec_ctx.hit_raw_fallback;
        drop(spec_ctx);
        if hit_fb
            || !spec_stmts.is_empty()
            || stopped != Some(taken)
            || suppress != 0
            || spec_stack.len() != live_stack.len()
        {
            return None;
        }

        let rhs = spec_stack.pop()?;
        let lhs_val = live_stack.pop()?;
        *self.visited = spec_visited;
        *cpool = spec_cpool;
        self.steps = new_steps;
        live_stack.push(Expr::Binary {
            op: logic_op,
            lhs: Box::new(lhs_val),
            rhs: Box::new(rhs),
        });
        Some(taken)
    }

    /// Speculatively folds a value-context ternary `cond ? then_expr : else_expr` where both
    /// branches emit zero side-effect statements and leave 1 expression on the stack at `merge`.
    #[allow(clippy::too_many_arguments)]
    fn try_fold_ternary(
        &mut self,
        raw_cond: &Expr,
        fallthrough: u32,
        taken: u32,
        merge: u32,
        cpool: &mut Vec<Avm1String>,
        reg_scope: &RegisterScope,
        live_stack: &mut Vec<Expr>,
    ) -> bool {
        let mut spec_visited = self.visited.clone();
        let mut spec_cpool = cpool.clone();

        let mut then_stmts = Vec::new();
        let mut then_stack = Vec::new();
        let mut then_sup = 0usize;
        let start_base = self.steps.max(MAX_REGION_STEPS.saturating_sub(24));
        let mut then_ctx = LiftCtx {
            cfg: self.cfg,
            stop_offset: self.stop_offset,
            allowed_offsets: self.allowed_offsets,
            visited: &mut spec_visited,
            depth: self.depth + 1,
            steps: start_base,
            loop_scopes: self.loop_scopes.clone(),
            in_nested_branch: self.in_nested_branch,
            hit_raw_fallback: false,
        };
        let then_stop = then_ctx.lift_from_offset_with_stack(
            fallthrough,
            Some(merge),
            &mut spec_cpool,
            reg_scope,
            &mut then_stmts,
            &mut then_stack,
            &mut then_sup,
        );
        let then_steps = then_ctx.steps;
        let then_fb = then_ctx.hit_raw_fallback;
        drop(then_ctx);
        if then_fb
            || !then_stmts.is_empty()
            || then_stop != Some(merge)
            || then_stack.len() != 1
        {
            return false;
        }

        let mut else_stmts = Vec::new();
        let mut else_stack = Vec::new();
        let mut else_sup = 0usize;
        let mut else_ctx = LiftCtx {
            cfg: self.cfg,
            stop_offset: self.stop_offset,
            allowed_offsets: self.allowed_offsets,
            visited: &mut spec_visited,
            depth: self.depth + 1,
            steps: then_steps,
            loop_scopes: self.loop_scopes.clone(),
            in_nested_branch: self.in_nested_branch,
            hit_raw_fallback: false,
        };
        let else_stop = else_ctx.lift_from_offset_with_stack(
            taken,
            Some(merge),
            &mut spec_cpool,
            reg_scope,
            &mut else_stmts,
            &mut else_stack,
            &mut else_sup,
        );
        let else_steps = else_ctx.steps;
        let else_fb = else_ctx.hit_raw_fallback;
        drop(else_ctx);
        if else_fb
            || !else_stmts.is_empty()
            || else_stop != Some(merge)
            || else_stack.len() != 1
        {
            return false;
        }

        let then_expr = then_stack.pop().unwrap();
        let else_expr = else_stack.pop().unwrap();
        *self.visited = spec_visited;
        *cpool = spec_cpool;
        self.steps = self.steps.saturating_add(else_steps.saturating_sub(start_base));
        live_stack.push(Expr::Conditional {
            cond: Box::new(negate_expr(raw_cond.clone())),
            then_expr: Box::new(then_expr),
            else_expr: Box::new(else_expr),
        });
        true
    }

    /// Recognizes `for..in` loops (`Action::Enumerate` / `Action::Enumerate2`) in both:
    /// - Pattern A (`Afdec` codegen): `PushDuplicate; Push null; Equals2; If(exit)`
    /// - Pattern B (Adobe Flash compiler): `StoreRegister(r_tmp); Push null; Equals2; If(exit)`
    fn try_lift_for_in(
        &mut self,
        header_off: u32,
        enum_obj: Expr,
        local_stop: Option<u32>,
        cpool: &mut Vec<Avm1String>,
        reg_scope: &RegisterScope,
        out: &mut Vec<Stmt>,
    ) -> Option<(u32, usize)> {
        let &header_bid = self.cfg.offset_to_block.get(&header_off)?;
        let header_blk = self.cfg.block(header_bid)?;
        let Avm1Terminator::Branch {
            taken: exit_off,
            fallthrough: body_off,
        } = header_blk.terminator
        else {
            return None;
        };

        let h_ops: Vec<&Action> = header_blk
            .instr_offsets
            .iter()
            .filter_map(|pc| self.cfg.instructions.get(pc).map(|d| &d.action))
            .collect();
        if h_ops.len() != 4 {
            return None;
        }
        let tmp_reg: Option<u8> = match (h_ops[0], h_ops[1], h_ops[2], h_ops[3]) {
            (
                Action::PushDuplicate,
                Action::Push(vals),
                Action::Equals2 | Action::Equals,
                Action::If(_),
            ) if vals.len() == 1 && matches!(vals[0], PushValue::Null) => None,
            (
                Action::StoreRegister(r),
                Action::Push(vals),
                Action::Equals2 | Action::Equals,
                Action::If(_),
            ) if vals.len() == 1 && matches!(vals[0], PushValue::Null) => Some(*r),
            _ => return None,
        };
        let is_push_dup = tmp_reg.is_none();

        let &body_bid = self.cfg.offset_to_block.get(&body_off)?;
        let body_blk = self.cfg.block(body_bid)?;
        let (binding, consumed_prefix) =
            parse_for_in_binding(self.cfg, &body_blk.instr_offsets, tmp_reg, cpool, reg_scope)?;

        // Determine exit cleanup (`Pop`, optional null-drain loop on `break`, and post-loop offset).
        let mut break_targets = vec![exit_off];
        let mut blocks_to_mark_done: Vec<Avm1BlockId> = Vec::new();
        let mut next_suppress = 0usize;
        let after_loop_off: u32;

        if is_push_dup {
            if let Some(&exit_bid) = self.cfg.offset_to_block.get(&exit_off) {
                let exit_blk = self.cfg.block(exit_bid)?;
                let exit_ops: Vec<&Action> = exit_blk
                    .instr_offsets
                    .iter()
                    .filter_map(|pc| self.cfg.instructions.get(pc).map(|d| &d.action))
                    .collect();
                if exit_ops.len() == 2
                    && matches!(exit_ops[0], Action::Pop)
                    && matches!(exit_ops[1], Action::Jump(_))
                {
                    if let Avm1Terminator::Jump(after_off) = exit_blk.terminator {
                        blocks_to_mark_done.push(exit_bid);
                        // Check for immediately following drain block (`Push null; Equals2; Not; If(drain)`).
                        let drain_off = exit_blk.end_offset;
                        if let Some(&drain_bid) = self.cfg.offset_to_block.get(&drain_off) {
                            if let Some(drain_blk) = self.cfg.block(drain_bid) {
                                if drain_blk.end_offset <= after_off {
                                    break_targets.push(drain_off);
                                    blocks_to_mark_done.push(drain_bid);
                                }
                            }
                        }
                        after_loop_off = after_off;
                    } else {
                        return None;
                    }
                } else if exit_ops.len() == 1 && matches!(exit_ops[0], Action::Pop) {
                    blocks_to_mark_done.push(exit_bid);
                    after_loop_off = match exit_blk.terminator {
                        Avm1Terminator::Fallthrough(n) | Avm1Terminator::Jump(n) => n,
                        _ => exit_blk.end_offset,
                    };
                } else if matches!(exit_ops.first(), Some(Action::Pop)) {
                    // `exit_off` starts with `Pop` followed by subsequent post-loop statements.
                    next_suppress = 1;
                    after_loop_off = exit_off;
                } else {
                    after_loop_off = exit_off;
                }
            } else {
                after_loop_off = exit_off;
            }
        } else {
            // Pattern B (`StoreRegister(r); Push null; Equals2; If(exit)`): `Equals2` already
            // popped `null`, so `exit_off` has no leading `Pop`.
            after_loop_off = exit_off;
        }

        self.visited.insert(header_bid);
        self.visited.insert(body_bid);
        for done_bid in blocks_to_mark_done {
            self.visited.insert(done_bid);
        }

        let mut body_stmts = Vec::new();
        self.loop_scopes.push(LoopScope {
            header: Some(header_off),
            continue_targets: vec![header_off],
            break_targets,
        });
        let prev_nested = self.in_nested_branch;
        self.in_nested_branch = false;
        self.depth += 1;

        // Lift the remainder of `body_blk` after the key-binding prefix, then follow its terminator.
        let mut body_stack = Vec::new();
        let mut body_sup = 0usize;
        let rem_offs = &body_blk.instr_offsets[consumed_prefix..];
        let body_first_out = if !rem_offs.is_empty() {
            lift_instruction_seq_ex(
                self.cfg,
                rem_offs,
                &mut body_stack,
                cpool,
                reg_scope,
                self.depth,
                &mut body_sup,
            )
        } else {
            crate::lift::expr_lift::BlockLiftOutcome {
                stmts: Vec::new(),
                branch_cond: None,
                jump_override: None,
                enumerate_target: None,
                had_raw_fallback: false,
                fallback_start_offset: None,
            }
        };
        body_stmts.extend(body_first_out.stmts);

        let body_stop = Some(exit_off);
        if let Some(j_ov) = body_first_out.jump_override {
            self.lift_from_offset_with_stack(
                j_ov,
                body_stop,
                cpool,
                reg_scope,
                &mut body_stmts,
                &mut body_stack,
                &mut body_sup,
            );
        } else {
            match body_blk.terminator {
                Avm1Terminator::End | Avm1Terminator::Return | Avm1Terminator::Throw | Avm1Terminator::InvalidTarget(_) => {}
                Avm1Terminator::Fallthrough(next) => {
                    if !self.handle_loop_jump_edge(next, false, body_stop, &mut body_stmts) {
                        self.lift_from_offset_with_stack(
                            next,
                            body_stop,
                            cpool,
                            reg_scope,
                            &mut body_stmts,
                            &mut body_stack,
                            &mut body_sup,
                        );
                    }
                }
                Avm1Terminator::Jump(next) => {
                    if !self.handle_loop_jump_edge(next, true, body_stop, &mut body_stmts) {
                        self.lift_from_offset_with_stack(
                            next,
                            body_stop,
                            cpool,
                            reg_scope,
                            &mut body_stmts,
                            &mut body_stack,
                            &mut body_sup,
                        );
                    }
                }
                Avm1Terminator::Branch { taken, fallthrough } => {
                    if let Some(raw_cond) = body_first_out.branch_cond {
                        // First check short-circuit inside first block of loop body!
                        if !body_stack.is_empty() {
                            if let Some(sc_next) = self.try_fold_short_circuit(
                                &raw_cond,
                                fallthrough,
                                taken,
                                body_stop,
                                cpool,
                                reg_scope,
                                &mut body_stack,
                            ) {
                                self.lift_from_offset_with_stack(
                                    sc_next,
                                    body_stop,
                                    cpool,
                                    reg_scope,
                                    &mut body_stmts,
                                    &mut body_stack,
                                    &mut body_sup,
                                );
                            } else {
                                self.lift_branch_continuation(
                                    raw_cond,
                                    fallthrough,
                                    taken,
                                    body_stop,
                                    cpool,
                                    reg_scope,
                                    &mut body_stmts,
                                    &mut body_stack,
                                );
                            }
                        } else {
                            self.lift_branch_continuation(
                                raw_cond,
                                fallthrough,
                                taken,
                                body_stop,
                                cpool,
                                reg_scope,
                                &mut body_stmts,
                                &mut body_stack,
                            );
                        }
                    } else if let Some(fb) = body_first_out.fallback_start_offset {
                        self.emit_region_fallback(fb, body_stop, cpool, &mut body_stmts);
                    }
                }
            }
        }

        self.depth -= 1;
        self.in_nested_branch = prev_nested;
        self.loop_scopes.pop();
        flush_discarded_stack(&mut body_stack, &mut body_stmts);

        let _ = local_stop;
        out.push(Stmt::ForIn {
            binding,
            object: enum_obj,
            body: Box::new(Stmt::Block(body_stmts)),
        });
        Some((after_loop_off, next_suppress))
    }

    #[allow(clippy::too_many_arguments)]
    fn lift_branch_continuation(
        &mut self,
        raw_cond: Expr,
        fallthrough: u32,
        taken: u32,
        local_stop: Option<u32>,
        cpool: &mut Vec<Avm1String>,
        reg_scope: &RegisterScope,
        out: &mut Vec<Stmt>,
        live_stack: &mut Vec<Expr>,
    ) {
        let allow_stop_merge = reg_scope.has_split_epilogue
            && (local_stop.is_none() || local_stop == self.stop_offset);
        let merge = self.find_branch_merge(fallthrough, taken, local_stop, allow_stop_merge);
        let cond = negate_expr(raw_cond.clone());
        flush_discarded_stack(live_stack, out);

        let mut then_stmts = Vec::new();
        let prev_nested = self.in_nested_branch;
        self.in_nested_branch = true;
        self.depth += 1;
        self.lift_from_offset(
            fallthrough,
            merge.or(Some(taken)),
            cpool,
            reg_scope,
            &mut then_stmts,
        );
        self.depth -= 1;

        let else_branch = if let Some(m) = merge {
            if taken != m && self.in_bounds(taken, local_stop) {
                let mut else_stmts = Vec::new();
                self.depth += 1;
                self.lift_from_offset(taken, Some(m), cpool, reg_scope, &mut else_stmts);
                self.depth -= 1;
                if else_stmts.is_empty() {
                    None
                } else {
                    Some(Box::new(Stmt::Block(else_stmts)))
                }
            } else {
                None
            }
        } else {
            None
        };
        self.in_nested_branch = prev_nested;

        if then_stmts.is_empty() {
            if let Some(else_blk) = else_branch {
                out.push(Stmt::If {
                    cond: raw_cond,
                    then_branch: else_blk,
                    else_branch: None,
                });
            } else {
                out.push(Stmt::If {
                    cond,
                    then_branch: Box::new(Stmt::Block(then_stmts)),
                    else_branch: None,
                });
            }
        } else {
            out.push(Stmt::If {
                cond,
                then_branch: Box::new(Stmt::Block(then_stmts)),
                else_branch,
            });
        }

        let resume = merge.unwrap_or(taken);
        if !self.handle_loop_jump_edge(resume, false, local_stop, out) {
            self.lift_from_offset(resume, local_stop, cpool, reg_scope, out);
        }
    }

    /// Recognizes `switch (discrim)` dispatch chains (both `Afdec`'s `PushDuplicate` chain and
    /// Adobe Flash's `StoreRegister(0)` chain).
    #[allow(clippy::too_many_arguments)]
    fn try_lift_switch(
        &mut self,
        first_cond: &Expr,
        first_fall: u32,
        first_taken: u32,
        local_stop: Option<u32>,
        cpool: &mut Vec<Avm1String>,
        reg_scope: &RegisterScope,
        live_stack: &mut Vec<Expr>,
        out: &mut Vec<Stmt>,
    ) -> Option<u32> {
        let Expr::Binary {
            op: BinaryOp::StrictEq | BinaryOp::Eq,
            lhs,
            rhs,
        } = first_cond
        else {
            return None;
        };

        // Style A: `Afdec` codegen (`discrim` on `live_stack`, `taken` is `[Pop, Jump(arm)]`, `fall` is `[Jump(next)]`).
        let is_style_a = live_stack.last().is_some_and(|top| top == lhs.as_ref());
        // Style B: Adobe Flash (`@reg(0) = discrim;` as last stmt in `out`, `lhs == @reg(0)`).
        let is_style_b = !is_style_a
            && matches!(lhs.as_ref(), Expr::Register(0))
            && matches!(
                out.last(),
                Some(Stmt::Expr(Expr::Assign {
                    op: AssignOp::Assign,
                    lhs: alhs,
                    ..
                })) if matches!(alhs.as_ref(), Expr::Register(0))
            );
        if !is_style_a && !is_style_b {
            return None;
        }

        let mut dispatch_blocks: Vec<Avm1BlockId> = Vec::new();
        let mut raw_cases: Vec<(Expr, u32)> = Vec::new();

        let (first_arm_off, mut next_dispatch_off) = if is_style_a {
            let (arm, pop_bid) = match_pop_jump_block(self.cfg, first_taken)?;
            dispatch_blocks.push(pop_bid);
            let (next_t, jump_bid) = match_trivial_jump_or_direct(self.cfg, first_fall);
            if let Some(jb) = jump_bid {
                dispatch_blocks.push(jb);
            }
            (arm, next_t)
        } else {
            (first_taken, first_fall)
        };
        raw_cases.push(((**rhs).clone(), first_arm_off));

        // Walk remaining dispatch blocks until the default/exit fallthrough.
        let mut default_or_end_off: Option<u32> = None;
        let mut guard = 0usize;
        while guard < 256 {
            guard += 1;
            let Some(&bid) = self.cfg.offset_to_block.get(&next_dispatch_off) else {
                break;
            };
            let Some(blk) = self.cfg.block(bid) else {
                break;
            };
            if is_style_a {
                // Check for terminal `[Pop, Jump(default_or_end)]` or `[Pop]` fallthrough.
                let ops: Vec<&Action> = blk
                    .instr_offsets
                    .iter()
                    .filter_map(|pc| self.cfg.instructions.get(pc).map(|d| &d.action))
                    .collect();
                if ops.len() == 2
                    && matches!(ops[0], Action::Pop)
                    && matches!(ops[1], Action::Jump(_))
                {
                    if let Avm1Terminator::Jump(tgt) = blk.terminator {
                        dispatch_blocks.push(bid);
                        default_or_end_off = Some(tgt);
                        break;
                    }
                }
                if ops.len() == 1 && matches!(ops[0], Action::Pop) {
                    if let Avm1Terminator::Fallthrough(tgt) = blk.terminator {
                        dispatch_blocks.push(bid);
                        default_or_end_off = Some(tgt);
                        break;
                    }
                }
                // Otherwise must be another case test `[PushDuplicate, <case>, StrictEquals|Equals2|Equals, If(match_pop)]`.
                let Avm1Terminator::Branch { taken, fallthrough } = blk.terminator else {
                    return None;
                };
                let mut tmp_stack = live_stack.clone();
                let mut tmp_cpool = cpool.clone();
                let mut tmp_sup = 0usize;
                let test_out = lift_instruction_seq_ex(
                    self.cfg,
                    &blk.instr_offsets,
                    &mut tmp_stack,
                    &mut tmp_cpool,
                    reg_scope,
                    self.depth + 1,
                    &mut tmp_sup,
                );
                if !test_out.stmts.is_empty() || test_out.had_raw_fallback {
                    return None;
                }
                let Some(Expr::Binary {
                    op: BinaryOp::StrictEq | BinaryOp::Eq,
                    lhs: clhs,
                    rhs: crhs,
                }) = test_out.branch_cond
                else {
                    return None;
                };
                if clhs.as_ref() != lhs.as_ref() {
                    return None;
                }
                let (arm, pop_bid) = match_pop_jump_block(self.cfg, taken)?;
                dispatch_blocks.push(bid);
                dispatch_blocks.push(pop_bid);
                raw_cases.push((*crhs, arm));
                let (nt, jb) = match_trivial_jump_or_direct(self.cfg, fallthrough);
                if let Some(j) = jb {
                    dispatch_blocks.push(j);
                }
                next_dispatch_off = nt;
            } else {
                // Style B: check for terminal `Jump(default_or_end)` or another `r:0 === val` test.
                if let Avm1Terminator::Jump(tgt) = blk.terminator {
                    if blk.instr_offsets.len() == 1 {
                        dispatch_blocks.push(bid);
                        default_or_end_off = Some(tgt);
                        break;
                    }
                }
                let Avm1Terminator::Branch { taken, fallthrough } = blk.terminator else {
                    default_or_end_off = Some(next_dispatch_off);
                    break;
                };
                let mut tmp_stack = Vec::new();
                let mut tmp_cpool = cpool.clone();
                let mut tmp_sup = 0usize;
                let test_out = lift_instruction_seq_ex(
                    self.cfg,
                    &blk.instr_offsets,
                    &mut tmp_stack,
                    &mut tmp_cpool,
                    reg_scope,
                    self.depth + 1,
                    &mut tmp_sup,
                );
                if !test_out.stmts.is_empty() || test_out.had_raw_fallback {
                    default_or_end_off = Some(next_dispatch_off);
                    break;
                }
                let Some(Expr::Binary {
                    op: BinaryOp::StrictEq | BinaryOp::Eq,
                    lhs: clhs,
                    rhs: crhs,
                }) = test_out.branch_cond
                else {
                    default_or_end_off = Some(next_dispatch_off);
                    break;
                };
                if clhs.as_ref() != lhs.as_ref() {
                    default_or_end_off = Some(next_dispatch_off);
                    break;
                }
                dispatch_blocks.push(bid);
                raw_cases.push((*crhs, taken));
                next_dispatch_off = fallthrough;
            }
        }

        let def_or_end = default_or_end_off?;
        if !is_style_a && raw_cases.len() < 2 {
            // Avoid misclassifying a single `if (@reg(0) == x)` as a `switch`.
            return None;
        }

        // Collect all unique arm start offsets in ascending layout order.
        let mut arm_starts: BTreeSet<u32> = raw_cases.iter().map(|(_, off)| *off).collect();
        let max_case_start = *arm_starts.iter().max()?;
        // Find `switch_end_off`: scan reachable `Jump(tgt)` from arms with `tgt > max_case_start`,
        // or use `def_or_end` if it sits after all case arms and isn't itself a `default` arm.
        let mut switch_end_off = def_or_end;
        for &start in &arm_starts {
            if let Some(j_tgt) = find_arm_break_target(self.cfg, start, max_case_start, local_stop) {
                if j_tgt > switch_end_off {
                    switch_end_off = j_tgt;
                }
            }
        }
        let has_default = def_or_end < switch_end_off;
        if has_default {
            arm_starts.insert(def_or_end);
        }
        // Re-check break target from `default` arm if present.
        if has_default {
            if let Some(j_tgt) =
                find_arm_break_target(self.cfg, def_or_end, max_case_start, local_stop)
            {
                if j_tgt > switch_end_off {
                    switch_end_off = j_tgt;
                }
            }
        }

        let discriminant = if is_style_a {
            live_stack.pop()?
        } else {
            let Some(Stmt::Expr(Expr::Assign { rhs: d, .. })) = out.pop() else {
                return None;
            };
            *d
        };

        for db in dispatch_blocks {
            self.visited.insert(db);
        }

        let ordered_starts: Vec<u32> = arm_starts.into_iter().collect();
        self.loop_scopes.push(LoopScope {
            header: None,
            continue_targets: Vec::new(),
            break_targets: vec![switch_end_off],
        });
        let prev_nested = self.in_nested_branch;
        self.in_nested_branch = false;
        self.depth += 1;

        let mut cases: Vec<SwitchCase> = Vec::new();
        for (idx, &arm_off) in ordered_starts.iter().enumerate() {
            let arm_stop = ordered_starts
                .get(idx + 1)
                .copied()
                .unwrap_or(switch_end_off);
            let mut body = Vec::new();
            self.lift_from_offset(arm_off, Some(arm_stop), cpool, reg_scope, &mut body);

            let mut matching_tests: Vec<Option<Expr>> = raw_cases
                .iter()
                .filter(|(_, off)| *off == arm_off)
                .map(|(expr, _)| Some(expr.clone()))
                .collect();
            if has_default && arm_off == def_or_end {
                matching_tests.push(None);
            }
            let last_i = matching_tests.len().saturating_sub(1);
            for (ti, test) in matching_tests.into_iter().enumerate() {
                cases.push(SwitchCase {
                    test,
                    body: if ti == last_i {
                        std::mem::take(&mut body)
                    } else {
                        Vec::new()
                    },
                });
            }
        }

        self.depth -= 1;
        self.in_nested_branch = prev_nested;
        self.loop_scopes.pop();

        out.push(Stmt::Switch {
            discriminant,
            cases,
        });
        Some(switch_end_off)
    }

    fn detect_loop_latch(
        &self,
        header_off: u32,
        body_start: u32,
        exit_off: u32,
        cpool: &[Avm1String],
        reg_scope: &RegisterScope,
    ) -> Option<DetectedLoopLatch> {
        let mut q = VecDeque::new();
        let mut seen = FxHashSet::default();
        let mut loop_blocks: Vec<(Avm1BlockId, &Avm1BasicBlock)> = Vec::new();
        let mut back_edge_bids: Vec<Avm1BlockId> = Vec::new();
        q.push_back(body_start);
        let mut hops = 0usize;
        while let Some(off) = q.pop_front() {
            if hops >= 512 {
                return None;
            }
            hops += 1;
            if off == exit_off || !self.in_bounds(off, None) || !seen.insert(off) {
                continue;
            }
            if self.is_enclosing_loop_boundary(off) {
                continue;
            }
            let Some(&bid) = self.cfg.offset_to_block.get(&off) else {
                continue;
            };
            if self.visited.contains(&bid) {
                continue;
            }
            let Some(b) = self.cfg.block(bid) else {
                continue;
            };
            loop_blocks.push((bid, b));
            match b.terminator {
                Avm1Terminator::Jump(t) if t == header_off => {
                    back_edge_bids.push(bid);
                }
                Avm1Terminator::Fallthrough(n) if n == header_off => {
                    return None;
                }
                Avm1Terminator::Branch { taken, fallthrough } => {
                    if taken == header_off || fallthrough == header_off {
                        return None;
                    }
                    q.push_back(fallthrough);
                    q.push_back(taken);
                }
                Avm1Terminator::Fallthrough(n) | Avm1Terminator::Jump(n) => {
                    q.push_back(n);
                }
                _ => {}
            }
        }

        if back_edge_bids.len() != 1 {
            return None;
        }
        let latch_bid = back_edge_bids[0];
        let latch_blk = self.cfg.block(latch_bid)?;
        let latch_off = latch_blk.start_offset;
        if latch_off <= body_start || (exit_off > header_off && latch_blk.end_offset > exit_off) {
            return None;
        }

        let mut preds_to_latch = 0usize;
        for &(bid, b) in &loop_blocks {
            if bid == latch_bid {
                continue;
            }
            let hits = match b.terminator {
                Avm1Terminator::Fallthrough(n) | Avm1Terminator::Jump(n) => n == latch_off,
                Avm1Terminator::Branch { taken, fallthrough } => {
                    taken == latch_off || fallthrough == latch_off
                }
                _ => false,
            };
            if hits {
                preds_to_latch += 1;
            }
        }
        if preds_to_latch < 2 {
            return None;
        }

        if latch_blk.instr_offsets.iter().any(|pc| {
            matches!(
                self.cfg.instructions.get(pc).map(|d| &d.action),
                Some(Action::ConstantPool(_))
            )
        }) {
            return None;
        }

        let mut spec_cpool = cpool.to_vec();
        let mut latch_stack = Vec::new();
        let mut sup = 0usize;
        let latch_out = lift_instruction_seq_ex(
            self.cfg,
            &latch_blk.instr_offsets,
            &mut latch_stack,
            &mut spec_cpool,
            reg_scope,
            self.depth + 1,
            &mut sup,
        );
        if latch_out.had_raw_fallback
            || latch_out.branch_cond.is_some()
            || latch_out.jump_override.is_some()
            || latch_out.enumerate_target.is_some()
            || !latch_stack.is_empty()
        {
            return None;
        }

        if latch_out.stmts.is_empty() {
            return Some(DetectedLoopLatch::EmptyTrampoline {
                latch_off,
                latch_bid,
                end_offset: latch_blk.end_offset,
            });
        }

        if !latch_out.stmts.iter().all(|s| matches!(s, Stmt::Expr(_))) {
            return None;
        }
        let mut exprs: Vec<Expr> = latch_out
            .stmts
            .into_iter()
            .filter_map(|s| match s {
                Stmt::Expr(e) => Some(e),
                _ => None,
            })
            .collect();
        let update_expr = if exprs.len() == 1 {
            exprs.pop().unwrap()
        } else {
            Expr::Seq(exprs)
        };
        Some(DetectedLoopLatch::ForUpdate {
            latch_off,
            latch_bid,
            end_offset: latch_blk.end_offset,
            update_expr,
        })
    }

    fn has_back_edge_to(&self, start: u32, header: u32, exit: u32) -> bool {
        let mut q = VecDeque::new();
        let mut seen = FxHashSet::default();
        q.push_back(start);
        let mut hops = 0usize;
        while let Some(off) = q.pop_front() {
            if hops >= 256 {
                break;
            }
            hops += 1;
            if off == exit || !self.in_bounds(off, None) || !seen.insert(off) {
                continue;
            }
            if self.is_enclosing_loop_boundary(off) {
                continue;
            }
            let Some(&bid) = self.cfg.offset_to_block.get(&off) else {
                continue;
            };
            if self.visited.contains(&bid) {
                continue;
            }
            let Some(b) = self.cfg.block(bid) else {
                continue;
            };
            match b.terminator {
                Avm1Terminator::Jump(t) if t == header => return true,
                Avm1Terminator::Fallthrough(n) | Avm1Terminator::Jump(n) => {
                    if n != header {
                        q.push_back(n);
                    }
                }
                Avm1Terminator::Branch { taken, fallthrough } => {
                    if taken == header {
                        return true;
                    }
                    q.push_back(fallthrough);
                    q.push_back(taken);
                }
                _ => {}
            }
        }
        false
    }

    fn find_branch_merge(
        &self,
        fall: u32,
        taken: u32,
        local_stop: Option<u32>,
        allow_stop_merge: bool,
    ) -> Option<u32> {
        let reach_a =
            self.reachable_bounded(fall, local_stop, MAX_REGION_STEPS, allow_stop_merge);
        if reach_a.contains(&taken) {
            return Some(taken);
        }
        let mut q = VecDeque::new();
        let mut seen = FxHashSet::default();
        q.push_back(taken);
        let mut hops = 0usize;
        while let Some(off) = q.pop_front() {
            if hops >= MAX_REGION_STEPS {
                break;
            }
            hops += 1;
            if (local_stop.is_some()
                && local_stop != self.stop_offset
                && Some(off) == local_stop)
                || (allow_stop_merge && self.stop_offset.is_some() && Some(off) == self.stop_offset)
            {
                if reach_a.contains(&off) {
                    return Some(off);
                }
                continue;
            }
            if self.is_enclosing_loop_boundary(off) {
                if reach_a.contains(&off) {
                    return Some(off);
                }
                continue;
            }
            if !self.in_bounds(off, local_stop) || !seen.insert(off) {
                continue;
            }
            if reach_a.contains(&off) {
                return Some(off);
            }
            let Some(&bid) = self.cfg.offset_to_block.get(&off) else {
                continue;
            };
            let Some(b) = self.cfg.block(bid) else {
                continue;
            };
            push_block_succ_offsets(b, &mut q);
        }
        None
    }

    fn reachable_bounded(
        &self,
        start: u32,
        local_stop: Option<u32>,
        limit: usize,
        allow_stop_merge: bool,
    ) -> FxHashSet<u32> {
        let mut res = FxHashSet::default();
        let mut q = VecDeque::new();
        q.push_back(start);
        while let Some(off) = q.pop_front() {
            if res.len() >= limit {
                break;
            }
            if (local_stop.is_some()
                && local_stop != self.stop_offset
                && Some(off) == local_stop)
                || (allow_stop_merge && self.stop_offset.is_some() && Some(off) == self.stop_offset)
            {
                res.insert(off);
                continue;
            }
            if self.is_enclosing_loop_boundary(off) {
                res.insert(off);
                continue;
            }
            if !self.in_bounds(off, local_stop) || !res.insert(off) {
                continue;
            }
            let Some(&bid) = self.cfg.offset_to_block.get(&off) else {
                continue;
            };
            let Some(b) = self.cfg.block(bid) else {
                continue;
            };
            push_block_succ_offsets(b, &mut q);
        }
        res
    }
}

fn push_block_succ_offsets(b: &Avm1BasicBlock, q: &mut VecDeque<u32>) {
    match b.terminator {
        Avm1Terminator::Fallthrough(n) | Avm1Terminator::Jump(n) => q.push_back(n),
        Avm1Terminator::Branch { taken, fallthrough } => {
            q.push_back(fallthrough);
            q.push_back(taken);
        }
        _ => {}
    }
}

fn resolve_push_str(pv: &PushValue, cpool: &[Avm1String]) -> Option<Avm1String> {
    match pv {
        PushValue::String(s) => Some(s.clone()),
        PushValue::Constant8(i) => cpool.get(usize::from(*i)).cloned(),
        PushValue::Constant16(i) => cpool.get(usize::from(*i)).cloned(),
        _ => None,
    }
}

/// Parses the key-binding prefix at the start of a `for..in` loop body block, returning
/// `(ForInBinding, number_of_consumed_instructions)`.
fn parse_for_in_binding(
    cfg: &Avm1Cfg,
    instr_offsets: &[u32],
    tmp_reg: Option<u8>,
    cpool: &[Avm1String],
    reg_scope: &RegisterScope,
) -> Option<(ForInBinding, usize)> {
    let ops: Vec<&Action> = instr_offsets
        .iter()
        .take(5)
        .filter_map(|pc| cfg.instructions.get(pc).map(|d| &d.action))
        .collect();
    if ops.is_empty() {
        return None;
    }

    match tmp_reg {
        None => {
            // Pattern A (`PushDuplicate` left key on stack):
            if ops.len() >= 3 {
                if let (Action::Push(vals), Action::StackSwap, Action::DefineLocal) =
                    (ops[0], ops[1], ops[2])
                {
                    if vals.len() == 1 {
                        if let Some(name) = resolve_push_str(&vals[0], cpool) {
                            return Some((
                                ForInBinding::Var {
                                    reg: None,
                                    name: Ident::new(name, SourceSpan::default()),
                                    ty: None,
                                },
                                3,
                            ));
                        }
                    }
                }
                if let (Action::Push(vals), Action::StackSwap, Action::SetVariable) =
                    (ops[0], ops[1], ops[2])
                {
                    if vals.len() == 1 {
                        if let Some(name) = resolve_push_str(&vals[0], cpool) {
                            return Some((
                                ForInBinding::Target(Expr::Ident(Ident::new(name, SourceSpan::default()))),
                                3,
                            ));
                        }
                    }
                }
            }
            if ops.len() >= 2 {
                if let (Action::StoreRegister(r), Action::Pop) = (ops[0], ops[1]) {
                    return Some((ForInBinding::Target(reg_scope.resolve_reg_expr(*r)), 2));
                }
            }
            if matches!(ops[0], Action::Pop) {
                return Some((ForInBinding::Target(Expr::Ident(Ident::synthetic("_k"))), 1));
            }
            None
        }
        Some(tr) => {
            // Pattern B (`StoreRegister(tr)` popped into `r:tr`):
            if ops.len() >= 3 {
                if let (Action::Push(vals), Action::StoreRegister(r), Action::Pop) =
                    (ops[0], ops[1], ops[2])
                {
                    if vals.len() == 1 && matches!(vals[0], PushValue::Register(x) if x == tr) {
                        return Some((ForInBinding::Target(reg_scope.resolve_reg_expr(*r)), 3));
                    }
                }
                if let (Action::Push(v0), Action::Push(v1), Action::DefineLocal) =
                    (ops[0], ops[1], ops[2])
                {
                    if v0.len() == 1
                        && v1.len() == 1
                        && matches!(v1[0], PushValue::Register(x) if x == tr)
                    {
                        if let Some(name) = resolve_push_str(&v0[0], cpool) {
                            return Some((
                                ForInBinding::Var {
                                    reg: None,
                                    name: Ident::new(name, SourceSpan::default()),
                                    ty: None,
                                },
                                3,
                            ));
                        }
                    }
                }
                if let (Action::Push(v0), Action::Push(v1), Action::SetVariable) =
                    (ops[0], ops[1], ops[2])
                {
                    if v0.len() == 1
                        && v1.len() == 1
                        && matches!(v1[0], PushValue::Register(x) if x == tr)
                    {
                        if let Some(name) = resolve_push_str(&v0[0], cpool) {
                            return Some((
                                ForInBinding::Target(Expr::Ident(Ident::new(name, SourceSpan::default()))),
                                3,
                            ));
                        }
                    }
                }
            }
            if ops.len() >= 2 {
                if let (Action::Push(vals), Action::DefineLocal) = (ops[0], ops[1]) {
                    if vals.len() == 2 && matches!(vals[1], PushValue::Register(x) if x == tr) {
                        if let Some(name) = resolve_push_str(&vals[0], cpool) {
                            return Some((
                                ForInBinding::Var {
                                    reg: None,
                                    name: Ident::new(name, SourceSpan::default()),
                                    ty: None,
                                },
                                2,
                            ));
                        }
                    }
                }
                if let (Action::Push(vals), Action::SetVariable) = (ops[0], ops[1]) {
                    if vals.len() == 2 && matches!(vals[1], PushValue::Register(x) if x == tr) {
                        if let Some(name) = resolve_push_str(&vals[0], cpool) {
                            return Some((
                                ForInBinding::Target(Expr::Ident(Ident::new(name, SourceSpan::default()))),
                                2,
                            ));
                        }
                    }
                }
            }
            // Fallback: loop body directly uses `@reg(tr)`.
            Some((ForInBinding::Target(reg_scope.resolve_reg_expr(tr)), 0))
        }
    }
}

fn match_pop_jump_block(cfg: &Avm1Cfg, off: u32) -> Option<(u32, Avm1BlockId)> {
    let &bid = cfg.offset_to_block.get(&off)?;
    let blk = cfg.block(bid)?;
    let ops: Vec<&Action> = blk
        .instr_offsets
        .iter()
        .filter_map(|pc| cfg.instructions.get(pc).map(|d| &d.action))
        .collect();
    if ops.len() == 2 && matches!(ops[0], Action::Pop) && matches!(ops[1], Action::Jump(_)) {
        if let Avm1Terminator::Jump(tgt) = blk.terminator {
            return Some((tgt, bid));
        }
    }
    if ops.len() == 1 && matches!(ops[0], Action::Pop) {
        if let Avm1Terminator::Fallthrough(tgt) = blk.terminator {
            return Some((tgt, bid));
        }
    }
    None
}

fn match_trivial_jump_or_direct(cfg: &Avm1Cfg, off: u32) -> (u32, Option<Avm1BlockId>) {
    if let Some(&bid) = cfg.offset_to_block.get(&off) {
        if let Some(blk) = cfg.block(bid) {
            if blk.instr_offsets.len() == 1 {
                if let Avm1Terminator::Jump(tgt) = blk.terminator {
                    return (tgt, Some(bid));
                }
            }
        }
    }
    (off, None)
}

fn find_arm_break_target(
    cfg: &Avm1Cfg,
    arm_start: u32,
    min_after: u32,
    local_stop: Option<u32>,
) -> Option<u32> {
    let mut q = VecDeque::new();
    let mut seen = FxHashSet::default();
    let mut best: Option<u32> = None;
    q.push_back(arm_start);
    let mut hops = 0usize;
    while let Some(off) = q.pop_front() {
        if hops >= 32 {
            break;
        }
        hops += 1;
        if local_stop.is_some_and(|s| off >= s) || !seen.insert(off) {
            continue;
        }
        let Some(&bid) = cfg.offset_to_block.get(&off) else {
            continue;
        };
        let Some(blk) = cfg.block(bid) else {
            continue;
        };
        match blk.terminator {
            Avm1Terminator::Jump(t) => {
                if t > min_after && local_stop.map_or(true, |s| t <= s) {
                    best = Some(best.map_or(t, |b| b.max(t)));
                } else {
                    q.push_back(t);
                }
            }
            Avm1Terminator::Fallthrough(n) => q.push_back(n),
            Avm1Terminator::Branch { taken, fallthrough } => {
                q.push_back(fallthrough);
                q.push_back(taken);
            }
            _ => {}
        }
    }
    best
}
