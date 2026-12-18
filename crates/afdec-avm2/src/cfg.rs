//! Method-level AVM2 Control Flow Graph (CFG) builder with uniform per-block exception coverage.
//!
//! Splits basic blocks at instruction 0, all valid branch/`lookupswitch` targets, post-terminator
//! instructions, and every `ExceptionInfo` `from`, `to`, and `target` boundary so each basic block
//! has a uniform set of active exception handlers across all of its instructions.

use crate::op::{Avm2Op, DecodedInstr};
use crate::types::ExceptionInfo;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::ops::Range;

/// Dense zero-based identifier for a [`BasicBlock`] within an [`Avm2Cfg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BasicBlockId(pub u32);

/// Target of a normal control-flow or exception edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BranchEdgeTarget {
    /// Valid instruction boundary mapping to a basic block entry.
    Block(BasicBlockId),
    /// Out-of-bounds or mid-instruction target offset.
    /// Legal only inside unreachable dead code (e.g., ASC's dead `jump -> code_len` after `returnvalue`);
    /// triggers `AVM2_INVALID_BRANCH_TARGET` or `AVM2_FALL_OFF_END` if reached during verification.
    InvalidOffset(i64),
}

/// Control-flow transfer at the end of a [`BasicBlock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    Fallthrough(BranchEdgeTarget),
    Jump(BranchEdgeTarget),
    CondBranch {
        taken: BranchEdgeTarget,
        fallthrough: BranchEdgeTarget,
    },
    LookupSwitch {
        default_target: BranchEdgeTarget,
        case_targets: Vec<BranchEdgeTarget>,
    },
    ReturnVoid,
    ReturnValue,
    Throw,
}

/// Reason an `ExceptionInfo` entry failed boundary validation during CFG construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidExceptionInfo {
    pub exception_idx: u32,
    pub detail: String,
}

/// Single basic block inside an [`Avm2Cfg`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    pub id: BasicBlockId,
    pub start_offset: u32,
    pub end_offset: u32,
    /// Slice range into `Avm2Cfg.instrs`.
    pub instr_range: Range<usize>,
    pub terminator: Terminator,
    /// Indices into `MethodBodySlot.exceptions` whose protected range covers this block.
    pub active_exceptions: SmallVec<[u32; 2]>,
}

/// Method-level AVM2 CFG produced by [`build_cfg`].
#[derive(Debug, Clone)]
pub struct Avm2Cfg {
    pub instrs: Vec<DecodedInstr>,
    pub code_len: u32,
    pub blocks: Vec<BasicBlock>,
    /// Resolved target block for each `ExceptionInfo` (parallel to `MethodBodySlot.exceptions`).
    pub exception_targets: Vec<BranchEdgeTarget>,
    /// Any `ExceptionInfo` entries with invalid or misaligned `from`/`to`/`target` bounds.
    pub invalid_exceptions: Vec<InvalidExceptionInfo>,
    offset_to_block: FxHashMap<u32, BasicBlockId>,
}

impl Avm2Cfg {
    /// Looks up the [`BasicBlockId`] starting at exact bytecode `offset`.
    #[inline]
    pub fn block_by_offset(&self, offset: u32) -> Option<BasicBlockId> {
        self.offset_to_block.get(&offset).copied()
    }

    /// Returns the instruction slice belonging to `block`.
    #[inline]
    pub fn block_instrs(&self, block: &BasicBlock) -> &[DecodedInstr] {
        &self.instrs[block.instr_range.clone()]
    }
}

/// Constructs a complete method-level [`Avm2Cfg`] from decoded instructions and exception handlers.
pub fn build_cfg(
    instrs: Vec<DecodedInstr>,
    code_len: u32,
    exceptions: &[ExceptionInfo],
) -> Avm2Cfg {
    let mut off_to_instr: FxHashMap<u32, usize> = FxHashMap::default();
    for (idx, ins) in instrs.iter().enumerate() {
        off_to_instr.insert(ins.offset, idx);
    }

    let mut invalid_exceptions = Vec::new();

    if instrs.is_empty() {
        for (i, _exc) in exceptions.iter().enumerate() {
            invalid_exceptions.push(InvalidExceptionInfo {
                exception_idx: i as u32,
                detail: "exception handler present in empty method body".to_owned(),
            });
        }
        return Avm2Cfg {
            instrs,
            code_len,
            blocks: Vec::new(),
            exception_targets: vec![BranchEdgeTarget::InvalidOffset(0); exceptions.len()],
            invalid_exceptions,
            offset_to_block: FxHashMap::default(),
        };
    }

    let mut leaders = vec![false; instrs.len()];
    leaders[0] = true;

    let mark_target_offset = |abs: i64, leaders: &mut [bool]| {
        if let Ok(off_u32) = u32::try_from(abs) {
            if let Some(&idx) = off_to_instr.get(&off_u32) {
                leaders[idx] = true;
            }
        }
    };

    // 1. Mark branch targets and post-terminator leaders
    for (i, ins) in instrs.iter().enumerate() {
        if let Some(abs) = ins.branch_target_offset() {
            mark_target_offset(abs, &mut leaders);
            if i + 1 < instrs.len() {
                leaders[i + 1] = true;
            }
        } else if let Some((def, cases)) = ins.lookup_switch_targets() {
            mark_target_offset(def, &mut leaders);
            for c in cases {
                mark_target_offset(c, &mut leaders);
            }
            if i + 1 < instrs.len() {
                leaders[i + 1] = true;
            }
        } else if matches!(
            ins.op,
            Avm2Op::ReturnVoid | Avm2Op::ReturnValue | Avm2Op::Throw
        ) && i + 1 < instrs.len()
        {
            leaders[i + 1] = true;
        }
    }

    // 2. Mark exception handler `from`, `to`, and `target` boundaries so every block has uniform
    //    active exception coverage.
    let mut exc_valid = vec![true; exceptions.len()];
    for (exc_idx, exc) in exceptions.iter().enumerate() {
        if exc.from > exc.to || exc.to > code_len || exc.target >= code_len {
            exc_valid[exc_idx] = false;
            invalid_exceptions.push(InvalidExceptionInfo {
                exception_idx: exc_idx as u32,
                detail: format!(
                    "exception handler #{exc_idx} bounds out of range (from={}, to={}, target={}, code_len={code_len})",
                    exc.from, exc.to, exc.target
                ),
            });
            continue;
        }

        let from_instr = off_to_instr.get(&exc.from).copied();
        let to_ok = exc.to == code_len || off_to_instr.contains_key(&exc.to);
        let target_instr = off_to_instr.get(&exc.target).copied();

        if from_instr.is_none() || !to_ok || target_instr.is_none() {
            exc_valid[exc_idx] = false;
            invalid_exceptions.push(InvalidExceptionInfo {
                exception_idx: exc_idx as u32,
                detail: format!(
                    "exception handler #{exc_idx} offset not aligned to an instruction boundary (from={}, to={}, target={})",
                    exc.from, exc.to, exc.target
                ),
            });
            continue;
        }

        if let Some(fi) = from_instr {
            leaders[fi] = true;
        }
        if exc.to < code_len {
            if let Some(&ti) = off_to_instr.get(&exc.to) {
                leaders[ti] = true;
            }
        }
        if let Some(tgi) = target_instr {
            leaders[tgi] = true;
        }
    }

    // 3. Slice instructions into contiguous basic blocks
    let mut block_ranges: Vec<Range<usize>> = Vec::new();
    let mut start_idx = 0usize;
    for (i, &is_leader) in leaders.iter().enumerate().skip(1) {
        if is_leader {
            block_ranges.push(start_idx..i);
            start_idx = i;
        }
    }
    block_ranges.push(start_idx..instrs.len());

    let mut offset_to_block: FxHashMap<u32, BasicBlockId> = FxHashMap::default();
    for (bid, range) in block_ranges.iter().enumerate() {
        let start_off = instrs[range.start].offset;
        offset_to_block.insert(start_off, BasicBlockId(bid as u32));
    }

    let resolve_edge = |abs: i64| -> BranchEdgeTarget {
        if let Ok(off_u32) = u32::try_from(abs) {
            if let Some(&bid) = offset_to_block.get(&off_u32) {
                return BranchEdgeTarget::Block(bid);
            }
        }
        BranchEdgeTarget::InvalidOffset(abs)
    };

    // 4. Populate terminators and per-block active exception handlers
    let mut blocks = Vec::with_capacity(block_ranges.len());
    for (bid, range) in block_ranges.into_iter().enumerate() {
        let start_offset = instrs[range.start].offset;
        let last_ins = &instrs[range.end - 1];
        let end_offset = last_ins.end_offset();

        let next_block_edge = if bid + 1 < offset_to_block.len() {
            BranchEdgeTarget::Block(BasicBlockId((bid + 1) as u32))
        } else {
            BranchEdgeTarget::InvalidOffset(i64::from(code_len))
        };

        let terminator = if let Some(abs) = last_ins.branch_target_offset() {
            let taken = resolve_edge(abs);
            if matches!(last_ins.op, Avm2Op::Jump(_)) {
                Terminator::Jump(taken)
            } else {
                Terminator::CondBranch {
                    taken,
                    fallthrough: next_block_edge,
                }
            }
        } else if let Some((def, cases)) = last_ins.lookup_switch_targets() {
            Terminator::LookupSwitch {
                default_target: resolve_edge(def),
                case_targets: cases.into_iter().map(resolve_edge).collect(),
            }
        } else {
            match last_ins.op {
                Avm2Op::ReturnVoid => Terminator::ReturnVoid,
                Avm2Op::ReturnValue => Terminator::ReturnValue,
                Avm2Op::Throw => Terminator::Throw,
                _ => Terminator::Fallthrough(next_block_edge),
            }
        };

        let mut active_exceptions = SmallVec::new();
        for (exc_idx, exc) in exceptions.iter().enumerate() {
            if !exc_valid[exc_idx] {
                continue;
            }
            if start_offset >= exc.from && start_offset < exc.to {
                active_exceptions.push(exc_idx as u32);
            }
        }

        blocks.push(BasicBlock {
            id: BasicBlockId(bid as u32),
            start_offset,
            end_offset,
            instr_range: range,
            terminator,
            active_exceptions,
        });
    }

    let exception_targets = exceptions
        .iter()
        .enumerate()
        .map(|(i, exc)| {
            if exc_valid[i] {
                resolve_edge(i64::from(exc.target))
            } else {
                BranchEdgeTarget::InvalidOffset(i64::from(exc.target))
            }
        })
        .collect();

    Avm2Cfg {
        instrs,
        code_len,
        blocks,
        exception_targets,
        invalid_exceptions,
        offset_to_block,
    }
}
