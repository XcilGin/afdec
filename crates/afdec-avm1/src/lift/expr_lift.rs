//! Symbolic operand-stack expression lifter for AVM1 basic blocks.
//!
//! Converts linear sequences of decoded AVM1 [`Action`]s into clean `Afdec-AS2` [`Stmt`]s and
//! [`Expr`]s while gracefully isolating any stack-anomalous or unsupported action sequence into
//! `raw_actions(stack_in: M, stack_out: N) { ... }`.

use crate::action::{
    Action, DecodedAction, DefineFunction2Header, ImplicitVar, MovieProperty, PushValue,
    TryCatchTarget,
};
use crate::ast::{
    AssignOp, BinaryOp, CatchClause, Expr, Fn2Annotation, FnDecl, Ident, NumberLit, ObjectKey,
    ParamDecl, RawActionItem, RawActionsBlock, RawPushOperand, Stmt, UnaryOp, VarDeclarator,
};
use crate::cfg::Avm1Cfg;
use crate::lift::structurer::lift_region_with_context;
use crate::string::Avm1String;
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

/// Active register mapping inside a lifted function scope.
#[derive(Debug, Clone, Default)]
pub struct RegisterScope {
    pub is_fn2: bool,
    pub register_count: u8,
    pub preloads: FxHashMap<u8, ImplicitVar>,
    pub params: FxHashMap<u8, Avm1String>,
    /// End byte offset of the enclosing `DefineFunction` / `DefineFunction2` body (`Some(body_end)`).
    pub fn_end_offset: Option<u32>,
    /// True when `fn_end_offset` points to a shared trailing Flash MX caller-saved restore epilogue.
    pub has_split_epilogue: bool,
    /// Flash MX (SWF 5/6) `DefineFunction` caller-saved registers (`[1..=K]`) pushed at function entry
    /// and restored via `StoreRegister r; Pop` epilogues.
    pub saved_regs: Vec<u8>,
    /// `(entry_pc, count)` of leading caller-saved register items to skip in the entry `Action::Push`.
    pub skip_entry_push_items: Option<(u32, usize)>,
}

impl RegisterScope {
    pub fn from_fn2(hdr: &DefineFunction2Header) -> Self {
        let mut preloads = FxHashMap::default();
        for (r, iv) in hdr.flags.preload_bindings() {
            preloads.insert(r, iv);
        }
        let mut params = FxHashMap::default();
        for p in &hdr.params {
            if p.register != 0 {
                params.insert(p.register, p.name.clone());
            }
        }
        Self {
            is_fn2: true,
            register_count: hdr.register_count,
            preloads,
            params,
            fn_end_offset: None,
            has_split_epilogue: false,
            saved_regs: Vec::new(),
            skip_entry_push_items: None,
        }
    }

    pub fn resolve_reg_expr(&self, reg: u8) -> Expr {
        if let Some(&iv) = self.preloads.get(&reg) {
            return match iv {
                ImplicitVar::This => Expr::This,
                ImplicitVar::Super => Expr::Super,
                ImplicitVar::Arguments => Expr::Ident(Ident::synthetic("arguments")),
                ImplicitVar::Root => Expr::Ident(Ident::synthetic("_root")),
                ImplicitVar::Parent => Expr::Ident(Ident::synthetic("_parent")),
                ImplicitVar::Global => Expr::Ident(Ident::synthetic("_global")),
            };
        }
        if let Some(pname) = self.params.get(&reg) {
            return Expr::Ident(Ident::synthetic(pname.clone()));
        }
        Expr::Register(reg)
    }
}

/// Outcome of symbolically lifting a straight-line instruction sequence.
pub struct BlockLiftOutcome {
    pub stmts: Vec<Stmt>,
    /// Condition expression remaining on stack if the block terminated in a non-folded `ActionIf`.
    pub branch_cond: Option<Expr>,
    /// Optional successor virtual offset override when a multi-block structured idiom
    /// (such as `ifFrameLoaded` `WaitForFrame + Jump + Jump`) was folded inline.
    pub jump_override: Option<u32>,
    /// Target object expression when the block ended with `ActionEnumerate` / `ActionEnumerate2`.
    pub enumerate_target: Option<Expr>,
    /// Set when the block fell back to `raw_actions` (or could not evaluate an `ActionIf` condition).
    pub had_raw_fallback: bool,
    /// Virtual offset of the first instruction that fell back to `raw_actions`.
    pub fallback_start_offset: Option<u32>,
}

/// Symbolically lifts a straight-line list of instruction offsets inside `cfg`, threading `stack`
/// across unconditional jumps / fallthroughs (essential for cross-tag `DoAction` <-> `Tag 253`
/// expression splits).
pub fn lift_instruction_seq(
    cfg: &Avm1Cfg,
    instr_offsets: &[u32],
    stack: &mut Vec<Expr>,
    cpool: &mut Vec<Avm1String>,
    reg_scope: &RegisterScope,
    depth: usize,
) -> BlockLiftOutcome {
    let mut suppress = 0usize;
    lift_instruction_seq_ex(cfg, instr_offsets, stack, cpool, reg_scope, depth, &mut suppress)
}

/// Extended block lifter supporting `suppress_leading_pops` (used by short-circuit `&&`/`||`
/// and `switch` / `for..in` arm lifting to consume duplicated sentinel values without emitting
/// spurious expression statements).
pub fn lift_instruction_seq_ex(
    cfg: &Avm1Cfg,
    instr_offsets: &[u32],
    stack: &mut Vec<Expr>,
    cpool: &mut Vec<Avm1String>,
    reg_scope: &RegisterScope,
    depth: usize,
    suppress_leading_pops: &mut usize,
) -> BlockLiftOutcome {
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut branch_cond: Option<Expr> = None;
    let mut jump_override: Option<u32> = None;
    let mut enumerate_target: Option<Expr> = None;
    let mut underflowed = false;

    let can_checkpoint = stack.is_empty();
    let mut last_clean_idx: usize = 0;
    let mut last_clean_stmt_len: usize = 0;
    let mut last_clean_cpool: Vec<Avm1String> = cpool.clone();

    let mut i = 0usize;
    while i < instr_offsets.len() {
        let pc = instr_offsets[i];
        let Some(dec) = cfg.instructions.get(&pc) else {
            i += 1;
            continue;
        };
        let epc = dec.end_offset();

        match &dec.action {
            Action::End => break,
            Action::ConstantPool(pool) => {
                *cpool = pool.clone();
            }
            Action::Push(vals) => {
                let skip_n = match reg_scope.skip_entry_push_items {
                    Some((entry_pc, k)) if entry_pc == pc && vals.len() >= k => k,
                    _ => 0,
                };
                for pv in &vals[skip_n..] {
                    stack.push(lift_push_value(pv, cpool, reg_scope));
                }
            }
            Action::Pop => {
                if let Some(e) = stack.pop() {
                    if *suppress_leading_pops > 0 {
                        *suppress_leading_pops -= 1;
                    } else if !is_pure_discardable_expr(&e) {
                        stmts.push(Stmt::Expr(e));
                    }
                } else {
                    // AVM1 `ActionPop` on an empty operand stack is a legal no-op (Macromedia/Adobe
                    // Flash MX 2004 / Flash 8 routinely emits an empty-stack `Pop` at the join
                    // target of `__Packages` `if (!_global.pkg) { _global.pkg = new Object(); }`
                    // class guards in `DoInitAction`).
                }
            }
            Action::PushDuplicate => {
                if let Some(top) = stack.last().cloned() {
                    stack.push(top);
                } else {
                    underflowed = true;
                }
            }
            Action::StackSwap => {
                if stack.len() >= 2 {
                    let n = stack.len();
                    stack.swap(n - 1, n - 2);
                } else {
                    underflowed = true;
                }
            }
            Action::StoreRegister(reg) => {
                // PEEK (does NOT pop!). Check if immediately followed by ActionPop for clean assignment.
                let next_is_pop = instr_offsets
                    .get(i + 1)
                    .and_then(|npc| cfg.instructions.get(npc))
                    .is_some_and(|d| matches!(d.action, Action::Pop));
                if let Some(val) = stack.last().cloned() {
                    let lhs = reg_scope.resolve_reg_expr(*reg);
                    if next_is_pop {
                        stack.pop();
                        stmts.push(Stmt::Expr(Expr::Assign {
                            op: AssignOp::Assign,
                            lhs: Box::new(lhs),
                            rhs: Box::new(val),
                        }));
                        i += 2;
                        if can_checkpoint && stack.is_empty() {
                            last_clean_idx = i;
                            last_clean_stmt_len = stmts.len();
                            last_clean_cpool.clone_from(cpool);
                        }
                        continue;
                    } else {
                        stmts.push(Stmt::Expr(Expr::Assign {
                            op: AssignOp::Assign,
                            lhs: Box::new(lhs.clone()),
                            rhs: Box::new(val),
                        }));
                        if let Some(top) = stack.last_mut() {
                            *top = lhs;
                        }
                    }
                } else if next_is_pop && reg_scope.saved_regs.contains(reg) {
                    // Flash MX (SWF 5/6) caller-saved register restore epilogue (`StoreRegister r; Pop`)
                    // matching the `Push r:1..r:K` prologue saved into `__afdec_sr{reg}` at function entry.
                    let lhs = reg_scope.resolve_reg_expr(*reg);
                    let rhs = Expr::Ident(Ident::synthetic(format!("__afdec_sr{reg}")));
                    stmts.push(Stmt::Expr(Expr::Assign {
                        op: AssignOp::Assign,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    }));
                    i += 2;
                    if can_checkpoint && stack.is_empty() {
                        last_clean_idx = i;
                        last_clean_stmt_len = stmts.len();
                        last_clean_cpool.clone_from(cpool);
                    }
                    continue;
                } else {
                    underflowed = true;
                }
            }
            Action::GetVariable => {
                if let Some(name_expr) = stack.pop() {
                    let expr = match name_expr {
                        Expr::String(s) if s.as_str() == "/:$version" => Expr::Call {
                            callee: Box::new(Expr::Ident(Ident::synthetic("getVersion"))),
                            args: Vec::new(),
                        },
                        Expr::String(s) => ident_or_special_expr(s),
                        other => Expr::Call {
                            callee: Box::new(Expr::Ident(Ident::synthetic("eval"))),
                            args: vec![other],
                        },
                    };
                    stack.push(expr);
                } else {
                    underflowed = true;
                }
            }
            Action::SetVariable => {
                if let (Some(val), Some(name_expr)) = (stack.pop(), stack.pop()) {
                    let lhs = match name_expr {
                        Expr::String(s) => ident_or_special_expr(s),
                        other => Expr::Index {
                            object: Box::new(Expr::This),
                            index: Box::new(other),
                        },
                    };
                    stmts.push(Stmt::Expr(Expr::Assign {
                        op: AssignOp::Assign,
                        lhs: Box::new(lhs),
                        rhs: Box::new(val),
                    }));
                } else {
                    underflowed = true;
                }
            }
            Action::DefineLocal => {
                if let (Some(val), Some(name_expr)) = (stack.pop(), stack.pop()) {
                    match name_expr {
                        Expr::String(s) => stmts.push(Stmt::Var(vec![VarDeclarator {
                            reg: None,
                            name: Ident::synthetic(s),
                            ty: None,
                            init: Some(val),
                        }])),
                        other => stmts.push(Stmt::Expr(Expr::Assign {
                            op: AssignOp::Assign,
                            lhs: Box::new(Expr::Index {
                                object: Box::new(Expr::This),
                                index: Box::new(other),
                            }),
                            rhs: Box::new(val),
                        })),
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::DefineLocal2 => {
                if let Some(name_expr) = stack.pop() {
                    if let Expr::String(s) = name_expr {
                        stmts.push(Stmt::Var(vec![VarDeclarator {
                            reg: None,
                            name: Ident::synthetic(s),
                            ty: None,
                            init: None,
                        }]));
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::GetMember => {
                if let (Some(prop), Some(obj)) = (stack.pop(), stack.pop()) {
                    let expr = match prop {
                        Expr::String(s) => Expr::Member {
                            object: Box::new(obj),
                            property: Ident::synthetic(s),
                        },
                        other => Expr::Index {
                            object: Box::new(obj),
                            index: Box::new(other),
                        },
                    };
                    stack.push(expr);
                } else {
                    underflowed = true;
                }
            }
            Action::SetMember => {
                if let (Some(val), Some(prop), Some(obj)) = (stack.pop(), stack.pop(), stack.pop())
                {
                    let lhs = match prop {
                        Expr::String(s) => Expr::Member {
                            object: Box::new(obj),
                            property: Ident::synthetic(s),
                        },
                        other => Expr::Index {
                            object: Box::new(obj),
                            index: Box::new(other),
                        },
                    };
                    stmts.push(Stmt::Expr(Expr::Assign {
                        op: AssignOp::Assign,
                        lhs: Box::new(lhs),
                        rhs: Box::new(val),
                    }));
                } else {
                    underflowed = true;
                }
            }
            Action::Delete => {
                if let (Some(prop), Some(obj)) = (stack.pop(), stack.pop()) {
                    let target = match prop {
                        Expr::String(s) => Expr::Member {
                            object: Box::new(obj),
                            property: Ident::synthetic(s),
                        },
                        other => Expr::Index {
                            object: Box::new(obj),
                            index: Box::new(other),
                        },
                    };
                    stack.push(Expr::Unary {
                        op: UnaryOp::Delete,
                        expr: Box::new(target),
                    });
                } else {
                    underflowed = true;
                }
            }
            Action::Delete2 => {
                if let Some(name_expr) = stack.pop() {
                    let target = match name_expr {
                        Expr::String(s) => ident_or_special_expr(s),
                        other => other,
                    };
                    stack.push(Expr::Unary {
                        op: UnaryOp::Delete,
                        expr: Box::new(target),
                    });
                } else {
                    underflowed = true;
                }
            }
            Action::CallFunction => {
                if let (Some(fn_name), Some(nargs_expr)) = (stack.pop(), stack.pop()) {
                    let nargs = extract_const_count(&nargs_expr);
                    if let Some(n) = nargs {
                        if stack.len() >= n {
                            let mut args = Vec::with_capacity(n);
                            for _ in 0..n {
                                args.push(stack.pop().unwrap_or(Expr::Undefined));
                            }
                            let callee = match fn_name {
                                Expr::String(s) => ident_or_special_expr(s),
                                other => other,
                            };
                            stack.push(Expr::Call {
                                callee: Box::new(callee),
                                args,
                            });
                        } else {
                            underflowed = true;
                        }
                    } else {
                        underflowed = true;
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::NewObject => {
                if let (Some(cls_name), Some(nargs_expr)) = (stack.pop(), stack.pop()) {
                    if let Some(n) = extract_const_count(&nargs_expr) {
                        if stack.len() >= n {
                            let mut args = Vec::with_capacity(n);
                            for _ in 0..n {
                                args.push(stack.pop().unwrap_or(Expr::Undefined));
                            }
                            let callee = match cls_name {
                                Expr::String(s) => ident_or_special_expr(s),
                                other => other,
                            };
                            stack.push(Expr::New {
                                callee: Box::new(callee),
                                args,
                            });
                        } else {
                            underflowed = true;
                        }
                    } else {
                        underflowed = true;
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::CallMethod => {
                if let (Some(mname), Some(obj), Some(nargs_expr)) =
                    (stack.pop(), stack.pop(), stack.pop())
                {
                    if let Some(n) = extract_const_count(&nargs_expr) {
                        if stack.len() >= n {
                            let mut args = Vec::with_capacity(n);
                            for _ in 0..n {
                                args.push(stack.pop().unwrap_or(Expr::Undefined));
                            }
                            let callee = match mname {
                                Expr::Undefined => obj,
                                Expr::String(ref s) if s.is_empty() => obj,
                                Expr::String(s) => Expr::Member {
                                    object: Box::new(obj),
                                    property: Ident::synthetic(s),
                                },
                                other => Expr::Index {
                                    object: Box::new(obj),
                                    index: Box::new(other),
                                },
                            };
                            stack.push(Expr::Call {
                                callee: Box::new(callee),
                                args,
                            });
                        } else {
                            underflowed = true;
                        }
                    } else {
                        underflowed = true;
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::NewMethod => {
                if let (Some(mname), Some(obj), Some(nargs_expr)) =
                    (stack.pop(), stack.pop(), stack.pop())
                {
                    if let Some(n) = extract_const_count(&nargs_expr) {
                        if stack.len() >= n {
                            let mut args = Vec::with_capacity(n);
                            for _ in 0..n {
                                args.push(stack.pop().unwrap_or(Expr::Undefined));
                            }
                            let callee = match mname {
                                Expr::Undefined => obj,
                                Expr::String(ref s) if s.is_empty() => obj,
                                Expr::String(s) => Expr::Member {
                                    object: Box::new(obj),
                                    property: Ident::synthetic(s),
                                },
                                other => Expr::Index {
                                    object: Box::new(obj),
                                    index: Box::new(other),
                                },
                            };
                            stack.push(Expr::New {
                                callee: Box::new(callee),
                                args,
                            });
                        } else {
                            underflowed = true;
                        }
                    } else {
                        underflowed = true;
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::InitArray => {
                if let Some(n_expr) = stack.pop() {
                    if let Some(n) = extract_const_count(&n_expr) {
                        if stack.len() >= n {
                            let mut elems = Vec::with_capacity(n);
                            for _ in 0..n {
                                elems.push(stack.pop().unwrap_or(Expr::Undefined));
                            }
                            stack.push(Expr::Array(elems));
                        } else {
                            underflowed = true;
                        }
                    } else {
                        underflowed = true;
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::InitObject => {
                if let Some(n_expr) = stack.pop() {
                    if let Some(n) = extract_const_count(&n_expr) {
                        if stack.len() >= n * 2 {
                            let mut pairs = Vec::with_capacity(n);
                            for _ in 0..n {
                                let val = stack.pop().unwrap_or(Expr::Undefined);
                                let key_expr = stack.pop().unwrap_or(Expr::Undefined);
                                let key = match key_expr {
                                    Expr::String(s) => ObjectKey::String(s),
                                    Expr::Number(num) => ObjectKey::Number(num),
                                    Expr::Ident(id) => ObjectKey::Ident(id),
                                    _ => ObjectKey::String(Avm1String::from_utf8("_k")),
                                };
                                pairs.push((key, val));
                            }
                            pairs.reverse();
                            stack.push(Expr::Object(pairs));
                        } else {
                            underflowed = true;
                        }
                    } else {
                        underflowed = true;
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::Add | Action::Add2 => lift_bin(stack, BinaryOp::Add, &mut underflowed),
            Action::StringAdd => lift_bin(stack, BinaryOp::StringAdd, &mut underflowed),
            Action::Subtract => lift_bin(stack, BinaryOp::Sub, &mut underflowed),
            Action::Multiply => lift_bin(stack, BinaryOp::Mul, &mut underflowed),
            Action::Divide => lift_bin(stack, BinaryOp::Div, &mut underflowed),
            Action::Modulo => lift_bin(stack, BinaryOp::Mod, &mut underflowed),
            Action::Equals | Action::Equals2 => lift_bin(stack, BinaryOp::Eq, &mut underflowed),
            Action::StrictEquals => lift_bin(stack, BinaryOp::StrictEq, &mut underflowed),
            Action::Less | Action::Less2 => lift_bin(stack, BinaryOp::Lt, &mut underflowed),
            Action::Greater => lift_bin(stack, BinaryOp::Gt, &mut underflowed),
            Action::StringEquals => lift_bin(stack, BinaryOp::StringEq, &mut underflowed),
            Action::StringLess => lift_bin(stack, BinaryOp::StringLt, &mut underflowed),
            Action::StringGreater => lift_bin(stack, BinaryOp::StringGt, &mut underflowed),
            Action::And => lift_bin(stack, BinaryOp::LogicalAnd, &mut underflowed),
            Action::Or => lift_bin(stack, BinaryOp::LogicalOr, &mut underflowed),
            Action::BitAnd => lift_bin(stack, BinaryOp::BitAnd, &mut underflowed),
            Action::BitOr => lift_bin(stack, BinaryOp::BitOr, &mut underflowed),
            Action::BitXor => lift_bin(stack, BinaryOp::BitXor, &mut underflowed),
            Action::BitLShift => lift_bin(stack, BinaryOp::Shl, &mut underflowed),
            Action::BitRShift => lift_bin(stack, BinaryOp::Shr, &mut underflowed),
            Action::BitURShift => lift_bin(stack, BinaryOp::UShr, &mut underflowed),
            Action::InstanceOf => lift_bin(stack, BinaryOp::InstanceOf, &mut underflowed),
            Action::Not => {
                if let Some(e) = stack.pop() {
                    stack.push(negate_expr(e));
                } else {
                    underflowed = true;
                }
            }
            Action::Increment => {
                if let Some(e) = stack.pop() {
                    stack.push(Expr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(e),
                        rhs: Box::new(Expr::Number(NumberLit::Int(1))),
                    });
                } else {
                    underflowed = true;
                }
            }
            Action::Decrement => {
                if let Some(e) = stack.pop() {
                    stack.push(Expr::Binary {
                        op: BinaryOp::Sub,
                        lhs: Box::new(e),
                        rhs: Box::new(Expr::Number(NumberLit::Int(1))),
                    });
                } else {
                    underflowed = true;
                }
            }
            Action::TypeOf => {
                if let Some(e) = stack.pop() {
                    stack.push(Expr::Unary {
                        op: UnaryOp::TypeOf,
                        expr: Box::new(e),
                    });
                } else {
                    underflowed = true;
                }
            }
            Action::ToNumber => lift_builtin1(stack, "Number", &mut underflowed),
            Action::ToString => lift_builtin1(stack, "String", &mut underflowed),
            Action::ToInteger => lift_builtin1(stack, "int", &mut underflowed),
            Action::StringLength => lift_builtin1(stack, "length", &mut underflowed),
            Action::MbStringLength => lift_builtin1(stack, "mbstrlen", &mut underflowed),
            Action::CharToAscii => lift_builtin1(stack, "ord", &mut underflowed),
            Action::AsciiToChar => lift_builtin1(stack, "chr", &mut underflowed),
            Action::MbCharToAscii => lift_builtin1(stack, "mbord", &mut underflowed),
            Action::MbAsciiToChar => lift_builtin1(stack, "mbchr", &mut underflowed),
            Action::RandomNumber => lift_builtin1(stack, "random", &mut underflowed),
            Action::TargetPath => lift_builtin1(stack, "targetPath", &mut underflowed),
            Action::GetTime => {
                stack.push(Expr::Call {
                    callee: Box::new(Expr::Ident(Ident::synthetic("getTimer"))),
                    args: Vec::new(),
                });
            }
            Action::StringExtract | Action::MbStringExtract => {
                let name = if matches!(dec.action, Action::StringExtract) {
                    "substring"
                } else {
                    "mbsubstring"
                };
                if let (Some(cnt), Some(idx), Some(s)) = (stack.pop(), stack.pop(), stack.pop()) {
                    stack.push(Expr::Call {
                        callee: Box::new(Expr::Ident(Ident::synthetic(name))),
                        args: vec![s, idx, cnt],
                    });
                } else {
                    underflowed = true;
                }
            }
            Action::GetProperty => {
                if let (Some(prop_idx), Some(target)) = (stack.pop(), stack.pop()) {
                    let prop_arg = property_expr_from_idx(prop_idx);
                    stack.push(Expr::Call {
                        callee: Box::new(Expr::Ident(Ident::synthetic("getProperty"))),
                        args: vec![target, prop_arg],
                    });
                } else {
                    underflowed = true;
                }
            }
            Action::SetProperty => {
                if let (Some(val), Some(prop_idx), Some(target)) =
                    (stack.pop(), stack.pop(), stack.pop())
                {
                    let prop_arg = property_expr_from_idx(prop_idx);
                    stmts.push(Stmt::Expr(Expr::Call {
                        callee: Box::new(Expr::Ident(Ident::synthetic("setProperty"))),
                        args: vec![target, prop_arg, val],
                    }));
                } else {
                    underflowed = true;
                }
            }
            Action::Trace => {
                if let Some(msg) = stack.pop() {
                    stmts.push(Stmt::Expr(Expr::Call {
                        callee: Box::new(Expr::Ident(Ident::synthetic("trace"))),
                        args: vec![msg],
                    }));
                } else {
                    underflowed = true;
                }
            }
            Action::Play => push_void_call(&mut stmts, "play", Vec::new()),
            Action::Stop => push_void_call(&mut stmts, "stop", Vec::new()),
            Action::NextFrame => push_void_call(&mut stmts, "nextFrame", Vec::new()),
            Action::PrevFrame => push_void_call(&mut stmts, "prevFrame", Vec::new()),
            Action::ToggleQuality => push_void_call(&mut stmts, "toggleHighQuality", Vec::new()),
            Action::StopSounds => push_void_call(&mut stmts, "stopAllSounds", Vec::new()),
            Action::EndDrag => push_void_call(&mut stmts, "stopDrag", Vec::new()),
            Action::GotoFrame(frame0) => {
                let next_is_play = instr_offsets
                    .get(i + 1)
                    .and_then(|npc| cfg.instructions.get(npc))
                    .is_some_and(|d| matches!(d.action, Action::Play));
                let frame1 = i32::from(*frame0) + 1;
                if next_is_play {
                    push_void_call(
                        &mut stmts,
                        "gotoAndPlay",
                        vec![Expr::Number(NumberLit::Int(frame1))],
                    );
                    i += 2;
                    continue;
                } else {
                    push_void_call(
                        &mut stmts,
                        "gotoAndStop",
                        vec![Expr::Number(NumberLit::Int(frame1))],
                    );
                }
            }
            Action::GotoLabel(lbl) => {
                let next_is_play = instr_offsets
                    .get(i + 1)
                    .and_then(|npc| cfg.instructions.get(npc))
                    .is_some_and(|d| matches!(d.action, Action::Play));
                if next_is_play {
                    push_void_call(&mut stmts, "gotoAndPlay", vec![Expr::String(lbl.clone())]);
                    i += 2;
                    continue;
                } else {
                    push_void_call(&mut stmts, "gotoAndStop", vec![Expr::String(lbl.clone())]);
                }
            }
            Action::GotoFrame2 { flags, scene_bias } => {
                if let Some(frame_expr) = stack.pop() {
                    let is_play = (*flags & 0x01) != 0;
                    if let Some(bias) = scene_bias.filter(|&b| b > 0) {
                        push_void_call(
                            &mut stmts,
                            "__gotoFrame2",
                            vec![
                                frame_expr,
                                Expr::Number(NumberLit::Int(i32::from(bias))),
                                Expr::Bool(is_play),
                            ],
                        );
                    } else {
                        let fn_name = if is_play { "gotoAndPlay" } else { "gotoAndStop" };
                        push_void_call(&mut stmts, fn_name, vec![frame_expr]);
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::GetUrl { url, target } => {
                if let Some(cmd) = strip_fscommand_prefix(url) {
                    let mut args = vec![Expr::String(cmd)];
                    if !target.is_empty() {
                        args.push(Expr::String(target.clone()));
                    }
                    push_void_call(&mut stmts, "fscommand", args);
                } else if let Some(lv) = parse_level_literal(target.as_str()) {
                    if url.is_empty() {
                        push_void_call(
                            &mut stmts,
                            "unloadMovieNum",
                            vec![Expr::Number(NumberLit::Int(lv))],
                        );
                    } else {
                        push_void_call(
                            &mut stmts,
                            "loadMovieNum",
                            vec![Expr::String(url.clone()), Expr::Number(NumberLit::Int(lv))],
                        );
                    }
                } else {
                    push_void_call(
                        &mut stmts,
                        "getURL",
                        vec![Expr::String(url.clone()), Expr::String(target.clone())],
                    );
                }
            }
            Action::GetUrl2(flags) => {
                if let (Some(target), Some(url)) = (stack.pop(), stack.pop()) {
                    let method_arg = match flags.send_vars_method() {
                        1 => Some(Expr::String(Avm1String::from_utf8("GET"))),
                        2 => Some(Expr::String(Avm1String::from_utf8("POST"))),
                        _ => None,
                    };
                    match (flags.load_target(), flags.load_variables()) {
                        (true, true) => {
                            let mut args = vec![url, target];
                            if let Some(m) = method_arg {
                                args.push(m);
                            }
                            push_void_call(&mut stmts, "loadVariables", args);
                        }
                        (false, true) => {
                            if let Some(lv_expr) = extract_level_expr(&target) {
                                let mut args = vec![url, lv_expr];
                                if let Some(m) = method_arg {
                                    args.push(m);
                                }
                                push_void_call(&mut stmts, "loadVariablesNum", args);
                            } else {
                                let mut args = vec![url, target];
                                if let Some(m) = method_arg {
                                    args.push(m);
                                }
                                push_void_call(&mut stmts, "loadVariables", args);
                            }
                        }
                        (true, false) => {
                            if matches!(&url, Expr::String(s) if s.is_empty()) && method_arg.is_none()
                            {
                                push_void_call(&mut stmts, "unloadMovie", vec![target]);
                            } else {
                                let mut args = vec![url, target];
                                if let Some(m) = method_arg {
                                    args.push(m);
                                }
                                push_void_call(&mut stmts, "loadMovie", args);
                            }
                        }
                        (false, false) => {
                            if method_arg.is_none() {
                                if let Some(cmd_expr) = extract_fscommand_expr(&url) {
                                    let mut args = vec![cmd_expr];
                                    if !matches!(&target, Expr::String(s) if s.is_empty()) {
                                        args.push(target);
                                    }
                                    push_void_call(&mut stmts, "fscommand", args);
                                    i += 1;
                                    if can_checkpoint && stack.is_empty() {
                                        last_clean_idx = i;
                                        last_clean_stmt_len = stmts.len();
                                        last_clean_cpool.clone_from(cpool);
                                    }
                                    continue;
                                }
                            }
                            if let Some(lv_expr) = extract_level_expr(&target) {
                                if matches!(&url, Expr::String(s) if s.is_empty())
                                    && method_arg.is_none()
                                {
                                    push_void_call(&mut stmts, "unloadMovieNum", vec![lv_expr]);
                                } else {
                                    let mut args = vec![url, lv_expr];
                                    if let Some(m) = method_arg {
                                        args.push(m);
                                    }
                                    push_void_call(&mut stmts, "loadMovieNum", args);
                                }
                            } else {
                                let mut args = vec![url, target];
                                if let Some(m) = method_arg {
                                    args.push(m);
                                }
                                push_void_call(&mut stmts, "getURL", args);
                            }
                        }
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::CloneSprite => {
                if let (Some(depth), Some(target), Some(source)) =
                    (stack.pop(), stack.pop(), stack.pop())
                {
                    let as_depth = strip_clone_sprite_depth_bias(depth);
                    push_void_call(&mut stmts, "duplicateMovieClip", vec![source, target, as_depth]);
                } else {
                    underflowed = true;
                }
            }
            Action::RemoveSprite => {
                if let Some(target) = stack.pop() {
                    push_void_call(&mut stmts, "removeMovieClip", vec![target]);
                } else {
                    underflowed = true;
                }
            }
            Action::StartDrag => {
                if let (Some(target), Some(lock), Some(constrain)) =
                    (stack.pop(), stack.pop(), stack.pop())
                {
                    let mut args = vec![target, lock];
                    let has_bounds = match constrain {
                        Expr::Number(NumberLit::Int(v)) => v != 0,
                        Expr::Number(NumberLit::Float32(bits)) => {
                            let f = f32::from_bits(bits);
                            f != 0.0 && !f.is_nan()
                        }
                        Expr::Number(NumberLit::Double(bits)) => {
                            let f = f64::from_bits(bits);
                            f != 0.0 && !f.is_nan()
                        }
                        Expr::Bool(b) => b,
                        _ => false,
                    };
                    if has_bounds && stack.len() >= 4 {
                        let y2 = stack.pop().unwrap_or(Expr::Undefined);
                        let x2 = stack.pop().unwrap_or(Expr::Undefined);
                        let y1 = stack.pop().unwrap_or(Expr::Undefined);
                        let x1 = stack.pop().unwrap_or(Expr::Undefined);
                        args.extend([x1, y1, x2, y2]);
                    }
                    push_void_call(&mut stmts, "startDrag", args);
                } else {
                    underflowed = true;
                }
            }
            Action::Call => {
                if let Some(frame) = stack.pop() {
                    push_void_call(&mut stmts, "call", vec![frame]);
                } else {
                    underflowed = true;
                }
            }
            Action::Return => {
                let val = stack.pop();
                flush_discarded_stack(stack, &mut stmts);
                stmts.push(Stmt::Return(val));
            }
            Action::Throw => {
                let val = stack.pop().unwrap_or(Expr::Undefined);
                flush_discarded_stack(stack, &mut stmts);
                stmts.push(Stmt::Throw(val));
            }
            Action::Extends => {
                if let (Some(super_cls), Some(sub_cls)) = (stack.pop(), stack.pop()) {
                    push_void_call(&mut stmts, "__extends", vec![sub_cls, super_cls]);
                } else {
                    underflowed = true;
                }
            }
            Action::CastOp => {
                if let (Some(obj), Some(ctor)) = (stack.pop(), stack.pop()) {
                    stack.push(Expr::Call {
                        callee: Box::new(Expr::Ident(Ident::synthetic("__cast"))),
                        args: vec![ctor, obj],
                    });
                } else {
                    underflowed = true;
                }
            }
            Action::ImplementsOp => {
                if let (Some(ctor), Some(cnt_expr)) = (stack.pop(), stack.pop()) {
                    if let Some(cnt) = extract_const_count(&cnt_expr) {
                        if stack.len() >= cnt {
                            let mut args = vec![ctor];
                            for _ in 0..cnt {
                                args.push(stack.pop().unwrap_or(Expr::Undefined));
                            }
                            push_void_call(&mut stmts, "__implements", args);
                        } else {
                            underflowed = true;
                        }
                    } else {
                        underflowed = true;
                    }
                } else {
                    underflowed = true;
                }
            }
            Action::DefineFunction {
                name,
                params,
                code_size,
            } => {
                let body_start = epc;
                let body_end = body_start.saturating_add(u32::from(*code_size));
                let mut child_cpool = cpool.clone();
                let (saved_regs, split_epilogue) =
                    detect_fn1_caller_saved_regs(cfg, body_start, body_end, &child_cpool, depth);
                let lift_end = split_epilogue.unwrap_or(body_end);
                let mut child_reg = RegisterScope {
                    fn_end_offset: Some(lift_end),
                    has_split_epilogue: split_epilogue.is_some(),
                    ..RegisterScope::default()
                };
                if !saved_regs.is_empty() {
                    child_reg.skip_entry_push_items = Some((body_start, saved_regs.len()));
                    child_reg.saved_regs = saved_regs.clone();
                }
                let mut body = lift_region_with_context(
                    cfg,
                    body_start,
                    Some(lift_end),
                    &mut child_cpool,
                    &child_reg,
                    depth + 1,
                );
                if !saved_regs.is_empty() {
                    if split_epilogue.is_some()
                        && !matches!(body.last(), Some(Stmt::Return(_) | Stmt::Throw(_)))
                    {
                        for &r in saved_regs.iter().rev() {
                            body.push(Stmt::Expr(Expr::Assign {
                                op: AssignOp::Assign,
                                lhs: Box::new(child_reg.resolve_reg_expr(r)),
                                rhs: Box::new(Expr::Ident(Ident::synthetic(format!(
                                    "__afdec_sr{r}"
                                )))),
                            }));
                        }
                    }
                    let mut prologue = Vec::with_capacity(saved_regs.len() + body.len());
                    for &r in &saved_regs {
                        prologue.push(Stmt::Var(vec![VarDeclarator {
                            reg: None,
                            name: Ident::synthetic(format!("__afdec_sr{r}")),
                            ty: None,
                            init: Some(Expr::Register(r)),
                        }]));
                    }
                    prologue.append(&mut body);
                    body = prologue;
                }
                let decl = FnDecl {
                    name: (!name.is_empty()).then(|| Ident::synthetic(name.clone())),
                    params: params
                        .iter()
                        .map(|p| ParamDecl {
                            reg: None,
                            name: Ident::synthetic(p.clone()),
                            ty: None,
                        })
                        .collect(),
                    return_type: None,
                    fn2: None,
                    body,
                    span: afdec_core::SourceSpan::default(),
                };
                if name.is_empty() {
                    stack.push(Expr::Function(Box::new(decl)));
                } else {
                    stmts.push(Stmt::Function(decl));
                }
            }
            Action::DefineFunction2(hdr) => {
                let body_start = epc;
                let body_end = body_start.saturating_add(u32::from(hdr.code_size));
                let mut child_cpool = cpool.clone();
                let mut child_reg = RegisterScope::from_fn2(hdr);
                child_reg.fn_end_offset = Some(body_end);
                let body = lift_region_with_context(
                    cfg,
                    body_start,
                    Some(body_end),
                    &mut child_cpool,
                    &child_reg,
                    depth + 1,
                );
                let decl = FnDecl {
                    name: (!hdr.name.is_empty()).then(|| Ident::synthetic(hdr.name.clone())),
                    params: hdr
                        .params
                        .iter()
                        .map(|p| ParamDecl {
                            reg: (p.register != 0).then_some(p.register),
                            name: Ident::synthetic(p.name.clone()),
                            ty: None,
                        })
                        .collect(),
                    return_type: None,
                    fn2: Some(Fn2Annotation::from_flags(hdr.flags, hdr.register_count)),
                    body,
                    span: afdec_core::SourceSpan::default(),
                };
                if hdr.name.is_empty() {
                    stack.push(Expr::Function(Box::new(decl)));
                } else {
                    stmts.push(Stmt::Function(decl));
                }
            }
            Action::With { size } => {
                let object = stack.pop().unwrap_or(Expr::Undefined);
                let body_start = epc;
                let body_end = body_start.saturating_add(u32::from(*size));
                let body = lift_region_with_context(
                    cfg,
                    body_start,
                    Some(body_end),
                    cpool,
                    reg_scope,
                    depth + 1,
                );
                stmts.push(Stmt::With { object, body });
            }
            Action::Try(hdr) => {
                let try_start = epc;
                let catch_start = try_start.saturating_add(u32::from(hdr.try_size));
                let finally_start = if hdr.has_catch {
                    catch_start.saturating_add(u32::from(hdr.catch_size))
                } else {
                    catch_start
                };
                let after_try = if hdr.has_finally {
                    finally_start.saturating_add(u32::from(hdr.finally_size))
                } else {
                    finally_start
                };
                let try_body = lift_region_with_context(
                    cfg,
                    try_start,
                    Some(catch_start),
                    cpool,
                    reg_scope,
                    depth + 1,
                );
                let catch_clause = if hdr.has_catch {
                    let cbody = lift_region_with_context(
                        cfg,
                        catch_start,
                        Some(finally_start),
                        cpool,
                        reg_scope,
                        depth + 1,
                    );
                    let (reg, name) = match &hdr.catch_target {
                        TryCatchTarget::Variable(v) => {
                            let n = if v.is_empty() {
                                Avm1String::from_utf8("e")
                            } else {
                                v.clone()
                            };
                            (None, Ident::synthetic(n))
                        }
                        TryCatchTarget::Register(r) => {
                            (Some(*r), Ident::synthetic(format!("_err_r{r}")))
                        }
                    };
                    Some(CatchClause {
                        reg,
                        name,
                        ty: None,
                        body: cbody,
                    })
                } else {
                    None
                };
                let finally_body = if hdr.has_finally {
                    Some(lift_region_with_context(
                        cfg,
                        finally_start,
                        Some(after_try),
                        cpool,
                        reg_scope,
                        depth + 1,
                    ))
                } else {
                    None
                };
                stmts.push(Stmt::Try {
                    try_body,
                    catch_clause,
                    finally_body,
                });
            }
            Action::SetTarget(name) => {
                if !name.is_empty() {
                    // Check if a matching SetTarget("") occurs later in this instruction slice.
                    if let Some(close_rel) = instr_offsets[i + 1..].iter().position(|npc| {
                        cfg.instructions
                            .get(npc)
                            .is_some_and(|d| matches!(&d.action, Action::SetTarget(s) if s.is_empty()))
                    }) {
                        let inner_slice = &instr_offsets[i + 1..i + 1 + close_rel];
                        let mut inner_stack = Vec::new();
                        let mut inner = lift_instruction_seq(
                            cfg,
                            inner_slice,
                            &mut inner_stack,
                            cpool,
                            reg_scope,
                            depth + 1,
                        );
                        flush_discarded_stack(&mut inner_stack, &mut inner.stmts);
                        stmts.push(Stmt::TellTarget {
                            target: Expr::String(name.clone()),
                            body: inner.stmts,
                        });
                        i = i + 1 + close_rel + 1;
                        if can_checkpoint && stack.is_empty() {
                            last_clean_idx = i;
                            last_clean_stmt_len = stmts.len();
                            last_clean_cpool.clone_from(cpool);
                        }
                        continue;
                    }
                    push_void_call(&mut stmts, "__setTarget", vec![Expr::String(name.clone())]);
                }
            }
            Action::SetTarget2 => {
                let tgt = stack.pop().unwrap_or(Expr::String(Avm1String::empty()));
                if let Some(close_rel) = instr_offsets[i + 1..].iter().position(|npc| {
                    cfg.instructions
                        .get(npc)
                        .is_some_and(|d| matches!(&d.action, Action::SetTarget(s) if s.is_empty()))
                }) {
                    let inner_slice = &instr_offsets[i + 1..i + 1 + close_rel];
                    let mut inner_stack = Vec::new();
                    let mut inner = lift_instruction_seq(
                        cfg,
                        inner_slice,
                        &mut inner_stack,
                        cpool,
                        reg_scope,
                        depth + 1,
                    );
                    flush_discarded_stack(&mut inner_stack, &mut inner.stmts);
                    stmts.push(Stmt::TellTarget {
                        target: tgt,
                        body: inner.stmts,
                    });
                    i = i + 1 + close_rel + 1;
                    continue;
                }
                push_void_call(&mut stmts, "__setTarget", vec![tgt]);
            }
            Action::Jump(_) => {
                // Handled by structurer.
                break;
            }
            Action::If(_) => {
                if cfg.folded_ifs.contains_key(&pc) {
                    // Dead-branch constant predicate was folded away; drop its constant condition.
                    let _ = stack.pop();
                } else {
                    branch_cond = stack.pop();
                    if branch_cond.is_none() {
                        stmts.truncate(last_clean_stmt_len);
                        *cpool = last_clean_cpool;
                        let fallback_start = instr_offsets.get(last_clean_idx).copied();
                        stack.clear();
                        return BlockLiftOutcome {
                            stmts,
                            branch_cond: None,
                            jump_override: None,
                            enumerate_target: None,
                            had_raw_fallback: true,
                            fallback_start_offset: fallback_start,
                        };
                    }
                }
                break;
            }
            Action::WaitForFrame { frame, skip_count } => {
                if *skip_count == 1 {
                    if let (Some(j1), Some(j2)) = (
                        cfg.instructions.get(&epc),
                        cfg.instructions.get(&(epc + 5)),
                    ) {
                        if let (Action::Jump(5), Action::Jump(skip_rel)) = (&j1.action, &j2.action)
                        {
                            if *skip_rel >= 0 {
                                let body_start = epc + 10;
                                let body_end =
                                    (i64::from(body_start) + i64::from(*skip_rel)) as u32;
                                let body = lift_region_with_context(
                                    cfg,
                                    body_start,
                                    Some(body_end),
                                    cpool,
                                    reg_scope,
                                    depth + 1,
                                );
                                stmts.push(Stmt::IfFrameLoaded {
                                    frame: Expr::Number(NumberLit::Int(i32::from(*frame) + 1)),
                                    body,
                                });
                                jump_override = Some(body_end);
                                break;
                            }
                        }
                    }
                }
                if *skip_count >= 1 {
                    if let Some(body_end) = advance_skip_actions(cfg, epc, *skip_count) {
                        let body = lift_region_with_context(
                            cfg,
                            epc,
                            Some(body_end),
                            cpool,
                            reg_scope,
                            depth + 1,
                        );
                        stmts.push(Stmt::IfFrameLoaded {
                            frame: Expr::Number(NumberLit::Int(i32::from(*frame) + 1)),
                            body,
                        });
                        jump_override = Some(body_end);
                        break;
                    }
                }
                underflowed = true;
            }
            Action::WaitForFrame2 { skip_count } => {
                if let Some(frame_expr) = stack.pop() {
                    if *skip_count == 1 {
                        if let (Some(j1), Some(j2)) = (
                            cfg.instructions.get(&epc),
                            cfg.instructions.get(&(epc + 5)),
                        ) {
                            if let (Action::Jump(5), Action::Jump(skip_rel)) =
                                (&j1.action, &j2.action)
                            {
                                if *skip_rel >= 0 {
                                    let body_start = epc + 10;
                                    let body_end =
                                        (i64::from(body_start) + i64::from(*skip_rel)) as u32;
                                    let body = lift_region_with_context(
                                        cfg,
                                        body_start,
                                        Some(body_end),
                                        cpool,
                                        reg_scope,
                                        depth + 1,
                                    );
                                    stmts.push(Stmt::IfFrameLoaded {
                                        frame: frame_expr,
                                        body,
                                    });
                                    jump_override = Some(body_end);
                                    break;
                                }
                            }
                        }
                    }
                    if *skip_count >= 1 {
                        if let Some(body_end) = advance_skip_actions(cfg, epc, *skip_count) {
                            let body = lift_region_with_context(
                                cfg,
                                epc,
                                Some(body_end),
                                cpool,
                                reg_scope,
                                depth + 1,
                            );
                            stmts.push(Stmt::IfFrameLoaded {
                                frame: frame_expr,
                                body,
                            });
                            jump_override = Some(body_end);
                            break;
                        }
                    }
                }
                underflowed = true;
            }
            Action::Enumerate => {
                if let Some(name_expr) = stack.pop() {
                    let obj = match name_expr {
                        Expr::String(s) => ident_or_special_expr(s),
                        other => Expr::Call {
                            callee: Box::new(Expr::Ident(Ident::synthetic("eval"))),
                            args: vec![other],
                        },
                    };
                    enumerate_target = Some(obj);
                    break;
                } else {
                    underflowed = true;
                }
            }
            Action::Enumerate2 => {
                if let Some(obj) = stack.pop() {
                    enumerate_target = Some(obj);
                    break;
                } else {
                    underflowed = true;
                }
            }
            Action::StrictMode(_)
            | Action::FsCommand2
            | Action::Unknown { .. } => {
                underflowed = true;
            }
        }

        if underflowed {
            // Clean localized fallback: preserve all already-lifted statements before `last_clean_idx`.
            // If this block ends with `Action::If`, defer emitting a single-block `raw_actions`
            // (which would sever the external branch target!) and let `structurer.rs` wrap the
            // contiguous multi-block region in one self-consistent `raw_actions` block!
            stmts.truncate(last_clean_stmt_len);
            *cpool = last_clean_cpool;
            let tail = &instr_offsets[last_clean_idx..];
            let fallback_start = tail.first().copied();
            let ends_with_if = tail
                .last()
                .and_then(|o| cfg.instructions.get(o))
                .is_some_and(|d| matches!(d.action, Action::If(_)));
            if ends_with_if {
                stack.clear();
                return BlockLiftOutcome {
                    stmts,
                    branch_cond: None,
                    jump_override: None,
                    enumerate_target: None,
                    had_raw_fallback: true,
                    fallback_start_offset: fallback_start,
                };
            }
            // If the block terminates in an unconditional `Action::Jump`, strip it from the local
            // `raw_actions` so `structurer.rs` handles the control-flow edge cleanly.
            let emit_slice = if tail
                .last()
                .and_then(|o| cfg.instructions.get(o))
                .is_some_and(|d| matches!(d.action, Action::Jump(_)))
            {
                &tail[..tail.len() - 1]
            } else {
                tail
            };
            if !emit_slice.is_empty() {
                let raw_block = emit_raw_actions_for_offsets(cfg, emit_slice, cpool);
                stmts.push(Stmt::RawActions(raw_block));
            }
            for npc in tail {
                if let Some(d) = cfg.instructions.get(npc) {
                    if let Action::ConstantPool(ref p) = d.action {
                        *cpool = p.clone();
                    }
                }
            }
            stack.clear();
            return BlockLiftOutcome {
                stmts,
                branch_cond: None,
                jump_override: None,
                enumerate_target: None,
                had_raw_fallback: true,
                fallback_start_offset: fallback_start,
            };
        }

        i += 1;
        if can_checkpoint && stack.is_empty() {
            last_clean_idx = i;
            last_clean_stmt_len = stmts.len();
            last_clean_cpool.clone_from(cpool);
        }
    }

    BlockLiftOutcome {
        stmts,
        branch_cond,
        jump_override,
        enumerate_target,
        had_raw_fallback: false,
        fallback_start_offset: None,
    }
}

/// Converts an instruction offset slice into a self-contained, 100% parseable [`RawActionsBlock`]
/// with symbolic labels (`loc_XXXX:`) for internal jumps and resolved constant-pool strings.
pub fn emit_raw_actions_for_offsets(
    cfg: &Avm1Cfg,
    offsets: &[u32],
    cpool: &[Avm1String],
) -> RawActionsBlock {
    emit_raw_actions_bounded(cfg, offsets, None, cpool, 0)
}

/// Converts a contiguous multi-block region `[offsets...]` (with optional true exit offset
/// `exit_offset` immediately following the region) into a self-consistent [`RawActionsBlock`]
/// without fabricating fake labels for unrelated external addresses.
pub fn emit_raw_actions_region(
    cfg: &Avm1Cfg,
    offsets: &[u32],
    exit_offset: Option<u32>,
    cpool: &[Avm1String],
) -> RawActionsBlock {
    emit_raw_actions_bounded(cfg, offsets, exit_offset, cpool, 0)
}

fn emit_raw_actions_bounded(
    cfg: &Avm1Cfg,
    offsets: &[u32],
    exit_offset: Option<u32>,
    cpool: &[Avm1String],
    depth: usize,
) -> RawActionsBlock {
    let mut local_set: BTreeSet<u32> = offsets.iter().copied().collect();
    let mut label_targets: BTreeSet<u32> = BTreeSet::new();
    let mut needs_exit_label = false;

    for &pc in offsets {
        if let Some(dec) = cfg.instructions.get(&pc) {
            match dec.action {
                Action::Jump(off) | Action::If(off) => {
                    let tgt = (i64::from(dec.end_offset()) + i64::from(off)) as u32;
                    if local_set.contains(&tgt) {
                        label_targets.insert(tgt);
                    } else if exit_offset == Some(tgt) {
                        needs_exit_label = true;
                    }
                }
                _ => {}
            }
        }
    }

    let mut items = Vec::with_capacity(offsets.len() + label_targets.len() + usize::from(needs_exit_label));
    let mut current_cpool = cpool.to_vec();

    for &pc in offsets {
        if label_targets.contains(&pc) {
            items.push(RawActionItem::Label(format!("loc_{pc:x}")));
        }
        let Some(dec) = cfg.instructions.get(&pc) else {
            continue;
        };
        if let Action::ConstantPool(ref p) = dec.action {
            current_cpool = p.clone();
        }
        let raw_item = decoded_action_to_raw_item(cfg, dec, &current_cpool, &mut local_set, depth);
        items.push(raw_item);
    }

    if needs_exit_label {
        if let Some(exit_pc) = exit_offset {
            items.push(RawActionItem::Label(format!("loc_{exit_pc:x}")));
        }
    }

    // Close any remaining referenced label at the end of a unified region `raw_actions` block
    // (e.g. a jump to a trailing `Action::End` or outer convergence offset outside `offsets`)
    // so the emitted `raw_actions` is always 100% self-contained and recompilable.
    let mut defined_labels: BTreeSet<String> = BTreeSet::new();
    let mut referenced_labels: BTreeSet<String> = BTreeSet::new();
    collect_raw_labels(&items, &mut defined_labels, &mut referenced_labels);
    for missing in referenced_labels.difference(&defined_labels) {
        items.push(RawActionItem::Label(missing.clone()));
    }

    RawActionsBlock {
        stack_in: 0,
        stack_out: 0,
        items,
    }
}

fn collect_raw_labels(
    items: &[RawActionItem],
    defined: &mut BTreeSet<String>,
    referenced: &mut BTreeSet<String>,
) {
    for it in items {
        match it {
            RawActionItem::Label(l) => {
                defined.insert(l.clone());
            }
            RawActionItem::Jump(l) | RawActionItem::If(l) => {
                referenced.insert(l.clone());
            }
            RawActionItem::With(b) => {
                collect_raw_labels(b, defined, referenced);
            }
            RawActionItem::DefineFunction { .. } | RawActionItem::DefineFunction2 { .. } => {
                // Nested function bodies manage their own isolated label namespaces.
            }
            RawActionItem::Try {
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                collect_raw_labels(try_body, defined, referenced);
                if let Some(cb) = catch_body {
                    collect_raw_labels(cb, defined, referenced);
                }
                if let Some(fb) = finally_body {
                    collect_raw_labels(fb, defined, referenced);
                }
            }
            _ => {}
        }
    }
}

fn decoded_action_to_raw_item(
    cfg: &Avm1Cfg,
    dec: &DecodedAction,
    cpool: &[Avm1String],
    local_set: &mut BTreeSet<u32>,
    depth: usize,
) -> RawActionItem {
    let epc = dec.end_offset();
    match &dec.action {
        Action::Push(vals) => {
            let ops = vals
                .iter()
                .map(|pv| match pv {
                    PushValue::String(s) => RawPushOperand::String(s.clone()),
                    PushValue::Float(b) => RawPushOperand::Float32(*b),
                    PushValue::Null => RawPushOperand::Null,
                    PushValue::Undefined => RawPushOperand::Undefined,
                    PushValue::Register(r) => RawPushOperand::Register(*r),
                    PushValue::Boolean(b) => RawPushOperand::Boolean(*b),
                    PushValue::Double(b) => RawPushOperand::Double(*b),
                    PushValue::Int(i) => RawPushOperand::Int(*i),
                    PushValue::Constant8(idx) => {
                        if let Some(s) = cpool.get(usize::from(*idx)) {
                            RawPushOperand::String(s.clone())
                        } else {
                            RawPushOperand::Constant8(*idx)
                        }
                    }
                    PushValue::Constant16(idx) => {
                        if let Some(s) = cpool.get(usize::from(*idx)) {
                            RawPushOperand::String(s.clone())
                        } else {
                            RawPushOperand::Constant16(*idx)
                        }
                    }
                })
                .collect();
            RawActionItem::Push(ops)
        }
        Action::Jump(off) => {
            let tgt = (i64::from(epc) + i64::from(*off)) as u32;
            RawActionItem::Jump(format!("loc_{tgt:x}"))
        }
        Action::If(off) => {
            let tgt = (i64::from(epc) + i64::from(*off)) as u32;
            RawActionItem::If(format!("loc_{tgt:x}"))
        }
        Action::StoreRegister(r) => RawActionItem::StoreRegister(*r),
        Action::GotoFrame(f) => RawActionItem::GotoFrame(*f),
        Action::GetUrl { url, target } => RawActionItem::GetUrl {
            url: url.clone(),
            target: target.clone(),
        },
        Action::GetUrl2(f) => RawActionItem::GetUrl2(f.0),
        Action::WaitForFrame { frame, skip_count } => RawActionItem::WaitForFrame {
            frame: *frame,
            skip_count: *skip_count,
        },
        Action::WaitForFrame2 { skip_count } => RawActionItem::WaitForFrame2(*skip_count),
        Action::SetTarget(t) => RawActionItem::SetTarget(t.clone()),
        Action::GotoLabel(l) => RawActionItem::GotoLabel(l.clone()),
        Action::GotoFrame2 { flags, scene_bias } => RawActionItem::GotoFrame2 {
            flags: *flags,
            scene_bias: *scene_bias,
        },
        Action::StrictMode(m) => RawActionItem::StrictMode(*m),
        Action::ConstantPool(p) => RawActionItem::ConstantPool(p.clone()),
        Action::With { size } => {
            if depth >= 128 {
                return RawActionItem::With(Vec::new());
            }
            let sub_end = epc.saturating_add(u32::from(*size));
            let sub = collect_offsets_in_range(cfg, epc, sub_end);
            let block = emit_raw_actions_bounded(cfg, &sub, Some(sub_end), cpool, depth + 1);
            RawActionItem::With(block.items)
        }
        Action::DefineFunction {
            name,
            params,
            code_size,
        } => {
            if depth >= 128 {
                return RawActionItem::DefineFunction {
                    name: name.clone(),
                    params: params.clone(),
                    body: Vec::new(),
                };
            }
            let sub_end = epc.saturating_add(u32::from(*code_size));
            let sub = collect_offsets_in_range(cfg, epc, sub_end);
            let block = emit_raw_actions_bounded(cfg, &sub, Some(sub_end), cpool, depth + 1);
            RawActionItem::DefineFunction {
                name: name.clone(),
                params: params.clone(),
                body: block.items,
            }
        }
        Action::DefineFunction2(h) => {
            if depth >= 128 {
                return RawActionItem::DefineFunction2 {
                    name: h.name.clone(),
                    register_count: h.register_count,
                    flags: h.flags.to_raw(),
                    params: h
                        .params
                        .iter()
                        .map(|p| (p.register, p.name.clone()))
                        .collect(),
                    body: Vec::new(),
                };
            }
            let sub_end = epc.saturating_add(u32::from(h.code_size));
            let sub = collect_offsets_in_range(cfg, epc, sub_end);
            let block = emit_raw_actions_bounded(cfg, &sub, Some(sub_end), cpool, depth + 1);
            RawActionItem::DefineFunction2 {
                name: h.name.clone(),
                register_count: h.register_count,
                flags: h.flags.to_raw(),
                params: h
                    .params
                    .iter()
                    .map(|p| (p.register, p.name.clone()))
                    .collect(),
                body: block.items,
            }
        }
        Action::Try(h) => {
            if depth >= 128 {
                return RawActionItem::Try {
                    reserved_flags: h.reserved_flags,
                    catch_target: h.catch_target.clone(),
                    try_body: Vec::new(),
                    catch_body: h.has_catch.then(Vec::new),
                    finally_body: h.has_finally.then(Vec::new),
                };
            }
            let try_start = epc;
            let catch_start = try_start.saturating_add(u32::from(h.try_size));
            let fin_start = if h.has_catch {
                catch_start.saturating_add(u32::from(h.catch_size))
            } else {
                catch_start
            };
            let end_all = if h.has_finally {
                fin_start.saturating_add(u32::from(h.finally_size))
            } else {
                fin_start
            };
            let t_off = collect_offsets_in_range(cfg, try_start, catch_start);
            let try_body = emit_raw_actions_bounded(cfg, &t_off, Some(catch_start), cpool, depth + 1).items;
            let catch_body = if h.has_catch {
                let c_off = collect_offsets_in_range(cfg, catch_start, fin_start);
                Some(emit_raw_actions_bounded(cfg, &c_off, Some(fin_start), cpool, depth + 1).items)
            } else {
                None
            };
            let finally_body = if h.has_finally {
                let f_off = collect_offsets_in_range(cfg, fin_start, end_all);
                Some(emit_raw_actions_bounded(cfg, &f_off, Some(end_all), cpool, depth + 1).items)
            } else {
                None
            };
            let _ = local_set;
            RawActionItem::Try {
                reserved_flags: h.reserved_flags,
                catch_target: h.catch_target.clone(),
                try_body,
                catch_body,
                finally_body,
            }
        }
        Action::Unknown { opcode, payload } => RawActionItem::RawOp {
            opcode: *opcode,
            payload: payload.to_vec(),
        },
        other => RawActionItem::Simple(simple_action_mnemonic(other).to_owned()),
    }
}

fn collect_offsets_in_range(cfg: &Avm1Cfg, start: u32, end: u32) -> Vec<u32> {
    cfg.instructions
        .range(start..end)
        .map(|(&off, _)| off)
        .collect()
}

/// Canonical `raw_actions` mnemonic name for every no-operand AVM1 [`Action`].
pub fn simple_action_mnemonic(action: &Action) -> &'static str {
    match action {
        Action::End => "End",
        Action::NextFrame => "NextFrame",
        Action::PrevFrame => "PrevFrame",
        Action::Play => "Play",
        Action::Stop => "Stop",
        Action::ToggleQuality => "ToggleQuality",
        Action::StopSounds => "StopSounds",
        Action::Add => "Add",
        Action::Subtract => "Subtract",
        Action::Multiply => "Multiply",
        Action::Divide => "Divide",
        Action::Equals => "Equals",
        Action::Less => "Less",
        Action::And => "And",
        Action::Or => "Or",
        Action::Not => "Not",
        Action::StringEquals => "StringEquals",
        Action::StringLength => "StringLength",
        Action::StringExtract => "StringExtract",
        Action::Pop => "Pop",
        Action::ToInteger => "ToInteger",
        Action::GetVariable => "GetVariable",
        Action::SetVariable => "SetVariable",
        Action::SetTarget2 => "SetTarget2",
        Action::StringAdd => "StringAdd",
        Action::GetProperty => "GetProperty",
        Action::SetProperty => "SetProperty",
        Action::CloneSprite => "CloneSprite",
        Action::RemoveSprite => "RemoveSprite",
        Action::Trace => "Trace",
        Action::StartDrag => "StartDrag",
        Action::EndDrag => "EndDrag",
        Action::StringLess => "StringLess",
        Action::Throw => "Throw",
        Action::CastOp => "CastOp",
        Action::ImplementsOp => "ImplementsOp",
        Action::FsCommand2 => "FsCommand2",
        Action::RandomNumber => "RandomNumber",
        Action::MbStringLength => "MbStringLength",
        Action::CharToAscii => "CharToAscii",
        Action::AsciiToChar => "AsciiToChar",
        Action::GetTime => "GetTime",
        Action::MbStringExtract => "MbStringExtract",
        Action::MbCharToAscii => "MbCharToAscii",
        Action::MbAsciiToChar => "MbAsciiToChar",
        Action::Delete => "Delete",
        Action::Delete2 => "Delete2",
        Action::DefineLocal => "DefineLocal",
        Action::CallFunction => "CallFunction",
        Action::Return => "Return",
        Action::Modulo => "Modulo",
        Action::NewObject => "NewObject",
        Action::DefineLocal2 => "DefineLocal2",
        Action::InitArray => "InitArray",
        Action::InitObject => "InitObject",
        Action::TypeOf => "TypeOf",
        Action::TargetPath => "TargetPath",
        Action::Enumerate => "Enumerate",
        Action::Add2 => "Add2",
        Action::Less2 => "Less2",
        Action::Equals2 => "Equals2",
        Action::ToNumber => "ToNumber",
        Action::ToString => "ToString",
        Action::PushDuplicate => "PushDuplicate",
        Action::StackSwap => "StackSwap",
        Action::GetMember => "GetMember",
        Action::SetMember => "SetMember",
        Action::Increment => "Increment",
        Action::Decrement => "Decrement",
        Action::CallMethod => "CallMethod",
        Action::NewMethod => "NewMethod",
        Action::InstanceOf => "InstanceOf",
        Action::Enumerate2 => "Enumerate2",
        Action::BitAnd => "BitAnd",
        Action::BitOr => "BitOr",
        Action::BitXor => "BitXor",
        Action::BitLShift => "BitLShift",
        Action::BitRShift => "BitRShift",
        Action::BitURShift => "BitURShift",
        Action::StrictEquals => "StrictEquals",
        Action::Greater => "Greater",
        Action::StringGreater => "StringGreater",
        Action::Extends => "Extends",
        Action::Call => "Call",
        _ => "Nop",
    }
}

/// Parses a `raw_actions` simple action mnemonic back into an [`Action`].
pub fn parse_simple_action_mnemonic(name: &str) -> Option<Action> {
    match name {
        "End" => Some(Action::End),
        "NextFrame" => Some(Action::NextFrame),
        "PrevFrame" => Some(Action::PrevFrame),
        "Play" => Some(Action::Play),
        "Stop" => Some(Action::Stop),
        "ToggleQuality" => Some(Action::ToggleQuality),
        "StopSounds" => Some(Action::StopSounds),
        "Add" => Some(Action::Add),
        "Subtract" => Some(Action::Subtract),
        "Multiply" => Some(Action::Multiply),
        "Divide" => Some(Action::Divide),
        "Equals" => Some(Action::Equals),
        "Less" => Some(Action::Less),
        "And" => Some(Action::And),
        "Or" => Some(Action::Or),
        "Not" => Some(Action::Not),
        "StringEquals" => Some(Action::StringEquals),
        "StringLength" => Some(Action::StringLength),
        "StringExtract" => Some(Action::StringExtract),
        "Pop" => Some(Action::Pop),
        "ToInteger" => Some(Action::ToInteger),
        "GetVariable" => Some(Action::GetVariable),
        "SetVariable" => Some(Action::SetVariable),
        "SetTarget2" => Some(Action::SetTarget2),
        "StringAdd" => Some(Action::StringAdd),
        "GetProperty" => Some(Action::GetProperty),
        "SetProperty" => Some(Action::SetProperty),
        "CloneSprite" => Some(Action::CloneSprite),
        "RemoveSprite" => Some(Action::RemoveSprite),
        "Trace" => Some(Action::Trace),
        "StartDrag" => Some(Action::StartDrag),
        "EndDrag" => Some(Action::EndDrag),
        "StringLess" => Some(Action::StringLess),
        "Throw" => Some(Action::Throw),
        "CastOp" => Some(Action::CastOp),
        "ImplementsOp" => Some(Action::ImplementsOp),
        "FsCommand2" => Some(Action::FsCommand2),
        "RandomNumber" => Some(Action::RandomNumber),
        "MbStringLength" => Some(Action::MbStringLength),
        "CharToAscii" => Some(Action::CharToAscii),
        "AsciiToChar" => Some(Action::AsciiToChar),
        "GetTime" => Some(Action::GetTime),
        "MbStringExtract" => Some(Action::MbStringExtract),
        "MbCharToAscii" => Some(Action::MbCharToAscii),
        "MbAsciiToChar" => Some(Action::MbAsciiToChar),
        "Delete" => Some(Action::Delete),
        "Delete2" => Some(Action::Delete2),
        "DefineLocal" => Some(Action::DefineLocal),
        "CallFunction" => Some(Action::CallFunction),
        "Return" => Some(Action::Return),
        "Modulo" => Some(Action::Modulo),
        "NewObject" => Some(Action::NewObject),
        "DefineLocal2" => Some(Action::DefineLocal2),
        "InitArray" => Some(Action::InitArray),
        "InitObject" => Some(Action::InitObject),
        "TypeOf" => Some(Action::TypeOf),
        "TargetPath" => Some(Action::TargetPath),
        "Enumerate" => Some(Action::Enumerate),
        "Add2" => Some(Action::Add2),
        "Less2" => Some(Action::Less2),
        "Equals2" => Some(Action::Equals2),
        "ToNumber" => Some(Action::ToNumber),
        "ToString" => Some(Action::ToString),
        "PushDuplicate" => Some(Action::PushDuplicate),
        "StackSwap" => Some(Action::StackSwap),
        "GetMember" => Some(Action::GetMember),
        "SetMember" => Some(Action::SetMember),
        "Increment" => Some(Action::Increment),
        "Decrement" => Some(Action::Decrement),
        "CallMethod" => Some(Action::CallMethod),
        "NewMethod" => Some(Action::NewMethod),
        "InstanceOf" => Some(Action::InstanceOf),
        "Enumerate2" => Some(Action::Enumerate2),
        "BitAnd" => Some(Action::BitAnd),
        "BitOr" => Some(Action::BitOr),
        "BitXor" => Some(Action::BitXor),
        "BitLShift" => Some(Action::BitLShift),
        "BitRShift" => Some(Action::BitRShift),
        "BitURShift" => Some(Action::BitURShift),
        "StrictEquals" => Some(Action::StrictEquals),
        "Greater" => Some(Action::Greater),
        "StringGreater" => Some(Action::StringGreater),
        "Extends" => Some(Action::Extends),
        "Call" => Some(Action::Call),
        "Nop" => Some(Action::Unknown {
            opcode: 0x01,
            payload: std::sync::Arc::from([] as [u8; 0]),
        }),
        _ => None,
    }
}

fn lift_push_value(pv: &PushValue, cpool: &[Avm1String], reg_scope: &RegisterScope) -> Expr {
    match pv {
        PushValue::String(s) => Expr::String(s.clone()),
        PushValue::Float(bits) => Expr::Number(NumberLit::Float32(*bits)),
        PushValue::Null => Expr::Null,
        PushValue::Undefined => Expr::Undefined,
        PushValue::Register(r) => reg_scope.resolve_reg_expr(*r),
        PushValue::Boolean(b) => Expr::Bool(*b),
        PushValue::Double(bits) => Expr::Number(NumberLit::Double(*bits)),
        PushValue::Int(i) => Expr::Number(NumberLit::Int(*i)),
        PushValue::Constant8(idx) => {
            if let Some(s) = cpool.get(usize::from(*idx)) {
                Expr::String(s.clone())
            } else {
                Expr::Ident(Ident::synthetic(format!("__cpool_{idx}")))
            }
        }
        PushValue::Constant16(idx) => {
            if let Some(s) = cpool.get(usize::from(*idx)) {
                Expr::String(s.clone())
            } else {
                Expr::Ident(Ident::synthetic(format!("__cpool_{idx}")))
            }
        }
    }
}

fn ident_or_special_expr(s: Avm1String) -> Expr {
    match s.as_str() {
        "this" => Expr::This,
        "super" => Expr::Super,
        _ => Expr::Ident(Ident::synthetic(s)),
    }
}

fn is_pure_discardable_expr(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Null
            | Expr::Undefined
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::String(_)
            | Expr::Ident(_)
            | Expr::Register(_)
            | Expr::This
            | Expr::Super
    )
}

fn expr_has_side_effect(e: &Expr) -> bool {
    match e {
        Expr::Call { .. }
        | Expr::New { .. }
        | Expr::Update { .. }
        | Expr::Assign { .. }
        | Expr::RawActions(_) => true,
        Expr::Unary { op: UnaryOp::Delete, .. } => true,
        Expr::Unary { expr, .. } => expr_has_side_effect(expr),
        Expr::Binary { lhs, rhs, .. }
        | Expr::Index {
            object: lhs,
            index: rhs,
        } => expr_has_side_effect(lhs) || expr_has_side_effect(rhs),
        Expr::Member { object, .. } => expr_has_side_effect(object),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_has_side_effect(cond)
                || expr_has_side_effect(then_expr)
                || expr_has_side_effect(else_expr)
        }
        Expr::Array(items) | Expr::Seq(items) => items.iter().any(expr_has_side_effect),
        Expr::Object(fields) => fields.iter().any(|(_, v)| expr_has_side_effect(v)),
        Expr::Null
        | Expr::Undefined
        | Expr::Bool(_)
        | Expr::Number(_)
        | Expr::String(_)
        | Expr::Ident(_)
        | Expr::Register(_)
        | Expr::This
        | Expr::Super
        | Expr::Function(_) => false,
    }
}

/// Flushes any unpopped side-effectful expressions remaining on an operand stack in FIFO
/// evaluation order (preserving Macromedia/Adobe Flash MX 2004 / Flash 8 unpopped
/// `prototype.addProperty(...)` tables and similar void calls at block/region exits).
pub fn flush_discarded_stack(stack: &mut Vec<Expr>, out: &mut Vec<Stmt>) {
    for e in stack.drain(..) {
        if expr_has_side_effect(&e) {
            out.push(Stmt::Expr(e));
        }
    }
}

fn extract_const_count(e: &Expr) -> Option<usize> {
    match e {
        Expr::Number(NumberLit::Int(i)) if (0..=1024).contains(i) => Some(*i as usize),
        Expr::Number(NumberLit::Double(bits)) => {
            let v = f64::from_bits(*bits);
            if v.is_finite() && (0.0..=1024.0).contains(&v) && v.fract() == 0.0 {
                Some(v as usize)
            } else {
                None
            }
        }
        Expr::Number(NumberLit::Float32(bits)) => {
            let v = f32::from_bits(*bits);
            if v.is_finite() && (0.0..=1024.0).contains(&v) && v.fract() == 0.0 {
                Some(v as usize)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn property_expr_from_idx(e: Expr) -> Expr {
    if let Some(idx) = extract_const_count(&e) {
        if let Some(prop) = MovieProperty::from_index(idx as i32) {
            return Expr::Ident(Ident::synthetic(prop.as_str()));
        }
    }
    e
}

fn lift_bin(stack: &mut Vec<Expr>, op: BinaryOp, underflowed: &mut bool) {
    if let (Some(rhs), Some(lhs)) = (stack.pop(), stack.pop()) {
        stack.push(Expr::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        });
    } else {
        *underflowed = true;
    }
}

fn lift_builtin1(stack: &mut Vec<Expr>, name: &str, underflowed: &mut bool) {
    if let Some(arg) = stack.pop() {
        stack.push(Expr::Call {
            callee: Box::new(Expr::Ident(Ident::synthetic(name))),
            args: vec![arg],
        });
    } else {
        *underflowed = true;
    }
}

fn push_void_call(stmts: &mut Vec<Stmt>, name: &str, args: Vec<Expr>) {
    stmts.push(Stmt::Expr(Expr::Call {
        callee: Box::new(Expr::Ident(Ident::synthetic(name))),
        args,
    }));
}

/// Negates an expression cleanly (`!(a == b)` -> `a != b`, `!!x` -> `x`).
pub fn negate_expr(e: Expr) -> Expr {
    match e {
        Expr::Unary {
            op: UnaryOp::Not,
            expr,
        } => *expr,
        Expr::Binary { op, lhs, rhs } => match op {
            BinaryOp::Eq => Expr::Binary {
                op: BinaryOp::Ne,
                lhs,
                rhs,
            },
            BinaryOp::Ne => Expr::Binary {
                op: BinaryOp::Eq,
                lhs,
                rhs,
            },
            BinaryOp::StrictEq => Expr::Binary {
                op: BinaryOp::StrictNe,
                lhs,
                rhs,
            },
            BinaryOp::StrictNe => Expr::Binary {
                op: BinaryOp::StrictEq,
                lhs,
                rhs,
            },
            BinaryOp::Lt => Expr::Binary {
                op: BinaryOp::Ge,
                lhs,
                rhs,
            },
            BinaryOp::Ge => Expr::Binary {
                op: BinaryOp::Lt,
                lhs,
                rhs,
            },
            BinaryOp::Gt => Expr::Binary {
                op: BinaryOp::Le,
                lhs,
                rhs,
            },
            BinaryOp::Le => Expr::Binary {
                op: BinaryOp::Gt,
                lhs,
                rhs,
            },
            other => Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(Expr::Binary { op: other, lhs, rhs }),
            },
        },
        other => Expr::Unary {
            op: UnaryOp::Not,
            expr: Box::new(other),
        },
    }
}

fn strip_fscommand_prefix(url: &Avm1String) -> Option<Avm1String> {
    let raw = url.raw_bytes();
    if raw.len() >= 10 && raw[..10].eq_ignore_ascii_case(b"FSCommand:") {
        Some(Avm1String::from_raw_bytes(&raw[10..]))
    } else {
        None
    }
}

fn extract_fscommand_expr(url: &Expr) -> Option<Expr> {
    match url {
        Expr::String(s) => strip_fscommand_prefix(s).map(Expr::String),
        Expr::Binary {
            op: BinaryOp::Add | BinaryOp::StringAdd,
            lhs,
            rhs,
        } => {
            if let Expr::String(prefix) = lhs.as_ref() {
                if prefix.as_str().eq_ignore_ascii_case("FSCommand:") {
                    return Some((**rhs).clone());
                }
            }
            None
        }
        _ => None,
    }
}

fn parse_level_literal(s: &str) -> Option<i32> {
    let rest = s.strip_prefix("_level").or_else(|| {
        if s.len() > 6 && s.as_bytes().get(..6).is_some_and(|p| p.eq_ignore_ascii_case(b"_level"))
        {
            Some(&s[6..])
        } else {
            None
        }
    })?;
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        rest.parse::<i32>().ok()
    } else {
        None
    }
}

fn extract_level_expr(target: &Expr) -> Option<Expr> {
    match target {
        Expr::String(s) => parse_level_literal(s.as_str()).map(|n| Expr::Number(NumberLit::Int(n))),
        Expr::Binary {
            op: BinaryOp::Add | BinaryOp::StringAdd,
            lhs,
            rhs,
        } => {
            if let Expr::String(prefix) = lhs.as_ref() {
                if prefix.as_str().eq_ignore_ascii_case("_level") {
                    return Some((**rhs).clone());
                }
            }
            None
        }
        _ => None,
    }
}

fn strip_clone_sprite_depth_bias(depth: Expr) -> Expr {
    match depth {
        Expr::Number(NumberLit::Int(v)) => Expr::Number(NumberLit::Int(v.wrapping_sub(16384))),
        Expr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } => {
            if matches!(rhs.as_ref(), Expr::Number(NumberLit::Int(16384))) {
                *lhs
            } else if matches!(lhs.as_ref(), Expr::Number(NumberLit::Int(16384))) {
                *rhs
            } else {
                Expr::Binary {
                    op: BinaryOp::Sub,
                    lhs: Box::new(Expr::Binary {
                        op: BinaryOp::Add,
                        lhs,
                        rhs,
                    }),
                    rhs: Box::new(Expr::Number(NumberLit::Int(16384))),
                }
            }
        }
        other => Expr::Binary {
            op: BinaryOp::Sub,
            lhs: Box::new(other),
            rhs: Box::new(Expr::Number(NumberLit::Int(16384))),
        },
    }
}

/// Detects Macromedia Flash MX (SWF 5/6) `DefineFunction` (`0x9B`) caller-saved global register
/// prologues (`Push [r:1, .., r:K, ...]` at `body_start` paired with `StoreRegister r:K; Pop; ...;
/// StoreRegister r:1; Pop` epilogues inside `[body_start .. body_end)`).
fn detect_fn1_caller_saved_regs(
    cfg: &Avm1Cfg,
    body_start: u32,
    body_end: u32,
    initial_cpool: &[Avm1String],
    depth: usize,
) -> (Vec<u8>, Option<u32>) {
    if depth >= 20 || body_start >= body_end {
        return (Vec::new(), None);
    }
    let Some(first_dec) = cfg.instructions.get(&body_start) else {
        return (Vec::new(), None);
    };
    let Action::Push(vals) = &first_dec.action else {
        return (Vec::new(), None);
    };
    let mut cand: Vec<u8> = Vec::new();
    for pv in vals.iter().take(4) {
        if let PushValue::Register(r) = pv {
            if (1..=3).contains(r) && !cand.contains(r) {
                cand.push(*r);
            } else {
                break;
            }
        } else {
            break;
        }
    }
    if cand.is_empty() {
        return (Vec::new(), None);
    }

    // Collect top-level `(offset, action)` inside `[body_start .. body_end)`, skipping nested function bodies.
    let mut top_insts: Vec<(u32, &Action)> = Vec::new();
    let mut skip_until: u32 = 0;
    for (&off, dec) in cfg.instructions.range(body_start..body_end) {
        if off < skip_until {
            continue;
        }
        match &dec.action {
            Action::DefineFunction { code_size, .. } => {
                skip_until = dec.end_offset().saturating_add(u32::from(*code_size));
            }
            Action::DefineFunction2(h) => {
                skip_until = dec.end_offset().saturating_add(u32::from(h.code_size));
            }
            _ => {}
        }
        top_insts.push((off, &dec.action));
    }

    let Some(&entry_bid) = cfg.offset_to_block.get(&body_start) else {
        return (Vec::new(), None);
    };
    let Some(entry_blk) = cfg.block(entry_bid) else {
        return (Vec::new(), None);
    };

    for k in (1..=cand.len()).rev() {
        let regs = &cand[..k];
        // Condition A: matching LIFO epilogue `StoreRegister(regs[k-1]), Pop, ..., StoreRegister(regs[0]), Pop`
        let need_len = k * 2;
        let matches_restore = |slice: &[(u32, &Action)]| -> bool {
            slice.len() == need_len
                && regs.iter().rev().enumerate().all(|(idx, &r)| {
                    matches!(slice[idx * 2].1, Action::StoreRegister(sr) if *sr == r)
                        && matches!(slice[idx * 2 + 1].1, Action::Pop)
                })
        };
        let has_epilogue = top_insts.windows(need_len).any(matches_restore);
        if !has_epilogue {
            continue;
        }

        let n = top_insts.len();
        let tail_ep_off = if n >= need_len && matches_restore(&top_insts[n - need_len..n]) {
            Some(top_insts[n - need_len].0)
        } else if n >= need_len + 1
            && matches!(top_insts[n - 1].1, Action::Return)
            && matches_restore(&top_insts[n - 1 - need_len..n - 1])
        {
            Some(top_insts[n - 1 - need_len].0)
        } else {
            None
        };
        // Only split the trailing void epilogue out of the region when at least one jump/branch
        // targets its start offset (making it a basic-block boundary in `cfg.offset_to_block`).
        let split_epilogue =
            tail_ep_off.filter(|&off| off > body_start && cfg.offset_to_block.contains_key(&off));

        // Condition B: entry basic block lifts without underflow when skipping those `k` saved registers.
        let test_reg = RegisterScope {
            fn_end_offset: Some(split_epilogue.unwrap_or(body_end)),
            saved_regs: regs.to_vec(),
            skip_entry_push_items: Some((body_start, k)),
            ..RegisterScope::default()
        };
        let mut test_stack = Vec::new();
        let mut test_cpool = initial_cpool.to_vec();
        let test_out = lift_instruction_seq(
            cfg,
            &entry_blk.instr_offsets,
            &mut test_stack,
            &mut test_cpool,
            &test_reg,
            depth + 1,
        );
        if !test_out.had_raw_fallback {
            return (regs.to_vec(), split_epilogue);
        }
    }
    (Vec::new(), None)
}

/// Advances `skip_count` top-level AVM1 actions starting at `start_off` (skipping over nested
/// `DefineFunction`/`DefineFunction2` bodies by `code_size`) and returns the exact byte offset
/// immediately following the `skip_count`-th action.
fn advance_skip_actions(cfg: &Avm1Cfg, start_off: u32, skip_count: u8) -> Option<u32> {
    let mut cur = start_off;
    for _ in 0..usize::from(skip_count) {
        let dec = cfg.instructions.get(&cur)?;
        let mut next = dec.end_offset();
        match &dec.action {
            Action::DefineFunction { code_size, .. } => {
                next = next.saturating_add(u32::from(*code_size));
            }
            Action::DefineFunction2(h) => {
                next = next.saturating_add(u32::from(h.code_size));
            }
            _ => {}
        }
        cur = next;
    }
    Some(cur)
}
