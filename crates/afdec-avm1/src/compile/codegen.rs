//! `Afdec-AS2` AST -> Symbolic AVM1 IR code generator.
//!
//! Supports full AS1/AS2 expressions, statements, `class`/`extends`/`implements`, `@fn2(...)`,
//! `@reg(n)`, `on(...)`/`onClipEvent(...)`, `try/catch/finally`, `with`, `tellTarget`,
//! `ifFrameLoaded`, `switch`, `for..in`, timeline intrinsics, and `raw_actions` inline assembly.

use crate::action::{
    Action, DefineFunction2Header, Function2Flags, Function2Param, GetUrl2Flags, MovieProperty,
    PushValue, TryCatchTarget, TryHeader,
};
use crate::ast::{
    As2Item, As2Program, AssignOp, BinaryOp, ClassDecl, ClassMember, Expr, FnDecl, ForInBinding,
    ForInit, Ident, MethodKind, NumberLit, ObjectKey, RawActionItem, RawActionsBlock,
    RawPushOperand, Stmt, UnaryOp, UpdateOp, VarDeclarator,
};
use crate::compile::cpool::{PrePoolItem, SymPush};
use crate::compile::relax::{BlockHeaderKind, BlockPart};
use crate::error::As2DialectError;
use crate::lift::expr_lift::parse_simple_action_mnemonic;
use crate::string::Avm1String;
use crate::version::SwfVersionRules;
use rustc_hash::{FxHashMap, FxHashSet};

/// Lexical scope for `@reg(n)` local/parameter variable resolution inside a function.
#[derive(Debug, Clone, Default)]
struct FnScope {
    /// Maps folded variable name bytes -> register number `r`.
    reg_vars: FxHashMap<Vec<u8>, u8>,
    /// Preloaded implicit variable register bindings (`1..=preload_cnt`) in this `@fn2`.
    preload_regs: FxHashMap<u8, Vec<u8>>,
    is_fn2: bool,
    register_count: u8,
    /// Active enclosing `try`/`catch` blocks that have a non-empty `finally` clause:
    /// `(loop_depth_at_try_entry, finally_stmts)`.
    active_finallys: Vec<(usize, Vec<Stmt>)>,
    inlining_finally: bool,
}

#[derive(Debug, Clone)]
struct LoopLabels {
    label: Option<Vec<u8>>,
    break_lbl: u32,
    continue_lbl: Option<u32>,
    is_unlabeled_break_target: bool,
    is_for_in: bool,
}

pub struct Codegen {
    rules: SwfVersionRules,
    items: Vec<PrePoolItem>,
    next_label: u32,
    next_block_id: u32,
    next_temp_id: u32,
    pending_stmt_label: Option<Vec<u8>>,
    scopes: Vec<FnScope>,
    loops: Vec<LoopLabels>,
}

impl Codegen {
    pub fn new(swf_version: u8) -> Self {
        Self {
            rules: SwfVersionRules::new(swf_version),
            items: Vec::new(),
            next_label: 1,
            next_block_id: 1,
            next_temp_id: 0,
            pending_stmt_label: None,
            scopes: vec![FnScope::default()],
            loops: Vec::new(),
        }
    }

    pub(crate) fn with_enclosing_fn2(swf_version: u8, hdr: &DefineFunction2Header) -> Self {
        let mut cg = Self::new(swf_version);
        let mut sc = FnScope {
            is_fn2: true,
            register_count: hdr.register_count,
            ..FnScope::default()
        };
        for p in &hdr.params {
            if p.register != 0 {
                sc.reg_vars
                    .insert(cg.rules.fold_ident_key(&p.name), p.register);
            }
        }
        for (r, iv) in hdr.flags.preload_bindings() {
            let key = cg
                .rules
                .fold_ident_key(&Avm1String::from_utf8(iv.as_str()));
            sc.preload_regs.insert(r, key.clone());
            sc.reg_vars.insert(key, r);
        }
        cg.scopes = vec![sc];
        cg
    }

    pub fn compile_program(mut self, prog: &As2Program) -> Result<Vec<PrePoolItem>, As2DialectError> {
        for item in &prog.items {
            match item {
                As2Item::Stmt(s) => self.emit_stmt(s)?,
                As2Item::EventHandler(ev) => {
                    for s in &ev.body {
                        self.emit_stmt(s)?;
                    }
                }
                As2Item::Class(cls) => self.emit_class_decl(cls)?,
                As2Item::Interface(_) => {
                    // AS2 interfaces are compile-time contracts; emit nothing at runtime.
                }
            }
        }
        self.emit(PrePoolItem::Action(Action::End));
        Ok(self.items)
    }

    /// Compiles a statement sequence into `PrePoolItem`s without appending `Action::End`,
    /// starting synthetic label/block IDs at `first_label` / `first_block_id`.
    pub(crate) fn compile_stmts_fragment(
        mut self,
        stmts: &[Stmt],
        first_label: u32,
        first_block_id: u32,
    ) -> Result<Vec<PrePoolItem>, As2DialectError> {
        self.next_label = first_label.max(1);
        self.next_block_id = first_block_id.max(1);
        for s in stmts {
            self.emit_stmt(s)?;
        }
        Ok(self.items)
    }

    /// Compiles `RawActionItem`s into `PrePoolItem`s using pre-seeded external label bindings
    /// (e.g. `@bb0`, `@next`) without appending `Action::End`.
    pub(crate) fn compile_raw_items_fragment(
        mut self,
        items: &[RawActionItem],
        mut label_map: FxHashMap<String, u32>,
        first_label: u32,
        first_block_id: u32,
    ) -> Result<Vec<PrePoolItem>, As2DialectError> {
        self.next_label = first_label.max(1);
        self.next_block_id = first_block_id.max(1);
        self.emit_raw_items(items, &mut label_map)?;
        Ok(self.items)
    }

    #[inline]
    fn alloc_label(&mut self) -> u32 {
        let id = self.next_label;
        self.next_label = self.next_label.saturating_add(1);
        id
    }

    #[inline]
    fn alloc_block_id(&mut self) -> u32 {
        let id = self.next_block_id;
        self.next_block_id = self.next_block_id.saturating_add(1);
        id
    }

    #[inline]
    fn emit(&mut self, item: PrePoolItem) {
        self.items.push(item);
    }

    #[inline]
    fn push_str(&mut self, s: Avm1String) {
        self.emit(PrePoolItem::Push(SymPush::PoolableString(s)));
    }

    #[inline]
    fn push_fixed(&mut self, pv: PushValue) {
        let normalized = if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
            match pv {
                PushValue::Int(i) => PushValue::Float((i as f32).to_bits()),
                PushValue::Double(bits) => {
                    PushValue::Float((f64::from_bits(bits) as f32).to_bits())
                }
                PushValue::Boolean(b) => {
                    PushValue::Float((if b { 1.0f32 } else { 0.0f32 }).to_bits())
                }
                PushValue::Null | PushValue::Undefined => PushValue::String(Avm1String::empty()),
                other => other,
            }
        } else {
            pv
        };
        self.emit(PrePoolItem::Push(SymPush::Fixed(normalized)));
    }

    fn emit_swf4_target_expr(&mut self, object: &Expr) -> Result<(), As2DialectError> {
        if let Some(prefix) = try_swf4_target_prefix(object) {
            self.push_str(Avm1String::from_utf8(&prefix));
        } else {
            self.emit_expr(object)?;
        }
        Ok(())
    }

    fn emit_swf4_var_name_for_member(
        &mut self,
        object: &Expr,
        property: &Avm1String,
    ) -> Result<(), As2DialectError> {
        if let Some(prefix) = try_swf4_target_prefix(object) {
            if prefix.is_empty() {
                self.push_str(property.clone());
            } else {
                self.push_str(Avm1String::from_utf8(&format!(
                    "{prefix}:{}",
                    property.as_str()
                )));
            }
        } else {
            self.emit_expr(object)?;
            self.push_str(Avm1String::from_utf8(":"));
            self.emit(PrePoolItem::Action(Action::StringAdd));
            self.push_str(property.clone());
            self.emit(PrePoolItem::Action(Action::StringAdd));
        }
        Ok(())
    }

    fn emit_swf4_var_name_for_index(
        &mut self,
        object: &Expr,
        index: &Expr,
    ) -> Result<(), As2DialectError> {
        if let Some(prefix) = try_swf4_target_prefix(object) {
            if prefix.is_empty() {
                self.emit_expr(index)?;
            } else {
                self.push_str(Avm1String::from_utf8(&format!("{prefix}:")));
                self.emit_expr(index)?;
                self.emit(PrePoolItem::Action(Action::StringAdd));
            }
        } else {
            self.emit_expr(object)?;
            self.push_str(Avm1String::from_utf8(":"));
            self.emit(PrePoolItem::Action(Action::StringAdd));
            self.emit_expr(index)?;
            self.emit(PrePoolItem::Action(Action::StringAdd));
        }
        Ok(())
    }

    fn lookup_reg_var(&self, name: &Avm1String) -> Option<u8> {
        let key = self.rules.fold_ident_key(name);
        self.scopes
            .last()
            .and_then(|sc| sc.reg_vars.get(&key).copied())
    }

    fn bind_reg_var(&mut self, name: &Avm1String, reg: u8) {
        let key = self.rules.fold_ident_key(name);
        if let Some(sc) = self.scopes.last_mut() {
            sc.reg_vars.insert(key, reg);
        }
    }

    fn alloc_temp_var(&mut self, prefix: &str) -> Avm1String {
        let id = self.next_temp_id;
        self.next_temp_id = self.next_temp_id.saturating_add(1);
        Avm1String::from_utf8(&format!("__afdec_{prefix}_{id}"))
    }

    /// Emits `DefineLocal` in SWF 5+ or `SetVariable` in SWF 4 (expects `[name, value]` on stack).
    fn emit_define_local_or_set_var(&mut self) {
        if self.rules.swf_version >= 5 {
            self.emit(PrePoolItem::Action(Action::DefineLocal));
        } else {
            self.emit(PrePoolItem::Action(Action::SetVariable));
        }
    }

    /// Emits `DefineLocal2` in SWF 5+ or `Push(Undefined); SetVariable` in SWF 4 (expects `[name]` on stack).
    fn emit_define_local2_or_set_undef(&mut self) {
        if self.rules.swf_version >= 5 {
            self.emit(PrePoolItem::Action(Action::DefineLocal2));
        } else {
            self.push_fixed(PushValue::Undefined);
            self.emit(PrePoolItem::Action(Action::SetVariable));
        }
    }

    fn drain_for_in_loops_above(&mut self, target_loop_idx: usize) {
        let count = self
            .loops
            .iter()
            .skip(target_loop_idx + 1)
            .filter(|l| l.is_for_in)
            .count();
        if count == 0 {
            return;
        }
        let eq_op = if self.rules.swf_version >= 5 {
            Action::Equals2
        } else {
            Action::Equals
        };
        for _ in 0..count {
            let drain_lbl = self.alloc_label();
            self.emit(PrePoolItem::Label(drain_lbl));
            self.push_fixed(PushValue::Null);
            self.emit(PrePoolItem::Action(eq_op.clone()));
            self.emit(PrePoolItem::Action(Action::Not));
            self.emit(PrePoolItem::JumpIf(drain_lbl));
        }
    }

    fn emit_class_decl(&mut self, cls: &ClassDecl) -> Result<(), As2DialectError> {
        if cls.is_intrinsic || cls.name.is_empty() {
            return Ok(());
        }
        // Emit canonical Flash 7/8 AS2 class setup on `_global`:
        // Ensure package chain exists on `_global`.
        let mut prefix: Vec<Ident> = Vec::new();
        for seg in &cls.name[..cls.name.len() - 1] {
            let mut target = Expr::Ident(Ident::synthetic("_global"));
            for p in &prefix {
                target = Expr::Member {
                    object: Box::new(target),
                    property: p.clone(),
                };
            }
            let cur = Expr::Member {
                object: Box::new(target),
                property: seg.clone(),
            };
            // if (!cur) { cur = {}; }
            let skip = self.alloc_label();
            self.emit_expr(&cur)?;
            self.emit(PrePoolItem::JumpIf(skip));
            self.emit_assign_target(&cur, &Expr::Object(Vec::new()), AssignOp::Assign, false)?;
            self.emit(PrePoolItem::Label(skip));
            prefix.push(seg.clone());
        }

        let class_short = cls.name.last().expect("non-empty").clone();
        let mut class_expr = Expr::Ident(Ident::synthetic("_global"));
        for seg in &cls.name {
            class_expr = Expr::Member {
                object: Box::new(class_expr),
                property: seg.clone(),
            };
        }

        // Locate explicit constructor or synthesize empty constructor.
        let mut ctor_decl = FnDecl {
            name: None,
            params: Vec::new(),
            return_type: None,
            fn2: None,
            body: Vec::new(),
            span: cls.span,
        };
        let mut instance_field_inits: Vec<Stmt> = Vec::new();
        for m in &cls.members {
            match m {
                ClassMember::Field {
                    is_static: false,
                    name,
                    init: Some(init_expr),
                    ..
                } => {
                    instance_field_inits.push(Stmt::Expr(Expr::Assign {
                        op: AssignOp::Assign,
                        lhs: Box::new(Expr::Member {
                            object: Box::new(Expr::This),
                            property: name.clone(),
                        }),
                        rhs: Box::new(init_expr.clone()),
                    }));
                }
                ClassMember::Method {
                    is_static: false,
                    decl,
                    ..
                } if decl
                    .name
                    .as_ref()
                    .is_some_and(|n| n.raw == class_short.raw) =>
                {
                    ctor_decl = decl.clone();
                    ctor_decl.name = None;
                }
                _ => {}
            }
        }
        if !instance_field_inits.is_empty() {
            instance_field_inits.extend(ctor_decl.body);
            ctor_decl.body = instance_field_inits;
        }

        // _global.pkg.Cls = function(...) { ... };
        self.emit_assign_target(
            &class_expr,
            &Expr::Function(Box::new(ctor_decl)),
            AssignOp::Assign,
            false,
        )?;

        // ActionExtends (0x69) if `extends Super`
        if let Some(ref ext) = cls.extends {
            let mut super_expr = Expr::Ident(ext[0].clone());
            for seg in &ext[1..] {
                super_expr = Expr::Member {
                    object: Box::new(super_expr),
                    property: seg.clone(),
                };
            }
            self.emit_expr(&class_expr)?;
            self.emit_expr(&super_expr)?;
            self.emit(PrePoolItem::Action(Action::Extends));
        }

        // ActionImplementsOp (0x2C) if `implements I1, I2`
        if !cls.implements.is_empty() {
            for imp in cls.implements.iter().rev() {
                let mut imp_expr = Expr::Ident(imp[0].clone());
                for seg in &imp[1..] {
                    imp_expr = Expr::Member {
                        object: Box::new(imp_expr),
                        property: seg.clone(),
                    };
                }
                self.emit_expr(&imp_expr)?;
            }
            self.push_fixed(PushValue::Int(cls.implements.len() as i32));
            self.emit_expr(&class_expr)?;
            self.emit(PrePoolItem::Action(Action::ImplementsOp));
        }

        // Methods, getters/setters (`addProperty`), & static fields
        let proto_expr = Expr::Member {
            object: Box::new(class_expr.clone()),
            property: Ident::synthetic("prototype"),
        };
        let mut accessors: Vec<(bool, Avm1String, Option<FnDecl>, Option<FnDecl>)> = Vec::new();
        for m in &cls.members {
            match m {
                ClassMember::Field {
                    is_static: true,
                    name,
                    init: Some(init_expr),
                    ..
                } => {
                    let lhs = Expr::Member {
                        object: Box::new(class_expr.clone()),
                        property: name.clone(),
                    };
                    self.emit_assign_target(&lhs, init_expr, AssignOp::Assign, false)?;
                }
                ClassMember::Method {
                    is_static,
                    kind,
                    decl,
                    ..
                } => {
                    if !*is_static
                        && *kind == MethodKind::Normal
                        && decl
                            .name
                            .as_ref()
                            .is_some_and(|n| n.raw == class_short.raw)
                    {
                        continue;
                    }
                    let Some(ref mname) = decl.name else {
                        continue;
                    };
                    let mut anon = decl.clone();
                    anon.name = None;
                    match kind {
                        MethodKind::Normal => {
                            let base = if *is_static {
                                class_expr.clone()
                            } else {
                                proto_expr.clone()
                            };
                            let lhs = Expr::Member {
                                object: Box::new(base),
                                property: mname.clone(),
                            };
                            self.emit_assign_target(
                                &lhs,
                                &Expr::Function(Box::new(anon)),
                                AssignOp::Assign,
                                false,
                            )?;
                        }
                        MethodKind::Get | MethodKind::Set => {
                            if let Some(slot) = accessors
                                .iter_mut()
                                .find(|(st, nm, _, _)| *st == *is_static && *nm == mname.raw)
                            {
                                if *kind == MethodKind::Get {
                                    slot.2 = Some(anon);
                                } else {
                                    slot.3 = Some(anon);
                                }
                            } else if *kind == MethodKind::Get {
                                accessors.push((*is_static, mname.raw.clone(), Some(anon), None));
                            } else {
                                accessors.push((*is_static, mname.raw.clone(), None, Some(anon)));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        for (is_static, prop_name, getter_opt, setter_opt) in accessors {
            let base = if is_static {
                class_expr.clone()
            } else {
                proto_expr.clone()
            };
            // AVM1 CallMethod arg order: reverse [setter, getter, propName], count=3, base, "addProperty"
            match setter_opt {
                Some(setter) => self.emit_fn_decl(&setter, true)?,
                None => self.push_fixed(PushValue::Null),
            }
            match getter_opt {
                Some(getter) => self.emit_fn_decl(&getter, true)?,
                None => self.push_fixed(PushValue::Null),
            }
            self.push_str(prop_name);
            self.push_fixed(PushValue::Int(3));
            self.emit_expr(&base)?;
            self.push_str(Avm1String::from_utf8("addProperty"));
            self.emit(PrePoolItem::Action(Action::CallMethod));
            self.emit(PrePoolItem::Action(Action::Pop));
        }
        Ok(())
    }

    fn emit_stmt(&mut self, stmt: &Stmt) -> Result<(), As2DialectError> {
        match stmt {
            Stmt::Empty => {}
            Stmt::Block(stmts) => {
                for s in stmts {
                    self.emit_stmt(s)?;
                }
            }
            Stmt::Var(decls) => {
                for d in decls {
                    self.emit_var_decl(d)?;
                }
            }
            Stmt::Expr(expr) => {
                self.emit_expr_stmt(expr)?;
            }
            Stmt::Function(decl) => {
                self.emit_fn_decl(decl, false)?;
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                if else_branch.is_none() {
                    let else_lbl = self.alloc_label();
                    self.emit_expr(cond)?;
                    self.emit(PrePoolItem::Action(Action::Not));
                    self.emit(PrePoolItem::JumpIf(else_lbl));
                    self.emit_stmt(then_branch)?;
                    self.emit(PrePoolItem::Label(else_lbl));
                } else {
                    let end_lbl = self.alloc_label();
                    let mut cur_cond = cond;
                    let mut cur_then = then_branch.as_ref();
                    let mut cur_else = else_branch.as_deref();
                    loop {
                        let next_lbl = self.alloc_label();
                        self.emit_expr(cur_cond)?;
                        self.emit(PrePoolItem::Action(Action::Not));
                        self.emit(PrePoolItem::JumpIf(next_lbl));
                        self.emit_stmt(cur_then)?;
                        match cur_else {
                            Some(Stmt::If {
                                cond: c2,
                                then_branch: t2,
                                else_branch: e2,
                            }) => {
                                self.emit(PrePoolItem::Jump(end_lbl));
                                self.emit(PrePoolItem::Label(next_lbl));
                                cur_cond = c2;
                                cur_then = t2.as_ref();
                                cur_else = e2.as_deref();
                            }
                            Some(Stmt::Block(stmts))
                                if matches!(stmts.last(), Some(Stmt::If { .. })) =>
                            {
                                self.emit(PrePoolItem::Jump(end_lbl));
                                self.emit(PrePoolItem::Label(next_lbl));
                                for s in &stmts[..stmts.len() - 1] {
                                    self.emit_stmt(s)?;
                                }
                                let Some(Stmt::If {
                                    cond: c2,
                                    then_branch: t2,
                                    else_branch: e2,
                                }) = stmts.last()
                                else {
                                    unreachable!();
                                };
                                cur_cond = c2;
                                cur_then = t2.as_ref();
                                cur_else = e2.as_deref();
                            }
                            Some(el) => {
                                self.emit(PrePoolItem::Jump(end_lbl));
                                self.emit(PrePoolItem::Label(next_lbl));
                                self.emit_stmt(el)?;
                                self.emit(PrePoolItem::Label(end_lbl));
                                break;
                            }
                            None => {
                                self.emit(PrePoolItem::Label(next_lbl));
                                self.emit(PrePoolItem::Label(end_lbl));
                                break;
                            }
                        }
                    }
                }
            }
            other => self.emit_stmt_other(other)?,
        }
        Ok(())
    }

    #[inline(never)]
    fn emit_stmt_other(&mut self, stmt: &Stmt) -> Result<(), As2DialectError> {
        match stmt {
            Stmt::Empty
            | Stmt::Block(_)
            | Stmt::Var(_)
            | Stmt::Expr(_)
            | Stmt::Function(_)
            | Stmt::If { .. } => unreachable!(),
            Stmt::While { cond, body } => {
                let loop_lbl = self.pending_stmt_label.take();
                let head_lbl = self.alloc_label();
                let exit_lbl = self.alloc_label();
                self.emit(PrePoolItem::Label(head_lbl));
                self.emit_expr(cond)?;
                self.emit(PrePoolItem::Action(Action::Not));
                self.emit(PrePoolItem::JumpIf(exit_lbl));
                self.loops.push(LoopLabels {
                    label: loop_lbl,
                    break_lbl: exit_lbl,
                    continue_lbl: Some(head_lbl),
                    is_unlabeled_break_target: true,
                    is_for_in: false,
                });
                self.emit_stmt(body)?;
                self.loops.pop();
                self.emit(PrePoolItem::Jump(head_lbl));
                self.emit(PrePoolItem::Label(exit_lbl));
            }
            Stmt::DoWhile { body, cond } => {
                let loop_lbl = self.pending_stmt_label.take();
                let head_lbl = self.alloc_label();
                let cond_lbl = self.alloc_label();
                let exit_lbl = self.alloc_label();
                self.emit(PrePoolItem::Label(head_lbl));
                self.loops.push(LoopLabels {
                    label: loop_lbl,
                    break_lbl: exit_lbl,
                    continue_lbl: Some(cond_lbl),
                    is_unlabeled_break_target: true,
                    is_for_in: false,
                });
                self.emit_stmt(body)?;
                self.loops.pop();
                self.emit(PrePoolItem::Label(cond_lbl));
                self.emit_expr(cond)?;
                self.emit(PrePoolItem::JumpIf(head_lbl));
                self.emit(PrePoolItem::Label(exit_lbl));
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                let loop_lbl = self.pending_stmt_label.take();
                if let Some(ref i) = init {
                    match i {
                        ForInit::Var(decls) => {
                            for d in decls {
                                self.emit_var_decl(d)?;
                            }
                        }
                        ForInit::Expr(e) => self.emit_expr_stmt(e)?,
                    }
                }
                let head_lbl = self.alloc_label();
                let cont_lbl = self.alloc_label();
                let exit_lbl = self.alloc_label();
                self.emit(PrePoolItem::Label(head_lbl));
                if let Some(ref c) = cond {
                    self.emit_expr(c)?;
                    self.emit(PrePoolItem::Action(Action::Not));
                    self.emit(PrePoolItem::JumpIf(exit_lbl));
                }
                self.loops.push(LoopLabels {
                    label: loop_lbl,
                    break_lbl: exit_lbl,
                    continue_lbl: Some(cont_lbl),
                    is_unlabeled_break_target: true,
                    is_for_in: false,
                });
                self.emit_stmt(body)?;
                self.loops.pop();
                self.emit(PrePoolItem::Label(cont_lbl));
                if let Some(ref u) = update {
                    self.emit_expr_stmt(u)?;
                }
                self.emit(PrePoolItem::Jump(head_lbl));
                self.emit(PrePoolItem::Label(exit_lbl));
            }
            Stmt::ForIn {
                binding,
                object,
                body,
            } => {
                let loop_lbl = self.pending_stmt_label.take();
                // Enumerate2 (SWF 6+) pushes Null sentinel followed by property names.
                // SWF <= 5 only supports ActionEnumerate (0x46) on a variable name string.
                if self.rules.swf_version >= 6 {
                    self.emit_expr(object)?;
                    self.emit(PrePoolItem::Action(Action::Enumerate2));
                } else {
                    match object {
                        Expr::Ident(id) if self.lookup_reg_var(&id.raw).is_none() => {
                            self.push_str(id.raw.clone());
                            self.emit(PrePoolItem::Action(Action::Enumerate));
                        }
                        _ => {
                            let tmp = self.alloc_temp_var("enum_obj");
                            self.push_str(tmp.clone());
                            self.emit_expr(object)?;
                            self.emit_define_local_or_set_var();
                            self.push_str(tmp);
                            self.emit(PrePoolItem::Action(Action::Enumerate));
                        }
                    }
                }
                let eq_op = if self.rules.swf_version >= 5 {
                    Action::Equals2
                } else {
                    Action::Equals
                };
                let has_break = contains_unscoped_break(body)
                    || loop_lbl
                        .as_deref()
                        .is_some_and(|k| contains_labeled_break(body, k, &self.rules));
                let head_lbl = self.alloc_label();
                let done_lbl = self.alloc_label();
                let drain_lbl = if has_break { self.alloc_label() } else { done_lbl };
                let after_lbl = if has_break { self.alloc_label() } else { done_lbl };

                self.emit(PrePoolItem::Label(head_lbl));
                self.emit(PrePoolItem::Action(Action::PushDuplicate));
                self.push_fixed(PushValue::Null);
                self.emit(PrePoolItem::Action(eq_op.clone()));
                self.emit(PrePoolItem::JumpIf(done_lbl));
                // Assign top-of-stack key to binding.
                match binding {
                    ForInBinding::Var { reg, name, .. } => {
                        if let Some(r) = reg {
                            self.bind_reg_var(&name.raw, *r);
                            self.emit(PrePoolItem::Action(Action::StoreRegister(*r)));
                            self.emit(PrePoolItem::Action(Action::Pop));
                        } else if let Some(r) = self.lookup_reg_var(&name.raw) {
                            self.emit(PrePoolItem::Action(Action::StoreRegister(r)));
                            self.emit(PrePoolItem::Action(Action::Pop));
                        } else {
                            self.push_str(name.raw.clone());
                            self.emit(PrePoolItem::Action(Action::StackSwap));
                            self.emit_define_local_or_set_var();
                        }
                    }
                    ForInBinding::Target(lhs) => match lhs {
                        Expr::Ident(id) => {
                            if let Some(r) = self.lookup_reg_var(&id.raw) {
                                self.emit(PrePoolItem::Action(Action::StoreRegister(r)));
                                self.emit(PrePoolItem::Action(Action::Pop));
                            } else {
                                self.push_str(id.raw.clone());
                                self.emit(PrePoolItem::Action(Action::StackSwap));
                                self.emit(PrePoolItem::Action(Action::SetVariable));
                            }
                        }
                        Expr::Register(r) => {
                            self.emit(PrePoolItem::Action(Action::StoreRegister(*r)));
                            self.emit(PrePoolItem::Action(Action::Pop));
                        }
                        Expr::Member { object: obj, property } => {
                            let tmp = self.alloc_temp_var("forin_k");
                            self.push_str(tmp.clone());
                            self.emit(PrePoolItem::Action(Action::StackSwap));
                            self.emit_define_local_or_set_var();
                            self.emit_expr(obj)?;
                            self.push_str(property.raw.clone());
                            self.push_str(tmp);
                            self.emit(PrePoolItem::Action(Action::GetVariable));
                            self.emit(PrePoolItem::Action(Action::SetMember));
                        }
                        Expr::Index { object: obj, index } => {
                            let tmp = self.alloc_temp_var("forin_k");
                            self.push_str(tmp.clone());
                            self.emit(PrePoolItem::Action(Action::StackSwap));
                            self.emit_define_local_or_set_var();
                            self.emit_expr(obj)?;
                            self.emit_expr(index)?;
                            self.push_str(tmp);
                            self.emit(PrePoolItem::Action(Action::GetVariable));
                            self.emit(PrePoolItem::Action(Action::SetMember));
                        }
                        _ => {
                            self.emit(PrePoolItem::Action(Action::Pop));
                        }
                    },
                }
                self.loops.push(LoopLabels {
                    label: loop_lbl,
                    break_lbl: drain_lbl,
                    continue_lbl: Some(head_lbl),
                    is_unlabeled_break_target: true,
                    is_for_in: true,
                });
                self.emit_stmt(body)?;
                self.loops.pop();
                self.emit(PrePoolItem::Jump(head_lbl));
                self.emit(PrePoolItem::Label(done_lbl));
                self.emit(PrePoolItem::Action(Action::Pop)); // pop Null sentinel
                if has_break {
                    self.emit(PrePoolItem::Jump(after_lbl));
                    // Drain any unconsumed keys plus the bottom Null sentinel on `break`.
                    self.emit(PrePoolItem::Label(drain_lbl));
                    self.push_fixed(PushValue::Null);
                    self.emit(PrePoolItem::Action(eq_op));
                    self.emit(PrePoolItem::Action(Action::Not));
                    self.emit(PrePoolItem::JumpIf(drain_lbl));
                    self.emit(PrePoolItem::Label(after_lbl));
                }
            }
            Stmt::Switch {
                discriminant,
                cases,
            } => {
                let sw_lbl = self.pending_stmt_label.take();
                let exit_lbl = self.alloc_label();
                let mut case_labels = Vec::with_capacity(cases.len());
                let mut default_lbl = None;
                for c in cases {
                    let lbl = self.alloc_label();
                    if c.test.is_none() {
                        default_lbl = Some(lbl);
                    }
                    case_labels.push(lbl);
                }

                if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                    let sw_tmp = self.alloc_temp_var("sw");
                    self.push_str(sw_tmp.clone());
                    self.emit_expr(discriminant)?;
                    self.emit(PrePoolItem::Action(Action::SetVariable));
                    for (c, &lbl) in cases.iter().zip(&case_labels) {
                        if let Some(ref test_expr) = c.test {
                            self.push_str(sw_tmp.clone());
                            self.emit(PrePoolItem::Action(Action::GetVariable));
                            self.emit_expr(test_expr)?;
                            self.emit(PrePoolItem::Action(Action::Equals));
                            self.emit(PrePoolItem::JumpIf(lbl));
                        }
                    }
                    self.emit(PrePoolItem::Jump(default_lbl.unwrap_or(exit_lbl)));
                } else {
                    // Keep discriminant on stack, test each case via PushDuplicate + StrictEquals (SWF 6+)
                    // or Equals2 (SWF 5); clean pop before jumping into case or exit.
                    self.emit_expr(discriminant)?;
                    let cmp_op = if self.rules.swf_version >= 6 {
                        Action::StrictEquals
                    } else {
                        Action::Equals2
                    };

                    for (c, &lbl) in cases.iter().zip(&case_labels) {
                        if let Some(ref test_expr) = c.test {
                            let match_pop = self.alloc_label();
                            let next_test = self.alloc_label();
                            self.emit(PrePoolItem::Action(Action::PushDuplicate));
                            self.emit_expr(test_expr)?;
                            self.emit(PrePoolItem::Action(cmp_op.clone()));
                            self.emit(PrePoolItem::JumpIf(match_pop));
                            self.emit(PrePoolItem::Jump(next_test));
                            self.emit(PrePoolItem::Label(match_pop));
                            self.emit(PrePoolItem::Action(Action::Pop));
                            self.emit(PrePoolItem::Jump(lbl));
                            self.emit(PrePoolItem::Label(next_test));
                        }
                    }
                    // No case matched: pop discriminant and jump to default or exit.
                    self.emit(PrePoolItem::Action(Action::Pop));
                    self.emit(PrePoolItem::Jump(default_lbl.unwrap_or(exit_lbl)));
                }

                self.loops.push(LoopLabels {
                    label: sw_lbl,
                    break_lbl: exit_lbl,
                    continue_lbl: None,
                    is_unlabeled_break_target: true,
                    is_for_in: false,
                });
                for (c, &lbl) in cases.iter().zip(&case_labels) {
                    self.emit(PrePoolItem::Label(lbl));
                    for s in &c.body {
                        self.emit_stmt(s)?;
                    }
                }
                self.loops.pop();
                self.emit(PrePoolItem::Label(exit_lbl));
            }
            Stmt::Labeled { label, stmt } => {
                let key = self.rules.fold_ident_key(&label.raw);
                if matches!(
                    stmt.as_ref(),
                    Stmt::While { .. }
                        | Stmt::DoWhile { .. }
                        | Stmt::For { .. }
                        | Stmt::ForIn { .. }
                        | Stmt::Switch { .. }
                ) {
                    self.pending_stmt_label = Some(key);
                    self.emit_stmt(stmt)?;
                } else {
                    let exit_lbl = self.alloc_label();
                    self.loops.push(LoopLabels {
                        label: Some(key),
                        break_lbl: exit_lbl,
                        continue_lbl: None,
                        is_unlabeled_break_target: false,
                        is_for_in: false,
                    });
                    self.emit_stmt(stmt)?;
                    self.loops.pop();
                    self.emit(PrePoolItem::Label(exit_lbl));
                }
            }
            Stmt::Break => {
                let target_idx = self
                    .loops
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(idx, l)| l.is_unlabeled_break_target.then_some(idx))
                    .ok_or_else(|| As2DialectError::Compile {
                        span: None,
                        message: "`break` outside of loop or switch".to_owned(),
                    })?;
                let lbl = self.loops[target_idx].break_lbl;
                self.drain_for_in_loops_above(target_idx);
                self.inline_finallys_above_loop_depth(target_idx)?;
                self.emit(PrePoolItem::Jump(lbl));
            }
            Stmt::BreakLabel(target_ident) => {
                let key = self.rules.fold_ident_key(&target_ident.raw);
                let target_idx = self
                    .loops
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(idx, l)| (l.label.as_deref() == Some(key.as_slice())).then_some(idx))
                    .ok_or_else(|| As2DialectError::Compile {
                        span: Some(target_ident.span),
                        message: format!("undefined break label `{}`", target_ident.as_str()),
                    })?;
                let lbl = self.loops[target_idx].break_lbl;
                self.drain_for_in_loops_above(target_idx);
                self.inline_finallys_above_loop_depth(target_idx)?;
                self.emit(PrePoolItem::Jump(lbl));
            }
            Stmt::Continue => {
                let (target_idx, lbl) = self
                    .loops
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(idx, l)| l.continue_lbl.map(|c| (idx, c)))
                    .ok_or_else(|| As2DialectError::Compile {
                        span: None,
                        message: "`continue` outside of loop".to_owned(),
                    })?;
                self.drain_for_in_loops_above(target_idx);
                self.inline_finallys_above_loop_depth(target_idx)?;
                self.emit(PrePoolItem::Jump(lbl));
            }
            Stmt::ContinueLabel(target_ident) => {
                let key = self.rules.fold_ident_key(&target_ident.raw);
                let (target_idx, lbl) = self
                    .loops
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(idx, l)| {
                        (l.label.as_deref() == Some(key.as_slice()))
                            .then_some(l.continue_lbl)
                            .flatten()
                            .map(|c| (idx, c))
                    })
                    .ok_or_else(|| As2DialectError::Compile {
                        span: Some(target_ident.span),
                        message: format!(
                            "undefined or non-loop continue label `{}`",
                            target_ident.as_str()
                        ),
                    })?;
                self.drain_for_in_loops_above(target_idx);
                self.inline_finallys_above_loop_depth(target_idx)?;
                self.emit(PrePoolItem::Jump(lbl));
            }
            Stmt::Return(val) => {
                let pending_finallys = self.collect_all_active_finallys();
                if pending_finallys.is_empty() {
                    match val {
                        Some(e) => self.emit_expr(e)?,
                        None => self.push_fixed(PushValue::Undefined),
                    }
                    self.emit(PrePoolItem::Action(Action::Return));
                } else {
                    match val {
                        Some(e) => {
                            let ret_tmp = self.alloc_temp_var("ret_val");
                            self.push_str(ret_tmp.clone());
                            self.emit_expr(e)?;
                            self.emit_define_local_or_set_var();
                            self.emit_inlined_finallys(&pending_finallys)?;
                            self.push_str(ret_tmp);
                            self.emit(PrePoolItem::Action(Action::GetVariable));
                            self.emit(PrePoolItem::Action(Action::Return));
                        }
                        None => {
                            self.emit_inlined_finallys(&pending_finallys)?;
                            self.push_fixed(PushValue::Undefined);
                            self.emit(PrePoolItem::Action(Action::Return));
                        }
                    }
                }
            }
            Stmt::Throw(e) => {
                self.emit_expr(e)?;
                self.emit(PrePoolItem::Action(Action::Throw));
            }
            Stmt::Try {
                try_body,
                catch_clause,
                finally_body,
            } => {
                let block_id = self.alloc_block_id();
                let after_catch_lbl = if catch_clause.is_some() {
                    Some(self.alloc_label())
                } else {
                    None
                };
                let catch_target = match catch_clause {
                    Some(cc) => match cc.reg {
                        Some(r) => TryCatchTarget::Register(r),
                        None => TryCatchTarget::Variable(cc.name.raw.clone()),
                    },
                    None => TryCatchTarget::Variable(Avm1String::empty()),
                };
                self.emit(PrePoolItem::BlockHeader {
                    id: block_id,
                    kind: BlockHeaderKind::Try(TryHeader {
                        reserved_flags: 0,
                        has_catch: catch_clause.is_some(),
                        has_finally: finally_body.is_some(),
                        try_size: 0,
                        catch_size: 0,
                        finally_size: 0,
                        catch_target,
                    }),
                });
                let pushed_finally = if let Some(fin) = finally_body {
                    if !fin.is_empty() {
                        let depth = self.loops.len();
                        if let Some(sc) = self.scopes.last_mut() {
                            sc.active_finallys.push((depth, fin.clone()));
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                for s in try_body {
                    self.emit_stmt(s)?;
                }
                if let Some(lbl) = after_catch_lbl {
                    self.emit(PrePoolItem::Jump(lbl));
                }
                self.emit(PrePoolItem::BlockMark {
                    id: block_id,
                    part: BlockPart::TryEnd,
                });
                if let Some(cc) = catch_clause {
                    if let Some(r) = cc.reg {
                        self.bind_reg_var(&cc.name.raw, r);
                    }
                    for s in &cc.body {
                        self.emit_stmt(s)?;
                    }
                }
                if pushed_finally {
                    if let Some(sc) = self.scopes.last_mut() {
                        sc.active_finallys.pop();
                    }
                }
                self.emit(PrePoolItem::BlockMark {
                    id: block_id,
                    part: BlockPart::CatchEnd,
                });
                if let Some(lbl) = after_catch_lbl {
                    self.emit(PrePoolItem::Label(lbl));
                }
                if let Some(fin) = finally_body {
                    for s in fin {
                        self.emit_stmt(s)?;
                    }
                }
                self.emit(PrePoolItem::BlockMark {
                    id: block_id,
                    part: BlockPart::BodyEnd,
                });
            }
            Stmt::With { object, body } => {
                self.emit_expr(object)?;
                let block_id = self.alloc_block_id();
                self.emit(PrePoolItem::BlockHeader {
                    id: block_id,
                    kind: BlockHeaderKind::With,
                });
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.emit(PrePoolItem::BlockMark {
                    id: block_id,
                    part: BlockPart::BodyEnd,
                });
            }
            Stmt::TellTarget { target, body } => {
                if let Expr::String(s) = target {
                    self.emit(PrePoolItem::Action(Action::SetTarget(s.clone())));
                } else {
                    self.emit_expr(target)?;
                    self.emit(PrePoolItem::Action(Action::SetTarget2));
                }
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.emit(PrePoolItem::Action(Action::SetTarget(Avm1String::empty())));
            }
            Stmt::IfFrameLoaded { frame, body } => {
                // Indestructible `skip_count: 1` lowering:
                // - When `frame` IS loaded: WaitForFrame does NOT skip -> executes `Jump(loaded_lbl)` -> runs `body`.
                // - When `frame` is NOT loaded: WaitForFrame skips 1 action (`Jump(loaded_lbl)`) -> executes `Jump(skip_lbl)`.
                // 100% invariant under ConstantPool push coalescing, JumpIf relaxation, Trampoline Islands, and >255 body actions!
                let loaded_lbl = self.alloc_label();
                let skip_lbl = self.alloc_label();
                if let Expr::Number(NumberLit::Int(f)) = frame {
                    if let Ok(u) = u16::try_from(*f) {
                        self.emit(PrePoolItem::Action(Action::WaitForFrame {
                            frame: u.saturating_sub(1),
                            skip_count: 1,
                        }));
                    } else {
                        self.emit_expr(frame)?;
                        self.emit(PrePoolItem::Action(Action::WaitForFrame2 { skip_count: 1 }));
                    }
                } else {
                    self.emit_expr(frame)?;
                    self.emit(PrePoolItem::Action(Action::WaitForFrame2 { skip_count: 1 }));
                }
                self.emit(PrePoolItem::Jump(loaded_lbl));
                self.emit(PrePoolItem::Jump(skip_lbl));
                self.emit(PrePoolItem::Label(loaded_lbl));
                for s in body {
                    self.emit_stmt(s)?;
                }
                self.emit(PrePoolItem::Label(skip_lbl));
            }
            Stmt::RawActions(block) => {
                self.emit_raw_actions(block)?;
            }
        }
        Ok(())
    }

    fn emit_var_decl(&mut self, d: &VarDeclarator) -> Result<(), As2DialectError> {
        let effective_reg = d.reg.or_else(|| self.lookup_reg_var(&d.name.raw));
        if let Some(r) = effective_reg {
            let key = self.rules.fold_ident_key(&d.name.raw);
            if let Some(sc) = self.scopes.last() {
                if let Some(preload_key) = sc.preload_regs.get(&r) {
                    if preload_key != &key {
                        return Err(As2DialectError::Compile {
                            span: Some(d.name.span),
                            message: format!(
                                "@reg({r}) on `{}` collides with preloaded implicit register r:{r}",
                                d.name.as_str()
                            ),
                        });
                    }
                }
            }
            self.bind_reg_var(&d.name.raw, r);
            if let Some(ref init) = d.init {
                self.emit_expr(init)?;
                self.emit(PrePoolItem::Action(Action::StoreRegister(r)));
                self.emit(PrePoolItem::Action(Action::Pop));
            }
            return Ok(());
        }
        match &d.init {
            Some(init) => {
                self.push_str(d.name.raw.clone());
                self.emit_expr(init)?;
                self.emit_define_local_or_set_var();
            }
            None => {
                self.push_str(d.name.raw.clone());
                self.emit_define_local2_or_set_undef();
            }
        }
        Ok(())
    }

    fn emit_fn_decl(&mut self, decl: &FnDecl, as_expr: bool) -> Result<(), As2DialectError> {
        let block_id = self.alloc_block_id();
        let fn_name = if as_expr {
            Avm1String::empty()
        } else {
            decl.name
                .as_ref()
                .map(|i| i.raw.clone())
                .unwrap_or_else(Avm1String::empty)
        };

        let body_max_reg = max_register_in_stmts(&decl.body);
        if self.rules.swf_version < 7
            && (decl.fn2.is_some()
                || decl.params.iter().any(|p| p.reg.is_some())
                || body_max_reg.is_some_and(|r| r >= 4))
        {
            return Err(As2DialectError::Compile {
                span: Some(decl.span),
                message: format!(
                    "DefineFunction2 (@fn2 / @reg >= 4) requires SWF >= 7, but target is SWF {}",
                    self.rules.swf_version
                ),
            });
        }
        let use_fn2 = decl.fn2.is_some()
            || decl.params.iter().any(|p| p.reg.is_some())
            || (self.rules.swf_version >= 7 && body_max_reg.is_some_and(|r| r >= 4));

        let mut analysis = FnBodyAnalysis::default();
        analyze_fn_body(&decl.body, &self.rules, false, &mut analysis);
        let named_expr_self = if as_expr {
            decl.name.as_ref().and_then(|n| {
                let key = self.rules.fold_ident_key(&n.raw);
                (analysis.own_idents.contains(&key) || analysis.captured_by_inner.contains(&key))
                    .then(|| (n.raw.clone(), key))
            })
        } else {
            None
        };

        let mut child_scope = FnScope::default();
        let mut captured_reg_params: Vec<(Avm1String, u8)> = Vec::new();

        if use_fn2 {
            let (mut flags, explicit_regs) = match &decl.fn2 {
                Some(ann) => (ann.to_flags(), ann.regs),
                None => (Function2Flags::default(), 0),
            };
            if (analysis.uses_this && !flags.preload_this)
                || (analysis.captured_by_inner.contains(b"this".as_slice()))
            {
                flags.suppress_this = false;
            }
            if (analysis.uses_arguments && !flags.preload_arguments)
                || named_expr_self.is_some()
            {
                flags.suppress_arguments = false;
            }
            if analysis.uses_super && !flags.preload_super {
                flags.suppress_super = false;
            }

            let mut max_reg: u8 = explicit_regs;
            let mut occupied = [false; 256];
            occupied[0] = true;
            for (r, iv) in flags.preload_bindings() {
                let key = self
                    .rules
                    .fold_ident_key(&Avm1String::from_utf8(iv.as_str()));
                occupied[usize::from(r)] = true;
                child_scope.preload_regs.insert(r, key.clone());
                child_scope.reg_vars.insert(key, r);
                max_reg = max_reg.max(r.saturating_add(1));
            }
            mark_explicit_registers_in_stmts(&decl.body, &mut occupied);

            let mut param_keys: FxHashSet<Vec<u8>> = FxHashSet::default();
            let mut fn2_params = Vec::with_capacity(decl.params.len());
            for p in &decl.params {
                let r = p.reg.unwrap_or(0);
                if r == 255 {
                    return Err(As2DialectError::Compile {
                        span: Some(decl.span),
                        message: "@reg(255) exceeds DefineFunction2 maximum local register index 254 (register_count is u8 <= 255)".to_owned(),
                    });
                }
                let pkey = self.rules.fold_ident_key(&p.name.raw);
                param_keys.insert(pkey.clone());
                if r != 0 {
                    if let Some(preload_key) = child_scope.preload_regs.get(&r) {
                        if preload_key != &pkey {
                            return Err(As2DialectError::Compile {
                                span: Some(p.name.span),
                                message: format!(
                                    "parameter `{}` @reg({r}) collides with preloaded implicit register r:{r}",
                                    p.name.as_str()
                                ),
                            });
                        }
                    }
                    occupied[usize::from(r)] = true;
                    max_reg = max_reg.max(r + 1);
                    child_scope.reg_vars.insert(pkey.clone(), r);
                    if analysis.captured_by_inner.contains(&pkey)
                        && !analysis.local_defined_keys.contains(&pkey)
                    {
                        captured_reg_params.push((p.name.raw.clone(), r));
                    }
                }
                fn2_params.push(Function2Param {
                    register: r,
                    name: p.name.raw.clone(),
                });
            }
            if let Some(mr) = body_max_reg {
                if mr == 255 {
                    return Err(As2DialectError::Compile {
                        span: Some(decl.span),
                        message: "@reg(255) exceeds DefineFunction2 maximum local register index 254 (register_count is u8 <= 255)".to_owned(),
                    });
                }
                max_reg = max_reg.max(mr + 1);
            }

            if decl.fn2.is_some() && !analysis.has_dynamic_scope {
                for vkey in &analysis.unannotated_var_order {
                    if child_scope.reg_vars.contains_key(vkey)
                        || param_keys.contains(vkey)
                        || analysis.captured_by_inner.contains(vkey)
                        || named_expr_self.as_ref().is_some_and(|(_, sk)| sk == vkey)
                    {
                        continue;
                    }
                    if let Some(free_r) = (1u8..=254u8).find(|&cand| !occupied[usize::from(cand)]) {
                        occupied[usize::from(free_r)] = true;
                        child_scope.reg_vars.insert(vkey.clone(), free_r);
                        max_reg = max_reg.max(free_r + 1);
                    }
                }
            }

            child_scope.is_fn2 = true;
            child_scope.register_count = max_reg;

            self.emit(PrePoolItem::BlockHeader {
                id: block_id,
                kind: BlockHeaderKind::DefineFunction2(DefineFunction2Header {
                    name: fn_name,
                    register_count: max_reg,
                    flags,
                    params: fn2_params,
                    code_size: 0,
                }),
            });
        } else {
            self.emit(PrePoolItem::BlockHeader {
                id: block_id,
                kind: BlockHeaderKind::DefineFunction {
                    name: fn_name,
                    params: decl.params.iter().map(|p| p.name.raw.clone()).collect(),
                },
            });
        }

        self.scopes.push(child_scope);
        let saved_loops = std::mem::take(&mut self.loops);
        if let Some((self_raw, _)) = named_expr_self {
            self.push_str(self_raw);
            let args_str = Avm1String::from_utf8("arguments");
            if let Some(r) = self.lookup_reg_var(&args_str) {
                self.push_fixed(PushValue::Register(r));
            } else {
                self.push_str(args_str);
                self.emit(PrePoolItem::Action(Action::GetVariable));
            }
            self.push_str(Avm1String::from_utf8("callee"));
            self.emit(PrePoolItem::Action(Action::GetMember));
            self.emit_define_local_or_set_var();
        }
        for (pname, preg) in captured_reg_params {
            self.push_str(pname);
            self.push_fixed(PushValue::Register(preg));
            self.emit_define_local_or_set_var();
        }
        for s in &decl.body {
            self.emit_stmt(s)?;
        }
        self.loops = saved_loops;
        self.scopes.pop();

        self.emit(PrePoolItem::BlockMark {
            id: block_id,
            part: BlockPart::BodyEnd,
        });
        Ok(())
    }

    fn emit_raw_actions(&mut self, block: &RawActionsBlock) -> Result<(), As2DialectError> {
        let mut label_map: FxHashMap<String, u32> = FxHashMap::default();
        self.emit_raw_items(&block.items, &mut label_map)
    }

    fn emit_raw_items(
        &mut self,
        items: &[RawActionItem],
        label_map: &mut FxHashMap<String, u32>,
    ) -> Result<(), As2DialectError> {
        let get_label = |name: &str, cg: &mut Self, map: &mut FxHashMap<String, u32>| -> u32 {
            if let Some(&id) = map.get(name) {
                id
            } else {
                let id = cg.alloc_label();
                map.insert(name.to_owned(), id);
                id
            }
        };

        for item in items {
            match item {
                RawActionItem::Label(name) => {
                    let id = get_label(name, self, label_map);
                    self.emit(PrePoolItem::Label(id));
                }
                RawActionItem::Simple(name) => {
                    let act = parse_simple_action_mnemonic(name).ok_or_else(|| {
                        As2DialectError::Compile {
                            span: None,
                            message: format!("unknown raw_actions instruction `{name}`"),
                        }
                    })?;
                    self.emit(PrePoolItem::Action(act));
                }
                RawActionItem::Push(vals) => {
                    let mut grp = Vec::with_capacity(vals.len());
                    for v in vals {
                        let sp = match v {
                            RawPushOperand::String(s) => SymPush::PoolableString(s.clone()),
                            RawPushOperand::Float32(b) => SymPush::Fixed(PushValue::Float(*b)),
                            RawPushOperand::Null => SymPush::Fixed(PushValue::Null),
                            RawPushOperand::Undefined => SymPush::Fixed(PushValue::Undefined),
                            RawPushOperand::Register(r) => SymPush::Fixed(PushValue::Register(*r)),
                            RawPushOperand::Boolean(b) => SymPush::Fixed(PushValue::Boolean(*b)),
                            RawPushOperand::Double(b) => SymPush::Fixed(PushValue::Double(*b)),
                            RawPushOperand::Int(i) => SymPush::Fixed(PushValue::Int(*i)),
                            RawPushOperand::Constant8(i) => {
                                SymPush::Fixed(PushValue::Constant8(*i))
                            }
                            RawPushOperand::Constant16(i) => {
                                SymPush::Fixed(PushValue::Constant16(*i))
                            }
                        };
                        grp.push(sp);
                    }
                    self.emit(PrePoolItem::PushGroup(grp));
                }
                RawActionItem::Jump(lbl) => {
                    let id = get_label(lbl, self, label_map);
                    self.emit(PrePoolItem::Jump(id));
                }
                RawActionItem::If(lbl) => {
                    let id = get_label(lbl, self, label_map);
                    self.emit(PrePoolItem::JumpIf(id));
                }
                RawActionItem::StoreRegister(r) => {
                    self.emit(PrePoolItem::Action(Action::StoreRegister(*r)));
                }
                RawActionItem::GotoFrame(f) => {
                    self.emit(PrePoolItem::Action(Action::GotoFrame(*f)));
                }
                RawActionItem::GetUrl { url, target } => {
                    self.emit(PrePoolItem::Action(Action::GetUrl {
                        url: url.clone(),
                        target: target.clone(),
                    }));
                }
                RawActionItem::GetUrl2(f) => {
                    self.emit(PrePoolItem::Action(Action::GetUrl2(GetUrl2Flags(*f))));
                }
                RawActionItem::WaitForFrame { frame, skip_count } => {
                    self.emit(PrePoolItem::Action(Action::WaitForFrame {
                        frame: *frame,
                        skip_count: *skip_count,
                    }));
                }
                RawActionItem::WaitForFrame2(skip) => {
                    self.emit(PrePoolItem::Action(Action::WaitForFrame2 {
                        skip_count: *skip,
                    }));
                }
                RawActionItem::SetTarget(t) => {
                    self.emit(PrePoolItem::Action(Action::SetTarget(t.clone())));
                }
                RawActionItem::GotoLabel(l) => {
                    self.emit(PrePoolItem::Action(Action::GotoLabel(l.clone())));
                }
                RawActionItem::GotoFrame2 { flags, scene_bias } => {
                    self.emit(PrePoolItem::Action(Action::GotoFrame2 {
                        flags: *flags,
                        scene_bias: *scene_bias,
                    }));
                }
                RawActionItem::StrictMode(m) => {
                    self.emit(PrePoolItem::Action(Action::StrictMode(*m)));
                }
                RawActionItem::ConstantPool(p) => {
                    self.emit(PrePoolItem::Action(Action::ConstantPool(p.clone())));
                }
                RawActionItem::With(body) => {
                    let bid = self.alloc_block_id();
                    self.emit(PrePoolItem::BlockHeader {
                        id: bid,
                        kind: BlockHeaderKind::With,
                    });
                    // Share enclosing function's label_map so branches across `With` boundaries resolve!
                    self.emit_raw_items(body, label_map)?;
                    self.emit(PrePoolItem::BlockMark {
                        id: bid,
                        part: BlockPart::BodyEnd,
                    });
                }
                RawActionItem::DefineFunction { name, params, body } => {
                    let bid = self.alloc_block_id();
                    self.emit(PrePoolItem::BlockHeader {
                        id: bid,
                        kind: BlockHeaderKind::DefineFunction {
                            name: name.clone(),
                            params: params.clone(),
                        },
                    });
                    let mut inner_labels = FxHashMap::default();
                    self.emit_raw_items(body, &mut inner_labels)?;
                    self.emit(PrePoolItem::BlockMark {
                        id: bid,
                        part: BlockPart::BodyEnd,
                    });
                }
                RawActionItem::DefineFunction2 {
                    name,
                    register_count,
                    flags,
                    params,
                    body,
                } => {
                    let bid = self.alloc_block_id();
                    self.emit(PrePoolItem::BlockHeader {
                        id: bid,
                        kind: BlockHeaderKind::DefineFunction2(DefineFunction2Header {
                            name: name.clone(),
                            register_count: *register_count,
                            flags: Function2Flags::from_raw(*flags),
                            params: params
                                .iter()
                                .map(|(r, p)| Function2Param {
                                    register: *r,
                                    name: p.clone(),
                                })
                                .collect(),
                            code_size: 0,
                        }),
                    });
                    let mut inner_labels = FxHashMap::default();
                    self.emit_raw_items(body, &mut inner_labels)?;
                    self.emit(PrePoolItem::BlockMark {
                        id: bid,
                        part: BlockPart::BodyEnd,
                    });
                }
                RawActionItem::Try {
                    reserved_flags,
                    catch_target,
                    try_body,
                    catch_body,
                    finally_body,
                } => {
                    let bid = self.alloc_block_id();
                    self.emit(PrePoolItem::BlockHeader {
                        id: bid,
                        kind: BlockHeaderKind::Try(TryHeader {
                            reserved_flags: *reserved_flags,
                            has_catch: catch_body.is_some(),
                            has_finally: finally_body.is_some(),
                            try_size: 0,
                            catch_size: 0,
                            finally_size: 0,
                            catch_target: catch_target.clone(),
                        }),
                    });
                    // Share enclosing function's label_map so branches across `Try` blocks resolve!
                    self.emit_raw_items(try_body, label_map)?;
                    self.emit(PrePoolItem::BlockMark {
                        id: bid,
                        part: BlockPart::TryEnd,
                    });
                    if let Some(cb) = catch_body {
                        self.emit_raw_items(cb, label_map)?;
                    }
                    self.emit(PrePoolItem::BlockMark {
                        id: bid,
                        part: BlockPart::CatchEnd,
                    });
                    if let Some(fb) = finally_body {
                        self.emit_raw_items(fb, label_map)?;
                    }
                    self.emit(PrePoolItem::BlockMark {
                        id: bid,
                        part: BlockPart::BodyEnd,
                    });
                }
                RawActionItem::RawOp { opcode, payload } => {
                    self.emit(PrePoolItem::Action(Action::Unknown {
                        opcode: *opcode,
                        payload: std::sync::Arc::from(payload.as_slice()),
                    }));
                }
            }
        }
        Ok(())
    }

    fn emit_expr_stmt(&mut self, expr: &Expr) -> Result<(), As2DialectError> {
        match expr {
            Expr::Assign { op, lhs, rhs } => {
                self.emit_assign_target(lhs, rhs, *op, false)?;
                Ok(())
            }
            Expr::Update { op, prefix, target } => {
                self.emit_update_target(target, *op, *prefix, false)
            }
            Expr::Seq(items) => {
                for it in items {
                    self.emit_expr_stmt(it)?;
                }
                Ok(())
            }
            Expr::Call { callee, args } => {
                if self.try_emit_void_builtin_call(callee, args)? {
                    return Ok(());
                }
                self.emit_expr(expr)?;
                self.emit(PrePoolItem::Action(Action::Pop));
                Ok(())
            }
            Expr::RawActions(block) => self.emit_raw_actions(block),
            _ => {
                self.emit_expr(expr)?;
                self.emit(PrePoolItem::Action(Action::Pop));
                Ok(())
            }
        }
    }

    fn concat_str_op(&self) -> Action {
        if self.rules.swf_version >= 5 {
            Action::Add2
        } else {
            Action::StringAdd
        }
    }

    fn emit_string_value(&mut self, s: &Avm1String) {
        const MAX_INLINE_CHUNK: usize = 32_768;
        if !s.contains_interior_nul() && s.byte_len() <= MAX_INLINE_CHUNK {
            self.push_str(s.clone());
            return;
        }
        let raw = s.raw_bytes();
        let mut emitted_any = false;
        let concat = self.concat_str_op();
        let mut parts = raw.split(|&b| b == 0).peekable();
        while let Some(seg) = parts.next() {
            let has_more = parts.peek().is_some();
            if seg.is_empty() {
                if !emitted_any && !has_more {
                    self.push_str(Avm1String::empty());
                    emitted_any = true;
                }
            } else {
                let mut pos = 0usize;
                while pos < seg.len() {
                    let mut end = (pos + MAX_INLINE_CHUNK).min(seg.len());
                    if end < seg.len() {
                        if let Ok(seg_str) = std::str::from_utf8(seg) {
                            while end > pos && !seg_str.is_char_boundary(end) {
                                end -= 1;
                            }
                            if end == pos {
                                end = (pos + MAX_INLINE_CHUNK).min(seg.len());
                            }
                        }
                    }
                    self.push_str(Avm1String::from_raw_bytes(&seg[pos..end]));
                    if emitted_any {
                        self.emit(PrePoolItem::Action(concat.clone()));
                    } else {
                        emitted_any = true;
                    }
                    pos = end;
                }
            }
            if has_more {
                self.push_fixed(PushValue::Int(0));
                self.emit(PrePoolItem::Action(Action::AsciiToChar));
                if emitted_any {
                    self.emit(PrePoolItem::Action(concat.clone()));
                } else {
                    emitted_any = true;
                }
            }
        }
    }

    fn collect_all_active_finallys(&self) -> Vec<Vec<Stmt>> {
        let Some(sc) = self.scopes.last() else {
            return Vec::new();
        };
        if sc.inlining_finally || sc.active_finallys.is_empty() {
            return Vec::new();
        }
        sc.active_finallys
            .iter()
            .rev()
            .map(|(_, body)| body.clone())
            .collect()
    }

    fn inline_finallys_above_loop_depth(&mut self, target_loop_idx: usize) -> Result<(), As2DialectError> {
        let pending: Vec<Vec<Stmt>> = match self.scopes.last() {
            Some(sc) if !sc.inlining_finally => sc
                .active_finallys
                .iter()
                .rev()
                .filter(|(depth, _)| *depth > target_loop_idx)
                .map(|(_, body)| body.clone())
                .collect(),
            _ => Vec::new(),
        };
        if !pending.is_empty() {
            self.emit_inlined_finallys(&pending)?;
        }
        Ok(())
    }

    fn emit_inlined_finallys(&mut self, bodies: &[Vec<Stmt>]) -> Result<(), As2DialectError> {
        if let Some(sc) = self.scopes.last_mut() {
            sc.inlining_finally = true;
        }
        let res = (|| -> Result<(), As2DialectError> {
            for fin in bodies {
                for s in fin {
                    self.emit_stmt(s)?;
                }
            }
            Ok(())
        })();
        if let Some(sc) = self.scopes.last_mut() {
            sc.inlining_finally = false;
        }
        res
    }

    fn canon_void_builtin(&self, raw: &str) -> Option<&'static str> {
        const VOID_BUILTINS: &[&str] = &[
            "play",
            "stop",
            "nextFrame",
            "prevFrame",
            "toggleHighQuality",
            "stopAllSounds",
            "stopDrag",
            "startDrag",
            "trace",
            "gotoAndStop",
            "gotoAndPlay",
            "__gotoFrame2",
            "getURL",
            "loadMovie",
            "loadMovieNum",
            "unloadMovie",
            "unloadMovieNum",
            "loadVariables",
            "loadVariablesNum",
            "fscommand",
            "print",
            "printNum",
            "printAsBitmap",
            "printAsBitmapNum",
            "duplicateMovieClip",
            "removeMovieClip",
            "setProperty",
            "call",
            "__extends",
            "__implements",
            "__setTarget",
        ];
        if self.rules.swf_version >= 7 {
            VOID_BUILTINS.iter().copied().find(|&n| n == raw)
        } else {
            VOID_BUILTINS
                .iter()
                .copied()
                .find(|&n| n.eq_ignore_ascii_case(raw))
        }
    }

    fn canon_value_builtin(&self, raw: &str) -> Option<&'static str> {
        const VALUE_BUILTINS: &[&str] = &[
            "Number",
            "String",
            "int",
            "length",
            "mbstrlen",
            "ord",
            "mbord",
            "chr",
            "mbchr",
            "eval",
            "random",
            "targetPath",
            "getTimer",
            "getVersion",
            "substring",
            "mbsubstring",
            "getProperty",
            "__cast",
        ];
        if self.rules.swf_version >= 7 {
            VALUE_BUILTINS.iter().copied().find(|&n| n == raw)
        } else {
            VALUE_BUILTINS
                .iter()
                .copied()
                .find(|&n| n.eq_ignore_ascii_case(raw))
        }
    }

    fn emit_level_target(&mut self, level_expr: &Expr) -> Result<(), As2DialectError> {
        if let Expr::Number(NumberLit::Int(n)) = level_expr {
            if *n >= 0 {
                self.push_str(Avm1String::from_utf8(&format!("_level{n}")));
                return Ok(());
            }
        }
        self.push_str(Avm1String::from_utf8("_level"));
        self.emit_expr(level_expr)?;
        let op = self.concat_str_op();
        self.emit(PrePoolItem::Action(op));
        Ok(())
    }

    fn parse_http_method_arg(arg: Option<&Expr>) -> u8 {
        match arg {
            Some(Expr::String(s)) if s.as_str().eq_ignore_ascii_case("GET") => 1,
            Some(Expr::String(s)) if s.as_str().eq_ignore_ascii_case("POST") => 2,
            _ => 0,
        }
    }

    fn emit_goto_single_frame(&mut self, frame_expr: &Expr, is_play: bool) -> Result<(), As2DialectError> {
        match frame_expr {
            Expr::Number(NumberLit::Int(n)) if *n >= 1 && *n <= 65536 => {
                self.emit(PrePoolItem::Action(Action::GotoFrame((*n - 1) as u16)));
                if is_play {
                    self.emit(PrePoolItem::Action(Action::Play));
                }
                return Ok(());
            }
            Expr::String(lbl) if !lbl.contains_interior_nul() => {
                self.emit(PrePoolItem::Action(Action::GotoLabel(lbl.clone())));
                if is_play {
                    self.emit(PrePoolItem::Action(Action::Play));
                }
                return Ok(());
            }
            _ => {}
        }
        self.emit_expr(frame_expr)?;
        self.emit(PrePoolItem::Action(Action::GotoFrame2 {
            flags: u8::from(is_play),
            scene_bias: None,
        }));
        Ok(())
    }

    fn try_emit_void_builtin_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
    ) -> Result<bool, As2DialectError> {
        let Expr::Ident(id) = callee else {
            return Ok(false);
        };
        let Some(canon) = self.canon_void_builtin(id.as_str()) else {
            return Ok(false);
        };
        match canon {
            "play" if args.is_empty() => {
                self.emit(PrePoolItem::Action(Action::Play));
                Ok(true)
            }
            "stop" if args.is_empty() => {
                self.emit(PrePoolItem::Action(Action::Stop));
                Ok(true)
            }
            "nextFrame" if args.is_empty() => {
                self.emit(PrePoolItem::Action(Action::NextFrame));
                Ok(true)
            }
            "prevFrame" if args.is_empty() => {
                self.emit(PrePoolItem::Action(Action::PrevFrame));
                Ok(true)
            }
            "toggleHighQuality" if args.is_empty() => {
                self.emit(PrePoolItem::Action(Action::ToggleQuality));
                Ok(true)
            }
            "stopAllSounds" if args.is_empty() => {
                self.emit(PrePoolItem::Action(Action::StopSounds));
                Ok(true)
            }
            "stopDrag" if args.is_empty() => {
                self.emit(PrePoolItem::Action(Action::EndDrag));
                Ok(true)
            }
            "startDrag" if args.len() == 1 || args.len() == 2 || args.len() == 6 => {
                if args.len() == 6 {
                    self.emit_expr(&args[2])?;
                    self.emit_expr(&args[3])?;
                    self.emit_expr(&args[4])?;
                    self.emit_expr(&args[5])?;
                    self.push_fixed(PushValue::Int(1));
                } else {
                    self.push_fixed(PushValue::Int(0));
                }
                if args.len() >= 2 {
                    self.emit_expr(&args[1])?;
                } else {
                    self.push_fixed(PushValue::Int(0));
                }
                self.emit_expr(&args[0])?;
                self.emit(PrePoolItem::Action(Action::StartDrag));
                Ok(true)
            }
            "trace" if args.len() == 1 => {
                self.emit_expr(&args[0])?;
                self.emit(PrePoolItem::Action(Action::Trace));
                Ok(true)
            }
            "__gotoFrame2" if args.len() == 3 => {
                self.emit_expr(&args[0])?;
                let bias = match &args[1] {
                    Expr::Number(NumberLit::Int(n)) if *n > 0 => u16::try_from(*n).ok(),
                    _ => None,
                };
                let is_play = matches!(&args[2], Expr::Bool(true) | Expr::Number(NumberLit::Int(1)));
                let mut flags = u8::from(is_play);
                if bias.is_some() {
                    flags |= 0x02;
                }
                self.emit(PrePoolItem::Action(Action::GotoFrame2 {
                    flags,
                    scene_bias: bias,
                }));
                Ok(true)
            }
            "gotoAndStop" | "gotoAndPlay" if !args.is_empty() && args.len() <= 2 => {
                let is_play = canon == "gotoAndPlay";
                if args.len() == 1 {
                    self.emit_goto_single_frame(&args[0], is_play)?;
                    return Ok(true);
                }
                // Standard AS1/AS2 2-argument form: `gotoAndPlay(sceneName:String, frame)`.
                if !matches!(&args[0], Expr::String(_)) {
                    return Err(As2DialectError::Compile {
                        span: None,
                        message: format!(
                            "2-argument `{canon}(scene, frame)` requires a string literal scene name as the 1st argument (use `__gotoFrame2(frame, bias, play)` for explicit numeric scene_bias)"
                        ),
                    });
                }
                self.emit_goto_single_frame(&args[1], is_play)?;
                Ok(true)
            }
            "getURL" if !args.is_empty() && args.len() <= 3 => {
                let method = Self::parse_http_method_arg(args.get(2));
                if method == 0 && args.len() <= 2 {
                    if let Expr::String(url) = &args[0] {
                        if !url.contains_interior_nul() {
                            let target_lit = match args.get(1) {
                                None => Some(Avm1String::empty()),
                                Some(Expr::String(t)) if !t.contains_interior_nul() => Some(t.clone()),
                                _ => None,
                            };
                            if let Some(target) = target_lit {
                                self.emit(PrePoolItem::Action(Action::GetUrl {
                                    url: url.clone(),
                                    target,
                                }));
                                return Ok(true);
                            }
                        }
                    }
                }
                self.emit_expr(&args[0])?;
                if let Some(t) = args.get(1) {
                    self.emit_expr(t)?;
                } else {
                    self.push_str(Avm1String::empty());
                }
                self.emit(PrePoolItem::Action(Action::GetUrl2(
                    GetUrl2Flags::from_parts(method, false, false),
                )));
                Ok(true)
            }
            "loadMovie" if args.len() == 2 || args.len() == 3 => {
                let method = Self::parse_http_method_arg(args.get(2));
                self.emit_expr(&args[0])?;
                self.emit_expr(&args[1])?;
                self.emit(PrePoolItem::Action(Action::GetUrl2(
                    GetUrl2Flags::from_parts(method, true, false),
                )));
                Ok(true)
            }
            "loadMovieNum" if args.len() == 2 || args.len() == 3 => {
                let method = Self::parse_http_method_arg(args.get(2));
                if method == 0 {
                    if let (Expr::String(url), Expr::Number(NumberLit::Int(lv))) =
                        (&args[0], &args[1])
                    {
                        if *lv >= 0 && !url.contains_interior_nul() {
                            self.emit(PrePoolItem::Action(Action::GetUrl {
                                url: url.clone(),
                                target: Avm1String::from_utf8(&format!("_level{lv}")),
                            }));
                            return Ok(true);
                        }
                    }
                }
                self.emit_expr(&args[0])?;
                self.emit_level_target(&args[1])?;
                self.emit(PrePoolItem::Action(Action::GetUrl2(
                    GetUrl2Flags::from_parts(method, false, false),
                )));
                Ok(true)
            }
            "unloadMovie" if args.len() == 1 => {
                self.push_str(Avm1String::empty());
                self.emit_expr(&args[0])?;
                self.emit(PrePoolItem::Action(Action::GetUrl2(
                    GetUrl2Flags::from_parts(0, true, false),
                )));
                Ok(true)
            }
            "unloadMovieNum" if args.len() == 1 => {
                if let Expr::Number(NumberLit::Int(lv)) = &args[0] {
                    if *lv >= 0 {
                        self.emit(PrePoolItem::Action(Action::GetUrl {
                            url: Avm1String::empty(),
                            target: Avm1String::from_utf8(&format!("_level{lv}")),
                        }));
                        return Ok(true);
                    }
                }
                self.push_str(Avm1String::empty());
                self.emit_level_target(&args[0])?;
                self.emit(PrePoolItem::Action(Action::GetUrl2(
                    GetUrl2Flags::from_parts(0, false, false),
                )));
                Ok(true)
            }
            "loadVariables" if args.len() == 2 || args.len() == 3 => {
                let method = Self::parse_http_method_arg(args.get(2));
                self.emit_expr(&args[0])?;
                self.emit_expr(&args[1])?;
                // MovieClip target + loadVariables => 0xC0 | method
                self.emit(PrePoolItem::Action(Action::GetUrl2(
                    GetUrl2Flags::from_parts(method, true, true),
                )));
                Ok(true)
            }
            "loadVariablesNum" if args.len() == 2 || args.len() == 3 => {
                let method = Self::parse_http_method_arg(args.get(2));
                self.emit_expr(&args[0])?;
                self.emit_level_target(&args[1])?;
                // Level target + loadVariables => 0x80 | method
                self.emit(PrePoolItem::Action(Action::GetUrl2(
                    GetUrl2Flags::from_parts(method, false, true),
                )));
                Ok(true)
            }
            "fscommand" if args.len() == 1 || args.len() == 2 => {
                if let Expr::String(cmd) = &args[0] {
                    if !cmd.contains_interior_nul() {
                        let arg_lit = match args.get(1) {
                            None => Some(Avm1String::empty()),
                            Some(Expr::String(a)) if !a.contains_interior_nul() => Some(a.clone()),
                            _ => None,
                        };
                        if let Some(target) = arg_lit {
                            let mut raw = Vec::with_capacity(10 + cmd.byte_len());
                            raw.extend_from_slice(b"FSCommand:");
                            raw.extend_from_slice(cmd.raw_bytes());
                            self.emit(PrePoolItem::Action(Action::GetUrl {
                                url: Avm1String::from_raw_bytes(&raw),
                                target,
                            }));
                            return Ok(true);
                        }
                    }
                }
                self.push_str(Avm1String::from_utf8("FSCommand:"));
                self.emit_expr(&args[0])?;
                let op = self.concat_str_op();
                self.emit(PrePoolItem::Action(op));
                if let Some(a) = args.get(1) {
                    self.emit_expr(a)?;
                } else {
                    self.push_str(Avm1String::empty());
                }
                self.emit(PrePoolItem::Action(Action::GetUrl2(
                    GetUrl2Flags::from_parts(0, false, false),
                )));
                Ok(true)
            }
            "print" | "printNum" | "printAsBitmap" | "printAsBitmapNum" if args.len() == 2 => {
                let is_bitmap = canon == "printAsBitmap" || canon == "printAsBitmapNum";
                let is_num = canon == "printNum" || canon == "printAsBitmapNum";
                let prefix = if is_bitmap { "printasbitmap:" } else { "print:" };
                match &args[1] {
                    Expr::String(b) => {
                        let s = b.as_str();
                        let url = if s.is_empty() || s.eq_ignore_ascii_case("bmovie") {
                            prefix.to_owned()
                        } else if s.starts_with('#') {
                            format!("{prefix}{s}")
                        } else {
                            format!("{prefix}#{s}")
                        };
                        self.push_str(Avm1String::from_utf8(&url));
                    }
                    other => {
                        self.push_str(Avm1String::from_utf8(&format!("{prefix}#")));
                        self.emit_expr(other)?;
                        let op = self.concat_str_op();
                        self.emit(PrePoolItem::Action(op));
                    }
                }
                if is_num {
                    self.emit_level_target(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::GetUrl2(
                        GetUrl2Flags::from_parts(0, false, false),
                    )));
                } else {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::GetUrl2(
                        GetUrl2Flags::from_parts(0, true, false),
                    )));
                }
                Ok(true)
            }
            "duplicateMovieClip" if args.len() == 3 => {
                self.emit_expr(&args[0])?;
                self.emit_expr(&args[1])?;
                // ActionCloneSprite (0x24) expects internal SWF depth = AS depth + 16384.
                match &args[2] {
                    Expr::Number(NumberLit::Int(d)) => {
                        self.push_fixed(PushValue::Int(d.saturating_add(16384)));
                    }
                    other => {
                        self.emit_expr(other)?;
                        self.push_fixed(PushValue::Int(16384));
                        // Action::Add (0x0A) is always numeric addition across all SWF versions.
                        self.emit(PrePoolItem::Action(Action::Add));
                    }
                }
                self.emit(PrePoolItem::Action(Action::CloneSprite));
                Ok(true)
            }
            "removeMovieClip" if args.len() == 1 => {
                self.emit_expr(&args[0])?;
                self.emit(PrePoolItem::Action(Action::RemoveSprite));
                Ok(true)
            }
            "setProperty" if args.len() == 3 => {
                self.emit_expr(&args[0])?;
                self.emit_property_index(&args[1])?;
                self.emit_expr(&args[2])?;
                self.emit(PrePoolItem::Action(Action::SetProperty));
                Ok(true)
            }
            "call" if args.len() == 1 => {
                self.emit_expr(&args[0])?;
                self.emit(PrePoolItem::Action(Action::Call));
                Ok(true)
            }
            "__extends" if args.len() == 2 => {
                self.emit_expr(&args[0])?;
                self.emit_expr(&args[1])?;
                self.emit(PrePoolItem::Action(Action::Extends));
                Ok(true)
            }
            "__implements" if !args.is_empty() => {
                for iface in args[1..].iter().rev() {
                    self.emit_expr(iface)?;
                }
                self.push_fixed(PushValue::Int((args.len() - 1) as i32));
                self.emit_expr(&args[0])?;
                self.emit(PrePoolItem::Action(Action::ImplementsOp));
                Ok(true)
            }
            "__setTarget" if args.len() == 1 => {
                if let Expr::String(s) = &args[0] {
                    if !s.contains_interior_nul() {
                        self.emit(PrePoolItem::Action(Action::SetTarget(s.clone())));
                        return Ok(true);
                    }
                }
                self.emit_expr(&args[0])?;
                self.emit(PrePoolItem::Action(Action::SetTarget2));
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn emit_property_index(&mut self, expr: &Expr) -> Result<(), As2DialectError> {
        if let Expr::Ident(id) = expr {
            if let Some(p) = MovieProperty::from_name(id.as_str()) {
                self.push_fixed(PushValue::Int(i32::from(p as u8)));
                return Ok(());
            }
        }
        self.emit_expr(expr)
    }

    fn emit_expr(&mut self, expr: &Expr) -> Result<(), As2DialectError> {
        match expr {
            Expr::Null => self.push_fixed(PushValue::Null),
            Expr::Undefined => self.push_fixed(PushValue::Undefined),
            Expr::Bool(b) => self.push_fixed(PushValue::Boolean(*b)),
            Expr::Number(n) => match *n {
                NumberLit::Int(i) => self.push_fixed(PushValue::Int(i)),
                NumberLit::Float32(b) => self.push_fixed(PushValue::Float(b)),
                NumberLit::Double(b) => self.push_fixed(PushValue::Double(b)),
            },
            Expr::String(s) => self.emit_string_value(s),
            Expr::Register(r) => self.push_fixed(PushValue::Register(*r)),
            Expr::This => {
                let this_name = Avm1String::from_utf8("this");
                if let Some(r) = self.lookup_reg_var(&this_name) {
                    self.push_fixed(PushValue::Register(r));
                } else {
                    self.push_str(this_name);
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                }
            }
            Expr::Super => {
                let super_name = Avm1String::from_utf8("super");
                if let Some(r) = self.lookup_reg_var(&super_name) {
                    self.push_fixed(PushValue::Register(r));
                } else {
                    self.push_str(super_name);
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                }
            }
            Expr::Ident(id) => {
                if let Some(r) = self.lookup_reg_var(&id.raw) {
                    self.push_fixed(PushValue::Register(r));
                } else {
                    self.push_str(id.raw.clone());
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                }
            }
            Expr::Array(elems) => {
                // ActionInitArray pops count, then elem_0, elem_1, ... -> push in reverse!
                for e in elems.iter().rev() {
                    self.emit_expr(e)?;
                }
                self.push_fixed(PushValue::Int(elems.len() as i32));
                self.emit(PrePoolItem::Action(Action::InitArray));
            }
            Expr::Object(pairs) => {
                for (k, v) in pairs {
                    match k {
                        ObjectKey::Ident(id) => self.push_str(id.raw.clone()),
                        ObjectKey::String(s) => self.emit_string_value(s),
                        ObjectKey::Number(n) => self.emit_expr(&Expr::Number(*n))?,
                    }
                    self.emit_expr(v)?;
                }
                self.push_fixed(PushValue::Int(pairs.len() as i32));
                self.emit(PrePoolItem::Action(Action::InitObject));
            }
            Expr::Member { object, property } => {
                if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                    if let Some(prop) = MovieProperty::from_name(property.as_str()) {
                        self.emit_swf4_target_expr(object)?;
                        self.push_fixed(PushValue::Int(i32::from(prop as u8)));
                        self.emit(PrePoolItem::Action(Action::GetProperty));
                    } else {
                        self.emit_swf4_var_name_for_member(object, &property.raw)?;
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                    }
                } else {
                    self.emit_expr(object)?;
                    self.push_str(property.raw.clone());
                    self.emit(PrePoolItem::Action(Action::GetMember));
                }
            }
            Expr::Index { object, index } => {
                if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                    self.emit_swf4_var_name_for_index(object, index)?;
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                } else {
                    self.emit_expr(object)?;
                    self.emit_expr(index)?;
                    self.emit(PrePoolItem::Action(Action::GetMember));
                }
            }
            Expr::Call { callee, args } => {
                if self.try_emit_value_builtin_call(callee, args)? {
                    return Ok(());
                }
                // AVM1 call convention: push args in REVERSE order, push arg_count, push target/name!
                for a in args.iter().rev() {
                    self.emit_expr(a)?;
                }
                self.push_fixed(PushValue::Int(args.len() as i32));
                match callee.as_ref() {
                    Expr::Ident(id) if self.lookup_reg_var(&id.raw).is_none() => {
                        self.push_str(id.raw.clone());
                        self.emit(PrePoolItem::Action(Action::CallFunction));
                    }
                    Expr::Member { object, property } => {
                        self.emit_expr(object)?;
                        self.push_str(property.raw.clone());
                        self.emit(PrePoolItem::Action(Action::CallMethod));
                    }
                    Expr::Index { object, index } => {
                        self.emit_expr(object)?;
                        self.emit_expr(index)?;
                        self.emit(PrePoolItem::Action(Action::CallMethod));
                    }
                    other => {
                        self.emit_expr(other)?;
                        self.push_fixed(PushValue::Undefined);
                        self.emit(PrePoolItem::Action(Action::CallMethod));
                    }
                }
            }
            Expr::New { callee, args } => {
                for a in args.iter().rev() {
                    self.emit_expr(a)?;
                }
                self.push_fixed(PushValue::Int(args.len() as i32));
                match callee.as_ref() {
                    Expr::Ident(id) if self.lookup_reg_var(&id.raw).is_none() => {
                        self.push_str(id.raw.clone());
                        self.emit(PrePoolItem::Action(Action::NewObject));
                    }
                    Expr::Member { object, property } => {
                        self.emit_expr(object)?;
                        self.push_str(property.raw.clone());
                        self.emit(PrePoolItem::Action(Action::NewMethod));
                    }
                    Expr::Index { object, index } => {
                        self.emit_expr(object)?;
                        self.emit_expr(index)?;
                        self.emit(PrePoolItem::Action(Action::NewMethod));
                    }
                    other => {
                        self.emit_expr(other)?;
                        self.push_fixed(PushValue::Undefined);
                        self.emit(PrePoolItem::Action(Action::NewMethod));
                    }
                }
            }
            Expr::Unary { op, expr } => match op {
                UnaryOp::Neg => {
                    self.push_fixed(PushValue::Int(0));
                    self.emit_expr(expr)?;
                    self.emit(PrePoolItem::Action(Action::Subtract));
                }
                UnaryOp::Pos => {
                    if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                        self.push_fixed(PushValue::Int(0));
                        self.emit_expr(expr)?;
                        self.emit(PrePoolItem::Action(Action::Add));
                    } else {
                        self.emit_expr(expr)?;
                        self.emit(PrePoolItem::Action(Action::ToNumber));
                    }
                }
                UnaryOp::Not => {
                    self.emit_expr(expr)?;
                    self.emit(PrePoolItem::Action(Action::Not));
                }
                UnaryOp::BitNot => {
                    self.emit_expr(expr)?;
                    self.push_fixed(PushValue::Int(-1));
                    self.emit(PrePoolItem::Action(Action::BitXor));
                }
                UnaryOp::TypeOf => {
                    self.emit_expr(expr)?;
                    self.emit(PrePoolItem::Action(Action::TypeOf));
                }
                UnaryOp::Void => {
                    self.emit_expr(expr)?;
                    self.emit(PrePoolItem::Action(Action::Pop));
                    self.push_fixed(PushValue::Undefined);
                }
                UnaryOp::Delete => match expr.as_ref() {
                    Expr::Member { object, property } => {
                        self.emit_expr(object)?;
                        self.push_str(property.raw.clone());
                        self.emit(PrePoolItem::Action(Action::Delete));
                    }
                    Expr::Index { object, index } => {
                        self.emit_expr(object)?;
                        self.emit_expr(index)?;
                        self.emit(PrePoolItem::Action(Action::Delete));
                    }
                    Expr::Ident(id) => {
                        self.push_str(id.raw.clone());
                        self.emit(PrePoolItem::Action(Action::Delete2));
                    }
                    other => {
                        self.emit_expr(other)?;
                        self.emit(PrePoolItem::Action(Action::Pop));
                        self.push_fixed(PushValue::Boolean(true));
                    }
                },
            },
            Expr::Update { op, prefix, target } => {
                self.emit_update_target(target, *op, *prefix, true)?;
            }
            Expr::Binary { op, lhs, rhs } => match op {
                BinaryOp::LogicalAnd => {
                    if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                        let false_lbl = self.alloc_label();
                        let end_lbl = self.alloc_label();
                        let tmp = self.alloc_temp_var("and");
                        self.push_str(tmp.clone());
                        self.emit_expr(lhs)?;
                        self.emit(PrePoolItem::Action(Action::SetVariable));
                        self.push_str(tmp.clone());
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                        self.emit(PrePoolItem::Action(Action::Not));
                        self.emit(PrePoolItem::JumpIf(false_lbl));
                        self.emit_expr(rhs)?;
                        self.emit(PrePoolItem::Jump(end_lbl));
                        self.emit(PrePoolItem::Label(false_lbl));
                        self.push_str(tmp);
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                        self.emit(PrePoolItem::Label(end_lbl));
                    } else {
                        let end_lbl = self.alloc_label();
                        self.emit_expr(lhs)?;
                        self.emit(PrePoolItem::Action(Action::PushDuplicate));
                        self.emit(PrePoolItem::Action(Action::Not));
                        self.emit(PrePoolItem::JumpIf(end_lbl));
                        self.emit(PrePoolItem::Action(Action::Pop));
                        self.emit_expr(rhs)?;
                        self.emit(PrePoolItem::Label(end_lbl));
                    }
                }
                BinaryOp::LogicalOr => {
                    if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                        let true_lbl = self.alloc_label();
                        let end_lbl = self.alloc_label();
                        let tmp = self.alloc_temp_var("or");
                        self.push_str(tmp.clone());
                        self.emit_expr(lhs)?;
                        self.emit(PrePoolItem::Action(Action::SetVariable));
                        self.push_str(tmp.clone());
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                        self.emit(PrePoolItem::JumpIf(true_lbl));
                        self.emit_expr(rhs)?;
                        self.emit(PrePoolItem::Jump(end_lbl));
                        self.emit(PrePoolItem::Label(true_lbl));
                        self.push_str(tmp);
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                        self.emit(PrePoolItem::Label(end_lbl));
                    } else {
                        let end_lbl = self.alloc_label();
                        self.emit_expr(lhs)?;
                        self.emit(PrePoolItem::Action(Action::PushDuplicate));
                        self.emit(PrePoolItem::JumpIf(end_lbl));
                        self.emit(PrePoolItem::Action(Action::Pop));
                        self.emit_expr(rhs)?;
                        self.emit(PrePoolItem::Label(end_lbl));
                    }
                }
                BinaryOp::Le | BinaryOp::Gt
                    if self.rules.swf_version > 0 && self.rules.swf_version <= 4 =>
                {
                    let lhs_tmp = self.alloc_temp_var("cmp");
                    self.push_str(lhs_tmp.clone());
                    self.emit_expr(lhs)?;
                    self.emit(PrePoolItem::Action(Action::SetVariable));
                    self.emit_expr(rhs)?;
                    self.push_str(lhs_tmp);
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                    self.emit(PrePoolItem::Action(Action::Less));
                    if *op == BinaryOp::Le {
                        self.emit(PrePoolItem::Action(Action::Not));
                    }
                }
                _ => {
                    self.emit_expr(lhs)?;
                    self.emit_expr(rhs)?;
                    match op {
                        BinaryOp::Add => self.emit(PrePoolItem::Action(if self.rules.swf_version >= 5 {
                            Action::Add2
                        } else {
                            Action::Add
                        })),
                        BinaryOp::Sub => self.emit(PrePoolItem::Action(Action::Subtract)),
                        BinaryOp::Mul => self.emit(PrePoolItem::Action(Action::Multiply)),
                        BinaryOp::Div => self.emit(PrePoolItem::Action(Action::Divide)),
                        BinaryOp::Mod => self.emit(PrePoolItem::Action(Action::Modulo)),
                        BinaryOp::StringAdd => self.emit(PrePoolItem::Action(Action::StringAdd)),
                        BinaryOp::BitAnd => self.emit(PrePoolItem::Action(Action::BitAnd)),
                        BinaryOp::BitOr => self.emit(PrePoolItem::Action(Action::BitOr)),
                        BinaryOp::BitXor => self.emit(PrePoolItem::Action(Action::BitXor)),
                        BinaryOp::Shl => self.emit(PrePoolItem::Action(Action::BitLShift)),
                        BinaryOp::Shr => self.emit(PrePoolItem::Action(Action::BitRShift)),
                        BinaryOp::UShr => self.emit(PrePoolItem::Action(Action::BitURShift)),
                        BinaryOp::Eq => self.emit(PrePoolItem::Action(if self.rules.swf_version >= 5 {
                            Action::Equals2
                        } else {
                            Action::Equals
                        })),
                        BinaryOp::Ne => {
                            self.emit(PrePoolItem::Action(if self.rules.swf_version >= 5 {
                                Action::Equals2
                            } else {
                                Action::Equals
                            }));
                            self.emit(PrePoolItem::Action(Action::Not));
                        }
                        BinaryOp::StrictEq => self.emit(PrePoolItem::Action(Action::StrictEquals)),
                        BinaryOp::StrictNe => {
                            self.emit(PrePoolItem::Action(Action::StrictEquals));
                            self.emit(PrePoolItem::Action(Action::Not));
                        }
                        BinaryOp::Lt => self.emit(PrePoolItem::Action(if self.rules.swf_version >= 5 {
                            Action::Less2
                        } else {
                            Action::Less
                        })),
                        BinaryOp::Le => {
                            if self.rules.swf_version >= 6 {
                                self.emit(PrePoolItem::Action(Action::Greater));
                                self.emit(PrePoolItem::Action(Action::Not));
                            } else {
                                self.emit(PrePoolItem::Action(Action::StackSwap));
                                self.emit(PrePoolItem::Action(Action::Less2));
                                self.emit(PrePoolItem::Action(Action::Not));
                            }
                        }
                        BinaryOp::Gt => {
                            if self.rules.swf_version >= 6 {
                                self.emit(PrePoolItem::Action(Action::Greater));
                            } else {
                                self.emit(PrePoolItem::Action(Action::StackSwap));
                                self.emit(PrePoolItem::Action(Action::Less2));
                            }
                        }
                        BinaryOp::Ge => {
                            self.emit(PrePoolItem::Action(if self.rules.swf_version >= 5 {
                                Action::Less2
                            } else {
                                Action::Less
                            }));
                            self.emit(PrePoolItem::Action(Action::Not));
                        }
                        BinaryOp::StringEq => self.emit(PrePoolItem::Action(Action::StringEquals)),
                        BinaryOp::StringNe => {
                            self.emit(PrePoolItem::Action(Action::StringEquals));
                            self.emit(PrePoolItem::Action(Action::Not));
                        }
                        BinaryOp::StringLt => self.emit(PrePoolItem::Action(Action::StringLess)),
                        BinaryOp::StringGt => self.emit(PrePoolItem::Action(Action::StringGreater)),
                        BinaryOp::InstanceOf => self.emit(PrePoolItem::Action(Action::InstanceOf)),
                        BinaryOp::LogicalAnd | BinaryOp::LogicalOr => unreachable!(),
                    }
                }
            },
            Expr::Assign { op, lhs, rhs } => {
                self.emit_assign_target(lhs, rhs, *op, true)?;
            }
            Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                let else_lbl = self.alloc_label();
                let end_lbl = self.alloc_label();
                self.emit_expr(cond)?;
                self.emit(PrePoolItem::Action(Action::Not));
                self.emit(PrePoolItem::JumpIf(else_lbl));
                self.emit_expr(then_expr)?;
                self.emit(PrePoolItem::Jump(end_lbl));
                self.emit(PrePoolItem::Label(else_lbl));
                self.emit_expr(else_expr)?;
                self.emit(PrePoolItem::Label(end_lbl));
            }
            Expr::Function(decl) => {
                self.emit_fn_decl(decl, true)?;
            }
            Expr::Seq(items) => {
                if items.is_empty() {
                    self.push_fixed(PushValue::Undefined);
                } else {
                    for it in &items[..items.len() - 1] {
                        self.emit_expr_stmt(it)?;
                    }
                    self.emit_expr(&items[items.len() - 1])?;
                }
            }
            Expr::RawActions(block) => {
                self.emit_raw_actions(block)?;
            }
        }
        Ok(())
    }

    fn try_emit_value_builtin_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
    ) -> Result<bool, As2DialectError> {
        let Expr::Ident(id) = callee else {
            return Ok(false);
        };
        if let Some(canon) = self.canon_value_builtin(id.as_str()) {
            match canon {
                "Number" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::ToNumber));
                    return Ok(true);
                }
                "String" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::ToString));
                    return Ok(true);
                }
                "int" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::ToInteger));
                    return Ok(true);
                }
                "length" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::StringLength));
                    return Ok(true);
                }
                "mbstrlen" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::MbStringLength));
                    return Ok(true);
                }
                "ord" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::CharToAscii));
                    return Ok(true);
                }
                "mbord" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::MbCharToAscii));
                    return Ok(true);
                }
                "chr" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::AsciiToChar));
                    return Ok(true);
                }
                "mbchr" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::MbAsciiToChar));
                    return Ok(true);
                }
                "eval" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                    return Ok(true);
                }
                "random" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::RandomNumber));
                    return Ok(true);
                }
                "targetPath" if args.len() == 1 => {
                    self.emit_expr(&args[0])?;
                    self.emit(PrePoolItem::Action(Action::TargetPath));
                    return Ok(true);
                }
                "getTimer" if args.is_empty() => {
                    self.emit(PrePoolItem::Action(Action::GetTime));
                    return Ok(true);
                }
                "getVersion" if args.is_empty() => {
                    self.push_str(Avm1String::from_utf8("/:$version"));
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                    return Ok(true);
                }
                "substring" if args.len() == 3 => {
                    self.emit_expr(&args[0])?;
                    self.emit_expr(&args[1])?;
                    self.emit_expr(&args[2])?;
                    self.emit(PrePoolItem::Action(Action::StringExtract));
                    return Ok(true);
                }
                "mbsubstring" if args.len() == 3 => {
                    self.emit_expr(&args[0])?;
                    self.emit_expr(&args[1])?;
                    self.emit_expr(&args[2])?;
                    self.emit(PrePoolItem::Action(Action::MbStringExtract));
                    return Ok(true);
                }
                "getProperty" if args.len() == 2 => {
                    self.emit_expr(&args[0])?;
                    self.emit_property_index(&args[1])?;
                    self.emit(PrePoolItem::Action(Action::GetProperty));
                    return Ok(true);
                }
                "__cast" if args.len() == 2 => {
                    self.emit_expr(&args[0])?;
                    self.emit_expr(&args[1])?;
                    self.emit(PrePoolItem::Action(Action::CastOp));
                    return Ok(true);
                }
                _ => {}
            }
        }
        // Expression-context fallback: allow void compiler intrinsics (e.g. `cond && stop()`,
        // `a ? gotoAndStop(2) : gotoAndPlay(3)`, `void loadMovieNum(...)`) to lower properly.
        if self.try_emit_void_builtin_call(callee, args)? {
            self.push_fixed(PushValue::Undefined);
            return Ok(true);
        }
        Ok(false)
    }

    fn emit_step_op(&mut self, op: UpdateOp) {
        if self.rules.swf_version >= 5 {
            self.emit(PrePoolItem::Action(match op {
                UpdateOp::Inc => Action::Increment,
                UpdateOp::Dec => Action::Decrement,
            }));
        } else {
            self.push_fixed(PushValue::Int(1));
            self.emit(PrePoolItem::Action(match op {
                UpdateOp::Inc => Action::Add,
                UpdateOp::Dec => Action::Subtract,
            }));
        }
    }

    fn materialize_once(&mut self, expr: &Expr, tag: &str) -> Result<Expr, As2DialectError> {
        if is_repeatable_simple_expr(expr) {
            return Ok(expr.clone());
        }
        let tmp = self.alloc_temp_var(tag);
        self.push_str(tmp.clone());
        self.emit_expr(expr)?;
        self.emit_define_local_or_set_var();
        Ok(Expr::Ident(Ident::synthetic(tmp)))
    }

    fn prepare_repeatable_lhs(&mut self, lhs: &Expr) -> Result<Expr, As2DialectError> {
        let is_swf4 = self.rules.swf_version > 0 && self.rules.swf_version <= 4;
        match lhs {
            Expr::Member { object, property } => {
                let obj = if is_swf4 && try_swf4_target_prefix(object).is_some() {
                    (**object).clone()
                } else {
                    self.materialize_once(object, "lhs_obj")?
                };
                Ok(Expr::Member {
                    object: Box::new(obj),
                    property: property.clone(),
                })
            }
            Expr::Index { object, index } => {
                let obj = if is_swf4 && try_swf4_target_prefix(object).is_some() {
                    (**object).clone()
                } else {
                    self.materialize_once(object, "lhs_obj")?
                };
                let idx = self.materialize_once(index, "lhs_idx")?;
                Ok(Expr::Index {
                    object: Box::new(obj),
                    index: Box::new(idx),
                })
            }
            other => Ok(other.clone()),
        }
    }

    fn emit_update_target(
        &mut self,
        target: &Expr,
        op: UpdateOp,
        prefix: bool,
        keep_value: bool,
    ) -> Result<(), As2DialectError> {
        let target = self.prepare_repeatable_lhs(target)?;
        let reg_opt = match &target {
            Expr::Register(r) => Some(*r),
            Expr::Ident(id) => self.lookup_reg_var(&id.raw),
            Expr::This => self.lookup_reg_var(&Avm1String::from_utf8("this")),
            Expr::Super => self.lookup_reg_var(&Avm1String::from_utf8("super")),
            _ => None,
        };
        if let Some(r) = reg_opt {
            if !keep_value {
                self.push_fixed(PushValue::Register(r));
                self.emit_step_op(op);
                self.emit(PrePoolItem::Action(Action::StoreRegister(r)));
                self.emit(PrePoolItem::Action(Action::Pop));
            } else if prefix {
                self.push_fixed(PushValue::Register(r));
                self.emit_step_op(op);
                self.emit(PrePoolItem::Action(Action::StoreRegister(r)));
            } else {
                self.push_fixed(PushValue::Register(r));
                self.emit(PrePoolItem::Action(Action::PushDuplicate));
                self.emit_step_op(op);
                self.emit(PrePoolItem::Action(Action::StoreRegister(r)));
                self.emit(PrePoolItem::Action(Action::Pop));
            }
            return Ok(());
        }

        if !keep_value {
            match &target {
                Expr::Ident(id) => {
                    self.push_str(id.raw.clone());
                    self.push_str(id.raw.clone());
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                    self.emit_step_op(op);
                    self.emit(PrePoolItem::Action(Action::SetVariable));
                }
                Expr::Member { object, property } => {
                    if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                        if let Some(prop) = MovieProperty::from_name(property.as_str()) {
                            self.emit_swf4_target_expr(object)?;
                            self.push_fixed(PushValue::Int(i32::from(prop as u8)));
                            self.emit_expr(&target)?;
                            self.emit_step_op(op);
                            self.emit(PrePoolItem::Action(Action::SetProperty));
                        } else {
                            self.emit_swf4_var_name_for_member(object, &property.raw)?;
                            self.emit_expr(&target)?;
                            self.emit_step_op(op);
                            self.emit(PrePoolItem::Action(Action::SetVariable));
                        }
                    } else {
                        self.emit_expr(object)?;
                        self.push_str(property.raw.clone());
                        self.emit_expr(&target)?;
                        self.emit_step_op(op);
                        self.emit(PrePoolItem::Action(Action::SetMember));
                    }
                }
                Expr::Index { object, index } => {
                    if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                        self.emit_swf4_var_name_for_index(object, index)?;
                        self.emit_expr(&target)?;
                        self.emit_step_op(op);
                        self.emit(PrePoolItem::Action(Action::SetVariable));
                    } else {
                        self.emit_expr(object)?;
                        self.emit_expr(index)?;
                        self.emit_expr(&target)?;
                        self.emit_step_op(op);
                        self.emit(PrePoolItem::Action(Action::SetMember));
                    }
                }
                _ => {
                    return Err(As2DialectError::Compile {
                        span: None,
                        message: "invalid ++/-- update target in Afdec-AS2".to_owned(),
                    });
                }
            }
            return Ok(());
        }

        if !prefix && self.rules.swf_version >= 5 {
            let old_tmp = self.alloc_temp_var("upd_old");
            self.push_str(old_tmp.clone());
            self.emit_expr(&target)?;
            self.emit_define_local_or_set_var();
            self.emit_update_target(&target, op, true, false)?;
            self.push_str(old_tmp);
            self.emit(PrePoolItem::Action(Action::GetVariable));
            return Ok(());
        }

        if !prefix {
            self.emit_expr(&target)?;
            self.emit_update_target(&target, op, true, false)?;
            return Ok(());
        }
        let new_tmp = self.alloc_temp_var("upd_new");
        self.push_str(new_tmp.clone());
        self.emit_expr(&target)?;
        self.emit_step_op(op);
        self.emit_define_local_or_set_var();
        let new_ident = Expr::Ident(Ident::synthetic(new_tmp));
        self.emit_assign_target(&target, &new_ident, AssignOp::Assign, true)
    }

    fn emit_assign_target(
        &mut self,
        lhs: &Expr,
        rhs: &Expr,
        op: AssignOp,
        keep_value: bool,
    ) -> Result<(), As2DialectError> {
        let lhs = if op == AssignOp::Assign
            && (!keep_value || is_repeatable_simple_expr(lhs))
        {
            lhs.clone()
        } else {
            self.prepare_repeatable_lhs(lhs)?
        };

        if matches!(op, AssignOp::LogicalAndAssign | AssignOp::LogicalOrAssign) {
            if keep_value && self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                let short_lbl = self.alloc_label();
                let end_lbl = self.alloc_label();
                let tmp = self.alloc_temp_var("lassign");
                self.push_str(tmp.clone());
                self.emit_expr(&lhs)?;
                self.emit(PrePoolItem::Action(Action::SetVariable));
                self.push_str(tmp.clone());
                self.emit(PrePoolItem::Action(Action::GetVariable));
                if op == AssignOp::LogicalAndAssign {
                    self.emit(PrePoolItem::Action(Action::Not));
                }
                self.emit(PrePoolItem::JumpIf(short_lbl));
                self.emit_assign_target(&lhs, rhs, AssignOp::Assign, true)?;
                self.emit(PrePoolItem::Jump(end_lbl));
                self.emit(PrePoolItem::Label(short_lbl));
                self.push_str(tmp);
                self.emit(PrePoolItem::Action(Action::GetVariable));
                self.emit(PrePoolItem::Label(end_lbl));
                return Ok(());
            }
            let end_lbl = self.alloc_label();
            self.emit_expr(&lhs)?;
            if keep_value {
                self.emit(PrePoolItem::Action(Action::PushDuplicate));
            }
            if op == AssignOp::LogicalAndAssign {
                self.emit(PrePoolItem::Action(Action::Not));
            }
            self.emit(PrePoolItem::JumpIf(end_lbl));
            if keep_value {
                self.emit(PrePoolItem::Action(Action::Pop));
            }
            self.emit_assign_target(&lhs, rhs, AssignOp::Assign, keep_value)?;
            self.emit(PrePoolItem::Label(end_lbl));
            return Ok(());
        }

        let value_expr = match op {
            AssignOp::Assign => rhs.clone(),
            compound => {
                let bop = match compound {
                    AssignOp::AddAssign => BinaryOp::Add,
                    AssignOp::SubAssign => BinaryOp::Sub,
                    AssignOp::MulAssign => BinaryOp::Mul,
                    AssignOp::DivAssign => BinaryOp::Div,
                    AssignOp::ModAssign => BinaryOp::Mod,
                    AssignOp::BitAndAssign => BinaryOp::BitAnd,
                    AssignOp::BitOrAssign => BinaryOp::BitOr,
                    AssignOp::BitXorAssign => BinaryOp::BitXor,
                    AssignOp::ShlAssign => BinaryOp::Shl,
                    AssignOp::ShrAssign => BinaryOp::Shr,
                    AssignOp::UShrAssign => BinaryOp::UShr,
                    AssignOp::Assign
                    | AssignOp::LogicalAndAssign
                    | AssignOp::LogicalOrAssign => unreachable!(),
                };
                Expr::Binary {
                    op: bop,
                    lhs: Box::new(lhs.clone()),
                    rhs: Box::new(rhs.clone()),
                }
            }
        };

        match &lhs {
            Expr::Register(r) => {
                self.emit_expr(&value_expr)?;
                self.emit(PrePoolItem::Action(Action::StoreRegister(*r)));
                if !keep_value {
                    self.emit(PrePoolItem::Action(Action::Pop));
                }
            }
            Expr::Ident(id) => {
                if let Some(r) = self.lookup_reg_var(&id.raw) {
                    self.emit_expr(&value_expr)?;
                    self.emit(PrePoolItem::Action(Action::StoreRegister(r)));
                    if !keep_value {
                        self.emit(PrePoolItem::Action(Action::Pop));
                    }
                } else if keep_value {
                    self.push_str(id.raw.clone());
                    self.emit_expr(&value_expr)?;
                    self.emit(PrePoolItem::Action(Action::SetVariable));
                    self.push_str(id.raw.clone());
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                } else {
                    self.push_str(id.raw.clone());
                    self.emit_expr(&value_expr)?;
                    self.emit(PrePoolItem::Action(Action::SetVariable));
                }
            }
            Expr::Member { object, property } => {
                if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                    if let Some(prop) = MovieProperty::from_name(property.as_str()) {
                        self.emit_swf4_target_expr(object)?;
                        self.push_fixed(PushValue::Int(i32::from(prop as u8)));
                        self.emit_expr(&value_expr)?;
                        self.emit(PrePoolItem::Action(Action::SetProperty));
                    } else {
                        self.emit_swf4_var_name_for_member(object, &property.raw)?;
                        self.emit_expr(&value_expr)?;
                        self.emit(PrePoolItem::Action(Action::SetVariable));
                    }
                    if keep_value {
                        self.emit_expr(&lhs)?;
                    }
                } else {
                    self.emit_expr(object)?;
                    self.push_str(property.raw.clone());
                    if keep_value && self.rules.swf_version >= 5 {
                        let val_tmp = self.alloc_temp_var("set_val");
                        self.push_str(val_tmp.clone());
                        self.emit_expr(&value_expr)?;
                        self.emit_define_local_or_set_var();
                        self.push_str(val_tmp.clone());
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                        self.emit(PrePoolItem::Action(Action::SetMember));
                        self.push_str(val_tmp);
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                    } else {
                        self.emit_expr(&value_expr)?;
                        self.emit(PrePoolItem::Action(Action::SetMember));
                        if keep_value {
                            self.emit_expr(&lhs)?;
                        }
                    }
                }
            }
            Expr::Index { object, index } => {
                if self.rules.swf_version > 0 && self.rules.swf_version <= 4 {
                    self.emit_swf4_var_name_for_index(object, index)?;
                    self.emit_expr(&value_expr)?;
                    self.emit(PrePoolItem::Action(Action::SetVariable));
                    if keep_value {
                        self.emit_expr(&lhs)?;
                    }
                } else {
                    self.emit_expr(object)?;
                    self.emit_expr(index)?;
                    if keep_value && self.rules.swf_version >= 5 {
                        let val_tmp = self.alloc_temp_var("set_val");
                        self.push_str(val_tmp.clone());
                        self.emit_expr(&value_expr)?;
                        self.emit_define_local_or_set_var();
                        self.push_str(val_tmp.clone());
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                        self.emit(PrePoolItem::Action(Action::SetMember));
                        self.push_str(val_tmp);
                        self.emit(PrePoolItem::Action(Action::GetVariable));
                    } else {
                        self.emit_expr(&value_expr)?;
                        self.emit(PrePoolItem::Action(Action::SetMember));
                        if keep_value {
                            self.emit_expr(&lhs)?;
                        }
                    }
                }
            }
            Expr::This | Expr::Super => {
                let implicit_name = Avm1String::from_utf8(if matches!(lhs, Expr::This) {
                    "this"
                } else {
                    "super"
                });
                if let Some(r) = self.lookup_reg_var(&implicit_name) {
                    self.emit_expr(&value_expr)?;
                    self.emit(PrePoolItem::Action(Action::StoreRegister(r)));
                    if !keep_value {
                        self.emit(PrePoolItem::Action(Action::Pop));
                    }
                } else if keep_value {
                    self.push_str(implicit_name.clone());
                    self.emit_expr(&value_expr)?;
                    self.emit(PrePoolItem::Action(Action::SetVariable));
                    self.push_str(implicit_name);
                    self.emit(PrePoolItem::Action(Action::GetVariable));
                } else {
                    self.push_str(implicit_name);
                    self.emit_expr(&value_expr)?;
                    self.emit(PrePoolItem::Action(Action::SetVariable));
                }
            }
            _ => {
                return Err(As2DialectError::Compile {
                    span: None,
                    message: "invalid assignment target in Afdec-AS2".to_owned(),
                });
            }
        }
        Ok(())
    }
}

fn try_swf4_target_prefix(expr: &Expr) -> Option<String> {
    match expr {
        Expr::This => Some(String::new()),
        Expr::Ident(id) => {
            let s = id.as_str();
            if s.eq_ignore_ascii_case("_root") || s.eq_ignore_ascii_case("_level0") {
                Some("/".to_owned())
            } else if s.eq_ignore_ascii_case("_parent") {
                Some("..".to_owned())
            } else if s.eq_ignore_ascii_case("this") {
                Some(String::new())
            } else {
                Some(s.to_owned())
            }
        }
        Expr::Member { object, property } => {
            let base = try_swf4_target_prefix(object)?;
            let seg = property.as_str();
            if seg.eq_ignore_ascii_case("_root") || seg.eq_ignore_ascii_case("_level0") {
                Some("/".to_owned())
            } else if seg.eq_ignore_ascii_case("_parent") {
                if base.is_empty() {
                    Some("..".to_owned())
                } else if base == "/" {
                    Some("/".to_owned())
                } else {
                    Some(format!("{base}/.."))
                }
            } else if base.is_empty() {
                Some(seg.to_owned())
            } else if base == "/" {
                Some(format!("/{seg}"))
            } else {
                Some(format!("{base}/{seg}"))
            }
        }
        _ => None,
    }
}

fn max_register_in_stmts(stmts: &[Stmt]) -> Option<u8> {
    let mut best: Option<u8> = None;
    for s in stmts {
        let cur = match s {
            Stmt::Var(decls) => decls
                .iter()
                .filter_map(|d| {
                    let r1 = d.reg;
                    let r2 = d.init.as_ref().and_then(max_register_in_expr);
                    opt_max(r1, r2)
                })
                .max(),
            Stmt::Block(b) => max_register_in_stmts(b),
            Stmt::Expr(e) | Stmt::Throw(e) => max_register_in_expr(e),
            Stmt::Return(e) => e.as_ref().and_then(max_register_in_expr),
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => opt_max(
                max_register_in_expr(cond),
                opt_max(
                    max_register_in_stmts(std::slice::from_ref(then_branch.as_ref())),
                    else_branch
                        .as_deref()
                        .and_then(|el| max_register_in_stmts(std::slice::from_ref(el))),
                ),
            ),
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => opt_max(
                max_register_in_expr(cond),
                max_register_in_stmts(std::slice::from_ref(body.as_ref())),
            ),
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                let r_init = init.as_ref().and_then(|i| match i {
                    ForInit::Var(ds) => ds
                        .iter()
                        .filter_map(|d| opt_max(d.reg, d.init.as_ref().and_then(max_register_in_expr)))
                        .max(),
                    ForInit::Expr(e) => max_register_in_expr(e),
                });
                opt_max(
                    opt_max(r_init, cond.as_ref().and_then(max_register_in_expr)),
                    opt_max(
                        update.as_ref().and_then(max_register_in_expr),
                        max_register_in_stmts(std::slice::from_ref(body.as_ref())),
                    ),
                )
            }
            Stmt::ForIn {
                binding,
                object,
                body,
            } => {
                let rb = match binding {
                    ForInBinding::Var { reg, .. } => *reg,
                    ForInBinding::Target(e) => max_register_in_expr(e),
                };
                opt_max(
                    opt_max(rb, max_register_in_expr(object)),
                    max_register_in_stmts(std::slice::from_ref(body.as_ref())),
                )
            }
            Stmt::Switch {
                discriminant,
                cases,
            } => {
                let mut m = max_register_in_expr(discriminant);
                for c in cases {
                    m = opt_max(m, c.test.as_ref().and_then(max_register_in_expr));
                    m = opt_max(m, max_register_in_stmts(&c.body));
                }
                m
            }
            Stmt::Try {
                try_body,
                catch_clause,
                finally_body,
            } => {
                let mut m = max_register_in_stmts(try_body);
                if let Some(cc) = catch_clause {
                    m = opt_max(m, cc.reg);
                    m = opt_max(m, max_register_in_stmts(&cc.body));
                }
                if let Some(fb) = finally_body {
                    m = opt_max(m, max_register_in_stmts(fb));
                }
                m
            }
            Stmt::With { object, body } => {
                opt_max(max_register_in_expr(object), max_register_in_stmts(body))
            }
            Stmt::TellTarget { target, body } => {
                opt_max(max_register_in_expr(target), max_register_in_stmts(body))
            }
            Stmt::IfFrameLoaded { frame, body } => {
                opt_max(max_register_in_expr(frame), max_register_in_stmts(body))
            }
            Stmt::Labeled { stmt, .. } => max_register_in_stmts(std::slice::from_ref(stmt.as_ref())),
            Stmt::RawActions(raw) => max_register_in_raw(&raw.items),
            // Do not bleed nested function registers into outer function!
            Stmt::Function(_)
            | Stmt::Empty
            | Stmt::Break
            | Stmt::Continue
            | Stmt::BreakLabel(_)
            | Stmt::ContinueLabel(_) => None,
        };
        best = opt_max(best, cur);
    }
    best
}

fn max_register_in_expr(expr: &Expr) -> Option<u8> {
    match expr {
        Expr::Register(r) => Some(*r),
        Expr::Array(es) => es.iter().filter_map(max_register_in_expr).max(),
        Expr::Object(ps) => ps.iter().filter_map(|(_, v)| max_register_in_expr(v)).max(),
        Expr::Member { object, .. } => max_register_in_expr(object),
        Expr::Index { object, index } => {
            opt_max(max_register_in_expr(object), max_register_in_expr(index))
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => opt_max(
            max_register_in_expr(callee),
            args.iter().filter_map(max_register_in_expr).max(),
        ),
        Expr::Unary { expr, .. } => max_register_in_expr(expr),
        Expr::Update { target, .. } => max_register_in_expr(target),
        Expr::Binary { lhs, rhs, .. } | Expr::Assign { lhs, rhs, .. } => {
            opt_max(max_register_in_expr(lhs), max_register_in_expr(rhs))
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => opt_max(
            max_register_in_expr(cond),
            opt_max(
                max_register_in_expr(then_expr),
                max_register_in_expr(else_expr),
            ),
        ),
        Expr::Seq(es) => es.iter().filter_map(max_register_in_expr).max(),
        Expr::RawActions(raw) => max_register_in_raw(&raw.items),
        Expr::Function(_) => None,
        _ => None,
    }
}

fn max_register_in_raw(items: &[RawActionItem]) -> Option<u8> {
    let mut best = None;
    for it in items {
        let cur = match it {
            RawActionItem::StoreRegister(r) => Some(*r),
            RawActionItem::Push(vals) => vals
                .iter()
                .filter_map(|v| match v {
                    RawPushOperand::Register(r) => Some(*r),
                    _ => None,
                })
                .max(),
            RawActionItem::With(b) => max_register_in_raw(b),
            RawActionItem::Try {
                catch_target,
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                let mut m = match catch_target {
                    TryCatchTarget::Register(r) => Some(*r),
                    TryCatchTarget::Variable(_) => None,
                };
                m = opt_max(m, max_register_in_raw(try_body));
                if let Some(cb) = catch_body {
                    m = opt_max(m, max_register_in_raw(cb));
                }
                if let Some(fb) = finally_body {
                    m = opt_max(m, max_register_in_raw(fb));
                }
                m
            }
            _ => None,
        };
        best = opt_max(best, cur);
    }
    best
}

#[inline]
fn opt_max(a: Option<u8>, b: Option<u8>) -> Option<u8> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Returns `true` if `stmt` contains a `break;` targeting the immediately enclosing loop
/// (does not descend into inner loops, switches, or nested functions).
fn contains_unscoped_break(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Break => true,
        Stmt::Block(v) => v.iter().any(contains_unscoped_break),
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            contains_unscoped_break(then_branch)
                || else_branch
                    .as_deref()
                    .is_some_and(contains_unscoped_break)
        }
        Stmt::With { body, .. }
        | Stmt::TellTarget { body, .. }
        | Stmt::IfFrameLoaded { body, .. } => body.iter().any(contains_unscoped_break),
        Stmt::Try {
            try_body,
            catch_clause,
            finally_body,
        } => {
            try_body.iter().any(contains_unscoped_break)
                || catch_clause
                    .as_ref()
                    .is_some_and(|c| c.body.iter().any(contains_unscoped_break))
                || finally_body
                    .as_ref()
                    .is_some_and(|f| f.iter().any(contains_unscoped_break))
        }
        Stmt::Labeled { stmt, .. } => contains_unscoped_break(stmt),
        // Inner loops, switches, and functions capture their own `break`.
        Stmt::While { .. }
        | Stmt::DoWhile { .. }
        | Stmt::For { .. }
        | Stmt::ForIn { .. }
        | Stmt::Switch { .. }
        | Stmt::Function(_) => false,
        _ => false,
    }
}

fn contains_labeled_break(stmt: &Stmt, target_key: &[u8], rules: &SwfVersionRules) -> bool {
    match stmt {
        Stmt::BreakLabel(id) => rules.fold_ident_key(&id.raw) == target_key,
        Stmt::Block(v) => v.iter().any(|s| contains_labeled_break(s, target_key, rules)),
        Stmt::Labeled { stmt, .. } => contains_labeled_break(stmt, target_key, rules),
        Stmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            contains_labeled_break(then_branch, target_key, rules)
                || else_branch
                    .as_deref()
                    .is_some_and(|e| contains_labeled_break(e, target_key, rules))
        }
        Stmt::While { body, .. }
        | Stmt::DoWhile { body, .. }
        | Stmt::For { body, .. }
        | Stmt::ForIn { body, .. } => contains_labeled_break(body, target_key, rules),
        Stmt::Switch { cases, .. } => cases
            .iter()
            .any(|c| c.body.iter().any(|s| contains_labeled_break(s, target_key, rules))),
        Stmt::With { body, .. }
        | Stmt::TellTarget { body, .. }
        | Stmt::IfFrameLoaded { body, .. } => {
            body.iter().any(|s| contains_labeled_break(s, target_key, rules))
        }
        Stmt::Try {
            try_body,
            catch_clause,
            finally_body,
        } => {
            try_body
                .iter()
                .any(|s| contains_labeled_break(s, target_key, rules))
                || catch_clause
                    .as_ref()
                    .is_some_and(|c| c.body.iter().any(|s| contains_labeled_break(s, target_key, rules)))
                || finally_body
                    .as_ref()
                    .is_some_and(|f| f.iter().any(|s| contains_labeled_break(s, target_key, rules)))
        }
        Stmt::Function(_) => false,
        _ => false,
    }
}

fn is_repeatable_simple_expr(expr: &Expr) -> bool {
    matches!(
        expr,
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

#[derive(Default)]
struct FnBodyAnalysis {
    uses_this: bool,
    uses_arguments: bool,
    uses_super: bool,
    has_dynamic_scope: bool,
    own_idents: FxHashSet<Vec<u8>>,
    captured_by_inner: FxHashSet<Vec<u8>>,
    local_defined_keys: FxHashSet<Vec<u8>>,
    unannotated_var_order: Vec<Vec<u8>>,
}

fn analyze_fn_body(
    stmts: &[Stmt],
    rules: &SwfVersionRules,
    in_inner_fn: bool,
    out: &mut FnBodyAnalysis,
) {
    for s in stmts {
        match s {
            Stmt::Block(b) => analyze_fn_body(b, rules, in_inner_fn, out),
            Stmt::Labeled { stmt, .. } => {
                analyze_fn_body(std::slice::from_ref(stmt.as_ref()), rules, in_inner_fn, out)
            }
            Stmt::Var(decls) => {
                for d in decls {
                    let key = rules.fold_ident_key(&d.name.raw);
                    if !in_inner_fn {
                        if d.reg.is_none() {
                            out.local_defined_keys.insert(key.clone());
                            if !out.unannotated_var_order.contains(&key) {
                                out.unannotated_var_order.push(key);
                            }
                        }
                    } else {
                        out.captured_by_inner.insert(key);
                    }
                    if let Some(ref init) = d.init {
                        analyze_fn_expr(init, rules, in_inner_fn, out);
                    }
                }
            }
            Stmt::Function(f) => {
                if !in_inner_fn {
                    if let Some(ref n) = f.name {
                        out.local_defined_keys.insert(rules.fold_ident_key(&n.raw));
                    }
                }
                analyze_fn_body(&f.body, rules, true, out);
            }
            Stmt::Expr(e) | Stmt::Throw(e) => analyze_fn_expr(e, rules, in_inner_fn, out),
            Stmt::Return(Some(e)) => analyze_fn_expr(e, rules, in_inner_fn, out),
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                analyze_fn_expr(cond, rules, in_inner_fn, out);
                analyze_fn_body(
                    std::slice::from_ref(then_branch.as_ref()),
                    rules,
                    in_inner_fn,
                    out,
                );
                if let Some(eb) = else_branch {
                    analyze_fn_body(std::slice::from_ref(eb.as_ref()), rules, in_inner_fn, out);
                }
            }
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                analyze_fn_expr(cond, rules, in_inner_fn, out);
                analyze_fn_body(std::slice::from_ref(body.as_ref()), rules, in_inner_fn, out);
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                if let Some(fi) = init {
                    match fi {
                        ForInit::Var(ds) => {
                            for d in ds {
                                let key = rules.fold_ident_key(&d.name.raw);
                                if !in_inner_fn && d.reg.is_none() {
                                    out.local_defined_keys.insert(key.clone());
                                    if !out.unannotated_var_order.contains(&key) {
                                        out.unannotated_var_order.push(key);
                                    }
                                } else if in_inner_fn {
                                    out.captured_by_inner.insert(key);
                                }
                                if let Some(ref e) = d.init {
                                    analyze_fn_expr(e, rules, in_inner_fn, out);
                                }
                            }
                        }
                        ForInit::Expr(e) => analyze_fn_expr(e, rules, in_inner_fn, out),
                    }
                }
                if let Some(c) = cond {
                    analyze_fn_expr(c, rules, in_inner_fn, out);
                }
                if let Some(u) = update {
                    analyze_fn_expr(u, rules, in_inner_fn, out);
                }
                analyze_fn_body(std::slice::from_ref(body.as_ref()), rules, in_inner_fn, out);
            }
            Stmt::ForIn {
                binding,
                object,
                body,
            } => {
                match binding {
                    ForInBinding::Var { reg, name, .. } => {
                        let key = rules.fold_ident_key(&name.raw);
                        if !in_inner_fn && reg.is_none() {
                            out.local_defined_keys.insert(key.clone());
                            if !out.unannotated_var_order.contains(&key) {
                                out.unannotated_var_order.push(key);
                            }
                        } else if in_inner_fn {
                            out.captured_by_inner.insert(key);
                        }
                    }
                    ForInBinding::Target(e) => analyze_fn_expr(e, rules, in_inner_fn, out),
                }
                analyze_fn_expr(object, rules, in_inner_fn, out);
                analyze_fn_body(std::slice::from_ref(body.as_ref()), rules, in_inner_fn, out);
            }
            Stmt::Switch {
                discriminant,
                cases,
            } => {
                analyze_fn_expr(discriminant, rules, in_inner_fn, out);
                for c in cases {
                    if let Some(ref t) = c.test {
                        analyze_fn_expr(t, rules, in_inner_fn, out);
                    }
                    analyze_fn_body(&c.body, rules, in_inner_fn, out);
                }
            }
            Stmt::Try {
                try_body,
                catch_clause,
                finally_body,
            } => {
                if !in_inner_fn {
                    if catch_clause.as_ref().is_some_and(|c| c.reg.is_none()) {
                        out.has_dynamic_scope = true;
                    }
                }
                analyze_fn_body(try_body, rules, in_inner_fn, out);
                if let Some(cc) = catch_clause {
                    analyze_fn_body(&cc.body, rules, in_inner_fn, out);
                }
                if let Some(fb) = finally_body {
                    analyze_fn_body(fb, rules, in_inner_fn, out);
                }
            }
            Stmt::With { object, body } => {
                out.has_dynamic_scope = true;
                analyze_fn_expr(object, rules, in_inner_fn, out);
                analyze_fn_body(body, rules, in_inner_fn, out);
            }
            Stmt::TellTarget { target, body } => {
                out.has_dynamic_scope = true;
                analyze_fn_expr(target, rules, in_inner_fn, out);
                analyze_fn_body(body, rules, in_inner_fn, out);
            }
            Stmt::IfFrameLoaded { frame, body } => {
                analyze_fn_expr(frame, rules, in_inner_fn, out);
                analyze_fn_body(body, rules, in_inner_fn, out);
            }
            Stmt::RawActions(_) => {
                out.has_dynamic_scope = true;
            }
            _ => {}
        }
    }
}

fn analyze_fn_expr(
    expr: &Expr,
    rules: &SwfVersionRules,
    in_inner_fn: bool,
    out: &mut FnBodyAnalysis,
) {
    match expr {
        Expr::This => {
            if !in_inner_fn {
                out.uses_this = true;
            }
        }
        Expr::Super => {
            if !in_inner_fn {
                out.uses_super = true;
            }
        }
        Expr::Ident(id) => {
            let key = rules.fold_ident_key(&id.raw);
            if in_inner_fn {
                out.captured_by_inner.insert(key);
            } else {
                if id.as_str() == "this" || (rules.swf_version < 7 && id.as_str().eq_ignore_ascii_case("this")) {
                    out.uses_this = true;
                } else if id.as_str() == "arguments" || (rules.swf_version < 7 && id.as_str().eq_ignore_ascii_case("arguments")) {
                    out.uses_arguments = true;
                } else if id.as_str() == "super" || (rules.swf_version < 7 && id.as_str().eq_ignore_ascii_case("super")) {
                    out.uses_super = true;
                }
                out.own_idents.insert(key);
            }
        }
        Expr::Function(f) => {
            analyze_fn_body(&f.body, rules, true, out);
        }
        Expr::RawActions(_) => {
            out.has_dynamic_scope = true;
        }
        Expr::Call { callee, args } => {
            if matches!(callee.as_ref(), Expr::Ident(id) if id.as_str().eq_ignore_ascii_case("eval")) {
                out.has_dynamic_scope = true;
            }
            analyze_fn_expr(callee, rules, in_inner_fn, out);
            for a in args {
                analyze_fn_expr(a, rules, in_inner_fn, out);
            }
        }
        Expr::New { callee, args } => {
            analyze_fn_expr(callee, rules, in_inner_fn, out);
            for a in args {
                analyze_fn_expr(a, rules, in_inner_fn, out);
            }
        }
        Expr::Array(es) | Expr::Seq(es) => {
            for e in es {
                analyze_fn_expr(e, rules, in_inner_fn, out);
            }
        }
        Expr::Object(ps) => {
            for (_, v) in ps {
                analyze_fn_expr(v, rules, in_inner_fn, out);
            }
        }
        Expr::Member { object, .. } => analyze_fn_expr(object, rules, in_inner_fn, out),
        Expr::Index { object, index } => {
            analyze_fn_expr(object, rules, in_inner_fn, out);
            analyze_fn_expr(index, rules, in_inner_fn, out);
        }
        Expr::Unary { expr: e, .. } | Expr::Update { target: e, .. } => {
            analyze_fn_expr(e, rules, in_inner_fn, out)
        }
        Expr::Binary { lhs, rhs, .. } | Expr::Assign { lhs, rhs, .. } => {
            analyze_fn_expr(lhs, rules, in_inner_fn, out);
            analyze_fn_expr(rhs, rules, in_inner_fn, out);
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            analyze_fn_expr(cond, rules, in_inner_fn, out);
            analyze_fn_expr(then_expr, rules, in_inner_fn, out);
            analyze_fn_expr(else_expr, rules, in_inner_fn, out);
        }
        _ => {}
    }
}

fn mark_explicit_registers_in_stmts(stmts: &[Stmt], occupied: &mut [bool; 256]) {
    for s in stmts {
        match s {
            Stmt::Var(ds) => {
                for d in ds {
                    if let Some(r) = d.reg {
                        occupied[usize::from(r)] = true;
                    }
                    if let Some(ref e) = d.init {
                        mark_explicit_registers_in_expr(e, occupied);
                    }
                }
            }
            Stmt::Block(b) => mark_explicit_registers_in_stmts(b, occupied),
            Stmt::Labeled { stmt, .. } => {
                mark_explicit_registers_in_stmts(std::slice::from_ref(stmt.as_ref()), occupied)
            }
            Stmt::Expr(e) | Stmt::Throw(e) => mark_explicit_registers_in_expr(e, occupied),
            Stmt::Return(Some(e)) => mark_explicit_registers_in_expr(e, occupied),
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                mark_explicit_registers_in_expr(cond, occupied);
                mark_explicit_registers_in_stmts(
                    std::slice::from_ref(then_branch.as_ref()),
                    occupied,
                );
                if let Some(eb) = else_branch {
                    mark_explicit_registers_in_stmts(std::slice::from_ref(eb.as_ref()), occupied);
                }
            }
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                mark_explicit_registers_in_expr(cond, occupied);
                mark_explicit_registers_in_stmts(std::slice::from_ref(body.as_ref()), occupied);
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                if let Some(fi) = init {
                    match fi {
                        ForInit::Var(ds) => {
                            for d in ds {
                                if let Some(r) = d.reg {
                                    occupied[usize::from(r)] = true;
                                }
                                if let Some(ref e) = d.init {
                                    mark_explicit_registers_in_expr(e, occupied);
                                }
                            }
                        }
                        ForInit::Expr(e) => mark_explicit_registers_in_expr(e, occupied),
                    }
                }
                if let Some(c) = cond {
                    mark_explicit_registers_in_expr(c, occupied);
                }
                if let Some(u) = update {
                    mark_explicit_registers_in_expr(u, occupied);
                }
                mark_explicit_registers_in_stmts(std::slice::from_ref(body.as_ref()), occupied);
            }
            Stmt::ForIn {
                binding,
                object,
                body,
            } => {
                match binding {
                    ForInBinding::Var { reg: Some(r), .. } => occupied[usize::from(*r)] = true,
                    ForInBinding::Target(e) => mark_explicit_registers_in_expr(e, occupied),
                    _ => {}
                }
                mark_explicit_registers_in_expr(object, occupied);
                mark_explicit_registers_in_stmts(std::slice::from_ref(body.as_ref()), occupied);
            }
            Stmt::Switch {
                discriminant,
                cases,
            } => {
                mark_explicit_registers_in_expr(discriminant, occupied);
                for c in cases {
                    if let Some(ref t) = c.test {
                        mark_explicit_registers_in_expr(t, occupied);
                    }
                    mark_explicit_registers_in_stmts(&c.body, occupied);
                }
            }
            Stmt::Try {
                try_body,
                catch_clause,
                finally_body,
            } => {
                mark_explicit_registers_in_stmts(try_body, occupied);
                if let Some(cc) = catch_clause {
                    if let Some(r) = cc.reg {
                        occupied[usize::from(r)] = true;
                    }
                    mark_explicit_registers_in_stmts(&cc.body, occupied);
                }
                if let Some(fb) = finally_body {
                    mark_explicit_registers_in_stmts(fb, occupied);
                }
            }
            Stmt::With { object, body } => {
                mark_explicit_registers_in_expr(object, occupied);
                mark_explicit_registers_in_stmts(body, occupied);
            }
            Stmt::TellTarget { target, body } => {
                mark_explicit_registers_in_expr(target, occupied);
                mark_explicit_registers_in_stmts(body, occupied);
            }
            Stmt::IfFrameLoaded { frame, body } => {
                mark_explicit_registers_in_expr(frame, occupied);
                mark_explicit_registers_in_stmts(body, occupied);
            }
            Stmt::RawActions(raw) => mark_explicit_registers_in_raw(&raw.items, occupied),
            _ => {}
        }
    }
}

fn mark_explicit_registers_in_expr(expr: &Expr, occupied: &mut [bool; 256]) {
    match expr {
        Expr::Register(r) => occupied[usize::from(*r)] = true,
        Expr::Array(es) | Expr::Seq(es) => {
            for e in es {
                mark_explicit_registers_in_expr(e, occupied);
            }
        }
        Expr::Object(ps) => {
            for (_, v) in ps {
                mark_explicit_registers_in_expr(v, occupied);
            }
        }
        Expr::Member { object, .. } => mark_explicit_registers_in_expr(object, occupied),
        Expr::Index { object, index } => {
            mark_explicit_registers_in_expr(object, occupied);
            mark_explicit_registers_in_expr(index, occupied);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            mark_explicit_registers_in_expr(callee, occupied);
            for a in args {
                mark_explicit_registers_in_expr(a, occupied);
            }
        }
        Expr::Unary { expr: e, .. } | Expr::Update { target: e, .. } => {
            mark_explicit_registers_in_expr(e, occupied);
        }
        Expr::Binary { lhs, rhs, .. } | Expr::Assign { lhs, rhs, .. } => {
            mark_explicit_registers_in_expr(lhs, occupied);
            mark_explicit_registers_in_expr(rhs, occupied);
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            mark_explicit_registers_in_expr(cond, occupied);
            mark_explicit_registers_in_expr(then_expr, occupied);
            mark_explicit_registers_in_expr(else_expr, occupied);
        }
        Expr::RawActions(raw) => mark_explicit_registers_in_raw(&raw.items, occupied),
        _ => {}
    }
}

fn mark_explicit_registers_in_raw(items: &[RawActionItem], occupied: &mut [bool; 256]) {
    for it in items {
        match it {
            RawActionItem::StoreRegister(r) => occupied[usize::from(*r)] = true,
            RawActionItem::Push(vals) => {
                for v in vals {
                    if let RawPushOperand::Register(r) = v {
                        occupied[usize::from(*r)] = true;
                    }
                }
            }
            RawActionItem::With(b) => mark_explicit_registers_in_raw(b, occupied),
            RawActionItem::Try {
                catch_target,
                try_body,
                catch_body,
                finally_body,
                ..
            } => {
                if let TryCatchTarget::Register(r) = catch_target {
                    occupied[usize::from(*r)] = true;
                }
                mark_explicit_registers_in_raw(try_body, occupied);
                if let Some(cb) = catch_body {
                    mark_explicit_registers_in_raw(cb, occupied);
                }
                if let Some(fb) = finally_body {
                    mark_explicit_registers_in_raw(fb, occupied);
                }
            }
            _ => {}
        }
    }
}
