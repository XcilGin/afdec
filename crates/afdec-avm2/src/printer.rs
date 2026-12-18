//! `Afdec-AS3` Bijective Disambiguating Printer.
//!
//! Formats `Afdec-AS3` ASTs into clean, zero-noise standard ActionScript 3 while preserving
//! 100% bijective disambiguation on:
//! - Colliding/custom namespaces (`@ns#<id>` on declarations, `ns#<id>::` on accesses)
//! - Restricted/explicit multinames (`mn#<id>::`) and runtime namespaces (`rtqname(ns)::`)
//! - Colliding imported types from distinct packages (e.g. `flash.events.Event` vs `starling.events.Event`)
//! - Reserved keywords, invisible Unicode/control characters, and wild non-UTF-8 obfuscator bytes
//!   via lossless backtick escaping (`` `if` ``, `` `\u0001_id` ``, `` `\xFF\x01A` ``)
//! - Local `raw_bytecode(in: [...], out: [...], stack_delta: N) { ... }` blocks

use crate::ast::{
    AssignOp, BinaryOp, CatchClause, ClassDecl, ClassMember, ClosureExpr, CompilationUnit,
    ConstLiteral, Expr, FieldDecl, ForInBinding, Ident, InterfaceDecl, MetadataTag, MethodDecl,
    MethodKind, NamespaceDecl, ObjectKey, ParamDecl, PropName, PropQualifier, RawAsmItem,
    RawBytecodeBlock, RawInstr, RawLocalRef, RawOperand, RawPoolRef, Stmt, TopLevelDecl, TypeRef,
    UnaryOp, VarDeclarator, Visibility,
};
use crate::pool::AbcString;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::fmt::Write as _;
use std::sync::Arc;

/// Pre-computed compilation-unit printing context (reusable [`ImportTable`] across all class
/// members so whole-class surgical comparison runs in strictly linear $O(M)$ time instead of $O(M^2)$).
#[derive(Clone)]
pub struct UnitPrintContext {
    imports: Arc<ImportTable>,
}

impl UnitPrintContext {
    /// Builds the unit-wide import & collision-disambiguation table once for `unit`.
    pub fn for_unit(unit: &CompilationUnit) -> Self {
        Self {
            imports: Arc::new(ImportTable::build(unit)),
        }
    }

    /// Prints the entire [`CompilationUnit`] using this pre-built context.
    pub fn print_compilation_unit(&self, unit: &CompilationUnit) -> String {
        let mut p = Printer::with_imports(Arc::clone(&self.imports), 2048);
        p.write_compilation_unit(unit);
        p.out
    }

    /// Prints a [`MethodDecl`] within this unit's import context in $O(|\text{method}|)$ time.
    pub fn print_method_decl(&self, decl: &MethodDecl) -> String {
        let mut p = Printer::with_imports(Arc::clone(&self.imports), 512);
        p.write_method_decl(decl);
        p.out
    }

    /// Prints a [`ClassMember`] within this unit's import context in $O(|\text{member}|)$ time.
    pub fn print_class_member(&self, member: &ClassMember) -> String {
        let mut p = Printer::with_imports(Arc::clone(&self.imports), 256);
        p.write_class_member_top(member);
        p.out
    }
}

/// Prints a complete [`CompilationUnit`] to `Afdec-AS3` source text.
pub fn print_compilation_unit(unit: &CompilationUnit) -> String {
    UnitPrintContext::for_unit(unit).print_compilation_unit(unit)
}

/// Prints a single standalone [`MethodDecl`] to `Afdec-AS3` source text.
pub fn print_method_decl(decl: &MethodDecl) -> String {
    let mut p = Printer::standalone();
    p.write_method_decl(decl);
    p.out
}

/// Prints a [`MethodDecl`] using the [`ImportTable`] context of its enclosing [`CompilationUnit`].
pub fn print_method_decl_in_unit(unit: &CompilationUnit, decl: &MethodDecl) -> String {
    UnitPrintContext::for_unit(unit).print_method_decl(decl)
}

/// Prints a single [`ClassMember`] using the [`ImportTable`] context of its enclosing [`CompilationUnit`].
pub fn print_class_member_in_unit(unit: &CompilationUnit, member: &ClassMember) -> String {
    UnitPrintContext::for_unit(unit).print_class_member(member)
}

/// Prints a single [`Stmt`] to `Afdec-AS3` source text.
pub fn print_stmt(stmt: &Stmt) -> String {
    let mut p = Printer::standalone();
    p.write_stmt(stmt);
    p.out
}

/// Prints a [`TypeRef`] standalone (without import aliasing) for fast outline summaries.
pub fn print_typeref_standalone(ty: &TypeRef) -> String {
    let mut p = Printer::standalone();
    p.write_typeref(ty);
    p.out
}

/// Prints a single [`Expr`] to `Afdec-AS3` source text.
pub fn print_expr(expr: &Expr) -> String {
    let mut p = Printer::standalone();
    p.write_expr(expr, 0);
    p.out
}

/// Formats an [`AbcString`] as either a clean bare AS3 identifier or a lossless backtick-escaped
/// identifier (`` `...` `` with `\uXXXX` / `\xXX` escapes).
pub fn format_ident(s: &AbcString) -> String {
    if is_valid_bare_ident(s) {
        s.as_str().to_owned()
    } else {
        format_backtick_ident(s)
    }
}

/// Formats an [`AbcString`] as a double-quoted lossless string literal (`"..."`).
pub fn format_string_lit(s: &AbcString) -> String {
    let mut out = String::with_capacity(s.byte_len() + 2);
    out.push('"');
    if !s.is_valid_utf8() {
        for &b in s.raw_bytes() {
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                0x20..=0x7E => out.push(b as char),
                _ => {
                    let _ = write!(out, "\\x{b:02X}");
                }
            }
        }
    } else {
        for ch in s.as_str().chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\0' => out.push_str("\\u0000"),
                c if is_control_or_invisible(c) => {
                    let code = c as u32;
                    if code <= 0xFFFF {
                        let _ = write!(out, "\\u{code:04X}");
                    } else {
                        let _ = write!(out, "\\u{{{code:X}}}");
                    }
                }
                c => out.push(c),
            }
        }
    }
    out.push('"');
    out
}

/// Returns `true` if `s` can be printed as an unescaped AS3 identifier without backticks.
pub fn is_valid_bare_ident(s: &AbcString) -> bool {
    if !s.is_valid_utf8() || s.is_empty() {
        return false;
    }
    let st = s.as_str();
    if is_reserved_keyword(st) {
        return false;
    }
    let mut chars = st.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !is_ident_start(first) {
        return false;
    }
    chars.all(is_ident_continue)
}

#[inline]
fn is_ident_start(c: char) -> bool {
    if is_control_or_invisible(c) || c.is_whitespace() {
        return false;
    }
    c.is_ascii_alphabetic() || c == '_' || c == '$' || (!c.is_ascii() && c.is_alphabetic())
}

#[inline]
fn is_ident_continue(c: char) -> bool {
    if is_control_or_invisible(c) || c.is_whitespace() {
        return false;
    }
    c.is_ascii_alphanumeric() || c == '_' || c == '$' || (!c.is_ascii() && c.is_alphanumeric())
}

#[inline]
pub(crate) fn is_control_or_invisible(c: char) -> bool {
    let cp = c as u32;
    cp < 0x20
        || (0x7F..=0x9F).contains(&cp)
        || (0x200B..=0x200F).contains(&cp)
        || (0x2028..=0x202F).contains(&cp)
        || (0x2060..=0x206F).contains(&cp)
        || cp == 0xFEFF
        || cp == 0xFFFD
}

/// Returns `true` if `s` is an AS3 reserved keyword or `Afdec-AS3` reserved form.
pub fn is_reserved_keyword(s: &str) -> bool {
    matches!(
        s,
        "as" | "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "function"
            | "if"
            | "implements"
            | "import"
            | "in"
            | "instanceof"
            | "interface"
            | "internal"
            | "is"
            | "native"
            | "new"
            | "null"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "return"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "use"
            | "var"
            | "void"
            | "while"
            | "with"
            | "raw_bytecode"
            | "rtqname"
            | "undefined"
            | "NaN"
            | "Infinity"
            | "static"
            | "final"
            | "override"
            | "dynamic"
            | "namespace"
    )
}

fn format_backtick_ident(s: &AbcString) -> String {
    let mut out = String::with_capacity(s.byte_len() + 2);
    out.push('`');
    if !s.is_valid_utf8() {
        for &b in s.raw_bytes() {
            match b {
                b'`' => out.push_str("\\`"),
                b'\\' => out.push_str("\\\\"),
                0x20..=0x7E => out.push(b as char),
                _ => {
                    let _ = write!(out, "\\x{b:02X}");
                }
            }
        }
    } else {
        for ch in s.as_str().chars() {
            match ch {
                '`' => out.push_str("\\`"),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if is_control_or_invisible(c) => {
                    let code = c as u32;
                    if code <= 0xFFFF {
                        let _ = write!(out, "\\u{code:04X}");
                    } else {
                        let _ = write!(out, "\\u{{{code:X}}}");
                    }
                }
                c => out.push(c),
            }
        }
    }
    out.push('`');
    out
}

// ============================================================================
// Import Collector & Collision Resolver
// ============================================================================

struct ImportTable {
    /// Sorted list of fully-qualified imports to emit (`"flash.display.Sprite"`).
    imports_to_emit: Vec<String>,
    /// Fully-qualified name -> short name (ONLY for non-colliding imports!).
    short_aliases: FxHashMap<String, String>,
    /// First dotted segment of keys in `short_aliases` (e.g. `"flash"`) for $O(1)$ root rejection.
    alias_roots: FxHashSet<String>,
}

impl ImportTable {
    fn empty() -> Self {
        Self {
            imports_to_emit: Vec::new(),
            short_aliases: FxHashMap::default(),
            alias_roots: FxHashSet::default(),
        }
    }

    fn build(unit: &CompilationUnit) -> Self {
        let current_pkg = unit
            .package
            .name
            .as_ref()
            .map(|s| s.as_str().to_owned())
            .unwrap_or_default();

        // Collect names declared inside this unit so external imports never shadow own class names
        let mut local_decl_names: FxHashSet<String> = FxHashSet::default();
        for item in unit
            .package
            .items
            .iter()
            .chain(unit.out_of_package_items.iter())
        {
            match item {
                TopLevelDecl::Class(c) => {
                    local_decl_names.insert(c.name.as_str().to_owned());
                }
                TopLevelDecl::Interface(i) => {
                    local_decl_names.insert(i.name.as_str().to_owned());
                }
                TopLevelDecl::Function(f) => {
                    local_decl_names.insert(f.name.as_str().to_owned());
                }
                TopLevelDecl::Var(v) => {
                    local_decl_names.insert(v.name.as_str().to_owned());
                }
                TopLevelDecl::Namespace(n) => {
                    local_decl_names.insert(n.name.as_str().to_owned());
                }
                TopLevelDecl::ScriptInit(_) => {}
            }
        }

        // Collect all qualified TypeRef references `(pkg, name)` across the unit
        let mut refs: FxHashSet<(String, String)> = FxHashSet::default();
        for imp in &unit.package.imports {
            if !imp.wildcard {
                if let Some(name) = imp.imported_name() {
                    let pkg = imp.package_uri();
                    if !pkg.is_empty() && pkg != "__AS3__.vec" {
                        refs.insert((pkg, name.to_owned()));
                    }
                }
            }
        }
        collect_unit_type_refs(unit, &mut refs);

        // Group by short name to detect cross-package collisions (e.g. flash.events.Event vs starling.events.Event)
        let mut short_to_pkgs: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
        for (pkg, name) in &refs {
            if pkg.is_empty() || pkg == "__AS3__.vec" {
                continue;
            }
            short_to_pkgs
                .entry(name.clone())
                .or_default()
                .insert(pkg.clone());
        }

        let mut imports_to_emit = Vec::new();
        let mut short_aliases = FxHashMap::default();
        let mut alias_roots = FxHashSet::default();

        for (pkg, name) in refs {
            if pkg.is_empty() || pkg == "__AS3__.vec" {
                continue;
            }
            let fq = format!("{pkg}.{name}");
            if pkg == current_pkg {
                // Same package: use short name if declared locally in this unit or not colliding
                // with another package.
                if local_decl_names.contains(&name)
                    || short_to_pkgs.get(&name).map_or(true, |s| s.len() <= 1)
                {
                    if let Some(root_seg) = fq.split('.').next() {
                        alias_roots.insert(root_seg.to_owned());
                    }
                    short_aliases.insert(fq, name);
                }
                continue;
            }
            let collides = short_to_pkgs.get(&name).is_some_and(|s| s.len() > 1)
                || local_decl_names.contains(&name);
            if !collides && is_clean_dotted_path(&fq) {
                imports_to_emit.push(fq.clone());
                if let Some(root_seg) = fq.split('.').next() {
                    alias_roots.insert(root_seg.to_owned());
                }
                short_aliases.insert(fq, name);
            }
        }

        imports_to_emit.sort();
        imports_to_emit.dedup();

        Self {
            imports_to_emit,
            short_aliases,
            alias_roots,
        }
    }
}

fn is_clean_dotted_path(fq: &str) -> bool {
    !fq.is_empty()
        && fq
            .split('.')
            .all(|seg| is_valid_bare_ident(&AbcString::from_utf8(seg)))
}

fn collect_unit_type_refs(unit: &CompilationUnit, out: &mut FxHashSet<(String, String)>) {
    for item in unit
        .package
        .items
        .iter()
        .chain(unit.out_of_package_items.iter())
    {
        match item {
            TopLevelDecl::Class(c) => {
                if let Some(ref s) = c.super_name {
                    collect_typeref(s, out);
                }
                for i in &c.interfaces {
                    collect_typeref(i, out);
                }
                for m in &c.members {
                    collect_class_member_types(m, out);
                }
            }
            TopLevelDecl::Interface(i) => {
                for e in &i.extends {
                    collect_typeref(e, out);
                }
                for m in &i.members {
                    collect_class_member_types(m, out);
                }
            }
            TopLevelDecl::Function(m) => collect_method_types(m, out),
            TopLevelDecl::Var(f) => {
                collect_typeref(&f.ty, out);
                if let Some(ref init) = f.init {
                    collect_expr_types(init, out);
                }
            }
            TopLevelDecl::ScriptInit(stmts) => {
                for s in stmts {
                    collect_stmt_types(s, out);
                }
            }
            TopLevelDecl::Namespace(_) => {}
        }
    }
}

fn collect_class_member_types(m: &ClassMember, out: &mut FxHashSet<(String, String)>) {
    match m {
        ClassMember::Field(f) => {
            collect_typeref(&f.ty, out);
            if let Some(ref init) = f.init {
                collect_expr_types(init, out);
            }
        }
        ClassMember::Method(md) => collect_method_types(md, out),
        ClassMember::StaticInit(stmts) => {
            for s in stmts {
                collect_stmt_types(s, out);
            }
        }
        ClassMember::Namespace(_) | ClassMember::UseNamespace(_) => {}
    }
}

fn collect_method_types(m: &MethodDecl, out: &mut FxHashSet<(String, String)>) {
    for p in &m.params {
        collect_typeref(&p.ty, out);
    }
    collect_typeref(&m.return_type, out);
    if let Some(ref body) = m.body {
        for s in body {
            collect_stmt_types(s, out);
        }
    }
}

fn collect_typeref(t: &TypeRef, out: &mut FxHashSet<(String, String)>) {
    match t {
        TypeRef::Any | TypeRef::Void => {}
        TypeRef::Named {
            parts,
            ns_anchor: None,
            mn_anchor: None,
        } if parts.len() >= 2 => {
            let pkg = parts[..parts.len() - 1]
                .iter()
                .map(Ident::as_str)
                .collect::<Vec<_>>()
                .join(".");
            let name = parts.last().unwrap().as_str().to_owned();
            out.insert((pkg, name));
        }
        TypeRef::Named { .. } => {}
        TypeRef::Parameterized { base, params } => {
            collect_typeref(base, out);
            for p in params {
                collect_typeref(p, out);
            }
        }
    }
}

fn collect_stmt_types(root: &Stmt, out: &mut FxHashSet<(String, String)>) {
    let mut stmt_stack: Vec<&Stmt> = vec![root];
    let mut expr_stack: Vec<&Expr> = Vec::new();
    drain_type_worklists(&mut stmt_stack, &mut expr_stack, out);
}

fn collect_expr_types(root: &Expr, out: &mut FxHashSet<(String, String)>) {
    let mut stmt_stack: Vec<&Stmt> = Vec::new();
    let mut expr_stack: Vec<&Expr> = vec![root];
    drain_type_worklists(&mut stmt_stack, &mut expr_stack, out);
}

fn drain_type_worklists<'a>(
    stmt_stack: &mut Vec<&'a Stmt>,
    expr_stack: &mut Vec<&'a Expr>,
    out: &mut FxHashSet<(String, String)>,
) {
    loop {
        if let Some(s) = stmt_stack.pop() {
            match s {
                Stmt::Block(ss) => stmt_stack.extend(ss.iter()),
                Stmt::With { object, body } => {
                    expr_stack.push(object);
                    stmt_stack.extend(body.iter());
                }
                Stmt::VarDecl { decls, .. } => {
                    for d in decls {
                        collect_typeref(&d.ty, out);
                        if let Some(ref init) = d.init {
                            expr_stack.push(init);
                        }
                    }
                }
                Stmt::Expr(e) | Stmt::Throw(e) | Stmt::DefaultXmlNamespace(e) => {
                    expr_stack.push(e);
                }
                Stmt::Return(Some(e)) => expr_stack.push(e),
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
                        ForInBinding::Var { ty, .. } => collect_typeref(ty, out),
                        ForInBinding::Target(e) => expr_stack.push(e),
                    }
                    expr_stack.push(object);
                    stmt_stack.extend(body.iter());
                }
                Stmt::Switch { expr, cases, .. } => {
                    expr_stack.push(expr);
                    for c in cases {
                        for lbl in c.labels.iter().flatten() {
                            expr_stack.push(lbl);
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
                        collect_typeref(&c.ty, out);
                        stmt_stack.extend(c.body.iter());
                    }
                    if let Some(fb) = finally_body {
                        stmt_stack.extend(fb.iter());
                    }
                }
                Stmt::Labeled { stmt, .. } => stmt_stack.push(stmt),
                Stmt::RawBytecode(rb) => {
                    for v in rb.inputs.iter().chain(rb.outputs.iter()) {
                        collect_typeref(&v.ty, out);
                    }
                }
                Stmt::Return(None)
                | Stmt::Break(_)
                | Stmt::Continue(_)
                | Stmt::UseNamespace(_)
                | Stmt::Empty => {}
            }
        } else if let Some(e) = expr_stack.pop() {
            match e {
                Expr::IsType { expr, ty }
                | Expr::AsType { expr, ty }
                | Expr::Coerce { expr, ty } => {
                    expr_stack.push(expr);
                    collect_typeref(ty, out);
                }
                Expr::ApplyType { base, params } => {
                    expr_stack.push(base);
                    for p in params {
                        collect_typeref(p, out);
                    }
                }
                Expr::VectorLit { elem_ty, elems } => {
                    collect_typeref(elem_ty, out);
                    expr_stack.extend(elems.iter());
                }
                Expr::Function(c) => {
                    for p in &c.params {
                        collect_typeref(&p.ty, out);
                    }
                    collect_typeref(&c.return_type, out);
                    stmt_stack.extend(c.body.iter());
                }
                Expr::ArrayLit(es) | Expr::SuperCall(es) | Expr::Comma(es) => {
                    expr_stack.extend(es.iter());
                }
                Expr::ObjectLit(pairs) => {
                    for (k, v) in pairs {
                        if let ObjectKey::Computed(ke) = k {
                            expr_stack.push(ke);
                        }
                        expr_stack.push(v);
                    }
                }
                Expr::Member { object, prop } | Expr::Descendants { object, prop } => {
                    expr_stack.push(object);
                    push_prop_type_exprs(prop, expr_stack);
                }
                Expr::Lexical(prop) | Expr::SuperMember(prop) => {
                    push_prop_type_exprs(prop, expr_stack);
                }
                Expr::Call { callee, args } | Expr::New { callee, args } => {
                    expr_stack.push(callee);
                    expr_stack.extend(args.iter());
                }
                Expr::SuperMethodCall { prop, args } => {
                    push_prop_type_exprs(prop, expr_stack);
                    expr_stack.extend(args.iter());
                }
                Expr::Unary { expr, .. } | Expr::Delete(expr) => expr_stack.push(expr),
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
                Expr::Intrinsic { args, .. } => expr_stack.extend(args.iter()),
                _ => {}
            }
        } else {
            break;
        }
    }
}

fn push_prop_type_exprs<'a>(p: &'a PropName, expr_stack: &mut Vec<&'a Expr>) {
    match p {
        PropName::Ident {
            ns: PropQualifier::Rtqname(e),
            ..
        } => expr_stack.push(e),
        PropName::Ident { .. } => {}
        PropName::Computed { ns, expr, .. } => {
            if let PropQualifier::Rtqname(ne) = ns {
                expr_stack.push(ne);
            }
            expr_stack.push(expr);
        }
    }
}

// ============================================================================
// Printer Implementation
// ============================================================================

struct Printer {
    out: String,
    indent: usize,
    imports: Arc<ImportTable>,
}

impl Printer {
    fn with_imports(imports: Arc<ImportTable>, cap: usize) -> Self {
        Self {
            out: String::with_capacity(cap),
            indent: 0,
            imports,
        }
    }

    fn standalone() -> Self {
        Self {
            out: String::with_capacity(512),
            indent: 0,
            imports: Arc::new(ImportTable::empty()),
        }
    }

    fn write_class_member_top(&mut self, member: &ClassMember) {
        match member {
            ClassMember::Field(f) => self.write_field_decl(f),
            ClassMember::Method(m) => self.write_method_decl(m),
            ClassMember::Namespace(n) => self.write_namespace_decl(n),
            ClassMember::UseNamespace(id) => {
                self.out.push_str("use namespace ");
                self.out.push_str(id.as_str());
                self.out.push_str(";\n");
            }
            ClassMember::StaticInit(stmts) => {
                self.out.push_str("static {\n");
                self.indent += 1;
                for s in stmts {
                    self.write_stmt(s);
                }
                self.indent -= 1;
                self.out.push_str("}\n");
            }
        }
    }

    fn write_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
    }

    fn write_ident(&mut self, id: &Ident) {
        self.out.push_str(&format_ident(&id.raw));
    }

    fn write_compilation_unit(&mut self, unit: &CompilationUnit) {
        self.out.push_str("package");
        if let Some(ref pkg) = unit.package.name {
            if !pkg.is_empty() {
                self.out.push(' ');
                self.write_dotted_pkg(pkg);
            }
        }
        self.out.push_str(" {\n");
        self.indent += 1;

        let imports = Arc::clone(&self.imports);
        for imp in &imports.imports_to_emit {
            self.write_indent();
            let _ = writeln!(self.out, "import {imp};");
        }
        for ns_id in &unit.package.use_namespaces {
            self.write_indent();
            self.out.push_str("use namespace ");
            self.write_ident(ns_id);
            self.out.push_str(";\n");
        }
        if (!imports.imports_to_emit.is_empty() || !unit.package.use_namespaces.is_empty())
            && !unit.package.items.is_empty()
        {
            self.out.push('\n');
        }

        for (i, item) in unit.package.items.iter().enumerate() {
            if i > 0 {
                self.out.push('\n');
            }
            self.write_top_level_decl(item);
        }

        self.indent -= 1;
        self.out.push_str("}\n");

        if !unit.out_of_package_imports.is_empty()
            || !unit.out_of_package_use_namespaces.is_empty()
        {
            self.out.push('\n');
            for imp in &unit.out_of_package_imports {
                self.out.push_str("import ");
                for (i, seg) in imp.path.iter().enumerate() {
                    if i > 0 {
                        self.out.push('.');
                    }
                    self.write_ident(seg);
                }
                if imp.wildcard {
                    self.out.push_str(".*");
                }
                self.out.push_str(";\n");
            }
            for ns_id in &unit.out_of_package_use_namespaces {
                self.out.push_str("use namespace ");
                self.write_ident(ns_id);
                self.out.push_str(";\n");
            }
        }

        for item in &unit.out_of_package_items {
            self.out.push('\n');
            self.write_top_level_decl(item);
        }
    }

    fn write_dotted_pkg(&mut self, pkg: &AbcString) {
        if pkg.is_valid_utf8() {
            for (i, seg) in pkg.as_str().split('.').enumerate() {
                if i > 0 {
                    self.out.push('.');
                }
                self.out.push_str(&format_ident(&AbcString::from_utf8(seg)));
            }
        } else {
            self.out.push_str(&format_ident(pkg));
        }
    }

    fn write_top_level_decl(&mut self, decl: &TopLevelDecl) {
        match decl {
            TopLevelDecl::Class(c) => self.write_class_decl(c),
            TopLevelDecl::Interface(i) => self.write_interface_decl(i),
            TopLevelDecl::Function(m) => self.write_method_decl(m),
            TopLevelDecl::Var(f) => self.write_field_decl(f),
            TopLevelDecl::Namespace(n) => self.write_namespace_decl(n),
            TopLevelDecl::ScriptInit(stmts) => {
                for s in stmts {
                    self.write_stmt(s);
                }
            }
        }
    }

    fn write_metadata_list(&mut self, tags: &[MetadataTag]) {
        for tag in tags {
            self.write_indent();
            self.out.push('[');
            self.write_ident(&tag.name);
            if !tag.items.is_empty() {
                self.out.push('(');
                for (i, item) in tag.items.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    if let Some(ref k) = item.key {
                        self.write_ident(k);
                        self.out.push('=');
                    }
                    self.out.push_str(&format_string_lit(&item.value));
                }
                self.out.push(')');
            }
            self.out.push_str("]\n");
        }
    }

    fn write_visibility_and_anchor(&mut self, vis: &Visibility, anchor: Option<u32>) {
        let has_vis = match vis {
            Visibility::Public => {
                self.out.push_str("public");
                true
            }
            Visibility::Private => {
                self.out.push_str("private");
                true
            }
            Visibility::Protected => {
                self.out.push_str("protected");
                true
            }
            Visibility::Internal => {
                self.out.push_str("internal");
                true
            }
            Visibility::Custom(id) => {
                self.write_ident(id);
                true
            }
            Visibility::Default => false,
        };
        if let Some(ns_id) = anchor {
            let _ = write!(self.out, "@ns#{ns_id}");
            self.out.push(' ');
        } else if has_vis {
            self.out.push(' ');
        }
    }

    fn write_class_decl(&mut self, c: &ClassDecl) {
        self.write_metadata_list(&c.metadata);
        self.write_indent();
        self.write_visibility_and_anchor(&c.visibility, c.ns_anchor);
        if c.is_final {
            self.out.push_str("final ");
        }
        if c.is_dynamic {
            self.out.push_str("dynamic ");
        }
        self.out.push_str("class ");
        self.write_ident(&c.name);
        if let Some(ref sup) = c.super_name {
            self.out.push_str(" extends ");
            self.write_typeref(sup);
        }
        if !c.interfaces.is_empty() {
            self.out.push_str(" implements ");
            for (i, intf) in c.interfaces.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.write_typeref(intf);
            }
        }
        self.out.push_str(" {\n");
        self.indent += 1;

        let mut prev_was_method = false;
        for (i, m) in c.members.iter().enumerate() {
            let is_method = matches!(m, ClassMember::Method(_) | ClassMember::StaticInit(_));
            if i > 0 && (is_method || prev_was_method) {
                self.out.push('\n');
            }
            match m {
                ClassMember::Field(f) => self.write_field_decl(f),
                ClassMember::Method(md) => self.write_method_decl(md),
                ClassMember::Namespace(ns) => self.write_namespace_decl(ns),
                ClassMember::UseNamespace(ns_id) => {
                    self.write_indent();
                    self.out.push_str("use namespace ");
                    self.write_ident(ns_id);
                    self.out.push_str(";\n");
                }
                ClassMember::StaticInit(stmts) => {
                    self.write_indent();
                    self.out.push_str("static {\n");
                    self.indent += 1;
                    for s in stmts {
                        self.write_stmt(s);
                    }
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push_str("}\n");
                }
            }
            prev_was_method = is_method;
        }

        self.indent -= 1;
        self.write_indent();
        self.out.push_str("}\n");
    }

    fn write_interface_decl(&mut self, iface: &InterfaceDecl) {
        self.write_metadata_list(&iface.metadata);
        self.write_indent();
        self.write_visibility_and_anchor(&iface.visibility, iface.ns_anchor);
        self.out.push_str("interface ");
        self.write_ident(&iface.name);
        if !iface.extends.is_empty() {
            self.out.push_str(" extends ");
            for (i, ext) in iface.extends.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.write_typeref(ext);
            }
        }
        self.out.push_str(" {\n");
        self.indent += 1;
        for m in &iface.members {
            if let ClassMember::Method(md) = m {
                self.write_method_decl(md);
            }
        }
        self.indent -= 1;
        self.write_indent();
        self.out.push_str("}\n");
    }

    fn write_field_decl(&mut self, f: &FieldDecl) {
        self.write_metadata_list(&f.metadata);
        self.write_indent();
        self.write_visibility_and_anchor(&f.visibility, f.ns_anchor);
        if f.is_static {
            self.out.push_str("static ");
        }
        self.out.push_str(if f.is_const { "const " } else { "var " });
        self.write_ident(&f.name);
        self.out.push(':');
        self.write_typeref(&f.ty);
        if let Some(ref init) = f.init {
            self.out.push_str(" = ");
            self.write_expr(init, 2);
        }
        self.out.push_str(";\n");
    }

    fn write_namespace_decl(&mut self, n: &NamespaceDecl) {
        self.write_metadata_list(&n.metadata);
        self.write_indent();
        self.write_visibility_and_anchor(&n.visibility, n.ns_anchor);
        if n.is_static {
            self.out.push_str("static ");
        }
        self.out.push_str("namespace ");
        self.write_ident(&n.name);
        if let Some(ref uri) = n.uri {
            self.out.push_str(" = ");
            self.out.push_str(&format_string_lit(uri));
        }
        self.out.push_str(";\n");
    }

    fn write_method_decl(&mut self, m: &MethodDecl) {
        self.write_metadata_list(&m.metadata);
        self.write_indent();
        if m.is_override {
            self.out.push_str("override ");
        }
        self.write_visibility_and_anchor(&m.visibility, m.ns_anchor);
        if m.is_static {
            self.out.push_str("static ");
        }
        if m.is_final {
            self.out.push_str("final ");
        }
        if m.is_native {
            self.out.push_str("native ");
        }
        self.out.push_str("function ");
        match m.kind {
            MethodKind::Getter => self.out.push_str("get "),
            MethodKind::Setter => self.out.push_str("set "),
            MethodKind::Normal | MethodKind::Constructor => {}
        }
        self.write_ident(&m.name);
        self.write_params(&m.params, m.rest_param.as_ref());
        if m.kind != MethodKind::Constructor {
            self.out.push(':');
            self.write_typeref(&m.return_type);
        }
        if let Some(ref stmts) = m.body {
            self.out.push_str(" {\n");
            self.indent += 1;
            for s in stmts {
                self.write_stmt(s);
            }
            self.indent -= 1;
            self.write_indent();
            self.out.push_str("}\n");
        } else {
            self.out.push_str(";\n");
        }
    }

    fn write_params(&mut self, params: &[ParamDecl], rest: Option<&Ident>) {
        self.out.push('(');
        for (i, p) in params.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            self.write_ident(&p.name);
            self.out.push(':');
            self.write_typeref(&p.ty);
            if let Some(ref def) = p.default_val {
                self.out.push_str(" = ");
                self.write_const_literal(def);
            }
        }
        if let Some(r) = rest {
            if !params.is_empty() {
                self.out.push_str(", ");
            }
            self.out.push_str("...");
            self.write_ident(r);
        }
        self.out.push(')');
    }

    fn write_const_literal(&mut self, lit: &ConstLiteral) {
        match lit {
            ConstLiteral::Int(v) => {
                let _ = write!(self.out, "{v}");
            }
            ConstLiteral::Uint(v) => {
                let _ = write!(self.out, "{v}");
            }
            ConstLiteral::Double(bits) => self.write_double_bits(*bits),
            ConstLiteral::String(s) => self.out.push_str(&format_string_lit(s)),
            ConstLiteral::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            ConstLiteral::Null => self.out.push_str("null"),
            ConstLiteral::Undefined => self.out.push_str("undefined"),
            ConstLiteral::Namespace(id) => {
                let _ = write!(self.out, "ns#{id}");
            }
        }
    }

    fn write_typeref(&mut self, t: &TypeRef) {
        match t {
            TypeRef::Any => self.out.push('*'),
            TypeRef::Void => self.out.push_str("void"),
            TypeRef::Named {
                parts,
                ns_anchor,
                mn_anchor,
            } => {
                if let Some(mn_id) = mn_anchor {
                    let _ = write!(self.out, "mn#{mn_id}::");
                } else if let Some(ns_id) = ns_anchor {
                    let _ = write!(self.out, "ns#{ns_id}::");
                }
                if ns_anchor.is_none() && mn_anchor.is_none() && parts.len() >= 2 {
                    let fq = parts
                        .iter()
                        .map(Ident::as_str)
                        .collect::<Vec<_>>()
                        .join(".");
                    if let Some(short) = self.imports.short_aliases.get(&fq) {
                        self.out.push_str(&format_ident(&AbcString::from_utf8(short)));
                        return;
                    }
                }
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        self.out.push('.');
                    }
                    self.write_ident(part);
                }
            }
            TypeRef::Parameterized { base, params } => {
                self.write_typeref(base);
                self.out.push_str(".<");
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_typeref(p);
                }
                self.out.push('>');
            }
        }
    }

    // ------------------------------------------------------------------------
    // Statements (Explicit Heap Work-Stack -> $O(1)$ Call-Stack Depth)
    // ------------------------------------------------------------------------

    fn write_stmt(&mut self, root_stmt: &Stmt) {
        enum PrintTask<'a> {
            Stmt(&'a Stmt),
            StmtSlice {
                slice: &'a [Stmt],
                idx: usize,
            },
            IfArm {
                cond: &'a Expr,
                then_branch: &'a [Stmt],
                else_branch: Option<&'a [Stmt]>,
                open_else_blocks: usize,
            },
            IndentAndIfArm {
                cond: &'a Expr,
                then_branch: &'a [Stmt],
                else_branch: Option<&'a [Stmt]>,
                open_else_blocks: usize,
            },
            IfAfterThen {
                else_branch: Option<&'a [Stmt]>,
                open_else_blocks: usize,
            },
            FinishIfChain {
                close_else_brace: bool,
                open_else_blocks: usize,
            },
            SwitchCases {
                cases: &'a [crate::ast::SwitchCase],
                idx: usize,
            },
            CatchSlice {
                catches: &'a [CatchClause],
                idx: usize,
            },
            FinallyBlock(&'a [Stmt]),
            CloseBraceNewline,
            CloseBraceNoNewline,
            CloseDoWhile(&'a Expr),
            DedentOnly,
            RawNewline,
        }

        let mut stack: Vec<PrintTask<'_>> = vec![PrintTask::Stmt(root_stmt)];

        while let Some(task) = stack.pop() {
            match task {
                PrintTask::StmtSlice { slice, idx } => {
                    if idx < slice.len() {
                        stack.push(PrintTask::StmtSlice {
                            slice,
                            idx: idx + 1,
                        });
                        stack.push(PrintTask::Stmt(&slice[idx]));
                    }
                }
                PrintTask::CloseBraceNewline => {
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push_str("}\n");
                }
                PrintTask::CloseBraceNoNewline => {
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push('}');
                }
                PrintTask::CloseDoWhile(cond) => {
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push_str("} while (");
                    self.write_expr(cond, 0);
                    self.out.push_str(");\n");
                }
                PrintTask::DedentOnly => {
                    self.indent -= 1;
                }
                PrintTask::RawNewline => {
                    self.out.push('\n');
                }
                PrintTask::IndentAndIfArm {
                    cond,
                    then_branch,
                    else_branch,
                    open_else_blocks,
                } => {
                    self.write_indent();
                    stack.push(PrintTask::IfArm {
                        cond,
                        then_branch,
                        else_branch,
                        open_else_blocks,
                    });
                }
                PrintTask::IfArm {
                    cond,
                    then_branch,
                    else_branch,
                    open_else_blocks,
                } => {
                    self.out.push_str("if (");
                    self.write_expr(cond, 0);
                    self.out.push_str(") {\n");
                    self.indent += 1;
                    stack.push(PrintTask::IfAfterThen {
                        else_branch,
                        open_else_blocks,
                    });
                    stack.push(PrintTask::StmtSlice {
                        slice: then_branch,
                        idx: 0,
                    });
                }
                PrintTask::IfAfterThen {
                    else_branch,
                    open_else_blocks,
                } => {
                    self.indent -= 1;
                    self.write_indent();
                    self.out.push('}');
                    if let Some(eb) = else_branch {
                        if eb.len() == 1 {
                            if let Stmt::If {
                                cond: c2,
                                then_branch: t2,
                                else_branch: e2,
                            } = &eb[0]
                            {
                                self.out.push_str(" else ");
                                stack.push(PrintTask::IfArm {
                                    cond: c2,
                                    then_branch: t2,
                                    else_branch: e2.as_deref(),
                                    open_else_blocks,
                                });
                                continue;
                            }
                        } else if let Some(Stmt::If {
                            cond: c2,
                            then_branch: t2,
                            else_branch: e2,
                        }) = eb.last()
                        {
                            self.out.push_str(" else {\n");
                            self.indent += 1;
                            stack.push(PrintTask::IndentAndIfArm {
                                cond: c2,
                                then_branch: t2,
                                else_branch: e2.as_deref(),
                                open_else_blocks: open_else_blocks + 1,
                            });
                            stack.push(PrintTask::StmtSlice {
                                slice: &eb[..eb.len() - 1],
                                idx: 0,
                            });
                            continue;
                        }
                        self.out.push_str(" else {\n");
                        self.indent += 1;
                        stack.push(PrintTask::FinishIfChain {
                            close_else_brace: true,
                            open_else_blocks,
                        });
                        stack.push(PrintTask::StmtSlice { slice: eb, idx: 0 });
                    } else {
                        stack.push(PrintTask::FinishIfChain {
                            close_else_brace: false,
                            open_else_blocks,
                        });
                    }
                }
                PrintTask::FinishIfChain {
                    close_else_brace,
                    open_else_blocks,
                } => {
                    if close_else_brace {
                        self.indent -= 1;
                        self.write_indent();
                        self.out.push('}');
                    }
                    self.out.push('\n');
                    for _ in 0..open_else_blocks {
                        self.indent -= 1;
                        self.write_indent();
                        self.out.push_str("}\n");
                    }
                }
                PrintTask::SwitchCases { cases, idx } => {
                    if idx < cases.len() {
                        stack.push(PrintTask::SwitchCases {
                            cases,
                            idx: idx + 1,
                        });
                        let c = &cases[idx];
                        for lbl in &c.labels {
                            self.write_indent();
                            if let Some(e) = lbl {
                                self.out.push_str("case ");
                                self.write_expr(e, 0);
                                self.out.push_str(":\n");
                            } else {
                                self.out.push_str("default:\n");
                            }
                        }
                        self.indent += 1;
                        stack.push(PrintTask::DedentOnly);
                        stack.push(PrintTask::StmtSlice {
                            slice: &c.stmts,
                            idx: 0,
                        });
                    }
                }
                PrintTask::CatchSlice { catches, idx } => {
                    if idx < catches.len() {
                        stack.push(PrintTask::CatchSlice {
                            catches,
                            idx: idx + 1,
                        });
                        let c = &catches[idx];
                        self.out.push_str(" catch (");
                        self.write_ident(&c.name);
                        self.out.push(':');
                        self.write_typeref(&c.ty);
                        self.out.push_str(") {\n");
                        self.indent += 1;
                        stack.push(PrintTask::CloseBraceNoNewline);
                        stack.push(PrintTask::StmtSlice {
                            slice: &c.body,
                            idx: 0,
                        });
                    }
                }
                PrintTask::FinallyBlock(fb) => {
                    self.out.push_str(" finally {\n");
                    self.indent += 1;
                    stack.push(PrintTask::CloseBraceNoNewline);
                    stack.push(PrintTask::StmtSlice { slice: fb, idx: 0 });
                }
                PrintTask::Stmt(s) => match s {
                    Stmt::Empty => {}
                    Stmt::Block(stmts) => {
                        self.write_indent();
                        self.out.push_str("{\n");
                        self.indent += 1;
                        stack.push(PrintTask::CloseBraceNewline);
                        stack.push(PrintTask::StmtSlice {
                            slice: stmts,
                            idx: 0,
                        });
                    }
                    Stmt::VarDecl { is_const, decls } => {
                        self.write_indent();
                        self.write_var_decl_inline(*is_const, decls);
                        self.out.push_str(";\n");
                    }
                    Stmt::Expr(e) => {
                        self.write_indent();
                        // Parenthesize object/function literal at leftmost statement prefix so parser doesn't confuse with block/decl
                        if expr_starts_with_func_or_obj_lit(e) {
                            self.out.push('(');
                            self.write_expr(e, 0);
                            self.out.push(')');
                        } else {
                            self.write_expr(e, 0);
                        }
                        self.out.push_str(";\n");
                    }
                    Stmt::If {
                        cond,
                        then_branch,
                        else_branch,
                    } => {
                        self.write_indent();
                        stack.push(PrintTask::IfArm {
                            cond,
                            then_branch,
                            else_branch: else_branch.as_deref(),
                            open_else_blocks: 0,
                        });
                    }
                    Stmt::While { label, cond, body } => {
                        self.write_indent();
                        if let Some(l) = label {
                            self.write_ident(l);
                            self.out.push_str(": ");
                        }
                        self.out.push_str("while (");
                        self.write_expr(cond, 0);
                        self.out.push_str(") {\n");
                        self.indent += 1;
                        stack.push(PrintTask::CloseBraceNewline);
                        stack.push(PrintTask::StmtSlice {
                            slice: body,
                            idx: 0,
                        });
                    }
                    Stmt::DoWhile { label, body, cond } => {
                        self.write_indent();
                        if let Some(l) = label {
                            self.write_ident(l);
                            self.out.push_str(": ");
                        }
                        self.out.push_str("do {\n");
                        self.indent += 1;
                        stack.push(PrintTask::CloseDoWhile(cond));
                        stack.push(PrintTask::StmtSlice {
                            slice: body,
                            idx: 0,
                        });
                    }
                    Stmt::For {
                        label,
                        init,
                        cond,
                        update,
                        body,
                    } => {
                        self.write_indent();
                        if let Some(l) = label {
                            self.write_ident(l);
                            self.out.push_str(": ");
                        }
                        self.out.push_str("for (");
                        if let Some(init_s) = init {
                            match init_s.as_ref() {
                                Stmt::VarDecl { is_const, decls } => {
                                    self.write_var_decl_inline(*is_const, decls);
                                }
                                Stmt::Expr(e) => self.write_expr(e, 0),
                                _ => {}
                            }
                        }
                        self.out.push(';');
                        if let Some(c) = cond {
                            self.out.push(' ');
                            self.write_expr(c, 0);
                        }
                        self.out.push(';');
                        if let Some(u) = update {
                            self.out.push(' ');
                            self.write_expr(u, 0);
                        }
                        self.out.push_str(") {\n");
                        self.indent += 1;
                        stack.push(PrintTask::CloseBraceNewline);
                        stack.push(PrintTask::StmtSlice {
                            slice: body,
                            idx: 0,
                        });
                    }
                    Stmt::ForIn {
                        label,
                        is_each,
                        binding,
                        object,
                        body,
                    } => {
                        self.write_indent();
                        if let Some(l) = label {
                            self.write_ident(l);
                            self.out.push_str(": ");
                        }
                        self.out.push_str(if *is_each { "for each (" } else { "for (" });
                        match binding {
                            ForInBinding::Var { name, ty } => {
                                self.out.push_str("var ");
                                self.write_ident(name);
                                self.out.push(':');
                                self.write_typeref(ty);
                            }
                            ForInBinding::Target(e) => self.write_expr(e, 0),
                        }
                        self.out.push_str(" in ");
                        self.write_expr(object, 0);
                        self.out.push_str(") {\n");
                        self.indent += 1;
                        stack.push(PrintTask::CloseBraceNewline);
                        stack.push(PrintTask::StmtSlice {
                            slice: body,
                            idx: 0,
                        });
                    }
                    Stmt::Switch { label, expr, cases } => {
                        self.write_indent();
                        if let Some(l) = label {
                            self.write_ident(l);
                            self.out.push_str(": ");
                        }
                        self.out.push_str("switch (");
                        self.write_expr(expr, 0);
                        self.out.push_str(") {\n");
                        self.indent += 1;
                        stack.push(PrintTask::CloseBraceNewline);
                        stack.push(PrintTask::SwitchCases { cases, idx: 0 });
                    }
                    Stmt::Try {
                        try_body,
                        catches,
                        finally_body,
                    } => {
                        self.write_indent();
                        self.out.push_str("try {\n");
                        self.indent += 1;
                        stack.push(PrintTask::RawNewline);
                        if let Some(fb) = finally_body {
                            stack.push(PrintTask::FinallyBlock(fb));
                        }
                        stack.push(PrintTask::CatchSlice { catches, idx: 0 });
                        stack.push(PrintTask::CloseBraceNoNewline);
                        stack.push(PrintTask::StmtSlice {
                            slice: try_body,
                            idx: 0,
                        });
                    }
                    Stmt::With { object, body } => {
                        self.write_indent();
                        self.out.push_str("with (");
                        self.write_expr(object, 0);
                        self.out.push_str(") {\n");
                        self.indent += 1;
                        stack.push(PrintTask::CloseBraceNewline);
                        stack.push(PrintTask::StmtSlice {
                            slice: body,
                            idx: 0,
                        });
                    }
                    Stmt::Return(opt) => {
                        self.write_indent();
                        if let Some(e) = opt {
                            self.out.push_str("return ");
                            self.write_expr(e, 0);
                            self.out.push_str(";\n");
                        } else {
                            self.out.push_str("return;\n");
                        }
                    }
                    Stmt::Throw(e) => {
                        self.write_indent();
                        self.out.push_str("throw ");
                        self.write_expr(e, 0);
                        self.out.push_str(";\n");
                    }
                    Stmt::Break(lbl) => {
                        self.write_indent();
                        self.out.push_str("break");
                        if let Some(l) = lbl {
                            self.out.push(' ');
                            self.write_ident(l);
                        }
                        self.out.push_str(";\n");
                    }
                    Stmt::Continue(lbl) => {
                        self.write_indent();
                        self.out.push_str("continue");
                        if let Some(l) = lbl {
                            self.out.push(' ');
                            self.write_ident(l);
                        }
                        self.out.push_str(";\n");
                    }
                    Stmt::DefaultXmlNamespace(e) => {
                        self.write_indent();
                        self.out.push_str("default xml namespace = ");
                        self.write_expr(e, 0);
                        self.out.push_str(";\n");
                    }
                    Stmt::UseNamespace(ns_id) => {
                        self.write_indent();
                        self.out.push_str("use namespace ");
                        self.write_ident(ns_id);
                        self.out.push_str(";\n");
                    }
                    Stmt::Labeled { label, stmt } => {
                        self.write_indent();
                        self.write_ident(label);
                        self.out.push_str(":\n");
                        stack.push(PrintTask::Stmt(stmt));
                    }
                    Stmt::RawBytecode(rb) => self.write_raw_bytecode(rb),
                },
            }
        }
    }

    fn write_var_decl_inline(&mut self, is_const: bool, decls: &[VarDeclarator]) {
        self.out.push_str(if is_const { "const " } else { "var " });
        for (i, d) in decls.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            self.write_ident(&d.name);
            self.out.push(':');
            self.write_typeref(&d.ty);
            if let Some(ref init) = d.init {
                self.out.push_str(" = ");
                self.write_expr(init, 2);
            }
        }
    }

    fn write_raw_bytecode(&mut self, rb: &RawBytecodeBlock) {
        self.write_indent();
        self.out.push_str("raw_bytecode(in: [");
        for (i, b) in rb.inputs.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            self.write_ident(&b.name);
            self.out.push(':');
            self.write_typeref(&b.ty);
        }
        self.out.push_str("], out: [");
        for (i, b) in rb.outputs.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            self.write_ident(&b.name);
            self.out.push(':');
            self.write_typeref(&b.ty);
        }
        let _ = writeln!(self.out, "], stack_delta: {}) {{", rb.stack_delta);
        self.indent += 1;
        for item in &rb.items {
            match item {
                RawAsmItem::Label(lbl) => {
                    for _ in 0..self.indent.saturating_sub(1) {
                        self.out.push_str("    ");
                    }
                    let _ = writeln!(self.out, "{lbl}:");
                }
                RawAsmItem::TryDirective(dir) => {
                    self.write_indent();
                    let _ = write!(
                        self.out,
                        ".try {}..{} catch {} type ",
                        dir.from_label, dir.to_label, dir.target_label
                    );
                    self.write_raw_pool_ref("mn", &dir.exc_type);
                    self.out.push_str(" var ");
                    self.write_raw_pool_ref("mn", &dir.var_name);
                    self.out.push('\n');
                }
                RawAsmItem::Instr(ins) => {
                    self.write_indent();
                    self.write_raw_instr(ins);
                    self.out.push('\n');
                }
            }
        }
        self.indent -= 1;
        self.write_indent();
        self.out.push_str("}\n");
    }

    fn write_raw_instr(&mut self, ins: &RawInstr) {
        self.out.push_str(&ins.mnemonic);
        if ins.operands.is_empty() {
            return;
        }
        let pad = 16usize.saturating_sub(ins.mnemonic.len()).max(1);
        for _ in 0..pad {
            self.out.push(' ');
        }
        let pool_tag = raw_pool_tag(&ins.mnemonic);
        for (i, op) in ins.operands.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            match op {
                RawOperand::Local(RawLocalRef::Name(id)) => self.write_ident(id),
                RawOperand::Local(RawLocalRef::Reg(r)) => {
                    let _ = write!(self.out, "{r}");
                }
                RawOperand::Label(lbl) => self.out.push_str(lbl),
                RawOperand::LabelList(lbls) => {
                    self.out.push('[');
                    for (j, l) in lbls.iter().enumerate() {
                        if j > 0 {
                            self.out.push_str(", ");
                        }
                        self.out.push_str(l);
                    }
                    self.out.push(']');
                }
                RawOperand::Int(v) => {
                    let _ = write!(self.out, "{v}");
                }
                RawOperand::U32(v) => {
                    let _ = write!(self.out, "{v}");
                }
                RawOperand::Pool(pref) => {
                    let tag = if ins.mnemonic == "debug" && i == 1 {
                        "str"
                    } else {
                        pool_tag
                    };
                    self.write_raw_pool_ref(tag, pref);
                }
            }
        }
    }

    fn write_raw_pool_ref(&mut self, tag: &str, pref: &RawPoolRef) {
        match pref {
            RawPoolRef::PoolIndex(idx) => {
                let _ = write!(self.out, "{tag}#{idx}");
            }
            RawPoolRef::IntLit(v) => {
                let _ = write!(self.out, "{v}");
            }
            RawPoolRef::UintLit(v) => {
                let _ = write!(self.out, "{v}");
            }
            RawPoolRef::DoubleBits(bits) => {
                let d = f64::from_bits(*bits);
                if !d.is_finite() || *bits == (-0.0f64).to_bits() {
                    let _ = write!(self.out, "bits#{bits:#018X}");
                } else {
                    self.write_double_bits(*bits);
                }
            }
            RawPoolRef::StringLit(s) => self.out.push_str(&format_string_lit(s)),
            RawPoolRef::SymbolicName(p) => self.write_prop_name(p, true),
        }
    }

    // ------------------------------------------------------------------------
    // Expressions (Precedence-Exact)
    // ------------------------------------------------------------------------

    fn write_expr(&mut self, e: &Expr, parent_prec: u8) {
        let prec = expr_prec(e);
        let need_parens = prec < parent_prec;
        if need_parens {
            self.out.push('(');
        }

        match e {
            Expr::Int(v) => {
                let _ = write!(self.out, "{v}");
            }
            Expr::Uint(v) => {
                if *v <= i32::MAX as u32 {
                    let _ = write!(self.out, "uint({v})");
                } else {
                    let _ = write!(self.out, "{v:#X}");
                }
            }
            Expr::Double(bits) => self.write_double_bits(*bits),
            Expr::String(s) => self.out.push_str(&format_string_lit(s)),
            Expr::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            Expr::Null => self.out.push_str("null"),
            Expr::Undefined => self.out.push_str("undefined"),
            Expr::Nan => self.out.push_str("NaN"),
            Expr::NamespaceRef(id) => {
                let _ = write!(self.out, "ns#{id}");
            }
            Expr::This => self.out.push_str("this"),
            Expr::Local(id) => self.write_ident(id),
            Expr::Lexical(prop) => self.write_prop_name(prop, true),
            Expr::ArrayLit(elems) => {
                self.out.push('[');
                for (i, el) in elems.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_expr(el, 2);
                }
                self.out.push(']');
            }
            Expr::ObjectLit(pairs) => {
                if pairs.is_empty() {
                    self.out.push_str("{}");
                } else {
                    self.out.push_str("{ ");
                    for (i, (k, v)) in pairs.iter().enumerate() {
                        if i > 0 {
                            self.out.push_str(", ");
                        }
                        match k {
                            ObjectKey::Ident(id) => self.write_ident(id),
                            ObjectKey::String(s) => {
                                if is_valid_bare_ident(s) {
                                    self.out.push_str(s.as_str());
                                } else {
                                    self.out.push_str(&format_string_lit(s));
                                }
                            }
                            ObjectKey::Int(n) => {
                                let _ = write!(self.out, "{n}");
                            }
                            ObjectKey::Double(bits) => self.write_double_bits(*bits),
                            ObjectKey::Computed(ke) => {
                                self.out.push('[');
                                self.write_expr(ke, 0);
                                self.out.push(']');
                            }
                        }
                        self.out.push_str(": ");
                        self.write_expr(v, 2);
                    }
                    self.out.push_str(" }");
                }
            }
            Expr::VectorLit { elem_ty, elems } => {
                self.out.push_str("new <");
                self.write_typeref(elem_ty);
                self.out.push_str(">[");
                for (i, el) in elems.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_expr(el, 2);
                }
                self.out.push(']');
            }
            Expr::Function(c) => self.write_closure(c),
            Expr::Member { object, prop } => {
                // Check if dotted package-class chain matches a non-colliding import alias!
                if let Some(short) = self.try_alias_member_chain(e).map(str::to_owned) {
                    self.out.push_str(&format_ident(&AbcString::from_utf8(&short)));
                } else {
                    if matches!(object.as_ref(), Expr::Int(_) | Expr::Double(_)) {
                        self.out.push('(');
                        self.write_expr(object, 0);
                        self.out.push(')');
                    } else {
                        self.write_expr(object, 16);
                    }
                    match prop {
                        PropName::Computed {
                            ns: PropQualifier::None,
                            is_attr: false,
                            expr,
                        } => {
                            self.out.push('[');
                            self.write_expr(expr, 0);
                            self.out.push(']');
                        }
                        _ => {
                            self.out.push('.');
                            self.write_prop_name(prop, false);
                        }
                    }
                }
            }
            Expr::Descendants { object, prop } => {
                self.write_expr(object, 16);
                self.out.push_str("..");
                self.write_prop_name(prop, false);
            }
            Expr::SuperMember(prop) => {
                self.out.push_str("super.");
                self.write_prop_name(prop, false);
            }
            Expr::Call { callee, args } => {
                self.write_expr(callee, 16);
                self.write_call_args(args);
            }
            Expr::SuperCall(args) => {
                self.out.push_str("super");
                self.write_call_args(args);
            }
            Expr::SuperMethodCall { prop, args } => {
                self.out.push_str("super.");
                self.write_prop_name(prop, false);
                self.write_call_args(args);
            }
            Expr::New { callee, args } => {
                self.out.push_str("new ");
                let need_ctor_parens = matches!(
                    callee.as_ref(),
                    Expr::Call { .. }
                        | Expr::Coerce { .. }
                        | Expr::Intrinsic { .. }
                        | Expr::SuperMethodCall { .. }
                        | Expr::New { .. }
                        | Expr::Binary { .. }
                        | Expr::Ternary { .. }
                        | Expr::Assign { .. }
                        | Expr::Unary { .. }
                        | Expr::Delete(_)
                        | Expr::Comma(_)
                        | Expr::AsType { .. }
                        | Expr::IsType { .. }
                        | Expr::AsLate { .. }
                        | Expr::IsLate { .. }
                );
                if need_ctor_parens {
                    self.out.push('(');
                    self.write_expr(callee, 0);
                    self.out.push(')');
                } else {
                    self.write_expr(callee, 16);
                }
                self.write_call_args(args);
            }
            Expr::ApplyType { base, params } => {
                self.write_expr(base, 16);
                self.out.push_str(".<");
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_typeref(p);
                }
                self.out.push('>');
            }
            Expr::Unary { op, expr } => match op {
                UnaryOp::Neg => {
                    self.out.push('-');
                    if matches!(
                        expr.as_ref(),
                        Expr::Int(n) if *n < 0
                    ) || matches!(
                        expr.as_ref(),
                        Expr::Unary {
                            op: UnaryOp::Neg | UnaryOp::PreDec,
                            ..
                        }
                    ) {
                        self.out.push('(');
                        self.write_expr(expr, 0);
                        self.out.push(')');
                    } else {
                        self.write_expr(expr, 14);
                    }
                }
                UnaryOp::Pos => {
                    self.out.push('+');
                    if matches!(
                        expr.as_ref(),
                        Expr::Unary {
                            op: UnaryOp::Pos | UnaryOp::PreInc,
                            ..
                        }
                    ) {
                        self.out.push(' ');
                    }
                    self.write_expr(expr, 14);
                }
                UnaryOp::Not => {
                    self.out.push('!');
                    self.write_expr(expr, 14);
                }
                UnaryOp::BitNot => {
                    self.out.push('~');
                    self.write_expr(expr, 14);
                }
                UnaryOp::TypeOf => {
                    self.out.push_str("typeof ");
                    self.write_expr(expr, 14);
                }
                UnaryOp::Void => {
                    self.out.push_str("void ");
                    self.write_expr(expr, 14);
                }
                UnaryOp::PreInc => {
                    self.out.push_str("++");
                    self.write_expr(expr, 14);
                }
                UnaryOp::PreDec => {
                    self.out.push_str("--");
                    self.write_expr(expr, 14);
                }
                UnaryOp::PostInc => {
                    self.write_expr(expr, 15);
                    self.out.push_str("++");
                }
                UnaryOp::PostDec => {
                    self.write_expr(expr, 15);
                    self.out.push_str("--");
                }
            },
            Expr::Delete(target) => {
                self.out.push_str("delete ");
                self.write_expr(target, 14);
            }
            Expr::Binary { op, lhs, rhs } => {
                // Flatten left-associative binary spine iteratively to prevent stack overflow
                // on 1,000-term string concatenations or logical chains!
                let mut spine: Vec<(BinaryOp, &Expr)> = vec![(*op, rhs.as_ref())];
                let mut cur_lhs = lhs.as_ref();
                let mut prev_prec = binary_prec(*op);
                while let Expr::Binary {
                    op: child_op,
                    lhs: next_lhs,
                    rhs: next_rhs,
                } = cur_lhs
                {
                    let child_prec = binary_prec(*child_op);
                    if child_prec < prev_prec {
                        break;
                    }
                    spine.push((*child_op, next_rhs.as_ref()));
                    cur_lhs = next_lhs.as_ref();
                    prev_prec = child_prec;
                }
                self.write_expr(cur_lhs, prev_prec);
                for (bin_op, right_expr) in spine.into_iter().rev() {
                    let op_prec = binary_prec(bin_op);
                    self.out.push(' ');
                    self.out.push_str(binary_op_str(bin_op));
                    self.out.push(' ');
                    // Left-associative: right child needs strictly higher prec (`op_prec + 1`)
                    self.write_expr(right_expr, op_prec + 1);
                }
            }
            Expr::IsType { expr, ty } => {
                self.write_expr(expr, 10);
                self.out.push_str(" is ");
                self.write_typeref(ty);
            }
            Expr::AsType { expr, ty } => {
                self.write_expr(expr, 10);
                self.out.push_str(" as ");
                self.write_typeref(ty);
            }
            Expr::IsLate { lhs, rhs } => {
                self.write_expr(lhs, 10);
                self.out.push_str(" is ");
                self.write_expr(rhs, 11);
            }
            Expr::AsLate { lhs, rhs } => {
                self.write_expr(lhs, 10);
                self.out.push_str(" as ");
                self.write_expr(rhs, 11);
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                self.write_expr(cond, 4);
                self.out.push_str(" ? ");
                self.write_expr(then_expr, 2);
                self.out.push_str(" : ");
                self.write_expr(else_expr, 2);
            }
            Expr::Assign { op, target, value } => {
                self.write_expr(target, 15);
                self.out.push(' ');
                self.out.push_str(assign_op_str(*op));
                self.out.push(' ');
                self.write_expr(value, 2);
            }
            Expr::Comma(es) => {
                for (i, item) in es.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_expr(item, 2);
                }
            }
            Expr::Intrinsic { kind, args } => {
                self.out.push_str(kind.as_name());
                self.write_call_args(args);
            }
            Expr::Coerce { ty, expr } => {
                if matches!(
                    ty.simple_name(),
                    Some("int" | "uint" | "Number" | "Boolean" | "String")
                ) {
                    self.write_typeref(ty);
                    self.out.push('(');
                    self.write_expr(expr, 2);
                    self.out.push(')');
                } else {
                    self.out.push_str("__avm2_coerce(");
                    self.write_expr(expr, 2);
                    self.out.push_str(", ");
                    self.write_typeref(ty);
                    self.out.push(')');
                }
            }
        }

        if need_parens {
            self.out.push(')');
        }
    }

    fn write_closure(&mut self, c: &ClosureExpr) {
        self.out.push_str("function");
        if let Some(ref name) = c.name {
            self.out.push(' ');
            self.write_ident(name);
        }
        self.write_params(&c.params, c.rest_param.as_ref());
        self.out.push(':');
        self.write_typeref(&c.return_type);
        self.out.push_str(" {\n");
        self.indent += 1;
        for st in &c.body {
            self.write_stmt(st);
        }
        self.indent -= 1;
        self.write_indent();
        self.out.push('}');
    }

    fn write_call_args(&mut self, args: &[Expr]) {
        self.out.push('(');
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            self.write_expr(a, 2);
        }
        self.out.push(')');
    }

    fn write_prop_name(&mut self, prop: &PropName, _is_lexical: bool) {
        match prop {
            PropName::Ident { ns, is_attr, name } => {
                if *is_attr {
                    self.out.push('@');
                }
                self.write_prop_qualifier(ns);
                self.write_ident(name);
            }
            PropName::Computed { ns, is_attr, expr } => {
                if *is_attr {
                    self.out.push('@');
                }
                self.write_prop_qualifier(ns);
                self.out.push('[');
                self.write_expr(expr, 0);
                self.out.push(']');
            }
        }
    }

    fn write_prop_qualifier(&mut self, qual: &PropQualifier) {
        match qual {
            PropQualifier::None => {}
            PropQualifier::NsId(id) => {
                let _ = write!(self.out, "ns#{id}::");
            }
            PropQualifier::MnId(id) => {
                let _ = write!(self.out, "mn#{id}::");
            }
            PropQualifier::Rtqname(ns_expr) => {
                self.out.push_str("rtqname(");
                self.write_expr(ns_expr, 0);
                self.out.push_str(")::");
            }
            PropQualifier::StaticNs(id) => {
                self.write_ident(id);
                self.out.push_str("::");
            }
        }
    }

    fn write_double_bits(&mut self, bits: u64) {
        let d = f64::from_bits(bits);
        if d.is_nan() {
            self.out.push_str("NaN");
        } else if d.is_infinite() {
            if d.is_sign_negative() {
                self.out.push_str("-Infinity");
            } else {
                self.out.push_str("Infinity");
            }
        } else if bits == (-0.0f64).to_bits() {
            self.out.push_str("-0.0");
        } else {
            let s = format!("{d}");
            self.out.push_str(&s);
            if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                self.out.push_str(".0");
            }
        }
    }

    fn try_alias_member_chain(&self, e: &Expr) -> Option<&str> {
        if self.imports.short_aliases.is_empty() {
            return None;
        }
        let mut parts: SmallVec<[&str; 6]> = SmallVec::new();
        let mut cur = e;
        loop {
            match cur {
                Expr::Member {
                    object,
                    prop:
                        PropName::Ident {
                            ns: PropQualifier::None,
                            is_attr: false,
                            name,
                        },
                } => {
                    parts.push(name.as_str());
                    cur = object;
                }
                Expr::Lexical(PropName::Ident {
                    ns: PropQualifier::None,
                    is_attr: false,
                    name,
                }) => {
                    if parts.is_empty() || !self.imports.alias_roots.contains(name.as_str()) {
                        return None;
                    }
                    parts.push(name.as_str());
                    break;
                }
                _ => return None,
            }
        }
        parts.reverse();
        let fq = parts.join(".");
        self.imports.short_aliases.get(&fq).map(String::as_str)
    }
}

fn raw_pool_tag(mnemonic: &str) -> &'static str {
    match mnemonic {
        "pushstring" | "dxns" | "debugfile" => "str",
        "pushint" => "int",
        "pushuint" => "uint",
        "pushdouble" => "double",
        "pushfloat" => "float",
        "pushnamespace" => "ns",
        "newfunction" | "callstatic" | "callinterface" => "method",
        "newclass" => "class",
        _ => "mn",
    }
}

fn expr_prec(e: &Expr) -> u8 {
    match e {
        Expr::Comma(_) => 1,
        Expr::Assign { .. } => 2,
        Expr::Ternary { .. } => 3,
        Expr::Binary { op, .. } => binary_prec(*op),
        Expr::IsType { .. } | Expr::AsType { .. } | Expr::IsLate { .. } | Expr::AsLate { .. } => 10,
        Expr::Unary {
            op: UnaryOp::PostInc | UnaryOp::PostDec,
            ..
        } => 15,
        Expr::Unary { .. } | Expr::Delete(_) => 14,
        Expr::New { .. } => 16,
        _ => 16,
    }
}

fn binary_prec(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::LogicalOr => 4,
        BinaryOp::LogicalAnd => 5,
        BinaryOp::BitOr => 6,
        BinaryOp::BitXor => 7,
        BinaryOp::BitAnd => 8,
        BinaryOp::Eq | BinaryOp::Ne | BinaryOp::StrictEq | BinaryOp::StrictNe => 9,
        BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge
        | BinaryOp::In
        | BinaryOp::InstanceOf => 10,
        BinaryOp::Shl | BinaryOp::Shr | BinaryOp::UShr => 11,
        BinaryOp::Add | BinaryOp::Sub => 12,
        BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => 13,
    }
}

fn binary_op_str(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Mod => "%",
        BinaryOp::Shl => "<<",
        BinaryOp::Shr => ">>",
        BinaryOp::UShr => ">>>",
        BinaryOp::BitAnd => "&",
        BinaryOp::BitOr => "|",
        BinaryOp::BitXor => "^",
        BinaryOp::Eq => "==",
        BinaryOp::Ne => "!=",
        BinaryOp::StrictEq => "===",
        BinaryOp::StrictNe => "!==",
        BinaryOp::Lt => "<",
        BinaryOp::Le => "<=",
        BinaryOp::Gt => ">",
        BinaryOp::Ge => ">=",
        BinaryOp::In => "in",
        BinaryOp::InstanceOf => "instanceof",
        BinaryOp::LogicalAnd => "&&",
        BinaryOp::LogicalOr => "||",
    }
}

fn assign_op_str(op: AssignOp) -> &'static str {
    match op {
        AssignOp::Assign => "=",
        AssignOp::AddAssign => "+=",
        AssignOp::SubAssign => "-=",
        AssignOp::MulAssign => "*=",
        AssignOp::DivAssign => "/=",
        AssignOp::ModAssign => "%=",
        AssignOp::ShlAssign => "<<=",
        AssignOp::ShrAssign => ">>=",
        AssignOp::UShrAssign => ">>>=",
        AssignOp::BitAndAssign => "&=",
        AssignOp::BitOrAssign => "|=",
        AssignOp::BitXorAssign => "^=",
        AssignOp::LogicalAndAssign => "&&=",
        AssignOp::LogicalOrAssign => "||=",
    }
}

fn expr_starts_with_func_or_obj_lit(mut e: &Expr) -> bool {
    loop {
        match e {
            Expr::ObjectLit(_) | Expr::Function(_) => return true,
            Expr::Call { callee, .. }
            | Expr::Member { object: callee, .. }
            | Expr::Descendants { object: callee, .. }
            | Expr::ApplyType { base: callee, .. }
            | Expr::Unary {
                op: UnaryOp::PostInc | UnaryOp::PostDec,
                expr: callee,
            }
            | Expr::Binary { lhs: callee, .. }
            | Expr::IsType { expr: callee, .. }
            | Expr::AsType { expr: callee, .. }
            | Expr::IsLate { lhs: callee, .. }
            | Expr::AsLate { lhs: callee, .. }
            | Expr::Ternary { cond: callee, .. }
            | Expr::Assign { target: callee, .. } => {
                e = callee;
            }
            Expr::Comma(es) => match es.first() {
                Some(first) => e = first,
                None => return false,
            },
            _ => return false,
        }
    }
}
