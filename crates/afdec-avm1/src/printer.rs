//! `Afdec-AS2` Bijective Disambiguating Printer.
//!
//! Formats `Afdec-AS2` ASTs into clean, zero-noise ActionScript 1/2 while preserving 100%
//! bijective round-trip fidelity on:
//! - `@fn2(preload: [...], suppress: [...], regs: K)` function register headers
//! - `@reg(n)` exact register bindings and expressions
//! - Reserved keywords, control characters (`\x01`, `\x04\x05`), and SWF <= 5 non-UTF-8 raw bytes
//!   via lossless backtick-escaped identifiers (`` `\x01` ``) and `\xXX` string escapes
//! - `on(...)` and `onClipEvent(...)` event handlers
//! - Local `raw_actions(stack_in: M, stack_out: N) { ... }` inline assembly blocks

use crate::action::{format_key_code, TryCatchTarget};
use crate::ast::{
    As2Item, As2Program, AssignOp, BinaryOp, CatchClause, ClassDecl, ClassMember, EventHandlerDecl,
    EventSpec, EventTrigger, Expr, Fn2Annotation, FnDecl, ForInBinding, ForInit, Ident,
    InterfaceDecl, MemberVisibility, MethodKind, NumberLit, ObjectKey, ParamDecl, RawActionItem,
    RawActionsBlock, RawPushOperand, Stmt, UnaryOp, UpdateOp, VarDeclarator,
};
use crate::string::Avm1String;
use afdec_swf::SwfCodepage;
use std::fmt::Write as _;

/// Prints an entire [`As2Program`] to `Afdec-AS2` source text.
pub fn print_as2_program(program: &As2Program) -> String {
    print_as2_program_with_codepage(program, SwfCodepage::Utf8)
}

/// Prints an entire [`As2Program`] using `codepage` when decoding lossless legacy SWF `<= 5` strings.
pub fn print_as2_program_with_codepage(program: &As2Program, codepage: SwfCodepage) -> String {
    let mut p = Printer::with_codepage(codepage);
    for (idx, item) in program.items.iter().enumerate() {
        if idx > 0 {
            match item {
                As2Item::Class(_) | As2Item::Interface(_) | As2Item::EventHandler(_) => {
                    p.out.push('\n');
                }
                As2Item::Stmt(Stmt::Function(_)) => p.out.push('\n'),
                _ => {}
            }
        }
        p.write_item(item);
    }
    p.out
}

/// Prints a single [`Stmt`] to `Afdec-AS2` source text.
pub fn print_as2_stmt(stmt: &Stmt) -> String {
    let mut p = Printer::new();
    p.write_stmt(stmt);
    p.out
}

/// Prints a single [`Expr`] to `Afdec-AS2` source text.
pub fn print_as2_expr(expr: &Expr) -> String {
    let mut p = Printer::new();
    p.write_expr(expr, 0);
    p.out
}

/// Formats an [`Avm1String`] as a clean bare AS2 identifier or lossless backtick-escaped
/// identifier (`` `...` `` with `\xXX` / `\uXXXX` escapes).
pub fn format_as2_ident(s: &Avm1String) -> String {
    format_as2_ident_with_codepage(s, SwfCodepage::Utf8)
}

pub fn format_as2_ident_with_codepage(s: &Avm1String, codepage: SwfCodepage) -> String {
    if codepage != SwfCodepage::Utf8 && !s.raw_bytes().is_ascii() {
        if let Some(decoded) = codepage.decode_lossless(s.raw_bytes()) {
            let candidate = Avm1String::from_utf8(&decoded);
            if is_valid_bare_as2_ident(&candidate) {
                return decoded;
            }
            let mut out = String::with_capacity(decoded.len() + 2);
            out.push('`');
            write_escaped_utf8_str(&decoded, '`', &mut out);
            out.push('`');
            return out;
        }
    }
    if is_valid_bare_as2_ident(s) {
        s.as_str().to_owned()
    } else {
        format_backtick_ident(s)
    }
}

/// Formats an [`Avm1String`] as a double-quoted lossless string literal (`"..."`).
pub fn format_as2_string_lit(s: &Avm1String) -> String {
    format_as2_string_lit_with_codepage(s, SwfCodepage::Utf8)
}

pub fn format_as2_string_lit_with_codepage(s: &Avm1String, codepage: SwfCodepage) -> String {
    let mut out = String::with_capacity(s.byte_len() + 2);
    out.push('"');
    if codepage != SwfCodepage::Utf8 && !s.raw_bytes().is_ascii() {
        if let Some(decoded) = codepage.decode_lossless(s.raw_bytes()) {
            write_escaped_utf8_str(&decoded, '"', &mut out);
            out.push('"');
            return out;
        }
    }
    write_escaped_bytes(s, '"', &mut out);
    out.push('"');
    out
}

fn is_valid_bare_as2_ident(s: &Avm1String) -> bool {
    if !s.is_valid_utf8() || s.is_empty() {
        return false;
    }
    let text = s.as_str();
    if is_reserved_as2_keyword(text) {
        return false;
    }
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic()
        || first == '_'
        || first == '$'
        || crate::syntax::lexer::is_unicode_as2_ident_char(first))
    {
        return false;
    }
    chars.all(|c| {
        c.is_ascii_alphanumeric()
            || c == '_'
            || c == '$'
            || crate::syntax::lexer::is_unicode_as2_ident_char(c)
    })
}

pub(crate) fn is_reserved_as2_keyword(s: &str) -> bool {
    matches!(
        s,
        "break"
            | "case"
            | "catch"
            | "class"
            | "continue"
            | "default"
            | "delete"
            | "do"
            | "dynamic"
            | "else"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "function"
            | "if"
            | "ifFrameLoaded"
            | "implements"
            | "import"
            | "in"
            | "instanceof"
            | "interface"
            | "intrinsic"
            | "new"
            | "null"
            | "on"
            | "onClipEvent"
            | "private"
            | "public"
            | "raw_actions"
            | "return"
            | "static"
            | "super"
            | "switch"
            | "tellTarget"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "undefined"
            | "var"
            | "void"
            | "while"
            | "with"
            | "add"
            | "eq"
            | "ne"
            | "lt"
            | "gt"
            | "le"
            | "ge"
            | "and"
            | "or"
            | "not"
            | "NaN"
            | "Infinity"
    )
}

fn format_backtick_ident(s: &Avm1String) -> String {
    let mut out = String::with_capacity(s.byte_len() + 2);
    out.push('`');
    write_escaped_bytes(s, '`', &mut out);
    out.push('`');
    out
}

fn write_escaped_bytes(s: &Avm1String, quote: char, out: &mut String) {
    if !s.is_valid_utf8() {
        for &b in s.raw_bytes() {
            match b {
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                x if x == quote as u8 => {
                    out.push('\\');
                    out.push(quote);
                }
                0x20..=0x7E => out.push(b as char),
                _ => {
                    let _ = write!(out, "\\x{b:02X}");
                }
            }
        }
    } else {
        write_escaped_utf8_str(s.as_str(), quote, out);
    }
}

fn write_escaped_utf8_str(text: &str, quote: char, out: &mut String) {
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(quote);
            }
            c if (c as u32) < 0x20 || c == '\x7F' => {
                let _ = write!(out, "\\x{:02X}", c as u32);
            }
            c if is_invisible_unicode(c) => {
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

fn is_invisible_unicode(c: char) -> bool {
    matches!(
        c as u32,
        0x0080..=0x009F | 0x200B..=0x200F | 0x2028..=0x202E | 0xFEFF
    )
}

fn format_number(n: NumberLit) -> String {
    match n {
        NumberLit::Int(i) => i.to_string(),
        NumberLit::Float32(bits) => {
            let v = f32::from_bits(bits);
            format_f64_clean(f64::from(v))
        }
        NumberLit::Double(bits) => {
            let v = f64::from_bits(bits);
            format_f64_clean(v)
        }
    }
}

fn format_f64_clean(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_owned()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "Infinity".to_owned()
        } else {
            "-Infinity".to_owned()
        }
    } else if v == 0.0 && v.is_sign_negative() {
        "-0.0".to_owned()
    } else {
        let s = format!("{v}");
        s
    }
}

struct Printer {
    out: String,
    indent: usize,
    codepage: SwfCodepage,
}

impl Printer {
    fn new() -> Self {
        Self::with_codepage(SwfCodepage::Utf8)
    }

    fn with_codepage(codepage: SwfCodepage) -> Self {
        Self {
            out: String::new(),
            indent: 0,
            codepage,
        }
    }

    #[inline]
    fn fmt_ident(&self, s: &Avm1String) -> String {
        format_as2_ident_with_codepage(s, self.codepage)
    }

    #[inline]
    fn fmt_str(&self, s: &Avm1String) -> String {
        format_as2_string_lit_with_codepage(s, self.codepage)
    }

    fn push_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
    }

    fn write_dotted(&mut self, parts: &[Ident]) {
        for (i, id) in parts.iter().enumerate() {
            if i > 0 {
                self.out.push('.');
            }
            self.out.push_str(&self.fmt_ident(&id.raw));
        }
    }

    fn write_item(&mut self, item: &As2Item) {
        match item {
            As2Item::Stmt(s) => self.write_stmt(s),
            As2Item::EventHandler(ev) => self.write_event_handler(ev),
            As2Item::Class(cls) => self.write_class_decl(cls),
            As2Item::Interface(iface) => self.write_interface_decl(iface),
        }
    }

    fn write_event_handler(&mut self, ev: &EventHandlerDecl) {
        self.push_indent();
        let (kw, specs) = match &ev.trigger {
            EventTrigger::ButtonCond(s) => ("on", s),
            EventTrigger::ClipEvent(s) => ("onClipEvent", s),
        };
        self.out.push_str(kw);
        self.out.push('(');
        for (i, sp) in specs.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            match sp {
                EventSpec::Named(n) => self.out.push_str(n),
                EventSpec::KeyPress(kc) => {
                    self.out.push_str("keyPress ");
                    self.out.push_str(&format_key_code(*kc));
                }
            }
        }
        self.out.push_str(") {\n");
        self.indent += 1;
        for s in &ev.body {
            self.write_stmt(s);
        }
        self.indent -= 1;
        self.push_indent();
        self.out.push_str("}\n");
    }

    fn write_class_decl(&mut self, cls: &ClassDecl) {
        self.push_indent();
        if cls.is_intrinsic {
            self.out.push_str("intrinsic ");
        }
        if cls.is_dynamic {
            self.out.push_str("dynamic ");
        }
        self.out.push_str("class ");
        self.write_dotted(&cls.name);
        if let Some(ref ext) = cls.extends {
            self.out.push_str(" extends ");
            self.write_dotted(ext);
        }
        if !cls.implements.is_empty() {
            self.out.push_str(" implements ");
            for (i, imp) in cls.implements.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.write_dotted(imp);
            }
        }
        self.out.push_str(" {\n");
        self.indent += 1;
        for member in &cls.members {
            self.write_class_member(member);
        }
        self.indent -= 1;
        self.push_indent();
        self.out.push_str("}\n");
    }

    fn write_class_member(&mut self, member: &ClassMember) {
        match member {
            ClassMember::Field {
                visibility,
                is_static,
                name,
                ty,
                init,
                ..
            } => {
                self.push_indent();
                self.write_visibility(*visibility);
                if *is_static {
                    self.out.push_str("static ");
                }
                self.out.push_str("var ");
                self.out.push_str(&self.fmt_ident(&name.raw));
                if let Some(ref t) = ty {
                    self.out.push(':');
                    self.write_dotted(t);
                }
                if let Some(ref expr) = init {
                    self.out.push_str(" = ");
                    self.write_expr(expr, 1);
                }
                self.out.push_str(";\n");
            }
            ClassMember::Method {
                visibility,
                is_static,
                kind,
                decl,
                ..
            } => {
                self.push_indent();
                self.write_visibility(*visibility);
                if *is_static {
                    self.out.push_str("static ");
                }
                self.out.push_str("function ");
                match kind {
                    MethodKind::Normal => {}
                    MethodKind::Get => self.out.push_str("get "),
                    MethodKind::Set => self.out.push_str("set "),
                }
                if let Some(ref name) = decl.name {
                    self.out.push_str(&self.fmt_ident(&name.raw));
                }
                self.write_fn_sig_and_body(decl);
                self.out.push('\n');
            }
        }
    }

    fn write_visibility(&mut self, vis: MemberVisibility) {
        match vis {
            MemberVisibility::Default => {}
            MemberVisibility::Public => self.out.push_str("public "),
            MemberVisibility::Private => self.out.push_str("private "),
        }
    }

    fn write_interface_decl(&mut self, iface: &InterfaceDecl) {
        self.push_indent();
        self.out.push_str("interface ");
        self.write_dotted(&iface.name);
        if let Some(ref ext) = iface.extends {
            self.out.push_str(" extends ");
            self.write_dotted(ext);
        }
        self.out.push_str(" {\n");
        self.indent += 1;
        for m in &iface.methods {
            self.push_indent();
            self.out.push_str("function ");
            self.out.push_str(&self.fmt_ident(&m.name.raw));
            self.write_params(&m.params);
            if let Some(ref rt) = m.return_type {
                self.out.push(':');
                self.write_dotted(rt);
            }
            self.out.push_str(";\n");
        }
        self.indent -= 1;
        self.push_indent();
        self.out.push_str("}\n");
    }

    fn write_params(&mut self, params: &[ParamDecl]) {
        self.out.push('(');
        for (i, p) in params.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            if let Some(r) = p.reg {
                let _ = write!(self.out, "@reg({r}) ");
            }
            self.out.push_str(&self.fmt_ident(&p.name.raw));
            if let Some(ref t) = p.ty {
                self.out.push(':');
                self.write_dotted(t);
            }
        }
        self.out.push(')');
    }

    fn write_fn2_annotation(&mut self, ann: &Fn2Annotation) {
        self.out.push_str(" @fn2(");
        let mut need_comma = false;
        if !ann.preload.is_empty() {
            self.out.push_str("preload: [");
            for (i, v) in ann.preload.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.out.push_str(v.as_str());
            }
            self.out.push(']');
            need_comma = true;
        }
        if !ann.suppress.is_empty() {
            if need_comma {
                self.out.push_str(", ");
            }
            self.out.push_str("suppress: [");
            for (i, v) in ann.suppress.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.out.push_str(v.as_str());
            }
            self.out.push(']');
            need_comma = true;
        }
        if need_comma {
            self.out.push_str(", ");
        }
        let _ = write!(self.out, "regs: {}", ann.regs);
        if ann.reserved_hi != 0 {
            let _ = write!(self.out, ", reserved: {}", ann.reserved_hi);
        }
        self.out.push(')');
    }

    fn write_fn_sig_and_body(&mut self, decl: &FnDecl) {
        self.write_params(&decl.params);
        if let Some(ref rt) = decl.return_type {
            self.out.push(':');
            self.write_dotted(rt);
        }
        if let Some(ref ann) = decl.fn2 {
            self.write_fn2_annotation(ann);
        }
        self.out.push_str(" {\n");
        self.indent += 1;
        for s in &decl.body {
            self.write_stmt(s);
        }
        self.indent -= 1;
        self.push_indent();
        self.out.push('}');
    }

    fn write_var_decls(&mut self, decls: &[VarDeclarator]) {
        if let Some(first) = decls.first() {
            if decls.len() == 1 {
                if let Some(r) = first.reg {
                    let _ = write!(self.out, "@reg({r}) ");
                }
            }
        }
        self.out.push_str("var ");
        for (i, d) in decls.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
                if let Some(r) = d.reg {
                    let _ = write!(self.out, "@reg({r}) ");
                }
            }
            self.out.push_str(&self.fmt_ident(&d.name.raw));
            if let Some(ref t) = d.ty {
                self.out.push(':');
                self.write_dotted(t);
            }
            if let Some(ref init) = d.init {
                self.out.push_str(" = ");
                self.write_expr(init, 1);
            }
        }
    }

    fn write_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Empty => {
                self.push_indent();
                self.out.push_str(";\n");
            }
            Stmt::Block(stmts) => {
                self.push_indent();
                self.out.push_str("{\n");
                self.indent += 1;
                for s in stmts {
                    self.write_stmt(s);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push_str("}\n");
            }
            Stmt::Var(decls) => {
                self.push_indent();
                self.write_var_decls(decls);
                self.out.push_str(";\n");
            }
            Stmt::Expr(e) => {
                self.push_indent();
                let need_parens = expr_needs_stmt_parens(e);
                if need_parens {
                    self.out.push('(');
                }
                self.write_expr(e, 0);
                if need_parens {
                    self.out.push(')');
                }
                self.out.push_str(";\n");
            }
            Stmt::Function(decl) => {
                self.push_indent();
                self.out.push_str("function ");
                if let Some(ref name) = decl.name {
                    self.out.push_str(&self.fmt_ident(&name.raw));
                }
                self.write_fn_sig_and_body(decl);
                self.out.push('\n');
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.push_indent();
                self.write_if_chain(cond, then_branch, else_branch.as_deref());
                self.out.push('\n');
            }
            Stmt::While { cond, body } => {
                self.push_indent();
                self.out.push_str("while (");
                self.write_expr(cond, 0);
                self.out.push_str(") ");
                self.write_stmt_as_block(body);
                self.out.push('\n');
            }
            Stmt::DoWhile { body, cond } => {
                self.push_indent();
                self.out.push_str("do ");
                self.write_stmt_as_block(body);
                self.out.push_str(" while (");
                self.write_expr(cond, 0);
                self.out.push_str(");\n");
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                self.push_indent();
                self.out.push_str("for (");
                if let Some(ref i) = init {
                    match i {
                        ForInit::Var(decls) => self.write_var_decls(decls),
                        ForInit::Expr(e) => self.write_expr(e, 0),
                    }
                }
                self.out.push_str("; ");
                if let Some(ref c) = cond {
                    self.write_expr(c, 0);
                }
                self.out.push_str("; ");
                if let Some(ref u) = update {
                    self.write_expr(u, 0);
                }
                self.out.push_str(") ");
                self.write_stmt_as_block(body);
                self.out.push('\n');
            }
            Stmt::ForIn {
                binding,
                object,
                body,
            } => {
                self.push_indent();
                self.out.push_str("for (");
                match binding {
                    ForInBinding::Var { reg, name, ty } => {
                        if let Some(r) = reg {
                            let _ = write!(self.out, "@reg({r}) ");
                        }
                        self.out.push_str("var ");
                        self.out.push_str(&self.fmt_ident(&name.raw));
                        if let Some(ref t) = ty {
                            self.out.push(':');
                            self.write_dotted(t);
                        }
                    }
                    ForInBinding::Target(e) => self.write_expr(e, 0),
                }
                self.out.push_str(" in ");
                self.write_expr(object, 0);
                self.out.push_str(") ");
                self.write_stmt_as_block(body);
                self.out.push('\n');
            }
            Stmt::Switch {
                discriminant,
                cases,
            } => {
                self.push_indent();
                self.out.push_str("switch (");
                self.write_expr(discriminant, 0);
                self.out.push_str(") {\n");
                self.indent += 1;
                for c in cases {
                    self.push_indent();
                    match &c.test {
                        Some(e) => {
                            self.out.push_str("case ");
                            self.write_expr(e, 0);
                            self.out.push_str(":\n");
                        }
                        None => self.out.push_str("default:\n"),
                    }
                    self.indent += 1;
                    for s in &c.body {
                        self.write_stmt(s);
                    }
                    self.indent -= 1;
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push_str("}\n");
            }
            Stmt::Break => {
                self.push_indent();
                self.out.push_str("break;\n");
            }
            Stmt::Continue => {
                self.push_indent();
                self.out.push_str("continue;\n");
            }
            Stmt::BreakLabel(lbl) => {
                self.push_indent();
                self.out.push_str("break ");
                self.out.push_str(&self.fmt_ident(&lbl.raw));
                self.out.push_str(";\n");
            }
            Stmt::ContinueLabel(lbl) => {
                self.push_indent();
                self.out.push_str("continue ");
                self.out.push_str(&self.fmt_ident(&lbl.raw));
                self.out.push_str(";\n");
            }
            Stmt::Labeled { label, stmt } => {
                self.push_indent();
                self.out.push_str(&self.fmt_ident(&label.raw));
                self.out.push_str(":\n");
                self.write_stmt(stmt);
            }
            Stmt::Return(val) => {
                self.push_indent();
                match val {
                    Some(e) => {
                        self.out.push_str("return ");
                        self.write_expr(e, 0);
                        self.out.push_str(";\n");
                    }
                    None => self.out.push_str("return;\n"),
                }
            }
            Stmt::Throw(e) => {
                self.push_indent();
                self.out.push_str("throw ");
                self.write_expr(e, 0);
                self.out.push_str(";\n");
            }
            Stmt::Try {
                try_body,
                catch_clause,
                finally_body,
            } => {
                self.push_indent();
                self.out.push_str("try {\n");
                self.indent += 1;
                for s in try_body {
                    self.write_stmt(s);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push('}');
                if let Some(CatchClause {
                    reg,
                    name,
                    ty,
                    body,
                }) = catch_clause
                {
                    self.out.push_str(" catch (");
                    if let Some(r) = reg {
                        let _ = write!(self.out, "@reg({r}) ");
                    }
                    self.out.push_str(&self.fmt_ident(&name.raw));
                    if let Some(ref t) = ty {
                        self.out.push(':');
                        self.write_dotted(t);
                    }
                    self.out.push_str(") {\n");
                    self.indent += 1;
                    for s in body {
                        self.write_stmt(s);
                    }
                    self.indent -= 1;
                    self.push_indent();
                    self.out.push('}');
                }
                if let Some(ref fin) = finally_body {
                    self.out.push_str(" finally {\n");
                    self.indent += 1;
                    for s in fin {
                        self.write_stmt(s);
                    }
                    self.indent -= 1;
                    self.push_indent();
                    self.out.push('}');
                }
                self.out.push('\n');
            }
            Stmt::With { object, body } => {
                self.push_indent();
                self.out.push_str("with (");
                self.write_expr(object, 0);
                self.out.push_str(") {\n");
                self.indent += 1;
                for s in body {
                    self.write_stmt(s);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push_str("}\n");
            }
            Stmt::TellTarget { target, body } => {
                self.push_indent();
                self.out.push_str("tellTarget (");
                self.write_expr(target, 0);
                self.out.push_str(") {\n");
                self.indent += 1;
                for s in body {
                    self.write_stmt(s);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push_str("}\n");
            }
            Stmt::IfFrameLoaded { frame, body } => {
                self.push_indent();
                self.out.push_str("ifFrameLoaded (");
                self.write_expr(frame, 0);
                self.out.push_str(") {\n");
                self.indent += 1;
                for s in body {
                    self.write_stmt(s);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push_str("}\n");
            }
            Stmt::RawActions(block) => {
                self.push_indent();
                self.write_raw_actions_block(block);
                self.out.push('\n');
            }
        }
    }

    fn write_if_chain(&mut self, cond: &Expr, then_branch: &Stmt, else_branch: Option<&Stmt>) {
        let mut cur_cond = cond;
        let mut cur_then = then_branch;
        let mut cur_else = else_branch;
        loop {
            self.out.push_str("if (");
            self.write_expr(cur_cond, 0);
            self.out.push_str(") ");
            self.write_stmt_as_block(cur_then);
            match cur_else {
                Some(Stmt::If {
                    cond: c2,
                    then_branch: t2,
                    else_branch: e2,
                }) => {
                    self.out.push_str(" else ");
                    cur_cond = c2;
                    cur_then = t2;
                    cur_else = e2.as_deref();
                }
                Some(other) => {
                    self.out.push_str(" else ");
                    self.write_stmt_as_block(other);
                    break;
                }
                None => break,
            }
        }
    }

    fn write_stmt_as_block(&mut self, stmt: &Stmt) {
        self.out.push_str("{\n");
        self.indent += 1;
        match stmt {
            Stmt::Block(stmts) => {
                for s in stmts {
                    self.write_stmt(s);
                }
            }
            other => self.write_stmt(other),
        }
        self.indent -= 1;
        self.push_indent();
        self.out.push('}');
    }

    fn write_raw_actions_block(&mut self, block: &RawActionsBlock) {
        let _ = writeln!(
            self.out,
            "raw_actions(stack_in: {}, stack_out: {}) {{",
            block.stack_in, block.stack_out
        );
        self.indent += 1;
        for item in &block.items {
            self.write_raw_action_item(item);
        }
        self.indent -= 1;
        self.push_indent();
        self.out.push('}');
    }

    fn write_raw_action_item(&mut self, item: &RawActionItem) {
        self.push_indent();
        match item {
            RawActionItem::Label(lbl) => {
                self.out.push_str(lbl);
                self.out.push_str(":\n");
            }
            RawActionItem::Simple(name) => {
                self.out.push_str(name);
                self.out.push('\n');
            }
            RawActionItem::Push(vals) => {
                self.out.push_str("Push ");
                for (i, v) in vals.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    match v {
                        RawPushOperand::String(s) => self.out.push_str(&format_as2_string_lit(s)),
                        RawPushOperand::Float32(bits) => {
                            let _ = write!(
                                self.out,
                                "f32:{}",
                                format_f64_clean(f64::from(f32::from_bits(*bits)))
                            );
                        }
                        RawPushOperand::Null => self.out.push_str("null"),
                        RawPushOperand::Undefined => self.out.push_str("undefined"),
                        RawPushOperand::Register(r) => {
                            let _ = write!(self.out, "r:{r}");
                        }
                        RawPushOperand::Boolean(b) => {
                            self.out.push_str(if *b { "true" } else { "false" });
                        }
                        RawPushOperand::Double(bits) => {
                            let v = f64::from_bits(*bits);
                            let s = format_f64_clean(v);
                            if !s.contains('.') && !s.contains('e') && !s.contains('E') && v.is_finite() {
                                self.out.push_str(&s);
                                self.out.push_str(".0");
                            } else {
                                self.out.push_str(&s);
                            }
                        }
                        RawPushOperand::Int(i) => {
                            let _ = write!(self.out, "{i}");
                        }
                        RawPushOperand::Constant8(idx) => {
                            let _ = write!(self.out, "c8:{idx}");
                        }
                        RawPushOperand::Constant16(idx) => {
                            let _ = write!(self.out, "c16:{idx}");
                        }
                    }
                }
                self.out.push('\n');
            }
            RawActionItem::Jump(lbl) => {
                let _ = writeln!(self.out, "Jump {lbl}");
            }
            RawActionItem::If(lbl) => {
                let _ = writeln!(self.out, "If {lbl}");
            }
            RawActionItem::StoreRegister(r) => {
                let _ = writeln!(self.out, "StoreRegister {r}");
            }
            RawActionItem::GotoFrame(f) => {
                let _ = writeln!(self.out, "GotoFrame {f}");
            }
            RawActionItem::GetUrl { url, target } => {
                let _ = writeln!(
                    self.out,
                    "GetUrl {}, {}",
                    format_as2_string_lit(url),
                    format_as2_string_lit(target)
                );
            }
            RawActionItem::GetUrl2(fl) => {
                let _ = writeln!(self.out, "GetUrl2 {fl}");
            }
            RawActionItem::WaitForFrame { frame, skip_count } => {
                let _ = writeln!(self.out, "WaitForFrame {frame}, {skip_count}");
            }
            RawActionItem::WaitForFrame2(skip) => {
                let _ = writeln!(self.out, "WaitForFrame2 {skip}");
            }
            RawActionItem::SetTarget(t) => {
                let _ = writeln!(self.out, "SetTarget {}", format_as2_string_lit(t));
            }
            RawActionItem::GotoLabel(l) => {
                let _ = writeln!(self.out, "GotoLabel {}", format_as2_string_lit(l));
            }
            RawActionItem::GotoFrame2 { flags, scene_bias } => match scene_bias {
                Some(b) => {
                    let _ = writeln!(self.out, "GotoFrame2 {flags}, {b}");
                }
                None => {
                    let _ = writeln!(self.out, "GotoFrame2 {flags}");
                }
            },
            RawActionItem::StrictMode(m) => {
                let _ = writeln!(self.out, "StrictMode {m}");
            }
            RawActionItem::ConstantPool(pool) => {
                self.out.push_str("ConstantPool [");
                for (i, s) in pool.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(&format_as2_string_lit(s));
                }
                self.out.push_str("]\n");
            }
            RawActionItem::With(body) => {
                self.out.push_str("With {\n");
                self.indent += 1;
                for it in body {
                    self.write_raw_action_item(it);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push_str("}\n");
            }
            RawActionItem::DefineFunction { name, params, body } => {
                let _ = write!(self.out, "DefineFunction {}(", format_as2_string_lit(name));
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(&format_as2_string_lit(p));
                }
                self.out.push_str(") {\n");
                self.indent += 1;
                for it in body {
                    self.write_raw_action_item(it);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push_str("}\n");
            }
            RawActionItem::DefineFunction2 {
                name,
                register_count,
                flags,
                params,
                body,
            } => {
                let _ = write!(
                    self.out,
                    "DefineFunction2 {}(regs: {register_count}, flags: {flags}, params: [",
                    format_as2_string_lit(name)
                );
                for (i, (r, p)) in params.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    let _ = write!(self.out, "({r}, {})", format_as2_string_lit(p));
                }
                self.out.push_str("]) {\n");
                self.indent += 1;
                for it in body {
                    self.write_raw_action_item(it);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push_str("}\n");
            }
            RawActionItem::Try {
                reserved_flags,
                catch_target,
                try_body,
                catch_body,
                finally_body,
            } => {
                self.out.push_str("Try(");
                match catch_target {
                    TryCatchTarget::Variable(v) => {
                        let _ = write!(self.out, "catch_var: {}", format_as2_string_lit(v));
                    }
                    TryCatchTarget::Register(r) => {
                        let _ = write!(self.out, "catch_reg: {r}");
                    }
                }
                if *reserved_flags != 0 {
                    let _ = write!(self.out, ", reserved: {reserved_flags}");
                }
                self.out.push_str(") {\n");
                self.indent += 1;
                for it in try_body {
                    self.write_raw_action_item(it);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push('}');
                if let Some(ref cb) = catch_body {
                    self.out.push_str(" catch {\n");
                    self.indent += 1;
                    for it in cb {
                        self.write_raw_action_item(it);
                    }
                    self.indent -= 1;
                    self.push_indent();
                    self.out.push('}');
                }
                if let Some(ref fb) = finally_body {
                    self.out.push_str(" finally {\n");
                    self.indent += 1;
                    for it in fb {
                        self.write_raw_action_item(it);
                    }
                    self.indent -= 1;
                    self.push_indent();
                    self.out.push('}');
                }
                self.out.push('\n');
            }
            RawActionItem::RawOp { opcode, payload } => {
                let _ = write!(self.out, "RawOp 0x{opcode:02X} \"");
                for &b in payload {
                    let _ = write!(self.out, "{b:02X}");
                }
                self.out.push_str("\"\n");
            }
        }
    }

    fn write_expr(&mut self, expr: &Expr, min_prec: u8) {
        let prec = expr_precedence(expr);
        let parens = prec < min_prec;
        if parens {
            self.out.push('(');
        }
        match expr {
            Expr::Null => self.out.push_str("null"),
            Expr::Undefined => self.out.push_str("undefined"),
            Expr::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            Expr::Number(n) => self.out.push_str(&format_number(*n)),
            Expr::String(s) => self.out.push_str(&self.fmt_str(s)),
            Expr::Ident(id) => self.out.push_str(&self.fmt_ident(&id.raw)),
            Expr::Register(r) => {
                let _ = write!(self.out, "@reg({r})");
            }
            Expr::This => self.out.push_str("this"),
            Expr::Super => self.out.push_str("super"),
            Expr::Array(elems) => {
                self.out.push('[');
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_expr(e, 1);
                }
                self.out.push(']');
            }
            Expr::Object(entries) => {
                self.out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    match k {
                        ObjectKey::Ident(id) => self.out.push_str(&self.fmt_ident(&id.raw)),
                        ObjectKey::String(s) => self.out.push_str(&self.fmt_str(s)),
                        ObjectKey::Number(n) => self.out.push_str(&format_number(*n)),
                    }
                    self.out.push_str(": ");
                    self.write_expr(v, 1);
                }
                self.out.push('}');
            }
            Expr::Member { object, property } => {
                let wrap_num = matches!(**object, Expr::Number(_));
                if wrap_num {
                    self.out.push('(');
                }
                self.write_expr(object, 15);
                if wrap_num {
                    self.out.push(')');
                }
                self.out.push('.');
                self.out.push_str(&self.fmt_ident(&property.raw));
            }
            Expr::Index { object, index } => {
                self.write_expr(object, 15);
                self.out.push('[');
                self.write_expr(index, 0);
                self.out.push(']');
            }
            Expr::Call { callee, args } => {
                self.write_expr(callee, 15);
                self.out.push('(');
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_expr(a, 1);
                }
                self.out.push(')');
            }
            Expr::New { callee, args } => {
                self.out.push_str("new ");
                let wrap_callee = new_callee_needs_parens(callee);
                if wrap_callee {
                    self.out.push('(');
                }
                self.write_expr(callee, 15);
                if wrap_callee {
                    self.out.push(')');
                }
                self.out.push('(');
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_expr(a, 1);
                }
                self.out.push(')');
            }
            Expr::Unary { op, expr } => {
                let s = match op {
                    UnaryOp::Neg => "-",
                    UnaryOp::Pos => "+",
                    UnaryOp::Not => "!",
                    UnaryOp::BitNot => "~",
                    UnaryOp::TypeOf => "typeof ",
                    UnaryOp::Delete => "delete ",
                    UnaryOp::Void => "void ",
                };
                self.out.push_str(s);
                let collide = unary_sign_collides(*op, expr);
                if collide {
                    self.out.push('(');
                }
                self.write_expr(expr, 13);
                if collide {
                    self.out.push(')');
                }
            }
            Expr::Update { op, prefix, target } => {
                let s = match op {
                    UpdateOp::Inc => "++",
                    UpdateOp::Dec => "--",
                };
                if *prefix {
                    self.out.push_str(s);
                    self.write_expr(target, 14);
                } else {
                    self.write_expr(target, 14);
                    self.out.push_str(s);
                }
            }
            Expr::Binary { op, lhs, rhs } => {
                let bp = bin_precedence(*op);
                self.write_expr(lhs, bp);
                self.out.push(' ');
                self.out.push_str(bin_op_str(*op));
                self.out.push(' ');
                self.write_expr(rhs, bp + 1);
            }
            Expr::Assign { op, lhs, rhs } => {
                self.write_expr(lhs, 14);
                self.out.push(' ');
                self.out.push_str(assign_op_str(*op));
                self.out.push(' ');
                self.write_expr(rhs, 1);
            }
            Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                self.write_expr(cond, 3);
                self.out.push_str(" ? ");
                self.write_expr(then_expr, 2);
                self.out.push_str(" : ");
                self.write_expr(else_expr, 2);
            }
            Expr::Function(decl) => {
                self.out.push_str("function");
                if let Some(ref name) = decl.name {
                    self.out.push(' ');
                    self.out.push_str(&self.fmt_ident(&name.raw));
                }
                self.write_fn_sig_and_body(decl);
            }
            Expr::Seq(items) => {
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_expr(it, 1);
                }
            }
            Expr::RawActions(block) => {
                self.write_raw_actions_block(block);
            }
        }
        if parens {
            self.out.push(')');
        }
    }
}

fn expr_needs_stmt_parens(mut e: &Expr) -> bool {
    let mut is_root = true;
    loop {
        match e {
            Expr::Object(_) | Expr::Function(_) => return true,
            Expr::RawActions(_) => return !is_root,
            Expr::Member { object, .. }
            | Expr::Index { object, .. }
            | Expr::Call { callee: object, .. } => {
                e = object;
                is_root = false;
            }
            Expr::Update {
                prefix: false,
                target,
                ..
            } => {
                e = target;
                is_root = false;
            }
            Expr::Binary { lhs, .. } | Expr::Assign { lhs, .. } => {
                e = lhs;
                is_root = false;
            }
            Expr::Conditional { cond, .. } => {
                e = cond;
                is_root = false;
            }
            Expr::Seq(items) => {
                if let Some(first) = items.first() {
                    e = first;
                    is_root = false;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

fn new_callee_needs_parens(e: &Expr) -> bool {
    match e {
        Expr::Call { .. } | Expr::New { .. } => true,
        Expr::Member { object, .. } | Expr::Index { object, .. } => new_callee_needs_parens(object),
        _ => false,
    }
}

fn unary_sign_collides(op: UnaryOp, inner: &Expr) -> bool {
    match op {
        UnaryOp::Neg => match inner {
            Expr::Unary {
                op: UnaryOp::Neg, ..
            }
            | Expr::Update {
                op: UpdateOp::Dec,
                prefix: true,
                ..
            } => true,
            Expr::Number(n) => match *n {
                NumberLit::Int(i) => i < 0,
                NumberLit::Float32(b) => {
                    let v = f32::from_bits(b);
                    !v.is_nan() && v.is_sign_negative()
                }
                NumberLit::Double(b) => {
                    let v = f64::from_bits(b);
                    !v.is_nan() && v.is_sign_negative()
                }
            },
            _ => false,
        },
        UnaryOp::Pos => matches!(
            inner,
            Expr::Unary {
                op: UnaryOp::Pos,
                ..
            } | Expr::Update {
                op: UpdateOp::Inc,
                prefix: true,
                ..
            }
        ),
        _ => false,
    }
}

fn expr_precedence(e: &Expr) -> u8 {
    match e {
        Expr::Seq(_) => 0,
        Expr::Assign { .. } => 1,
        Expr::Conditional { .. } => 2,
        Expr::Binary { op, .. } => bin_precedence(*op),
        Expr::Unary { .. } => 13,
        Expr::Update { .. } => 14,
        Expr::Member { .. }
        | Expr::Index { .. }
        | Expr::Call { .. }
        | Expr::New { .. } => 15,
        _ => 16,
    }
}

fn bin_precedence(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::LogicalOr => 3,
        BinaryOp::LogicalAnd => 4,
        BinaryOp::BitOr => 5,
        BinaryOp::BitXor => 6,
        BinaryOp::BitAnd => 7,
        BinaryOp::Eq
        | BinaryOp::Ne
        | BinaryOp::StrictEq
        | BinaryOp::StrictNe
        | BinaryOp::StringEq
        | BinaryOp::StringNe => 8,
        BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge
        | BinaryOp::StringLt
        | BinaryOp::StringGt
        | BinaryOp::InstanceOf => 9,
        BinaryOp::Shl | BinaryOp::Shr | BinaryOp::UShr => 10,
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::StringAdd => 11,
        BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => 12,
    }
}

fn bin_op_str(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Mod => "%",
        BinaryOp::StringAdd => "add",
        BinaryOp::BitAnd => "&",
        BinaryOp::BitOr => "|",
        BinaryOp::BitXor => "^",
        BinaryOp::Shl => "<<",
        BinaryOp::Shr => ">>",
        BinaryOp::UShr => ">>>",
        BinaryOp::Eq => "==",
        BinaryOp::Ne => "!=",
        BinaryOp::StrictEq => "===",
        BinaryOp::StrictNe => "!==",
        BinaryOp::Lt => "<",
        BinaryOp::Le => "<=",
        BinaryOp::Gt => ">",
        BinaryOp::Ge => ">=",
        BinaryOp::StringEq => "eq",
        BinaryOp::StringNe => "ne",
        BinaryOp::StringLt => "lt",
        BinaryOp::StringGt => "gt",
        BinaryOp::LogicalAnd => "&&",
        BinaryOp::LogicalOr => "||",
        BinaryOp::InstanceOf => "instanceof",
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
        AssignOp::BitAndAssign => "&=",
        AssignOp::BitOrAssign => "|=",
        AssignOp::BitXorAssign => "^=",
        AssignOp::ShlAssign => "<<=",
        AssignOp::ShrAssign => ">>=",
        AssignOp::UShrAssign => ">>>=",
        AssignOp::LogicalAndAssign => "&&=",
        AssignOp::LogicalOrAssign => "||=",
    }
}
