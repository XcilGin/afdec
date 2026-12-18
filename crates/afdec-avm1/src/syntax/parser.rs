//! Zero-dependency recursive-descent & Pratt parser for `Afdec-AS2`.

use crate::action::{parse_key_code_str, ImplicitVar, TryCatchTarget};
use crate::ast::{
    As2Item, As2Program, AssignOp, BinaryOp, CatchClause, ClassDecl, ClassMember, EventHandlerDecl,
    EventSpec, EventTrigger, Expr, Fn2Annotation, FnDecl, ForInBinding, ForInit, Ident,
    InterfaceDecl, InterfaceMethodSig, MemberVisibility, MethodKind, NumberLit, ObjectKey,
    ParamDecl, RawActionItem, RawActionsBlock, RawPushOperand, Stmt, SwitchCase, UnaryOp, UpdateOp,
    VarDeclarator,
};
use crate::error::As2DialectError;
use crate::string::Avm1String;
use crate::syntax::lexer::{tokenize_as2, tokenize_as2_with_codepage, As2Token, As2TokenKind};
use afdec_core::SourceSpan;
use afdec_swf::SwfCodepage;

const MAX_PARSE_DEPTH: usize = 256;

/// Parses a complete `Afdec-AS2` source unit into an [`As2Program`].
pub fn parse_as2_program(src: &str) -> Result<As2Program, As2DialectError> {
    parse_as2_program_with_codepage(src, SwfCodepage::Utf8)
}

/// Parses a complete `Afdec-AS2` source unit using `codepage` for unescaped non-ASCII literals.
pub fn parse_as2_program_with_codepage(
    src: &str,
    codepage: SwfCodepage,
) -> Result<As2Program, As2DialectError> {
    let tokens = tokenize_as2_with_codepage(src, codepage)?;
    let mut p = Parser::new(tokens);
    p.parse_program()
}

/// Parses a sequence of `Afdec-AS2` statements.
pub fn parse_as2_stmts(src: &str) -> Result<Vec<Stmt>, As2DialectError> {
    let tokens = tokenize_as2(src)?;
    let mut p = Parser::new(tokens);
    let mut stmts = Vec::new();
    while !p.is_eof() {
        stmts.push(p.parse_stmt()?);
    }
    Ok(stmts)
}

/// Parses a single `Afdec-AS2` expression.
pub fn parse_as2_expr(src: &str) -> Result<Expr, As2DialectError> {
    let tokens = tokenize_as2(src)?;
    let mut p = Parser::new(tokens);
    let expr = p.parse_expr()?;
    if !p.is_eof() {
        return Err(p.err("end of expression", "unexpected trailing token"));
    }
    Ok(expr)
}

struct Parser {
    tokens: Vec<As2Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn new(tokens: Vec<As2Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    #[inline]
    fn cur(&self) -> &As2Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("tokens has Eof"))
    }

    #[inline]
    fn peek(&self, delta: usize) -> &As2Token {
        self.tokens
            .get(self.pos + delta)
            .unwrap_or_else(|| self.tokens.last().expect("tokens has Eof"))
    }

    #[inline]
    fn is_eof(&self) -> bool {
        matches!(self.cur().kind, As2TokenKind::Eof)
    }

    #[inline]
    fn bump(&mut self) -> As2Token {
        let tok = self.cur().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn err(&self, expected: &str, msg: impl Into<String>) -> As2DialectError {
        let tok = self.cur();
        As2DialectError::Syntax {
            line: tok.line,
            column: tok.column,
            span: tok.span,
            expected: expected.to_owned(),
            found: format!("{:?}", tok.kind),
            message: msg.into(),
        }
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.cur().kind, As2TokenKind::Ident(s) if s.as_str() == kw)
    }

    fn is_kw_at(&self, delta: usize, kw: &str) -> bool {
        matches!(&self.peek(delta).kind, As2TokenKind::Ident(s) if s.as_str() == kw)
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<(), As2DialectError> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            Err(self.err(kw, format!("expected keyword `{kw}`")))
        }
    }

    fn eat(&mut self, kind: &As2TokenKind) -> bool {
        if &self.cur().kind == kind {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &As2TokenKind, label: &str) -> Result<As2Token, As2DialectError> {
        if &self.cur().kind == kind {
            Ok(self.bump())
        } else {
            Err(self.err(label, format!("expected `{label}`")))
        }
    }

    fn eat_semi(&mut self) {
        self.eat(&As2TokenKind::Semi);
    }

    fn parse_ident(&mut self) -> Result<Ident, As2DialectError> {
        let tok = self.cur().clone();
        match tok.kind {
            As2TokenKind::Ident(s) | As2TokenKind::BacktickIdent(s) => {
                self.bump();
                Ok(Ident::new(s, tok.span))
            }
            _ => Err(self.err("identifier", "expected identifier")),
        }
    }

    fn parse_dotted_ident(&mut self) -> Result<Vec<Ident>, As2DialectError> {
        let mut parts = vec![self.parse_ident()?];
        while self.eat(&As2TokenKind::Dot) {
            parts.push(self.parse_ident()?);
        }
        Ok(parts)
    }

    fn parse_optional_type_ann(&mut self) -> Result<Option<Vec<Ident>>, As2DialectError> {
        if self.eat(&As2TokenKind::Colon) {
            Ok(Some(self.parse_dotted_ident()?))
        } else {
            Ok(None)
        }
    }

    fn parse_at_reg(&mut self) -> Result<u8, As2DialectError> {
        self.expect(&As2TokenKind::AtReg, "@reg")?;
        self.expect(&As2TokenKind::LParen, "(")?;
        let n = self.parse_u8_lit()?;
        self.expect(&As2TokenKind::RParen, ")")?;
        Ok(n)
    }

    fn parse_u8_lit(&mut self) -> Result<u8, As2DialectError> {
        let tok = self.cur().clone();
        if let As2TokenKind::IntLit(v) = tok.kind {
            if let Ok(b) = u8::try_from(v) {
                self.bump();
                return Ok(b);
            }
        }
        Err(self.err("u8 integer (0..=255)", "expected register/byte integer"))
    }

    fn parse_u16_lit(&mut self) -> Result<u16, As2DialectError> {
        let tok = self.cur().clone();
        if let As2TokenKind::IntLit(v) = tok.kind {
            if let Ok(u) = u16::try_from(v) {
                self.bump();
                return Ok(u);
            }
        }
        Err(self.err("u16 integer", "expected unsigned 16-bit integer"))
    }

    fn parse_string_lit(&mut self) -> Result<Avm1String, As2DialectError> {
        let tok = self.cur().clone();
        if let As2TokenKind::StringLit(s) = tok.kind {
            self.bump();
            Ok(s)
        } else {
            Err(self.err("string literal", "expected string literal"))
        }
    }

    fn parse_program(&mut self) -> Result<As2Program, As2DialectError> {
        let mut items = Vec::new();
        while !self.is_eof() {
            // Allow AS2 `import pkg.Class;` or `import pkg.*;` declarations as no-op top-level headers
            if self.eat_kw("import") {
                let _ = self.parse_ident()?;
                while self.eat(&As2TokenKind::Dot) {
                    if self.eat(&As2TokenKind::Star) {
                        break;
                    }
                    let _ = self.parse_ident()?;
                }
                self.eat_semi();
                continue;
            }
            if (self.is_kw("on") || self.is_kw("onClipEvent"))
                && matches!(self.peek(1).kind, As2TokenKind::LParen)
            {
                items.push(As2Item::EventHandler(self.parse_event_handler()?));
            } else if self.is_class_start() {
                items.push(As2Item::Class(self.parse_class_decl()?));
            } else if self.is_kw("interface") {
                items.push(As2Item::Interface(self.parse_interface_decl()?));
            } else {
                items.push(As2Item::Stmt(self.parse_stmt()?));
            }
        }
        Ok(As2Program { items })
    }

    fn is_class_start(&self) -> bool {
        if self.is_kw("class") {
            return true;
        }
        if (self.is_kw("dynamic") || self.is_kw("intrinsic"))
            && (self.is_kw_at(1, "class")
                || ((self.is_kw_at(1, "dynamic") || self.is_kw_at(1, "intrinsic"))
                    && self.is_kw_at(2, "class")))
        {
            return true;
        }
        false
    }

    fn parse_event_handler(&mut self) -> Result<EventHandlerDecl, As2DialectError> {
        let start = self.cur().span;
        let is_clip = if self.eat_kw("onClipEvent") {
            true
        } else {
            self.expect_kw("on")?;
            false
        };
        self.expect(&As2TokenKind::LParen, "(")?;
        let mut specs = Vec::new();
        while !matches!(self.cur().kind, As2TokenKind::RParen | As2TokenKind::Eof) {
            if self.eat_kw("keyPress") {
                let kc = match &self.cur().kind {
                    As2TokenKind::StringLit(s) => {
                        let s = s.clone();
                        self.bump();
                        parse_key_code_str(s.as_str()).unwrap_or_else(|| {
                            s.raw_bytes().first().copied().unwrap_or(0)
                        })
                    }
                    As2TokenKind::IntLit(_) => self.parse_u8_lit()?,
                    _ => return Err(self.err("key code string or integer", "invalid keyPress")),
                };
                specs.push(EventSpec::KeyPress(kc));
            } else {
                let id = self.parse_ident()?;
                specs.push(EventSpec::Named(id.as_str().to_owned()));
            }
            if !self.eat(&As2TokenKind::Comma) {
                break;
            }
        }
        self.expect(&As2TokenKind::RParen, ")")?;
        let body = self.parse_block_stmts()?;
        let trigger = if is_clip {
            EventTrigger::ClipEvent(specs)
        } else {
            EventTrigger::ButtonCond(specs)
        };
        Ok(EventHandlerDecl {
            trigger,
            body,
            span: start,
        })
    }

    fn parse_class_decl(&mut self) -> Result<ClassDecl, As2DialectError> {
        let span = self.cur().span;
        let mut is_dynamic = false;
        let mut is_intrinsic = false;
        loop {
            if self.eat_kw("dynamic") {
                is_dynamic = true;
            } else if self.eat_kw("intrinsic") {
                is_intrinsic = true;
            } else {
                break;
            }
        }
        self.expect_kw("class")?;
        let name = self.parse_dotted_ident()?;
        let extends = if self.eat_kw("extends") {
            Some(self.parse_dotted_ident()?)
        } else {
            None
        };
        let mut implements = Vec::new();
        if self.eat_kw("implements") {
            implements.push(self.parse_dotted_ident()?);
            while self.eat(&As2TokenKind::Comma) {
                implements.push(self.parse_dotted_ident()?);
            }
        }
        self.expect(&As2TokenKind::LBrace, "{")?;
        let mut members = Vec::new();
        while !matches!(self.cur().kind, As2TokenKind::RBrace | As2TokenKind::Eof) {
            if self.eat(&As2TokenKind::Semi) {
                continue;
            }
            let mspan = self.cur().span;
            let mut visibility = MemberVisibility::Default;
            let mut is_static = false;
            loop {
                if self.eat_kw("public") {
                    visibility = MemberVisibility::Public;
                } else if self.eat_kw("private") {
                    visibility = MemberVisibility::Private;
                } else if self.eat_kw("static") {
                    is_static = true;
                } else {
                    break;
                }
            }
            if self.eat_kw("var") {
                let fname = self.parse_ident()?;
                let ty = self.parse_optional_type_ann()?;
                let init = if self.eat(&As2TokenKind::Assign) {
                    Some(self.parse_assignment()?)
                } else {
                    None
                };
                self.eat_semi();
                members.push(ClassMember::Field {
                    visibility,
                    is_static,
                    name: fname,
                    ty,
                    init,
                    span: mspan,
                });
            } else if self.eat_kw("function") {
                let kind = if self.is_kw("get")
                    && !matches!(self.peek(1).kind, As2TokenKind::LParen)
                {
                    self.bump();
                    MethodKind::Get
                } else if self.is_kw("set")
                    && !matches!(self.peek(1).kind, As2TokenKind::LParen)
                {
                    self.bump();
                    MethodKind::Set
                } else {
                    MethodKind::Normal
                };
                let decl = self.parse_fn_tail(true, mspan)?;
                members.push(ClassMember::Method {
                    visibility,
                    is_static,
                    kind,
                    decl,
                    span: mspan,
                });
            } else {
                return Err(self.err("var or function", "unexpected token inside class body"));
            }
        }
        self.expect(&As2TokenKind::RBrace, "}")?;
        Ok(ClassDecl {
            is_dynamic,
            is_intrinsic,
            name,
            extends,
            implements,
            members,
            span,
        })
    }

    fn parse_interface_decl(&mut self) -> Result<InterfaceDecl, As2DialectError> {
        let span = self.cur().span;
        self.expect_kw("interface")?;
        let name = self.parse_dotted_ident()?;
        let extends = if self.eat_kw("extends") {
            Some(self.parse_dotted_ident()?)
        } else {
            None
        };
        self.expect(&As2TokenKind::LBrace, "{")?;
        let mut methods = Vec::new();
        while !matches!(self.cur().kind, As2TokenKind::RBrace | As2TokenKind::Eof) {
            if self.eat(&As2TokenKind::Semi) {
                continue;
            }
            let mspan = self.cur().span;
            self.eat_kw("public");
            self.expect_kw("function")?;
            let mname = self.parse_ident()?;
            let params = self.parse_param_list()?;
            let return_type = self.parse_optional_type_ann()?;
            self.eat_semi();
            methods.push(InterfaceMethodSig {
                name: mname,
                params,
                return_type,
                span: mspan,
            });
        }
        self.expect(&As2TokenKind::RBrace, "}")?;
        Ok(InterfaceDecl {
            name,
            extends,
            methods,
            span,
        })
    }

    fn parse_param_list(&mut self) -> Result<Vec<ParamDecl>, As2DialectError> {
        self.expect(&As2TokenKind::LParen, "(")?;
        let mut params = Vec::new();
        while !matches!(self.cur().kind, As2TokenKind::RParen | As2TokenKind::Eof) {
            let reg = if matches!(self.cur().kind, As2TokenKind::AtReg) {
                Some(self.parse_at_reg()?)
            } else {
                None
            };
            let name = self.parse_ident()?;
            let ty = self.parse_optional_type_ann()?;
            params.push(ParamDecl { reg, name, ty });
            if !self.eat(&As2TokenKind::Comma) {
                break;
            }
        }
        self.expect(&As2TokenKind::RParen, ")")?;
        Ok(params)
    }

    fn parse_fn2_annotation(&mut self) -> Result<Fn2Annotation, As2DialectError> {
        self.expect(&As2TokenKind::AtFn2, "@fn2")?;
        self.expect(&As2TokenKind::LParen, "(")?;
        let mut preload = Vec::new();
        let mut suppress = Vec::new();
        let mut regs: u8 = 0;
        let mut reserved_hi: u8 = 0;

        while !matches!(self.cur().kind, As2TokenKind::RParen | As2TokenKind::Eof) {
            let key = self.parse_ident()?;
            self.expect(&As2TokenKind::Colon, ":")?;
            match key.as_str() {
                "preload" => {
                    self.expect(&As2TokenKind::LBracket, "[")?;
                    while !matches!(self.cur().kind, As2TokenKind::RBracket | As2TokenKind::Eof) {
                        let v = self.parse_ident()?;
                        let iv = ImplicitVar::parse_name(v.as_str()).ok_or_else(|| {
                            self.err(
                                "this|arguments|super|_root|_parent|_global",
                                format!("unknown preload variable `{}`", v.as_str()),
                            )
                        })?;
                        preload.push(iv);
                        if !self.eat(&As2TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&As2TokenKind::RBracket, "]")?;
                }
                "suppress" => {
                    self.expect(&As2TokenKind::LBracket, "[")?;
                    while !matches!(self.cur().kind, As2TokenKind::RBracket | As2TokenKind::Eof) {
                        let v = self.parse_ident()?;
                        let iv = ImplicitVar::parse_name(v.as_str()).ok_or_else(|| {
                            self.err(
                                "this|arguments|super",
                                format!("unknown suppress variable `{}`", v.as_str()),
                            )
                        })?;
                        suppress.push(iv);
                        if !self.eat(&As2TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&As2TokenKind::RBracket, "]")?;
                }
                "regs" => {
                    regs = self.parse_u8_lit()?;
                }
                "reserved" => {
                    reserved_hi = self.parse_u8_lit()?;
                }
                other => {
                    return Err(self.err(
                        "preload, suppress, regs, or reserved",
                        format!("unknown @fn2 field `{other}`"),
                    ));
                }
            }
            if !self.eat(&As2TokenKind::Comma) {
                break;
            }
        }
        self.expect(&As2TokenKind::RParen, ")")?;
        Ok(Fn2Annotation {
            preload,
            suppress,
            regs,
            reserved_hi,
        })
    }

    fn parse_fn_tail(&mut self, require_name: bool, span: SourceSpan) -> Result<FnDecl, As2DialectError> {
        let name = if matches!(
            self.cur().kind,
            As2TokenKind::Ident(_) | As2TokenKind::BacktickIdent(_)
        ) {
            Some(self.parse_ident()?)
        } else if require_name {
            return Err(self.err("function name", "expected function name"));
        } else {
            None
        };
        let params = self.parse_param_list()?;
        let return_type = self.parse_optional_type_ann()?;
        let fn2 = if matches!(self.cur().kind, As2TokenKind::AtFn2) {
            Some(self.parse_fn2_annotation()?)
        } else {
            None
        };
        let body = if matches!(self.cur().kind, As2TokenKind::LBrace) {
            self.parse_block_stmts()?
        } else {
            self.eat_semi();
            Vec::new()
        };
        Ok(FnDecl {
            name,
            params,
            return_type,
            fn2,
            body,
            span,
        })
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, As2DialectError> {
        self.expect(&As2TokenKind::LBrace, "{")?;
        let mut out = Vec::new();
        while !matches!(self.cur().kind, As2TokenKind::RBrace | As2TokenKind::Eof) {
            out.push(self.parse_stmt()?);
        }
        self.expect(&As2TokenKind::RBrace, "}")?;
        Ok(out)
    }

    fn parse_var_decls(&mut self, leading_reg: Option<u8>) -> Result<Vec<VarDeclarator>, As2DialectError> {
        self.expect_kw("var")?;
        let mut decls = Vec::new();
        let mut first_reg = leading_reg;
        loop {
            let reg = if let Some(r) = first_reg.take() {
                Some(r)
            } else if matches!(self.cur().kind, As2TokenKind::AtReg) {
                Some(self.parse_at_reg()?)
            } else {
                None
            };
            let name = self.parse_ident()?;
            let ty = self.parse_optional_type_ann()?;
            let init = if self.eat(&As2TokenKind::Assign) {
                Some(self.parse_assignment()?)
            } else {
                None
            };
            decls.push(VarDeclarator {
                reg,
                name,
                ty,
                init,
            });
            if !self.eat(&As2TokenKind::Comma) {
                break;
            }
        }
        Ok(decls)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, As2DialectError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(self.err(
                "shallower nesting",
                format!("statement nesting exceeds maximum depth ({MAX_PARSE_DEPTH})"),
            ));
        }
        self.depth += 1;
        let res = self.parse_stmt_inner();
        self.depth -= 1;
        res
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, As2DialectError> {
        if self.eat(&As2TokenKind::Semi) {
            return Ok(Stmt::Empty);
        }
        if matches!(self.cur().kind, As2TokenKind::LBrace) {
            return Ok(Stmt::Block(self.parse_block_stmts()?));
        }
        // `@reg(n) var x = ...;` vs `@reg(n) = ...;`
        if matches!(self.cur().kind, As2TokenKind::AtReg) {
            // Look ahead past `@reg(N)` (4 tokens: @reg, (, N, )) to see if `var` follows.
            if matches!(self.peek(1).kind, As2TokenKind::LParen)
                && matches!(self.peek(3).kind, As2TokenKind::RParen)
                && self.is_kw_at(4, "var")
            {
                let reg = self.parse_at_reg()?;
                let decls = self.parse_var_decls(Some(reg))?;
                self.eat_semi();
                return Ok(Stmt::Var(decls));
            }
        }
        if self.is_kw("var") {
            let decls = self.parse_var_decls(None)?;
            self.eat_semi();
            return Ok(Stmt::Var(decls));
        }
        if self.is_kw("function") {
            let span = self.cur().span;
            self.bump();
            let decl = self.parse_fn_tail(false, span)?;
            return Ok(Stmt::Function(decl));
        }
        if self.eat_kw("if") {
            let mut arms: Vec<(Expr, Box<Stmt>)> = Vec::new();
            let mut final_else: Option<Box<Stmt>> = None;
            loop {
                self.expect(&As2TokenKind::LParen, "(")?;
                let cond = self.parse_expr()?;
                self.expect(&As2TokenKind::RParen, ")")?;
                let then_branch = Box::new(self.parse_stmt()?);
                arms.push((cond, then_branch));
                if self.eat_kw("else") {
                    if self.eat_kw("if") {
                        continue;
                    }
                    final_else = Some(Box::new(self.parse_stmt()?));
                }
                break;
            }
            let mut acc = final_else;
            for (cond, then_branch) in arms.into_iter().rev() {
                acc = Some(Box::new(Stmt::If {
                    cond,
                    then_branch,
                    else_branch: acc,
                }));
            }
            return Ok(*acc.unwrap());
        }
        if self.eat_kw("while") {
            self.expect(&As2TokenKind::LParen, "(")?;
            let cond = self.parse_expr()?;
            self.expect(&As2TokenKind::RParen, ")")?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::While { cond, body });
        }
        if self.eat_kw("do") {
            let body = Box::new(self.parse_stmt()?);
            self.expect_kw("while")?;
            self.expect(&As2TokenKind::LParen, "(")?;
            let cond = self.parse_expr()?;
            self.expect(&As2TokenKind::RParen, ")")?;
            self.eat_semi();
            return Ok(Stmt::DoWhile { body, cond });
        }
        if self.eat_kw("for") {
            return self.parse_for_stmt();
        }
        if self.eat_kw("switch") {
            return self.parse_switch_stmt();
        }
        if self.eat_kw("break") {
            if !self.cur().had_newline_before
                && matches!(
                    self.cur().kind,
                    As2TokenKind::Ident(_) | As2TokenKind::BacktickIdent(_)
                )
            {
                let lbl = self.parse_ident()?;
                self.eat_semi();
                return Ok(Stmt::BreakLabel(lbl));
            }
            self.eat_semi();
            return Ok(Stmt::Break);
        }
        if self.eat_kw("continue") {
            if !self.cur().had_newline_before
                && matches!(
                    self.cur().kind,
                    As2TokenKind::Ident(_) | As2TokenKind::BacktickIdent(_)
                )
            {
                let lbl = self.parse_ident()?;
                self.eat_semi();
                return Ok(Stmt::ContinueLabel(lbl));
            }
            self.eat_semi();
            return Ok(Stmt::Continue);
        }
        if self.eat_kw("return") {
            let val = if self.cur().had_newline_before
                || matches!(
                    self.cur().kind,
                    As2TokenKind::Semi | As2TokenKind::RBrace | As2TokenKind::Eof
                ) {
                None
            } else {
                Some(self.parse_expr()?)
            };
            self.eat_semi();
            return Ok(Stmt::Return(val));
        }
        if self.eat_kw("throw") {
            let expr = self.parse_expr()?;
            self.eat_semi();
            return Ok(Stmt::Throw(expr));
        }
        if self.eat_kw("try") {
            return self.parse_try_stmt();
        }
        if self.eat_kw("with") {
            self.expect(&As2TokenKind::LParen, "(")?;
            let object = self.parse_expr()?;
            self.expect(&As2TokenKind::RParen, ")")?;
            let body = self.parse_block_stmts()?;
            return Ok(Stmt::With { object, body });
        }
        if self.eat_kw("tellTarget") {
            self.expect(&As2TokenKind::LParen, "(")?;
            let target = self.parse_expr()?;
            self.expect(&As2TokenKind::RParen, ")")?;
            let body = self.parse_block_stmts()?;
            return Ok(Stmt::TellTarget { target, body });
        }
        if self.eat_kw("ifFrameLoaded") {
            self.expect(&As2TokenKind::LParen, "(")?;
            let frame = self.parse_expr()?;
            self.expect(&As2TokenKind::RParen, ")")?;
            let body = self.parse_block_stmts()?;
            return Ok(Stmt::IfFrameLoaded { frame, body });
        }
        if self.is_kw("raw_actions") {
            let block = self.parse_raw_actions_block()?;
            self.eat_semi();
            return Ok(Stmt::RawActions(block));
        }
        // Labeled statement: `label: <stmt>`
        if matches!(
            self.cur().kind,
            As2TokenKind::Ident(_) | As2TokenKind::BacktickIdent(_)
        ) && matches!(self.peek(1).kind, As2TokenKind::Colon)
        {
            let label = self.parse_ident()?;
            self.expect(&As2TokenKind::Colon, ":")?;
            let stmt = self.parse_stmt()?;
            return Ok(Stmt::Labeled {
                label,
                stmt: Box::new(stmt),
            });
        }

        let expr = self.parse_expr()?;
        self.eat_semi();
        Ok(Stmt::Expr(expr))
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, As2DialectError> {
        self.expect(&As2TokenKind::LParen, "(")?;
        if self.eat(&As2TokenKind::Semi) {
            let cond = if matches!(self.cur().kind, As2TokenKind::Semi) {
                None
            } else {
                Some(self.parse_expr()?)
            };
            self.expect(&As2TokenKind::Semi, ";")?;
            let update = if matches!(self.cur().kind, As2TokenKind::RParen) {
                None
            } else {
                Some(self.parse_expr()?)
            };
            self.expect(&As2TokenKind::RParen, ")")?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::For {
                init: None,
                cond,
                update,
                body,
            });
        }

        // Check `for ([@reg(n)] var k [:T] in obj)` vs `for (var ...; ...; ...)`
        let has_leading_reg_var = matches!(self.cur().kind, As2TokenKind::AtReg)
            && matches!(self.peek(1).kind, As2TokenKind::LParen)
            && matches!(self.peek(3).kind, As2TokenKind::RParen)
            && self.is_kw_at(4, "var");

        if self.is_kw("var") || has_leading_reg_var {
            let leading_reg = if has_leading_reg_var {
                Some(self.parse_at_reg()?)
            } else {
                None
            };
            let decls = self.parse_var_decls(leading_reg)?;
            if decls.len() == 1 && decls[0].init.is_none() && self.eat_kw("in") {
                let d = decls.into_iter().next().expect("checked len == 1");
                let object = self.parse_expr()?;
                self.expect(&As2TokenKind::RParen, ")")?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForIn {
                    binding: ForInBinding::Var {
                        reg: d.reg,
                        name: d.name,
                        ty: d.ty,
                    },
                    object,
                    body,
                });
            }
            self.expect(&As2TokenKind::Semi, ";")?;
            let cond = if matches!(self.cur().kind, As2TokenKind::Semi) {
                None
            } else {
                Some(self.parse_expr()?)
            };
            self.expect(&As2TokenKind::Semi, ";")?;
            let update = if matches!(self.cur().kind, As2TokenKind::RParen) {
                None
            } else {
                Some(self.parse_expr()?)
            };
            self.expect(&As2TokenKind::RParen, ")")?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::For {
                init: Some(ForInit::Var(decls)),
                cond,
                update,
                body,
            });
        }

        let first_expr = self.parse_expr()?;
        if self.eat_kw("in") {
            let object = self.parse_expr()?;
            self.expect(&As2TokenKind::RParen, ")")?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::ForIn {
                binding: ForInBinding::Target(first_expr),
                object,
                body,
            });
        }
        self.expect(&As2TokenKind::Semi, ";")?;
        let cond = if matches!(self.cur().kind, As2TokenKind::Semi) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&As2TokenKind::Semi, ";")?;
        let update = if matches!(self.cur().kind, As2TokenKind::RParen) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&As2TokenKind::RParen, ")")?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::For {
            init: Some(ForInit::Expr(first_expr)),
            cond,
            update,
            body,
        })
    }

    fn parse_switch_stmt(&mut self) -> Result<Stmt, As2DialectError> {
        self.expect(&As2TokenKind::LParen, "(")?;
        let discriminant = self.parse_expr()?;
        self.expect(&As2TokenKind::RParen, ")")?;
        self.expect(&As2TokenKind::LBrace, "{")?;
        let mut cases = Vec::new();
        while !matches!(self.cur().kind, As2TokenKind::RBrace | As2TokenKind::Eof) {
            let test = if self.eat_kw("case") {
                let e = self.parse_expr()?;
                self.expect(&As2TokenKind::Colon, ":")?;
                Some(e)
            } else if self.eat_kw("default") {
                self.expect(&As2TokenKind::Colon, ":")?;
                None
            } else {
                return Err(self.err("case or default", "expected `case` or `default` in switch"));
            };
            let mut body = Vec::new();
            while !matches!(self.cur().kind, As2TokenKind::RBrace | As2TokenKind::Eof)
                && !self.is_kw("case")
                && !self.is_kw("default")
            {
                body.push(self.parse_stmt()?);
            }
            cases.push(SwitchCase { test, body });
        }
        self.expect(&As2TokenKind::RBrace, "}")?;
        Ok(Stmt::Switch {
            discriminant,
            cases,
        })
    }

    fn parse_try_stmt(&mut self) -> Result<Stmt, As2DialectError> {
        let try_body = self.parse_block_stmts()?;
        let mut catches = Vec::new();
        while self.eat_kw("catch") {
            self.expect(&As2TokenKind::LParen, "(")?;
            let reg = if matches!(self.cur().kind, As2TokenKind::AtReg) {
                Some(self.parse_at_reg()?)
            } else {
                None
            };
            let name = self.parse_ident()?;
            let ty = self.parse_optional_type_ann()?;
            self.expect(&As2TokenKind::RParen, ")")?;
            let body = self.parse_block_stmts()?;
            catches.push(CatchClause {
                reg,
                name,
                ty,
                body,
            });
        }
        let finally_body = if self.eat_kw("finally") {
            Some(self.parse_block_stmts()?)
        } else {
            None
        };
        if catches.is_empty() && finally_body.is_none() {
            return Err(self.err("catch or finally", "try requires catch or finally"));
        }
        let catch_clause = if catches.len() <= 1 {
            catches.into_iter().next()
        } else {
            let synth_err = Ident::synthetic("__afdec_caught_err");
            let synth_reg = catches.first().and_then(|c| c.reg);
            let mut else_tail: Option<Box<Stmt>> = Some(Box::new(Stmt::Throw(Expr::Ident(
                synth_err.clone(),
            ))));
            for cc in catches.into_iter().rev() {
                let mut arm_body = Vec::with_capacity(cc.body.len() + 1);
                if cc.name.raw != synth_err.raw || cc.reg.is_some() {
                    arm_body.push(Stmt::Var(vec![VarDeclarator {
                        reg: cc.reg,
                        name: cc.name.clone(),
                        ty: cc.ty.clone(),
                        init: Some(Expr::Ident(synth_err.clone())),
                    }]));
                }
                arm_body.extend(cc.body);
                match cc.ty {
                    None => {
                        else_tail = Some(Box::new(Stmt::Block(arm_body)));
                    }
                    Some(ty_parts) => {
                        let mut ty_expr = Expr::Ident(ty_parts[0].clone());
                        for seg in &ty_parts[1..] {
                            ty_expr = Expr::Member {
                                object: Box::new(ty_expr),
                                property: seg.clone(),
                            };
                        }
                        let cond = Expr::Binary {
                            op: BinaryOp::InstanceOf,
                            lhs: Box::new(Expr::Ident(synth_err.clone())),
                            rhs: Box::new(ty_expr),
                        };
                        else_tail = Some(Box::new(Stmt::If {
                            cond,
                            then_branch: Box::new(Stmt::Block(arm_body)),
                            else_branch: else_tail,
                        }));
                    }
                }
            }
            let dispatch_body = match else_tail {
                Some(boxed) => match *boxed {
                    Stmt::Block(v) => v,
                    other => vec![other],
                },
                None => Vec::new(),
            };
            Some(CatchClause {
                reg: synth_reg,
                name: synth_err,
                ty: None,
                body: dispatch_body,
            })
        };
        Ok(Stmt::Try {
            try_body,
            catch_clause,
            finally_body,
        })
    }

    // ========================================================================
    // `raw_actions(stack_in: M, stack_out: N) { ... }` Inline Assembly Parser
    // ========================================================================

    fn parse_raw_actions_block(&mut self) -> Result<RawActionsBlock, As2DialectError> {
        self.expect_kw("raw_actions")?;
        let mut stack_in: u16 = 0;
        let mut stack_out: u16 = 0;
        if self.eat(&As2TokenKind::LParen) {
            while !matches!(self.cur().kind, As2TokenKind::RParen | As2TokenKind::Eof) {
                let key = self.parse_ident()?;
                self.expect(&As2TokenKind::Colon, ":")?;
                let val = self.parse_u16_lit()?;
                match key.as_str() {
                    "stack_in" => stack_in = val,
                    "stack_out" => stack_out = val,
                    other => {
                        return Err(self.err(
                            "stack_in or stack_out",
                            format!("unknown raw_actions param `{other}`"),
                        ));
                    }
                }
                if !self.eat(&As2TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&As2TokenKind::RParen, ")")?;
        }
        let items = self.parse_raw_action_items()?;
        Ok(RawActionsBlock {
            stack_in,
            stack_out,
            items,
        })
    }

    fn parse_raw_action_items(&mut self) -> Result<Vec<RawActionItem>, As2DialectError> {
        self.expect(&As2TokenKind::LBrace, "{")?;
        let mut items = Vec::new();
        while !matches!(self.cur().kind, As2TokenKind::RBrace | As2TokenKind::Eof) {
            if self.eat(&As2TokenKind::Semi) {
                continue;
            }
            // Check label `ident:`
            if matches!(
                self.cur().kind,
                As2TokenKind::Ident(_) | As2TokenKind::BacktickIdent(_)
            ) && matches!(self.peek(1).kind, As2TokenKind::Colon)
            {
                let lbl = self.parse_ident()?;
                self.expect(&As2TokenKind::Colon, ":")?;
                items.push(RawActionItem::Label(lbl.as_str().to_owned()));
                continue;
            }
            let op_ident = self.parse_ident()?;
            let op_name = op_ident.as_str();
            let item = match op_name {
                "Push" => {
                    let mut vals = Vec::new();
                    loop {
                        vals.push(self.parse_raw_push_operand()?);
                        if !self.eat(&As2TokenKind::Comma) {
                            break;
                        }
                    }
                    RawActionItem::Push(vals)
                }
                "Jump" => {
                    let lbl = self.parse_ident()?;
                    RawActionItem::Jump(lbl.as_str().to_owned())
                }
                "If" => {
                    let lbl = self.parse_ident()?;
                    RawActionItem::If(lbl.as_str().to_owned())
                }
                "StoreRegister" => RawActionItem::StoreRegister(self.parse_u8_lit()?),
                "GotoFrame" => RawActionItem::GotoFrame(self.parse_u16_lit()?),
                "GetUrl" => {
                    let url = self.parse_string_lit()?;
                    self.expect(&As2TokenKind::Comma, ",")?;
                    let target = self.parse_string_lit()?;
                    RawActionItem::GetUrl { url, target }
                }
                "GetUrl2" => RawActionItem::GetUrl2(self.parse_u8_lit()?),
                "WaitForFrame" => {
                    let frame = self.parse_u16_lit()?;
                    self.expect(&As2TokenKind::Comma, ",")?;
                    let skip_count = self.parse_u8_lit()?;
                    RawActionItem::WaitForFrame { frame, skip_count }
                }
                "WaitForFrame2" => RawActionItem::WaitForFrame2(self.parse_u8_lit()?),
                "SetTarget" => RawActionItem::SetTarget(self.parse_string_lit()?),
                "GotoLabel" => RawActionItem::GotoLabel(self.parse_string_lit()?),
                "GotoFrame2" => {
                    let flags = self.parse_u8_lit()?;
                    let scene_bias = if self.eat(&As2TokenKind::Comma) {
                        Some(self.parse_u16_lit()?)
                    } else {
                        None
                    };
                    RawActionItem::GotoFrame2 { flags, scene_bias }
                }
                "StrictMode" => RawActionItem::StrictMode(self.parse_u8_lit()?),
                "ConstantPool" => {
                    self.expect(&As2TokenKind::LBracket, "[")?;
                    let mut pool = Vec::new();
                    while !matches!(self.cur().kind, As2TokenKind::RBracket | As2TokenKind::Eof) {
                        pool.push(self.parse_string_lit()?);
                        if !self.eat(&As2TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&As2TokenKind::RBracket, "]")?;
                    RawActionItem::ConstantPool(pool)
                }
                "With" => {
                    let body = self.parse_raw_action_items()?;
                    RawActionItem::With(body)
                }
                "DefineFunction" => {
                    let name = self.parse_string_lit()?;
                    self.expect(&As2TokenKind::LParen, "(")?;
                    let mut params = Vec::new();
                    while !matches!(self.cur().kind, As2TokenKind::RParen | As2TokenKind::Eof) {
                        params.push(self.parse_string_lit()?);
                        if !self.eat(&As2TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&As2TokenKind::RParen, ")")?;
                    let body = self.parse_raw_action_items()?;
                    RawActionItem::DefineFunction { name, params, body }
                }
                "DefineFunction2" => {
                    let name = self.parse_string_lit()?;
                    self.expect(&As2TokenKind::LParen, "(")?;
                    let mut register_count: u8 = 0;
                    let mut flags: u16 = 0;
                    let mut params = Vec::new();
                    while !matches!(self.cur().kind, As2TokenKind::RParen | As2TokenKind::Eof) {
                        let k = self.parse_ident()?;
                        self.expect(&As2TokenKind::Colon, ":")?;
                        match k.as_str() {
                            "regs" => register_count = self.parse_u8_lit()?,
                            "flags" => flags = self.parse_u16_lit()?,
                            "params" => {
                                self.expect(&As2TokenKind::LBracket, "[")?;
                                while !matches!(
                                    self.cur().kind,
                                    As2TokenKind::RBracket | As2TokenKind::Eof
                                ) {
                                    self.expect(&As2TokenKind::LParen, "(")?;
                                    let r = self.parse_u8_lit()?;
                                    self.expect(&As2TokenKind::Comma, ",")?;
                                    let pn = self.parse_string_lit()?;
                                    self.expect(&As2TokenKind::RParen, ")")?;
                                    params.push((r, pn));
                                    if !self.eat(&As2TokenKind::Comma) {
                                        break;
                                    }
                                }
                                self.expect(&As2TokenKind::RBracket, "]")?;
                            }
                            other => {
                                return Err(self.err(
                                    "regs, flags, or params",
                                    format!("unknown DefineFunction2 raw param `{other}`"),
                                ));
                            }
                        }
                        if !self.eat(&As2TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&As2TokenKind::RParen, ")")?;
                    let body = self.parse_raw_action_items()?;
                    RawActionItem::DefineFunction2 {
                        name,
                        register_count,
                        flags,
                        params,
                        body,
                    }
                }
                "Try" => {
                    self.expect(&As2TokenKind::LParen, "(")?;
                    let mut catch_target = TryCatchTarget::Variable(Avm1String::empty());
                    let mut reserved_flags = 0u8;
                    while !matches!(self.cur().kind, As2TokenKind::RParen | As2TokenKind::Eof) {
                        let k = self.parse_ident()?;
                        self.expect(&As2TokenKind::Colon, ":")?;
                        match k.as_str() {
                            "catch_var" => {
                                catch_target = TryCatchTarget::Variable(self.parse_string_lit()?);
                            }
                            "catch_reg" => {
                                catch_target = TryCatchTarget::Register(self.parse_u8_lit()?);
                            }
                            "reserved" => reserved_flags = self.parse_u8_lit()?,
                            other => {
                                return Err(self.err(
                                    "catch_var, catch_reg, or reserved",
                                    format!("unknown raw Try param `{other}`"),
                                ));
                            }
                        }
                        if !self.eat(&As2TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&As2TokenKind::RParen, ")")?;
                    let try_body = self.parse_raw_action_items()?;
                    let catch_body = if self.eat_kw("catch") {
                        Some(self.parse_raw_action_items()?)
                    } else {
                        None
                    };
                    let finally_body = if self.eat_kw("finally") {
                        Some(self.parse_raw_action_items()?)
                    } else {
                        None
                    };
                    RawActionItem::Try {
                        reserved_flags,
                        catch_target,
                        try_body,
                        catch_body,
                        finally_body,
                    }
                }
                "RawOp" => {
                    let op = self.parse_u8_lit()?;
                    let hex_s = self.parse_string_lit()?;
                    let hex = hex_s.as_str();
                    if hex.len() % 2 != 0 {
                        return Err(self.err("even hex string", "odd length RawOp hex payload"));
                    }
                    let mut payload = Vec::with_capacity(hex.len() / 2);
                    let hb = hex.as_bytes();
                    for chunk in hb.chunks_exact(2) {
                        let pair = std::str::from_utf8(chunk)
                            .map_err(|_| self.err("hex", "invalid RawOp hex"))?;
                        let b = u8::from_str_radix(pair, 16)
                            .map_err(|_| self.err("hex", "invalid RawOp hex byte"))?;
                        payload.push(b);
                    }
                    RawActionItem::RawOp { opcode: op, payload }
                }
                simple => RawActionItem::Simple(simple.to_owned()),
            };
            items.push(item);
        }
        self.expect(&As2TokenKind::RBrace, "}")?;
        Ok(items)
    }

    fn parse_raw_push_operand(&mut self) -> Result<RawPushOperand, As2DialectError> {
        let tok = self.cur().clone();
        match tok.kind {
            As2TokenKind::StringLit(s) => {
                self.bump();
                Ok(RawPushOperand::String(s))
            }
            As2TokenKind::IntLit(i) => {
                self.bump();
                if let Ok(i32_v) = i32::try_from(i) {
                    Ok(RawPushOperand::Int(i32_v))
                } else {
                    Ok(RawPushOperand::Double((i as f64).to_bits()))
                }
            }
            As2TokenKind::FloatLit(bits) => {
                self.bump();
                Ok(RawPushOperand::Double(bits))
            }
            As2TokenKind::Minus => {
                self.bump();
                match self.cur().kind {
                    As2TokenKind::IntLit(i) => {
                        self.bump();
                        let neg = i.wrapping_neg();
                        if let Ok(i32_v) = i32::try_from(neg) {
                            Ok(RawPushOperand::Int(i32_v))
                        } else {
                            Ok(RawPushOperand::Double((neg as f64).to_bits()))
                        }
                    }
                    As2TokenKind::FloatLit(bits) => {
                        self.bump();
                        Ok(RawPushOperand::Double((-f64::from_bits(bits)).to_bits()))
                    }
                    As2TokenKind::Ident(ref s) if s.as_str() == "Infinity" => {
                        self.bump();
                        Ok(RawPushOperand::Double(f64::NEG_INFINITY.to_bits()))
                    }
                    _ => Err(self.err("number", "expected number after `-` in Push")),
                }
            }
            As2TokenKind::Ident(ref s) => {
                let name = s.as_str();
                match name {
                    "null" => {
                        self.bump();
                        Ok(RawPushOperand::Null)
                    }
                    "undefined" => {
                        self.bump();
                        Ok(RawPushOperand::Undefined)
                    }
                    "true" => {
                        self.bump();
                        Ok(RawPushOperand::Boolean(true))
                    }
                    "false" => {
                        self.bump();
                        Ok(RawPushOperand::Boolean(false))
                    }
                    "NaN" => {
                        self.bump();
                        Ok(RawPushOperand::Double(f64::NAN.to_bits()))
                    }
                    "Infinity" => {
                        self.bump();
                        Ok(RawPushOperand::Double(f64::INFINITY.to_bits()))
                    }
                    "r" => {
                        self.bump();
                        self.expect(&As2TokenKind::Colon, ":")?;
                        Ok(RawPushOperand::Register(self.parse_u8_lit()?))
                    }
                    "c8" => {
                        self.bump();
                        self.expect(&As2TokenKind::Colon, ":")?;
                        Ok(RawPushOperand::Constant8(self.parse_u8_lit()?))
                    }
                    "c16" => {
                        self.bump();
                        self.expect(&As2TokenKind::Colon, ":")?;
                        Ok(RawPushOperand::Constant16(self.parse_u16_lit()?))
                    }
                    "f32" => {
                        self.bump();
                        self.expect(&As2TokenKind::Colon, ":")?;
                        let neg = self.eat(&As2TokenKind::Minus);
                        let val: f32 = match &self.cur().kind {
                            As2TokenKind::IntLit(i) => {
                                let v = *i as f32;
                                self.bump();
                                v
                            }
                            As2TokenKind::FloatLit(b) => {
                                let v = f64::from_bits(*b) as f32;
                                self.bump();
                                v
                            }
                            As2TokenKind::Ident(s2) if s2.as_str() == "NaN" => {
                                self.bump();
                                f32::NAN
                            }
                            As2TokenKind::Ident(s2) if s2.as_str() == "Infinity" => {
                                self.bump();
                                f32::INFINITY
                            }
                            _ => return Err(self.err("float32", "expected number after f32:")),
                        };
                        let final_v = if neg { -val } else { val };
                        Ok(RawPushOperand::Float32(final_v.to_bits()))
                    }
                    _ => Err(self.err(
                        "Push operand",
                        format!("unexpected Push operand `{name}`"),
                    )),
                }
            }
            _ => Err(self.err("Push operand", "expected Push value operand")),
        }
    }

    // ========================================================================
    // Expressions (Pratt Precedence Climbing)
    // ========================================================================

    fn parse_expr(&mut self) -> Result<Expr, As2DialectError> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(self.err(
                "shallower expression nesting",
                format!("expression nesting exceeds maximum depth ({MAX_PARSE_DEPTH})"),
            ));
        }
        self.depth += 1;
        let res = (|| -> Result<Expr, As2DialectError> {
            let first = self.parse_assignment()?;
            if !self.eat(&As2TokenKind::Comma) {
                return Ok(first);
            }
            let mut seq = vec![first, self.parse_assignment()?];
            while self.eat(&As2TokenKind::Comma) {
                seq.push(self.parse_assignment()?);
            }
            Ok(Expr::Seq(seq))
        })();
        self.depth -= 1;
        res
    }

    fn parse_assignment(&mut self) -> Result<Expr, As2DialectError> {
        let lhs = self.parse_conditional()?;
        let op = match self.cur().kind {
            As2TokenKind::Assign => Some(AssignOp::Assign),
            As2TokenKind::PlusAssign => Some(AssignOp::AddAssign),
            As2TokenKind::MinusAssign => Some(AssignOp::SubAssign),
            As2TokenKind::StarAssign => Some(AssignOp::MulAssign),
            As2TokenKind::SlashAssign => Some(AssignOp::DivAssign),
            As2TokenKind::PercentAssign => Some(AssignOp::ModAssign),
            As2TokenKind::AmpAssign => Some(AssignOp::BitAndAssign),
            As2TokenKind::PipeAssign => Some(AssignOp::BitOrAssign),
            As2TokenKind::CaretAssign => Some(AssignOp::BitXorAssign),
            As2TokenKind::ShlAssign => Some(AssignOp::ShlAssign),
            As2TokenKind::ShrAssign => Some(AssignOp::ShrAssign),
            As2TokenKind::UShrAssign => Some(AssignOp::UShrAssign),
            As2TokenKind::AmpAmpAssign => Some(AssignOp::LogicalAndAssign),
            As2TokenKind::PipePipeAssign => Some(AssignOp::LogicalOrAssign),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let rhs = self.parse_assignment()?;
            Ok(Expr::Assign {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        } else {
            Ok(lhs)
        }
    }

    fn parse_conditional(&mut self) -> Result<Expr, As2DialectError> {
        let cond = self.parse_binary(1)?;
        if self.eat(&As2TokenKind::Question) {
            let then_expr = self.parse_assignment()?;
            self.expect(&As2TokenKind::Colon, ":")?;
            let else_expr = self.parse_assignment()?;
            Ok(Expr::Conditional {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            })
        } else {
            Ok(cond)
        }
    }

    fn peek_binary_op(&self) -> Option<(BinaryOp, u8)> {
        match &self.cur().kind {
            As2TokenKind::PipePipe => Some((BinaryOp::LogicalOr, 1)),
            As2TokenKind::Ident(s) if s.as_str() == "or" => Some((BinaryOp::LogicalOr, 1)),
            As2TokenKind::AmpAmp => Some((BinaryOp::LogicalAnd, 2)),
            As2TokenKind::Ident(s) if s.as_str() == "and" => Some((BinaryOp::LogicalAnd, 2)),
            As2TokenKind::Pipe => Some((BinaryOp::BitOr, 3)),
            As2TokenKind::Caret => Some((BinaryOp::BitXor, 4)),
            As2TokenKind::Amp => Some((BinaryOp::BitAnd, 5)),
            As2TokenKind::EqEq => Some((BinaryOp::Eq, 6)),
            As2TokenKind::NotEq => Some((BinaryOp::Ne, 6)),
            As2TokenKind::StrictEq => Some((BinaryOp::StrictEq, 6)),
            As2TokenKind::StrictNotEq => Some((BinaryOp::StrictNe, 6)),
            As2TokenKind::Ident(s) if s.as_str() == "eq" => Some((BinaryOp::StringEq, 6)),
            As2TokenKind::Ident(s) if s.as_str() == "ne" => Some((BinaryOp::StringNe, 6)),
            As2TokenKind::Lt => Some((BinaryOp::Lt, 7)),
            As2TokenKind::Le => Some((BinaryOp::Le, 7)),
            As2TokenKind::Gt => Some((BinaryOp::Gt, 7)),
            As2TokenKind::Ge => Some((BinaryOp::Ge, 7)),
            As2TokenKind::Ident(s) if s.as_str() == "lt" => Some((BinaryOp::StringLt, 7)),
            As2TokenKind::Ident(s) if s.as_str() == "gt" => Some((BinaryOp::StringGt, 7)),
            As2TokenKind::Ident(s) if s.as_str() == "instanceof" => {
                Some((BinaryOp::InstanceOf, 7))
            }
            As2TokenKind::Shl => Some((BinaryOp::Shl, 8)),
            As2TokenKind::Shr => Some((BinaryOp::Shr, 8)),
            As2TokenKind::UShr => Some((BinaryOp::UShr, 8)),
            As2TokenKind::Plus => Some((BinaryOp::Add, 9)),
            As2TokenKind::Minus => Some((BinaryOp::Sub, 9)),
            As2TokenKind::Ident(s) if s.as_str() == "add" => Some((BinaryOp::StringAdd, 9)),
            As2TokenKind::Star => Some((BinaryOp::Mul, 10)),
            As2TokenKind::Slash => Some((BinaryOp::Div, 10)),
            As2TokenKind::Percent => Some((BinaryOp::Mod, 10)),
            _ => None,
        }
    }

    fn parse_binary(&mut self, min_prec: u8) -> Result<Expr, As2DialectError> {
        let mut lhs = self.parse_unary()?;
        while let Some((op, prec)) = self.peek_binary_op() {
            if prec < min_prec {
                break;
            }
            self.bump();
            let rhs = self.parse_binary(prec + 1)?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, As2DialectError> {
        match &self.cur().kind {
            As2TokenKind::Minus => {
                self.bump();
                let expr = self.parse_unary()?;
                // Fold simple negative number literal cleanly
                if let Expr::Number(NumberLit::Int(i)) = expr {
                    if let Some(neg) = i.checked_neg() {
                        return Ok(Expr::Number(NumberLit::Int(neg)));
                    }
                }
                if let Expr::Number(NumberLit::Double(bits)) = expr {
                    return Ok(Expr::Number(NumberLit::Double(
                        (-f64::from_bits(bits)).to_bits(),
                    )));
                }
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(expr),
                })
            }
            As2TokenKind::Plus => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::Pos,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::Bang => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::Ident(s) if s.as_str() == "not" => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::Tilde => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::BitNot,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::PlusPlus => {
                self.bump();
                Ok(Expr::Update {
                    op: UpdateOp::Inc,
                    prefix: true,
                    target: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::MinusMinus => {
                self.bump();
                Ok(Expr::Update {
                    op: UpdateOp::Dec,
                    prefix: true,
                    target: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::Ident(s) if s.as_str() == "typeof" => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::TypeOf,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::Ident(s) if s.as_str() == "delete" => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::Delete,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::Ident(s) if s.as_str() == "void" => {
                self.bump();
                Ok(Expr::Unary {
                    op: UnaryOp::Void,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            As2TokenKind::Ident(s) if s.as_str() == "new" => {
                self.bump();
                let callee = self.parse_new_callee()?;
                let args = if matches!(self.cur().kind, As2TokenKind::LParen) {
                    self.parse_call_args()?
                } else {
                    Vec::new()
                };
                let mut expr = Expr::New {
                    callee: Box::new(callee),
                    args,
                };
                expr = self.parse_postfix_chain(expr)?;
                Ok(expr)
            }
            _ => {
                let primary = self.parse_primary()?;
                self.parse_postfix_chain(primary)
            }
        }
    }

    fn parse_new_callee(&mut self) -> Result<Expr, As2DialectError> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&As2TokenKind::Dot) {
                let property = self.parse_ident()?;
                expr = Expr::Member {
                    object: Box::new(expr),
                    property,
                };
            } else if self.eat(&As2TokenKind::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&As2TokenKind::RBracket, "]")?;
                expr = Expr::Index {
                    object: Box::new(expr),
                    index: Box::new(index),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_postfix_chain(&mut self, mut expr: Expr) -> Result<Expr, As2DialectError> {
        loop {
            if self.eat(&As2TokenKind::Dot) {
                let property = self.parse_ident()?;
                expr = Expr::Member {
                    object: Box::new(expr),
                    property,
                };
            } else if self.eat(&As2TokenKind::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&As2TokenKind::RBracket, "]")?;
                expr = Expr::Index {
                    object: Box::new(expr),
                    index: Box::new(index),
                };
            } else if matches!(self.cur().kind, As2TokenKind::LParen) {
                let args = self.parse_call_args()?;
                expr = Expr::Call {
                    callee: Box::new(expr),
                    args,
                };
            } else if !self.cur().had_newline_before && self.eat(&As2TokenKind::PlusPlus) {
                expr = Expr::Update {
                    op: UpdateOp::Inc,
                    prefix: false,
                    target: Box::new(expr),
                };
            } else if !self.cur().had_newline_before && self.eat(&As2TokenKind::MinusMinus) {
                expr = Expr::Update {
                    op: UpdateOp::Dec,
                    prefix: false,
                    target: Box::new(expr),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, As2DialectError> {
        self.expect(&As2TokenKind::LParen, "(")?;
        let mut args = Vec::new();
        while !matches!(self.cur().kind, As2TokenKind::RParen | As2TokenKind::Eof) {
            args.push(self.parse_assignment()?);
            if !self.eat(&As2TokenKind::Comma) {
                break;
            }
        }
        self.expect(&As2TokenKind::RParen, ")")?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, As2DialectError> {
        let tok = self.cur().clone();
        match tok.kind {
            As2TokenKind::IntLit(i) => {
                self.bump();
                if let Ok(i32_v) = i32::try_from(i) {
                    Ok(Expr::Number(NumberLit::Int(i32_v)))
                } else {
                    Ok(Expr::Number(NumberLit::Double((i as f64).to_bits())))
                }
            }
            As2TokenKind::FloatLit(bits) => {
                self.bump();
                Ok(Expr::Number(NumberLit::Double(bits)))
            }
            As2TokenKind::StringLit(s) => {
                self.bump();
                Ok(Expr::String(s))
            }
            As2TokenKind::BacktickIdent(s) => {
                self.bump();
                Ok(Expr::Ident(Ident::new(s, tok.span)))
            }
            As2TokenKind::AtReg => {
                let r = self.parse_at_reg()?;
                Ok(Expr::Register(r))
            }
            As2TokenKind::Ident(ref s) => match s.as_str() {
                "null" => {
                    self.bump();
                    Ok(Expr::Null)
                }
                "undefined" => {
                    self.bump();
                    Ok(Expr::Undefined)
                }
                "true" => {
                    self.bump();
                    Ok(Expr::Bool(true))
                }
                "false" => {
                    self.bump();
                    Ok(Expr::Bool(false))
                }
                "NaN" => {
                    self.bump();
                    Ok(Expr::Number(NumberLit::Double(f64::NAN.to_bits())))
                }
                "Infinity" => {
                    self.bump();
                    Ok(Expr::Number(NumberLit::Double(f64::INFINITY.to_bits())))
                }
                "this" => {
                    self.bump();
                    Ok(Expr::This)
                }
                "super" => {
                    self.bump();
                    Ok(Expr::Super)
                }
                "function" => {
                    let span = self.cur().span;
                    self.bump();
                    let decl = self.parse_fn_tail(false, span)?;
                    Ok(Expr::Function(Box::new(decl)))
                }
                "raw_actions" => {
                    let block = self.parse_raw_actions_block()?;
                    Ok(Expr::RawActions(block))
                }
                _ => {
                    let s_owned = s.clone();
                    self.bump();
                    Ok(Expr::Ident(Ident::new(s_owned, tok.span)))
                }
            },
            As2TokenKind::LParen => {
                self.bump();
                let inner = self.parse_expr()?;
                self.expect(&As2TokenKind::RParen, ")")?;
                Ok(inner)
            }
            As2TokenKind::LBracket => {
                self.bump();
                let mut elems = Vec::new();
                while !matches!(self.cur().kind, As2TokenKind::RBracket | As2TokenKind::Eof) {
                    elems.push(self.parse_assignment()?);
                    if !self.eat(&As2TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&As2TokenKind::RBracket, "]")?;
                Ok(Expr::Array(elems))
            }
            As2TokenKind::LBrace => {
                self.bump();
                let mut entries = Vec::new();
                while !matches!(self.cur().kind, As2TokenKind::RBrace | As2TokenKind::Eof) {
                    let key = match &self.cur().kind {
                        As2TokenKind::StringLit(s) => {
                            let s = s.clone();
                            self.bump();
                            ObjectKey::String(s)
                        }
                        As2TokenKind::IntLit(i) => {
                            let i = *i;
                            self.bump();
                            if let Ok(v) = i32::try_from(i) {
                                ObjectKey::Number(NumberLit::Int(v))
                            } else {
                                ObjectKey::Number(NumberLit::Double((i as f64).to_bits()))
                            }
                        }
                        As2TokenKind::FloatLit(b) => {
                            let b = *b;
                            self.bump();
                            ObjectKey::Number(NumberLit::Double(b))
                        }
                        _ => ObjectKey::Ident(self.parse_ident()?),
                    };
                    self.expect(&As2TokenKind::Colon, ":")?;
                    let val = self.parse_assignment()?;
                    entries.push((key, val));
                    if !self.eat(&As2TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&As2TokenKind::RBrace, "}")?;
                Ok(Expr::Object(entries))
            }
            _ => Err(self.err("expression", "expected expression")),
        }
    }
}
