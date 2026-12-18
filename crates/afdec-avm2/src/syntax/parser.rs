//! Hand-written zero-dependency Recursive-Descent & Pratt Expression Parser for `Afdec-AS3`.
//!
//! Supports full ActionScript 3 core syntax plus all `Afdec-AS3` bijective extensions:
//! - `@ns#<id>` declaration anchors, `ns#<id>::`, `mn#<id>::`, `rtqname(nsExpr)::`
//! - Lossless backtick-escaped identifiers
//! - Nested `Vector.<Vector.<T>>` with right-angle `>>` / `>>>` / `>=` token splitting
//! - Contextual `get` / `set` / `each` / `xml` / `namespace` / `static` / `final` / `override` / `dynamic`
//! - Metadata `[Embed(...)]`, `static { ... }` blocks, and `raw_bytecode(...) { ... }` inline assembly.

use crate::ast::{
    AssignOp, BinaryOp, CatchClause, ClassDecl, ClassMember, ClosureExpr, CompilationUnit,
    ConstLiteral, Expr, FieldDecl, ForInBinding, Ident, ImportDecl, InterfaceDecl, IntrinsicKind,
    MetadataArg, MetadataTag, MethodDecl, MethodKind, NamespaceDecl, ObjectKey, PackageDecl,
    ParamDecl, PropName, PropQualifier, RawAsmItem, RawBytecodeBlock, RawInstr, RawLocalRef,
    RawOperand, RawPoolRef, RawTryDirective, RawVarBinding, Stmt, SwitchCase, TopLevelDecl,
    TypeRef, UnaryOp, VarDeclarator, Visibility,
};
use crate::error::DialectError;
use crate::pool::AbcString;
use crate::syntax::lexer::{tokenize, Token, TokenKind};
use afdec_core::SourceSpan;

/// Parses a complete `Afdec-AS3` compilation unit (`package { ... }` + optional file-private items).
pub fn parse_compilation_unit(source: &str) -> Result<CompilationUnit, DialectError> {
    let tokens = tokenize(source)?;
    let mut p = Parser::new(tokens);
    p.parse_compilation_unit()
}

/// Parses a single `class` declaration (with optional metadata and modifiers).
pub fn parse_class_decl(source: &str) -> Result<ClassDecl, DialectError> {
    let tokens = tokenize(source)?;
    let mut p = Parser::new(tokens);
    let metadata = p.parse_metadata_list()?;
    let mods = p.parse_modifiers()?;
    let cls = p.parse_class_decl_after_mods(metadata, mods)?;
    p.expect_eof()?;
    Ok(cls)
}

/// Parses a single standalone `Afdec-AS3` method declaration (e.g. `public function foo(x:int):int { ... }`).
pub fn parse_method_decl(source: &str) -> Result<MethodDecl, DialectError> {
    let tokens = tokenize(source)?;
    let mut p = Parser::new(tokens);
    let metadata = p.parse_metadata_list()?;
    let mods = p.parse_modifiers()?;
    let decl = p.parse_method_decl_after_mods(metadata, mods, None)?;
    p.expect_eof()?;
    Ok(decl)
}

/// Parses a sequence of `Afdec-AS3` statements.
pub fn parse_stmts(source: &str) -> Result<Vec<Stmt>, DialectError> {
    let tokens = tokenize(source)?;
    let mut p = Parser::new(tokens);
    let mut stmts = Vec::new();
    while !p.is_eof() {
        stmts.push(p.parse_stmt()?);
    }
    Ok(stmts)
}

/// Parses a single `Afdec-AS3` expression.
pub fn parse_expr(source: &str) -> Result<Expr, DialectError> {
    let tokens = tokenize(source)?;
    let mut p = Parser::new(tokens);
    let expr = p.parse_expr_with_comma()?;
    p.expect_eof()?;
    Ok(expr)
}

// ============================================================================
// Parser Core & Token Helpers
// ============================================================================

#[derive(Debug, Default)]
struct Modifiers {
    visibility: Visibility,
    ns_anchor: Option<u32>,
    is_static: bool,
    is_final: bool,
    is_dynamic: bool,
    is_override: bool,
    is_native: bool,
    start_span: Option<SourceSpan>,
}

enum StmtMachineOut {
    Single(Box<Stmt>),
    Block(Vec<Stmt>),
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    extra_imports: Vec<ImportDecl>,
}

const MAX_RECURSION_DEPTH: usize = 256;

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
            extra_imports: Vec::new(),
        }
    }

    #[inline]
    fn cur(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    #[inline]
    fn peek(&self, offset: usize) -> &Token {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.cur().kind == TokenKind::Eof
    }

    #[inline]
    fn check(&self, kind: &TokenKind) -> bool {
        &self.cur().kind == kind
    }

    #[inline]
    fn check_ident_str(&self, expected: &str) -> bool {
        matches!(&self.cur().kind, TokenKind::Ident(s) if s.as_str() == expected)
    }

    #[inline]
    fn peek_ident_str(&self, offset: usize, expected: &str) -> bool {
        matches!(&self.peek(offset).kind, TokenKind::Ident(s) if s.as_str() == expected)
    }

    fn advance(&mut self) -> Token {
        let tok = self.cur().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, expected_desc: &str) -> Result<Token, DialectError> {
        if self.check(kind) {
            Ok(self.advance())
        } else {
            Err(self.err_here(expected_desc))
        }
    }

    fn expect_eof(&self) -> Result<(), DialectError> {
        if self.is_eof() {
            Ok(())
        } else {
            Err(self.err_here("end of input"))
        }
    }

    fn err_here(&self, expected: &str) -> DialectError {
        let tok = self.cur();
        let found = format!("{:?}", tok.kind);
        DialectError::Syntax {
            line: tok.span.start_line,
            column: tok.span.start_column,
            span: tok.span,
            expected: expected.to_owned(),
            found: found.clone(),
            message: format!("expected {expected}, found {found}"),
        }
    }

    fn enter_depth(&mut self) -> Result<(), DialectError> {
        self.depth += 1;
        if self.depth > MAX_RECURSION_DEPTH {
            return Err(self.err_here("shallower expression/statement nesting"));
        }
        Ok(())
    }

    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn eat_semi_opt(&mut self) {
        self.eat(&TokenKind::Semi);
    }

    /// Consumes a closing `>` in generic type arguments (`Vector.<Vector.<int>>`),
    /// splitting `>>`, `>>>`, `>=`, `>>=`, `>>>=` cleanly in-place!
    fn eat_type_gt(&mut self) -> Result<(), DialectError> {
        let idx = self.pos.min(self.tokens.len() - 1);
        match self.tokens[idx].kind {
            TokenKind::Gt => {
                self.advance();
                Ok(())
            }
            TokenKind::Shr => {
                self.tokens[idx].kind = TokenKind::Gt;
                self.tokens[idx].span.start_column += 1;
                Ok(())
            }
            TokenKind::UShr => {
                self.tokens[idx].kind = TokenKind::Shr;
                self.tokens[idx].span.start_column += 1;
                Ok(())
            }
            TokenKind::Ge => {
                self.tokens[idx].kind = TokenKind::Eq;
                self.tokens[idx].span.start_column += 1;
                Ok(())
            }
            TokenKind::ShrEq => {
                self.tokens[idx].kind = TokenKind::Ge;
                self.tokens[idx].span.start_column += 1;
                Ok(())
            }
            TokenKind::UShrEq => {
                self.tokens[idx].kind = TokenKind::ShrEq;
                self.tokens[idx].span.start_column += 1;
                Ok(())
            }
            _ => Err(self.err_here("`>` closing generic type arguments")),
        }
    }

    fn parse_ident(&mut self) -> Result<Ident, DialectError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => {
                self.advance();
                Ok(Ident::new(s, tok.span))
            }
            _ => Err(self.err_here("identifier")),
        }
    }

    /// Parses an identifier or keyword allowed in member-property position (`obj.default`, `obj.delete`).
    fn parse_ident_or_keyword(&mut self) -> Result<Ident, DialectError> {
        let tok = self.cur().clone();
        if let Some(s) = token_as_name(&tok.kind) {
            self.advance();
            Ok(Ident::new(s, tok.span))
        } else {
            Err(self.err_here("property name"))
        }
    }

    // ------------------------------------------------------------------------
    // Compilation Unit, Package, Imports, Metadata, Classes & Interfaces
    // ------------------------------------------------------------------------

    fn parse_compilation_unit(&mut self) -> Result<CompilationUnit, DialectError> {
        if self.check(&TokenKind::KwPackage) {
            let mut package = self.parse_package_decl()?;
            let mut out_of_package_imports = Vec::new();
            let mut out_of_package_use_namespaces = Vec::new();
            let mut out_of_package_items = Vec::new();
            while !self.is_eof() {
                if self.eat(&TokenKind::Semi) {
                    continue;
                }
                if self.check(&TokenKind::KwImport) {
                    out_of_package_imports.push(self.parse_import_decl()?);
                    continue;
                }
                if self.check(&TokenKind::KwUse) {
                    out_of_package_use_namespaces.extend(self.parse_use_namespace()?);
                    continue;
                }
                out_of_package_items.push(self.parse_top_level_decl()?);
            }
            if !self.extra_imports.is_empty() {
                package.imports.extend(std::mem::take(&mut self.extra_imports));
            }
            Ok(CompilationUnit {
                package,
                out_of_package_imports,
                out_of_package_use_namespaces,
                out_of_package_items,
            })
        } else {
            // Bare declarations without `package { ... }` wrapper
            let span = self.cur().span;
            let mut imports = Vec::new();
            let mut use_namespaces = Vec::new();
            let mut items = Vec::new();
            while !self.is_eof() {
                if self.eat(&TokenKind::Semi) {
                    continue;
                }
                if self.check(&TokenKind::KwImport) {
                    imports.push(self.parse_import_decl()?);
                } else if self.check(&TokenKind::KwUse) {
                    use_namespaces.extend(self.parse_use_namespace()?);
                } else {
                    items.push(self.parse_top_level_decl()?);
                }
            }
            if !self.extra_imports.is_empty() {
                imports.extend(std::mem::take(&mut self.extra_imports));
            }
            Ok(CompilationUnit {
                package: PackageDecl {
                    name: None,
                    imports,
                    use_namespaces,
                    items,
                    span,
                },
                out_of_package_imports: Vec::new(),
                out_of_package_use_namespaces: Vec::new(),
                out_of_package_items: Vec::new(),
            })
        }
    }

    fn parse_package_decl(&mut self) -> Result<PackageDecl, DialectError> {
        let start = self.expect(&TokenKind::KwPackage, "`package`")?.span;
        let name = if !self.check(&TokenKind::LBrace) {
            let mut segs = Vec::new();
            segs.push(self.parse_ident_or_keyword()?);
            while self.eat(&TokenKind::Dot) {
                segs.push(self.parse_ident_or_keyword()?);
            }
            if segs.len() == 1 {
                Some(segs.into_iter().next().unwrap().raw)
            } else {
                let joined = segs
                    .iter()
                    .map(Ident::as_str)
                    .collect::<Vec<_>>()
                    .join(".");
                Some(AbcString::from_utf8(&joined))
            }
        } else {
            None
        };
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut imports = Vec::new();
        let mut use_namespaces = Vec::new();
        let mut items = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_eof() {
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            if self.check(&TokenKind::KwImport) {
                imports.push(self.parse_import_decl()?);
            } else if self.check(&TokenKind::KwUse) {
                // `use namespace foo;`
                use_namespaces.extend(self.parse_use_namespace()?);
            } else {
                items.push(self.parse_top_level_decl()?);
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(PackageDecl {
            name,
            imports,
            use_namespaces,
            items,
            span: start,
        })
    }

    fn parse_import_decl(&mut self) -> Result<ImportDecl, DialectError> {
        let start = self.expect(&TokenKind::KwImport, "`import`")?.span;
        let mut path = vec![self.parse_ident_or_keyword()?];
        let mut wildcard = false;
        while self.eat(&TokenKind::Dot) {
            if self.eat(&TokenKind::Star) {
                wildcard = true;
                break;
            }
            path.push(self.parse_ident_or_keyword()?);
        }
        self.eat_semi_opt();
        Ok(ImportDecl {
            path,
            wildcard,
            span: start,
        })
    }

    fn parse_use_namespace(&mut self) -> Result<Vec<Ident>, DialectError> {
        self.expect(&TokenKind::KwUse, "`use`")?;
        let kw = self.parse_ident()?;
        if kw.as_str() != "namespace" {
            return Err(DialectError::Syntax {
                line: kw.span.start_line,
                column: kw.span.start_column,
                span: kw.span,
                expected: "`namespace`".to_owned(),
                found: kw.as_str().to_owned(),
                message: format!("expected `namespace` after `use`, found `{}`", kw.as_str()),
            });
        }
        let mut out = Vec::new();
        loop {
            let e = self.parse_expr_no_comma()?;
            if let Some(id) = extract_use_namespace_ident(&e) {
                out.push(id);
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.eat_semi_opt();
        Ok(out)
    }

    fn parse_metadata_list(&mut self) -> Result<Vec<MetadataTag>, DialectError> {
        let mut tags = Vec::new();
        while self.check(&TokenKind::LBracket) {
            let start = self.advance().span;
            let name = self.parse_ident_or_keyword()?;
            let mut items = Vec::new();
            if self.eat(&TokenKind::LParen) {
                while !self.check(&TokenKind::RParen) && !self.is_eof() {
                    if self.peek(1).kind == TokenKind::Eq {
                        let key = self.parse_ident_or_keyword()?;
                        self.expect(&TokenKind::Eq, "`=`")?;
                        let val = self.parse_metadata_value()?;
                        items.push(MetadataArg {
                            key: Some(key),
                            value: val,
                        });
                    } else {
                        let val = self.parse_metadata_value()?;
                        items.push(MetadataArg {
                            key: None,
                            value: val,
                        });
                    }
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "`)`")?;
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
            self.eat(&TokenKind::Semi);
            tags.push(MetadataTag {
                name,
                items,
                span: start,
            });
        }
        Ok(tags)
    }

    fn parse_metadata_value(&mut self) -> Result<AbcString, DialectError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::StringLit(s) | TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => {
                self.advance();
                Ok(s)
            }
            TokenKind::IntLit { value, .. } => {
                self.advance();
                Ok(AbcString::from_utf8(&value.to_string()))
            }
            TokenKind::FloatLit(bits) => {
                self.advance();
                Ok(AbcString::from_utf8(&f64::from_bits(bits).to_string()))
            }
            TokenKind::KwTrue => {
                self.advance();
                Ok(AbcString::from_utf8("true"))
            }
            TokenKind::KwFalse => {
                self.advance();
                Ok(AbcString::from_utf8("false"))
            }
            TokenKind::Minus => {
                self.advance();
                let inner = self.parse_metadata_value()?;
                Ok(AbcString::from_utf8(&format!("-{}", inner.as_str())))
            }
            _ => Err(self.err_here("metadata argument value")),
        }
    }

    fn parse_modifiers(&mut self) -> Result<Modifiers, DialectError> {
        let mut mods = Modifiers::default();
        loop {
            let span = self.cur().span;
            match &self.cur().kind {
                TokenKind::KwPublic => {
                    self.advance();
                    mods.visibility = Visibility::Public;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::KwPrivate => {
                    self.advance();
                    mods.visibility = Visibility::Private;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::KwProtected => {
                    self.advance();
                    mods.visibility = Visibility::Protected;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::KwInternal => {
                    self.advance();
                    mods.visibility = Visibility::Internal;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::AtNsAnchor(id) => {
                    let id = *id;
                    self.advance();
                    mods.ns_anchor = Some(id);
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::KwNative => {
                    self.advance();
                    mods.is_native = true;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::Ident(s) if s.as_str() == "static" => {
                    // Do not consume `static` if followed immediately by `{` (`static { ... }` block)
                    if self.peek(1).kind == TokenKind::LBrace {
                        break;
                    }
                    self.advance();
                    mods.is_static = true;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::Ident(s) if s.as_str() == "final" => {
                    self.advance();
                    mods.is_final = true;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::Ident(s) if s.as_str() == "dynamic" => {
                    self.advance();
                    mods.is_dynamic = true;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::Ident(s) if s.as_str() == "override" => {
                    self.advance();
                    mods.is_override = true;
                    mods.start_span.get_or_insert(span);
                }
                TokenKind::Ident(_) | TokenKind::BacktickIdent(_)
                    if self.is_custom_ns_modifier_ahead() =>
                {
                    let id = self.parse_ident()?;
                    mods.visibility = Visibility::Custom(id);
                    mods.start_span.get_or_insert(span);
                }
                _ => break,
            }
        }
        Ok(mods)
    }

    fn is_custom_ns_modifier_ahead(&self) -> bool {
        // `custom_ns` is a visibility modifier when followed by `var`, `const`, `function`,
        // `class`, `interface`, `static`, `final`, `override`, `dynamic`, `native`, or `@ns#N`.
        match &self.peek(1).kind {
            TokenKind::KwVar
            | TokenKind::KwConst
            | TokenKind::KwFunction
            | TokenKind::KwClass
            | TokenKind::KwInterface
            | TokenKind::KwNative
            | TokenKind::AtNsAnchor(_) => true,
            TokenKind::Ident(s) => {
                matches!(
                    s.as_str(),
                    "static" | "final" | "override" | "dynamic" | "namespace"
                )
            }
            _ => false,
        }
    }

    fn parse_top_level_decl(&mut self) -> Result<TopLevelDecl, DialectError> {
        let metadata = self.parse_metadata_list()?;
        let mods = self.parse_modifiers()?;
        match &self.cur().kind {
            TokenKind::KwClass => Ok(TopLevelDecl::Class(
                self.parse_class_decl_after_mods(metadata, mods)?,
            )),
            TokenKind::KwInterface => Ok(TopLevelDecl::Interface(
                self.parse_interface_decl_after_mods(metadata, mods)?,
            )),
            TokenKind::KwFunction => Ok(TopLevelDecl::Function(
                self.parse_method_decl_after_mods(metadata, mods, None)?,
            )),
            TokenKind::KwVar | TokenKind::KwConst => Ok(TopLevelDecl::Var(
                self.parse_field_decl_after_mods(metadata, mods)?,
            )),
            TokenKind::Ident(s) if s.as_str() == "namespace" => Ok(TopLevelDecl::Namespace(
                self.parse_namespace_decl_after_mods(metadata, mods)?,
            )),
            _ if metadata.is_empty() && mods.start_span.is_none() => {
                let st = self.parse_stmt()?;
                Ok(TopLevelDecl::ScriptInit(vec![st]))
            }
            _ => Err(self.err_here("`class`, `interface`, `function`, `var`, `const`, or `namespace`")),
        }
    }

    fn parse_class_decl_after_mods(
        &mut self,
        metadata: Vec<MetadataTag>,
        mods: Modifiers,
    ) -> Result<ClassDecl, DialectError> {
        let kw_span = self.expect(&TokenKind::KwClass, "`class`")?.span;
        let span = mods.start_span.unwrap_or(kw_span);
        let name = self.parse_ident()?;
        let super_name = if self.eat(&TokenKind::KwExtends) {
            Some(self.parse_type_ref()?)
        } else {
            None
        };
        let mut interfaces = Vec::new();
        if self.eat(&TokenKind::KwImplements) {
            interfaces.push(self.parse_type_ref()?);
            while self.eat(&TokenKind::Comma) {
                interfaces.push(self.parse_type_ref()?);
            }
        }
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut members = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_eof() {
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            if self.check(&TokenKind::KwImport) {
                let imp = self.parse_import_decl()?;
                self.extra_imports.push(imp);
                continue;
            }
            if self.check(&TokenKind::KwUse) {
                for ns_id in self.parse_use_namespace()? {
                    members.push(ClassMember::UseNamespace(ns_id));
                }
                continue;
            }
            // `static { ... }` static initializer block
            if self.check_ident_str("static") && self.peek(1).kind == TokenKind::LBrace {
                self.advance();
                let body = self.parse_block_stmts()?;
                members.push(ClassMember::StaticInit(body));
                continue;
            }
            // Bare `{ ... }` static initializer block (valid standard AS3!)
            if self.check(&TokenKind::LBrace) {
                let body = self.parse_block_stmts()?;
                members.push(ClassMember::StaticInit(body));
                continue;
            }
            let m_meta = self.parse_metadata_list()?;
            let m_mods = self.parse_modifiers()?;
            match &self.cur().kind {
                TokenKind::KwFunction => {
                    let md = self.parse_method_decl_after_mods(m_meta, m_mods, Some(&name.raw))?;
                    members.push(ClassMember::Method(md));
                }
                TokenKind::KwVar | TokenKind::KwConst => {
                    let fields = self.parse_field_decls_after_mods(m_meta, m_mods)?;
                    for f in fields {
                        members.push(ClassMember::Field(f));
                    }
                }
                TokenKind::Ident(s) if s.as_str() == "namespace" => {
                    let nd = self.parse_namespace_decl_after_mods(m_meta, m_mods)?;
                    members.push(ClassMember::Namespace(nd));
                }
                _ => {
                    return Err(self.err_here("class member (`var`, `const`, `function`, `namespace`, or `static { ... }`)"));
                }
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(ClassDecl {
            metadata,
            visibility: mods.visibility,
            ns_anchor: mods.ns_anchor,
            is_final: mods.is_final,
            is_dynamic: mods.is_dynamic,
            name,
            super_name,
            interfaces,
            members,
            span,
        })
    }

    fn parse_interface_decl_after_mods(
        &mut self,
        metadata: Vec<MetadataTag>,
        mods: Modifiers,
    ) -> Result<InterfaceDecl, DialectError> {
        let kw_span = self.expect(&TokenKind::KwInterface, "`interface`")?.span;
        let span = mods.start_span.unwrap_or(kw_span);
        let name = self.parse_ident()?;
        let mut extends = Vec::new();
        if self.eat(&TokenKind::KwExtends) {
            extends.push(self.parse_type_ref()?);
            while self.eat(&TokenKind::Comma) {
                extends.push(self.parse_type_ref()?);
            }
        }
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut members = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_eof() {
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            let m_meta = self.parse_metadata_list()?;
            let m_mods = self.parse_modifiers()?;
            let md = self.parse_method_decl_after_mods(m_meta, m_mods, None)?;
            members.push(ClassMember::Method(md));
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(InterfaceDecl {
            metadata,
            visibility: mods.visibility,
            ns_anchor: mods.ns_anchor,
            name,
            extends,
            members,
            span,
        })
    }

    fn parse_field_decl_after_mods(
        &mut self,
        metadata: Vec<MetadataTag>,
        mods: Modifiers,
    ) -> Result<FieldDecl, DialectError> {
        let mut list = self.parse_field_decls_after_mods(metadata, mods)?;
        Ok(list.remove(0))
    }

    fn parse_field_decls_after_mods(
        &mut self,
        metadata: Vec<MetadataTag>,
        mods: Modifiers,
    ) -> Result<Vec<FieldDecl>, DialectError> {
        let is_const = if self.eat(&TokenKind::KwConst) {
            true
        } else {
            self.expect(&TokenKind::KwVar, "`var` or `const`")?;
            false
        };
        let span = mods.start_span.unwrap_or_else(|| self.cur().span);
        let mut out = Vec::new();
        loop {
            let name = self.parse_ident()?;
            let ty = if self.eat(&TokenKind::Colon) {
                self.parse_type_ref()?
            } else {
                TypeRef::Any
            };
            let init = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr_no_comma()?)
            } else {
                None
            };
            out.push(FieldDecl {
                metadata: if out.is_empty() {
                    metadata.clone()
                } else {
                    Vec::new()
                },
                visibility: mods.visibility.clone(),
                ns_anchor: mods.ns_anchor,
                is_static: mods.is_static,
                is_const,
                name,
                ty,
                init,
                span,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.eat_semi_opt();
        Ok(out)
    }

    fn parse_namespace_decl_after_mods(
        &mut self,
        metadata: Vec<MetadataTag>,
        mods: Modifiers,
    ) -> Result<NamespaceDecl, DialectError> {
        let kw = self.parse_ident()?; // `namespace`
        let span = mods.start_span.unwrap_or(kw.span);
        let name = self.parse_ident()?;
        let uri = if self.eat(&TokenKind::Eq) {
            let tok = self.advance();
            match tok.kind {
                TokenKind::StringLit(s) => Some(s),
                _ => return Err(self.err_here("namespace URI string literal")),
            }
        } else {
            None
        };
        self.eat_semi_opt();
        Ok(NamespaceDecl {
            metadata,
            visibility: mods.visibility,
            ns_anchor: mods.ns_anchor,
            is_static: mods.is_static,
            name,
            uri,
            span,
        })
    }

    fn parse_method_decl_after_mods(
        &mut self,
        metadata: Vec<MetadataTag>,
        mods: Modifiers,
        enclosing_class_name: Option<&AbcString>,
    ) -> Result<MethodDecl, DialectError> {
        let kw_span = self.expect(&TokenKind::KwFunction, "`function`")?.span;
        let span = mods.start_span.unwrap_or(kw_span);

        // Contextual `get` / `set`: modifier ONLY when NOT immediately followed by `(`!
        let mut kind = if self.check_ident_str("get") && self.peek(1).kind != TokenKind::LParen {
            self.advance();
            MethodKind::Getter
        } else if self.check_ident_str("set") && self.peek(1).kind != TokenKind::LParen {
            self.advance();
            MethodKind::Setter
        } else {
            MethodKind::Normal
        };

        let name = self.parse_ident()?;
        if kind == MethodKind::Normal
            && !mods.is_static
            && enclosing_class_name.is_some_and(|cn| cn == &name.raw)
        {
            kind = MethodKind::Constructor;
        }

        let (params, rest_param) = self.parse_param_list()?;
        let return_type = if self.eat(&TokenKind::Colon) {
            self.parse_type_ref()?
        } else if kind == MethodKind::Constructor {
            TypeRef::Void
        } else {
            TypeRef::Any
        };

        let body = if self.check(&TokenKind::LBrace) {
            Some(self.parse_block_stmts()?)
        } else {
            self.eat_semi_opt();
            None
        };

        Ok(MethodDecl {
            metadata,
            visibility: mods.visibility,
            ns_anchor: mods.ns_anchor,
            is_static: mods.is_static,
            is_final: mods.is_final,
            is_override: mods.is_override,
            is_native: mods.is_native,
            kind,
            name,
            params,
            rest_param,
            return_type,
            body,
            span,
        })
    }

    fn parse_param_list(&mut self) -> Result<(Vec<ParamDecl>, Option<Ident>), DialectError> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut params = Vec::new();
        let mut rest_param = None;
        while !self.check(&TokenKind::RParen) && !self.is_eof() {
            if self.eat(&TokenKind::DotDotDot) {
                let rname = if self.check(&TokenKind::RParen) {
                    Ident::synthetic("rest")
                } else {
                    let id = self.parse_ident()?;
                    if self.eat(&TokenKind::Colon) {
                        let _ = self.parse_type_ref()?;
                    }
                    id
                };
                rest_param = Some(rname);
                break;
            }
            let p_span = self.cur().span;
            let name = self.parse_ident()?;
            let ty = if self.eat(&TokenKind::Colon) {
                self.parse_type_ref()?
            } else {
                TypeRef::Any
            };
            let default_val = if self.eat(&TokenKind::Eq) {
                Some(self.parse_const_literal()?)
            } else {
                None
            };
            params.push(ParamDecl {
                name,
                ty,
                default_val,
                span: p_span,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok((params, rest_param))
    }

    fn parse_const_literal(&mut self) -> Result<ConstLiteral, DialectError> {
        let neg = self.eat(&TokenKind::Minus);
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::IntLit { value, .. } => {
                self.advance();
                if neg {
                    if value == (i32::MAX as u64) + 1 {
                        Ok(ConstLiteral::Int(i32::MIN))
                    } else if value <= i32::MAX as u64 {
                        Ok(ConstLiteral::Int(-(value as i32)))
                    } else {
                        Ok(ConstLiteral::Double((-(value as f64)).to_bits()))
                    }
                } else if value <= i32::MAX as u64 {
                    Ok(ConstLiteral::Int(value as i32))
                } else if value <= u32::MAX as u64 {
                    Ok(ConstLiteral::Uint(value as u32))
                } else {
                    Ok(ConstLiteral::Double((value as f64).to_bits()))
                }
            }
            TokenKind::FloatLit(bits) => {
                self.advance();
                let d = f64::from_bits(bits);
                Ok(ConstLiteral::Double(if neg { (-d).to_bits() } else { bits }))
            }
            TokenKind::StringLit(s) if !neg => {
                self.advance();
                Ok(ConstLiteral::String(s))
            }
            TokenKind::KwTrue if !neg => {
                self.advance();
                Ok(ConstLiteral::Bool(true))
            }
            TokenKind::KwFalse if !neg => {
                self.advance();
                Ok(ConstLiteral::Bool(false))
            }
            TokenKind::KwNull if !neg => {
                self.advance();
                Ok(ConstLiteral::Null)
            }
            TokenKind::NsAnchor(id) if !neg => {
                self.advance();
                Ok(ConstLiteral::Namespace(id))
            }
            TokenKind::Ident(ref s) if s.as_str() == "undefined" && !neg => {
                self.advance();
                Ok(ConstLiteral::Undefined)
            }
            TokenKind::Ident(ref s) if s.as_str() == "NaN" => {
                self.advance();
                Ok(ConstLiteral::Double(f64::NAN.to_bits()))
            }
            TokenKind::Ident(ref s) if s.as_str() == "Infinity" => {
                self.advance();
                let v = if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                Ok(ConstLiteral::Double(v.to_bits()))
            }
            _ => {
                // General fallback: evaluate constant expression (e.g. `uint(5)`, `1 << 4`, `"a" + "b"`, `-Math.PI`)
                let start_span = self.cur().span;
                let e = self.parse_expr_no_comma()?;
                let folded = eval_const_expr(&e).ok_or_else(|| DialectError::Syntax {
                    line: start_span.start_line,
                    column: start_span.start_column,
                    span: start_span,
                    expected: "compile-time constant".to_owned(),
                    found: "non-constant expression".to_owned(),
                    message: "parameter default value must be a compile-time constant".to_owned(),
                })?;
                if neg {
                    match folded {
                        ConstLiteral::Int(v) => Ok(ConstLiteral::Int(v.wrapping_neg())),
                        ConstLiteral::Uint(v) => Ok(ConstLiteral::Int((v as i32).wrapping_neg())),
                        ConstLiteral::Double(b) => {
                            Ok(ConstLiteral::Double((-f64::from_bits(b)).to_bits()))
                        }
                        other => Ok(other),
                    }
                } else {
                    Ok(folded)
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Type References (with Vector.<Vector.<T>> `>>` / `>>>` splitting!)
    // ------------------------------------------------------------------------

    fn parse_type_ref(&mut self) -> Result<TypeRef, DialectError> {
        self.enter_depth()?;
        let res = self.parse_type_ref_inner();
        self.leave_depth();
        res
    }

    fn parse_type_ref_inner(&mut self) -> Result<TypeRef, DialectError> {
        if self.eat(&TokenKind::Star) {
            return Ok(TypeRef::Any);
        }
        if self.eat(&TokenKind::KwVoid) {
            return Ok(TypeRef::Void);
        }
        let mut ns_anchor = None;
        let mut mn_anchor = None;
        match self.cur().kind {
            TokenKind::NsAnchor(id) if self.peek(1).kind == TokenKind::ColonColon => {
                self.advance();
                self.advance();
                ns_anchor = Some(id);
            }
            TokenKind::MnAnchor(id) if self.peek(1).kind == TokenKind::ColonColon => {
                self.advance();
                self.advance();
                mn_anchor = Some(id);
            }
            _ => {}
        }

        let mut parts = vec![self.parse_ident()?];
        while self.check(&TokenKind::Dot) && self.peek(1).kind != TokenKind::Lt {
            self.advance();
            parts.push(self.parse_ident_or_keyword()?);
        }

        let mut ty = TypeRef::Named {
            parts,
            ns_anchor,
            mn_anchor,
        };

        while self.check(&TokenKind::Dot) && self.peek(1).kind == TokenKind::Lt {
            self.advance(); // `.`
            self.advance(); // `<`
            let mut params = vec![self.parse_type_ref()?];
            while self.eat(&TokenKind::Comma) {
                params.push(self.parse_type_ref()?);
            }
            self.eat_type_gt()?;
            ty = TypeRef::Parameterized {
                base: Box::new(ty),
                params,
            };
        }

        Ok(ty)
    }

    // ------------------------------------------------------------------------
    // Statements (Explicit heap frame machine for `{ ... }` and `if` so ANY
    // depth of nested `then_branch`, `else_branch`, or `{ ... }` blocks uses
    // O(1) call-stack frames!)
    // ------------------------------------------------------------------------

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, DialectError> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        self.run_stmt_machine_block()
    }

    fn parse_stmt(&mut self) -> Result<Stmt, DialectError> {
        self.run_stmt_machine_single()
    }

    fn run_stmt_machine_block(&mut self) -> Result<Vec<Stmt>, DialectError> {
        match self.run_stmt_machine(true)? {
            StmtMachineOut::Block(v) => Ok(v),
            StmtMachineOut::Single(s) => {
                if matches!(*s, Stmt::Empty) {
                    Ok(Vec::new())
                } else {
                    Ok(vec![*s])
                }
            }
        }
    }

    fn run_stmt_machine_single(&mut self) -> Result<Stmt, DialectError> {
        match self.run_stmt_machine(false)? {
            StmtMachineOut::Single(s) => Ok(*s),
            StmtMachineOut::Block(v) => Ok(Stmt::Block(v)),
        }
    }

    fn run_stmt_machine(&mut self, root_is_block: bool) -> Result<StmtMachineOut, DialectError> {
        const MAX_STMT_FRAMES: usize = 16_384;

        enum Frame {
            BlockForBranch { stmts: Vec<Stmt> },
            BlockForStmt { stmts: Vec<Stmt> },
            IfAfterThen { cond: Expr },
            IfAfterThenSingle { cond: Expr },
            IfAfterElse { cond: Expr, then_branch: Vec<Stmt> },
            IfAfterElseSingle { cond: Expr, then_branch: Vec<Stmt> },
        }

        enum Action {
            StepBlock,
            ParseSingle,
            DeliverStmt(Box<Stmt>),
            DeliverBranch(Vec<Stmt>),
            HandleElse { cond: Expr, then_branch: Vec<Stmt> },
        }

        let mut frames: Vec<Frame> = Vec::new();
        let mut action = if root_is_block {
            frames.push(Frame::BlockForBranch { stmts: Vec::new() });
            Action::StepBlock
        } else {
            Action::ParseSingle
        };

        loop {
            if frames.len() > MAX_STMT_FRAMES {
                return Err(self.err_here("nesting depth exceeded maximum limit"));
            }
            match action {
                Action::StepBlock => {
                    while self.eat(&TokenKind::Semi) {}
                    if self.check(&TokenKind::RBrace) || self.is_eof() {
                        self.expect(&TokenKind::RBrace, "`}`")?;
                        match frames.pop() {
                            Some(Frame::BlockForBranch { stmts }) => {
                                action = Action::DeliverBranch(stmts);
                            }
                            Some(Frame::BlockForStmt { stmts }) => {
                                action = Action::DeliverStmt(Box::new(Stmt::Block(stmts)));
                            }
                            _ => unreachable!("StepBlock must have a Block frame on top"),
                        }
                    } else {
                        action = Action::ParseSingle;
                    }
                }
                Action::ParseSingle => match &self.cur().kind {
                    TokenKind::Semi => {
                        self.advance();
                        action = Action::DeliverStmt(Box::new(Stmt::Empty));
                    }
                    TokenKind::LBrace => {
                        self.advance();
                        frames.push(Frame::BlockForStmt { stmts: Vec::new() });
                        action = Action::StepBlock;
                    }
                    TokenKind::KwIf => {
                        self.advance(); // `if`
                        self.expect(&TokenKind::LParen, "`(`")?;
                        let cond = self.parse_expr_with_comma()?;
                        self.expect(&TokenKind::RParen, "`)`")?;
                        if self.check(&TokenKind::LBrace) {
                            self.advance(); // `{`
                            frames.push(Frame::IfAfterThen { cond });
                            frames.push(Frame::BlockForBranch { stmts: Vec::new() });
                            action = Action::StepBlock;
                        } else {
                            frames.push(Frame::IfAfterThenSingle { cond });
                            action = Action::ParseSingle;
                        }
                    }
                    _ => {
                        self.enter_depth()?;
                        let res = self.parse_non_if_block_stmt();
                        self.leave_depth();
                        action = Action::DeliverStmt(Box::new(res?));
                    }
                },
                Action::DeliverStmt(st) => match frames.last_mut() {
                    None => return Ok(StmtMachineOut::Single(st)),
                    Some(Frame::BlockForBranch { stmts })
                    | Some(Frame::BlockForStmt { stmts }) => {
                        if !matches!(*st, Stmt::Empty) {
                            stmts.push(*st);
                        }
                        action = Action::StepBlock;
                    }
                    Some(Frame::IfAfterThenSingle { .. }) => {
                        let Some(Frame::IfAfterThenSingle { cond }) = frames.pop() else {
                            unreachable!();
                        };
                        let then_branch = if matches!(*st, Stmt::Empty) {
                            Vec::new()
                        } else {
                            vec![*st]
                        };
                        action = Action::HandleElse { cond, then_branch };
                    }
                    Some(Frame::IfAfterElseSingle { .. }) => {
                        let Some(Frame::IfAfterElseSingle { cond, then_branch }) = frames.pop()
                        else {
                            unreachable!();
                        };
                        let else_branch = if matches!(*st, Stmt::Empty) {
                            Some(Vec::new())
                        } else {
                            Some(vec![*st])
                        };
                        action = Action::DeliverStmt(Box::new(Stmt::If {
                            cond,
                            then_branch,
                            else_branch,
                        }));
                    }
                    Some(Frame::IfAfterThen { .. } | Frame::IfAfterElse { .. }) => {
                        unreachable!("DeliverStmt cannot target braced IfAfter* frame");
                    }
                },
                Action::DeliverBranch(stmts) => match frames.pop() {
                    None => return Ok(StmtMachineOut::Block(stmts)),
                    Some(Frame::IfAfterThen { cond }) => {
                        action = Action::HandleElse {
                            cond,
                            then_branch: stmts,
                        };
                    }
                    Some(Frame::IfAfterElse { cond, then_branch }) => {
                        action = Action::DeliverStmt(Box::new(Stmt::If {
                            cond,
                            then_branch,
                            else_branch: Some(stmts),
                        }));
                    }
                    _ => unreachable!("DeliverBranch must target root or braced IfAfter* frame"),
                },
                Action::HandleElse { cond, then_branch } => {
                    if self.eat(&TokenKind::KwElse) {
                        if self.check(&TokenKind::LBrace) {
                            self.advance(); // `{`
                            frames.push(Frame::IfAfterElse { cond, then_branch });
                            frames.push(Frame::BlockForBranch { stmts: Vec::new() });
                            action = Action::StepBlock;
                        } else {
                            frames.push(Frame::IfAfterElseSingle { cond, then_branch });
                            action = Action::ParseSingle;
                        }
                    } else {
                        action = Action::DeliverStmt(Box::new(Stmt::If {
                            cond,
                            then_branch,
                            else_branch: None,
                        }));
                    }
                }
            }
        }
    }

    #[inline(never)]
    fn parse_non_if_block_stmt(&mut self) -> Result<Stmt, DialectError> {
        match &self.cur().kind {
            TokenKind::KwVar | TokenKind::KwConst => self.parse_var_decl_stmt(true),
            TokenKind::KwWhile => self.parse_while_stmt(None),
            TokenKind::KwDo => self.parse_do_while_stmt(None),
            TokenKind::KwFor => self.parse_for_stmt(None),
            TokenKind::KwSwitch => self.parse_switch_stmt(None),
            TokenKind::KwTry => self.parse_try_stmt(),
            TokenKind::KwWith => self.parse_with_stmt(),
            TokenKind::KwReturn => self.parse_return_stmt(),
            TokenKind::KwThrow => {
                self.advance();
                let e = self.parse_expr_with_comma()?;
                self.eat_semi_opt();
                Ok(Stmt::Throw(e))
            }
            TokenKind::KwBreak => {
                self.advance();
                let lbl = if !self.cur().newline_before
                    && matches!(
                        self.cur().kind,
                        TokenKind::Ident(_) | TokenKind::BacktickIdent(_)
                    ) {
                    Some(self.parse_ident()?)
                } else {
                    None
                };
                self.eat_semi_opt();
                Ok(Stmt::Break(lbl))
            }
            TokenKind::KwContinue => {
                self.advance();
                let lbl = if !self.cur().newline_before
                    && matches!(
                        self.cur().kind,
                        TokenKind::Ident(_) | TokenKind::BacktickIdent(_)
                    ) {
                    Some(self.parse_ident()?)
                } else {
                    None
                };
                self.eat_semi_opt();
                Ok(Stmt::Continue(lbl))
            }
            TokenKind::KwDefault
                if self.peek_ident_str(1, "xml") && self.peek_ident_str(2, "namespace") =>
            {
                self.advance(); // default
                self.advance(); // xml
                self.advance(); // namespace
                self.expect(&TokenKind::Eq, "`=`")?;
                let e = self.parse_expr_with_comma()?;
                self.eat_semi_opt();
                Ok(Stmt::DefaultXmlNamespace(e))
            }
            TokenKind::KwImport => {
                let imp = self.parse_import_decl()?;
                self.extra_imports.push(imp);
                Ok(Stmt::Empty)
            }
            TokenKind::KwUse => {
                let ids = self.parse_use_namespace()?;
                if ids.len() == 1 {
                    Ok(Stmt::UseNamespace(ids.into_iter().next().unwrap()))
                } else if ids.is_empty() {
                    Ok(Stmt::Empty)
                } else {
                    Ok(Stmt::Block(
                        ids.into_iter().map(Stmt::UseNamespace).collect(),
                    ))
                }
            }
            TokenKind::KwRawBytecode => {
                let rb = self.parse_raw_bytecode()?;
                Ok(Stmt::RawBytecode(rb))
            }
            TokenKind::KwFunction
                if matches!(
                    self.peek(1).kind,
                    TokenKind::Ident(_) | TokenKind::BacktickIdent(_)
                ) =>
            {
                // Local nested named function declaration `function helper(...):T { ... }` -> `var helper:Function = function ...;`
                let start = self.advance().span;
                let name = self.parse_ident()?;
                let (params, rest_param) = self.parse_param_list()?;
                let return_type = if self.eat(&TokenKind::Colon) {
                    self.parse_type_ref()?
                } else {
                    TypeRef::Any
                };
                let body = self.parse_block_stmts()?;
                Ok(Stmt::VarDecl {
                    is_const: false,
                    decls: vec![VarDeclarator {
                        name: name.clone(),
                        ty: TypeRef::simple("Function"),
                        init: Some(Expr::Function(Box::new(ClosureExpr {
                            name: Some(name),
                            params,
                            rest_param,
                            return_type,
                            body,
                            span: start,
                        }))),
                        span: start,
                    }],
                })
            }
            // Labeled statement: `label: while (...)` / `label: for (...)` / `label: switch (...)` / `label: stmt`
            TokenKind::Ident(_) | TokenKind::BacktickIdent(_)
                if self.peek(1).kind == TokenKind::Colon =>
            {
                let label = self.parse_ident()?;
                self.advance(); // `:`
                match self.cur().kind {
                    TokenKind::KwWhile => self.parse_while_stmt(Some(label)),
                    TokenKind::KwDo => self.parse_do_while_stmt(Some(label)),
                    TokenKind::KwFor => self.parse_for_stmt(Some(label)),
                    TokenKind::KwSwitch => self.parse_switch_stmt(Some(label)),
                    _ => {
                        let inner = self.parse_stmt()?;
                        Ok(Stmt::Labeled {
                            label,
                            stmt: Box::new(inner),
                        })
                    }
                }
            }
            _ => {
                let e = self.parse_expr_with_comma()?;
                self.eat_semi_opt();
                Ok(Stmt::Expr(e))
            }
        }
    }

    #[inline(never)]
    fn parse_var_decl_stmt(&mut self, eat_semi: bool) -> Result<Stmt, DialectError> {
        let is_const = if self.eat(&TokenKind::KwConst) {
            true
        } else {
            self.expect(&TokenKind::KwVar, "`var` or `const`")?;
            false
        };
        let mut decls = Vec::new();
        loop {
            let span = self.cur().span;
            let name = self.parse_ident()?;
            let ty = if self.eat(&TokenKind::Colon) {
                self.parse_type_ref()?
            } else {
                TypeRef::Any
            };
            let init = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr_no_comma()?)
            } else {
                None
            };
            decls.push(VarDeclarator {
                name,
                ty,
                init,
                span,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        if eat_semi {
            self.eat_semi_opt();
        }
        Ok(Stmt::VarDecl { is_const, decls })
    }

    fn parse_stmt_or_block(&mut self) -> Result<Vec<Stmt>, DialectError> {
        if self.check(&TokenKind::LBrace) {
            self.parse_block_stmts()
        } else {
            let s = self.parse_stmt()?;
            if matches!(s, Stmt::Empty) {
                Ok(Vec::new())
            } else {
                Ok(vec![s])
            }
        }
    }

    fn parse_while_stmt(&mut self, label: Option<Ident>) -> Result<Stmt, DialectError> {
        self.expect(&TokenKind::KwWhile, "`while`")?;
        self.expect(&TokenKind::LParen, "`(`")?;
        let cond = self.parse_expr_with_comma()?;
        self.expect(&TokenKind::RParen, "`)`")?;
        let body = self.parse_stmt_or_block()?;
        Ok(Stmt::While { label, cond, body })
    }

    fn parse_do_while_stmt(&mut self, label: Option<Ident>) -> Result<Stmt, DialectError> {
        self.expect(&TokenKind::KwDo, "`do`")?;
        let body = self.parse_stmt_or_block()?;
        self.expect(&TokenKind::KwWhile, "`while`")?;
        self.expect(&TokenKind::LParen, "`(`")?;
        let cond = self.parse_expr_with_comma()?;
        self.expect(&TokenKind::RParen, "`)`")?;
        self.eat_semi_opt();
        Ok(Stmt::DoWhile { label, body, cond })
    }

    #[inline(never)]
    fn parse_for_stmt(&mut self, label: Option<Ident>) -> Result<Stmt, DialectError> {
        self.expect(&TokenKind::KwFor, "`for`")?;
        let is_each = if self.check_ident_str("each") && self.peek(1).kind == TokenKind::LParen {
            self.advance();
            true
        } else {
            false
        };
        self.expect(&TokenKind::LParen, "`(`")?;

        // Check `for [each] (var x:T in obj)` vs `for (var i:int = 0; ...)`
        if self.check(&TokenKind::KwVar) || self.check(&TokenKind::KwConst) {
            let saved_pos = self.pos;
            let is_const = self.eat(&TokenKind::KwConst);
            if !is_const {
                self.advance(); // `var`
            }
            let name = self.parse_ident()?;
            let ty = if self.eat(&TokenKind::Colon) {
                self.parse_type_ref()?
            } else {
                TypeRef::Any
            };
            if self.eat(&TokenKind::KwIn) {
                let object = self.parse_expr_with_comma()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                let body = self.parse_stmt_or_block()?;
                return Ok(Stmt::ForIn {
                    label,
                    is_each,
                    binding: ForInBinding::Var { name, ty },
                    object,
                    body,
                });
            }
            // Rewind for standard `for (var i:int = 0; cond; update)`
            self.pos = saved_pos;
            let init = self.parse_var_decl_stmt(false)?;
            return self.parse_c_for_rest(label, Some(Box::new(init)));
        }

        if self.check(&TokenKind::Semi) {
            return self.parse_c_for_rest(label, None);
        }

        // Parse expression without `in` first so `for (k in obj)` splits cleanly at `in`!
        let first_expr = self.parse_expr_bp(1, false, false)?;
        if self.eat(&TokenKind::KwIn) {
            let object = self.parse_expr_with_comma()?;
            self.expect(&TokenKind::RParen, "`)`")?;
            let body = self.parse_stmt_or_block()?;
            return Ok(Stmt::ForIn {
                label,
                is_each,
                binding: ForInBinding::Target(first_expr),
                object,
                body,
            });
        }
        // If there were additional comma-separated init expressions
        let init_expr = if self.check(&TokenKind::Comma) {
            let mut list = vec![first_expr];
            while self.eat(&TokenKind::Comma) {
                list.push(self.parse_expr_no_comma()?);
            }
            Expr::Comma(list)
        } else {
            first_expr
        };
        self.parse_c_for_rest(label, Some(Box::new(Stmt::Expr(init_expr))))
    }

    fn parse_c_for_rest(
        &mut self,
        label: Option<Ident>,
        init: Option<Box<Stmt>>,
    ) -> Result<Stmt, DialectError> {
        self.expect(&TokenKind::Semi, "`;`")?;
        let cond = if !self.check(&TokenKind::Semi) {
            Some(self.parse_expr_with_comma()?)
        } else {
            None
        };
        self.expect(&TokenKind::Semi, "`;`")?;
        let update = if !self.check(&TokenKind::RParen) {
            Some(self.parse_expr_with_comma()?)
        } else {
            None
        };
        self.expect(&TokenKind::RParen, "`)`")?;
        let body = self.parse_stmt_or_block()?;
        Ok(Stmt::For {
            label,
            init,
            cond,
            update,
            body,
        })
    }

    #[inline(never)]
    fn parse_switch_stmt(&mut self, label: Option<Ident>) -> Result<Stmt, DialectError> {
        self.expect(&TokenKind::KwSwitch, "`switch`")?;
        self.expect(&TokenKind::LParen, "`(`")?;
        let expr = self.parse_expr_with_comma()?;
        self.expect(&TokenKind::RParen, "`)`")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut cases = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_eof() {
            let mut labels = Vec::new();
            loop {
                if self.eat(&TokenKind::KwCase) {
                    let val = self.parse_expr_with_comma()?;
                    self.expect(&TokenKind::Colon, "`:`")?;
                    labels.push(Some(val));
                } else if self.eat(&TokenKind::KwDefault) {
                    self.expect(&TokenKind::Colon, "`:`")?;
                    labels.push(None);
                } else {
                    break;
                }
            }
            if labels.is_empty() {
                return Err(self.err_here("`case` or `default`"));
            }
            let mut stmts = Vec::new();
            while !self.check(&TokenKind::KwCase)
                && !self.check(&TokenKind::KwDefault)
                && !self.check(&TokenKind::RBrace)
                && !self.is_eof()
            {
                let s = self.parse_stmt()?;
                if !matches!(s, Stmt::Empty) {
                    stmts.push(s);
                }
            }
            cases.push(SwitchCase { labels, stmts });
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Stmt::Switch { label, expr, cases })
    }

    #[inline(never)]
    fn parse_try_stmt(&mut self) -> Result<Stmt, DialectError> {
        self.expect(&TokenKind::KwTry, "`try`")?;
        let try_body = self.parse_block_stmts()?;
        let mut catches = Vec::new();
        while self.check(&TokenKind::KwCatch) {
            let span = self.advance().span;
            self.expect(&TokenKind::LParen, "`(`")?;
            let name = self.parse_ident()?;
            let ty = if self.eat(&TokenKind::Colon) {
                self.parse_type_ref()?
            } else {
                TypeRef::Any
            };
            self.expect(&TokenKind::RParen, "`)`")?;
            let body = self.parse_block_stmts()?;
            catches.push(CatchClause {
                name,
                ty,
                body,
                span,
            });
        }
        let finally_body = if self.eat(&TokenKind::KwFinally) {
            Some(self.parse_block_stmts()?)
        } else {
            None
        };
        Ok(Stmt::Try {
            try_body,
            catches,
            finally_body,
        })
    }

    fn parse_with_stmt(&mut self) -> Result<Stmt, DialectError> {
        self.expect(&TokenKind::KwWith, "`with`")?;
        self.expect(&TokenKind::LParen, "`(`")?;
        let object = self.parse_expr_with_comma()?;
        self.expect(&TokenKind::RParen, "`)`")?;
        let body = self.parse_stmt_or_block()?;
        Ok(Stmt::With { object, body })
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, DialectError> {
        self.expect(&TokenKind::KwReturn, "`return`")?;
        if self.check(&TokenKind::Semi)
            || self.check(&TokenKind::RBrace)
            || self.is_eof()
            || self.cur().newline_before
        {
            self.eat_semi_opt();
            return Ok(Stmt::Return(None));
        }
        let val = self.parse_expr_with_comma()?;
        self.eat_semi_opt();
        Ok(Stmt::Return(Some(val)))
    }

    // ------------------------------------------------------------------------
    // `raw_bytecode(in: [...], out: [...], stack_delta: N) { ... }` Parser
    // ------------------------------------------------------------------------

    #[inline(never)]
    fn parse_raw_bytecode(&mut self) -> Result<RawBytecodeBlock, DialectError> {
        let span = self.expect(&TokenKind::KwRawBytecode, "`raw_bytecode`")?.span;
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut stack_delta: i32 = 0;

        if self.eat(&TokenKind::LParen) {
            while !self.check(&TokenKind::RParen) && !self.is_eof() {
                let key = self.parse_ident_or_keyword()?;
                self.expect(&TokenKind::Colon, "`:`")?;
                match key.as_str() {
                    "in" => inputs = self.parse_raw_var_list()?,
                    "out" => outputs = self.parse_raw_var_list()?,
                    "stack_delta" => stack_delta = self.parse_signed_i32()?,
                    other => {
                        return Err(self.err_here(&format!(
                            "`in`, `out`, or `stack_delta` (unexpected `{other}`)"
                        )));
                    }
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "`)`")?;
        }

        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut items = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_eof() {
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            // `.try L_from..L_to catch L_tgt type mn#N var mn#M`
            if self.check(&TokenKind::Dot) && self.peek(1).kind == TokenKind::KwTry {
                self.advance(); // `.`
                self.advance(); // `try`
                let from_label = self.parse_raw_label_name()?;
                self.expect(&TokenKind::DotDot, "`..`")?;
                let to_label = self.parse_raw_label_name()?;
                self.expect(&TokenKind::KwCatch, "`catch`")?;
                let target_label = self.parse_raw_label_name()?;
                let _ = self.parse_ident_or_keyword()?; // `type`
                let exc_type = self.parse_raw_pool_ref()?;
                let _ = self.parse_ident_or_keyword()?; // `var`
                let var_name = self.parse_raw_pool_ref()?;
                items.push(RawAsmItem::TryDirective(Box::new(RawTryDirective {
                    from_label,
                    to_label,
                    target_label,
                    exc_type,
                    var_name,
                })));
                continue;
            }
            // `@exit:` label
            if self.check(&TokenKind::At)
                && matches!(self.peek(1).kind, TokenKind::Ident(_))
                && self.peek(2).kind == TokenKind::Colon
            {
                self.advance(); // `@`
                let id = self.parse_ident()?;
                self.advance(); // `:`
                items.push(RawAsmItem::Label(format!("@{}", id.as_str())));
                continue;
            }
            // `L_1:` label
            if matches!(
                self.cur().kind,
                TokenKind::Ident(_) | TokenKind::BacktickIdent(_)
            ) && self.peek(1).kind == TokenKind::Colon
            {
                let id = self.parse_ident()?;
                self.advance(); // `:`
                items.push(RawAsmItem::Label(id.as_str().to_owned()));
                continue;
            }

            // Instruction mnemonic + operands on the same line
            let ins_span = self.cur().span;
            let mnem_id = self.parse_ident_or_keyword()?;
            let mnemonic = mnem_id.as_str().to_ascii_lowercase();
            let mut operands = Vec::new();
            while !self.is_eof()
                && !self.check(&TokenKind::RBrace)
                && !self.check(&TokenKind::Semi)
                && !self.cur().newline_before
            {
                operands.push(self.parse_raw_operand(&mnemonic, operands.len())?);
                if !self.eat(&TokenKind::Comma)
                    && (self.cur().newline_before
                        || self.check(&TokenKind::RBrace)
                        || self.check(&TokenKind::Semi))
                {
                    break;
                }
            }
            self.eat(&TokenKind::Semi);
            items.push(RawAsmItem::Instr(RawInstr {
                mnemonic,
                operands,
                span: ins_span,
            }));
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(RawBytecodeBlock {
            inputs,
            outputs,
            stack_delta,
            items,
            span,
        })
    }

    fn parse_raw_var_list(&mut self) -> Result<Vec<RawVarBinding>, DialectError> {
        self.expect(&TokenKind::LBracket, "`[`")?;
        let mut out = Vec::new();
        while !self.check(&TokenKind::RBracket) && !self.is_eof() {
            let name = self.parse_ident()?;
            let ty = if self.eat(&TokenKind::Colon) {
                self.parse_type_ref()?
            } else {
                TypeRef::Any
            };
            out.push(RawVarBinding { name, ty });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]`")?;
        Ok(out)
    }

    fn parse_signed_i32(&mut self) -> Result<i32, DialectError> {
        let neg = self.eat(&TokenKind::Minus);
        let tok = self.advance();
        match tok.kind {
            TokenKind::IntLit { value, .. } => {
                if neg {
                    if value == (i32::MAX as u64) + 1 {
                        Ok(i32::MIN)
                    } else {
                        Ok(-(value as i32))
                    }
                } else {
                    Ok(value as i32)
                }
            }
            _ => Err(self.err_here("integer literal")),
        }
    }

    fn parse_raw_label_name(&mut self) -> Result<String, DialectError> {
        if self.eat(&TokenKind::At) {
            let id = self.parse_ident_or_keyword()?;
            Ok(format!("@{}", id.as_str()))
        } else {
            let id = self.parse_ident_or_keyword()?;
            Ok(id.as_str().to_owned())
        }
    }

    fn parse_raw_pool_ref(&mut self) -> Result<RawPoolRef, DialectError> {
        match &self.cur().kind {
            TokenKind::MnAnchor(id) | TokenKind::NsAnchor(id) => {
                let id = *id;
                self.advance();
                Ok(RawPoolRef::PoolIndex(id))
            }
            TokenKind::Ident(s) if self.peek(1).kind == TokenKind::Hash => {
                let tag = s.as_str().to_owned();
                self.advance(); // tag
                self.advance(); // `#`
                let val_tok = self.advance();
                if tag == "bits" {
                    if let TokenKind::IntLit { value, .. } = val_tok.kind {
                        return Ok(RawPoolRef::DoubleBits(value));
                    }
                    return Err(self.err_here("64-bit hex double bit pattern after `bits#`"));
                }
                if let TokenKind::IntLit { value, .. } = val_tok.kind {
                    Ok(RawPoolRef::PoolIndex(value as u32))
                } else {
                    Err(self.err_here("pool index after `#`"))
                }
            }
            TokenKind::StringLit(s) => {
                let s = s.clone();
                self.advance();
                Ok(RawPoolRef::StringLit(s))
            }
            TokenKind::FloatLit(bits) => {
                let bits = *bits;
                self.advance();
                Ok(RawPoolRef::DoubleBits(bits))
            }
            TokenKind::Ident(s) if s.as_str() == "Infinity" => {
                self.advance();
                Ok(RawPoolRef::DoubleBits(f64::INFINITY.to_bits()))
            }
            TokenKind::Ident(s) if s.as_str() == "NaN" => {
                self.advance();
                Ok(RawPoolRef::DoubleBits(f64::NAN.to_bits()))
            }
            TokenKind::Minus => {
                self.advance();
                match self.advance().kind {
                    TokenKind::IntLit { value, .. } => {
                        let v = if value == (i32::MAX as u64) + 1 {
                            i32::MIN
                        } else {
                            -(value as i32)
                        };
                        Ok(RawPoolRef::IntLit(v))
                    }
                    TokenKind::FloatLit(bits) => {
                        Ok(RawPoolRef::DoubleBits((-f64::from_bits(bits)).to_bits()))
                    }
                    TokenKind::Ident(ref s) if s.as_str() == "Infinity" => {
                        Ok(RawPoolRef::DoubleBits(f64::NEG_INFINITY.to_bits()))
                    }
                    _ => Err(self.err_here("numeric literal after `-`")),
                }
            }
            TokenKind::IntLit { value, .. } => {
                let v = *value;
                self.advance();
                if v <= i32::MAX as u64 {
                    Ok(RawPoolRef::IntLit(v as i32))
                } else {
                    Ok(RawPoolRef::UintLit(v as u32))
                }
            }
            _ => {
                let id = self.parse_ident_or_keyword()?;
                Ok(RawPoolRef::SymbolicName(PropName::Ident {
                    ns: PropQualifier::None,
                    is_attr: false,
                    name: id,
                }))
            }
        }
    }

    fn parse_raw_operand(&mut self, mnemonic: &str, op_idx: usize) -> Result<RawOperand, DialectError> {
        // Branch target labels
        if matches!(
            mnemonic,
            "jump"
                | "ifnlt"
                | "ifnle"
                | "ifngt"
                | "ifnge"
                | "iftrue"
                | "iffalse"
                | "ifeq"
                | "ifne"
                | "iflt"
                | "ifle"
                | "ifgt"
                | "ifge"
                | "ifstricteq"
                | "ifstrictne"
        ) || (mnemonic == "lookupswitch" && op_idx == 0)
        {
            return Ok(RawOperand::Label(self.parse_raw_label_name()?));
        }

        // LookupSwitch case label list `[L0, L1, ...]`
        if mnemonic == "lookupswitch" && op_idx == 1 {
            self.expect(&TokenKind::LBracket, "`[`")?;
            let mut labels = Vec::new();
            while !self.check(&TokenKind::RBracket) && !self.is_eof() {
                labels.push(self.parse_raw_label_name()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
            return Ok(RawOperand::LabelList(labels));
        }

        // Local register operands
        if matches!(
            mnemonic,
            "getlocal"
                | "setlocal"
                | "kill"
                | "inclocal"
                | "declocal"
                | "inclocal_i"
                | "declocal_i"
                | "hasnext2"
        ) {
            if let TokenKind::IntLit { value, .. } = self.cur().kind {
                self.advance();
                return Ok(RawOperand::Local(RawLocalRef::Reg(value as u32)));
            }
            if self.eat(&TokenKind::KwThis) {
                return Ok(RawOperand::Local(RawLocalRef::Reg(0)));
            }
            let id = self.parse_ident()?;
            return Ok(RawOperand::Local(RawLocalRef::Name(id)));
        }

        // Immediate signed int operands
        if matches!(mnemonic, "pushbyte" | "pushshort") {
            return Ok(RawOperand::Int(self.parse_signed_i32()?));
        }

        // Immediate u32 operands (counts, slot ids, scope indices, debug regs)
        let is_u32_operand = matches!(
            mnemonic,
            "call"
                | "construct"
                | "constructsuper"
                | "applytype"
                | "newobject"
                | "newarray"
                | "getscopeobject"
                | "getouterscope"
                | "getslot"
                | "setslot"
                | "getglobalslot"
                | "setglobalslot"
                | "debugline"
                | "bkptline"
                | "callmethod"
        ) || (op_idx == 1
            && matches!(
                mnemonic,
                "callproperty"
                    | "callpropvoid"
                    | "callproplex"
                    | "constructprop"
                    | "callsuper"
                    | "callsupervoid"
                    | "callstatic"
                    | "callinterface"
            ))
            || (mnemonic == "debug" && op_idx != 1);

        if is_u32_operand {
            if let TokenKind::IntLit { value, .. } = self.cur().kind {
                self.advance();
                return Ok(RawOperand::U32(value as u32));
            }
            return Err(self.err_here("unsigned integer operand"));
        }

        // Pool reference or literal
        Ok(RawOperand::Pool(self.parse_raw_pool_ref()?))
    }

    // ------------------------------------------------------------------------
    // Pratt Expression Parser
    // ------------------------------------------------------------------------

    fn parse_expr_with_comma(&mut self) -> Result<Expr, DialectError> {
        let first = self.parse_expr_no_comma()?;
        if !self.check(&TokenKind::Comma) {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.eat(&TokenKind::Comma) {
            items.push(self.parse_expr_no_comma()?);
        }
        Ok(Expr::Comma(items))
    }

    fn parse_expr_no_comma(&mut self) -> Result<Expr, DialectError> {
        self.parse_expr_bp(1, true, false)
    }

    fn parse_expr_bp(
        &mut self,
        min_bp: u8,
        allow_in: bool,
        for_new_callee: bool,
    ) -> Result<Expr, DialectError> {
        self.enter_depth()?;
        let res = self.parse_expr_bp_inner(min_bp, allow_in, for_new_callee);
        self.leave_depth();
        res
    }

    fn parse_expr_bp_inner(
        &mut self,
        min_bp: u8,
        allow_in: bool,
        for_new_callee: bool,
    ) -> Result<Expr, DialectError> {
        let mut lhs = self.parse_prefix_expr()?;

        loop {
            // Postfix operators (`++`, `--`, `.`, `..`, `[`, `(`, `.<T>`)
            if !for_new_callee {
                if !self.cur().newline_before && self.eat(&TokenKind::PlusPlus) {
                    lhs = Expr::Unary {
                        op: UnaryOp::PostInc,
                        expr: Box::new(lhs),
                    };
                    continue;
                }
                if !self.cur().newline_before && self.eat(&TokenKind::MinusMinus) {
                    lhs = Expr::Unary {
                        op: UnaryOp::PostDec,
                        expr: Box::new(lhs),
                    };
                    continue;
                }
            }

            // `.<TypeArgs>` generic type application (`Vector.<int>`)
            if self.check(&TokenKind::Dot) && self.peek(1).kind == TokenKind::Lt {
                self.advance(); // `.`
                self.advance(); // `<`
                let mut params = vec![self.parse_type_ref()?];
                while self.eat(&TokenKind::Comma) {
                    params.push(self.parse_type_ref()?);
                }
                self.eat_type_gt()?;
                lhs = Expr::ApplyType {
                    base: Box::new(lhs),
                    params,
                };
                continue;
            }

            // Member access `.prop` / `.@attr` / `.ns#id::prop` / `.mn#id::prop` / `.rtqname(e)::prop`
            if self.eat(&TokenKind::Dot) {
                let prop = self.parse_prop_name_after_dot()?;
                lhs = match &lhs {
                    Expr::Lexical(PropName::Ident { name, .. }) if name.as_str() == "__super_kw" => {
                        Expr::SuperMember(prop)
                    }
                    _ => Expr::Member {
                        object: Box::new(lhs),
                        prop,
                    },
                };
                continue;
            }

            // E4X Descendant access `obj..prop`
            if self.eat(&TokenKind::DotDot) {
                let prop = self.parse_prop_name_after_dot()?;
                lhs = Expr::Descendants {
                    object: Box::new(lhs),
                    prop,
                };
                continue;
            }

            // Computed index access `obj[idx]` or `super[idx]`
            if self.eat(&TokenKind::LBracket) {
                let idx = self.parse_expr_with_comma()?;
                self.expect(&TokenKind::RBracket, "`]`")?;
                lhs = match lhs {
                    Expr::Lexical(PropName::Ident { ref name, .. })
                        if name.as_str() == "__super_kw" =>
                    {
                        Expr::SuperMember(PropName::computed(idx))
                    }
                    other => Expr::Member {
                        object: Box::new(other),
                        prop: PropName::computed(idx),
                    },
                };
                continue;
            }

            // Call `(args...)` (disabled when parsing `new` callee so `new Foo(1)` binds `(1)` to `new`!)
            if !for_new_callee && self.check(&TokenKind::LParen) {
                if matches!(
                    &lhs,
                    Expr::Lexical(PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr: false,
                        name,
                    }) if name.as_str() == "__avm2_coerce"
                ) {
                    self.advance(); // '('
                    let inner_expr = self.parse_expr_bp(2, true, false)?;
                    self.expect(&TokenKind::Comma, "`,`")?;
                    let target_ty = self.parse_type_ref()?;
                    self.expect(&TokenKind::RParen, "`)`")?;
                    lhs = Expr::Coerce {
                        ty: target_ty,
                        expr: Box::new(inner_expr),
                    };
                    continue;
                }
                let args = self.parse_arg_list()?;
                lhs = match &mut lhs {
                    Expr::Lexical(PropName::Ident { name, .. }) if name.as_str() == "__super_kw" => {
                        Expr::SuperCall(args)
                    }
                    Expr::SuperMember(prop) => Expr::SuperMethodCall {
                        prop: std::mem::replace(prop, PropName::simple("")),
                        args,
                    },
                    Expr::Lexical(PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr: false,
                        name,
                    }) => {
                        if let Some(kind) = IntrinsicKind::from_name(name.as_str()) {
                            Expr::Intrinsic { kind, args }
                        } else if args.len() == 1
                            && matches!(
                                name.as_str(),
                                "int" | "uint" | "Number" | "Boolean" | "String"
                            )
                        {
                            Expr::Coerce {
                                ty: TypeRef::simple(name.as_str()),
                                expr: Box::new(args.into_iter().next().unwrap()),
                            }
                        } else {
                            Expr::Call {
                                callee: Box::new(lhs),
                                args,
                            }
                        }
                    }
                    _ => Expr::Call {
                        callee: Box::new(lhs),
                        args,
                    },
                };
                continue;
            }

            if for_new_callee {
                break;
            }

            // Assignment operators (right-associative, bp = 2)
            if let Some(aop) = token_to_assign_op(&self.cur().kind) {
                if 2 < min_bp {
                    break;
                }
                self.advance();
                let rhs = self.parse_expr_bp(2, allow_in, false)?;
                lhs = Expr::Assign {
                    op: aop,
                    target: Box::new(lhs),
                    value: Box::new(rhs),
                };
                continue;
            }

            // Ternary `cond ? then : else` (right-associative, bp = 3, else allows AssignmentExpression bp = 2)
            if self.check(&TokenKind::Question) {
                if 3 < min_bp {
                    break;
                }
                self.advance();
                let then_expr = self.parse_expr_with_comma()?;
                self.expect(&TokenKind::Colon, "`:`")?;
                let else_expr = self.parse_expr_bp(2, allow_in, false)?;
                lhs = Expr::Ternary {
                    cond: Box::new(lhs),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                };
                continue;
            }

            // `is` / `as` type operators (bp = 10)
            if self.check(&TokenKind::KwIs) || self.check(&TokenKind::KwAs) {
                if 10 < min_bp {
                    break;
                }
                let is_is = self.cur().kind == TokenKind::KwIs;
                self.advance();
                if self.eat(&TokenKind::Star) {
                    lhs = if is_is {
                        Expr::IsType {
                            expr: Box::new(lhs),
                            ty: TypeRef::Any,
                        }
                    } else {
                        Expr::AsType {
                            expr: Box::new(lhs),
                            ty: TypeRef::Any,
                        }
                    };
                } else {
                    let rhs = self.parse_expr_bp(11, allow_in, false)?;
                    if let Some(ty) = expr_as_static_typeref(&rhs) {
                        lhs = if is_is {
                            Expr::IsType {
                                expr: Box::new(lhs),
                                ty,
                            }
                        } else {
                            Expr::AsType {
                                expr: Box::new(lhs),
                                ty,
                            }
                        };
                    } else {
                        lhs = if is_is {
                            Expr::IsLate {
                                lhs: Box::new(lhs),
                                rhs: Box::new(rhs),
                            }
                        } else {
                            Expr::AsLate {
                                lhs: Box::new(lhs),
                                rhs: Box::new(rhs),
                            }
                        };
                    }
                }
                continue;
            }

            // Binary infix operators
            if let Some((bop, lbp, rbp)) = token_to_binary_op(&self.cur().kind, allow_in) {
                if lbp < min_bp {
                    break;
                }
                self.advance();
                let rhs = self.parse_expr_bp(rbp, allow_in, false)?;
                lhs = Expr::Binary {
                    op: bop,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                };
                continue;
            }

            break;
        }

        Ok(lhs)
    }

    fn parse_prefix_expr(&mut self) -> Result<Expr, DialectError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::IntLit { value, .. } => {
                self.advance();
                if value <= i32::MAX as u64 {
                    Ok(Expr::Int(value as i32))
                } else if value <= u32::MAX as u64 {
                    Ok(Expr::Uint(value as u32))
                } else {
                    Ok(Expr::Double((value as f64).to_bits()))
                }
            }
            TokenKind::FloatLit(bits) => {
                self.advance();
                Ok(Expr::Double(bits))
            }
            TokenKind::StringLit(s) => {
                self.advance();
                Ok(Expr::String(s))
            }
            TokenKind::RegExpLit { pattern, flags } => {
                self.advance();
                Ok(Expr::New {
                    callee: Box::new(Expr::Lexical(PropName::simple("RegExp"))),
                    args: vec![Expr::String(pattern), Expr::String(flags)],
                })
            }
            TokenKind::KwTrue => {
                self.advance();
                Ok(Expr::Bool(true))
            }
            TokenKind::KwFalse => {
                self.advance();
                Ok(Expr::Bool(false))
            }
            TokenKind::KwNull => {
                self.advance();
                Ok(Expr::Null)
            }
            TokenKind::KwThis => {
                self.advance();
                Ok(Expr::This)
            }
            TokenKind::KwSuper => {
                self.advance();
                Ok(Expr::Lexical(PropName::simple("__super_kw")))
            }
            TokenKind::KwNew => self.parse_new_expr(),
            TokenKind::KwFunction => self.parse_closure_expr(),
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expr_with_comma()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::LBracket => self.parse_array_lit_expr(),
            TokenKind::LBrace => self.parse_object_lit_expr(),
            TokenKind::Minus => {
                self.advance();
                // Exact folding for `-2147483648` (`i32::MIN`), `-0.0`, `-Infinity`
                match self.cur().kind.clone() {
                    TokenKind::IntLit { value, .. }
                        if !matches!(self.peek(1).kind, TokenKind::Dot | TokenKind::LParen) =>
                    {
                        self.advance();
                        if value == (i32::MAX as u64) + 1 {
                            Ok(Expr::Int(i32::MIN))
                        } else if value <= i32::MAX as u64 {
                            Ok(Expr::Int(-(value as i32)))
                        } else {
                            Ok(Expr::Double((-(value as f64)).to_bits()))
                        }
                    }
                    TokenKind::FloatLit(bits)
                        if !matches!(self.peek(1).kind, TokenKind::Dot | TokenKind::LParen) =>
                    {
                        self.advance();
                        let d = -f64::from_bits(bits);
                        Ok(Expr::Double(d.to_bits()))
                    }
                    TokenKind::Ident(ref s) if s.as_str() == "Infinity" => {
                        self.advance();
                        Ok(Expr::Double(f64::NEG_INFINITY.to_bits()))
                    }
                    _ => {
                        let e = self.parse_expr_bp(14, true, false)?;
                        Ok(Expr::Unary {
                            op: UnaryOp::Neg,
                            expr: Box::new(e),
                        })
                    }
                }
            }
            TokenKind::Plus => {
                self.advance();
                let e = self.parse_expr_bp(14, true, false)?;
                Ok(Expr::Unary {
                    op: UnaryOp::Pos,
                    expr: Box::new(e),
                })
            }
            TokenKind::Bang => {
                self.advance();
                let e = self.parse_expr_bp(14, true, false)?;
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(e),
                })
            }
            TokenKind::Tilde => {
                self.advance();
                let e = self.parse_expr_bp(14, true, false)?;
                Ok(Expr::Unary {
                    op: UnaryOp::BitNot,
                    expr: Box::new(e),
                })
            }
            TokenKind::PlusPlus => {
                self.advance();
                let e = self.parse_expr_bp(14, true, false)?;
                Ok(Expr::Unary {
                    op: UnaryOp::PreInc,
                    expr: Box::new(e),
                })
            }
            TokenKind::MinusMinus => {
                self.advance();
                let e = self.parse_expr_bp(14, true, false)?;
                Ok(Expr::Unary {
                    op: UnaryOp::PreDec,
                    expr: Box::new(e),
                })
            }
            TokenKind::KwTypeOf => {
                self.advance();
                let e = self.parse_expr_bp(14, true, false)?;
                Ok(Expr::Unary {
                    op: UnaryOp::TypeOf,
                    expr: Box::new(e),
                })
            }
            TokenKind::KwVoid => {
                self.advance();
                let e = self.parse_expr_bp(14, true, false)?;
                Ok(Expr::Unary {
                    op: UnaryOp::Void,
                    expr: Box::new(e),
                })
            }
            TokenKind::KwDelete => {
                self.advance();
                let e = self.parse_expr_bp(14, true, false)?;
                Ok(Expr::Delete(Box::new(e)))
            }
            TokenKind::NsAnchor(id) => {
                self.advance();
                if self.eat(&TokenKind::ColonColon) {
                    let prop = self.parse_prop_tail(PropQualifier::NsId(id), false)?;
                    Ok(Expr::Lexical(prop))
                } else {
                    Ok(Expr::NamespaceRef(id))
                }
            }
            TokenKind::MnAnchor(id) => {
                self.advance();
                self.expect(&TokenKind::ColonColon, "`::` after `mn#<id>`")?;
                let prop = self.parse_prop_tail(PropQualifier::MnId(id), false)?;
                Ok(Expr::Lexical(prop))
            }
            TokenKind::KwRtqname => {
                self.advance();
                self.expect(&TokenKind::LParen, "`(` after `rtqname`")?;
                let ns_expr = self.parse_expr_with_comma()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                self.expect(&TokenKind::ColonColon, "`::` after `rtqname(...)`")?;
                let prop = self.parse_prop_tail(PropQualifier::Rtqname(Box::new(ns_expr)), false)?;
                Ok(Expr::Lexical(prop))
            }
            TokenKind::At => {
                let prop = self.parse_prop_name_after_dot()?;
                Ok(Expr::Lexical(prop))
            }
            TokenKind::Ident(ref s) if self.peek(1).kind != TokenKind::ColonColon => {
                match s.as_str() {
                    "undefined" => {
                        self.advance();
                        Ok(Expr::Undefined)
                    }
                    "NaN" => {
                        self.advance();
                        Ok(Expr::Nan)
                    }
                    "Infinity" => {
                        self.advance();
                        Ok(Expr::Double(f64::INFINITY.to_bits()))
                    }
                    _ => {
                        let id = self.parse_ident()?;
                        Ok(Expr::Lexical(PropName::Ident {
                            ns: PropQualifier::None,
                            is_attr: false,
                            name: id,
                        }))
                    }
                }
            }
            TokenKind::Ident(_) | TokenKind::BacktickIdent(_) => {
                let id = self.parse_ident()?;
                if self.eat(&TokenKind::ColonColon) {
                    let prop = self.parse_prop_tail(PropQualifier::StaticNs(id), false)?;
                    Ok(Expr::Lexical(prop))
                } else {
                    Ok(Expr::Lexical(PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr: false,
                        name: id,
                    }))
                }
            }
            _ => Err(self.err_here("expression")),
        }
    }

    #[inline(never)]
    fn parse_new_expr(&mut self) -> Result<Expr, DialectError> {
        self.advance(); // `new`
        // Vector literal: `new <Type>[e0, e1, ...]`
        if self.eat(&TokenKind::Lt) {
            let elem_ty = self.parse_type_ref()?;
            self.eat_type_gt()?;
            self.expect(&TokenKind::LBracket, "`[`")?;
            let mut elems = Vec::new();
            while !self.check(&TokenKind::RBracket) && !self.is_eof() {
                elems.push(self.parse_expr_no_comma()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
            return Ok(Expr::VectorLit { elem_ty, elems });
        }
        let callee = self.parse_expr_bp(16, true, true)?;
        let args = if self.check(&TokenKind::LParen) {
            self.parse_arg_list()?
        } else {
            Vec::new()
        };
        Ok(Expr::New {
            callee: Box::new(callee),
            args,
        })
    }

    #[inline(never)]
    fn parse_array_lit_expr(&mut self) -> Result<Expr, DialectError> {
        self.advance(); // `[`
        let mut elems = Vec::new();
        while !self.check(&TokenKind::RBracket) && !self.is_eof() {
            if self.check(&TokenKind::Comma) {
                self.advance();
                elems.push(Expr::Undefined);
                continue;
            }
            elems.push(self.parse_expr_no_comma()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]`")?;
        Ok(Expr::ArrayLit(elems))
    }

    #[inline(never)]
    fn parse_object_lit_expr(&mut self) -> Result<Expr, DialectError> {
        self.advance(); // `{`
        let mut pairs = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_eof() {
            let key = match self.cur().kind.clone() {
                TokenKind::StringLit(s) => {
                    self.advance();
                    ObjectKey::String(s)
                }
                TokenKind::IntLit { value, .. } => {
                    self.advance();
                    ObjectKey::Int(value as i32)
                }
                TokenKind::FloatLit(bits) => {
                    self.advance();
                    ObjectKey::Double(bits)
                }
                TokenKind::LBracket => {
                    self.advance();
                    let ke = self.parse_expr_with_comma()?;
                    self.expect(&TokenKind::RBracket, "`]`")?;
                    ObjectKey::Computed(ke)
                }
                _ => ObjectKey::Ident(self.parse_ident_or_keyword()?),
            };
            self.expect(&TokenKind::Colon, "`:`")?;
            let val = self.parse_expr_no_comma()?;
            pairs.push((key, val));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Expr::ObjectLit(pairs))
    }

    #[inline(never)]
    fn parse_closure_expr(&mut self) -> Result<Expr, DialectError> {
        let span = self.expect(&TokenKind::KwFunction, "`function`")?.span;
        let name = if matches!(
            self.cur().kind,
            TokenKind::Ident(_) | TokenKind::BacktickIdent(_)
        ) {
            Some(self.parse_ident()?)
        } else {
            None
        };
        let (params, rest_param) = self.parse_param_list()?;
        let return_type = if self.eat(&TokenKind::Colon) {
            self.parse_type_ref()?
        } else {
            TypeRef::Any
        };
        let body = self.parse_block_stmts()?;
        Ok(Expr::Function(Box::new(ClosureExpr {
            name,
            params,
            rest_param,
            return_type,
            body,
            span,
        })))
    }

    fn parse_prop_name_after_dot(&mut self) -> Result<PropName, DialectError> {
        let is_attr = self.eat(&TokenKind::At);
        match self.cur().kind {
            TokenKind::NsAnchor(id) if self.peek(1).kind == TokenKind::ColonColon => {
                self.advance();
                self.advance();
                self.parse_prop_tail(PropQualifier::NsId(id), is_attr)
            }
            TokenKind::MnAnchor(id) if self.peek(1).kind == TokenKind::ColonColon => {
                self.advance();
                self.advance();
                self.parse_prop_tail(PropQualifier::MnId(id), is_attr)
            }
            TokenKind::KwRtqname => {
                self.advance();
                self.expect(&TokenKind::LParen, "`(`")?;
                let ns_expr = self.parse_expr_with_comma()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                self.expect(&TokenKind::ColonColon, "`::`")?;
                self.parse_prop_tail(PropQualifier::Rtqname(Box::new(ns_expr)), is_attr)
            }
            TokenKind::Ident(_) | TokenKind::BacktickIdent(_)
                if self.peek(1).kind == TokenKind::ColonColon =>
            {
                let ns_id = self.parse_ident()?;
                self.advance(); // `::`
                self.parse_prop_tail(PropQualifier::StaticNs(ns_id), is_attr)
            }
            _ => self.parse_prop_tail(PropQualifier::None, is_attr),
        }
    }

    fn parse_prop_tail(&mut self, ns: PropQualifier, is_attr: bool) -> Result<PropName, DialectError> {
        if self.eat(&TokenKind::LBracket) {
            let expr = self.parse_expr_with_comma()?;
            self.expect(&TokenKind::RBracket, "`]`")?;
            Ok(PropName::Computed {
                ns,
                is_attr,
                expr: Box::new(expr),
            })
        } else if self.eat(&TokenKind::Star) {
            Ok(PropName::Ident {
                ns,
                is_attr,
                name: Ident::synthetic("*"),
            })
        } else {
            let name = self.parse_ident_or_keyword()?;
            Ok(PropName::Ident { ns, is_attr, name })
        }
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, DialectError> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut args = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.is_eof() {
            args.push(self.parse_expr_no_comma()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(args)
    }
}

fn token_to_assign_op(kind: &TokenKind) -> Option<AssignOp> {
    match kind {
        TokenKind::Eq => Some(AssignOp::Assign),
        TokenKind::PlusEq => Some(AssignOp::AddAssign),
        TokenKind::MinusEq => Some(AssignOp::SubAssign),
        TokenKind::StarEq => Some(AssignOp::MulAssign),
        TokenKind::SlashEq => Some(AssignOp::DivAssign),
        TokenKind::PercentEq => Some(AssignOp::ModAssign),
        TokenKind::ShlEq => Some(AssignOp::ShlAssign),
        TokenKind::ShrEq => Some(AssignOp::ShrAssign),
        TokenKind::UShrEq => Some(AssignOp::UShrAssign),
        TokenKind::AmpEq => Some(AssignOp::BitAndAssign),
        TokenKind::PipeEq => Some(AssignOp::BitOrAssign),
        TokenKind::CaretEq => Some(AssignOp::BitXorAssign),
        TokenKind::AmpAmpEq => Some(AssignOp::LogicalAndAssign),
        TokenKind::PipePipeEq => Some(AssignOp::LogicalOrAssign),
        _ => None,
    }
}

fn token_to_binary_op(kind: &TokenKind, allow_in: bool) -> Option<(BinaryOp, u8, u8)> {
    let (op, prec) = match kind {
        TokenKind::PipePipe => (BinaryOp::LogicalOr, 4),
        TokenKind::AmpAmp => (BinaryOp::LogicalAnd, 5),
        TokenKind::Pipe => (BinaryOp::BitOr, 6),
        TokenKind::Caret => (BinaryOp::BitXor, 7),
        TokenKind::Amp => (BinaryOp::BitAnd, 8),
        TokenKind::EqEq => (BinaryOp::Eq, 9),
        TokenKind::BangEq => (BinaryOp::Ne, 9),
        TokenKind::EqEqEq => (BinaryOp::StrictEq, 9),
        TokenKind::BangEqEq => (BinaryOp::StrictNe, 9),
        TokenKind::Lt => (BinaryOp::Lt, 10),
        TokenKind::Le => (BinaryOp::Le, 10),
        TokenKind::Gt => (BinaryOp::Gt, 10),
        TokenKind::Ge => (BinaryOp::Ge, 10),
        TokenKind::KwIn if allow_in => (BinaryOp::In, 10),
        TokenKind::KwInstanceOf => (BinaryOp::InstanceOf, 10),
        TokenKind::Shl => (BinaryOp::Shl, 11),
        TokenKind::Shr => (BinaryOp::Shr, 11),
        TokenKind::UShr => (BinaryOp::UShr, 11),
        TokenKind::Plus => (BinaryOp::Add, 12),
        TokenKind::Minus => (BinaryOp::Sub, 12),
        TokenKind::Star => (BinaryOp::Mul, 13),
        TokenKind::Slash => (BinaryOp::Div, 13),
        TokenKind::Percent => (BinaryOp::Mod, 13),
        _ => return None,
    };
    Some((op, prec, prec + 1))
}

fn expr_as_static_typeref(e: &Expr) -> Option<TypeRef> {
    match e {
        Expr::ApplyType { base, params } => Some(TypeRef::Parameterized {
            base: Box::new(expr_as_static_typeref(base)?),
            params: params.clone(),
        }),
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name,
        }) => Some(TypeRef::Named {
            parts: vec![name.clone()],
            ns_anchor: None,
            mn_anchor: None,
        }),
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::NsId(id),
            is_attr: false,
            name,
        }) => Some(TypeRef::Named {
            parts: vec![name.clone()],
            ns_anchor: Some(*id),
            mn_anchor: None,
        }),
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::MnId(id),
            is_attr: false,
            name,
        }) => Some(TypeRef::Named {
            parts: vec![name.clone()],
            ns_anchor: None,
            mn_anchor: Some(*id),
        }),
        Expr::Member { .. } => {
            let mut parts = Vec::new();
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
                        parts.push(name.clone());
                        cur = object;
                    }
                    Expr::Lexical(PropName::Ident {
                        ns: PropQualifier::None,
                        is_attr: false,
                        name,
                    }) => {
                        parts.push(name.clone());
                        break;
                    }
                    _ => return None,
                }
            }
            parts.reverse();
            Some(TypeRef::Named {
                parts,
                ns_anchor: None,
                mn_anchor: None,
            })
        }
        _ => None,
    }
}

fn token_as_name(kind: &TokenKind) -> Option<AbcString> {
    match kind {
        TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => Some(s.clone()),
        TokenKind::KwAs => Some(AbcString::from_utf8("as")),
        TokenKind::KwBreak => Some(AbcString::from_utf8("break")),
        TokenKind::KwCase => Some(AbcString::from_utf8("case")),
        TokenKind::KwCatch => Some(AbcString::from_utf8("catch")),
        TokenKind::KwClass => Some(AbcString::from_utf8("class")),
        TokenKind::KwConst => Some(AbcString::from_utf8("const")),
        TokenKind::KwContinue => Some(AbcString::from_utf8("continue")),
        TokenKind::KwDefault => Some(AbcString::from_utf8("default")),
        TokenKind::KwDelete => Some(AbcString::from_utf8("delete")),
        TokenKind::KwDo => Some(AbcString::from_utf8("do")),
        TokenKind::KwElse => Some(AbcString::from_utf8("else")),
        TokenKind::KwExtends => Some(AbcString::from_utf8("extends")),
        TokenKind::KwFalse => Some(AbcString::from_utf8("false")),
        TokenKind::KwFinally => Some(AbcString::from_utf8("finally")),
        TokenKind::KwFor => Some(AbcString::from_utf8("for")),
        TokenKind::KwFunction => Some(AbcString::from_utf8("function")),
        TokenKind::KwIf => Some(AbcString::from_utf8("if")),
        TokenKind::KwImplements => Some(AbcString::from_utf8("implements")),
        TokenKind::KwImport => Some(AbcString::from_utf8("import")),
        TokenKind::KwIn => Some(AbcString::from_utf8("in")),
        TokenKind::KwInstanceOf => Some(AbcString::from_utf8("instanceof")),
        TokenKind::KwInterface => Some(AbcString::from_utf8("interface")),
        TokenKind::KwInternal => Some(AbcString::from_utf8("internal")),
        TokenKind::KwIs => Some(AbcString::from_utf8("is")),
        TokenKind::KwNative => Some(AbcString::from_utf8("native")),
        TokenKind::KwNew => Some(AbcString::from_utf8("new")),
        TokenKind::KwNull => Some(AbcString::from_utf8("null")),
        TokenKind::KwPackage => Some(AbcString::from_utf8("package")),
        TokenKind::KwPrivate => Some(AbcString::from_utf8("private")),
        TokenKind::KwProtected => Some(AbcString::from_utf8("protected")),
        TokenKind::KwPublic => Some(AbcString::from_utf8("public")),
        TokenKind::KwReturn => Some(AbcString::from_utf8("return")),
        TokenKind::KwSuper => Some(AbcString::from_utf8("super")),
        TokenKind::KwSwitch => Some(AbcString::from_utf8("switch")),
        TokenKind::KwThis => Some(AbcString::from_utf8("this")),
        TokenKind::KwThrow => Some(AbcString::from_utf8("throw")),
        TokenKind::KwTrue => Some(AbcString::from_utf8("true")),
        TokenKind::KwTry => Some(AbcString::from_utf8("try")),
        TokenKind::KwTypeOf => Some(AbcString::from_utf8("typeof")),
        TokenKind::KwUse => Some(AbcString::from_utf8("use")),
        TokenKind::KwVar => Some(AbcString::from_utf8("var")),
        TokenKind::KwVoid => Some(AbcString::from_utf8("void")),
        TokenKind::KwWhile => Some(AbcString::from_utf8("while")),
        TokenKind::KwWith => Some(AbcString::from_utf8("with")),
        TokenKind::KwRawBytecode => Some(AbcString::from_utf8("raw_bytecode")),
        TokenKind::KwRtqname => Some(AbcString::from_utf8("rtqname")),
        _ => None,
    }
}

fn extract_use_namespace_ident(e: &Expr) -> Option<Ident> {
    match e {
        Expr::Lexical(PropName::Ident {
            ns: PropQualifier::None,
            is_attr: false,
            name,
        }) => Some(name.clone()),
        Expr::Member {
            prop:
                PropName::Ident {
                    ns: PropQualifier::None,
                    is_attr: false,
                    name,
                },
            ..
        } => Some(name.clone()),
        _ => None,
    }
}

fn const_literal_as_f64(c: &ConstLiteral) -> Option<f64> {
    match c {
        ConstLiteral::Int(v) => Some(*v as f64),
        ConstLiteral::Uint(v) => Some(*v as f64),
        ConstLiteral::Double(b) => Some(f64::from_bits(*b)),
        ConstLiteral::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        ConstLiteral::Null => Some(0.0),
        ConstLiteral::Undefined => Some(f64::NAN),
        _ => None,
    }
}

fn const_literal_as_i32(c: &ConstLiteral) -> Option<i32> {
    match c {
        ConstLiteral::Int(v) => Some(*v),
        ConstLiteral::Uint(v) => Some(*v as i32),
        ConstLiteral::Double(b) => Some(f64::from_bits(*b) as i64 as i32),
        ConstLiteral::Bool(b) => Some(if *b { 1 } else { 0 }),
        ConstLiteral::Null | ConstLiteral::Undefined => Some(0),
        _ => None,
    }
}

fn eval_const_expr(e: &Expr) -> Option<ConstLiteral> {
    match e {
        Expr::Int(v) => Some(ConstLiteral::Int(*v)),
        Expr::Uint(v) => Some(ConstLiteral::Uint(*v)),
        Expr::Double(b) => Some(ConstLiteral::Double(*b)),
        Expr::String(s) => Some(ConstLiteral::String(s.clone())),
        Expr::Bool(b) => Some(ConstLiteral::Bool(*b)),
        Expr::Null => Some(ConstLiteral::Null),
        Expr::Undefined => Some(ConstLiteral::Undefined),
        Expr::Nan => Some(ConstLiteral::Double(f64::NAN.to_bits())),
        Expr::NamespaceRef(id) => Some(ConstLiteral::Namespace(*id)),
        Expr::Unary { op, expr } => {
            let v = eval_const_expr(expr)?;
            match op {
                UnaryOp::Pos => Some(ConstLiteral::Double(const_literal_as_f64(&v)?.to_bits())),
                UnaryOp::Neg => match v {
                    ConstLiteral::Int(i) if i != i32::MIN => Some(ConstLiteral::Int(-i)),
                    _ => Some(ConstLiteral::Double((-const_literal_as_f64(&v)?).to_bits())),
                },
                UnaryOp::BitNot => Some(ConstLiteral::Int(!const_literal_as_i32(&v)?)),
                UnaryOp::Not => {
                    let truthy = match v {
                        ConstLiteral::Bool(b) => b,
                        ConstLiteral::Int(i) => i != 0,
                        ConstLiteral::Uint(u) => u != 0,
                        ConstLiteral::Double(b) => {
                            let d = f64::from_bits(b);
                            d != 0.0 && !d.is_nan()
                        }
                        ConstLiteral::String(s) => !s.is_empty(),
                        ConstLiteral::Null | ConstLiteral::Undefined => false,
                        ConstLiteral::Namespace(_) => true,
                    };
                    Some(ConstLiteral::Bool(!truthy))
                }
                _ => None,
            }
        }
        Expr::Coerce { ty, expr } => {
            let v = eval_const_expr(expr)?;
            match ty.simple_name() {
                Some("int") => Some(ConstLiteral::Int(const_literal_as_i32(&v)?)),
                Some("uint") => Some(ConstLiteral::Uint(const_literal_as_i32(&v)? as u32)),
                Some("Number") => Some(ConstLiteral::Double(const_literal_as_f64(&v)?.to_bits())),
                Some("Boolean") => {
                    let truthy = match v {
                        ConstLiteral::Bool(b) => b,
                        ConstLiteral::Int(i) => i != 0,
                        ConstLiteral::Uint(u) => u != 0,
                        ConstLiteral::Double(b) => {
                            let d = f64::from_bits(b);
                            d != 0.0 && !d.is_nan()
                        }
                        ConstLiteral::String(s) => !s.is_empty(),
                        ConstLiteral::Null | ConstLiteral::Undefined => false,
                        ConstLiteral::Namespace(_) => true,
                    };
                    Some(ConstLiteral::Bool(truthy))
                }
                Some("String") => match v {
                    ConstLiteral::String(s) => Some(ConstLiteral::String(s)),
                    ConstLiteral::Int(i) => Some(ConstLiteral::String(AbcString::from_utf8(&i.to_string()))),
                    ConstLiteral::Uint(u) => Some(ConstLiteral::String(AbcString::from_utf8(&u.to_string()))),
                    ConstLiteral::Double(b) => {
                        Some(ConstLiteral::String(AbcString::from_utf8(&f64::from_bits(b).to_string())))
                    }
                    ConstLiteral::Bool(b) => Some(ConstLiteral::String(AbcString::from_utf8(if b { "true" } else { "false" }))),
                    ConstLiteral::Null => Some(ConstLiteral::String(AbcString::from_utf8("null"))),
                    ConstLiteral::Undefined => Some(ConstLiteral::String(AbcString::from_utf8("undefined"))),
                    ConstLiteral::Namespace(_) => None,
                },
                _ => None,
            }
        }
        Expr::Binary { op, lhs, rhs } => {
            let lv = eval_const_expr(lhs)?;
            let rv = eval_const_expr(rhs)?;
            match op {
                BinaryOp::Add => match (&lv, &rv) {
                    (ConstLiteral::String(a), ConstLiteral::String(b)) => {
                        let mut bytes = a.raw_bytes().to_vec();
                        bytes.extend_from_slice(b.raw_bytes());
                        Some(ConstLiteral::String(AbcString::from_raw_bytes(&bytes)))
                    }
                    (ConstLiteral::Int(a), ConstLiteral::Int(b)) => match a.checked_add(*b) {
                        Some(sum) => Some(ConstLiteral::Int(sum)),
                        None => Some(ConstLiteral::Double((*a as f64 + *b as f64).to_bits())),
                    },
                    _ => Some(ConstLiteral::Double(
                        (const_literal_as_f64(&lv)? + const_literal_as_f64(&rv)?).to_bits(),
                    )),
                },
                BinaryOp::Sub => match (&lv, &rv) {
                    (ConstLiteral::Int(a), ConstLiteral::Int(b)) => match a.checked_sub(*b) {
                        Some(d) => Some(ConstLiteral::Int(d)),
                        None => Some(ConstLiteral::Double((*a as f64 - *b as f64).to_bits())),
                    },
                    _ => Some(ConstLiteral::Double(
                        (const_literal_as_f64(&lv)? - const_literal_as_f64(&rv)?).to_bits(),
                    )),
                },
                BinaryOp::Mul => match (&lv, &rv) {
                    (ConstLiteral::Int(a), ConstLiteral::Int(b)) => match a.checked_mul(*b) {
                        Some(p) => Some(ConstLiteral::Int(p)),
                        None => Some(ConstLiteral::Double((*a as f64 * *b as f64).to_bits())),
                    },
                    _ => Some(ConstLiteral::Double(
                        (const_literal_as_f64(&lv)? * const_literal_as_f64(&rv)?).to_bits(),
                    )),
                },
                BinaryOp::Div => Some(ConstLiteral::Double(
                    (const_literal_as_f64(&lv)? / const_literal_as_f64(&rv)?).to_bits(),
                )),
                BinaryOp::Mod => Some(ConstLiteral::Double(
                    (const_literal_as_f64(&lv)? % const_literal_as_f64(&rv)?).to_bits(),
                )),
                BinaryOp::Shl => Some(ConstLiteral::Int(
                    const_literal_as_i32(&lv)?.wrapping_shl((const_literal_as_i32(&rv)? as u32) & 31),
                )),
                BinaryOp::Shr => Some(ConstLiteral::Int(
                    const_literal_as_i32(&lv)?.wrapping_shr((const_literal_as_i32(&rv)? as u32) & 31),
                )),
                BinaryOp::UShr => Some(ConstLiteral::Uint(
                    (const_literal_as_i32(&lv)? as u32)
                        .wrapping_shr((const_literal_as_i32(&rv)? as u32) & 31),
                )),
                BinaryOp::BitAnd => Some(ConstLiteral::Int(
                    const_literal_as_i32(&lv)? & const_literal_as_i32(&rv)?,
                )),
                BinaryOp::BitOr => Some(ConstLiteral::Int(
                    const_literal_as_i32(&lv)? | const_literal_as_i32(&rv)?,
                )),
                BinaryOp::BitXor => Some(ConstLiteral::Int(
                    const_literal_as_i32(&lv)? ^ const_literal_as_i32(&rv)?,
                )),
                _ => None,
            }
        }
        Expr::Member {
            object,
            prop:
                PropName::Ident {
                    ns: PropQualifier::None,
                    is_attr: false,
                    name,
                },
        } => {
            if let Expr::Lexical(PropName::Ident {
                ns: PropQualifier::None,
                is_attr: false,
                name: obj_name,
            }) = object.as_ref()
            {
                match (obj_name.as_str(), name.as_str()) {
                    ("Math", "PI") => Some(ConstLiteral::Double(std::f64::consts::PI.to_bits())),
                    ("Math", "E") => Some(ConstLiteral::Double(std::f64::consts::E.to_bits())),
                    ("Math", "LN2") => Some(ConstLiteral::Double(std::f64::consts::LN_2.to_bits())),
                    ("Math", "LN10") => Some(ConstLiteral::Double(std::f64::consts::LN_10.to_bits())),
                    ("Math", "LOG2E") => Some(ConstLiteral::Double(std::f64::consts::LOG2_E.to_bits())),
                    ("Math", "LOG10E") => Some(ConstLiteral::Double(std::f64::consts::LOG10_E.to_bits())),
                    ("Math", "SQRT2") => Some(ConstLiteral::Double(std::f64::consts::SQRT_2.to_bits())),
                    ("Math", "SQRT1_2") => Some(ConstLiteral::Double(std::f64::consts::FRAC_1_SQRT_2.to_bits())),
                    ("int", "MAX_VALUE") => Some(ConstLiteral::Int(i32::MAX)),
                    ("int", "MIN_VALUE") => Some(ConstLiteral::Int(i32::MIN)),
                    ("uint", "MAX_VALUE") => Some(ConstLiteral::Uint(u32::MAX)),
                    ("uint", "MIN_VALUE") => Some(ConstLiteral::Uint(0)),
                    ("Number", "MAX_VALUE") => Some(ConstLiteral::Double(f64::MAX.to_bits())),
                    ("Number", "MIN_VALUE") => Some(ConstLiteral::Double(f64::from_bits(1).to_bits())),
                    ("Number", "POSITIVE_INFINITY") => Some(ConstLiteral::Double(f64::INFINITY.to_bits())),
                    ("Number", "NEGATIVE_INFINITY") => Some(ConstLiteral::Double(f64::NEG_INFINITY.to_bits())),
                    ("Number", "NaN") => Some(ConstLiteral::Double(f64::NAN.to_bits())),
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    }
}
