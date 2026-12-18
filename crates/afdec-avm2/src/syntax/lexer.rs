//! Hand-written zero-dependency `Afdec-AS3` Lexer.
//!
//! Features:
//! - Exact 1-based line/column and byte-range [`SourceSpan`] tracking;
//! - Lossless backtick identifiers (`` `...` ``) and string literals supporting `\uXXXX`
//!   (including surrogate pairs), `\u{...}`, and raw-byte `\xXX` escapes;
//! - Disambiguation anchor tokens (`@ns#<id>`, `ns#<id>`, `mn#<id>`);
//! - Context-sensitive regex literal (`/pattern/flags`) vs division (`/`, `/=`) disambiguation;
//! - `newline_before` tracking for `raw_bytecode` line boundaries and optional semicolons.

use crate::error::DialectError;
use crate::pool::AbcString;
use afdec_core::{ByteSpan, SourceSpan};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    // Identifiers & Literals
    Ident(AbcString),
    BacktickIdent(AbcString),
    IntLit { value: u64, is_hex: bool },
    FloatLit(u64), // raw f64 bits
    StringLit(AbcString),
    RegExpLit { pattern: AbcString, flags: AbcString },

    // Afdec-AS3 Disambiguation Anchors
    AtNsAnchor(u32), // @ns#<id>
    NsAnchor(u32),   // ns#<id>
    MnAnchor(u32),   // mn#<id>

    // Reserved Keywords
    KwAs,
    KwBreak,
    KwCase,
    KwCatch,
    KwClass,
    KwConst,
    KwContinue,
    KwDefault,
    KwDelete,
    KwDo,
    KwElse,
    KwExtends,
    KwFalse,
    KwFinally,
    KwFor,
    KwFunction,
    KwIf,
    KwImplements,
    KwImport,
    KwIn,
    KwInstanceOf,
    KwInterface,
    KwInternal,
    KwIs,
    KwNative,
    KwNew,
    KwNull,
    KwPackage,
    KwPrivate,
    KwProtected,
    KwPublic,
    KwReturn,
    KwSuper,
    KwSwitch,
    KwThis,
    KwThrow,
    KwTrue,
    KwTry,
    KwTypeOf,
    KwUse,
    KwVar,
    KwVoid,
    KwWhile,
    KwWith,
    KwRawBytecode,
    KwRtqname,

    // Punctuation & Operators
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Colon,
    ColonColon,
    Question,
    Dot,
    DotDot,
    DotDotDot,
    At,
    Hash,
    Tilde,

    Plus,
    PlusPlus,
    PlusEq,
    Minus,
    MinusMinus,
    MinusEq,
    Star,
    StarEq,
    Slash,
    SlashEq,
    Percent,
    PercentEq,

    Eq,
    EqEq,
    EqEqEq,
    Bang,
    BangEq,
    BangEqEq,

    Lt,
    Le,
    Shl,
    ShlEq,
    Gt,
    Ge,
    Shr,
    ShrEq,
    UShr,
    UShrEq,

    Amp,
    AmpAmp,
    AmpEq,
    AmpAmpEq,
    Pipe,
    PipePipe,
    PipeEq,
    PipePipeEq,
    Caret,
    CaretEq,

    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: SourceSpan,
    pub newline_before: bool,
}

/// Tokenizes `source` into a complete `Vec<Token>` ending with `TokenKind::Eof`.
pub fn tokenize(source: &str) -> Result<Vec<Token>, DialectError> {
    let mut lexer = Lexer::new(source);
    let mut tokens = Vec::with_capacity(source.len() / 4 + 8);
    loop {
        let tok = lexer.next_token()?;
        let is_eof = tok.kind == TokenKind::Eof;
        tokens.push(tok);
        if is_eof {
            break;
        }
    }
    Ok(tokens)
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    col: u32,
    prev_ends_expr: bool,
    pending_ctrl_paren: bool,
    paren_is_ctrl_header: Vec<bool>,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
            prev_ends_expr: false,
            pending_ctrl_paren: false,
            paren_is_ctrl_header: Vec::new(),
        }
    }

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_byte_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn syntax_err(
        &self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
        expected: &str,
        found: &str,
        message: impl Into<String>,
    ) -> DialectError {
        DialectError::Syntax {
            line: start_line,
            column: start_col,
            span: SourceSpan::new(start_line, start_col, self.line, self.col)
                .with_byte_range(ByteSpan::new(start_pos as u32, self.pos as u32)),
            expected: expected.to_owned(),
            found: found.to_owned(),
            message: message.into(),
        }
    }

    fn skip_ws_and_comments(&mut self) -> Result<bool, DialectError> {
        let mut saw_newline = false;
        loop {
            match self.peek_byte() {
                Some(b' ' | b'\t' | b'\r' | 0x0C) => {
                    self.advance_char();
                }
                Some(b'\n') => {
                    saw_newline = true;
                    self.advance_char();
                }
                Some(b'/') if self.peek_byte_at(1) == Some(b'/') => {
                    self.advance_char();
                    self.advance_char();
                    while let Some(b) = self.peek_byte() {
                        if b == b'\n' {
                            break;
                        }
                        self.advance_char();
                    }
                }
                Some(b'/') if self.peek_byte_at(1) == Some(b'*') => {
                    let s_pos = self.pos;
                    let s_line = self.line;
                    let s_col = self.col;
                    self.advance_char();
                    self.advance_char();
                    let mut closed = false;
                    while let Some(c) = self.advance_char() {
                        if c == '\n' {
                            saw_newline = true;
                        }
                        if c == '*' && self.peek_byte() == Some(b'/') {
                            self.advance_char();
                            closed = true;
                            break;
                        }
                    }
                    if !closed {
                        return Err(self.syntax_err(
                            s_pos,
                            s_line,
                            s_col,
                            "*/",
                            "EOF",
                            "unterminated block comment",
                        ));
                    }
                }
                Some(b) if b >= 0x80 => {
                    if let Some(ch) = self.src[self.pos..].chars().next() {
                        if ch.is_whitespace() || ch == '\u{FEFF}' {
                            if ch == '\u{2028}' || ch == '\u{2029}' {
                                saw_newline = true;
                            }
                            self.advance_char();
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        Ok(saw_newline)
    }

    fn next_token(&mut self) -> Result<Token, DialectError> {
        let newline_before = self.skip_ws_and_comments()?;
        let start_pos = self.pos;
        let start_line = self.line;
        let start_col = self.col;

        let Some(b) = self.peek_byte() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span: SourceSpan::new(start_line, start_col, start_line, start_col)
                    .with_byte_range(ByteSpan::new(start_pos as u32, start_pos as u32)),
                newline_before,
            });
        };

        let kind = match b {
            b'`' => self.lex_backtick_ident(start_pos, start_line, start_col)?,
            b'"' | b'\'' => self.lex_string(b, start_pos, start_line, start_col)?,
            b'0'..=b'9' => self.lex_number(start_pos, start_line, start_col)?,
            b'.' if self.peek_byte_at(1).is_some_and(|c| c.is_ascii_digit()) => {
                self.lex_number(start_pos, start_line, start_col)?
            }
            b'@' => {
                if self.src[self.pos..].starts_with("@ns#")
                    && self
                        .peek_byte_at(4)
                        .is_some_and(|c| c.is_ascii_digit())
                {
                    for _ in 0..4 {
                        self.advance_char();
                    }
                    let id = self.lex_u32_digits(start_pos, start_line, start_col)?;
                    TokenKind::AtNsAnchor(id)
                } else if self.src[self.pos..].starts_with("@ns(") {
                    let rest = &self.src.as_bytes()[self.pos + 4..];
                    let dlen = rest.iter().take_while(|b| b.is_ascii_digit()).count();
                    if dlen > 0 && rest.get(dlen) == Some(&b')') {
                        for _ in 0..4 {
                            self.advance_char();
                        }
                        let id = self.lex_u32_digits(start_pos, start_line, start_col)?;
                        self.advance_char(); // ')'
                        TokenKind::AtNsAnchor(id)
                    } else {
                        self.advance_char();
                        TokenKind::At
                    }
                } else if (start_pos == 0 || self.src.as_bytes()[start_pos - 1] != b'.')
                    && self.src[self.pos..].starts_with("@ns")
                {
                    let rest = &self.src.as_bytes()[self.pos + 3..];
                    let dlen = rest.iter().take_while(|b| b.is_ascii_digit()).count();
                    let next_is_ident = rest
                        .get(dlen)
                        .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'$');
                    if dlen > 0 && !next_is_ident {
                        for _ in 0..3 {
                            self.advance_char();
                        }
                        let id = self.lex_u32_digits(start_pos, start_line, start_col)?;
                        TokenKind::AtNsAnchor(id)
                    } else {
                        self.advance_char();
                        TokenKind::At
                    }
                } else {
                    self.advance_char();
                    TokenKind::At
                }
            }
            b'/' if !self.prev_ends_expr => {
                self.lex_regexp(start_pos, start_line, start_col)?
            }
            b'(' => {
                self.advance_char();
                TokenKind::LParen
            }
            b')' => {
                self.advance_char();
                TokenKind::RParen
            }
            b'{' => {
                self.advance_char();
                TokenKind::LBrace
            }
            b'}' => {
                self.advance_char();
                TokenKind::RBrace
            }
            b'[' => {
                self.advance_char();
                TokenKind::LBracket
            }
            b']' => {
                self.advance_char();
                TokenKind::RBracket
            }
            b';' => {
                self.advance_char();
                TokenKind::Semi
            }
            b',' => {
                self.advance_char();
                TokenKind::Comma
            }
            b'?' => {
                self.advance_char();
                TokenKind::Question
            }
            b'~' => {
                self.advance_char();
                TokenKind::Tilde
            }
            b'#' => {
                self.advance_char();
                TokenKind::Hash
            }
            b':' => {
                self.advance_char();
                if self.peek_byte() == Some(b':') {
                    self.advance_char();
                    TokenKind::ColonColon
                } else {
                    TokenKind::Colon
                }
            }
            b'.' => {
                self.advance_char();
                if self.peek_byte() == Some(b'.') {
                    self.advance_char();
                    if self.peek_byte() == Some(b'.') {
                        self.advance_char();
                        TokenKind::DotDotDot
                    } else {
                        TokenKind::DotDot
                    }
                } else {
                    TokenKind::Dot
                }
            }
            b'+' => {
                self.advance_char();
                match self.peek_byte() {
                    Some(b'+') => {
                        self.advance_char();
                        TokenKind::PlusPlus
                    }
                    Some(b'=') => {
                        self.advance_char();
                        TokenKind::PlusEq
                    }
                    _ => TokenKind::Plus,
                }
            }
            b'-' => {
                self.advance_char();
                match self.peek_byte() {
                    Some(b'-') => {
                        self.advance_char();
                        TokenKind::MinusMinus
                    }
                    Some(b'=') => {
                        self.advance_char();
                        TokenKind::MinusEq
                    }
                    _ => TokenKind::Minus,
                }
            }
            b'*' => {
                self.advance_char();
                if self.peek_byte() == Some(b'=') {
                    self.advance_char();
                    TokenKind::StarEq
                } else {
                    TokenKind::Star
                }
            }
            b'/' => {
                self.advance_char();
                if self.peek_byte() == Some(b'=') {
                    self.advance_char();
                    TokenKind::SlashEq
                } else {
                    TokenKind::Slash
                }
            }
            b'%' => {
                self.advance_char();
                if self.peek_byte() == Some(b'=') {
                    self.advance_char();
                    TokenKind::PercentEq
                } else {
                    TokenKind::Percent
                }
            }
            b'=' => {
                self.advance_char();
                if self.peek_byte() == Some(b'=') {
                    self.advance_char();
                    if self.peek_byte() == Some(b'=') {
                        self.advance_char();
                        TokenKind::EqEqEq
                    } else {
                        TokenKind::EqEq
                    }
                } else {
                    TokenKind::Eq
                }
            }
            b'!' => {
                self.advance_char();
                if self.peek_byte() == Some(b'=') {
                    self.advance_char();
                    if self.peek_byte() == Some(b'=') {
                        self.advance_char();
                        TokenKind::BangEqEq
                    } else {
                        TokenKind::BangEq
                    }
                } else {
                    TokenKind::Bang
                }
            }
            b'<' => {
                self.advance_char();
                match self.peek_byte() {
                    Some(b'=') => {
                        self.advance_char();
                        TokenKind::Le
                    }
                    Some(b'<') => {
                        self.advance_char();
                        if self.peek_byte() == Some(b'=') {
                            self.advance_char();
                            TokenKind::ShlEq
                        } else {
                            TokenKind::Shl
                        }
                    }
                    _ => TokenKind::Lt,
                }
            }
            b'>' => {
                self.advance_char();
                match self.peek_byte() {
                    Some(b'=') => {
                        self.advance_char();
                        TokenKind::Ge
                    }
                    Some(b'>') => {
                        self.advance_char();
                        match self.peek_byte() {
                            Some(b'=') => {
                                self.advance_char();
                                TokenKind::ShrEq
                            }
                            Some(b'>') => {
                                self.advance_char();
                                if self.peek_byte() == Some(b'=') {
                                    self.advance_char();
                                    TokenKind::UShrEq
                                } else {
                                    TokenKind::UShr
                                }
                            }
                            _ => TokenKind::Shr,
                        }
                    }
                    _ => TokenKind::Gt,
                }
            }
            b'&' => {
                self.advance_char();
                match self.peek_byte() {
                    Some(b'&') => {
                        self.advance_char();
                        if self.peek_byte() == Some(b'=') {
                            self.advance_char();
                            TokenKind::AmpAmpEq
                        } else {
                            TokenKind::AmpAmp
                        }
                    }
                    Some(b'=') => {
                        self.advance_char();
                        TokenKind::AmpEq
                    }
                    _ => TokenKind::Amp,
                }
            }
            b'|' => {
                self.advance_char();
                match self.peek_byte() {
                    Some(b'|') => {
                        self.advance_char();
                        if self.peek_byte() == Some(b'=') {
                            self.advance_char();
                            TokenKind::PipePipeEq
                        } else {
                            TokenKind::PipePipe
                        }
                    }
                    Some(b'=') => {
                        self.advance_char();
                        TokenKind::PipeEq
                    }
                    _ => TokenKind::Pipe,
                }
            }
            b'^' => {
                self.advance_char();
                if self.peek_byte() == Some(b'=') {
                    self.advance_char();
                    TokenKind::CaretEq
                } else {
                    TokenKind::Caret
                }
            }
            _ => {
                let ch = self.src[self.pos..].chars().next().unwrap();
                if is_lex_ident_start(ch) {
                    self.lex_ident_or_anchor(start_pos, start_line, start_col)?
                } else {
                    self.advance_char();
                    return Err(self.syntax_err(
                        start_pos,
                        start_line,
                        start_col,
                        "valid token",
                        &ch.to_string(),
                        format!("unexpected character `{ch}`"),
                    ));
                }
            }
        };

        let closes_ctrl_header = match &kind {
            TokenKind::LParen => {
                self.paren_is_ctrl_header.push(self.pending_ctrl_paren);
                self.pending_ctrl_paren = false;
                false
            }
            TokenKind::RParen => {
                self.pending_ctrl_paren = false;
                self.paren_is_ctrl_header.pop().unwrap_or(false)
            }
            TokenKind::KwIf
            | TokenKind::KwWhile
            | TokenKind::KwFor
            | TokenKind::KwWith
            | TokenKind::KwCatch => {
                self.pending_ctrl_paren = true;
                false
            }
            _ => {
                self.pending_ctrl_paren = false;
                false
            }
        };
        self.prev_ends_expr = if closes_ctrl_header {
            false
        } else {
            token_ends_expr(&kind)
        };
        let span = SourceSpan::new(start_line, start_col, self.line, self.col)
            .with_byte_range(ByteSpan::new(start_pos as u32, self.pos as u32));
        Ok(Token {
            kind,
            span,
            newline_before,
        })
    }

    fn lex_ident_or_anchor(
        &mut self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> Result<TokenKind, DialectError> {
        // Check `ns#<digits>` and `mn#<digits>` anchors first
        if (self.src[self.pos..].starts_with("ns#") || self.src[self.pos..].starts_with("mn#"))
            && self
                .peek_byte_at(3)
                .is_some_and(|c| c.is_ascii_digit())
        {
            let is_ns = self.bytes[self.pos] == b'n';
            for _ in 0..3 {
                self.advance_char();
            }
            let id = self.lex_u32_digits(start_pos, start_line, start_col)?;
            return Ok(if is_ns {
                TokenKind::NsAnchor(id)
            } else {
                TokenKind::MnAnchor(id)
            });
        }

        let s_idx = self.pos;
        self.advance_char();
        while let Some(ch) = self.src[self.pos..].chars().next() {
            if is_lex_ident_continue(ch) {
                self.advance_char();
            } else {
                break;
            }
        }
        let text = &self.src[s_idx..self.pos];
        let kind = match text {
            "as" => TokenKind::KwAs,
            "break" => TokenKind::KwBreak,
            "case" => TokenKind::KwCase,
            "catch" => TokenKind::KwCatch,
            "class" => TokenKind::KwClass,
            "const" => TokenKind::KwConst,
            "continue" => TokenKind::KwContinue,
            "default" => TokenKind::KwDefault,
            "delete" => TokenKind::KwDelete,
            "do" => TokenKind::KwDo,
            "else" => TokenKind::KwElse,
            "extends" => TokenKind::KwExtends,
            "false" => TokenKind::KwFalse,
            "finally" => TokenKind::KwFinally,
            "for" => TokenKind::KwFor,
            "function" => TokenKind::KwFunction,
            "if" => TokenKind::KwIf,
            "implements" => TokenKind::KwImplements,
            "import" => TokenKind::KwImport,
            "in" => TokenKind::KwIn,
            "instanceof" => TokenKind::KwInstanceOf,
            "interface" => TokenKind::KwInterface,
            "internal" => TokenKind::KwInternal,
            "is" => TokenKind::KwIs,
            "native" => TokenKind::KwNative,
            "new" => TokenKind::KwNew,
            "null" => TokenKind::KwNull,
            "package" => TokenKind::KwPackage,
            "private" => TokenKind::KwPrivate,
            "protected" => TokenKind::KwProtected,
            "public" => TokenKind::KwPublic,
            "return" => TokenKind::KwReturn,
            "super" => TokenKind::KwSuper,
            "switch" => TokenKind::KwSwitch,
            "this" => TokenKind::KwThis,
            "throw" => TokenKind::KwThrow,
            "true" => TokenKind::KwTrue,
            "try" => TokenKind::KwTry,
            "typeof" => TokenKind::KwTypeOf,
            "use" => TokenKind::KwUse,
            "var" => TokenKind::KwVar,
            "void" => TokenKind::KwVoid,
            "while" => TokenKind::KwWhile,
            "with" => TokenKind::KwWith,
            "raw_bytecode" => TokenKind::KwRawBytecode,
            "rtqname" => TokenKind::KwRtqname,
            _ => TokenKind::Ident(AbcString::from_utf8(text)),
        };
        Ok(kind)
    }

    fn lex_u32_digits(
        &mut self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> Result<u32, DialectError> {
        let d_start = self.pos;
        while self.peek_byte().is_some_and(|c| c.is_ascii_digit()) {
            self.advance_char();
        }
        let s = &self.src[d_start..self.pos];
        s.parse::<u32>().map_err(|_| {
            self.syntax_err(
                start_pos,
                start_line,
                start_col,
                "u32 pool index",
                s,
                format!("invalid pool anchor index `{s}`"),
            )
        })
    }

    fn lex_backtick_ident(
        &mut self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> Result<TokenKind, DialectError> {
        self.advance_char(); // consume opening '`'
        let raw = self.lex_escaped_bytes(b'`', start_pos, start_line, start_col)?;
        Ok(TokenKind::BacktickIdent(AbcString::from_raw_bytes(&raw)))
    }

    fn lex_string(
        &mut self,
        quote: u8,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> Result<TokenKind, DialectError> {
        self.advance_char(); // consume opening quote
        let raw = self.lex_escaped_bytes(quote, start_pos, start_line, start_col)?;
        Ok(TokenKind::StringLit(AbcString::from_raw_bytes(&raw)))
    }

    fn lex_escaped_bytes(
        &mut self,
        delim: u8,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> Result<Vec<u8>, DialectError> {
        let mut buf = Vec::new();
        let mut utf8_tmp = [0u8; 4];
        loop {
            let Some(ch) = self.advance_char() else {
                return Err(self.syntax_err(
                    start_pos,
                    start_line,
                    start_col,
                    &(delim as char).to_string(),
                    "EOF",
                    "unterminated string or escaped identifier",
                ));
            };
            if ch as u32 == u32::from(delim) {
                return Ok(buf);
            }
            if ch == '\\' {
                let Some(esc) = self.advance_char() else {
                    return Err(self.syntax_err(
                        start_pos,
                        start_line,
                        start_col,
                        "escape sequence",
                        "EOF",
                        "unterminated escape sequence",
                    ));
                };
                match esc {
                    'n' => buf.push(b'\n'),
                    'r' => buf.push(b'\r'),
                    't' => buf.push(b'\t'),
                    'b' => buf.push(0x08),
                    'f' => buf.push(0x0C),
                    '0' => buf.push(0x00),
                    '\\' => buf.push(b'\\'),
                    '`' => buf.push(b'`'),
                    '"' => buf.push(b'"'),
                    '\'' => buf.push(b'\''),
                    'x' => {
                        let byte = self.read_hex_u32(2, start_pos, start_line, start_col)? as u8;
                        buf.push(byte);
                    }
                    'u' => {
                        if self.peek_byte() == Some(b'{') {
                            self.advance_char();
                            let h_start = self.pos;
                            while let Some(b) = self.peek_byte() {
                                if b == b'}' {
                                    break;
                                }
                                self.advance_char();
                            }
                            let hex = &self.src[h_start..self.pos];
                            if self.peek_byte() != Some(b'}') {
                                return Err(self.syntax_err(
                                    start_pos,
                                    start_line,
                                    start_col,
                                    "}",
                                    "EOF",
                                    "unterminated \\u{...} escape",
                                ));
                            }
                            self.advance_char();
                            let code = u32::from_str_radix(hex, 16).map_err(|_| {
                                self.syntax_err(
                                    start_pos,
                                    start_line,
                                    start_col,
                                    "hex unicode scalar",
                                    hex,
                                    format!("invalid unicode escape `\\u{{{hex}}}`"),
                                )
                            })?;
                            let c = char::from_u32(code).unwrap_or('\u{FFFD}');
                            buf.extend_from_slice(c.encode_utf8(&mut utf8_tmp).as_bytes());
                        } else {
                            let code = self.read_hex_u32(4, start_pos, start_line, start_col)?;
                            if (0xD800..=0xDBFF).contains(&code)
                                && self.peek_byte() == Some(b'\\')
                                && self.peek_byte_at(1) == Some(b'u')
                            {
                                // Check for paired low surrogate `\uXXXX`
                                let saved_pos = self.pos;
                                let saved_line = self.line;
                                let saved_col = self.col;
                                self.advance_char();
                                self.advance_char();
                                if let Ok(lo) = self.read_hex_u32(4, start_pos, start_line, start_col)
                                {
                                    if (0xDC00..=0xDFFF).contains(&lo) {
                                        let scalar = 0x1_0000 + (((code - 0xD800) << 10) | (lo - 0xDC00));
                                        let c = char::from_u32(scalar).unwrap_or('\u{FFFD}');
                                        buf.extend_from_slice(
                                            c.encode_utf8(&mut utf8_tmp).as_bytes(),
                                        );
                                        continue;
                                    }
                                }
                                self.pos = saved_pos;
                                self.line = saved_line;
                                self.col = saved_col;
                            }
                            if (0xD800..=0xDFFF).contains(&code) {
                                // Lone surrogate: encode exact 3-byte CESU-8
                                buf.push(0xE0 | ((code >> 12) as u8));
                                buf.push(0x80 | (((code >> 6) & 0x3F) as u8));
                                buf.push(0x80 | ((code & 0x3F) as u8));
                            } else {
                                let c = char::from_u32(code).unwrap_or('\u{FFFD}');
                                buf.extend_from_slice(c.encode_utf8(&mut utf8_tmp).as_bytes());
                            }
                        }
                    }
                    other => {
                        buf.extend_from_slice(other.encode_utf8(&mut utf8_tmp).as_bytes());
                    }
                }
            } else {
                buf.extend_from_slice(ch.encode_utf8(&mut utf8_tmp).as_bytes());
            }
        }
    }

    fn read_hex_u32(
        &mut self,
        count: usize,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> Result<u32, DialectError> {
        let mut val = 0u32;
        for _ in 0..count {
            let Some(c) = self.advance_char() else {
                return Err(self.syntax_err(
                    start_pos,
                    start_line,
                    start_col,
                    "hex digit",
                    "EOF",
                    "truncated hex escape sequence",
                ));
            };
            let Some(d) = c.to_digit(16) else {
                return Err(self.syntax_err(
                    start_pos,
                    start_line,
                    start_col,
                    "hex digit",
                    &c.to_string(),
                    format!("invalid hex digit `{c}` in escape sequence"),
                ));
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn lex_number(
        &mut self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> Result<TokenKind, DialectError> {
        let s = self.pos;
        if self.peek_byte() == Some(b'0')
            && matches!(self.peek_byte_at(1), Some(b'x' | b'X'))
        {
            self.advance_char();
            self.advance_char();
            let h_start = self.pos;
            while self.peek_byte().is_some_and(|c| c.is_ascii_hexdigit()) {
                self.advance_char();
            }
            let hex = &self.src[h_start..self.pos];
            if hex.is_empty() {
                return Err(self.syntax_err(
                    start_pos,
                    start_line,
                    start_col,
                    "hex digits",
                    "0x",
                    "empty hexadecimal literal",
                ));
            }
            if let Ok(v) = u64::from_str_radix(hex, 16) {
                return Ok(TokenKind::IntLit {
                    value: v,
                    is_hex: true,
                });
            }
            // Oversized hex literal -> parse as f64
            let mut acc = 0.0f64;
            for ch in hex.chars() {
                acc = acc * 16.0 + f64::from(ch.to_digit(16).unwrap_or(0));
            }
            return Ok(TokenKind::FloatLit(acc.to_bits()));
        }

        let mut is_float = false;
        while self.peek_byte().is_some_and(|c| c.is_ascii_digit()) {
            self.advance_char();
        }
        if self.peek_byte() == Some(b'.')
            && self.peek_byte_at(1).is_some_and(|c| c.is_ascii_digit())
        {
            is_float = true;
            self.advance_char();
            while self.peek_byte().is_some_and(|c| c.is_ascii_digit()) {
                self.advance_char();
            }
        }
        if matches!(self.peek_byte(), Some(b'e' | b'E')) {
            is_float = true;
            self.advance_char();
            if matches!(self.peek_byte(), Some(b'+' | b'-')) {
                self.advance_char();
            }
            while self.peek_byte().is_some_and(|c| c.is_ascii_digit()) {
                self.advance_char();
            }
        }

        let text = &self.src[s..self.pos];
        if is_float {
            let f = text.parse::<f64>().map_err(|_| {
                self.syntax_err(
                    start_pos,
                    start_line,
                    start_col,
                    "float literal",
                    text,
                    format!("invalid floating-point literal `{text}`"),
                )
            })?;
            Ok(TokenKind::FloatLit(f.to_bits()))
        } else if let Ok(v) = text.parse::<u64>() {
            Ok(TokenKind::IntLit {
                value: v,
                is_hex: false,
            })
        } else {
            let f = text.parse::<f64>().map_err(|_| {
                self.syntax_err(
                    start_pos,
                    start_line,
                    start_col,
                    "number literal",
                    text,
                    format!("invalid numeric literal `{text}`"),
                )
            })?;
            Ok(TokenKind::FloatLit(f.to_bits()))
        }
    }

    fn lex_regexp(
        &mut self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> Result<TokenKind, DialectError> {
        self.advance_char(); // consume '/'
        let p_start = self.pos;
        let mut in_class = false;
        let mut closed = false;
        while let Some(c) = self.advance_char() {
            match c {
                '\\' => {
                    self.advance_char();
                }
                '[' => in_class = true,
                ']' => in_class = false,
                '/' if !in_class => {
                    closed = true;
                    break;
                }
                '\n' => break,
                _ => {}
            }
        }
        if !closed {
            return Err(self.syntax_err(
                start_pos,
                start_line,
                start_col,
                "/",
                "newline or EOF",
                "unterminated regular expression literal",
            ));
        }
        let pattern = &self.src[p_start..self.pos - 1];
        let f_start = self.pos;
        while self
            .peek_byte()
            .is_some_and(|c| c.is_ascii_alphabetic())
        {
            self.advance_char();
        }
        let flags = &self.src[f_start..self.pos];
        Ok(TokenKind::RegExpLit {
            pattern: AbcString::from_utf8(pattern),
            flags: AbcString::from_utf8(flags),
        })
    }
}

fn is_lex_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || c == '$' || (!c.is_ascii() && c.is_alphabetic())
}

fn is_lex_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '$' || (!c.is_ascii() && c.is_alphanumeric())
}

fn token_ends_expr(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Ident(_)
            | TokenKind::BacktickIdent(_)
            | TokenKind::IntLit { .. }
            | TokenKind::FloatLit(_)
            | TokenKind::StringLit(_)
            | TokenKind::RegExpLit { .. }
            | TokenKind::NsAnchor(_)
            | TokenKind::MnAnchor(_)
            | TokenKind::KwThis
            | TokenKind::KwSuper
            | TokenKind::KwTrue
            | TokenKind::KwFalse
            | TokenKind::KwNull
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::PlusPlus
            | TokenKind::MinusMinus
    )
}
