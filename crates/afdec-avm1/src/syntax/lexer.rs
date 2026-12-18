//! Zero-dependency `Afdec-AS2` lexer supporting lossless `\xXX` / `\uXXXX` strings,
//! backtick identifiers, `@fn2` / `@reg` anchors, and all ActionScript 1/2 tokens.

use crate::error::As2DialectError;
use crate::string::Avm1String;
use afdec_core::{ByteSpan, SourceSpan};
use afdec_swf::SwfCodepage;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum As2TokenKind {
    Ident(Avm1String),
    BacktickIdent(Avm1String),
    StringLit(Avm1String),
    IntLit(i64),
    FloatLit(u64), // f64 bits
    AtFn2,
    AtReg,
    // Delimiters
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Colon,
    Dot,
    Question,
    // Operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusPlus,
    MinusMinus,
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    PercentAssign,
    AmpAssign,
    PipeAssign,
    CaretAssign,
    ShlAssign,
    ShrAssign,
    UShrAssign,
    AmpAmpAssign,
    PipePipeAssign,
    EqEq,
    NotEq,
    StrictEq,
    StrictNotEq,
    Lt,
    Le,
    Gt,
    Ge,
    Bang,
    Tilde,
    Amp,
    Pipe,
    Caret,
    AmpAmp,
    PipePipe,
    Shl,
    Shr,
    UShr,
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct As2Token {
    pub kind: As2TokenKind,
    pub span: SourceSpan,
    pub line: u32,
    pub column: u32,
    pub had_newline_before: bool,
}

pub fn tokenize_as2(src: &str) -> Result<Vec<As2Token>, As2DialectError> {
    tokenize_as2_with_codepage(src, SwfCodepage::Utf8)
}

pub fn tokenize_as2_with_codepage(
    src: &str,
    codepage: SwfCodepage,
) -> Result<Vec<As2Token>, As2DialectError> {
    let mut lex = Lexer::new(src, codepage);
    lex.tokenize_all()
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    col: u32,
    codepage: SwfCodepage,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str, codepage: SwfCodepage) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
            codepage,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, delta: usize) -> Option<u8> {
        self.bytes.get(self.pos + delta).copied()
    }

    fn advance_byte(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else if (b & 0xC0) != 0x80 {
            // Only advance 1-based Unicode character column on UTF-8 scalar lead bytes!
            self.col += 1;
        }
        Some(b)
    }

    fn syntax_err(
        &self,
        start: usize,
        line: u32,
        col: u32,
        expected: &str,
        found: &str,
        msg: impl Into<String>,
    ) -> As2DialectError {
        As2DialectError::Syntax {
            line,
            column: col,
            span: SourceSpan::new(line, col, self.line, self.col)
                .with_byte_range(ByteSpan::new(start as u32, self.pos as u32)),
            expected: expected.to_owned(),
            found: found.to_owned(),
            message: format!("{} (at byte {})", msg.into(), start),
        }
    }

    fn skip_ws_and_comments(&mut self) -> Result<bool, As2DialectError> {
        let mut saw_newline = false;
        loop {
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    if matches!(b, b'\r' | b'\n') {
                        saw_newline = true;
                    }
                    self.advance_byte();
                } else if b == 0xEF
                    && self.peek_at(1) == Some(0xBB)
                    && self.peek_at(2) == Some(0xBF)
                {
                    // Skip UTF-8 BOM (U+FEFF)
                    self.pos += 3;
                    self.col += 1;
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/') {
                while let Some(b) = self.advance_byte() {
                    if b == b'\n' {
                        saw_newline = true;
                        break;
                    }
                    if b == b'\r' {
                        saw_newline = true;
                    }
                }
                continue;
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'*') {
                let start = self.pos;
                let line = self.line;
                let col = self.col;
                self.advance_byte();
                self.advance_byte();
                let mut closed = false;
                while self.pos < self.bytes.len() {
                    if self.peek() == Some(b'*') && self.peek_at(1) == Some(b'/') {
                        self.advance_byte();
                        self.advance_byte();
                        closed = true;
                        break;
                    }
                    if let Some(ch) = self.advance_byte() {
                        if matches!(ch, b'\r' | b'\n') {
                            saw_newline = true;
                        }
                    }
                }
                if !closed {
                    return Err(self.syntax_err(
                        start,
                        line,
                        col,
                        "*/",
                        "EOF",
                        "unterminated block comment",
                    ));
                }
                continue;
            }
            break;
        }
        Ok(saw_newline)
    }

    fn tokenize_all(&mut self) -> Result<Vec<As2Token>, As2DialectError> {
        let mut out = Vec::new();
        loop {
            let had_newline_before = self.skip_ws_and_comments()?;
            let start = self.pos;
            let line = self.line;
            let col = self.col;
            let Some(b) = self.peek() else {
                out.push(As2Token {
                    kind: As2TokenKind::Eof,
                    span: SourceSpan::new(line, col, line, col)
                        .with_byte_range(ByteSpan::new(start as u32, start as u32)),
                    line,
                    column: col,
                    had_newline_before,
                });
                break;
            };

            let kind = match b {
                b'(' => {
                    self.advance_byte();
                    As2TokenKind::LParen
                }
                b')' => {
                    self.advance_byte();
                    As2TokenKind::RParen
                }
                b'{' => {
                    self.advance_byte();
                    As2TokenKind::LBrace
                }
                b'}' => {
                    self.advance_byte();
                    As2TokenKind::RBrace
                }
                b'[' => {
                    self.advance_byte();
                    As2TokenKind::LBracket
                }
                b']' => {
                    self.advance_byte();
                    As2TokenKind::RBracket
                }
                b';' => {
                    self.advance_byte();
                    As2TokenKind::Semi
                }
                b',' => {
                    self.advance_byte();
                    As2TokenKind::Comma
                }
                b':' => {
                    self.advance_byte();
                    As2TokenKind::Colon
                }
                b'?' => {
                    self.advance_byte();
                    As2TokenKind::Question
                }
                b'~' => {
                    self.advance_byte();
                    As2TokenKind::Tilde
                }
                b'.' => {
                    if self.peek_at(1).is_some_and(|c| c.is_ascii_digit()) {
                        self.lex_number(start, line, col)?
                    } else {
                        self.advance_byte();
                        As2TokenKind::Dot
                    }
                }
                b'"' | b'\'' => {
                    let s = self.lex_quoted(b, start, line, col)?;
                    As2TokenKind::StringLit(s)
                }
                b'`' => {
                    let s = self.lex_quoted(b'`', start, line, col)?;
                    As2TokenKind::BacktickIdent(s)
                }
                b'@' => {
                    self.advance_byte();
                    let id_start = self.pos;
                    while let Some(c) = self.peek() {
                        if c.is_ascii_alphanumeric() || c == b'_' {
                            self.advance_byte();
                        } else {
                            break;
                        }
                    }
                    let tag = &self.src[id_start..self.pos];
                    match tag {
                        "fn2" => As2TokenKind::AtFn2,
                        "reg" => As2TokenKind::AtReg,
                        other => {
                            return Err(self.syntax_err(
                                start,
                                line,
                                col,
                                "@fn2 or @reg",
                                &format!("@{other}"),
                                format!("unknown Afdec-AS2 directive `@{other}`"),
                            ));
                        }
                    }
                }
                b'+' => {
                    self.advance_byte();
                    match self.peek() {
                        Some(b'+') => {
                            self.advance_byte();
                            As2TokenKind::PlusPlus
                        }
                        Some(b'=') => {
                            self.advance_byte();
                            As2TokenKind::PlusAssign
                        }
                        _ => As2TokenKind::Plus,
                    }
                }
                b'-' => {
                    self.advance_byte();
                    match self.peek() {
                        Some(b'-') => {
                            self.advance_byte();
                            As2TokenKind::MinusMinus
                        }
                        Some(b'=') => {
                            self.advance_byte();
                            As2TokenKind::MinusAssign
                        }
                        _ => As2TokenKind::Minus,
                    }
                }
                b'*' => {
                    self.advance_byte();
                    if self.peek() == Some(b'=') {
                        self.advance_byte();
                        As2TokenKind::StarAssign
                    } else {
                        As2TokenKind::Star
                    }
                }
                b'/' => {
                    self.advance_byte();
                    if self.peek() == Some(b'=') {
                        self.advance_byte();
                        As2TokenKind::SlashAssign
                    } else {
                        As2TokenKind::Slash
                    }
                }
                b'%' => {
                    self.advance_byte();
                    if self.peek() == Some(b'=') {
                        self.advance_byte();
                        As2TokenKind::PercentAssign
                    } else {
                        As2TokenKind::Percent
                    }
                }
                b'=' => {
                    self.advance_byte();
                    if self.peek() == Some(b'=') {
                        self.advance_byte();
                        if self.peek() == Some(b'=') {
                            self.advance_byte();
                            As2TokenKind::StrictEq
                        } else {
                            As2TokenKind::EqEq
                        }
                    } else {
                        As2TokenKind::Assign
                    }
                }
                b'!' => {
                    self.advance_byte();
                    if self.peek() == Some(b'=') {
                        self.advance_byte();
                        if self.peek() == Some(b'=') {
                            self.advance_byte();
                            As2TokenKind::StrictNotEq
                        } else {
                            As2TokenKind::NotEq
                        }
                    } else {
                        As2TokenKind::Bang
                    }
                }
                b'<' => {
                    self.advance_byte();
                    match self.peek() {
                        Some(b'=') => {
                            self.advance_byte();
                            As2TokenKind::Le
                        }
                        Some(b'<') => {
                            self.advance_byte();
                            if self.peek() == Some(b'=') {
                                self.advance_byte();
                                As2TokenKind::ShlAssign
                            } else {
                                As2TokenKind::Shl
                            }
                        }
                        _ => As2TokenKind::Lt,
                    }
                }
                b'>' => {
                    self.advance_byte();
                    match self.peek() {
                        Some(b'=') => {
                            self.advance_byte();
                            As2TokenKind::Ge
                        }
                        Some(b'>') => {
                            self.advance_byte();
                            match self.peek() {
                                Some(b'>') => {
                                    self.advance_byte();
                                    if self.peek() == Some(b'=') {
                                        self.advance_byte();
                                        As2TokenKind::UShrAssign
                                    } else {
                                        As2TokenKind::UShr
                                    }
                                }
                                Some(b'=') => {
                                    self.advance_byte();
                                    As2TokenKind::ShrAssign
                                }
                                _ => As2TokenKind::Shr,
                            }
                        }
                        _ => As2TokenKind::Gt,
                    }
                }
                b'&' => {
                    self.advance_byte();
                    match self.peek() {
                        Some(b'&') => {
                            self.advance_byte();
                            if self.peek() == Some(b'=') {
                                self.advance_byte();
                                As2TokenKind::AmpAmpAssign
                            } else {
                                As2TokenKind::AmpAmp
                            }
                        }
                        Some(b'=') => {
                            self.advance_byte();
                            As2TokenKind::AmpAssign
                        }
                        _ => As2TokenKind::Amp,
                    }
                }
                b'|' => {
                    self.advance_byte();
                    match self.peek() {
                        Some(b'|') => {
                            self.advance_byte();
                            if self.peek() == Some(b'=') {
                                self.advance_byte();
                                As2TokenKind::PipePipeAssign
                            } else {
                                As2TokenKind::PipePipe
                            }
                        }
                        Some(b'=') => {
                            self.advance_byte();
                            As2TokenKind::PipeAssign
                        }
                        _ => As2TokenKind::Pipe,
                    }
                }
                b'^' => {
                    self.advance_byte();
                    if self.peek() == Some(b'=') {
                        self.advance_byte();
                        As2TokenKind::CaretAssign
                    } else {
                        As2TokenKind::Caret
                    }
                }
                b'0'..=b'9' => self.lex_number(start, line, col)?,
                c if c.is_ascii_alphabetic() || c == b'_' || c == b'$' => {
                    let s = self.lex_ident();
                    As2TokenKind::Ident(self.encode_ident_str(s))
                }
                c if c >= 0x80 => {
                    let ch = self.src[self.pos..].chars().next().unwrap_or('\0');
                    if is_unicode_as2_ident_char(ch) {
                        let s = self.lex_ident();
                        As2TokenKind::Ident(self.encode_ident_str(s))
                    } else {
                        let len = ch.len_utf8().max(1);
                        self.pos += len;
                        self.col += 1;
                        return Err(self.syntax_err(
                            start,
                            line,
                            col,
                            "valid Afdec-AS2 token",
                            &format!("U+{:04X}", ch as u32),
                            format!("unexpected Unicode character `{ch}`"),
                        ));
                    }
                }
                other => {
                    return Err(self.syntax_err(
                        start,
                        line,
                        col,
                        "valid Afdec-AS2 token",
                        &format!("0x{other:02X}"),
                        format!("unexpected character `{}`", other as char),
                    ));
                }
            };

            out.push(As2Token {
                kind,
                span: SourceSpan::new(line, col, self.line, self.col)
                    .with_byte_range(ByteSpan::new(start as u32, self.pos as u32)),
                line,
                column: col,
                had_newline_before,
            });
        }
        Ok(out)
    }

    fn lex_ident(&mut self) -> &'a str {
        let start = self.pos;
        while let Some(ch) = self.src[self.pos..].chars().next() {
            if ch.is_ascii_alphanumeric()
                || ch == '_'
                || ch == '$'
                || is_unicode_as2_ident_char(ch)
            {
                let len = ch.len_utf8();
                self.pos += len;
                self.col += 1;
            } else {
                break;
            }
        }
        &self.src[start..self.pos]
    }

    fn encode_ident_str(&self, s: &str) -> Avm1String {
        if self.codepage != SwfCodepage::Utf8 && !s.is_ascii() {
            if let Some(raw) = self.codepage.encode_str(s) {
                return Avm1String::from_raw_bytes(&raw);
            }
        }
        Avm1String::from_utf8(s)
    }

    fn append_char_encoded(&self, ch: char, out: &mut Vec<u8>) {
        if ch.is_ascii() {
            out.push(ch as u8);
            return;
        }
        if self.codepage != SwfCodepage::Utf8 {
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            if let Some(raw) = self.codepage.encode_str(s) {
                out.extend_from_slice(&raw);
                return;
            }
        }
        let mut buf = [0u8; 4];
        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
    }

    fn lex_number(
        &mut self,
        start: usize,
        line: u32,
        col: u32,
    ) -> Result<As2TokenKind, As2DialectError> {
        if self.peek() == Some(b'0')
            && matches!(self.peek_at(1), Some(b'x' | b'X'))
        {
            self.advance_byte();
            self.advance_byte();
            let hex_start = self.pos;
            while let Some(c) = self.peek() {
                if c.is_ascii_hexdigit() {
                    self.advance_byte();
                } else {
                    break;
                }
            }
            let hex_str = &self.src[hex_start..self.pos];
            if hex_str.is_empty() {
                return Err(self.syntax_err(
                    start,
                    line,
                    col,
                    "hex digits",
                    "0x",
                    "invalid hexadecimal literal",
                ));
            }
            let val = i64::from_str_radix(hex_str, 16).map_err(|_| {
                self.syntax_err(
                    start,
                    line,
                    col,
                    "64-bit hex integer",
                    hex_str,
                    "hex literal overflow",
                )
            })?;
            return Ok(As2TokenKind::IntLit(val));
        }

        let mut is_float = false;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.advance_byte();
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.advance_byte();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    self.advance_byte();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.advance_byte();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.advance_byte();
            }
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    self.advance_byte();
                } else {
                    break;
                }
            }
        }

        let raw = &self.src[start..self.pos];
        if is_float {
            let v: f64 = raw.parse().map_err(|_| {
                self.syntax_err(start, line, col, "float literal", raw, "invalid float literal")
            })?;
            Ok(As2TokenKind::FloatLit(v.to_bits()))
        } else if let Ok(v) = raw.parse::<i64>() {
            Ok(As2TokenKind::IntLit(v))
        } else {
            let v: f64 = raw.parse().map_err(|_| {
                self.syntax_err(start, line, col, "number literal", raw, "invalid number literal")
            })?;
            Ok(As2TokenKind::FloatLit(v.to_bits()))
        }
    }

    fn lex_quoted(
        &mut self,
        quote: u8,
        start: usize,
        line: u32,
        col: u32,
    ) -> Result<Avm1String, As2DialectError> {
        self.advance_byte(); // opening quote
        let mut out: Vec<u8> = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b >= 0x80 {
                let ch = self.src[self.pos..].chars().next().unwrap_or('\u{FFFD}');
                let len = ch.len_utf8();
                for _ in 0..len {
                    self.advance_byte();
                }
                self.append_char_encoded(ch, &mut out);
                continue;
            }
            self.advance_byte();
            if b == quote {
                return Ok(Avm1String::from_raw_bytes(&out));
            }
            if b == b'\\' {
                let esc = self.advance_byte().ok_or_else(|| {
                    self.syntax_err(start, line, col, "escape char", "EOF", "unterminated escape")
                })?;
                match esc {
                    b'\\' => out.push(b'\\'),
                    b'"' => out.push(b'"'),
                    b'\'' => out.push(b'\''),
                    b'`' => out.push(b'`'),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'v' => out.push(0x0B),
                    b'0' => out.push(0),
                    b'x' => {
                        let h1 = self.advance_byte();
                        let h2 = self.advance_byte();
                        let hex = match (h1, h2) {
                            (Some(a), Some(b)) => [a, b],
                            _ => {
                                return Err(self.syntax_err(
                                    start,
                                    line,
                                    col,
                                    "2 hex digits",
                                    "EOF",
                                    "truncated \\xXX escape",
                                ));
                            }
                        };
                        let s = std::str::from_utf8(&hex).map_err(|_| {
                            self.syntax_err(start, line, col, "hex", "non-ascii", "invalid \\xXX")
                        })?;
                        let byte = u8::from_str_radix(s, 16).map_err(|_| {
                            self.syntax_err(start, line, col, "hex", s, "invalid \\xXX hex escape")
                        })?;
                        out.push(byte);
                    }
                    b'u' => {
                        let code = self.read_unicode_escape_code(start, line, col)?;
                        let resolved_char = if (0xD800..=0xDBFF).contains(&code)
                            && self.peek() == Some(b'\\')
                            && self.peek_at(1) == Some(b'u')
                            && self.peek_at(2) != Some(b'{')
                        {
                            let saved_pos = self.pos;
                            let saved_line = self.line;
                            let saved_col = self.col;
                            self.advance_byte();
                            self.advance_byte();
                            if let Ok(lo) = self.read_unicode_escape_code(start, line, col) {
                                if (0xDC00..=0xDFFF).contains(&lo) {
                                    let combined =
                                        0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                                    char::from_u32(combined)
                                } else {
                                    self.pos = saved_pos;
                                    self.line = saved_line;
                                    self.col = saved_col;
                                    None
                                }
                            } else {
                                self.pos = saved_pos;
                                self.line = saved_line;
                                self.col = saved_col;
                                None
                            }
                        } else {
                            char::from_u32(code)
                        };
                        if let Some(ch) = resolved_char {
                            self.append_char_encoded(ch, &mut out);
                        } else {
                            return Err(self.syntax_err(
                                start,
                                line,
                                col,
                                "valid Unicode scalar",
                                &format!("{code:#x}"),
                                "invalid Unicode escape",
                            ));
                        }
                    }
                    other => out.push(other),
                }
            } else {
                out.push(b);
            }
        }
        Err(self.syntax_err(
            start,
            line,
            col,
            &(quote as char).to_string(),
            "EOF",
            "unterminated string or backtick identifier",
        ))
    }

    fn read_unicode_escape_code(
        &mut self,
        start: usize,
        line: u32,
        col: u32,
    ) -> Result<u32, As2DialectError> {
        if self.peek() == Some(b'{') {
            self.advance_byte();
            let hstart = self.pos;
            while let Some(c) = self.peek() {
                if c == b'}' {
                    break;
                }
                self.advance_byte();
            }
            let hs = &self.src[hstart..self.pos];
            if self.advance_byte() != Some(b'}') {
                return Err(self.syntax_err(
                    start,
                    line,
                    col,
                    "}",
                    "EOF",
                    "unterminated \\u{...} escape",
                ));
            }
            u32::from_str_radix(hs, 16)
                .map_err(|_| self.syntax_err(start, line, col, "hex", hs, "invalid \\u{...}"))
        } else {
            let mut h = [0u8; 4];
            for slot in &mut h {
                *slot = self.advance_byte().ok_or_else(|| {
                    self.syntax_err(
                        start,
                        line,
                        col,
                        "4 hex digits",
                        "EOF",
                        "truncated \\uXXXX escape",
                    )
                })?;
            }
            let hs = std::str::from_utf8(&h)
                .map_err(|_| self.syntax_err(start, line, col, "hex", "bad", "invalid \\uXXXX"))?;
            u32::from_str_radix(hs, 16)
                .map_err(|_| self.syntax_err(start, line, col, "hex", hs, "invalid \\uXXXX"))
        }
    }
}

/// Returns `true` if `ch` is a non-ASCII Unicode alphabetic identifier character permitted
/// in bare `Afdec-AS2` identifiers (e.g. UTF-8 Chinese/CJK variable and method names).
#[inline]
pub(crate) fn is_unicode_as2_ident_char(ch: char) -> bool {
    !ch.is_ascii()
        && ch.is_alphabetic()
        && !matches!(
            ch as u32,
            0x0080..=0x009F | 0x200B..=0x200F | 0x2028..=0x202E | 0xFEFF
        )
}
