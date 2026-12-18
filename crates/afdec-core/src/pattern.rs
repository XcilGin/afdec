//! Bounded, zero-ReDoS Unicode text and Thompson-NFA regex matcher with exact UTF-8 byte spans.
//!
//! Shared across `afdec-graph`, `afdec-engine`, `afdec-proto`, and `afdec-daemon` so search,
//! impact slicing, and URI/outline filtering share identical semantics and zero UTF-8 boundary bugs.

/// Maximum parenthesis nesting depth permitted in a regex query (prevents parser stack overflow).
pub const MAX_REGEX_GROUP_DEPTH: usize = 128;

/// Maximum compiled NFA state budget (prevents pathological memory/time blowup).
pub const MAX_NFA_STATES: usize = 8192;

/// Exact UTF-8 byte span `[byte_start, byte_end)` and lexical relevance score (`1..=100`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchSpan {
    /// 0-based inclusive UTF-8 byte offset in the haystack (guaranteed char boundary).
    pub byte_start: usize,
    /// 0-based exclusive UTF-8 byte offset in the haystack (guaranteed char boundary).
    pub byte_end: usize,
    /// Lexical relevance score (`100` exact, `95` qualified tail exact, `88` boundary prefix, `82` prefix, `65` substring).
    pub score: u32,
}

/// Compiled case-insensitive literal or bounded Thompson-NFA regex matcher.
#[derive(Debug, Clone)]
pub enum TextMatcher {
    Literal {
        needle_folded: Vec<char>,
    },
    Regex {
        nfa: Vec<NfaState>,
        start: usize,
    },
}

#[derive(Debug, Clone)]
pub enum NfaState {
    Match,
    Atom { kind: AtomKind, out: usize },
    Assert { kind: AssertKind, out: usize },
    Split { out1: usize, out2: usize },
    Jump { out: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssertKind {
    /// `^`: start of string or immediately after `\n`.
    StartOfLineOrInput,
    /// `$`: end of string or immediately before `\n`.
    EndOfLineOrInput,
    /// `\b`: transition between word char and non-word char.
    WordBoundary,
    /// `\B`: non-word-boundary.
    NotWordBoundary,
}

#[derive(Debug, Clone)]
pub enum AtomKind {
    Any,
    Literal(char),
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
    Class { negated: bool, items: Vec<ClassItem> },
}

#[derive(Debug, Clone)]
pub enum ClassItem {
    Single(char),
    Range(char, char),
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
}

enum RegexNode {
    Empty,
    Atom(AtomKind),
    Assert(AssertKind),
    Concat(Vec<RegexNode>),
    Alt(Vec<RegexNode>),
    Repeat {
        inner: Box<RegexNode>,
        quant: Quantifier,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Quantifier {
    ZeroOrOne,
    ZeroOrMore,
    OneOrMore,
}

/// Folds a single Unicode scalar to its primary lowercase scalar (1:1 char mapping so char offsets
/// map losslessly back to exact UTF-8 byte spans in the original haystack).
#[inline]
pub fn fold_char_unicode(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        c.to_lowercase().next().unwrap_or(c)
    }
}

#[inline]
fn is_word_char(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric() || c == '_' || c == '$'
    } else {
        c.is_alphanumeric()
    }
}

#[inline]
fn is_space_char(c: char) -> bool {
    c.is_whitespace()
}

impl TextMatcher {
    /// Compiles a case-insensitive literal matcher or bounded Thompson-NFA regex matcher.
    pub fn new(query: &str, is_regex: bool) -> Result<Self, String> {
        if !is_regex {
            return Ok(Self::Literal {
                needle_folded: query.chars().map(fold_char_unicode).collect(),
            });
        }
        if query.is_empty() {
            return Ok(Self::Literal {
                needle_folded: Vec::new(),
            });
        }

        let chars: Vec<char> = query.chars().collect();
        let mut parser = RegexParser {
            chars: &chars,
            pos: 0,
            depth: 0,
        };
        let ast = parser.parse_alt(false)?;
        if parser.pos != chars.len() {
            return Err("unexpected trailing token in regex".to_owned());
        }

        let mut compiler = NfaCompiler { states: Vec::new() };
        let accept = compiler.push(NfaState::Match);
        let start = compiler.compile(&ast, accept)?;
        if compiler.states.len() > MAX_NFA_STATES {
            return Err(format!(
                "regex exceeds maximum NFA state budget ({MAX_NFA_STATES})"
            ));
        }

        Ok(Self::Regex {
            nfa: compiler.states,
            start,
        })
    }

    /// Returns the relevance score (`1..=100`) if `haystack` matches, or `None` if no match.
    #[inline]
    pub fn match_score(&self, haystack: &str) -> Option<u32> {
        self.find_match(haystack).map(|m| m.score)
    }

    /// Finds the best/first match in `haystack`, returning exact UTF-8 `[byte_start, byte_end)` and lexical `score`.
    pub fn find_match(&self, haystack: &str) -> Option<MatchSpan> {
        match self {
            Self::Literal { needle_folded } => find_literal_match(haystack, needle_folded),
            Self::Regex { nfa, start } => find_regex_match(haystack, nfa, *start),
        }
    }
}

fn score_span(haystack: &str, byte_start: usize, byte_end: usize) -> u32 {
    if byte_start == 0 && byte_end == haystack.len() {
        return 100;
    }
    if byte_start == 0 {
        return 88;
    }
    let prefix = &haystack[..byte_start];
    let prev_char = prefix.chars().next_back();
    let is_qual_sep = matches!(prev_char, Some('.' | ':' | '#' | '/'));
    if byte_end == haystack.len() && is_qual_sep {
        // Qualified tail exact match, e.g. "Hero" matching "com.game.Hero" or "Hero#die" -> "die"
        return 95;
    }
    let is_word_sep = is_qual_sep
        || matches!(prev_char, Some('_' | '-' | ' ' | '\t' | '\n' | '(' | '[' | '<' | '"' | '\''));
    if is_word_sep {
        return 86;
    }
    // Check camelCase boundary (`prev` lowercase ASCII, `cur` uppercase ASCII)
    if let (Some(p), Some(cur)) = (prev_char, haystack[byte_start..].chars().next()) {
        if p.is_lowercase() && cur.is_uppercase() {
            return 78;
        }
    }
    65
}

fn find_literal_match(haystack: &str, needle: &[char]) -> Option<MatchSpan> {
    if needle.is_empty() {
        return Some(MatchSpan {
            byte_start: 0,
            byte_end: 0,
            score: 50,
        });
    }
    // Fast ASCII path when both needle and haystack are pure ASCII
    if haystack.is_ascii() && needle.iter().all(char::is_ascii) {
        let hb = haystack.as_bytes();
        let nlen = needle.len();
        if hb.len() < nlen {
            return None;
        }
        let first = needle[0] as u8;
        let mut best: Option<MatchSpan> = None;
        for i in 0..=(hb.len() - nlen) {
            if hb[i].to_ascii_lowercase() != first {
                continue;
            }
            let mut ok = true;
            for j in 1..nlen {
                if hb[i + j].to_ascii_lowercase() != (needle[j] as u8) {
                    ok = false;
                    break;
                }
            }
            if ok {
                let sc = score_span(haystack, i, i + nlen);
                if sc == 100 {
                    return Some(MatchSpan {
                        byte_start: i,
                        byte_end: i + nlen,
                        score: 100,
                    });
                }
                if best.map_or(true, |b| sc > b.score) {
                    best = Some(MatchSpan {
                        byte_start: i,
                        byte_end: i + nlen,
                        score: sc,
                    });
                }
            }
        }
        return best;
    }

    // Full Unicode char-boundary-exact scan
    let mut offsets: Vec<(usize, char)> = Vec::with_capacity(haystack.len().min(256));
    for (b_idx, ch) in haystack.char_indices() {
        offsets.push((b_idx, fold_char_unicode(ch)));
    }
    let nlen = needle.len();
    if offsets.len() < nlen {
        return None;
    }
    let mut best: Option<MatchSpan> = None;
    for i in 0..=(offsets.len() - nlen) {
        if offsets[i].1 != needle[0] {
            continue;
        }
        let mut ok = true;
        for j in 1..nlen {
            if offsets[i + j].1 != needle[j] {
                ok = false;
                break;
            }
        }
        if ok {
            let byte_start = offsets[i].0;
            let byte_end = if i + nlen < offsets.len() {
                offsets[i + nlen].0
            } else {
                haystack.len()
            };
            let sc = score_span(haystack, byte_start, byte_end);
            if sc == 100 {
                return Some(MatchSpan {
                    byte_start,
                    byte_end,
                    score: 100,
                });
            }
            if best.map_or(true, |b| sc > b.score) {
                best = Some(MatchSpan {
                    byte_start,
                    byte_end,
                    score: sc,
                });
            }
        }
    }
    best
}

fn find_regex_match(haystack: &str, nfa: &[NfaState], start: usize) -> Option<MatchSpan> {
    let mut chars_folded: Vec<char> = Vec::with_capacity(haystack.len().min(256));
    let mut byte_offsets: Vec<usize> = Vec::with_capacity(haystack.len().min(256) + 1);
    for (b_idx, ch) in haystack.char_indices() {
        byte_offsets.push(b_idx);
        chars_folded.push(fold_char_unicode(ch));
    }
    byte_offsets.push(haystack.len());

    let mut scratch = NfaScratch::new(nfa.len());
    for start_pos in 0..=chars_folded.len() {
        if let Some(end_pos) = run_nfa_longest(nfa, start, &chars_folded, start_pos, &mut scratch) {
            let byte_start = byte_offsets[start_pos];
            let byte_end = byte_offsets[end_pos];
            let score = score_span(haystack, byte_start, byte_end);
            return Some(MatchSpan {
                byte_start,
                byte_end,
                score,
            });
        }
    }
    None
}

struct RegexParser<'a> {
    chars: &'a [char],
    pos: usize,
    depth: usize,
}

impl<'a> RegexParser<'a> {
    fn parse_alt(&mut self, in_group: bool) -> Result<RegexNode, String> {
        let mut branches = Vec::new();
        branches.push(self.parse_concat(in_group)?);
        while self.pos < self.chars.len() && self.chars[self.pos] == '|' {
            self.pos += 1;
            branches.push(self.parse_concat(in_group)?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap_or(RegexNode::Empty))
        } else {
            Ok(RegexNode::Alt(branches))
        }
    }

    fn parse_concat(&mut self, in_group: bool) -> Result<RegexNode, String> {
        let mut items = Vec::new();
        while self.pos < self.chars.len() {
            let ch = self.chars[self.pos];
            if ch == '|' || (in_group && ch == ')') {
                break;
            }
            if !in_group && ch == ')' {
                return Err("unmatched `)` in regex".to_owned());
            }
            let base = self.parse_primary()?;
            let node = self.parse_quantifier(base)?;
            items.push(node);
        }
        match items.len() {
            0 => Ok(RegexNode::Empty),
            1 => Ok(items.pop().unwrap_or(RegexNode::Empty)),
            _ => Ok(RegexNode::Concat(items)),
        }
    }

    fn parse_hex_escape(&mut self, digits: usize) -> Result<char, String> {
        if self.pos + digits > self.chars.len() {
            return Err("truncated hex escape in regex".to_owned());
        }
        let mut val = 0u32;
        for _ in 0..digits {
            let d = self.chars[self.pos]
                .to_digit(16)
                .ok_or_else(|| "invalid hex digit in regex escape".to_owned())?;
            self.pos += 1;
            val = (val << 4) | d;
        }
        char::from_u32(val).ok_or_else(|| "invalid Unicode scalar in regex escape".to_owned())
    }

    fn parse_braced_unicode_escape(&mut self) -> Result<char, String> {
        self.pos += 1; // skip '{'
        let start = self.pos;
        while self.pos < self.chars.len() && self.chars[self.pos] != '}' {
            self.pos += 1;
        }
        if self.pos >= self.chars.len() || self.pos == start {
            return Err("unterminated or empty \\u{...} escape in regex".to_owned());
        }
        let mut val = 0u32;
        for &c in &self.chars[start..self.pos] {
            let d = c
                .to_digit(16)
                .ok_or_else(|| "invalid hex digit in \\u{...} regex escape".to_owned())?;
            val = val
                .checked_mul(16)
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| "overflow in \\u{...} regex escape".to_owned())?;
        }
        self.pos += 1; // skip '}'
        char::from_u32(val).ok_or_else(|| "invalid Unicode scalar in \\u{...}".to_owned())
    }

    fn parse_escaped_char_or_class(&mut self) -> Result<ClassItem, String> {
        if self.pos >= self.chars.len() {
            return Err("trailing backslash in regex".to_owned());
        }
        let esc = self.chars[self.pos];
        self.pos += 1;
        let item = match esc {
            'd' => ClassItem::Digit,
            'D' => ClassItem::NotDigit,
            'w' => ClassItem::Word,
            'W' => ClassItem::NotWord,
            's' => ClassItem::Space,
            'S' => ClassItem::NotSpace,
            'n' => ClassItem::Single('\n'),
            'r' => ClassItem::Single('\r'),
            't' => ClassItem::Single('\t'),
            'f' => ClassItem::Single('\x0C'),
            '0' => ClassItem::Single('\0'),
            'x' => ClassItem::Single(fold_char_unicode(self.parse_hex_escape(2)?)),
            'u' => {
                let c = if self.pos < self.chars.len() && self.chars[self.pos] == '{' {
                    self.parse_braced_unicode_escape()?
                } else {
                    self.parse_hex_escape(4)?
                };
                ClassItem::Single(fold_char_unicode(c))
            }
            other => ClassItem::Single(fold_char_unicode(other)),
        };
        Ok(item)
    }

    fn parse_primary(&mut self) -> Result<RegexNode, String> {
        let ch = self.chars[self.pos];
        match ch {
            '^' => {
                self.pos += 1;
                Ok(RegexNode::Assert(AssertKind::StartOfLineOrInput))
            }
            '$' => {
                self.pos += 1;
                Ok(RegexNode::Assert(AssertKind::EndOfLineOrInput))
            }
            '(' => {
                if self.depth >= MAX_REGEX_GROUP_DEPTH {
                    return Err(format!(
                        "regex group nesting exceeds maximum depth ({MAX_REGEX_GROUP_DEPTH})"
                    ));
                }
                self.depth += 1;
                self.pos += 1;
                // Support `(?:...)` and inline `(?i)` / `(?m)` modifiers transparently.
                if self.pos < self.chars.len() && self.chars[self.pos] == '?' {
                    if self.pos + 1 < self.chars.len() && self.chars[self.pos + 1] == ':' {
                        self.pos += 2;
                    } else {
                        let flag_start = self.pos + 1;
                        let mut k = flag_start;
                        while k < self.chars.len() && matches!(self.chars[k], 'i' | 'm' | 's') {
                            k += 1;
                        }
                        if k > flag_start && k < self.chars.len() {
                            if self.chars[k] == ')' {
                                self.pos = k + 1;
                                self.depth -= 1;
                                return Ok(RegexNode::Empty);
                            } else if self.chars[k] == ':' {
                                self.pos = k + 1;
                            }
                        }
                    }
                }
                let inner = self.parse_alt(true);
                self.depth -= 1;
                let inner = inner?;
                if self.pos >= self.chars.len() || self.chars[self.pos] != ')' {
                    return Err("unterminated `(` group in regex".to_owned());
                }
                self.pos += 1;
                Ok(inner)
            }
            '.' => {
                self.pos += 1;
                Ok(RegexNode::Atom(AtomKind::Any))
            }
            '\\' => {
                self.pos += 1;
                if self.pos >= self.chars.len() {
                    return Err("trailing backslash in regex".to_owned());
                }
                let peek = self.chars[self.pos];
                if peek == 'b' {
                    self.pos += 1;
                    return Ok(RegexNode::Assert(AssertKind::WordBoundary));
                }
                if peek == 'B' {
                    self.pos += 1;
                    return Ok(RegexNode::Assert(AssertKind::NotWordBoundary));
                }
                let item = self.parse_escaped_char_or_class()?;
                let kind = match item {
                    ClassItem::Single(c) => AtomKind::Literal(c),
                    ClassItem::Digit => AtomKind::Digit,
                    ClassItem::NotDigit => AtomKind::NotDigit,
                    ClassItem::Word => AtomKind::Word,
                    ClassItem::NotWord => AtomKind::NotWord,
                    ClassItem::Space => AtomKind::Space,
                    ClassItem::NotSpace => AtomKind::NotSpace,
                    ClassItem::Range(a, b) => AtomKind::Class {
                        negated: false,
                        items: vec![ClassItem::Range(a, b)],
                    },
                };
                Ok(RegexNode::Atom(kind))
            }
            '[' => {
                self.pos += 1;
                let negated = if self.pos < self.chars.len() && self.chars[self.pos] == '^' {
                    self.pos += 1;
                    true
                } else {
                    false
                };
                let mut items = Vec::new();
                let mut closed = false;
                let mut first_in_class = true;
                while self.pos < self.chars.len() {
                    if self.chars[self.pos] == ']' && !first_in_class {
                        self.pos += 1;
                        closed = true;
                        break;
                    }
                    first_in_class = false;
                    let start_item = if self.chars[self.pos] == '\\' {
                        self.pos += 1;
                        self.parse_escaped_char_or_class()?
                    } else {
                        let c = fold_char_unicode(self.chars[self.pos]);
                        self.pos += 1;
                        ClassItem::Single(c)
                    };
                    if let ClassItem::Single(start_c) = start_item {
                        if self.pos + 1 < self.chars.len()
                            && self.chars[self.pos] == '-'
                            && self.chars[self.pos + 1] != ']'
                        {
                            self.pos += 1; // consume '-'
                            let end_item = if self.chars[self.pos] == '\\' {
                                self.pos += 1;
                                self.parse_escaped_char_or_class()?
                            } else {
                                let c = fold_char_unicode(self.chars[self.pos]);
                                self.pos += 1;
                                ClassItem::Single(c)
                            };
                            if let ClassItem::Single(end_c) = end_item {
                                let (lo, hi) = if start_c <= end_c {
                                    (start_c, end_c)
                                } else {
                                    (end_c, start_c)
                                };
                                items.push(ClassItem::Range(lo, hi));
                                continue;
                            } else {
                                items.push(ClassItem::Single(start_c));
                                items.push(ClassItem::Single('-'));
                                items.push(end_item);
                                continue;
                            }
                        }
                    }
                    items.push(start_item);
                }
                if !closed {
                    return Err("unterminated character class `[` in regex".to_owned());
                }
                Ok(RegexNode::Atom(AtomKind::Class { negated, items }))
            }
            '?' | '*' | '+' => Err(format!("dangling quantifier `{ch}` in regex")),
            other => {
                self.pos += 1;
                Ok(RegexNode::Atom(AtomKind::Literal(fold_char_unicode(other))))
            }
        }
    }

    fn parse_quantifier(&mut self, mut node: RegexNode) -> Result<RegexNode, String> {
        while self.pos < self.chars.len() {
            match self.chars[self.pos] {
                '?' | '*' | '+' => {
                    let quant = match self.chars[self.pos] {
                        '?' => Quantifier::ZeroOrOne,
                        '*' => Quantifier::ZeroOrMore,
                        _ => Quantifier::OneOrMore,
                    };
                    self.pos += 1;
                    if self.pos < self.chars.len() && self.chars[self.pos] == '?' {
                        self.pos += 1;
                    }
                    node = RegexNode::Repeat {
                        inner: Box::new(node),
                        quant,
                    };
                }
                '{' => {
                    if let Some((min_rep, max_rep, next_pos)) = self.try_parse_bounded_repeat() {
                        self.pos = next_pos;
                        if self.pos < self.chars.len() && self.chars[self.pos] == '?' {
                            self.pos += 1;
                        }
                        if max_rep.unwrap_or(min_rep) > 256 {
                            return Err("bounded repetition `{m,n}` exceeds limit 256".to_owned());
                        }
                        node = expand_bounded_repeat(node, min_rep, max_rep);
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        Ok(node)
    }

    fn try_parse_bounded_repeat(&self) -> Option<(usize, Option<usize>, usize)> {
        let mut p = self.pos + 1;
        let d1_start = p;
        while p < self.chars.len() && self.chars[p].is_ascii_digit() {
            p += 1;
        }
        if p == d1_start {
            return None;
        }
        let min_rep: usize = self.chars[d1_start..p]
            .iter()
            .collect::<String>()
            .parse()
            .ok()?;
        if p < self.chars.len() && self.chars[p] == '}' {
            return Some((min_rep, Some(min_rep), p + 1));
        }
        if p >= self.chars.len() || self.chars[p] != ',' {
            return None;
        }
        p += 1;
        if p < self.chars.len() && self.chars[p] == '}' {
            return Some((min_rep, None, p + 1));
        }
        let d2_start = p;
        while p < self.chars.len() && self.chars[p].is_ascii_digit() {
            p += 1;
        }
        if p == d2_start || p >= self.chars.len() || self.chars[p] != '}' {
            return None;
        }
        let max_rep: usize = self.chars[d2_start..p]
            .iter()
            .collect::<String>()
            .parse()
            .ok()?;
        if max_rep < min_rep {
            return None;
        }
        Some((min_rep, Some(max_rep), p + 1))
    }
}

fn clone_regex_node(node: &RegexNode) -> RegexNode {
    match node {
        RegexNode::Empty => RegexNode::Empty,
        RegexNode::Atom(a) => RegexNode::Atom(a.clone()),
        RegexNode::Assert(k) => RegexNode::Assert(*k),
        RegexNode::Concat(v) => RegexNode::Concat(v.iter().map(clone_regex_node).collect()),
        RegexNode::Alt(v) => RegexNode::Alt(v.iter().map(clone_regex_node).collect()),
        RegexNode::Repeat { inner, quant } => RegexNode::Repeat {
            inner: Box::new(clone_regex_node(inner)),
            quant: *quant,
        },
    }
}

fn expand_bounded_repeat(inner: RegexNode, min_rep: usize, max_rep: Option<usize>) -> RegexNode {
    let mut seq = Vec::new();
    for _ in 0..min_rep {
        seq.push(clone_regex_node(&inner));
    }
    match max_rep {
        Some(max_r) => {
            for _ in min_rep..max_r {
                seq.push(RegexNode::Repeat {
                    inner: Box::new(clone_regex_node(&inner)),
                    quant: Quantifier::ZeroOrOne,
                });
            }
        }
        None => {
            seq.push(RegexNode::Repeat {
                inner: Box::new(inner),
                quant: Quantifier::ZeroOrMore,
            });
        }
    }
    if seq.is_empty() {
        RegexNode::Empty
    } else if seq.len() == 1 {
        seq.pop().unwrap_or(RegexNode::Empty)
    } else {
        RegexNode::Concat(seq)
    }
}

struct NfaCompiler {
    states: Vec<NfaState>,
}

impl NfaCompiler {
    fn push(&mut self, state: NfaState) -> usize {
        let id = self.states.len();
        self.states.push(state);
        id
    }

    fn compile(&mut self, node: &RegexNode, next: usize) -> Result<usize, String> {
        if self.states.len() > MAX_NFA_STATES {
            return Err(format!(
                "regex exceeds maximum NFA state budget ({MAX_NFA_STATES})"
            ));
        }
        match node {
            RegexNode::Empty => Ok(next),
            RegexNode::Atom(kind) => Ok(self.push(NfaState::Atom {
                kind: kind.clone(),
                out: next,
            })),
            RegexNode::Assert(kind) => Ok(self.push(NfaState::Assert {
                kind: *kind,
                out: next,
            })),
            RegexNode::Concat(items) => {
                let mut cur_next = next;
                for item in items.iter().rev() {
                    cur_next = self.compile(item, cur_next)?;
                }
                Ok(cur_next)
            }
            RegexNode::Alt(branches) => {
                let mut iter = branches.iter().rev();
                let Some(last) = iter.next() else {
                    return Ok(next);
                };
                let mut cur = self.compile(last, next)?;
                for branch in iter {
                    let lhs = self.compile(branch, next)?;
                    cur = self.push(NfaState::Split {
                        out1: lhs,
                        out2: cur,
                    });
                }
                Ok(cur)
            }
            RegexNode::Repeat { inner, quant } => match quant {
                Quantifier::ZeroOrOne => {
                    let body = self.compile(inner, next)?;
                    Ok(self.push(NfaState::Split {
                        out1: body,
                        out2: next,
                    }))
                }
                Quantifier::ZeroOrMore => {
                    let split = self.push(NfaState::Jump { out: next });
                    let body = self.compile(inner, split)?;
                    self.states[split] = NfaState::Split {
                        out1: body,
                        out2: next,
                    };
                    Ok(split)
                }
                Quantifier::OneOrMore => {
                    let split = self.push(NfaState::Jump { out: next });
                    let body = self.compile(inner, split)?;
                    self.states[split] = NfaState::Split {
                        out1: body,
                        out2: next,
                    };
                    Ok(body)
                }
            },
        }
    }
}

fn class_item_matches(it: &ClassItem, ch: char) -> bool {
    match it {
        ClassItem::Single(c) => *c == ch,
        ClassItem::Range(a, b) => ch >= *a && ch <= *b,
        ClassItem::Digit => ch.is_ascii_digit(),
        ClassItem::NotDigit => !ch.is_ascii_digit(),
        ClassItem::Word => is_word_char(ch),
        ClassItem::NotWord => !is_word_char(ch),
        ClassItem::Space => is_space_char(ch),
        ClassItem::NotSpace => !is_space_char(ch),
    }
}

fn atom_matches(kind: &AtomKind, ch: char) -> bool {
    match kind {
        AtomKind::Any => ch != '\n',
        AtomKind::Literal(c) => *c == ch,
        AtomKind::Digit => ch.is_ascii_digit(),
        AtomKind::NotDigit => !ch.is_ascii_digit(),
        AtomKind::Word => is_word_char(ch),
        AtomKind::NotWord => !is_word_char(ch),
        AtomKind::Space => is_space_char(ch),
        AtomKind::NotSpace => !is_space_char(ch),
        AtomKind::Class { negated, items } => {
            let hit = items.iter().any(|it| class_item_matches(it, ch));
            if *negated { !hit } else { hit }
        }
    }
}

#[inline]
fn assert_holds(kind: AssertKind, chars: &[char], pos: usize) -> bool {
    match kind {
        AssertKind::StartOfLineOrInput => pos == 0 || chars.get(pos.wrapping_sub(1)) == Some(&'\n'),
        AssertKind::EndOfLineOrInput => pos == chars.len() || chars.get(pos) == Some(&'\n'),
        AssertKind::WordBoundary => {
            let prev_w = pos > 0 && is_word_char(chars[pos - 1]);
            let next_w = pos < chars.len() && is_word_char(chars[pos]);
            prev_w != next_w
        }
        AssertKind::NotWordBoundary => {
            let prev_w = pos > 0 && is_word_char(chars[pos - 1]);
            let next_w = pos < chars.len() && is_word_char(chars[pos]);
            prev_w == next_w
        }
    }
}

struct NfaScratch {
    cur_gen: u32,
    seen: Vec<u32>,
    current: Vec<usize>,
    next: Vec<usize>,
    stack: Vec<usize>,
}

impl NfaScratch {
    fn new(n_states: usize) -> Self {
        Self {
            cur_gen: 1,
            seen: vec![0u32; n_states],
            current: Vec::with_capacity(32),
            next: Vec::with_capacity(32),
            stack: Vec::with_capacity(32),
        }
    }

    fn bump_gen(&mut self) -> u32 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.seen.fill(0);
            self.cur_gen = 1;
        }
        self.cur_gen
    }
}

/// Runs Thompson NFA from `start_pos`, returning the longest matching `end_pos` (`>= start_pos`).
fn run_nfa_longest(
    nfa: &[NfaState],
    start: usize,
    chars: &[char],
    start_pos: usize,
    sc: &mut NfaScratch,
) -> Option<usize> {
    let add_closure = |initial: usize,
                       pos: usize,
                       gen: u32,
                       seen: &mut [u32],
                       out: &mut Vec<usize>,
                       stack: &mut Vec<usize>| {
        stack.clear();
        stack.push(initial);
        while let Some(sid) = stack.pop() {
            if seen[sid] == gen {
                continue;
            }
            seen[sid] = gen;
            match nfa[sid] {
                NfaState::Split { out1, out2 } => {
                    stack.push(out2);
                    stack.push(out1);
                }
                NfaState::Jump { out: target } => {
                    stack.push(target);
                }
                NfaState::Assert { kind, out: target } => {
                    if assert_holds(kind, chars, pos) {
                        stack.push(target);
                    }
                }
                NfaState::Match | NfaState::Atom { .. } => {
                    out.push(sid);
                }
            }
        }
    };

    sc.current.clear();
    let g0 = sc.bump_gen();
    add_closure(
        start,
        start_pos,
        g0,
        &mut sc.seen,
        &mut sc.current,
        &mut sc.stack,
    );

    let mut best_end: Option<usize> = None;
    if sc
        .current
        .iter()
        .any(|&s| matches!(nfa[s], NfaState::Match))
    {
        best_end = Some(start_pos);
    }

    for (rel, &ch) in chars[start_pos..].iter().enumerate() {
        let next_pos = start_pos + rel + 1;
        let g = sc.bump_gen();
        sc.next.clear();
        for idx in 0..sc.current.len() {
            let sid = sc.current[idx];
            if let NfaState::Atom { ref kind, out } = nfa[sid] {
                if atom_matches(kind, ch) {
                    add_closure(out, next_pos, g, &mut sc.seen, &mut sc.next, &mut sc.stack);
                }
            }
        }
        std::mem::swap(&mut sc.current, &mut sc.next);
        if sc.current.is_empty() {
            break;
        }
        if sc
            .current
            .iter()
            .any(|&s| matches!(nfa[s], NfaState::Match))
        {
            best_end = Some(next_pos);
        }
    }

    best_end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_and_regex_features() {
        // Unicode case folding + exact UTF-8 byte span
        let m = TextMatcher::new("équipement", false).expect("lit");
        let hit = m.find_match("var Équipement:int = 10;").expect("match");
        assert_eq!(&"var Équipement:int = 10;"[hit.byte_start..hit.byte_end], "Équipement");

        // Qualified tail exact score
        let mh = TextMatcher::new("Hero", false).expect("hero");
        assert_eq!(mh.match_score("com.game.Hero"), Some(95));
        assert_eq!(mh.match_score("Hero"), Some(100));

        // Alternation anchors & escaped trailing backslash before `$`
        let r1 = TextMatcher::new("^foo|bar$", true).expect("alt anchor");
        assert!(r1.find_match("foo_xyz").is_some());
        assert!(r1.find_match("xyz_bar").is_some());
        assert!(r1.find_match("x_foo_y").is_none());

        let r2 = TextMatcher::new(r"foo\\$", true).expect("escaped backslash at end");
        assert!(r2.find_match(r"abc_foo\").is_some());
        assert!(r2.find_match(r"abc_foo\x").is_none());

        // Control escapes, negated classes, word boundaries, character class escapes
        let r3 = TextMatcher::new(r"\bgold\s*\+=\s*\d+\n", true).expect("code regex");
        let code = "  my_gold += 1;\n  gold += 500\n";
        let h3 = r3.find_match(code).expect("hit");
        assert_eq!(&code[h3.byte_start..h3.byte_end], "gold += 500\n");

        let r4 = TextMatcher::new(r"[a-\]]+", true).expect("escaped bracket range");
        assert!(r4.find_match("]").is_some());

        // Deeply nested `(` must fail cleanly with Err instead of overflowing thread stack
        let deep = format!("{}{}", "(".repeat(50_000), ")".repeat(50_000));
        assert!(TextMatcher::new(&deep, true).is_err());
    }
}
