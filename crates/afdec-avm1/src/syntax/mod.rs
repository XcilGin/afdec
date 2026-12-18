//! Zero-dependency `Afdec-AS2` lexer and recursive-descent/Pratt parser.

pub mod lexer;
pub mod parser;

pub use lexer::{tokenize_as2, tokenize_as2_with_codepage, As2Token, As2TokenKind};
pub use parser::{
    parse_as2_expr, parse_as2_program, parse_as2_program_with_codepage, parse_as2_stmts,
};
