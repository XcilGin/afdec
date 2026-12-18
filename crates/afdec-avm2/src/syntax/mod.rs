//! Hand-written zero-dependency `Afdec-AS3` Lexer and Parser (`afdec-avm2::syntax`).

pub mod lexer;
pub mod parser;

pub use lexer::{tokenize, Token, TokenKind};
pub use parser::{
    parse_class_decl, parse_compilation_unit, parse_expr, parse_method_decl, parse_stmts,
};
