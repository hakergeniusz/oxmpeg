//! Minimal arithmetic expression evaluator: the pure subset of FFmpeg's
//! `libavutil/eval.c`.
//!
//! `setpts` / `asetpts` expressions are user input, so they are parsed into an
//! AST by a recursive-descent parser and never interpreted as text at run
//! time. The supported syntax follows FFmpeg's evaluator:
//!
//! - numbers as accepted by `av_strtod()`: decimal, hexadecimal, SI suffixes
//!   (`k`, `M`, `Ki`, ...), `dB` and the `B` byte suffix
//! - named constants `E`, `PI`, `PHI`, `QP2LAMBDA`
//! - variables supplied by the caller (for `setpts`: `PTS`, `N`, `TB`, ...)
//! - unary `+` / `-` and the operators `^`, `*`, `/`, `+`, `-` and `;`
//! - parentheses and pure functions such as `max`, `min`, `floor`, `ceil`,
//!   `trunc`, `gte` and `lte`
//!
//! `%` is accepted as an extension equivalent to `mod()`; FFmpeg's evaluator
//! has no `%` operator. Stateful and time-dependent functions (`st`, `ld`,
//! `while`, `taylor`, `root`, `random`, `print`, `time`) are not implemented:
//! an expression using them fails to parse with "unknown function".
//!
//! Operator precedence matches eval.c, including its quirks: `^` binds
//! tighter than unary minus (`-2^2` is `-(2^2)`), `^` is left-associative,
//! `;` returns the value of its right operand and division by zero follows
//! IEEE 754 (`5/0` is `+inf`, `0/0` is NaN).

use std::fmt;

/// Maximum nesting depth accepted by the parser, matching FFmpeg's
/// `MAX_DEPTH`.
const MAX_DEPTH: usize = 100;

/// FFmpeg's `FF_QP2LAMBDA`, one of the evaluator's built-in constants.
const QP2LAMBDA: f64 = 118.0;

/// A parse error, carrying the byte offset in the original expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExprError {
    message: String,
    position: usize,
}

impl ExprError {
    fn new(message: impl Into<String>, position: usize) -> Self {
        Self {
            message: message.into(),
            position,
        }
    }

    /// Human readable description of the failure.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Byte offset in the expression where parsing failed.
    pub fn position(&self) -> usize {
        self.position
    }
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at offset {}", self.message, self.position)
    }
}

impl std::error::Error for ExprError {}

/// A parsed expression.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    root: Node,
}

impl Expr {
    /// Parse `expression`, resolving variable names through `variables`.
    ///
    /// A name that is not in `variables` falls back to the built-in
    /// constants and functions, exactly like FFmpeg's `av_expr_parse()`.
    pub fn parse(expression: &str, variables: &[&str]) -> Result<Self, ExprError> {
        let mut parser = Parser {
            src: expression,
            bytes: expression.as_bytes(),
            pos: 0,
            names: variables,
            depth: 0,
        };
        parser.skip_ws();
        if parser.pos == parser.bytes.len() {
            return Err(ExprError::new("empty expression", 0));
        }
        let root = parser.parse_expr()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(ExprError::new(
                format!(
                    "invalid chars '{}' at the end of the expression",
                    &expression[parser.pos..]
                ),
                parser.pos,
            ));
        }
        Ok(Self { root })
    }

    /// Evaluate the expression.
    ///
    /// `variables` is indexed like the name list passed to [`Expr::parse`];
    /// missing values evaluate as NaN.
    pub fn eval(&self, variables: &[f64]) -> f64 {
        eval_node(&self.root, variables)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    Number(f64),
    Variable(usize),
    Negate(Box<Node>),
    Binary(BinaryOp, Box<Node>, Box<Node>),
    Call(Function, Vec<Node>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Last,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Function {
    Abs,
    Atan2,
    Between,
    Ceil,
    Clip,
    Cos,
    Eq,
    Exp,
    Floor,
    Gauss,
    Gcd,
    Gt,
    Gte,
    Hypot,
    If,
    IfNot,
    IsInf,
    IsNan,
    Lerp,
    Log,
    Lt,
    Lte,
    Max,
    Min,
    Mod,
    Not,
    Pow,
    Round,
    Sgn,
    Sin,
    Sqrt,
    Squish,
    Tan,
    Trunc,
}

impl Function {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "abs" => Self::Abs,
            "atan2" => Self::Atan2,
            "between" => Self::Between,
            "ceil" => Self::Ceil,
            "clip" => Self::Clip,
            "cos" => Self::Cos,
            "eq" => Self::Eq,
            "exp" => Self::Exp,
            "floor" => Self::Floor,
            "gauss" => Self::Gauss,
            "gcd" => Self::Gcd,
            "gt" => Self::Gt,
            "gte" => Self::Gte,
            "hypot" => Self::Hypot,
            "if" => Self::If,
            "ifnot" => Self::IfNot,
            "isinf" => Self::IsInf,
            "isnan" => Self::IsNan,
            "lerp" => Self::Lerp,
            "log" => Self::Log,
            "lt" => Self::Lt,
            "lte" => Self::Lte,
            "max" => Self::Max,
            "min" => Self::Min,
            "mod" => Self::Mod,
            "not" => Self::Not,
            "pow" => Self::Pow,
            "round" => Self::Round,
            "sgn" => Self::Sgn,
            "sin" => Self::Sin,
            "sqrt" => Self::Sqrt,
            "squish" => Self::Squish,
            "tan" => Self::Tan,
            "trunc" => Self::Trunc,
            _ => return None,
        })
    }

    /// Accepted argument counts, mirroring `verify_expr()` in eval.c.
    fn arity(self) -> (usize, usize) {
        match self {
            Self::If | Self::IfNot => (2, 3),
            Self::Atan2
            | Self::Eq
            | Self::Gcd
            | Self::Gt
            | Self::Gte
            | Self::Hypot
            | Self::Lt
            | Self::Lte
            | Self::Max
            | Self::Min
            | Self::Mod
            | Self::Pow => (2, 2),
            Self::Between | Self::Clip | Self::Lerp => (3, 3),
            _ => (1, 1),
        }
    }
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    names: &'a [&'a str],
    depth: usize,
}

impl Parser<'_> {
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Skip ASCII whitespace. FFmpeg strips every space from the expression
    /// before parsing (`av_expr_parse()`), so whitespace never changes the
    /// meaning of a valid expression.
    fn skip_ws(&mut self) {
        while let Some(c) = self.peek_byte() {
            if !c.is_ascii_whitespace() {
                break;
            }
            self.pos += 1;
        }
    }

    fn error(&self, message: impl Into<String>) -> ExprError {
        ExprError::new(message, self.pos)
    }

    /// `parse_expr()`: a `;`-separated sequence, evaluating to its last value.
    fn parse_expr(&mut self) -> Result<Node, ExprError> {
        if self.depth >= MAX_DEPTH {
            return Err(self.error("expression is too deep"));
        }
        self.depth += 1;

        let mut node = self.parse_subexpr()?;
        loop {
            self.skip_ws();
            if self.peek_byte() != Some(b';') {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_subexpr()?;
            node = Node::Binary(BinaryOp::Last, Box::new(node), Box::new(rhs));
        }

        self.depth -= 1;
        Ok(node)
    }

    /// `parse_subexpr()`: `+` and `-`.
    fn parse_subexpr(&mut self) -> Result<Node, ExprError> {
        let mut node = self.parse_term()?;
        loop {
            self.skip_ws();
            let op = match self.peek_byte() {
                Some(b'+') => BinaryOp::Add,
                Some(b'-') => BinaryOp::Sub,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_term()?;
            node = Node::Binary(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    /// `parse_term()`: `*`, `/` and the `%` extension.
    fn parse_term(&mut self) -> Result<Node, ExprError> {
        let mut node = self.parse_factor()?;
        loop {
            self.skip_ws();
            let op = match self.peek_byte() {
                Some(b'*') => BinaryOp::Mul,
                Some(b'/') => BinaryOp::Div,
                Some(b'%') => BinaryOp::Mod,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_factor()?;
            node = Node::Binary(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    /// `parse_factor()`: unary sign, a primary and `^` chains.
    ///
    /// eval.c applies the base sign after the `^` loop, so unary minus binds
    /// looser than `^` but tighter than `*`.
    fn parse_factor(&mut self) -> Result<Node, ExprError> {
        let negative = self.parse_sign()?;
        let mut node = self.parse_primary()?;
        loop {
            self.skip_ws();
            if self.peek_byte() != Some(b'^') {
                break;
            }
            self.pos += 1;
            let rhs_negative = self.parse_sign()?;
            let mut rhs = self.parse_primary()?;
            if rhs_negative {
                rhs = Node::Negate(Box::new(rhs));
            }
            node = Node::Binary(BinaryOp::Pow, Box::new(node), Box::new(rhs));
        }
        if negative {
            node = Node::Negate(Box::new(node));
        }
        Ok(node)
    }

    /// `parse_dB()` + `parse_pow()`: consume at most one sign and report
    /// whether it was a minus.
    ///
    /// A `-` directly before a `dB` value stays in the number, because
    /// `-3dB` is `10^(-3/20)`, not `-(10^(3/20))`.
    fn parse_sign(&mut self) -> Result<bool, ExprError> {
        self.skip_ws();
        match self.peek_byte() {
            Some(b'-') => {
                let mut probe = self.pos;
                let is_db = scan_float(self.bytes, &mut probe)
                    .map(|(_, end)| self.bytes[end..].starts_with(b"dB"))
                    .unwrap_or(false);
                if is_db {
                    Ok(false)
                } else {
                    self.pos += 1;
                    Ok(true)
                }
            }
            Some(b'+') => {
                self.pos += 1;
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    /// `parse_primary()`: number, variable, constant, function or a
    /// parenthesized expression.
    fn parse_primary(&mut self) -> Result<Node, ExprError> {
        self.skip_ws();
        let start = self.pos;

        if let Some(value) = parse_number(self.bytes, &mut self.pos) {
            return Ok(Node::Number(value));
        }

        let ident_start = self.pos;
        while let Some(c) = self.peek_byte() {
            if !is_identifier_char(c) {
                break;
            }
            self.pos += 1;
        }
        let ident = &self.src[ident_start..self.pos];

        // A primary that starts with '(' is a plain grouping, not a call.
        if ident.is_empty() && self.peek_byte() == Some(b'(') {
            self.pos += 1;
            let node = self.parse_expr()?;
            self.skip_ws();
            if self.peek_byte() != Some(b')') {
                return Err(self.error(format!("missing ')' in '{}'", &self.src[start..])));
            }
            self.pos += 1;
            return Ok(node);
        }

        if !ident.is_empty()
            && let Some(index) = self.names.iter().position(|name| *name == ident)
        {
            return Ok(Node::Variable(index));
        }

        let constant = match ident {
            "E" => Some(std::f64::consts::E),
            "PI" => Some(std::f64::consts::PI),
            "PHI" => Some((1.0 + 5.0f64.sqrt()) / 2.0),
            "QP2LAMBDA" => Some(QP2LAMBDA),
            _ => None,
        };
        if let Some(value) = constant {
            return Ok(Node::Number(value));
        }

        self.skip_ws();
        if self.peek_byte() == Some(b'(') {
            let function = Function::from_name(ident).ok_or_else(|| {
                ExprError::new(
                    format!("unknown function '{ident}' in '{}'", &self.src[start..]),
                    start,
                )
            })?;
            self.pos += 1;
            let args = self.parse_args()?;
            let (min, max) = function.arity();
            if !(min..=max).contains(&args.len()) {
                return Err(ExprError::new(
                    format!(
                        "wrong number of arguments to '{ident}': expected {min}..={max}, got {}",
                        args.len()
                    ),
                    start,
                ));
            }
            return Ok(Node::Call(function, args));
        }

        Err(ExprError::new(
            format!(
                "undefined constant or missing '(' in '{}'",
                &self.src[start..]
            ),
            start,
        ))
    }

    /// Comma-separated call arguments up to the closing parenthesis.
    ///
    /// FFmpeg's AST has room for three parameters, so a fourth argument is
    /// rejected as "too many args".
    fn parse_args(&mut self) -> Result<Vec<Node>, ExprError> {
        let mut args = Vec::new();
        self.skip_ws();
        if self.peek_byte() == Some(b')') {
            self.pos += 1;
            return Ok(args);
        }
        loop {
            args.push(self.parse_expr()?);
            self.skip_ws();
            match self.peek_byte() {
                Some(b',') => {
                    self.pos += 1;
                    if args.len() == 3 {
                        return Err(self.error("missing ')' or too many args"));
                    }
                }
                Some(b')') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.error("missing ')' or too many args")),
            }
        }
        Ok(args)
    }
}

fn is_identifier_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Parse a number with FFmpeg's `av_strtod()` semantics, advancing `pos`.
fn parse_number(bytes: &[u8], pos: &mut usize) -> Option<f64> {
    let (mut value, mut end) = scan_float(bytes, pos)?;
    if bytes[end..].starts_with(b"dB") {
        // av_strtod(): decibels instead of decibytes.
        value = 10f64.powf(value / 20.0);
        end += 2;
    } else if let Some(&suffix) = bytes.get(end)
        && let Some((binary, decimal, exponent)) = si_prefix(suffix)
        && exponent != 0
    {
        if bytes.get(end + 1) == Some(&b'i') {
            value *= binary;
            end += 2;
        } else {
            value *= decimal;
            end += 1;
        }
    }
    if bytes.get(end) == Some(&b'B') {
        value *= 8.0;
        end += 1;
    }
    *pos = end;
    Some(value)
}

/// Scan a `strtod()`-style number (without SI suffixes) at `start`.
///
/// Returns the value and the position after the last consumed byte.
fn scan_float(bytes: &[u8], start: &mut usize) -> Option<(f64, usize)> {
    let at = |index: usize| bytes.get(index).copied();
    let mut i = *start;
    let mut sign = 1.0f64;
    match at(i) {
        Some(b'+') => i += 1,
        Some(b'-') => {
            sign = -1.0;
            i += 1;
        }
        _ => {}
    }

    // Hexadecimal integers (av_strtod() uses strtoul() for a 0x prefix).
    if at(i) == Some(b'0') && matches!(at(i + 1), Some(b'x' | b'X')) {
        let digits_start = i + 2;
        let mut j = digits_start;
        while at(j).is_some_and(|c| c.is_ascii_hexdigit()) {
            j += 1;
        }
        if j > digits_start {
            let text = std::str::from_utf8(&bytes[digits_start..j]).ok()?;
            let value = u64::from_str_radix(text, 16).unwrap_or(u64::MAX);
            return Some((sign * value as f64, j));
        }
        // "0x" without digits: strtoul() consumes just the leading zero.
        return Some((sign * 0.0, i + 1));
    }

    let mut j = i;
    let mut digits = 0;
    while at(j).is_some_and(|c| c.is_ascii_digit()) {
        j += 1;
        digits += 1;
    }
    if at(j) == Some(b'.') {
        j += 1;
        while at(j).is_some_and(|c| c.is_ascii_digit()) {
            j += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        // inf / infinity / nan, like strtod().
        for (word, value) in [
            (&b"infinity"[..], f64::INFINITY),
            (&b"inf"[..], f64::INFINITY),
            (&b"nan"[..], f64::NAN),
        ] {
            if bytes.len() >= i + word.len() && bytes[i..i + word.len()].eq_ignore_ascii_case(word)
            {
                return Some((sign * value, i + word.len()));
            }
        }
        return None;
    }

    // Exponent, only when at least one digit follows (strtod() backs off).
    if matches!(at(j), Some(b'e' | b'E')) {
        let mut k = j + 1;
        if matches!(at(k), Some(b'+' | b'-')) {
            k += 1;
        }
        let exponent_start = k;
        while at(k).is_some_and(|c| c.is_ascii_digit()) {
            k += 1;
        }
        if k > exponent_start {
            j = k;
        }
    }

    let text = std::str::from_utf8(&bytes[i..j]).ok()?;
    let magnitude: f64 = text.parse().ok()?;
    Some((sign * magnitude, j))
}

/// SI prefix table from `av_strtod()`: (binary value, decimal value, exponent).
///
/// An exponent of zero means the letter is not a prefix and is left in the
/// input, exactly like the C table.
// The table is copied verbatim from FFmpeg's eval.c so the values match
// bit for bit; the extra decimal digits are intentional.
#[allow(clippy::excessive_precision)]
fn si_prefix(c: u8) -> Option<(f64, f64, i32)> {
    Some(match c {
        b'y' => (8.271806125530276749e-25, 1e-24, -24),
        b'z' => (8.4703294725430034e-22, 1e-21, -21),
        b'a' => (8.6736173798840355e-19, 1e-18, -18),
        b'f' => (8.8817841970012523e-16, 1e-15, -15),
        b'p' => (9.0949470177292824e-13, 1e-12, -12),
        b'n' => (9.3132257461547852e-10, 1e-9, -9),
        b'u' => (9.5367431640625e-7, 1e-6, -6),
        b'm' => (9.765625e-4, 1e-3, -3),
        b'c' => (9.8431332023036951e-3, 1e-2, -2),
        b'd' => (9.921256574801246e-2, 1e-1, -1),
        b'h' => (1.0159366732596479e2, 1e2, 2),
        b'k' | b'K' => (1.024e3, 1e3, 3),
        b'M' => (1.048576e6, 1e6, 6),
        b'G' => (1.073741824e9, 1e9, 9),
        b'T' => (1.099511627776e12, 1e12, 12),
        b'P' => (1.125899906842624e15, 1e15, 15),
        b'E' => (1.152921504606847e18, 1e18, 18),
        b'Z' => (1.1805916207174113e21, 1e21, 21),
        b'Y' => (1.2089258196146292e24, 1e24, 24),
        _ => return None,
    })
}

fn eval_node(node: &Node, variables: &[f64]) -> f64 {
    match node {
        Node::Number(value) => *value,
        Node::Variable(index) => variables.get(*index).copied().unwrap_or(f64::NAN),
        Node::Negate(inner) => -eval_node(inner, variables),
        Node::Binary(op, lhs, rhs) => {
            let a = eval_node(lhs, variables);
            let b = eval_node(rhs, variables);
            match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Mul => a * b,
                BinaryOp::Div => divide(a, b),
                BinaryOp::Mod => modulo(a, b),
                BinaryOp::Pow => a.powf(b),
                BinaryOp::Last => b,
            }
        }
        Node::Call(function, args) => eval_call(*function, args, variables),
    }
}

/// eval.c `e_div`: `d2 ? d / d2 : d * INFINITY`.
fn divide(a: f64, b: f64) -> f64 {
    if b != 0.0 { a / b } else { a * f64::INFINITY }
}

/// eval.c `e_mod`: `d - floor(d2 ? d / d2 : d * INFINITY) * d2`.
fn modulo(a: f64, b: f64) -> f64 {
    let quotient = if b != 0.0 { a / b } else { a * f64::INFINITY };
    a - quotient.floor() * b
}

fn eval_call(function: Function, args: &[Node], variables: &[f64]) -> f64 {
    // `if` / `ifnot` evaluate only the selected branch, like eval.c.
    match function {
        Function::If => {
            let condition = eval_node(&args[0], variables);
            if condition != 0.0 {
                return eval_node(&args[1], variables);
            }
            return args
                .get(2)
                .map(|node| eval_node(node, variables))
                .unwrap_or(0.0);
        }
        Function::IfNot => {
            let condition = eval_node(&args[0], variables);
            if condition == 0.0 {
                return eval_node(&args[1], variables);
            }
            return args
                .get(2)
                .map(|node| eval_node(node, variables))
                .unwrap_or(0.0);
        }
        _ => {}
    }

    let a = args.first().map(|node| eval_node(node, variables));
    let b = args.get(1).map(|node| eval_node(node, variables));
    let c = args.get(2).map(|node| eval_node(node, variables));
    match function {
        Function::Abs => a.unwrap_or(f64::NAN).abs(),
        Function::Atan2 => a.unwrap_or(f64::NAN).atan2(b.unwrap_or(f64::NAN)),
        Function::Between => {
            let value = a.unwrap_or(f64::NAN);
            boolean(value >= b.unwrap_or(f64::NAN) && value <= c.unwrap_or(f64::NAN))
        }
        Function::Ceil => a.unwrap_or(f64::NAN).ceil(),
        Function::Clip => {
            let value = a.unwrap_or(f64::NAN);
            let min = b.unwrap_or(f64::NAN);
            let max = c.unwrap_or(f64::NAN);
            if min.is_nan() || max.is_nan() || value.is_nan() || min > max {
                f64::NAN
            } else if value < min {
                min
            } else if value > max {
                max
            } else {
                value
            }
        }
        Function::Cos => a.unwrap_or(f64::NAN).cos(),
        Function::Eq => boolean(a.unwrap_or(f64::NAN) == b.unwrap_or(f64::NAN)),
        Function::Exp => a.unwrap_or(f64::NAN).exp(),
        Function::Floor => a.unwrap_or(f64::NAN).floor(),
        Function::Gauss => {
            let d = a.unwrap_or(f64::NAN);
            (-d * d / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()
        }
        Function::Gcd => {
            let x = a.unwrap_or(f64::NAN) as i64;
            let y = b.unwrap_or(f64::NAN) as i64;
            gcd(x, y) as f64
        }
        Function::Gt => boolean(a.unwrap_or(f64::NAN) > b.unwrap_or(f64::NAN)),
        Function::Gte => boolean(a.unwrap_or(f64::NAN) >= b.unwrap_or(f64::NAN)),
        Function::Hypot => a.unwrap_or(f64::NAN).hypot(b.unwrap_or(f64::NAN)),
        Function::IsInf => boolean(a.unwrap_or(f64::NAN).is_infinite()),
        Function::IsNan => boolean(a.unwrap_or(f64::NAN).is_nan()),
        Function::Lerp => {
            let v0 = a.unwrap_or(f64::NAN);
            let v1 = b.unwrap_or(f64::NAN);
            let f = c.unwrap_or(f64::NAN);
            v0 + (v1 - v0) * f
        }
        Function::Log => a.unwrap_or(f64::NAN).ln(),
        Function::Lt => boolean(a.unwrap_or(f64::NAN) < b.unwrap_or(f64::NAN)),
        Function::Lte => boolean(a.unwrap_or(f64::NAN) <= b.unwrap_or(f64::NAN)),
        Function::Max => {
            let x = a.unwrap_or(f64::NAN);
            let y = b.unwrap_or(f64::NAN);
            if x > y { x } else { y }
        }
        Function::Min => {
            let x = a.unwrap_or(f64::NAN);
            let y = b.unwrap_or(f64::NAN);
            if x < y { x } else { y }
        }
        Function::Mod => modulo(a.unwrap_or(f64::NAN), b.unwrap_or(f64::NAN)),
        Function::Not => boolean(a.unwrap_or(f64::NAN) == 0.0),
        Function::Pow => a.unwrap_or(f64::NAN).powf(b.unwrap_or(f64::NAN)),
        Function::Round => a.unwrap_or(f64::NAN).round(),
        Function::Sgn => {
            let value = a.unwrap_or(f64::NAN);
            (i32::from(value > 0.0) - i32::from(value < 0.0)) as f64
        }
        Function::Sin => a.unwrap_or(f64::NAN).sin(),
        Function::Sqrt => a.unwrap_or(f64::NAN).sqrt(),
        Function::Squish => 1.0 / (1.0 + (4.0 * a.unwrap_or(f64::NAN)).exp()),
        Function::Tan => a.unwrap_or(f64::NAN).tan(),
        Function::Trunc => a.unwrap_or(f64::NAN).trunc(),
        Function::If | Function::IfNot => unreachable!("handled above"),
    }
}

/// C-style boolean to double: true is 1.0, false is 0.0.
fn boolean(value: bool) -> f64 {
    if value { 1.0 } else { 0.0 }
}

/// `av_gcd()`: greatest common divisor of two integers.
fn gcd(a: i64, b: i64) -> i64 {
    let mut a = a.unsigned_abs();
    let mut b = b.unsigned_abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    i64::try_from(a).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(expression: &str) -> f64 {
        Expr::parse(expression, &[]).unwrap().eval(&[])
    }

    fn eval_vars(expression: &str, names: &[&str], values: &[f64]) -> f64 {
        Expr::parse(expression, names).unwrap().eval(values)
    }

    fn parse_err(expression: &str, names: &[&str]) -> ExprError {
        Expr::parse(expression, names).unwrap_err()
    }

    #[test]
    fn precedence_and_associativity() {
        assert_eq!(eval("1+2*3"), 7.0);
        assert_eq!(eval("(1+2)*3"), 9.0);
        assert_eq!(eval("8/4/2"), 1.0);
        assert_eq!(eval("10-4-3"), 3.0);
        // ^ is left-associative and binds tighter than unary minus.
        assert_eq!(eval("2^3^2"), 64.0);
        assert_eq!(eval("-2^2"), -4.0);
        assert_eq!(eval("2^-2"), 0.25);
        assert_eq!(eval("-2*3"), -6.0);
        assert_eq!(eval("1;2;3"), 3.0);
        assert_eq!(eval("1+1;2+2"), 4.0);
    }

    #[test]
    fn whitespace_is_ignored() {
        assert_eq!(eval(" 1 + 2 * 3 "), 7.0);
        assert_eq!(
            eval_vars("PTS - STARTPTS", &["PTS", "STARTPTS"], &[10.0, 4.0]),
            6.0
        );
    }

    #[test]
    fn division_by_zero_follows_ieee() {
        assert_eq!(eval("1/0"), f64::INFINITY);
        assert_eq!(eval("-1/0"), f64::NEG_INFINITY);
        assert!(eval("0/0").is_nan());
    }

    #[test]
    fn modulo_uses_floor_semantics() {
        assert_eq!(eval("mod(7,3)"), 1.0);
        assert_eq!(eval("mod(-1,3)"), 2.0);
        assert_eq!(eval("7%3"), 1.0);
        assert_eq!(eval("-1%3"), 2.0);
    }

    #[test]
    fn functions() {
        assert_eq!(eval("max(3,7)"), 7.0);
        assert_eq!(eval("min(3,7)"), 3.0);
        assert_eq!(eval("floor(2.9)"), 2.0);
        assert_eq!(eval("ceil(2.1)"), 3.0);
        assert_eq!(eval("trunc(-2.9)"), -2.0);
        assert_eq!(eval("round(-2.5)"), -3.0);
        assert_eq!(eval("gte(3,3)"), 1.0);
        assert_eq!(eval("gte(2,3)"), 0.0);
        assert_eq!(eval("lte(2,3)"), 1.0);
        assert_eq!(eval("lte(4,3)"), 0.0);
        assert_eq!(eval("abs(-5)"), 5.0);
        assert_eq!(eval("sqrt(9)"), 3.0);
        assert_eq!(eval("pow(2,10)"), 1024.0);
        assert_eq!(eval("gcd(12,18)"), 6.0);
        assert_eq!(eval("clip(5,0,3)"), 3.0);
        assert_eq!(eval("between(2,1,3)"), 1.0);
        assert_eq!(eval("lerp(10,20,0.5)"), 15.0);
        assert_eq!(eval("if(1,42,7)"), 42.0);
        assert_eq!(eval("if(0,42,7)"), 7.0);
        assert_eq!(eval("if(0,42)"), 0.0);
        assert_eq!(eval("not(0)"), 1.0);
        assert_eq!(eval("isnan(0/0)"), 1.0);
        assert_eq!(eval("isinf(1/0)"), 1.0);
        assert_eq!(eval("sgn(-3)"), -1.0);
    }

    #[test]
    fn constants() {
        assert_eq!(eval("PI"), std::f64::consts::PI);
        assert_eq!(eval("E"), std::f64::consts::E);
        assert_eq!(eval("QP2LAMBDA"), 118.0);
        assert!(eval("PHI") > 1.618 && eval("PHI") < 1.619);
    }

    #[test]
    fn variables_are_resolved_by_name() {
        let names = ["PTS", "N", "STARTPTS"];
        assert_eq!(eval_vars("PTS*2 + N", &names, &[100.0, 3.0, 0.0]), 203.0);
        assert_eq!(eval_vars("PTS-STARTPTS", &names, &[100.0, 0.0, 40.0]), 60.0);
        // A name that is not provided is a parse error, not a silent zero.
        assert!(Expr::parse("PTS", &[]).is_err());
    }

    #[test]
    fn numbers_match_av_strtod() {
        assert_eq!(eval("0x10"), 16.0);
        assert_eq!(eval("2.5"), 2.5);
        assert_eq!(eval(".5"), 0.5);
        assert_eq!(eval("1e3"), 1000.0);
        assert_eq!(eval("1k"), 1000.0);
        assert_eq!(eval("2M"), 2_000_000.0);
        assert_eq!(eval("1Ki"), 1024.0);
        assert_eq!(eval("1B"), 8.0);
        assert_eq!(eval("1kB"), 8000.0);
        assert!((eval("-3dB") - 0.707_945_784_384_137_9).abs() < 1e-12);
    }

    #[test]
    fn parse_errors() {
        for bad in [
            "",
            "1+",
            "(",
            "1)",
            "max(1)",
            "max(1,2,3,4)",
            "unknown(1)",
            "1 2",
            "PTS",
            "+",
            "1..2",
        ] {
            assert!(Expr::parse(bad, &[]).is_err(), "'{bad}' should not parse");
        }
        let err = parse_err("1+", &[]);
        assert!(err.message().contains("undefined constant") || err.message().contains("empty"));
    }

    #[test]
    fn deep_nesting_is_rejected() {
        let expression = format!("{}1{}", "(".repeat(120), ")".repeat(120));
        let err = parse_err(&expression, &[]);
        assert!(err.message().contains("too deep"), "{err}");
    }

    #[test]
    fn error_positions_point_into_the_expression() {
        let err = parse_err("10 + nope", &[]);
        assert_eq!(err.position(), 5);
        let err = parse_err("1 + 2 +", &[]);
        assert_eq!(err.position(), 7);
    }
}
