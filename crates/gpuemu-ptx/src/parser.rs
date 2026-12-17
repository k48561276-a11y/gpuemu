//! PTX tokenizer + parser.
//!
//! PTX is line/statement oriented (statements end with `;`), which keeps the
//! parser simple: we tokenize into words + structural punctuation, then walk
//! statements, recognising kernel entries, labels, declarations (skipped), and
//! instructions.

use crate::ast::*;

/// A parse error with a human-readable message.
#[derive(Debug, thiserror::Error)]
#[error("PTX parse error: {0}")]
pub struct ParseError(pub String);

type PResult<T> = Result<T, ParseError>;

/// Structural punctuation that always tokenizes as its own token.
fn is_delim(c: char) -> bool {
    matches!(c, '(' | ')' | '{' | '}' | '[' | ']' | ',' | ';' | '@' | ':')
}

/// True if only spaces or tabs precede byte `i` on its line.
fn at_line_start(bytes: &[u8], i: usize) -> bool {
    bytes[..i]
        .iter()
        .rev()
        .take_while(|b| **b != b'\n')
        .all(|b| *b == b' ' || *b == b'\t')
}

/// Tokenize PTX source into words and single-char delimiters, stripping `//`
/// line comments and `/* */` block comments.
fn tokenize(src: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    let n = bytes.len();
    let mut word = String::new();
    let flush = |word: &mut String, toks: &mut Vec<String>| {
        if !word.is_empty() {
            toks.push(std::mem::take(word));
        }
    };
    while i < n {
        let c = bytes[i] as char;
        // comments
        if c == '/' && i + 1 < n && bytes[i + 1] as char == '/' {
            flush(&mut word, &mut toks);
            while i < n && bytes[i] as char != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < n && bytes[i + 1] as char == '*' {
            flush(&mut word, &mut toks);
            i += 2;
            while i + 1 < n && !(bytes[i] as char == '*' && bytes[i + 1] as char == '/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        if c.is_whitespace() {
            flush(&mut word, &mut toks);
            i += 1;
            continue;
        }
        // Debug-info directives (`.loc 1 9 9`, `.file 1 "kernel.py"`) are
        // line-oriented and end without a `;`. Drop the whole line so they do
        // not swallow the next instruction (Triton and nvcc emit them by
        // default).
        if c == '.' && word.is_empty() && at_line_start(bytes, i) {
            let rest = &src[i..];
            if rest.starts_with(".loc") || rest.starts_with(".file") {
                let after = rest
                    .as_bytes()
                    .get(if rest.starts_with(".loc") { 4 } else { 5 });
                if after.map_or(true, |b| (*b as char).is_whitespace()) {
                    while i < n && bytes[i] as char != '\n' {
                        i += 1;
                    }
                    continue;
                }
            }
        }
        if is_delim(c) {
            flush(&mut word, &mut toks);
            toks.push(c.to_string());
            i += 1;
            continue;
        }
        word.push(c);
        i += 1;
    }
    flush(&mut word, &mut toks);
    toks
}

/// Cursor over a token stream.
struct Cursor {
    toks: Vec<String>,
    pos: usize,
}

impl Cursor {
    fn new(toks: Vec<String>) -> Self {
        Self { toks, pos: 0 }
    }
    fn peek(&self) -> Option<&str> {
        self.toks.get(self.pos).map(|s| s.as_str())
    }
    fn next(&mut self) -> Option<String> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, tok: &str) -> PResult<()> {
        match self.next() {
            Some(t) if t == tok => Ok(()),
            other => Err(ParseError(format!(
                "expected `{tok}`, found {other:?} at token {}",
                self.pos
            ))),
        }
    }
}

/// Parse a PTX module.
pub fn parse_module(src: &str) -> PResult<Module> {
    let mut cur = Cursor::new(tokenize(src));
    let mut kernels = Vec::new();
    while let Some(tok) = cur.peek() {
        if tok == ".entry" {
            cur.next();
            kernels.push(parse_kernel(&mut cur)?);
        } else {
            // skip everything that isn't a kernel entry (directives, .func, ...)
            cur.next();
        }
    }
    Ok(Module { kernels })
}

fn parse_kernel(cur: &mut Cursor) -> PResult<Kernel> {
    let name = cur
        .next()
        .ok_or_else(|| ParseError("expected kernel name after .entry".into()))?;

    let mut params = Vec::new();
    // params are optional but nvcc always emits parens
    if cur.peek() == Some("(") {
        cur.expect("(")?;
        while cur.peek() != Some(")") {
            if cur.peek() == Some(",") {
                cur.next();
                continue;
            }
            // .param [.align N] .<type> <name>[<array>]
            cur.expect(".param")?;
            let mut ty = PtxType::U64;
            let mut pname = String::new();
            while let Some(t) = cur.peek() {
                if t == "," || t == ")" {
                    break;
                }
                let t = cur.next().unwrap();
                if let Some(stripped) = t.strip_prefix('.') {
                    if let Some(parsed) = PtxType::parse(stripped) {
                        ty = parsed;
                    }
                    // .align etc. ignored
                } else if t
                    .chars()
                    .next()
                    .map(|c| c.is_ascii_digit())
                    .unwrap_or(false)
                {
                    // an alignment number — ignore
                } else {
                    // the parameter name (strip any [..] suffix)
                    pname = t.split('[').next().unwrap_or(&t).to_string();
                }
            }
            params.push(Param { name: pname, ty });
        }
        cur.expect(")")?;
    }

    // optional performance directives before the body, e.g. .maxntid, .reqntid
    while let Some(t) = cur.peek() {
        if t == "{" {
            break;
        }
        cur.next();
    }
    cur.expect("{")?;

    let body = parse_body(cur)?;
    Ok(Kernel { name, params, body })
}

/// Parse a kernel body up to (and consuming) the matching `}`.
fn parse_body(cur: &mut Cursor) -> PResult<Vec<Stmt>> {
    let mut stmts = Vec::new();
    loop {
        let Some(tok) = cur.peek() else {
            return Err(ParseError("unexpected EOF in kernel body".into()));
        };
        if tok == "}" {
            cur.next();
            break;
        }
        if tok == "{" {
            // nested scope — recurse and splice
            cur.next();
            let inner = parse_body(cur)?;
            stmts.extend(inner);
            continue;
        }
        // register / memory declarations: `.reg .f32 %f<5>;` etc — skip.
        if tok.starts_with('.') {
            skip_to_semi(cur);
            continue;
        }
        // label: `WORD :`
        if !tok.starts_with('@') {
            // peek one ahead for a colon
            if cur.toks.get(cur.pos + 1).map(|s| s.as_str()) == Some(":") {
                let label = cur.next().unwrap();
                cur.expect(":")?;
                stmts.push(Stmt::Label(label));
                continue;
            }
        }
        // otherwise: an instruction
        let inst = parse_instruction(cur)?;
        stmts.push(Stmt::Inst(inst));
    }
    Ok(stmts)
}

fn skip_to_semi(cur: &mut Cursor) {
    while let Some(t) = cur.next() {
        if t == ";" {
            break;
        }
    }
}

fn parse_instruction(cur: &mut Cursor) -> PResult<Instruction> {
    let mut pred = None;
    if cur.peek() == Some("@") {
        cur.next();
        let p = cur
            .next()
            .ok_or_else(|| ParseError("expected predicate register after @".into()))?;
        let (negated, reg) = if let Some(rest) = p.strip_prefix('!') {
            (true, rest.to_string())
        } else {
            (false, p)
        };
        pred = Some(Predicate { reg, negated });
    }

    let head = cur
        .next()
        .ok_or_else(|| ParseError("expected opcode".into()))?;
    let mut parts = head.split('.');
    let opcode = parts.next().unwrap().to_string();
    let modifiers: Vec<String> = parts.map(|s| s.to_string()).collect();

    let mut operands = Vec::new();
    while let Some(tok) = cur.peek() {
        if tok == ";" {
            cur.next();
            break;
        }
        if tok == "," {
            cur.next();
            continue;
        }
        operands.push(parse_operand(cur)?);
    }

    Ok(Instruction {
        pred,
        opcode,
        modifiers,
        operands,
    })
}

fn parse_operand(cur: &mut Cursor) -> PResult<Operand> {
    let tok = cur
        .next()
        .ok_or_else(|| ParseError("expected operand".into()))?;

    if tok == "[" {
        // memory: `[base+off]`, also written with spaces as `[ base + off ]`
        // (Triton's inline-asm loads). Join everything up to `]`.
        let mut inner = String::new();
        loop {
            let t = cur
                .next()
                .ok_or_else(|| ParseError("expected `]` to close an address".into()))?;
            if t == "]" {
                break;
            }
            inner.push_str(&t);
        }
        if inner.is_empty() {
            return Err(ParseError("expected address inside []".into()));
        }
        return Ok(parse_mem(&inner.replace("+-", "-")));
    }

    if tok == "{" {
        // vector operand `{ %r1, %r2 }`. A one-element vector (`{ %r1 }`, as
        // Triton emits for scalar masked loads) is the scalar itself; wider
        // vectors are not supported yet.
        let mut elems = Vec::new();
        loop {
            let t = cur
                .next()
                .ok_or_else(|| ParseError("expected `}` to close a vector operand".into()))?;
            match t.as_str() {
                "}" => break,
                "," => continue,
                _ => elems.push(parse_atom(&t)?),
            }
        }
        return match elems.len() {
            1 => Ok(elems.pop().unwrap()),
            n => Err(ParseError(format!(
                "vector operands with {n} elements are not supported"
            ))),
        };
    }

    parse_atom(&tok)
}

/// Parse a `[base+off]` inner token into a memory operand.
fn parse_mem(inner: &str) -> Operand {
    let (base, offset) = split_offset(inner);
    if let Some(reg) = base.strip_prefix('%') {
        Operand::Mem {
            base: format!("%{reg}"),
            offset,
        }
    } else {
        Operand::MemSym {
            sym: base.to_string(),
            offset,
        }
    }
}

/// Split `base+4` / `base-8` / `base` into (base, offset).
fn split_offset(s: &str) -> (&str, i64) {
    // find a +/- that is not the first char
    for (i, c) in s.char_indices() {
        if i > 0 && (c == '+' || c == '-') {
            let (b, o) = s.split_at(i);
            let off = o.parse::<i64>().unwrap_or(0);
            return (b, off);
        }
    }
    (s, 0)
}

fn parse_atom(tok: &str) -> PResult<Operand> {
    // special register: %tid.x, %ntid.y, %ctaid.z, %nctaid.x
    if let Some(sp) = parse_special(tok) {
        return Ok(Operand::Special(sp));
    }
    if let Some(reg) = tok.strip_prefix('%') {
        return Ok(Operand::Reg(format!("%{reg}")));
    }
    if let Some(v) = parse_number(tok) {
        return Ok(v);
    }
    Ok(Operand::Sym(tok.to_string()))
}

fn dim(axis: &str) -> u8 {
    match axis {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        _ => 0,
    }
}

fn parse_special(tok: &str) -> Option<Special> {
    let (name, axis) = tok.rsplit_once('.')?;
    let d = dim(axis);
    Some(match name {
        "%tid" => Special::Tid(d),
        "%ntid" => Special::Ntid(d),
        "%ctaid" => Special::Ctaid(d),
        "%nctaid" => Special::Nctaid(d),
        _ => return None,
    })
}

/// Parse a numeric immediate: `0f<hex>` (f32 bits), `0d<hex>` (f64 bits),
/// `0x<hex>` (int), or decimal int.
fn parse_number(tok: &str) -> Option<Operand> {
    if let Some(hex) = tok.strip_prefix("0f").or_else(|| tok.strip_prefix("0F")) {
        let bits = u32::from_str_radix(hex, 16).ok()?;
        return Some(Operand::ImmFloat(f32::from_bits(bits) as f64));
    }
    if let Some(hex) = tok.strip_prefix("0d").or_else(|| tok.strip_prefix("0D")) {
        let bits = u64::from_str_radix(hex, 16).ok()?;
        return Some(Operand::ImmFloat(f64::from_bits(bits)));
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        return Some(Operand::ImmInt(i64::from_str_radix(hex, 16).ok()?));
    }
    if let Some(hex) = tok.strip_prefix("-0x").or_else(|| tok.strip_prefix("-0X")) {
        return Some(Operand::ImmInt(-(i64::from_str_radix(hex, 16).ok()?)));
    }
    if let Ok(i) = tok.parse::<i64>() {
        return Some(Operand::ImmInt(i));
    }
    // a plain float literal (rare in PTX bodies, but accept it)
    if tok.contains('.') || tok.contains('e') || tok.contains('E') {
        if let Ok(f) = tok.parse::<f64>() {
            return Some(Operand::ImmFloat(f));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const ELTWISE: &str = r#"
    //
    // Generated by NVIDIA NVVM Compiler
    //
    .version 7.5
    .target sm_80
    .address_size 64

    .visible .entry axpy(
        .param .u64 axpy_param_0,   // out
        .param .u64 axpy_param_1,   // x
        .param .f32 axpy_param_2,   // a
        .param .u32 axpy_param_3    // n
    )
    {
        .reg .pred  %p<2>;
        .reg .f32   %f<4>;
        .reg .b32   %r<6>;
        .reg .b64   %rd<8>;

        ld.param.u64    %rd1, [axpy_param_0];
        ld.param.u64    %rd2, [axpy_param_1];
        ld.param.f32    %f1, [axpy_param_2];
        ld.param.u32    %r2, [axpy_param_3];
        mov.u32         %r3, %ctaid.x;
        mov.u32         %r4, %ntid.x;
        mov.u32         %r5, %tid.x;
        mad.lo.s32      %r1, %r3, %r4, %r5;
        setp.ge.s32     %p1, %r1, %r2;
        @%p1 bra        $L__BB0_2;

        cvta.to.global.u64  %rd3, %rd1;
        cvta.to.global.u64  %rd4, %rd2;
        mul.wide.s32    %rd5, %r1, 4;
        add.s64         %rd6, %rd4, %rd5;
        ld.global.f32   %f2, [%rd6];
        add.s64         %rd7, %rd3, %rd5;
        fma.rn.f32      %f3, %f2, %f1, %f1;
        st.global.f32   [%rd7], %f3;

    $L__BB0_2:
        ret;
    }
"#;

    #[test]
    fn tokenize_splits_delims() {
        let toks = tokenize("add.s32 %r1, %r2, 4;");
        assert_eq!(toks, vec!["add.s32", "%r1", ",", "%r2", ",", "4", ";"]);
    }

    #[test]
    fn parses_kernel_signature() {
        let m = parse_module(ELTWISE).unwrap();
        assert_eq!(m.kernels.len(), 1);
        let k = &m.kernels[0];
        assert_eq!(k.name, "axpy");
        assert_eq!(k.params.len(), 4);
        assert_eq!(k.params[0].name, "axpy_param_0");
        assert_eq!(k.params[0].ty, PtxType::U64);
        assert_eq!(k.params[2].ty, PtxType::F32);
        assert_eq!(k.params[3].ty, PtxType::U32);
    }

    #[test]
    fn parses_instructions_labels_and_predicate() {
        let m = parse_module(ELTWISE).unwrap();
        let k = &m.kernels[0];
        // a label exists and is resolvable
        assert!(k.label_index("$L__BB0_2").is_some());

        // find the predicated branch
        let bra = k.body.iter().find_map(|s| match s {
            Stmt::Inst(i) if i.opcode == "bra" => Some(i),
            _ => None,
        });
        let bra = bra.expect("bra present");
        let p = bra.pred.as_ref().expect("predicated");
        assert_eq!(p.reg, "%p1");
        assert!(!p.negated);
        assert_eq!(bra.operands[0], Operand::Sym("$L__BB0_2".into()));

        // mad.lo.s32 %r1, %r3, %r4, %r5
        let mad = k.body.iter().find_map(|s| match s {
            Stmt::Inst(i) if i.opcode == "mad" => Some(i),
            _ => None,
        });
        let mad = mad.expect("mad present");
        assert_eq!(mad.modifiers, vec!["lo", "s32"]);
        assert_eq!(mad.operands.len(), 4);
    }

    #[test]
    fn parses_special_regs_and_memory() {
        let m = parse_module(ELTWISE).unwrap();
        let k = &m.kernels[0];
        // mov.u32 %r3, %ctaid.x
        let movs: Vec<_> = k
            .body
            .iter()
            .filter_map(|s| match s {
                Stmt::Inst(i) if i.opcode == "mov" => Some(i),
                _ => None,
            })
            .collect();
        assert!(movs
            .iter()
            .any(|i| i.operands[1] == Operand::Special(Special::Ctaid(0))));
        assert!(movs
            .iter()
            .any(|i| i.operands[1] == Operand::Special(Special::Tid(0))));

        // ld.global.f32 %f2, [%rd6]
        let ldg = k.body.iter().find_map(|s| match s {
            Stmt::Inst(i) if i.opcode == "ld" && i.has_mod("global") => Some(i),
            _ => None,
        });
        let ldg = ldg.expect("ld.global present");
        assert_eq!(
            ldg.operands[1],
            Operand::Mem {
                base: "%rd6".into(),
                offset: 0
            }
        );
    }

    #[test]
    fn parses_spaced_address_and_single_element_vector() {
        // Triton's inline-asm masked load: spaces inside `[]` and a
        // one-element `{ }` destination.
        const SRC: &str = r#"
            .visible .entry k(.param .u64 .ptr .global .align 1 k_param_0)
            {
                .reg .pred %p<2>;
                .reg .b32 %r<3>;
                .reg .b64 %rd<3>;
                @%p1 ld.global.b32 { %r1 }, [ %rd1 + 8 ];
                st.global.b32 [ %rd2 + -4 ], { %r1 };
                ret;
            }
        "#;
        let m = parse_module(SRC).unwrap();
        let insts: Vec<_> = m.kernels[0]
            .body
            .iter()
            .filter_map(|s| match s {
                Stmt::Inst(i) => Some(i),
                _ => None,
            })
            .collect();
        assert_eq!(insts[0].operands[0], Operand::Reg("%r1".into()));
        assert_eq!(
            insts[0].operands[1],
            Operand::Mem {
                base: "%rd1".into(),
                offset: 8
            }
        );
        assert_eq!(
            insts[1].operands[0],
            Operand::Mem {
                base: "%rd2".into(),
                offset: -4
            }
        );
        assert_eq!(insts[1].operands[1], Operand::Reg("%r1".into()));
    }

    #[test]
    fn rejects_wide_vector_operands() {
        const SRC: &str = r#"
            .visible .entry k(.param .u64 k_param_0)
            {
                ld.global.v2.b32 { %r1, %r2 }, [%rd1];
                ret;
            }
        "#;
        assert!(parse_module(SRC).is_err());
    }

    #[test]
    fn parses_float_immediate() {
        // 0f3F800000 == 1.0
        assert_eq!(parse_number("0f3F800000"), Some(Operand::ImmFloat(1.0)));
        assert_eq!(parse_number("0x10"), Some(Operand::ImmInt(16)));
        assert_eq!(parse_number("-5"), Some(Operand::ImmInt(-5)));
    }
}
