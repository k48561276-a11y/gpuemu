//! A functional (correctness-focused) SIMT interpreter for the scalar subset.
//!
//! Global memory is a single flat byte address space; bound buffers are placed
//! into it and pointer params carry their base address. Each thread runs the
//! kernel body sequentially over a program counter; there is no cross-thread
//! interleaving, so `bar.sync` is a no-op — correct for elementwise kernels
//! with no cross-thread shared-memory dependencies (the current scope).

use std::collections::HashMap;

use crate::ast::*;

/// A runtime error during interpretation.
#[derive(Debug, thiserror::Error)]
pub enum PtxError {
    #[error("kernel not found: {0}")]
    KernelNotFound(String),
    #[error("param count mismatch: kernel {kernel} expects {expected}, got {got}")]
    ParamCount {
        kernel: String,
        expected: usize,
        got: usize,
    },
    #[error("unknown parameter reference: {0}")]
    UnknownParam(String),
    #[error("out-of-bounds memory access at address {addr} (len {len})")]
    Oob { addr: u64, len: usize },
    #[error("unsupported instruction: {0}")]
    Unsupported(String),
    #[error("instruction budget exceeded (possible infinite loop)")]
    BudgetExceeded,
    #[error("branch to unknown label: {0}")]
    UnknownLabel(String),
}

type RResult<T> = Result<T, PtxError>;

/// A typed global-memory buffer bound to a kernel pointer parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct Buffer {
    pub bytes: Vec<u8>,
}

impl Buffer {
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }
    pub fn f32(v: Vec<f32>) -> Self {
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        Self { bytes }
    }
    pub fn f64(v: Vec<f64>) -> Self {
        let mut bytes = Vec::with_capacity(v.len() * 8);
        for x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        Self { bytes }
    }
    pub fn zeros(len_bytes: usize) -> Self {
        Self {
            bytes: vec![0u8; len_bytes],
        }
    }
    /// Decode the buffer as `f32` values.
    pub fn as_f32(&self) -> Vec<f32> {
        self.bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    /// Decode the buffer as `f64` values.
    pub fn as_f64(&self) -> Vec<f64> {
        self.bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

/// A value bound to a kernel parameter.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamValue {
    /// A pointer parameter backed by a global-memory buffer.
    Buffer(Buffer),
    F32(f32),
    F64(f64),
    U32(u32),
    U64(u64),
    S32(i32),
}

/// Grid / block launch geometry.
#[derive(Debug, Clone, Copy)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

impl LaunchConfig {
    /// A 1-D launch: `grid` blocks of `block` threads.
    pub fn linear(grid: u32, block: u32) -> Self {
        Self {
            grid: [grid, 1, 1],
            block: [block, 1, 1],
        }
    }
}

/// The interpreter over a parsed module.
pub struct Interpreter<'m> {
    module: &'m Module,
    budget: u64,
}

impl<'m> Interpreter<'m> {
    pub fn new(module: &'m Module) -> Self {
        Self {
            module,
            budget: 10_000_000,
        }
    }

    /// Per-thread instruction budget (infinite-loop guard).
    pub fn with_budget(mut self, budget: u64) -> Self {
        self.budget = budget;
        self
    }

    /// Launch a kernel. Consumes `params`; returns the final state of each
    /// parameter's buffer (`Some` for `Buffer` params, `None` for scalars),
    /// aligned to the kernel's parameter order.
    pub fn launch(
        &self,
        kernel_name: &str,
        cfg: LaunchConfig,
        params: Vec<ParamValue>,
    ) -> RResult<Vec<Option<Buffer>>> {
        let kernel = self
            .module
            .kernel(kernel_name)
            .ok_or_else(|| PtxError::KernelNotFound(kernel_name.to_string()))?;
        if params.len() != kernel.params.len() {
            return Err(PtxError::ParamCount {
                kernel: kernel_name.to_string(),
                expected: kernel.params.len(),
                got: params.len(),
            });
        }

        // Lay out buffers into a flat global address space (start at 256 so
        // address 0 stays null; 256-byte align each allocation).
        let mut mem = Global::new();
        let mut resolved: HashMap<String, u64> = HashMap::new();
        let mut buffer_addr: Vec<Option<(u64, usize)>> = Vec::with_capacity(params.len());

        for (p, def) in params.iter().zip(&kernel.params) {
            let bits = match p {
                ParamValue::Buffer(b) => {
                    let (addr, len) = mem.alloc(&b.bytes);
                    buffer_addr.push(Some((addr, len)));
                    addr
                }
                other => {
                    buffer_addr.push(None);
                    scalar_bits(other)
                }
            };
            resolved.insert(def.name.clone(), bits);
        }

        // Run every thread in the grid.
        for bz in 0..cfg.grid[2] {
            for by in 0..cfg.grid[1] {
                for bx in 0..cfg.grid[0] {
                    for tz in 0..cfg.block[2] {
                        for ty in 0..cfg.block[1] {
                            for tx in 0..cfg.block[0] {
                                let ctx = ThreadCtx {
                                    tid: [tx, ty, tz],
                                    ntid: cfg.block,
                                    ctaid: [bx, by, bz],
                                    nctaid: cfg.grid,
                                };
                                self.run_thread(kernel, &ctx, &resolved, &mut mem)?;
                            }
                        }
                    }
                }
            }
        }

        // Read back the buffers.
        let mut out = Vec::with_capacity(params.len());
        for slot in &buffer_addr {
            match slot {
                Some((addr, len)) => {
                    out.push(Some(Buffer::from_bytes(mem.read_range(*addr, *len))))
                }
                None => out.push(None),
            }
        }
        Ok(out)
    }

    fn run_thread(
        &self,
        kernel: &Kernel,
        ctx: &ThreadCtx,
        params: &HashMap<String, u64>,
        mem: &mut Global,
    ) -> RResult<()> {
        let mut regs: HashMap<String, u64> = HashMap::new();
        let mut pc = 0usize;
        let mut steps = 0u64;

        while pc < kernel.body.len() {
            steps += 1;
            if steps > self.budget {
                return Err(PtxError::BudgetExceeded);
            }
            match &kernel.body[pc] {
                Stmt::Label(_) => {
                    pc += 1;
                }
                Stmt::Inst(inst) => {
                    // predicate guard
                    if let Some(p) = &inst.pred {
                        let val = *regs.get(&p.reg).unwrap_or(&0) != 0;
                        let take = if p.negated { !val } else { val };
                        if !take {
                            pc += 1;
                            continue;
                        }
                    }
                    match self.exec(inst, kernel, ctx, params, &mut regs, mem)? {
                        Flow::Next => pc += 1,
                        Flow::Jump(idx) => pc = idx,
                        Flow::Ret => break,
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn exec(
        &self,
        inst: &Instruction,
        kernel: &Kernel,
        ctx: &ThreadCtx,
        params: &HashMap<String, u64>,
        regs: &mut HashMap<String, u64>,
        mem: &mut Global,
    ) -> RResult<Flow> {
        let ty = inst.ty().unwrap_or(PtxType::B32);
        let ops = &inst.operands;

        match inst.opcode.as_str() {
            "ret" => return Ok(Flow::Ret),
            "bra" => {
                let target = sym_name(&ops[0])?;
                let idx = kernel
                    .label_index(&target)
                    .ok_or_else(|| PtxError::UnknownLabel(target.clone()))?;
                return Ok(Flow::Jump(idx));
            }
            "bar" => { /* bar.sync: no-op in the sequential model */ }
            "mov" => {
                let dst = reg_name(&ops[0])?;
                let bits = self.eval_bits(&ops[1], ty, ctx, regs);
                regs.insert(dst, bits);
            }
            "cvta" => {
                // address-space cast: identity in a flat address space
                let dst = reg_name(&ops[0])?;
                let bits = self.eval_bits(&ops[1], ty, ctx, regs);
                regs.insert(dst, bits);
            }
            "ld" => {
                let dst = reg_name(&ops[0])?;
                let bits = if inst.has_mod("param") {
                    self.load_param(&ops[1], params)?
                } else {
                    let addr = self.mem_addr(&ops[1], regs)?;
                    mem.load(addr, ty.size_bytes())?
                };
                regs.insert(dst, bits);
            }
            "st" => {
                let addr = self.mem_addr(&ops[0], regs)?;
                let bits = self.eval_bits(&ops[1], ty, ctx, regs);
                mem.store(addr, bits, ty.size_bytes())?;
            }
            "cvt" => {
                let dst = reg_name(&ops[0])?;
                self.exec_cvt(inst, dst, &ops[1], regs)?;
            }
            "setp" => {
                let dst = reg_name(&ops[0])?;
                let res = self.exec_setp(inst, &ops[1], &ops[2], ctx, regs);
                regs.insert(dst, res as u64);
            }
            "selp" => {
                let dst = reg_name(&ops[0])?;
                let cond = *regs.get(&reg_name(&ops[3])?).unwrap_or(&0) != 0;
                let src = if cond { &ops[1] } else { &ops[2] };
                let bits = self.eval_bits(src, ty, ctx, regs);
                regs.insert(dst, bits);
            }
            _ => {
                if let Some(bits) = self.exec_arith(inst, ty, ctx, regs)? {
                    let dst = reg_name(&ops[0])?;
                    regs.insert(dst, bits);
                } else {
                    return Err(PtxError::Unsupported(format!(
                        "{}{}",
                        inst.opcode,
                        inst.modifiers
                            .iter()
                            .map(|m| format!(".{m}"))
                            .collect::<String>()
                    )));
                }
            }
        }
        Ok(Flow::Next)
    }

    /// Arithmetic / math ops that write a single destination register.
    fn exec_arith(
        &self,
        inst: &Instruction,
        ty: PtxType,
        ctx: &ThreadCtx,
        regs: &mut HashMap<String, u64>,
    ) -> RResult<Option<u64>> {
        let ops = &inst.operands;
        let op = inst.opcode.as_str();

        if ty.is_float() {
            let a = || self.eval_f(&ops[1], ty, ctx, regs);
            let b = || self.eval_f(&ops[2], ty, ctx, regs);
            let val = match op {
                "add" => a() + b(),
                "sub" => a() - b(),
                "mul" => a() * b(),
                "div" => a() / b(),
                "min" => a().min(b()),
                "max" => a().max(b()),
                "neg" => -a(),
                "abs" => a().abs(),
                "sqrt" => a().sqrt(),
                "rsqrt" => 1.0 / a().sqrt(),
                "rcp" => 1.0 / a(),
                "ex2" => a().exp2(),
                "lg2" => a().log2(),
                "sin" => a().sin(),
                "cos" => a().cos(),
                "fma" | "mad" => a() * b() + self.eval_f(&ops[3], ty, ctx, regs),
                _ => return Ok(None),
            };
            return Ok(Some(float_bits(val, ty)));
        }

        // integer
        let ai = || self.eval_i(&ops[1], ty, ctx, regs);
        let bi = || self.eval_i(&ops[2], ty, ctx, regs);
        let val: i128 = match op {
            "add" => ai() + bi(),
            "sub" => ai() - bi(),
            // Full product; `.wide` keeps 64 bits, `.lo` is masked on write below.
            "mul" => ai() * bi(),
            "mad" => {
                let full = ai() * bi();
                full + self.eval_i(&ops[3], ty, ctx, regs)
            }
            "div" => {
                let d = bi();
                if d == 0 {
                    0
                } else {
                    ai() / d
                }
            }
            "rem" => {
                let d = bi();
                if d == 0 {
                    0
                } else {
                    ai() % d
                }
            }
            "min" => ai().min(bi()),
            "max" => ai().max(bi()),
            "and" => ai() & bi(),
            "or" => ai() | bi(),
            "xor" => ai() ^ bi(),
            "shl" => ai() << (bi() & 63),
            "shr" => ai() >> (bi() & 63),
            "neg" => -ai(),
            _ => return Ok(None),
        };
        // `.wide` produces a 64-bit result; otherwise mask to the op type width.
        let out_ty = if inst.has_mod("wide") {
            if ty.is_signed() {
                PtxType::S64
            } else {
                PtxType::U64
            }
        } else {
            ty
        };
        Ok(Some(int_bits(val, out_ty)))
    }

    fn exec_cvt(
        &self,
        inst: &Instruction,
        dst: String,
        src: &Operand,
        regs: &mut HashMap<String, u64>,
    ) -> RResult<()> {
        // cvt.<dst_ty>.<src_ty> — modifiers may include rounding (rn/rz/...)
        let types: Vec<PtxType> = inst
            .modifiers
            .iter()
            .filter_map(|m| PtxType::parse(m))
            .collect();
        let (dst_ty, src_ty) = match types.as_slice() {
            [d, s, ..] => (*d, *s),
            [d] => (*d, *d),
            [] => (PtxType::B32, PtxType::B32),
        };
        let bits = if src_ty.is_float() && !dst_ty.is_float() {
            // float -> int (truncate toward zero unless rni, but rn common)
            let f = self.eval_f(src, src_ty, &ThreadCtx::zero(), regs);
            int_bits(f as i128, dst_ty)
        } else if !src_ty.is_float() && dst_ty.is_float() {
            let i = self.eval_i(src, src_ty, &ThreadCtx::zero(), regs);
            float_bits(i as f64, dst_ty)
        } else if src_ty.is_float() && dst_ty.is_float() {
            let f = self.eval_f(src, src_ty, &ThreadCtx::zero(), regs);
            float_bits(f, dst_ty)
        } else {
            // int -> int: reinterpret through i128 with sign of source
            let i = self.eval_i(src, src_ty, &ThreadCtx::zero(), regs);
            int_bits(i, dst_ty)
        };
        regs.insert(dst, bits);
        Ok(())
    }

    fn exec_setp(
        &self,
        inst: &Instruction,
        a: &Operand,
        b: &Operand,
        ctx: &ThreadCtx,
        regs: &HashMap<String, u64>,
    ) -> bool {
        let ty = inst.ty().unwrap_or(PtxType::S32);
        let cmp = inst
            .modifiers
            .iter()
            .find(|m| {
                matches!(
                    m.as_str(),
                    "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "lo" | "ls" | "hi" | "hs"
                )
            })
            .cloned()
            .unwrap_or_else(|| "eq".to_string());
        if ty.is_float() {
            let (x, y) = (self.eval_f(a, ty, ctx, regs), self.eval_f(b, ty, ctx, regs));
            match cmp.as_str() {
                "eq" => x == y,
                "ne" => x != y,
                "lt" => x < y,
                "le" => x <= y,
                "gt" => x > y,
                "ge" => x >= y,
                _ => false,
            }
        } else {
            let (x, y) = (self.eval_i(a, ty, ctx, regs), self.eval_i(b, ty, ctx, regs));
            match cmp.as_str() {
                "eq" => x == y,
                "ne" => x != y,
                "lt" | "lo" => x < y,
                "le" | "ls" => x <= y,
                "gt" | "hi" => x > y,
                "ge" | "hs" => x >= y,
                _ => false,
            }
        }
    }

    // --- operand evaluation --------------------------------------------------

    fn load_param(&self, op: &Operand, params: &HashMap<String, u64>) -> RResult<u64> {
        let name = match op {
            Operand::MemSym { sym, .. } => sym.clone(),
            Operand::Sym(s) => s.clone(),
            Operand::Mem { base, .. } => base.clone(),
            _ => return Err(PtxError::UnknownParam(format!("{op:?}"))),
        };
        params
            .get(&name)
            .copied()
            .ok_or(PtxError::UnknownParam(name))
    }

    fn mem_addr(&self, op: &Operand, regs: &HashMap<String, u64>) -> RResult<u64> {
        match op {
            Operand::Mem { base, offset } => {
                let b = *regs.get(base).unwrap_or(&0);
                Ok((b as i64 + offset) as u64)
            }
            _ => Err(PtxError::Unsupported(format!("address operand {op:?}"))),
        }
    }

    /// Evaluate an operand as raw bits (integers / addresses / special regs).
    fn eval_bits(
        &self,
        op: &Operand,
        ty: PtxType,
        ctx: &ThreadCtx,
        regs: &HashMap<String, u64>,
    ) -> u64 {
        match op {
            Operand::Reg(r) => *regs.get(r).unwrap_or(&0),
            Operand::ImmInt(i) => *i as u64,
            Operand::ImmFloat(f) => float_bits(*f, ty),
            Operand::Special(s) => ctx.special(*s) as u64,
            _ => 0,
        }
    }

    fn eval_f(
        &self,
        op: &Operand,
        ty: PtxType,
        ctx: &ThreadCtx,
        regs: &HashMap<String, u64>,
    ) -> f64 {
        match op {
            Operand::ImmFloat(f) => *f,
            Operand::ImmInt(i) => *i as f64,
            Operand::Special(s) => ctx.special(*s) as f64,
            Operand::Reg(r) => {
                let bits = *regs.get(r).unwrap_or(&0);
                if ty == PtxType::F64 {
                    f64::from_bits(bits)
                } else {
                    f32::from_bits(bits as u32) as f64
                }
            }
            _ => 0.0,
        }
    }

    fn eval_i(
        &self,
        op: &Operand,
        ty: PtxType,
        ctx: &ThreadCtx,
        regs: &HashMap<String, u64>,
    ) -> i128 {
        match op {
            Operand::ImmInt(i) => *i as i128,
            Operand::ImmFloat(f) => *f as i128,
            Operand::Special(s) => ctx.special(*s) as i128,
            Operand::Reg(r) => as_int(*regs.get(r).unwrap_or(&0), ty),
            _ => 0,
        }
    }
}

/// Control-flow outcome of executing one instruction.
enum Flow {
    Next,
    Jump(usize),
    Ret,
}

/// Per-thread grid/block coordinates.
struct ThreadCtx {
    tid: [u32; 3],
    ntid: [u32; 3],
    ctaid: [u32; 3],
    nctaid: [u32; 3],
}

impl ThreadCtx {
    fn zero() -> Self {
        ThreadCtx {
            tid: [0; 3],
            ntid: [1; 3],
            ctaid: [0; 3],
            nctaid: [1; 3],
        }
    }
    fn special(&self, s: Special) -> u32 {
        match s {
            Special::Tid(d) => self.tid[d as usize],
            Special::Ntid(d) => self.ntid[d as usize],
            Special::Ctaid(d) => self.ctaid[d as usize],
            Special::Nctaid(d) => self.nctaid[d as usize],
        }
    }
}

/// Flat global memory.
struct Global {
    bytes: Vec<u8>,
}

impl Global {
    fn new() -> Self {
        // reserve a null page so address 0 is never a valid allocation
        Self {
            bytes: vec![0u8; 256],
        }
    }
    /// Allocate `data` (256-byte aligned) and return `(base_addr, len)`.
    fn alloc(&mut self, data: &[u8]) -> (u64, usize) {
        let pad = (256 - (self.bytes.len() % 256)) % 256;
        self.bytes.resize(self.bytes.len() + pad, 0);
        let addr = self.bytes.len() as u64;
        self.bytes.extend_from_slice(data);
        (addr, data.len())
    }
    fn load(&self, addr: u64, width: usize) -> RResult<u64> {
        let a = addr as usize;
        if a + width > self.bytes.len() {
            return Err(PtxError::Oob {
                addr,
                len: self.bytes.len(),
            });
        }
        let mut buf = [0u8; 8];
        buf[..width].copy_from_slice(&self.bytes[a..a + width]);
        Ok(u64::from_le_bytes(buf))
    }
    fn store(&mut self, addr: u64, bits: u64, width: usize) -> RResult<()> {
        let a = addr as usize;
        if a + width > self.bytes.len() {
            return Err(PtxError::Oob {
                addr,
                len: self.bytes.len(),
            });
        }
        self.bytes[a..a + width].copy_from_slice(&bits.to_le_bytes()[..width]);
        Ok(())
    }
    fn read_range(&self, addr: u64, len: usize) -> Vec<u8> {
        let a = addr as usize;
        self.bytes[a..a + len].to_vec()
    }
}

// --- bit helpers -------------------------------------------------------------

fn scalar_bits(p: &ParamValue) -> u64 {
    match p {
        ParamValue::F32(v) => v.to_bits() as u64,
        ParamValue::F64(v) => v.to_bits(),
        ParamValue::U32(v) => *v as u64,
        ParamValue::U64(v) => *v,
        ParamValue::S32(v) => *v as u32 as u64,
        ParamValue::Buffer(_) => 0,
    }
}

/// Interpret raw register bits as a signed/unsigned integer of `ty`'s width.
fn as_int(bits: u64, ty: PtxType) -> i128 {
    let w = ty.size_bytes();
    if w >= 8 {
        return if ty.is_signed() {
            (bits as i64) as i128
        } else {
            bits as i128
        };
    }
    let mask = (1u64 << (w * 8)) - 1;
    let v = bits & mask;
    if ty.is_signed() {
        let shift = 64 - w * 8;
        (((v << shift) as i64) >> shift) as i128
    } else {
        v as i128
    }
}

/// Pack an integer value into raw register bits, truncated to `ty`'s width.
fn int_bits(val: i128, ty: PtxType) -> u64 {
    let w = ty.size_bytes();
    let v = val as u64;
    if w >= 8 {
        v
    } else {
        v & ((1u64 << (w * 8)) - 1)
    }
}

/// Pack a float value into raw register bits for `ty` (f32 in the low 32 bits).
fn float_bits(val: f64, ty: PtxType) -> u64 {
    match ty {
        PtxType::F64 => val.to_bits(),
        _ => (val as f32).to_bits() as u64,
    }
}

fn reg_name(op: &Operand) -> RResult<String> {
    match op {
        Operand::Reg(r) => Ok(r.clone()),
        _ => Err(PtxError::Unsupported(format!(
            "expected register, got {op:?}"
        ))),
    }
}

fn sym_name(op: &Operand) -> RResult<String> {
    match op {
        Operand::Sym(s) => Ok(s.clone()),
        _ => Err(PtxError::Unsupported(format!(
            "expected symbol, got {op:?}"
        ))),
    }
}
