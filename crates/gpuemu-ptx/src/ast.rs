//! PTX abstract syntax tree.
//!
//! A deliberately small model covering the scalar/elementwise subset a compiler
//! like smid emits for pointwise kernels: kernel entry + params, register
//! declarations, and a flat instruction list with labels and predication.
//! Tensor-core (WMMA), shared-memory tiling, and warp reductions are future
//! extensions layered on the same AST + interpreter.

/// PTX fundamental type of an instruction / operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtxType {
    U8,
    U16,
    U32,
    U64,
    S8,
    S16,
    S32,
    S64,
    F32,
    F64,
    B16,
    B32,
    B64,
    Pred,
}

impl PtxType {
    /// Width in bytes of a value of this type (predicate = 1).
    pub fn size_bytes(self) -> usize {
        match self {
            PtxType::U8 | PtxType::S8 | PtxType::Pred => 1,
            PtxType::U16 | PtxType::S16 | PtxType::B16 => 2,
            PtxType::U32 | PtxType::S32 | PtxType::B32 | PtxType::F32 => 4,
            PtxType::U64 | PtxType::S64 | PtxType::B64 | PtxType::F64 => 8,
        }
    }

    /// Whether this is a floating-point type.
    pub fn is_float(self) -> bool {
        matches!(self, PtxType::F32 | PtxType::F64)
    }

    /// Whether this is a signed integer type.
    pub fn is_signed(self) -> bool {
        matches!(
            self,
            PtxType::S8 | PtxType::S16 | PtxType::S32 | PtxType::S64
        )
    }

    /// Parse a PTX type token (e.g. `s32`, `f32`, `u64`, `pred`).
    pub fn parse(s: &str) -> Option<PtxType> {
        Some(match s {
            "u8" => PtxType::U8,
            "u16" => PtxType::U16,
            "u32" => PtxType::U32,
            "u64" => PtxType::U64,
            "s8" => PtxType::S8,
            "s16" => PtxType::S16,
            "s32" => PtxType::S32,
            "s64" => PtxType::S64,
            "f32" => PtxType::F32,
            "f64" => PtxType::F64,
            "b16" => PtxType::B16,
            "b32" => PtxType::B32,
            "b64" => PtxType::B64,
            "pred" => PtxType::Pred,
            _ => return None,
        })
    }
}

/// PTX state (memory) space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Space {
    Global,
    Shared,
    Local,
    Param,
    Generic,
}

/// A special (built-in) register — grid/block geometry and indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Special {
    /// `%tid.{x,y,z}` — thread index within the block.
    Tid(u8),
    /// `%ntid.{x,y,z}` — block dimensions.
    Ntid(u8),
    /// `%ctaid.{x,y,z}` — block index within the grid.
    Ctaid(u8),
    /// `%nctaid.{x,y,z}` — grid dimensions.
    Nctaid(u8),
}

/// An instruction operand.
#[derive(Debug, Clone, PartialEq)]
pub enum Operand {
    /// A virtual register, e.g. `%r5`, `%rd2`, `%f1`, `%p1`.
    Reg(String),
    /// An integer immediate.
    ImmInt(i64),
    /// A floating-point immediate (PTX hex-float `0f...`/`0d...` decoded to f64).
    ImmFloat(f64),
    /// A special register reference.
    Special(Special),
    /// A memory reference `[base + offset]` where `base` is a register.
    Mem { base: String, offset: i64 },
    /// A memory reference to a named symbol (e.g. a `.param` name) `[name+off]`.
    MemSym { sym: String, offset: i64 },
    /// A bare symbol / kernel-param name.
    Sym(String),
}

/// Predicate guard on an instruction: `@p` or `@!p`.
#[derive(Debug, Clone, PartialEq)]
pub struct Predicate {
    pub reg: String,
    pub negated: bool,
}

/// A single PTX instruction.
#[derive(Debug, Clone, PartialEq)]
pub struct Instruction {
    /// Optional predicate guard.
    pub pred: Option<Predicate>,
    /// Base opcode (e.g. `add`, `mad`, `ld`, `setp`, `bra`, `mov`, `cvt`).
    pub opcode: String,
    /// Dot-modifiers after the opcode, in order (e.g. `["global","f32"]`,
    /// `["lo","s32"]`, `["lt","s32"]`, `["rn","f32"]`).
    pub modifiers: Vec<String>,
    /// Operands, in source order (destination first for most ops).
    pub operands: Vec<Operand>,
}

impl Instruction {
    /// First modifier that parses as a [`PtxType`], if any.
    pub fn ty(&self) -> Option<PtxType> {
        self.modifiers.iter().find_map(|m| PtxType::parse(m))
    }

    /// Whether a given modifier token is present.
    pub fn has_mod(&self, m: &str) -> bool {
        self.modifiers.iter().any(|x| x == m)
    }
}

/// A statement in a kernel body: either a label or an instruction.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Label(String),
    Inst(Instruction),
}

/// A kernel parameter (`.param .<type> <name>`). Pointers arrive as `.u64`.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub ty: PtxType,
}

/// A kernel (`.visible .entry NAME (params) { body }`).
#[derive(Debug, Clone, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
}

impl Kernel {
    /// Index of a label within `body` (for branch resolution).
    pub fn label_index(&self, label: &str) -> Option<usize> {
        self.body
            .iter()
            .position(|s| matches!(s, Stmt::Label(l) if l == label))
    }
}

/// A parsed PTX module.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Module {
    pub kernels: Vec<Kernel>,
}

impl Module {
    /// Look up a kernel by name.
    pub fn kernel(&self, name: &str) -> Option<&Kernel> {
        self.kernels.iter().find(|k| k.name == name)
    }
}
