//! `gpuemu-ptx`: a functional PTX interpreter.
//!
//! Executes emitted PTX on the CPU for *correctness* validation (not
//! cycle-accurate simulation), so kernel L1 validation can run locally with no
//! GPU. This is the foundation of gpuemu Path B: scope is currently the
//! scalar/elementwise subset a compiler emits for pointwise kernels
//! (arithmetic, memory, control flow, special registers). Tensor-core (WMMA
//! `m16n8k16`), shared-memory tiling, and warp reductions are staged next on
//! the same AST + interpreter.
//!
//! ```
//! use gpuemu_ptx::{parse_module, Interpreter, LaunchConfig};
//!
//! // A trivial kernel with no params; launch one thread.
//! let module = parse_module(".visible .entry k() {\n ret;\n}").unwrap();
//! let interp = Interpreter::new(&module);
//! let out = interp.launch("k", LaunchConfig::linear(1, 1), vec![]).unwrap();
//! assert!(out.is_empty());
//! ```

pub mod ast;
pub mod interp;
pub mod parser;

pub use ast::{Kernel, Module, PtxType};
pub use interp::{Buffer, Interpreter, LaunchConfig, ParamValue, PtxError};
pub use parser::{parse_module, ParseError};
