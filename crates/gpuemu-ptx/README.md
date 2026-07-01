# gpuemu-ptx

[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue?style=flat-square)](https://github.com/Skelf-Research/gpuemu)

**A functional PTX interpreter — execute emitted PTX on the CPU for correctness validation.**

Part of [gpuemu](https://github.com/Skelf-Research/gpuemu). This is the foundation
of **Path B**: running a kernel's PTX on CPU so L1 correctness validation needs no
GPU at all — collapsing the edit → validate loop from a cloud GPU round-trip to
milliseconds. It is a *correctness* interpreter (matches results), not a
cycle-accurate simulator.

```rust
use gpuemu_ptx::{parse_module, Interpreter, LaunchConfig, ParamValue, Buffer};

let module = parse_module(ptx_source)?;
let interp = Interpreter::new(&module);

let out = interp.launch(
    "axpy",
    LaunchConfig::linear(/*grid*/ 4, /*block*/ 32),
    vec![
        ParamValue::Buffer(Buffer::zeros(n * 4)),   // out
        ParamValue::Buffer(Buffer::f32(x)),         // x
        ParamValue::F32(2.5),                        // a
        ParamValue::U32(n as u32),                   // n
    ],
)?;
let result: Vec<f32> = out[0].as_ref().unwrap().as_f32();
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Scope

**Supported today** — the scalar/elementwise subset a compiler emits for pointwise
kernels, enough to run activation and axpy-style kernels end-to-end:

- Kernel entry + params, register declarations, labels, `@p` predication.
- Special registers: `%tid`, `%ntid`, `%ctaid`, `%nctaid` (x/y/z).
- Integer arithmetic: `add`/`sub`/`mul`(`.lo`/`.wide`)/`mad`/`div`/`rem`, bitwise, shifts, `min`/`max`.
- Float arithmetic + math: `add`/`sub`/`mul`/`div`/`fma`/`mad`/`neg`/`abs`/`min`/`max`, `sqrt`/`rsqrt`/`rcp`, `ex2`/`lg2`/`sin`/`cos`.
- `mov`, `cvt` (int↔float, widen/narrow), `setp`, `selp`, `cvta`.
- `ld`/`st` (`.global`/`.param`) with `[reg+offset]` addressing over a flat global address space.
- Control flow: `bra`, `@p bra`, `ret`; a per-thread instruction budget guards against infinite loops.

**Roadmap** — the harder pieces smid's matmul/attention kernels need:

- **WMMA `m16n8k16`** tensor-core ops (bf16/fp16 inputs, fp32 accumulate) — the load-bearing piece for matmul/attention, and the main correctness risk.
- **Shared memory + `bar.sync`** with proper cross-thread scheduling (today threads run sequentially and `bar.sync` is a no-op — correct only for kernels without cross-thread shared-memory dependencies).
- Warp-level reductions / shuffles.

The AST and interpreter are structured so these layer on without reworking the
scalar core.

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache 2.0](../../LICENSE-APACHE) at your option.
