//! Run one kernel from a PTX file on the CPU interpreter.
//!
//! ```text
//! cargo run --release -p gpuemu-ptx --example ptx_run -- \
//!     kernel.ptx <entry> <grid> <block> <param>...
//! ```
//!
//! `<grid>` and `<block>` are `X` or `X,Y,Z`. Each `<param>` is, in the
//! kernel's parameter order:
//!
//! | param               | meaning                                              |
//! |---------------------|------------------------------------------------------|
//! | `in:PATH`           | a global buffer filled with the bytes of `PATH`      |
//! | `inout:PATH`        | as `in:`, then written back to `PATH` afterwards     |
//! | `out:NBYTES:PATH`   | a zeroed global buffer, written to `PATH` afterwards |
//! | `zeros:NBYTES`      | a zeroed global buffer that is not written back      |
//! | `u32:V` `s32:V` `u64:V` `f32:V` `f64:V` | a scalar parameter               |
//!
//! Exit status is 0 on success, 1 on a parse or execution error (the error is
//! printed on stderr), and 2 on bad arguments. The gpuemu-corpus PTX driver
//! (`drivers/p1_ptx_cpu.py`) uses this to run Triton-compiled corpus kernels
//! without a GPU.

use std::process::ExitCode;

use gpuemu_ptx::{parse_module, Buffer, Interpreter, LaunchConfig, ParamValue};

fn dims(s: &str) -> Result<[u32; 3], String> {
    let v: Vec<u32> = s
        .split(',')
        .map(|p| p.parse::<u32>().map_err(|e| format!("bad dim `{s}`: {e}")))
        .collect::<Result<_, _>>()?;
    match v.as_slice() {
        [x] => Ok([*x, 1, 1]),
        [x, y, z] => Ok([*x, *y, *z]),
        _ => Err(format!("dims must be X or X,Y,Z, got `{s}`")),
    }
}

enum Param {
    Value(ParamValue),
    Out(usize, String),
    InOut(String),
}

fn param(spec: &str) -> Result<Param, String> {
    let (kind, rest) = spec
        .split_once(':')
        .ok_or_else(|| format!("bad param `{spec}`"))?;
    fn num<T: std::str::FromStr>(spec: &str, s: &str) -> Result<T, String>
    where
        T::Err: std::fmt::Display,
    {
        s.parse().map_err(|e| format!("bad param `{spec}`: {e}"))
    }
    Ok(match kind {
        "in" => Param::Value(ParamValue::Buffer(Buffer::from_bytes(
            std::fs::read(rest).map_err(|e| format!("cannot read {rest}: {e}"))?,
        ))),
        "inout" => Param::InOut(rest.to_string()),
        "out" => {
            let (n, path) = rest
                .split_once(':')
                .ok_or_else(|| format!("`out` needs NBYTES:PATH, got `{spec}`"))?;
            Param::Out(num(spec, n)?, path.to_string())
        }
        "zeros" => Param::Value(ParamValue::Buffer(Buffer::zeros(num(spec, rest)?))),
        "u32" => Param::Value(ParamValue::U32(num(spec, rest)?)),
        "s32" => Param::Value(ParamValue::S32(num(spec, rest)?)),
        "u64" => Param::Value(ParamValue::U64(num(spec, rest)?)),
        "f32" => Param::Value(ParamValue::F32(num(spec, rest)?)),
        "f64" => Param::Value(ParamValue::F64(num(spec, rest)?)),
        _ => return Err(format!("unknown param kind `{kind}` in `{spec}`")),
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("usage: ptx_run <module.ptx> <entry> <grid> <block> <param>...");
        return ExitCode::from(2);
    }
    let parsed = (|| -> Result<_, String> {
        let grid = dims(&args[2])?;
        let block = dims(&args[3])?;
        let mut values = Vec::new();
        let mut outs = Vec::new();
        for (i, spec) in args[4..].iter().enumerate() {
            match param(spec)? {
                Param::Value(v) => values.push(v),
                Param::InOut(path) => {
                    let bytes =
                        std::fs::read(&path).map_err(|e| format!("cannot read {path}: {e}"))?;
                    values.push(ParamValue::Buffer(Buffer::from_bytes(bytes)));
                    outs.push((i, path));
                }
                Param::Out(n, path) => {
                    values.push(ParamValue::Buffer(Buffer::zeros(n)));
                    outs.push((i, path));
                }
            }
        }
        Ok((grid, block, values, outs))
    })();
    let (grid, block, values, outs) = match parsed {
        Ok(p) => p,
        Err(e) => {
            eprintln!("ptx_run: {e}");
            return ExitCode::from(2);
        }
    };

    let src = match std::fs::read_to_string(&args[0]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ptx_run: cannot read {}: {e}", args[0]);
            return ExitCode::from(2);
        }
    };
    let module = match parse_module(&src) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ptx_run: parse error: {e:?}");
            return ExitCode::from(1);
        }
    };
    let result = Interpreter::new(&module).launch(&args[1], LaunchConfig { grid, block }, values);
    let buffers = match result {
        Ok(b) => b,
        Err(e) => {
            eprintln!("ptx_run: execution error: {e:?}");
            return ExitCode::from(1);
        }
    };
    for (i, path) in outs {
        let Some(buf) = buffers[i].as_ref() else {
            eprintln!("ptx_run: parameter {i} has no buffer to write");
            return ExitCode::from(1);
        };
        if let Err(e) = std::fs::write(&path, &buf.bytes) {
            eprintln!("ptx_run: cannot write {path}: {e}");
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}
