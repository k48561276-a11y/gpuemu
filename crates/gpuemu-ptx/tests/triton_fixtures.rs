//! Real Triton output: the gpuemu-corpus GELU control and its seeded bug
//! (dropped leading 0.5), compiled by Triton for sm_86 and checked here
//! against an fp64 reference with the corpus tolerance (fp32: 1e-4).
//!
//! These fixtures carry `.loc`/`.file` debug directives, `[ %rd + 0 ]`
//! addresses and `{ %r }` operands exactly as Triton emits them.

use gpuemu_ptx::{parse_module, Buffer, Interpreter, LaunchConfig, ParamValue};

const GELU: &str = include_str!("fixtures/gelu_triton.ptx");
const GELU_BUGGY: &str = include_str!("fixtures/gelu_triton_buggy.ptx");
const TOL_F32: f64 = 1e-4; // gpuemu_corpus/data/gelu_triton/meta.json

fn gelu_ref(x: f64) -> f64 {
    0.5 * x * (1.0 + (0.797_884_560_802_865_4 * (x + 0.044715 * x * x * x)).tanh())
}

/// Launch a Triton elementwise kernel the way the corpus host code does:
/// BLOCK=1024 elements per program, 4 warps (128 threads) per block.
fn run(ptx: &str, entry: &str, x: &[f32]) -> Vec<f32> {
    let module = parse_module(ptx).unwrap();
    let n = x.len();
    let out = Interpreter::new(&module)
        .launch(
            entry,
            LaunchConfig::linear(n.div_ceil(1024) as u32, 128),
            vec![
                ParamValue::Buffer(Buffer::zeros(n * 4)),
                ParamValue::Buffer(Buffer::f32(x.to_vec())),
                ParamValue::U32(n as u32),
                // Triton's global/profile scratch pointers (unused here).
                ParamValue::Buffer(Buffer::zeros(16)),
                ParamValue::Buffer(Buffer::zeros(16)),
            ],
        )
        .unwrap();
    out[0].as_ref().unwrap().as_f32()
}

/// A partial last tile (n = 1025 is a corpus shape) and values in [-10, 10].
fn inputs() -> Vec<f32> {
    (0..1025)
        .map(|i| (i as f32) * (20.0 / 1024.0) - 10.0)
        .collect()
}

fn max_abs_err(x: &[f32], y: &[f32]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(xi, yi)| (*yi as f64 - gelu_ref(*xi as f64)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn triton_gelu_control_matches_fp64_reference() {
    let x = inputs();
    let y = run(GELU, "_gelu_kernel", &x);
    assert_eq!(y.len(), x.len());
    let err = max_abs_err(&x, &y);
    assert!(err <= TOL_F32, "control max abs err {err:e} > {TOL_F32:e}");
}

#[test]
fn triton_gelu_seeded_bug_is_flagged() {
    let x = inputs();
    let y = run(GELU_BUGGY, "_gelu_buggy_kernel", &x);
    let err = max_abs_err(&x, &y);
    // Dropping the leading 0.5 doubles the output: the error is O(|x|).
    assert!(
        err > 1.0,
        "buggy max abs err {err:e} should exceed tolerance"
    );
}

#[test]
fn loc_directives_do_not_swallow_instructions() {
    // Regression: `.loc` lines have no `;`, and used to swallow the next
    // instruction, which silently zeroed most of the output.
    let x = inputs();
    let with_loc = run(GELU, "_gelu_kernel", &x);
    let stripped: String = GELU
        .lines()
        .filter(|l| !l.trim_start().starts_with(".loc") && !l.trim_start().starts_with(".file"))
        .collect::<Vec<_>>()
        .join("\n");
    let without_loc = run(&stripped, "_gelu_kernel", &x);
    assert_eq!(with_loc, without_loc);
}
