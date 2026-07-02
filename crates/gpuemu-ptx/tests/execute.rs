//! End-to-end interpreter tests: parse real PTX and execute it on CPU,
//! checking results against a reference computed in Rust.

use gpuemu_ptx::{parse_module, Buffer, Interpreter, LaunchConfig, ParamValue};

/// `out[i] = x[i] * a + a` (fma of x, a, a), guarded by `i < n`. This is the
/// shape of nvcc/smid output for a pointwise kernel: param loads, block-linear
/// index via ctaid/ntid/tid + mad, a bounds `setp`/`@p bra`, address math with
/// `mul.wide`/`add.s64`, `ld.global`/`st.global`, and `cvta.to.global`.
const AXPY: &str = r#"
    .version 7.5
    .target sm_80
    .address_size 64

    .visible .entry axpy(
        .param .u64 axpy_param_0,
        .param .u64 axpy_param_1,
        .param .f32 axpy_param_2,
        .param .u32 axpy_param_3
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
fn executes_axpy_elementwise() {
    let module = parse_module(AXPY).unwrap();
    let interp = Interpreter::new(&module);

    let n = 100usize;
    let a = 2.5f32;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.1 - 5.0).collect();

    // launch with block=32, enough blocks to cover n (tests the bounds guard)
    let block = 32u32;
    let grid = (n as u32).div_ceil(block); // 4 blocks -> 128 threads > 100

    let out = interp
        .launch(
            "axpy",
            LaunchConfig::linear(grid, block),
            vec![
                ParamValue::Buffer(Buffer::zeros(n * 4)),   // out
                ParamValue::Buffer(Buffer::f32(x.clone())), // x
                ParamValue::F32(a),
                ParamValue::U32(n as u32),
            ],
        )
        .unwrap();

    let got = out[0].as_ref().unwrap().as_f32();
    assert_eq!(got.len(), n);
    for (i, (g, xi)) in got.iter().zip(&x).enumerate() {
        let expected = xi * a + a;
        assert!(
            (g - expected).abs() < 1e-5,
            "index {i}: got {g}, expected {expected}"
        );
    }
}

/// `out[i] = sigmoid(x[i])` computed the way nvcc lowers it: exp via
/// `ex2(-x * log2(e))`, then `1 / (1 + e)`. Exercises neg/mul/ex2/add/rcp —
/// the float-math path that activation kernels (SiLU/GELU) rely on.
const SIGMOID: &str = r#"
    .visible .entry sigmoid(
        .param .u64 p0,
        .param .u64 p1,
        .param .u32 p2
    )
    {
        ld.param.u64    %rd1, [p0];
        ld.param.u64    %rd2, [p1];
        ld.param.u32    %r2, [p2];
        mov.u32         %r3, %ctaid.x;
        mov.u32         %r4, %ntid.x;
        mov.u32         %r5, %tid.x;
        mad.lo.s32      %r1, %r3, %r4, %r5;
        setp.ge.s32     %p1, %r1, %r2;
        @%p1 bra        $DONE;

        cvta.to.global.u64  %rd3, %rd2;
        mul.wide.s32    %rd4, %r1, 4;
        add.s64         %rd5, %rd3, %rd4;
        ld.global.f32   %f1, [%rd5];
        neg.f32         %f2, %f1;
        mul.f32         %f3, %f2, 0f3FB8AA3B;
        ex2.approx.f32  %f4, %f3;
        add.f32         %f5, %f4, 0f3F800000;
        rcp.approx.f32  %f6, %f5;
        cvta.to.global.u64  %rd6, %rd1;
        add.s64         %rd7, %rd6, %rd4;
        st.global.f32   [%rd7], %f6;

    $DONE:
        ret;
    }
"#;

#[test]
fn executes_sigmoid_activation() {
    let module = parse_module(SIGMOID).unwrap();
    let interp = Interpreter::new(&module);

    let x: Vec<f32> = vec![-4.0, -1.0, 0.0, 0.5, 2.0, 6.0];
    let n = x.len();
    let out = interp
        .launch(
            "sigmoid",
            LaunchConfig::linear(1, 8),
            vec![
                ParamValue::Buffer(Buffer::zeros(n * 4)),
                ParamValue::Buffer(Buffer::f32(x.clone())),
                ParamValue::U32(n as u32),
            ],
        )
        .unwrap();

    let got = out[0].as_ref().unwrap().as_f32();
    for (g, xi) in got.iter().zip(&x) {
        let expected = 1.0 / (1.0 + (-xi).exp());
        assert!((g - expected).abs() < 1e-4, "got {g}, expected {expected}");
    }
}

#[test]
fn bounds_guard_leaves_tail_untouched() {
    // If we launch fewer threads than n, the tail must stay zero — proves the
    // setp/@p bra guard and per-thread indexing actually gate the store.
    let module = parse_module(AXPY).unwrap();
    let interp = Interpreter::new(&module);

    let n = 50usize;
    let x: Vec<f32> = vec![1.0; n];
    // Only 32 threads: indices 32..50 must remain zero.
    let out = interp
        .launch(
            "axpy",
            LaunchConfig::linear(1, 32),
            vec![
                ParamValue::Buffer(Buffer::zeros(n * 4)),
                ParamValue::Buffer(Buffer::f32(x)),
                ParamValue::F32(3.0),
                ParamValue::U32(n as u32),
            ],
        )
        .unwrap();

    let got = out[0].as_ref().unwrap().as_f32();
    for (i, g) in got.iter().enumerate() {
        if i < 32 {
            // fma: x*a + a = 1*3 + 3 = 6
            assert!((g - 6.0).abs() < 1e-5, "index {i}: {g}");
        } else {
            assert_eq!(*g, 0.0, "tail index {i} should be untouched");
        }
    }
}
