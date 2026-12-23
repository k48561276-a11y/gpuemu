# Claims ledger

Every number in the [README](README.md) and the docs (`docs/`, `documentation/docs/`,
the crate and Python READMEs), with where it comes from. Columns: the claim, the file
that proves it, the command that produced it, the commit, and the hardware.

There are three kinds of evidence, and the ledger keeps them apart:

- **Paper (GPU).** Measured on GPUs for the four preprints and transcribed into
  [`receipts/paper/`](receipts/paper) from the arXiv v2 PDFs (SHA256 sums in
  [gpuemu-corpus `results/README.md`](https://github.com/skelf-labs/gpuemu-corpus/blob/main/results/README.md)).
  The raw run files are in a private Backblaze B2 bucket, so you can check these numbers
  against the PDFs but **cannot re-run them from public files yet**.
- **CPU (reproducible).** Run on a CPU from public code, with the command, commit and
  hardware in each `run.json`. gpuemu-corpus CI re-runs them on every push.
- **External.** Numbers from other people's work, checked against the cited source.

Last checked: 2026-12-17.

## Headline (P1, arXiv:2606.20128v2)

| Claim | Where stated | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| The one-shape `allclose` check passes all 10 seeded bugs in the 26-op corpus ("0/10 caught", "accepts all 10") | README headline and "Compared to"; crate and Python READMEs; docs `the-problem.md`, `compared-to.md` | [`receipts/paper/p1_cross_gpu_verdicts.csv`](receipts/paper/p1_cross_gpu_verdicts.csv), column `benchmark_verdict` (from each op's `meta.json` in gpuemu-corpus) | P1 cross-GPU run (driver `drivers/p1_llm_kernels.py` in gpuemu-corpus); run ids not given in full | paper run; receipt added in `a7dc75d` | Paper (GPU): RTX 3060, A10, L40S, A100 SXM4, H100 NVL |
| gpuemu flags 10/10 bugs and 0/16 controls on each of 5 GPU classes ("100%", "zero false positives") | README headline, research table; crate and Python READMEs; docs `index.md`, `the-problem.md`, `the-evidence.md`; signed report text | same file, columns `gpuemu_fail_rate_pct`, `gpuemu_verdict` (P1 Fig. 2 cell labels); checked by gpuemu-corpus `tests/test_receipts.py` | as above | as above | Paper (GPU): 5 classes as above |
| Single-GPU run: 9/9 bugs flagged, 0/15 controls flagged, 24 ops | README research table; `gpuemu-py/README.md`; `crates/gpuemu-daemon/README.md` | P1 §4; per-op counts for a 12-op subset in [`receipts/paper/p1_single_gpu_table2.csv`](receipts/paper/p1_single_gpu_table2.csv) (the paper gives no counts for the matmul and attention bugs) | run `run-20260611-095210-889b18`, 30 iterations per op and dtype ([`run_ids.csv`](receipts/paper/run_ids.csv)) | paper run; receipt `a7dc75d` | Paper (GPU): RTX 3060 |

## What a CPU reproduces

| Claim | Where stated | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| 4 of 10 bugs and 10 of 16 controls run on a CPU; all 4 bugs flagged, 0/10 controls flagged | README headline; [`receipts/README.md`](receipts/README.md) | [`receipts/cpu-local/summary.json`](receipts/cpu-local/summary.json), [`receipts/cpu-ptx/summary.json`](receipts/cpu-ptx/summary.json) (16 ops under `not_run`, with reasons) | `cpu-local` and `cpu-ptx` commands in [gpuemu-corpus `results/README.md`](https://github.com/skelf-labs/gpuemu-corpus/blob/main/results/README.md#commands); seed 0, 30 iterations | gpuemu-corpus `279b447`, gpuemu `a1b1cce` (in `run.json`) | CPU: i9-12950HX, Ubuntu 26.04.1, Python 3.12, numpy 2.5.5, Triton 3.9.0; gpuemu-corpus CI on `ubuntu-latest` matches |
| `softmax_llm_buggy` 7/30 cases failed; 3 numpy controls 0/90 | `receipts/README.md` | `receipts/cpu-local/summary.json` | as above (`--oracle local`) | as above | CPU, as above |
| gelu, silu and leaky_relu bugs 29/30, 30/30, 29/30 failed; 7 Triton controls 0/210 | `receipts/README.md` | `receipts/cpu-ptx/summary.json` | as above (`--oracle ptx --dtypes float32`) | as above | CPU, 6 cores |
| Quick start: correct softmax 0/40 failed; tail-mask bug 11/40 failed; first failure max error 0.994 | README "Try it on a CPU" | [`receipts/quickstart/cpu_softmax_bug.log`](receipts/quickstart/cpu_softmax_bug.log) | `cargo build --release -p gpuemu-daemon`; `uv run --project gpuemu-py python examples/cpu_softmax_bug.py` (seed 20261217, 40 iterations) | `0d332c0` (fresh clone, 2026-12-23) | CPU: i9-12950HX; same counts on Python 3.11 and 3.13 |
| Quick start timing: build 46 s, script 19 s | README "Try it on a CPU" | same log (`real` lines from `time`) | `cargo build --release -j 6 -p gpuemu-daemon` from an empty `target/`, then the script as above | `0d332c0` | CPU: i9-12950HX, 6 build jobs, Rust 1.100.1; toolchain and crate sources already downloaded |

## P2: tolerance calibration (arXiv:2607.16228v2)

| Claim | Where stated | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| Recall 73.2% → 82.4% (+9.3 pp); 1,805 → 2,034 of 2,467 buggy cases | README research table; crate and Python READMEs; docs `index.md`, `the-evidence.md`, `the-industry-impact.md` | [`receipts/paper/p2_calibration_table1.csv`](receipts/paper/p2_calibration_table1.csv) (P2 Table 1) | P2 re-scores P1's single-GPU cases with a p95-of-controls × 1.5 envelope | receipt `a7dc75d` | Paper (GPU): RTX 3060 |
| Control false positives 0 → 20 of 1,882 (+1.1 pp) | same places | same file | as above | as above | as above |
| The 1.5× factor was fixed in advance, not tuned | docs `the-evidence.md` | P2 §Limitations | n/a | n/a | n/a |

## P3: test-input generation (arXiv:2606.27396v2)

| Claim | Where stated | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| boundary: 78% recall (62/80) at 0% control FP (0/128) | README research table; crate and Python READMEs; docs `index.md`, `the-evidence.md`, `the-industry-impact.md` | [`receipts/paper/p3_strategies_table2.csv`](receipts/paper/p3_strategies_table2.csv) (P3 Table 2) | run `run-20260611-101922-4dcac1`, 7 strategies × 26 ops × 8 iterations | receipt `a7dc75d` | Paper (GPU): RTX 3060 |
| adversarial: 99% recall (79/80) but 94% control FP (120/128) | README (research table, own-kernel example comment, "What doesn't work yet"); same docs | same file | as above | as above | as above |
| nan_injected 94%/73%; single_dtype_f32 74%/0%; single_dtype_f16 74%/2%; default 71%/0%; regular 64%/0% | docs `the-evidence.md` | same file | as above | as above | as above |
| `regular` catches 0% of the two softmax tail-mask bugs; `boundary` catches 100% and 62% | README research table; docs `the-problem.md`, `the-evidence.md`, `frontier-lab-kernel-team.md` | [`receipts/paper/p3_shape_dependent_table3.csv`](receipts/paper/p3_shape_dependent_table3.csv) (P3 Table 3) | as above | receipt `48092a4` | as above |

## P4: static PTX metrics (arXiv:2607.02541v2)

| Claim | Where stated | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| Δregs / Δinstrs flag every structural bug and are identical on all 5 GPU classes | README research table; `crates/gpuemu-daemon/README.md`; docs `index.md`, `the-evidence.md`, `the-industry-impact.md`; signed report text | [`receipts/paper/p4_static_deltas_table3.csv`](receipts/paper/p4_static_deltas_table3.csv) (P4 Table 3) | runs in P4 Table 5 ([`run_ids.csv`](receipts/paper/run_ids.csv)) | receipt `48092a4` | Paper (GPU): 5 classes |
| Semantic bugs (softmax, leaky_relu) compile to byte-identical PTX (Δregs = Δinstrs = 0) | same places | same file; P4 §4 | as above | as above | as above |
| Δperf% on RTX 3060 within ±5% for the 7 Table 2 pairs, from −2.8% to +3.2% (gelu +3.2%) | README research table; docs `the-evidence.md` | [`receipts/paper/p4_paired_diffs_table2.csv`](receipts/paper/p4_paired_diffs_table2.csv) (P4 Table 2) | run `run-20260611-142511-884321` | receipt `48092a4` | Paper (GPU): RTX 3060 |
| Δperf% is not portable: A100 SXM4 swings from −50% to +122% | README "What doesn't work yet" and research table; `crates/gpuemu-daemon/README.md`; docs `the-evidence.md` | [`receipts/paper/p4_cross_gpu_perf_table4.csv`](receipts/paper/p4_cross_gpu_perf_table4.csv) (P4 Table 4) | runs in P4 Table 5 | receipt `48092a4` | Paper (GPU): 5 classes |

## Tests

| Claim | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|
| Rust: 122 tests pass (unit, integration and doc tests across 11 test binaries) | CI job `test` (Linux and macOS) | `cargo test --all` | `48092a4` | CPU: i9-12950HX, rustc 1.100.1 |
| Python: 51 tests pass in CI, including 5 live round-trips against a built daemon | CI job `python` | `cargo build -p gpuemu-daemon && uv run --project gpuemu-py --locked pytest gpuemu-py/tests --ignore=gpuemu-py/tests/test_pytorch.py --ignore=gpuemu-py/tests/test_jax.py --ignore=gpuemu-py/tests/test_tensorflow.py` | `48092a4` | CPU, as above |
| Framework adapters: 22 PyTorch, 21 JAX and 22 TensorFlow tests (65) exist and are **not run in CI** | `gpuemu-py/tests/test_{pytorch,jax,tensorflow}.py` | `grep -c "def test_"` | `48092a4` | n/a |
| Real Triton PTX: the GELU control stays within 1e-4 of fp64 and its seeded bug is off by more than 1 | `crates/gpuemu-ptx/tests/triton_fixtures.rs`, fixtures from Triton 3.9.0 (`sm_86`) | `cargo test -p gpuemu-ptx` | `ee8b806` | CPU |

The old README counts ("58" Rust tests, "11 + 7" Python tests) were stale and are removed.

## Limits and defaults stated in the docs

| Claim | Evidence (code) | Notes |
|---|---|---|
| Unix socket paths are limited to about 107 bytes (103 on macOS) | `crates/gpuemu-daemon/src/server.rs` (listen error), `crates/gpuemu-common/src/lib.rs` (`default_socket_path`) | Reproduced: a 121-byte path fails with "Address invalid". |
| `gpuemu ci`, `test` and `fuzz` wait up to 6 h; other requests 30 s | `GPUEMU_REQUEST_TIMEOUT_SECS` in `crates/gpuemu/src/main.rs`; [docs/CONTRACT.md](docs/CONTRACT.md) | |
| Numerical baseline flags a >10% growth in max error | `crates/gpuemu-daemon/src/server.rs` (`CompareBaseline`, factor 1.1) | Fixed in code; not reachable from the CLI yet. |
| `warn_threshold` defaults to 0.1 | `crates/gpuemu-common/src/config.rs` | Parsed but not read by any code. |
| Calibrated tolerance = p95 of control errors × 1.5 | `crates/gpuemu-common/src/calibration.rs` (`calibrate_p95`, unit-tested) | Python `calibrate_tolerance()` defaults to p99 × 2.0; pass `percentile=95, safety_margin=1.5`. Not applied automatically by the daemon. |
| RNG is xorshift128+, bit-identical in Rust and Python | `crates/gpuemu-common/src/rng.rs`, `gpuemu-py/gpuemu/rng.py`; `gpuemu-py/tests/test_smoke.py` checks Python output against Rust values | |

## External numbers

| Claim | Where stated | Source |
|---|---|---|
| 7 state-of-the-art API-level DL fuzzers detect 6.5% (34/517) of real-world bugs | README "Compared to"; docs `compared-to.md` | Evaluating API-Level Deep Learning Fuzzers: A Comprehensive Benchmarking Study, ACM TOSEM (2026), [doi:10.1145/3729533](https://doi.org/10.1145/3729533), abstract |
| 19.2% of high-priority `torch.compile` issues are incorrect outputs | docs `compared-to.md`, `frontier-lab-kernel-team.md` | Li, Li, Liu and Cheung, Demystifying the Silence of Correctness Bugs in PyTorch Compiler, [arXiv:2604.08720](https://arxiv.org/abs/2604.08720), abstract |
| SGLang #21238, vLLM #26378 and other issue numbers | README "What teams gain"; docs `oss-inference-maintainer.md` | Links to the public issues; identifiers, not measurements |

## Not measured

Reading-time estimates in the docs ("first validation in 5 minutes", "10 minutes each")
are estimates, not measurements. The CPU quick start above is the only timed path.
