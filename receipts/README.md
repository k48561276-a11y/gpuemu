# Receipts

The files behind every number in the [README](../README.md) and
[CLAIMS.md](../CLAIMS.md). They are copies of
[`gpuemu-corpus/results/`](https://github.com/skelf-labs/gpuemu-corpus/tree/main/results)
at gpuemu-corpus commit `1122872`, which is the canonical location and has the
full per-case `results.jsonl` files. `SHA256SUMS` lets you check that the
copies match.

| Directory | Where the numbers come from | Hardware | Reproducible here? |
|---|---|---|---|
| [`paper/`](paper) | Transcribed from the arXiv v2 preprints (P1 Fig. 2 and Table 2, P2 Table 1, P3 Tables 2 and 3, P4 Tables 2 to 5). The raw run files are in a private Backblaze B2 bucket and are **not public**. | RTX 3060, A10, L40S, A100 SXM4, H100 NVL | No: needs the GPUs, and the raw files are not public yet. |
| [`cpu-local/`](cpu-local) | Run on 2026-12-17 with gpuemu-corpus's local oracle (numpy kernels, fp64 reference). | CPU (i9-12950HX) | Yes. |
| [`cpu-ptx/`](cpu-ptx) | Run on 2026-12-17: Triton compiles the corpus kernels to `sm_86` PTX and gpuemu's PTX interpreter (`crates/gpuemu-ptx`) runs them on the CPU. | CPU (i9-12950HX) | Yes. |
| [`quickstart/`](quickstart) | Run on 2026-12-23: `examples/cpu_softmax_bug.py` (the README's "Try it on a CPU") from a fresh clone, with build and run times. | CPU (i9-12950HX) | Yes. |

## The headline, file by file

- **10/10 seeded bugs flagged and 16/16 controls clean on each of 5 GPU
  classes** (P1): `paper/p1_cross_gpu_verdicts.csv`, 130 rows (26 ops × 5
  GPUs). Every op's recorded benchmark-oracle verdict is `pass`.
- **What a CPU reproduces today**: 4 of the 10 bugs and 10 of the 16
  controls can run without a GPU. All 4 bugs are flagged and none of the 10
  controls is: `cpu-local/summary.json` (softmax_llm_buggy 7/30 failed; 3
  numpy controls 0/90) and `cpu-ptx/summary.json` (gelu, silu and leaky_relu
  bugs 29/30, 30/30, 29/30; 7 Triton controls 0/210). The other 16 ops are
  listed under `not_run` with the reason (shared memory, warp shuffles,
  `bfe`, or not a Triton kernel).
- gpuemu-corpus CI re-runs both CPU receipts from scratch on every push and
  compares verdicts and counts; the first such run (49946121160, GitHub
  `ubuntu-latest`) matched both with 0 mismatches.

The CPU runs are not re-runs of the paper's GPU experiment: the inputs come
from a numpy mini-fuzzer rather than gpuemu's Rust fuzzer, the PTX run is
fp32 only, and the PTX is interpreted rather than executed on a GPU. Compare
verdicts, not counts.

## Re-running

See [gpuemu-corpus `results/README.md`](https://github.com/skelf-labs/gpuemu-corpus/blob/main/results/README.md#commands).
In this repository, `cargo test -p gpuemu-ptx` also runs Triton's real PTX for
the GELU control and its seeded bug (`crates/gpuemu-ptx/tests/triton_fixtures.rs`).
