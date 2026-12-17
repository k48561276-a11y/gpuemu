# The Evidence

Every default in gpuemu is anchored to a measured study. This page summarises the four
papers. All four preprints are on arXiv, and the 26-op kernel corpus they were measured
on, with the experiment drivers and analysis scripts, is public at
[skelf-labs/gpuemu-corpus](https://github.com/skelf-labs/gpuemu-corpus). The papers'
raw run artefacts are not yet public.

All five papers ran on the same harness: vast.ai ephemeral GPUs (RTX 3060, A10, L40S,
A100 SXM4, H100 NVL) → a private Backblaze B2 bucket for run records → always-destroy
teardown. Every flagged failure replays byte-for-byte from a saved input snapshot.

---

## P1 — The correctness illusion

> *"The correctness illusion in LLM-generated GPU kernels"* — Sarkar, 2026.
> [arXiv:2606.20128](https://arxiv.org/abs/2606.20128).

**Question.** How many LLM-generated kernels that pass the one-shape `torch.allclose`
oracle actually contain bugs that surface under op-schema-aware fuzzing?

**Setup.** 24-op single-GPU corpus (15 controls + 9 LLM-style buggy variants of real
Triton kernels: softmax, GeLU, SiLU, RMSNorm, l2norm, leaky_relu, matmul, attention),
extended to 26 ops by adding a flash-attention pair for the cross-GPU sweep. Each
kernel fuzzed at 30 iterations.

**Headline result.** On the single-GPU corpus the fuzz oracle catches **9 / 9**
LLM-style bugs with **0 / 15** false positives on controls. The extended 26-op
corpus catches **10 / 10** LLM-style bugs with **0 / 16** false positives on each of
the 5 GPU classes (RTX 3060, A10, L40S, A100 SXM4, H100 NVL). The field-standard
oracle would have shipped every one.

**Why this matters.** This is the operational meaning of "correctness illusion": every
buggy kernel is a benchmark "pass" and a gpuemu fail. Replace the oracle, catch the bug.

---

## P2 — Tolerance calibration

> *"Operator-aware mixed-precision tolerance calibration for tensor kernels"* — Sarkar, 2026.
> [arXiv:2607.16228](https://arxiv.org/abs/2607.16228).

**Question.** Does deriving per-op tolerances from measured controls beat a single
hand-picked `atol=1e-5, rtol=1e-2`?

**Setup.** For each (op, dtype) pair, take the 95th percentile of measured `max_abs`
error on correct controls and use 1.5× that as the calibrated `atol`. Re-score P1's
verdicts under the calibrated tolerances.

**Headline result.** On the seven buggy ops that have a paired correct control,
calibrated tolerances raise kernel-bug recall from **73.2 %** (1,805 of 2,467 cases) to
**82.4 %** (2,034 of 2,467), a **+9.3 percentage-point** gain. False positives on
controls rise from 0 to **20 of 1,882** cases (+1.1 pp). All data is from one GPU
class (RTX 3060), and the 1.5× factor was fixed in advance, not tuned on held-out runs.

**Why this matters.** The "tolerance is a free parameter" framing hides the fact that
fixed tolerances *miss bugs*. A small, measured calibration step closes most of the
gap.

---

## P3 — Test-input generation

> *"Test-input generation for tensor programs: what actually finds kernel bugs"* —
> Sarkar, 2026. [arXiv:2606.27396](https://arxiv.org/abs/2606.27396).

**Question.** Among the seven plausible strategies for generating tensor-kernel test
inputs, which catches the most bugs?

**Setup.** Seven strategies — `default`, `boundary` shapes only, `regular` shapes only,
`single_dtype_f32`, `single_dtype_f16`, `nan_injected` values, `adversarial` values —
each run across the full 26-op corpus.

**Headline result.** RTX 3060, 8 iterations per (strategy, op): 80 buggy and 128
control cases per strategy.

| strategy | bug recall | control false positives |
|---|---:|---:|
| adversarial | 99 % (79/80) | 94 % (120/128) |
| nan_injected | 94 % (75/80) | 73 % (93/128) |
| **boundary** | **78 % (62/80)** | **0 % (0/128)** |
| single_dtype_f32 | 74 % (59/80) | 0 % |
| single_dtype_f16 | 74 % (59/80) | 2 % (3/128) |
| default (native schema) | 71 % (57/80) | 0 % |
| regular (no boundary shapes) | 64 % (51/80) | 0 % |

The `regular` strategy catches **0 %** of the two softmax tail-mask bugs, which
`boundary` catches at 100 % and 62 %. Adversarial and NaN-injected values flag correct
kernels too: they feed NaN/Inf inputs, the kernel passes them through, and the
validator's NaN check fails the case even when the reference produces the same NaN.

**Why this matters.** Test-input generation is not a fixed cost: it swings recall by 35
points. The paper's recommendation is to always include boundary shapes and to gate CI
on them, and to use adversarial values for triage until the validator stops failing
NaN outputs that the reference also produces.

---

## P4 — Static PTX gating

> *"Static PTX metrics track structural kernel regressions but miss semantic ones"* —
> Sarkar, 2026. [arXiv:2607.02541](https://arxiv.org/abs/2607.02541).

**Question.** Can static PTX/SASS metrics (register count, spills, instruction count)
gate performance regressions without hardware?

**Setup.** Pair each correct/buggy Triton kernel. Capture PTX from the Triton cache,
extract static metrics via gpuemu's artifact analyzer, pair with CUDA-event-timed
runtime, across 5 GPU classes.

**Headline result.** Structural bugs (gelu drops `0.5×`, matmul `acc=` vs `acc+=`,
l2norm and rmsnorm drop `sqrt`, silu β-confusion) all change Δregs and Δinstrs, so a
`|Δregs| ≥ 1` gate flags every one, and the static deltas are identical on all 5 GPU
classes. Measured Δperf% does not separate them: on RTX 3060 it ranges from −2.8 % to
+3.2 % with no consistent sign (gelu_buggy: +3.2 %), inside the run-to-run noise of
these sub-millisecond kernels, and it is not portable: the same pairs swing from −50 % to
+122 % on A100 SXM4 (P4 Table 4). Semantic bugs (softmax `other=0.0` vs `-inf`, leaky_relu
wrong α) compile to **byte-identical PTX**: invisible to any static gate.

**Why this matters.** Static PTX gating is a *cheap, useful pre-filter* but cannot be
the sole correctness gate. The two methodologies are complementary, not competing.

---

## Reproducing any result

What is public today:

- The four preprints: P1 [arXiv:2606.20128](https://arxiv.org/abs/2606.20128),
  P2 [arXiv:2607.16228](https://arxiv.org/abs/2607.16228),
  P3 [arXiv:2606.27396](https://arxiv.org/abs/2606.27396),
  P4 [arXiv:2607.02541](https://arxiv.org/abs/2607.02541).
- The kernel corpus in [skelf-labs/gpuemu-corpus](https://github.com/skelf-labs/gpuemu-corpus):
  16 correct controls and 10 LLM-style buggy variants, each with an fp64 reference (a
  buggy variant reuses its control's) and per-op tolerances, plus the experiment drivers (`drivers/p<N>_*.py`) and the per-paper
  analysis scripts (`analysis/`).

The papers' raw run artefacts (the per-run `results.jsonl` records and input snapshots)
are not yet public, so a published number cannot yet be replayed from its original run
record. You can run the corpus yourself and compare. The Triton kernels need a CUDA GPU
with PyTorch and Triton installed; on a CPU-only machine, pass
`--kernels softmax,softmax_llm_buggy,layernorm,matmul` to run just the numpy ops.

```bash
git clone https://github.com/skelf-labs/gpuemu-corpus
cd gpuemu-corpus
pip install -e .
python3 drivers/p1_llm_kernels.py --run-id my-p1 --out runs/my-p1 \
    --corpus gpuemu_corpus/data --oracle local --iters 8
```

The corpus README explains how to run the same drivers against a live gpuemu daemon.

---

## Five moat signals from the competitive map

The same four studies above were independently confirmed by a 2026 competitive-
landscape sweep. As of mid-2026, **no public tool occupies the slot gpuemu sits in**:

1. **No combined regime.** No public tool combines op-schema-aware fuzzing + fp64
   oracle + per-op calibrated tolerances + static PTX/SASS lint. Fragments exist
   (`torch.testing.assert_close`, NVIDIA Compute Sanitizer, ncu, ptxas spill stats)
   but are never combined into one correctness oracle.
2. **No cross-language reproducible RNG for tensor inputs.** gpuemu's bit-identical
   xorshift128+ in Rust *and* Python means a seed that flagged a bug on a vast.ai
   H100 replays byte-for-byte on a reviewer's laptop. The Rust↔Python parity test
   in `crates/gpuemu-common/src/rng.rs` is, to our knowledge, unique.
3. **No GPU cloud markets "GPU CI for kernel correctness."** Modal's published
   GPU-health work, RunPod's CI hooks, Lambda's spot fleet are all *compute*. No
   vendor advertises a kernel-correctness CI surface; gpuemu's ephemeral-GPU
   harness (vast.ai + B2) is complementary to all of them.
4. **No third-party PTX/SASS linter in active distribution.** ptxas spill stats
   are not extensible; cuobjdump exposes data without a policy layer. P4's
   `ArtifactLinter` + `ArtifactDiffer` + baseline-diffing flow fills this entire
   layer.
5. **Hugging Face's Kernel Hub is an integration target, not a competitor.** The
   Hub's [own documentation](https://huggingface.co/docs/kernels/en/kernel-requirements)
   explicitly tells contributors to *"check for numerical correctness
   (`torch.testing.assert_close`)"* — the Hub assumes a correctness tool upstream of
   distribution. gpuemu is positioned to be that tool.

See [Compared to alternatives](compared-to.md) for the per-tool walk-through that
backs each of these.
