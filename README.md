<p align="center">
  <img src="docs/assets/logo.svg" alt="gpuemu" width="120" height="120">
</p>

<h1 align="center">gpuemu</h1>

<p align="center">
  <strong>Catch silently-wrong GPU kernels before they reach production.</strong>
</p>

<p align="center">
  <a href="https://github.com/skelf-labs/gpuemu/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/skelf-labs/gpuemu/ci.yml?branch=main&style=flat-square&logo=github" alt="CI"></a>
  <a href="https://crates.io/crates/gpuemu"><img src="https://img.shields.io/crates/v/gpuemu?style=flat-square&logo=rust&color=orange" alt="Crates.io"></a>
  <a href="https://pypi.org/project/gpuemu/"><img src="https://img.shields.io/pypi/v/gpuemu?style=flat-square&logo=python&logoColor=white" alt="PyPI"></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue?style=flat-square" alt="License: MIT OR Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://gpuemu.skelfresearch.com"><b>Website</b></a> •
  <a href="https://docs.skelfresearch.com/gpuemu">Docs</a> •
  <a href="https://docs.skelfresearch.com/gpuemu/getting-started/quickstart">Quick Start</a> •
  <a href="https://docs.skelfresearch.com/gpuemu/why-gpuemu/the-problem">The Problem</a> •
  <a href="#research--evidence">Research</a> •
  <a href="https://github.com/skelf-labs/gpuemu/issues">Issues</a> •
  <a href="vscode-gpuemu">VS Code extension</a> •
  <a href="https://github.com/skelf-labs/gpuemu-corpus">Kernel corpus</a> •
  <a href="https://github.com/skelf-labs">Skelf Labs</a>
</p>

---

## The problem: every benchmark says your kernel is "correct"

The industry-standard correctness oracle for a GPU kernel is one line:

```python
torch.allclose(my_kernel(x), reference(x), atol=1e-5, rtol=1e-2)
```

One shape. One dtype. One seed. Every modern LLM-kernel benchmark — **KernelBench**,
**TritonBench**, **GEAK**, **KernelBand**, **STARK** — uses the same oracle. Kernels that
pass it ship to production.

That oracle is blind to entire bug classes that LLM-generated CUDA/Triton code routinely
contains:

| Bug class | Example | Why allclose misses it |
|---|---|---|
| **Tail-mask leak** | softmax forgets to mask the last partial tile | Only fires when `H` isn't a multiple of `BLOCK` — `H=256` looks fine |
| **Accumulator scale** | matmul writes `acc =` instead of `acc +=` | Result happens to match within `rtol` on the chosen shape |
| **Missing normalisation** | attention without `1/√D` | Saturates softmax differently; one shape looks correct |
| **Online-softmax rescale** | flash-attention forgets `acc *= α` after max update | Only wrong when `N > BLOCK_N` |

In a measured 26-op corpus across five GPU classes (RTX 3060, A10, L40S, A100 SXM4,
H100 NVL), the standard one-shape oracle **accepts 10 out of 10** of these LLM-style
buggy kernels as correct. The same 26-op corpus measured with the seeded oracle catches
10 out of 10 with 0 false positives on the 16 correct controls (P1).

## Why it matters: silent correctness regressions ship at LLM scale

Every modern LLM training and inference stack now ships LLM-generated CUDA/Triton kernels
— fused attention, custom matmul variants, normalisation layers — and a silently-wrong
kernel runs at scale. A miscompiled matmul propagates through every forward pass; a
broken flash-attention degrades long-context quality without crashing; an unmasked
reduction taints metrics no one looks at. The cost is **GPU-hours wasted on
silently-broken work** and **slow, untraceable quality regressions** that survive months
of CI green builds.

This is not hypothetical. Every benchmark in the LLM-kernel literature shares the same
oracle gap; the kernels they bless are the kernels that ship.

## What gpuemu does

gpuemu replaces "allclose on one shape" with an operator-domain–aware correctness regime.
**The validation step runs without a GPU** (it compares against a high-precision CPU
reference); only the optional artifact step needs one.

| Capability | What it does | What you gain |
|---|---|---|
| **fp64 reference oracle** | Validates kernel output against an fp64-promoted CPU reference, per dtype | A real correctness signal — not "it matched on the one shape we happened to try" |
| **Op-schema-aware fuzzing** | Per-op generator with boundary + regular + adversarial value distributions | Coverage of the partial-tile and edge cases your kernel actually breaks on |
| **Tolerance class + calibration** | Per-op/per-dtype tolerance class (fused-op + bf16/fp16 accumulation) plus a p95-of-controls × 1.5 calibration fit | Catches real regressions without flagging normal floating-point noise |
| **Static PTX/SASS lint** | Register pressure, spills, and instruction counts vs a baseline | A performance-regression gate on the compiled artifact |
| **Reproducible RNG + replay** | Bit-identical xorshift128+ in Rust and Python; exact input snapshots; a portable reproducer JSON | Every failure replays byte-for-byte from its seed, on any machine |
| **Local CPU execution** ([`gpuemu-ptx`](crates/gpuemu-ptx)) | A functional PTX interpreter runs a kernel's emitted PTX on CPU (scalar/elementwise today; WMMA on the roadmap) | Validate without a GPU at all — no cloud round-trip for the ops it covers |
| **Rust-native client** ([`gpuemu-client`](crates/gpuemu-client)) | Drive fuzzing + the oracle from Rust via a `run_op` closure | Integrate from a Rust harness with no Python/torch bridge |

The evaluation defaults are anchored to a measured study — see **[Research & evidence](#research--evidence)**.
The 24/26-op kernel corpus behind those numbers lives in the
[gpuemu research program][paper-repo]; ready-made fp64 references for the
built-in op schemas ship in the Python client's `gpuemu.references`.

## What teams gain

gpuemu turns "silent wrong-output" from an invisible failure mode into a red CI check with
a replayable seed. It serves three profiles — each page leads with a real, cited regression
the workflow prevents:

- **[Frontier-lab kernel teams](https://docs.skelfresearch.com/gpuemu/who-uses-gpuemu/frontier-lab-kernel-team)**
  (Anthropic / OpenAI / DeepMind / Meta / xAI) — a pre-merge correctness gate scaled to
  hundreds of ops, blocking PRs with replay-seed links.
- **[OSS-inference maintainers](https://docs.skelfresearch.com/gpuemu/who-uses-gpuemu/oss-inference-maintainer)**
  (vLLM / SGLang / TensorRT-LLM / llama.cpp / MLC-LLM) — a one-line GitHub Action that
  catches numerical regressions like SGLang #21238 and vLLM #26378 before release.
- **[Inference-as-a-service vendors](https://docs.skelfresearch.com/gpuemu/who-uses-gpuemu/inference-vendor)**
  (Fireworks / Together / Anyscale / Modal / Replicate / Baseten / Modular) — a signed
  Kernel Correctness Report customers verify offline as SLA evidence.

Want to pilot the enterprise tier (private rule packs, on-prem daemon, signed reports)? See
[Design Partners](https://docs.skelfresearch.com/gpuemu/why-gpuemu/design-partners).

## Quick start

### Install

```bash
# CLI + daemon, prebuilt (Linux / macOS, x86_64 + arm64; checksum-verified)
curl -fsSL https://raw.githubusercontent.com/skelf-labs/gpuemu/main/scripts/install.sh | sh

# ...or build them from crates.io
cargo install gpuemu gpuemu-daemon

# ...or use the container image (ghcr.io/skelf-labs/gpuemu)
docker run --rm ghcr.io/skelf-labs/gpuemu:latest --version

# Python client
pip install gpuemu

# VS Code extension (optional): not yet on the Marketplace;
# build it from vscode-gpuemu/ in this repo
```

Prebuilt binaries and container images are published from the first tagged
GitHub release (v0.1.0) onwards; until then use `cargo install`.

### Validate a kernel

```python
from gpuemu import Client

client = Client()

# Fuzz with op-schema-aware inputs and an fp64 reference oracle.
results = client.fuzz_op_client_side(
    "flash_attention",
    run_op=lambda inputs: my_flash_attn(inputs["q"], inputs["k"], inputs["v"]),
    iterations=100,
    # value_distribution="adversarial" finds more bugs, but on the current
    # validator it also fails correct kernels that pass NaN inputs through
    # (P3: 94% of control cases). Use it for triage, not as a CI gate.
)

print(f"Passed: {results.passed}/{results.total}")
```

A failure reports the seed, dtype, shape, and a base64 snapshot of the failing input. Re-run
it byte-for-byte from any machine.

## Compared to

The first question a champion gets asked is "isn't this just
`torch.testing.assert_close`?" or "isn't this what KernelBench does?". Short version:

| Tool | What it does well | The gap gpuemu fills |
|---|---|---|
| `torch.testing.assert_close` | Standard, simple, in-tree | One shape, one dtype, one seed; catches 0/10 LLM-style bugs in our 26-op corpus across 5 GPU classes |
| KernelBench / TritonBench / GEAK / KernelBand / STARK | Leaderboards for LLM-generated kernels | Use the same one-shape oracle inside; not user-facing |
| NVIDIA Compute Sanitizer | Memcheck / racecheck / synccheck | Memory bugs only — silent numerical wrong-output is invisible to it |
| Triton built-in testing | Same `assert_close` semantics | No op-schema fuzz, no fp64 reference |
| HF Kernel Hub | Distribution + ABI checks | Explicitly assumes a correctness tool upstream — that's gpuemu's slot |
| ncu / cuobjdump / ptxas | Static PTX/SASS introspection | No lint policy, no baseline diffing, no regression gate |
| FreeFuzz / DocTer / NablaFuzz / FuzzGPT | API-level DL framework fuzzers | API layer, not kernel; an ACM TOSEM 2026 study measured 6.5 % (34/517) real-world bug catch |

The full walk-through, citations, and the five moat signals it surfaces live in
[the Compared to alternatives page](https://docs.skelfresearch.com/gpuemu/why-gpuemu/compared-to).

## Execution modes

gpuemu supports three ways to run your kernels:

```python
# Client-side (recommended): your code runs the GPU op; gpuemu validates.
results = client.fuzz_op_client_side("matmul",
    run_op=lambda i: torch.matmul(i["a"], i["b"]),
    iterations=100)

# Daemon-orchestrated: fetch cases, run yourself, submit outputs.
for case in client.get_test_batch("my_op", count=50):
    out = my_gpu_op(case["inputs"])
    client.submit_output("my_op", case["inputs"], out, case["seed"])

# Script-based: register reference + op scripts in gpuemu.toml; daemon runs everything.
```

## VS Code integration

Validation failures appear as red squiggles with code actions:

- **Problems panel** — seed, dtype, shape per failure
- **Code actions** — "Reproduce failure" or "Minimize test case"
- **Test Explorer** — ops appear in the Testing sidebar
- **On-save validation** — auto-triggers on reference-script save

## Architecture

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   gpuemu CLI     │     │   Python Client  │     │  VS Code Ext     │
│   (Rust)         │     │   (gpuemu)       │     │  (TypeScript)    │
└────────┬─────────┘     └────────┬─────────┘     └────────┬─────────┘
         │                        │                        │
         └────────────────────────┼────────────────────────┘
                                  │ IPC (NNG/Unix sockets)
                                  ▼
                    ┌─────────────────────────────┐
                    │      gpuemu-daemon          │
                    │  ├── Validation engine      │
                    │  ├── Op-schema fuzzer       │
                    │  ├── Artifact analyzer      │
                    │  └── Failure storage (sled) │
                    └─────────────────────────────┘
```

## Framework support

| Framework | Status | Install |
|---|---|---|
| PyTorch | Stable | `pip install gpuemu[torch]` |
| JAX | Stable | `pip install gpuemu[jax]` |
| TensorFlow | Stable | `pip install gpuemu[tensorflow]` |
| Raw CUDA/Triton | Stable | `pip install gpuemu` |

## What gpuemu is NOT

- **Not a cycle-accurate GPU emulator** — correctness, not timing simulation.
- **Not a replacement for real hardware** — final benchmarks still belong on the target GPU.
- **Not a training framework** — kernel-level oracle, not a model-level one.

---

## Research & evidence

gpuemu is the engineering product of a research program. The defaults above aren't
hand-tuned guesses — each is anchored to a measured study. The four preprints are on
arXiv, and the kernel corpus they were measured on is public.

| # | Study | Headline finding |
|---|---|---|
| **P1** ([arXiv:2606.20128](https://arxiv.org/abs/2606.20128)) | The correctness illusion in LLM-generated GPU kernels | Seeded oracle catches **9/9** LLM-style bugs on the 24-op single-GPU corpus and **10/10** on the extended 26-op cross-GPU corpus across 5 GPU classes (RTX 3060, A10, L40S, A100 SXM4, H100 NVL), with **0 false positives** on controls |
| **P2** ([arXiv:2607.16228](https://arxiv.org/abs/2607.16228)) | Operator-aware mixed-precision tolerance calibration | A p95-of-controls × 1.5 envelope raises kernel-bug recall from **73.2% to 82.4%** (+9.3 pp) on the seven paired buggy ops, at a cost of 20 new false positives on 1,882 control cases (+1.1 pp), on one GPU class (RTX 3060) |
| **P3** ([arXiv:2606.27396](https://arxiv.org/abs/2606.27396)) | Test-input generation for tensor programs | Seven-strategy ablation: boundary shapes reach **78% recall at 0% control false positives**; adversarial values reach **99% recall but flag 94% of control cases** (correct kernels that propagate NaN inputs trip the NaN check); "regular shapes only" catches **0%** of the two softmax tail-mask bugs |
| **P4** ([arXiv:2607.02541](https://arxiv.org/abs/2607.02541)) | Static PTX metrics track structural regressions but miss semantic ones | Static Δregs / Δinstrs are identical across 5 GPU classes for each (correct, buggy) pair and flag every structural bug; measured Δperf% stays inside a ±5% noise band, so it does not separate them. Semantic bugs compile to **byte-identical PTX** and need the correctness oracle |

The 26-op kernel corpus, with the experiment drivers and the analysis scripts behind
each table, is at [skelf-labs/gpuemu-corpus][corpus]. The paper's raw run artefacts
are not yet public. A one-page summary is on
[The Evidence](https://docs.skelfresearch.com/gpuemu/why-gpuemu/the-evidence).

---

## Documentation

Full docs: **[docs.skelfresearch.com/gpuemu](https://docs.skelfresearch.com/gpuemu)**

- [The Problem](https://docs.skelfresearch.com/gpuemu/why-gpuemu/the-problem) — what allclose misses
- [Industry Impact](https://docs.skelfresearch.com/gpuemu/why-gpuemu/the-industry-impact) — what silent bugs cost
- [The Evidence](https://docs.skelfresearch.com/gpuemu/why-gpuemu/the-evidence) — P1–P4 in one page
- [Quick Start](https://docs.skelfresearch.com/gpuemu/getting-started/quickstart) — first validation in 5 minutes
- [Architecture Deep Dive](https://docs.skelfresearch.com/gpuemu/concepts/architecture)

## Platform support

| Platform | Status |
|---|---|
| Linux | Primary target |
| macOS | Fully supported (CPU validation) |
| Windows | Planned |

## Contributing

```bash
cargo test                    # Rust (58 tests)
cd gpuemu-py && pytest -v     # Python (11 tests, +7 daemon-live tests)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Contributing Guide](https://docs.skelfresearch.com/gpuemu/development/contributing). To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) at your option.

---

<p align="center">
  <sub>A public release from <a href="https://github.com/skelf-labs">Skelf Labs</a>, an open-research AI lab based in Scotland.</sub>
</p>

[corpus]: https://github.com/skelf-labs/gpuemu-corpus
