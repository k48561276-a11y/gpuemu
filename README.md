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
  <a href="https://github.com/skelf-labs/gpuemu/releases/latest"><img src="https://img.shields.io/github/v/release/skelf-labs/gpuemu?style=flat-square&logo=github" alt="Latest release"></a>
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

## Headline result

On a 26-op kernel corpus (10 LLM-style buggy kernels, 16 correct controls), the
standard one-shape `allclose` check passes **all 10 bugs**. gpuemu's seeded fp64 oracle
flags **10/10 bugs and 0/16 controls on each of 5 GPU classes** (RTX 3060, A10, L40S,
A100 SXM4, H100 NVL).
Receipt: [`receipts/paper/p1_cross_gpu_verdicts.csv`](receipts/paper/p1_cross_gpu_verdicts.csv),
130 rows transcribed from P1 ([arXiv:2606.20128](https://arxiv.org/abs/2606.20128)) Fig. 2.
The raw GPU run files are not public yet, so this number cannot be re-run from here.

**What a CPU reproduces today:** 4 of the 10 bugs and 10 of the 16 controls run without a
GPU (numpy kernels, and Triton kernels on gpuemu's PTX interpreter). All 4 bugs are
flagged and none of the 10 controls is:
[`receipts/cpu-ptx/summary.json`](receipts/cpu-ptx/summary.json),
[`receipts/cpu-local/summary.json`](receipts/cpu-local/summary.json). The corpus's CI
re-runs both on every push. Every number in this README has a row in
[CLAIMS.md](CLAIMS.md); [receipts/](receipts) explains which numbers come from the paper's
GPU runs and which you can reproduce.

## Try it on a CPU (3 commands)

Needs [rustup](https://rustup.rs), [uv](https://docs.astral.sh/uv/) and Linux (tested) or macOS (not yet tested for this script). No GPU.

```bash
git clone https://github.com/skelf-labs/gpuemu && cd gpuemu
cargo build --release -p gpuemu-daemon       # Rust 1.100.1, pinned in rust-toolchain.toml
uv run --project gpuemu-py python examples/cpu_softmax_bug.py
```

The script checks its toolchain first, starts a private daemon, then fuzzes two numpy
softmax kernels against the fp64 reference: a correct one, and one with a tail-mask bug
that a one-shape check at `H=256` passes. Expected ending:

```
  correct softmax (control)  0/40 cases failed
  tail-mask bug              11/40 cases failed
    first failure: case seed 15793869542788817546, max |error| 0.994
    the master seed (20261217) regenerates the same cases on any machine

Result: bug caught, control clean
```

Tested from a fresh clone on an i9-12950HX (Ubuntu, 6 build jobs, Rust 1.100.1): the build took
46 s and the script 19 s. Log: [`receipts/quickstart/cpu_softmax_bug.log`](receipts/quickstart/cpu_softmax_bug.log).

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
| **Tolerance class + calibration** | Per-op/per-dtype tolerance class (fused-op + bf16/fp16 accumulation) plus a p95-of-controls × 1.5 calibration fit that you run on your control outputs (`calibrate_p95` in Rust; `calibrate_tolerance(..., percentile=95, safety_margin=1.5)` in Python) | Catches real regressions without flagging normal floating-point noise |
| **Static PTX/SASS lint** | Register pressure, spills, and instruction counts vs a baseline | A gate on structural changes to the compiled artifact (it does not predict runtime, and semantic bugs leave the PTX unchanged: P4) |
| **Reproducible RNG + replay** | Bit-identical xorshift128+ in Rust and Python; exact input snapshots; a portable reproducer JSON | Every failure replays byte-for-byte from its seed, on any machine |
| **Local CPU execution** ([`gpuemu-ptx`](crates/gpuemu-ptx)) | A functional PTX interpreter runs a kernel's emitted PTX on CPU (fp32 scalar/elementwise today; no shared memory, warp shuffles, fp16 or tensor cores yet) | Validate without a GPU at all — no cloud round-trip for the ops it covers |
| **Rust-native client** ([`gpuemu-client`](crates/gpuemu-client)) | Drive fuzzing + the oracle from Rust via a `run_op` closure | Integrate from a Rust harness with no Python/torch bridge |

The evaluation defaults are anchored to a measured study — see **[Research & evidence](#research--evidence)**.
The 26-op kernel corpus behind those numbers (P1's single-GPU run used 24 of the ops) is
[skelf-labs/gpuemu-corpus][corpus]; ready-made fp64 references for the built-in op
schemas ship in the Python client's `gpuemu.references`.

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

## Install and validate your own kernel

### Install

```bash
# CLI + daemon, prebuilt (Linux / macOS, x86_64 + arm64; checksum-verified).
# Works once the first release is tagged.
curl -fsSL https://raw.githubusercontent.com/skelf-labs/gpuemu/main/scripts/install.sh | sh

# ...or build them from crates.io
cargo install gpuemu gpuemu-daemon

# ...or use the container image (ghcr.io/skelf-labs/gpuemu), also from the first tag
docker run --rm ghcr.io/skelf-labs/gpuemu:latest --version

# Python client
pip install gpuemu

# VS Code extension (optional): not yet on the Marketplace;
# build it from vscode-gpuemu/ in this repo
```

There is no tagged release yet, so `install.sh` and the container image do not work
yet: build from source (see [Try it on a CPU](#try-it-on-a-cpu-3-commands)). The crates.io
and PyPI 0.1.0 packages were built from an earlier tree; see
[What doesn't work yet](#what-doesnt-work-yet).

### Validate your own kernel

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

Not on the Marketplace yet; build it from [`vscode-gpuemu/`](vscode-gpuemu). Validation failures appear as red squiggles with code actions:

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

## Repository map

| Path | What it is |
|---|---|
| [`crates/gpuemu`](crates/gpuemu) | The `gpuemu` CLI (Rust). |
| [`crates/gpuemu-daemon`](crates/gpuemu-daemon) | The daemon: fuzzer, fp64 validator, tolerances, PTX/SASS lint, sled storage. |
| [`crates/gpuemu-common`](crates/gpuemu-common) | Wire protocol, config (`gpuemu.toml`), seeded RNG, socket path. |
| [`crates/gpuemu-client`](crates/gpuemu-client) | Rust client (`run_op` closure). |
| [`crates/gpuemu-ptx`](crates/gpuemu-ptx) | CPU PTX interpreter, with real Triton PTX fixtures and the `ptx_run` example. |
| [`gpuemu-py`](gpuemu-py) | Python client (`pip install gpuemu`), fp64 references, framework adapters; `uv.lock`. |
| [`examples`](examples) | `cpu_softmax_bug.py`, the CPU quick start. |
| [`receipts`](receipts) | The data behind the README's numbers (paper tables and CPU re-runs), with `SHA256SUMS`. |
| [`docs`](docs) | Design notes and the [CLI/daemon contract](docs/CONTRACT.md); `docs/src` is an mdBook. |
| [`documentation`](documentation) | MkDocs source of [docs.skelfresearch.com/gpuemu](https://docs.skelfresearch.com/gpuemu), the canonical user docs; `requirements-lock.txt`. |
| [`vscode-gpuemu`](vscode-gpuemu) | VS Code extension source (not on the Marketplace). |
| [`integrations/github-action`](integrations/github-action) | Composite GitHub Action that runs `gpuemu ci` in the release image. |
| [`templates`](templates) | CI templates written by `gpuemu init --ci github\|gitlab`. |
| [`packaging`](packaging) | Homebrew and conda-forge recipes (placeholder checksums, not submitted). |
| [`scripts/install.sh`](scripts/install.sh) | Installer for release archives (works once a release is tagged). |
| [`.github/workflows`](.github/workflows) | `ci.yml` (fmt, clippy, Rust tests on Linux and macOS, Python tests against a built daemon); `release.yml` (runs on a `v*` tag). |
| `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml` | Workspace, locked dependencies, pinned Rust 1.100.1. |
| `CLAIMS.md`, `CITATION.cff`, `CHANGELOG.md`, `RELEASING.md`, `SECURITY.md` | Claim ledger, citation, changes, release steps, vulnerability reporting. |

The CLI commands, socket, storage, wire protocol, exit codes and environment variables
are specified in [docs/CONTRACT.md](docs/CONTRACT.md); a test fails if a CLI command is
missing from it.

## Framework support

| Framework | Status | Install |
|---|---|---|
| PyTorch | Adapter and 22 tests exist; the tests are not run in CI | `pip install gpuemu[torch]` |
| JAX | Adapter and 21 tests exist; the tests are not run in CI | `pip install gpuemu[jax]` |
| TensorFlow | Adapter and 22 tests exist; the tests are not run in CI | `pip install gpuemu[tensorflow]` |
| numpy / raw CUDA / Triton (`run_op` returns an array) | Tested in CI | `pip install gpuemu` |

## What gpuemu is NOT

- **Not a cycle-accurate GPU emulator** — correctness, not timing simulation.
- **Not a replacement for real hardware** — final benchmarks still belong on the target GPU.
- **Not a training framework** — kernel-level oracle, not a model-level one.

## What doesn't work yet

**Evidence**

- **The paper's raw GPU run files are not public.** They are in a private Backblaze B2
  bucket. The paper numbers in [`receipts/paper/`](receipts/paper) are transcribed from the
  preprints, so you can check them against the PDFs but not re-run them. P1's cross-GPU
  run ids are not given in full in the paper.
- **A CPU covers only part of the headline:** 4 of the 10 bugs and 10 of the 16 controls.
  The PTX interpreter runs fp32 elementwise kernels only: no fp16/bf16, shared memory,
  barriers, warp shuffles, tensor cores or `bfe`. The other 6 bugs and 6 controls need a GPU.
- **Nothing was held out.** All 26 ops were used while building gpuemu and writing the
  papers, and the bugs were seeded by the authors. P2's calibrated tolerances are fitted
  and scored on the same corpus (the 1.5× factor was fixed in advance, not tuned). There is
  no held-out kernel set yet.
- **Adversarial inputs have a false-positive problem.** The validator flags any NaN in
  the output, so correct kernels that pass NaN inputs through fail: P3 measured 94% of
  control cases flagged. Use `value_distribution="adversarial"` for triage, not as a gate.
  The client default is `regular`.
- **Earlier README and docs numbers disagreed with the preprints** (adversarial recall
  "93%", calibration "65% → 82% at zero precision cost", P4 perf "consistent across GPUs", "9/9" on the 26-op
  corpus). They were corrected on 2026-12-17 against the arXiv v2 PDFs; see
  [CLAIMS.md](CLAIMS.md).
- **Calibration is not automatic.** The daemon validates with per-op/per-dtype tolerance
  classes. P2's envelope must be fitted by you from control runs, and the Python helper
  `calibrate_tolerance()` defaults to p99 × 2.0, not P2's p95 × 1.5.
- **P4's static PTX gate cannot see semantic bugs**, and measured Δperf% is not portable
  across GPUs (it swings from −50% to +122% on A100 SXM4).
- **Layout fuzzing is nominal at the client boundary**, and the Python client proxies
  bf16 to fp16 (P1 §6).

**Product**

- **No tagged release yet.** `scripts/install.sh`, the GitHub release archives, the
  `ghcr.io/skelf-labs/gpuemu` image and the GitHub Action all depend on the first tag.
  The image package may start out private after the first push (see
  [RELEASING.md](RELEASING.md)).
- **crates.io and PyPI 0.1.0 are from an earlier tree.** `gpuemu`, `gpuemu-common` and
  `gpuemu-daemon` 0.1.0 on crates.io and `gpuemu` 0.1.0 on PyPI were published in June 2026
  and cannot be re-uploaded. `gpuemu-client` and `gpuemu-ptx` are not on crates.io.
- **Homebrew and conda-forge recipes** have placeholder checksums and are not submitted.
- **VS Code extension** is not on the Marketplace.
- **Windows is not supported** (Unix-domain socket IPC).
- **Framework adapters are not tested in CI.** The PyTorch, JAX and TensorFlow test files
  (65 tests) are skipped in CI.
- **Socket path limit.** Unix socket paths are limited to about 107 bytes (103 on macOS).
  The daemon now explains this on failure; set `GPUEMU_SOCKET` to a shorter path.
- **Some documented settings are not read:** the environment variables `GPUEMU_CONFIG`,
  `GPUEMU_LOG_LEVEL`, `GPUEMU_NO_COLOR` and `RUST_LOG` (see [docs/CONTRACT.md](docs/CONTRACT.md)),
  and `[policy] warn_threshold` in `gpuemu.toml`.
- **No numerical baseline from the CLI.** `gpuemu ci --baseline` and `gpuemu diff` compare
  PTX/SASS artifact metrics only. The daemon's numerical baseline (flag a >10% growth in
  max error) is reachable only over the wire protocol.
- **`gpuemu ci`** needs a running daemon and waits up to `GPUEMU_REQUEST_TIMEOUT_SECS`
  (default 6 h) for it; it stores only failures, so a later `gpuemu report` does not show
  the run's pass counts (use `gpuemu ci --report-file`).
- **Fixed on 2026-12-17:** a foreground `gpuemu daemon start` left the daemon running
  after Ctrl-C or SIGTERM (the CLI now execs the daemon); `GPUEMU_SOCKET` was documented
  but ignored; the PTX parser let `.loc` lines swallow the next instruction in real Triton
  output.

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
- [Quick Start](https://docs.skelfresearch.com/gpuemu/getting-started/quickstart) — first validation with your own kernel
- [Architecture Deep Dive](https://docs.skelfresearch.com/gpuemu/concepts/architecture)

## Platform support

| Platform | Status |
|---|---|
| Linux | Primary target; CI runs on Ubuntu |
| macOS | Supported; CI runs the Rust tests on macOS |
| Windows | Not supported (Unix-domain socket IPC) |

## Contributing

```bash
cargo test --all                                   # Rust
cargo build -p gpuemu-daemon                       # the Python round-trip tests use it
uv run --project gpuemu-py pytest gpuemu-py/tests  # Python
```

Current test counts are in [CLAIMS.md](CLAIMS.md#tests).

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Contributing Guide](https://docs.skelfresearch.com/gpuemu/development/contributing). To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) at your option.

---

<p align="center">
  <sub>A public release from <a href="https://github.com/skelf-labs">Skelf Labs</a>, an open-research AI lab based in Scotland.</sub>
</p>

[corpus]: https://github.com/skelf-labs/gpuemu-corpus
