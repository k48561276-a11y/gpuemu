# Changelog

All notable changes to gpuemu are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Versions before 1.0 may change the
CLI, config and wire protocol between minor releases.

## [Unreleased]

### Added

- CI: cargo-deny checks RustSec advisories, licences and sources on the locked dependency graph on pull requests and weekly (#47).

### Changed

- The MkDocs user docs are published to GitHub Pages at
  https://skelf-labs.github.io/gpuemu/ by `.github/workflows/docs.yml`
  (`mkdocs build --strict` on every pull request, deploy from `main`). Two
  `gpuemu-py` docstrings were fixed so the strict build passes.
- Links to the old documentation host now point at the Pages site: README,
  crate and `gpuemu-py` READMEs, CONTRIBUTING, the GitHub Action, the SARIF
  `helpUri`/`informationUri` and Markdown/HTML report links, the `gpuemu init`
  config template, `homepage`/`documentation` in `Cargo.toml`, the
  `gpuemu-py` project URLs and the Homebrew/conda recipes.

### Fixed

- vscode-gpuemu: working ESLint flat config; eslint 9+/typescript-eslint 8 (#96)

## [0.1.0] - 2026-12-24

The first tagged release on GitHub. The binaries, archives and container images
attached to it are built from this tag.

### Added

- **`gpuemu` CLI** (Rust): `daemon`, `init`, `test`, `status`, `version`,
  `fuzz`, `reproduce`, `minimize`, `failures`, `lint`, `baseline`, `diff`,
  `artifacts`, `ci`, `coverage`, `report` and `debug` (interactive REPL).
- **`gpuemu-daemon`** (Rust): the validation engine the CLI, Python client and
  VS Code extension talk to over NNG on a Unix-domain socket
  (`~/.gpuemu/gpuemu.sock`). It holds the op-schema-aware seeded fuzzer, the
  validator that compares kernel output with an fp64 CPU reference (reference
  scripts run under `python3`), per-op/per-dtype tolerance classes with
  calibration, the PTX/SASS artifact linter with baseline diffing, and sled
  storage for results and failures.
- **`gpuemu-common`**: shared types, wire protocol, config (`gpuemu.toml`) and
  the deterministic xorshift128+ RNG used for seed replay.
- **`gpuemu-client`**: a Rust client that drives fuzzing and the reference
  check through a `run_op` closure.
- **`gpuemu-ptx`**: a functional (not cycle-accurate) PTX interpreter that runs
  scalar and elementwise kernels on the CPU. WMMA/tensor-core instructions are
  not supported.
- **Python client** (`gpuemu-py/`, package `gpuemu`): `Client`, client-side
  fuzzing (`fuzz_op_client_side`), a seeded RNG that matches the Rust one
  bit-for-bit, tolerance helpers, fp64 references for the built-in op schemas
  (`gpuemu.references`) and adapters for PyTorch, JAX and TensorFlow.
- **Reports**: text, JSON, JUnit XML, SARIF 2.1.0 and PR-comment Markdown from
  `gpuemu ci` / `gpuemu report`; HTML reports with optional ed25519 signing
  (`gpuemu report --format html --signed`); correctness coverage as
  Codecov/JSON/text (`gpuemu coverage`). `gpuemu ci --report-file FORMAT=PATH`
  (repeatable) writes extra formats from the same run. `gpuemu reproduce
  --reproducer` writes a self-contained reproducer.
- **CI templates** from `gpuemu init --ci github|gitlab`, and an in-tree
  composite **GitHub Action** (`integrations/github-action`) that runs
  `gpuemu ci` in the release container image, uploads SARIF and posts a PR
  comment.
- **VS Code extension** source (`vscode-gpuemu/`). It is not on the
  Marketplace; build it from source.
- **Distribution**: release workflow building Linux (x86_64 glibc, x86_64
  static musl, aarch64) and macOS (x86_64, arm64) archives with
  `SHA256SUMS.txt`; `scripts/install.sh`, which downloads the archive for the
  current platform and verifies its checksum; a `Dockerfile` published as
  `ghcr.io/skelf-labs/gpuemu` (`v0.1.0` and `latest`: lean, amd64 + arm64;
  `v0.1.0-with-torch` and `ci`: with PyTorch 2.4.0 CPU + Triton, amd64).
  Homebrew and conda-forge recipes are in `packaging/` with placeholder
  checksums. They have not been submitted.
- pytest plugin in the Python package (`gpuemu.pytest_plugin`, registered as a
  `pytest11` entry point): a `gpuemu` fixture whose `assert_kernel_ok(op, run_op)`
  fuzzes an op through the daemon and fails with the master seed and each failing
  case's seed, dtype, shape and layout; a `gpuemu_client` fixture that skips when no
  daemon answers; `--gpuemu-seed`, `--gpuemu-iterations` and `--gpuemu-socket`; and a
  tutorial, `documentation/docs/tutorials/pytest-plugin.md` (#43).
- `examples/cpu_softmax_bug.py`: a CPU quick start that checks its toolchain
  and shows the fuzzer catching a softmax tail-mask bug.
- `receipts/`: the per-op data behind the README's numbers (paper tables and
  CPU re-runs) and `CLAIMS.md`, a ledger of every number in the docs.
- `docs/CONTRACT.md`: the CLI/daemon contract, with a test that every CLI
  command is in it.
- `crates/gpuemu-ptx` example `ptx_run` and real Triton 3.9.0 PTX fixtures.
- `rust-toolchain.toml` (Rust 1.100.1, used by CI and the release workflow),
  `gpuemu-py/uv.lock` and `documentation/requirements-lock.txt`.
- `CITATION.cff`.

### Changed

- README and docs numbers corrected against the arXiv v2 preprints (P2
  recall 73.2% → 82.4% with +1.1 pp false positives; P3 adversarial 99% recall
  with 94% control false positives; P4 perf deltas not portable across GPUs).
- CI baseline docs now match the CLI (`gpuemu ci --baseline <tag>` compares
  artifact metrics; there is no `--fail-on-regression` on `gpuemu ci`).

### Fixed

Relative to the earlier 0.1.0 packages on crates.io and PyPI (see Known
limitations):

- The quick-start receipt `receipts/quickstart/cpu_softmax_bug.log` cited by the
  README and CLAIMS.md is now committed (`.gitignore` excluded `*.log`, so the link
  was a 404). Rerun on 0d332c0: same counts; build 46 s and script 19 s.
- `gpuemu daemon start` in the foreground now execs the daemon, so Ctrl-C or
  SIGTERM stops it. Before, only the CLI exited and the daemon kept running.
  The background start writes the daemon's output to `~/.gpuemu/logs/daemon.log`.
- `GPUEMU_SOCKET` is honoured by the daemon, CLI and Python client (it was
  documented but ignored). When the socket path is too long for a Unix socket
  (about 107 bytes, 103 on macOS) the daemon says so and suggests
  `GPUEMU_SOCKET`.
- PTX parser: `.loc`/`.file` debug lines no longer swallow the next
  instruction (real Triton output ran silently wrong), and `[%rd1 + 0]`
  addresses and single-element `{ %r1 }` vectors are accepted.

### Security

- `vscode-gpuemu` lockfile: `@azure/msal-node`, `brace-expansion`, `linkify-it`,
  `qs`, `cross-spawn` (GHSA-ghv9-86vm-4v8m), `form-data`, `js-yaml`, `undici`,
  `tmp` and `uuid` updated to patched versions (#35, #36, #38, #39, #40, #50).

### Known limitations

- No Windows support. IPC uses Unix-domain sockets, so the release has no
  Windows binaries and the installer refuses to run on Windows.
- `gpuemu ci` needs a running daemon and exits non-zero if it cannot reach
  one. It used to print a message and exit 0. `gpuemu ci`, `gpuemu test` and
  `gpuemu fuzz` wait up to `GPUEMU_REQUEST_TIMEOUT_SECS` (default 6 h) for the daemon's
  reply. Other requests time out after 30 s.
- `gpuemu ci` stores only failures, not passing results, so a later
  `gpuemu report` does not reproduce the CI run's pass counts. Use
  `gpuemu ci --report-file` for that.
- The daemon's socket lives at `~/.gpuemu/gpuemu.sock`. Unix socket paths are
  limited to about 107 bytes, so a very long `$HOME` stops the daemon from
  starting.
- `gpuemu`, `gpuemu-common` and `gpuemu-daemon` 0.1.0 on crates.io, and
  `gpuemu` 0.1.0 on PyPI, were published in June 2026 from an earlier tree
  (with the repository URL of the project's previous GitHub location). They are
  not rebuilt from this tag, and crates.io/PyPI do not allow re-uploading a
  version. `gpuemu-client` and `gpuemu-ptx` are not on crates.io.

[Unreleased]: https://github.com/skelf-labs/gpuemu/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/skelf-labs/gpuemu/releases/tag/v0.1.0
