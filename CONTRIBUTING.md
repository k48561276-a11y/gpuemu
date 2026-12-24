# Contributing to gpuemu

Thanks for helping. This page is the short version. The full guide (repository layout, architecture
and coding conventions) is the [Contributing Guide](https://docs.skelfresearch.com/gpuemu/development/contributing)
in the docs.

## Build

You need a stable Rust toolchain and Python 3.9 or newer.

```bash
cargo build --workspace
```

## Test

CI runs these on every pull request, so run them before you push:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all                      # the daemon smoke test needs python3 with numpy

pip install -e "./gpuemu-py[dev]"
cargo build -p gpuemu-daemon          # for the live round-trip tests
pytest gpuemu-py/tests/
```

### Rust dependency policy

Install cargo-deny with `cargo install --locked cargo-deny`. Run the same check as
the pull request and weekly jobs from the workspace root:

```bash
cargo deny --locked --all-features check -W unmaintained
```

This checks the locked graph against RustSec, the licence list and the crates.io
source policy in `deny.toml`. Duplicate versions and unmaintained crates warn.
The current warnings include instant and fxhash via sled, and chrono. Replacing
these crates requires dependency migrations. A plain `cargo deny check` is
stricter on unmaintained crates. Review the documented exceptions when changing dependencies,
the storage format or the Rust toolchain.

## Pull requests

- Open the PR against `main` and keep it to one logical change.
- Say what the change does and why, and link the issue if there is one.
- Add or update tests for any behaviour change, and update the docs when user-facing behaviour changes.
- CI must be green before a PR is merged.
- By contributing you agree that your work is dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE),
  the same as the project.

Security issues go through private reporting, not public issues: see [SECURITY.md](SECURITY.md).
