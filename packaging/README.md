# Packaging

Distribution recipes for gpuemu beyond `cargo install` / `pip install` /
`docker run`. On a `v*` tag the release workflow `.github/workflows/release.yml`
publishes:

- pre-built binaries to GitHub Releases (Linux x86_64 glibc + static musl,
  Linux aarch64, macOS x86_64 + arm64) with a `SHA256SUMS.txt`,
- container images to `ghcr.io/skelf-labs/gpuemu` (`vX.Y.Z` / `latest` lean,
  `vX.Y.Z-with-torch` / `ci` with PyTorch).

It does not publish to crates.io or PyPI; those are manual steps in
[RELEASING.md](../RELEASING.md). No Windows binaries yet.

This directory adds two more channels for users who don't reach for `cargo
install`:

## `conda/meta.yaml` — conda-forge recipe

Submit by forking [conda-forge/staged-recipes][cfsr] and PR'ing
`recipes/gpuemu/meta.yaml`. The `sha256` placeholder is filled by the
conda-forge bot using the release tarball; we only need to bump the `version`
on tag.

Once accepted, users install with:

```bash
conda install -c conda-forge gpuemu
```

[cfsr]: https://github.com/conda-forge/staged-recipes

## `homebrew/gpuemu.rb` — Homebrew formula

> **Planned.** The tap below does not exist yet, and the formula's SHA-256
> values are placeholders until the first tagged release.

Two delivery paths. Until acceptance into homebrew-core, ship via a tap:

```bash
# planned: the skelf-labs/homebrew-gpuemu tap is not created yet
brew tap skelf-labs/gpuemu
brew install gpuemu
```

The plan is a new minimal tap repo, `skelf-labs/homebrew-gpuemu`, with a
single `Formula/gpuemu.rb` that we copy from here on every release. The
SHA-256 placeholders are filled by running `brew fetch --build-from-source
gpuemu` against the release tag and recording the resulting hashes.

Once stable, PR the formula into `homebrew-core`. Their acceptance criteria
(maintained ≥ 3 months, ≥ 50 GitHub stars, no vendored binaries beyond what
HB-core ships for) align with gpuemu's distribution shape.

## Future channels

- **Nix** — `pkgs/development/tools/gpuemu/default.nix` with the same
  release-tarball + SHA-256 pattern. Low-priority; the `cargo install` route
  works fine for Nix users today.
- **APT / DEB** — out of scope until the binary release shape stabilises.
