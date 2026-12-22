# Releasing gpuemu

A release is a pushed `vX.Y.Z` tag. `.github/workflows/release.yml` then:

1. checks that the version sources agree (see below) and that the tag matches,
2. builds and smoke-tests the archives
   `gpuemu-{linux-x86_64,linux-x86_64-musl,linux-aarch64,darwin-x86_64,darwin-aarch64}.tar.gz`,
3. builds and smoke-tests the container images, and pushes them by digest,
4. creates the GitHub Release with the archives and `SHA256SUMS.txt`,
5. tags the images in `ghcr.io/skelf-labs/gpuemu`: `vX.Y.Z` and `latest`
   (lean, amd64 + arm64), `vX.Y.Z-with-torch` and `ci` (with PyTorch, amd64).
   Pre-release tags (`vX.Y.Z-rc.1`) do not move `latest` or `ci`.

`scripts/install.sh`, the GitHub Action (`integrations/github-action`) and the
Homebrew formula download exactly these names. If you rename an asset or an
image tag, change all of them together.

## Version sources

The `meta` job fails the release unless all of these say the same version:

| File | What |
|---|---|
| `Cargo.toml` | `[workspace.package] version` (all crates inherit it) |
| `CHANGELOG.md` | a `## [X.Y.Z]` section |
| `integrations/github-action/action.yml` | `image-tag` default is `vX.Y.Z-with-torch` |
| `packaging/homebrew/gpuemu.rb` | `version "X.Y.Z"` |
| `packaging/conda/meta.yaml` | `{% set version = "X.Y.Z" %}` |

Also keep these in step by hand (not checked): `gpuemu-py/pyproject.toml`,
`gpuemu-py/gpuemu/__init__.py` and `vscode-gpuemu/package.json`, plus the
internal crate versions in `[workspace.dependencies]` in `Cargo.toml`.
`scripts/install.sh` has no version of its own. It installs the latest release,
or `GPUEMU_VERSION=vX.Y.Z`.

## Before tagging

1. `main` is green in CI.
2. Run the dry run: **Actions → Release → Run workflow** on `main` (or
   `gh workflow run release.yml --ref main`). It runs every build, smoke test
   and check, uploads the archives and `SHA256SUMS.txt` as the
   `release-bundle` artifact, and publishes nothing. The `images` job is skipped.
3. Read `CHANGELOG.md` and move anything still under `[Unreleased]` into the
   new version's section. That `## [X.Y.Z]` section becomes the GitHub Release
   notes (followed by the install instructions and GitHub's generated
   contributor list), so write it for users.

## Cut the release

For 0.1.0 everything is already in place, so this is the only step:

```bash
git switch main && git pull --ff-only
git tag -a v0.1.0 -m "gpuemu 0.1.0" && git push origin v0.1.0
```

Then watch it: `gh run watch -R skelf-labs/gpuemu $(gh run list -R skelf-labs/gpuemu -w release.yml -L1 --json databaseId -q '.[0].databaseId')`.

For later versions, first bump everything in the table above in one commit
(for example 0.2.0), push it, wait for green CI, then tag `v0.2.0` the same way.

If the workflow fails before the "Create GitHub Release" step, nothing is
public. Delete the tag (`git push origin :refs/tags/v0.1.0 && git tag -d v0.1.0`),
fix the problem, and tag again. If it fails after that step, fix forward with a
patch release. Don't move a published tag.

## After the release

1. **Image visibility.** The first push creates the `gpuemu` container package
   under the skelf-labs org. It is linked to this repository through the image's
   `org.opencontainers.image.source` label, but a new package can still start
   out **private**. Check
   <https://github.com/orgs/skelf-labs/packages/container/gpuemu/settings> and
   set it to Public if needed (a one-time step). While it is private, the
   GitHub Action cannot pull the image from other repositories. Then check:

   ```bash
   docker run --rm ghcr.io/skelf-labs/gpuemu:v0.1.0 --version
   docker run --rm ghcr.io/skelf-labs/gpuemu:v0.1.0-with-torch --version
   ```

2. **Installer.** On a clean Linux or macOS machine:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/skelf-labs/gpuemu/main/scripts/install.sh | sh
   ~/.gpuemu/bin/gpuemu --version
   ```

3. **Homebrew formula** (optional): copy the four `linux-*` / `darwin-*`
   hashes from the release's `SHA256SUMS.txt` into `packaging/homebrew/gpuemu.rb`.
   The musl archive is not used by the formula.
4. **Action users** can now pin `skelf-labs/gpuemu/integrations/github-action@v0.1.0`.

## crates.io and PyPI (manual, separate)

The workflow does not publish packages. `gpuemu`, `gpuemu-common` and
`gpuemu-daemon` 0.1.0 (crates.io) and `gpuemu` 0.1.0 (PyPI) already exist from
an earlier tree, and those versions cannot be re-uploaded. To publish this tree,
bump the version first. Then, in dependency order:

```bash
cargo publish -p gpuemu-common
cargo publish -p gpuemu-daemon
cargo publish -p gpuemu-client   # new on crates.io
cargo publish -p gpuemu-ptx      # new on crates.io
cargo publish -p gpuemu
(cd gpuemu-py && python -m build && twine upload dist/*)
```
