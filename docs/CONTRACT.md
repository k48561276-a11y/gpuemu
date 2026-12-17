# CLI and daemon contract

What the `gpuemu` CLI, the `gpuemu-daemon` process and the clients promise
each other and their users. This page describes the code as it is; where
other docs disagree, this page and the code win. Versions before 1.0 may
change any of this between minor releases (see `CHANGELOG.md`).

`crates/gpuemu/src/main.rs` has a test (`contract_lists_every_cli_command`)
that fails if the command table below and the CLI's real subcommands differ.

## Processes and transport

| Item | Contract |
|---|---|
| Daemon binary | `gpuemu-daemon`, no arguments. Loads `gpuemu.toml` from the current directory or the nearest parent; without one it runs with defaults. |
| Transport | NNG request/reply (`Rep0` in the daemon, `Req0` in clients) over `ipc://<socket path>`. One request, one reply. |
| Socket path | `$GPUEMU_SOCKET` if set and non-empty, else `~/.gpuemu/gpuemu.sock`. The daemon, the CLI and the Python client resolve it the same way. The daemon creates the parent directory and removes a stale socket file at start. |
| Socket path length | Unix socket paths hold at most about 107 bytes on Linux and 103 on macOS. Longer paths fail at start with a message that names the length and `GPUEMU_SOCKET`. |
| Storage | `~/.gpuemu/db` (sled). One daemon per database: a second daemon with the same `$HOME` fails to take the lock. |
| Logs | The daemon logs to stdout/stderr. `gpuemu daemon start --background` appends them to `~/.gpuemu/logs/daemon.log`, which `gpuemu daemon logs` prints. |
| Shutdown | SIGINT, SIGTERM or a `Shutdown` request: the daemon finishes the request in hand and exits with status 0, usually within half a second (the receive loop polls every 250 ms). `gpuemu daemon start` (foreground) execs the daemon, so signals sent to it reach the daemon. |
| Platforms | Linux and macOS. Windows is not supported (no Unix-domain sockets in this IPC layer). |

## Wire protocol

- Messages are JSON (`serde_json`) encodings of `Request` and `Response` in
  `crates/gpuemu-common/src/protocol.rs`.
- `PROTOCOL_VERSION` is `1`. `Ping` returns `Pong { version,
  protocol_version, uptime_secs }`. The Python client pings on first use and
  raises an error if the daemon's protocol version differs from its own.
- Requests: `ValidateOp`, `GetResult`, `ListResults`, `StoreBaseline`,
  `CompareBaseline`, `Ping`, `Shutdown`, `FuzzOp`, `Reproduce`, `Minimize`,
  `ListFailures`, `LintKernel`, `StoreArtifact`, `StoreArtifactBaseline`,
  `DiffArtifactBaseline`, `GetArtifact`, `ListArtifacts`, `RunCi`,
  `GetCiSummary`, `GetTestCase`, `GetTestBatch`, `SubmitOutput`.
- Reply timeouts (CLI): `RunCi` and `FuzzOp` wait up to
  `$GPUEMU_REQUEST_TIMEOUT_SECS` (default 21600 s, 6 h); every other request
  waits 30 s.

## Reference scripts

The daemon runs each op's `reference` script with `python3` (or the
configured interpreter) as a subprocess, once per test case.

- **stdin**: one JSON object, `{"inputs": {NAME: TENSOR, ...}, "kwargs":
  {KEY: "VALUE", ...}}`, where `TENSOR` is `{"shape": [...], "strides":
  [...], "dtype": "float32", "data": "<base64 of the raw little-endian
  bytes>"}`. When `oracle_fp64` is on in `gpuemu.toml` (the default), float inputs are
  promoted to `float64` before they are sent.
- **stdout**: one JSON `TENSOR` (`shape`, `dtype`, `data`) and nothing else.
- A non-zero exit status, invalid JSON or a timeout (default 60 s) fails the
  case.
- `gpuemu.references.ops.run(fn)` in the Python client implements this
  protocol; the scripts in `gpuemu-py/gpuemu/references/scripts/` use it.
  Older pages that show `pickle` on stdin/stdout describe a protocol the
  daemon does not speak.

## Environment variables

| Variable | Read by | Effect |
|---|---|---|
| `GPUEMU_SOCKET` | daemon, CLI, Python client | Socket path (see above). |
| `GPUEMU_REQUEST_TIMEOUT_SECS` | CLI | Reply timeout for `RunCi` and `FuzzOp`. |
| `HOME` | daemon, CLI, Python client | Base of `~/.gpuemu/` (socket, database, logs). |

`GPUEMU_CONFIG`, `GPUEMU_LOG_LEVEL`, `GPUEMU_NO_COLOR` and `RUST_LOG` appear
in older docs but **nothing reads them yet**: the config is always found by
walking up from the current directory, and the daemon always logs at `info`.

## CLI commands and exit status

Every command takes `-v/--verbose`; `gpuemu <command> --help` lists the rest.

| Command | What it does | Needs a running daemon |
|---|---|---|
| `gpuemu daemon` | `start [--background]`, `stop`, `status`, `logs` | `stop`, `status` |
| `gpuemu init` | Write `gpuemu.toml` (and optional CI templates, `--ci github\|gitlab`) | no |
| `gpuemu test` | Validate configured ops | yes |
| `gpuemu status` | Show whether a daemon is running | no |
| `gpuemu version` | Show version information | no |
| `gpuemu fuzz` | Fuzz ops with seeded inputs | yes |
| `gpuemu reproduce` | Re-run a failure by seed; `--reproducer` writes a self-contained reproducer | yes |
| `gpuemu minimize` | Shrink a failing case | yes |
| `gpuemu failures` | List stored failures | yes |
| `gpuemu lint` | Lint PTX/SASS artifacts against policy rules | yes |
| `gpuemu baseline` | Store current artifacts as a baseline | yes |
| `gpuemu diff` | Compare artifacts with the baseline | yes |
| `gpuemu artifacts` | Show artifact metrics | yes |
| `gpuemu ci` | Fuzz, lint and diff in one run; reports as text, JSON, JUnit, SARIF or PR Markdown | yes |
| `gpuemu coverage` | Correctness-coverage report (Codecov / JSON / text) | yes |
| `gpuemu report` | Report from stored results; `--format html --signed` signs it | yes |
| `gpuemu debug` | Interactive REPL | yes |

Exit status:

- `0`: success. For `gpuemu ci`, no failures and no regressions.
- `1`: `gpuemu ci` found failures or regressions; or any command failed
  (daemon unreachable, bad config, I/O error). `gpuemu ci` exits 1 when it
  cannot reach a daemon.
- `2`: invalid arguments (from the argument parser).

## Python client

- `gpuemu.Client(socket_path=None, timeout_ms=...)`: `socket_path` defaults
  as above. It connects lazily on the first request.
- `fuzz_op_client_side(op_name, run_op, ...)` asks the daemon for seeded
  cases, runs `run_op` locally, and submits each output for validation, so it
  needs a running daemon with `op_name` registered in `gpuemu.toml`.
- `value_distribution` is `"regular"` (default), `"boundary"` or
  `"adversarial"`. With `"adversarial"`, correct kernels that pass NaN or Inf
  inputs through fail the NaN check (see the README's "What doesn't work
  yet").
