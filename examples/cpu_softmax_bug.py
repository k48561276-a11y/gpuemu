#!/usr/bin/env python3
"""CPU quick start: watch gpuemu catch a softmax tail-mask bug, no GPU needed.

    cargo build --release -p gpuemu-daemon
    uv run --project gpuemu-py python examples/cpu_softmax_bug.py

The script checks its toolchain first (Python packages, the daemon binary,
the client/daemon protocol version), starts a private daemon in a temporary
HOME, registers `softmax` with the bundled fp64 reference, and fuzzes two
numpy kernels through the real client/daemon path:

* a correct softmax (the control), and
* an LLM-style softmax whose reduction is sized to a 128-wide block and does
  not mask the tail, so it is right only when the last dimension is a
  multiple of 128. A one-shape check at H=256 passes it.

It prints the failure count for each and, for the first failure, the case
seed and the error. It exits 0 when the control passes and the
bug is caught, and 1 otherwise. Set GPUEMU_DAEMON to use a specific daemon.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ITERATIONS = 40
SEED = 20261217

# Shapes the fuzzer may pick. H=256 is the "benchmark" shape where the bug
# hides; H=3 and H=1025 leave a partial tile.
SOFTMAX_SCHEMA = {
    "name": "softmax",
    "dims": [
        {"name": "B", "candidates": [1, 2, 8]},
        {"name": "S", "candidates": [1, 7, 128]},
        {"name": "H", "candidates": [3, 256, 1025]},
    ],
    "inputs": [{"name": "input", "dims": ["B", "S", "H"]}],
    "output": {"name": "out", "dims": ["B", "S", "H"]},
}


def check(label: str, ok: bool, detail: str) -> bool:
    print(f"[check] {label:<28} {'ok  ' if ok else 'FAIL'} {detail}")
    return ok


def find_daemon() -> str | None:
    env = os.environ.get("GPUEMU_DAEMON")
    if env:
        return env if Path(env).exists() else None
    found = [REPO / "target" / p / "gpuemu-daemon" for p in ("release", "debug")]
    found = [p for p in found if p.exists()]
    if not found:
        on_path = shutil.which("gpuemu-daemon")
        return on_path
    return str(max(found, key=lambda p: p.stat().st_mtime))


def softmax_correct(inputs):
    import numpy as np

    x = inputs["input"].astype(np.float32)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)).astype(inputs["input"].dtype)


def softmax_tail_bug(inputs):
    """Reduction padded to a 128 block with zeros that leak into the sum."""
    import numpy as np

    x = inputs["input"].astype(np.float32)
    h = x.shape[-1]
    padded = -(-h // 128) * 128
    xp = np.concatenate([x, np.zeros(x.shape[:-1] + (padded - h,), np.float32)], axis=-1)
    e = np.exp(xp - xp.max(axis=-1, keepdims=True))
    out = (e / e.sum(axis=-1, keepdims=True))[..., :h]  # BUG: padded zeros counted
    return out.astype(inputs["input"].dtype)


def main() -> int:
    ok = check("python", sys.version_info >= (3, 9), sys.version.split()[0])
    try:
        import numpy as np  # noqa: F401
        import pynng  # noqa: F401
        from gpuemu import Client, __version__
        from gpuemu.client import PROTOCOL_VERSION, ClientError

        ok &= check("gpuemu, numpy, pynng", True, f"gpuemu {__version__}")
    except ImportError as e:
        check("gpuemu, numpy, pynng", False, f"{e} (run via `uv run --project gpuemu-py`)")
        return 1
    daemon = find_daemon()
    ok &= check("gpuemu-daemon binary", daemon is not None,
                daemon or "not found: cargo build --release -p gpuemu-daemon")
    ok &= check("python3 for references", shutil.which("python3") is not None,
                shutil.which("python3") or "the daemon runs reference scripts with python3")
    if not ok:
        return 1

    import gpuemu.references  # bundled fp64 reference scripts

    softmax_ref = Path(gpuemu.references.__file__).parent / "scripts" / "softmax.py"

    work = Path(tempfile.mkdtemp(prefix="gpuemu-qs-"))
    home = Path(tempfile.mkdtemp(prefix="gpuemu-h-"))
    (work / "gpuemu.toml").write_text(
        "[project]\nname = \"cpu-quickstart\"\n\n"
        "[[ops]]\nname = \"softmax\"\n"
        f"reference = \"{softmax_ref}\"\n"
        "input_names = [\"input\"]\nexecution_mode = \"client_side\"\n"
        "tolerances = { float32 = 1e-5, float16 = 2e-2 }\n"
    )
    sock = str(home / ".gpuemu" / "gpuemu.sock")
    env = dict(os.environ, HOME=str(home), GPUEMU_SOCKET=sock)
    proc = subprocess.Popen([daemon], cwd=work, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline, info = time.time() + 20, None
        while time.time() < deadline and proc.poll() is None and not Path(sock).exists():
            time.sleep(0.1)
        while time.time() < deadline and proc.poll() is None:
            try:
                with Client(socket_path=sock, timeout_ms=1500) as c:
                    info = c.ping()
                break
            except ClientError:  # socket exists but the daemon is not serving yet
                time.sleep(0.2)
        if not check("daemon answers ping", info is not None,
                     f"v{info['version']}" if info else "no reply in 20 s"):
            return 1
        if not check("protocol version", info["protocol_version"] == PROTOCOL_VERSION,
                     f"daemon {info['protocol_version']}, client {PROTOCOL_VERSION}"):
            return 1

        print(f"\nFuzzing `softmax`: {ITERATIONS} seeded cases per kernel, "
              f"fp64 reference, H in {{3, 256, 1025}}\n")
        results = {}
        with Client(socket_path=sock, timeout_ms=60000) as c:
            for label, fn in (("correct softmax (control)", softmax_correct),
                              ("tail-mask bug", softmax_tail_bug)):
                r = c.fuzz_op_client_side("softmax", run_op=fn, iterations=ITERATIONS,
                                          seed=SEED, op_schema=SOFTMAX_SCHEMA,
                                          dtypes=["float32", "float16"])
                results[label] = r
                print(f"  {label:<26} {r.failed}/{r.total} cases failed")
                if r.failures:
                    f = r.failures[0]
                    print(f"    first failure: case seed {f.seed}, max |error| {f.max_diff:.3g}")
                    print(f"    the master seed ({SEED}) regenerates the same cases on any machine")
        control, bug = results["correct softmax (control)"], results["tail-mask bug"]
        caught = control.failed == 0 and bug.failed > 0
        print("\nResult:", "bug caught, control clean" if caught else "UNEXPECTED")
        return 0 if caught else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
