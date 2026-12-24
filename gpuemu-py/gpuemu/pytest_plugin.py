"""pytest plugin: check GPU kernels with gpuemu inside an ordinary test suite.

Installed with the ``gpuemu`` package and loaded by pytest automatically (the
``pytest11`` entry point). It adds:

* ``gpuemu_client``: a session fixture connected to a running gpuemu daemon.
  If no daemon answers, tests that use it are **skipped** with the reason, so
  a suite stays green on machines without one.
* ``gpuemu``: a fixture whose ``assert_kernel_ok(op, run_op, ...)`` fuzzes an
  op with daemon-generated, op-aware inputs, runs your kernel on each case,
  checks every output against the op's fp64 reference, and fails with the
  master seed, the failing case's seed, dtype, shape and layout, and how to
  replay it.
* Options ``--gpuemu-seed`` (fix the master seed, e.g. to replay a failure),
  ``--gpuemu-iterations`` (cases per check, default 50) and ``--gpuemu-socket``
  (the daemon socket; default ``$GPUEMU_SOCKET`` or ``~/.gpuemu/gpuemu.sock``).

Example::

    def test_my_softmax(gpuemu):
        gpuemu.assert_kernel_ok(
            "softmax",
            run_op=lambda inputs: my_softmax(torch.from_numpy(inputs["input"]).cuda()).cpu().numpy(),
            value_distribution="boundary",
        )

The op must be registered in the daemon's ``gpuemu.toml`` with a reference
script. Start the daemon with ``gpuemu daemon start`` in the project folder.
Disable the plugin with ``pytest -p no:gpuemu``.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pytest

DEFAULT_ITERATIONS = 50
_MAX_LISTED = 5


def pytest_addoption(parser):
    group = parser.getgroup("gpuemu", "gpuemu kernel checks")
    group.addoption("--gpuemu-seed", type=int, default=None,
                    help="master seed for gpuemu checks (default: a new seed per check, printed on failure)")
    group.addoption("--gpuemu-iterations", type=int, default=None,
                    help=f"test cases per gpuemu check (default {DEFAULT_ITERATIONS})")
    group.addoption("--gpuemu-socket", default=None,
                    help="gpuemu daemon socket (default $GPUEMU_SOCKET or ~/.gpuemu/gpuemu.sock)")


def pytest_configure(config):
    config.addinivalue_line("markers", "gpuemu: the test checks a kernel with the gpuemu daemon")


class KernelCheckFailed(AssertionError):
    """A kernel produced wrong output on at least one gpuemu test case."""


class KernelChecker:
    """What the ``gpuemu`` fixture returns: kernel checks bound to one daemon client."""

    def __init__(self, client, seed: Optional[int] = None, iterations: Optional[int] = None,
                 socket_path: Optional[str] = None):
        self.client = client
        self.seed = seed
        self.iterations = iterations or DEFAULT_ITERATIONS
        self.socket_path = socket_path

    def assert_kernel_ok(
        self,
        op: str,
        run_op: Callable[[Dict[str, np.ndarray]], Any],
        iterations: Optional[int] = None,
        value_distribution: str = "regular",
        op_schema: Optional[Dict[str, Any]] = None,
        dtypes: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Fuzz ``op`` and fail if ``run_op`` gets any case wrong.

        ``run_op`` takes a dict of input arrays (numpy) and returns the output
        (anything ``numpy.asarray`` accepts). ``iterations`` defaults to
        ``--gpuemu-iterations``; ``seed`` to ``--gpuemu-seed``, else a new one.
        ``value_distribution`` is ``"regular"`` (the client's default),
        ``"boundary"`` or ``"adversarial"``. Adversarial inputs contain NaN and
        Inf; with the daemon's default ``check_nan``/``check_inf`` settings an
        output that propagates them is flagged even when it matches the
        reference, so set those to ``false`` in ``gpuemu.toml`` for such ops.
        Returns a summary (``seed``, ``total``, ``passed``) when every case passes.
        """
        master = seed if seed is not None else self.seed
        if master is None:
            master = int(time.time_ns()) & 0xFFFFFFFFFFFFFFFF
        n = iterations if iterations is not None else self.iterations
        cases = self.client.get_test_batch(op, count=n, seed=master, op_schema=op_schema, dtypes=dtypes,
                                           value_distribution=value_distribution)
        failures = []
        for case in cases:
            try:
                out = np.asarray(run_op(case["inputs"]))
            except Exception as e:  # the kernel itself raised
                failures.append((case, f"run_op raised {type(e).__name__}: {e}"))
                continue
            result = self.client.submit_output(op, case["inputs"], out, case["seed"])
            if not result.passed:
                kinds = sorted({str(f.get("kind", "?")) for f in result.failures}) or ["mismatch"]
                failures.append((case, f"{', '.join(kinds)}; max abs diff {result.max_diff:.3g}, "
                                       f"max rel diff {result.max_rel_diff:.3g}"))
        if failures:
            raise KernelCheckFailed(self._message(op, master, len(cases), failures, value_distribution))
        return {"seed": master, "total": len(cases), "passed": len(cases)}

    def _message(self, op, master, total, failures, distribution) -> str:
        lines = [f"gpuemu: {op} failed {len(failures)} of {total} cases "
                 f"(master seed {master}, {distribution} inputs)"]
        for case, why in failures[:_MAX_LISTED]:
            shapes = {k: list(np.shape(v)) for k, v in case["inputs"].items()}
            lines.append(f"  case seed {case['seed']}: dtype {case['dtype']}, shape {case['shape']}, "
                         f"layout {case['layout']}, inputs {shapes}: {why}")
        if len(failures) > _MAX_LISTED:
            lines.append(f"  ... and {len(failures) - _MAX_LISTED} more")
        lines.append(f"Replay this check: pytest --gpuemu-seed {master} <this test>")
        lines.append(f"Regenerate the inputs: gpuemu.Client().get_test_batch({op!r}, count={total}, seed={master}, "
                     f"value_distribution={distribution!r})")
        return "\n".join(lines)


def _socket(config) -> str:
    return (config.getoption("--gpuemu-socket") or os.environ.get("GPUEMU_SOCKET")
            or os.path.expanduser("~/.gpuemu/gpuemu.sock"))


@pytest.fixture(scope="session")
def gpuemu_client(pytestconfig):
    """A client connected to the gpuemu daemon; skips the test if none answers."""
    try:
        from gpuemu.client import Client
    except ImportError as e:  # pragma: no cover - pynng missing
        pytest.skip(f"gpuemu client unavailable: {e}")
    sock = _socket(pytestconfig)
    probe = Client(socket_path=sock, timeout_ms=5000)
    try:
        probe.ping()
    except Exception as e:
        pytest.skip(f"no gpuemu daemon at {sock} ({type(e).__name__}); start one with `gpuemu daemon start` "
                    "or pass --gpuemu-socket")
    finally:
        probe.close()
    client = Client(socket_path=sock)
    yield client
    client.close()


@pytest.fixture
def gpuemu(gpuemu_client, pytestconfig) -> KernelChecker:
    """Kernel checks against the gpuemu daemon (see ``KernelChecker.assert_kernel_ok``)."""
    return KernelChecker(gpuemu_client, seed=pytestconfig.getoption("--gpuemu-seed"),
                         iterations=pytestconfig.getoption("--gpuemu-iterations"),
                         socket_path=_socket(pytestconfig))
