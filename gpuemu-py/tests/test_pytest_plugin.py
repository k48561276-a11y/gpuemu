"""The pytest plugin, run the way users run it: a separate pytest process that
loads the plugin through its entry point, against a live daemon (the identity
op of test_daemon_roundtrip) and against no daemon at all."""

import subprocess
import sys
import textwrap
from importlib.metadata import entry_points

import pytest

from .test_daemon_roundtrip import DAEMON, daemon  # noqa: F401  (the live-daemon fixture)

GOOD = """
def test_identity_kernel(gpuemu):
    summary = gpuemu.assert_kernel_ok("identity", run_op=lambda inputs: inputs["input"], iterations=8)
    assert summary["passed"] == summary["total"] == 8
"""

BUGGY = """
def test_buggy_kernel(gpuemu):
    gpuemu.assert_kernel_ok("identity", run_op=lambda inputs: inputs["input"] + 1.0, iterations=4)
"""

RAISES = """
def test_kernel_that_raises(gpuemu):
    def run_op(inputs):
        raise RuntimeError("CUDA error: illegal memory access")
    gpuemu.assert_kernel_ok("identity", run_op=run_op, iterations=2)
"""


def _pytest(tmp_path, body, *args):
    (tmp_path / "test_kernels.py").write_text(textwrap.dedent(body))
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
                           str(tmp_path / "test_kernels.py"), *args],
                          capture_output=True, text=True, cwd=tmp_path, timeout=300)


def test_plugin_is_registered_as_a_pytest11_entry_point():
    eps = [ep for ep in entry_points(group="pytest11") if ep.name == "gpuemu"]
    assert eps and eps[0].value == "gpuemu.pytest_plugin"


def test_options_are_listed_in_help(tmp_path):
    out = _pytest(tmp_path, GOOD, "--help").stdout
    for opt in ("--gpuemu-seed", "--gpuemu-iterations", "--gpuemu-socket"):
        assert opt in out


def test_no_daemon_skips_with_a_reason(tmp_path):
    res = _pytest(tmp_path, GOOD, f"--gpuemu-socket={tmp_path / 'nothing.sock'}")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "1 skipped" in res.stdout and "no gpuemu daemon at" in res.stdout


@pytest.mark.skipif(DAEMON is None, reason="gpuemu-daemon binary not built")
def test_correct_kernel_passes(tmp_path, daemon):  # noqa: F811
    res = _pytest(tmp_path, GOOD, f"--gpuemu-socket={daemon}")
    assert res.returncode == 0 and "1 passed" in res.stdout, res.stdout + res.stderr


@pytest.mark.skipif(DAEMON is None, reason="gpuemu-daemon binary not built")
def test_buggy_kernel_fails_with_seed_case_and_replay_commands(tmp_path, daemon):  # noqa: F811
    res = _pytest(tmp_path, BUGGY, f"--gpuemu-socket={daemon}", "--gpuemu-seed=7")
    out = res.stdout
    assert res.returncode == 1 and "1 failed" in out, out + res.stderr
    assert "identity failed 4 of 4 cases (master seed 7, regular inputs)" in out
    assert "case seed" in out and "dtype" in out and "shape" in out
    assert "pytest --gpuemu-seed 7" in out and "get_test_batch('identity', count=4, seed=7" in out
    # The same master seed replays the same cases.
    again = _pytest(tmp_path, BUGGY, f"--gpuemu-socket={daemon}", "--gpuemu-seed=7").stdout
    case_lines = lambda s: [ln for ln in s.splitlines() if "case seed" in ln]  # noqa: E731
    assert case_lines(out) == case_lines(again)


@pytest.mark.skipif(DAEMON is None, reason="gpuemu-daemon binary not built")
def test_a_kernel_that_raises_is_reported_as_a_failure(tmp_path, daemon):  # noqa: F811
    res = _pytest(tmp_path, RAISES, f"--gpuemu-socket={daemon}")
    assert res.returncode == 1 and "run_op raised RuntimeError: CUDA error" in res.stdout, res.stdout
