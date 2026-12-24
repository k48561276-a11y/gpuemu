# pytest plugin

Kernel projects already run their tests with pytest. The `gpuemu` Python
package ships a pytest plugin, so a gpuemu check is one fixture and one call
inside the tests you have, with no glue code for the daemon or the results.

The plugin loads automatically once the package is installed (it is registered
under pytest's `pytest11` entry point). Turn it off with `pytest -p no:gpuemu`.

## A first check

Register the op and its fp64 reference script in `gpuemu.toml`, start the
daemon in that folder, and write a test that uses the `gpuemu` fixture:

```bash
pip install "gpuemu[torch]"
gpuemu daemon start          # in the folder with gpuemu.toml
```

```python
import torch

def test_my_softmax(gpuemu):
    gpuemu.assert_kernel_ok(
        "softmax",
        run_op=lambda inputs: my_softmax(torch.from_numpy(inputs["input"]).cuda()).cpu().numpy(),
        iterations=50,
        value_distribution="boundary",
    )
```

`assert_kernel_ok` asks the daemon for `iterations` op-aware test cases (shapes,
dtypes, layouts and values from one master seed), runs your kernel on each, and
checks every output against the reference with the op's tolerances. If every
case passes it returns `{"seed", "total", "passed"}`. If any fails, the test
fails with a message like this:

```
gpuemu: softmax failed 3 of 50 cases (master seed 7, boundary inputs)
  case seed 9813216260069832266: dtype float16, shape [2, 256, 512], layout strided, inputs {'input': [2, 256, 512]}: Mismatch; max abs diff 0.0312, max rel diff 0.5
  ...
Replay this check: pytest --gpuemu-seed 7 <this test>
Regenerate the inputs: gpuemu.Client().get_test_batch('softmax', count=50, seed=7, value_distribution='boundary')
```

A kernel that raises (a CUDA error, a shape assertion) is reported as a failing
case too, with the exception.

## Options

| option | default | what it does |
|---|---|---|
| `--gpuemu-seed N` | a new seed per check | fix the master seed, for example to replay a failure from CI |
| `--gpuemu-iterations N` | 50 | cases per check when the test does not pass `iterations=` |
| `--gpuemu-socket PATH` | `$GPUEMU_SOCKET`, else `~/.gpuemu/gpuemu.sock` | where the daemon listens |

`assert_kernel_ok` also takes `op_schema=` (linked shapes for ops such as matmul
and attention), `dtypes=` and `seed=`, with the same meaning as in
`Client.fuzz_op_client_side`.

## No daemon, no failure

The `gpuemu_client` fixture behind `gpuemu` pings the daemon once per session.
If nothing answers, every test that uses it is **skipped** with the reason
(`no gpuemu daemon at ...`), so the same suite runs on laptops and runners that
have no daemon. Use `gpuemu_client` directly when you need the raw `Client`.

## Value distributions and NaN

`value_distribution` is `"regular"` by default, as in the client.
`"boundary"` adds zeros, ±1, tiny and large magnitudes; `"adversarial"` mixes
in NaN and ±Inf. The daemon's `check_nan` and `check_inf` settings (on by
default) flag any non-finite output, even one that matches a reference which
propagates the NaN. For ops where propagating NaN is correct, set them to
`false` in `gpuemu.toml` before you use adversarial inputs.

## In CI

Run the daemon as a step before pytest, or use the
[GitHub Action](ci-integration.md). Pin `--gpuemu-seed` in the job if you want
every run to check the same cases, or leave it unset to explore new seeds and
copy the printed seed into a regression test when one fails.
