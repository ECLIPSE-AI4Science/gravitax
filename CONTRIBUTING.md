# Contributing to GRAVITAX

Thank you for helping to improve GRAVITAX. This guide is short on purpose.

## Development set-up

GRAVITAX needs Python 3.11 or newer. Install it in editable mode with the test extra:

```bash
pip install -e '.[test]'
```

Importing `gravitax` switches JAX to double precision (`jax_enable_x64`).

## Checks to run before a pull request

```bash
pytest -q              # the test suite on a CPU
python -m build        # the sdist and the wheel must build
twine check dist/*     # must report PASSED
```

Tests marked `slow` are skipped by default; run them with `pytest -m slow` when you change the solver.
The GPU route (`gravitax[gpu]`) needs an NVIDIA GPU. If you change it, run
`gpu_spectra` and `gpu_derivatives` on a GPU and say in the pull request how you checked the result.

## What a pull request should contain

- One logical change.
- A test for any change of behaviour; `pytest -q` passes.
- An entry in [`CHANGELOG.md`](CHANGELOG.md), newest first, in the same pull request.
- A matching update of the documentation under `docs/` when public behaviour changes.

## Licence of contributions

By contributing you agree that your contribution is released under the project's [MIT License](LICENSE).
