# Contributing

Run the [CPU tests](README.md#build-and-test-on-cpu) and, for CUDA changes, the [GPU tests](docs/index.md#c-cuda). Keep build outputs and timing logs under `build/`.

For numerical changes, describe the inputs, tolerances and observed errors. Exercise failure cases as well as successful solves. For Lambert, check arrival position and velocity by propagation and retain each solution's revolution count, arc and branch. Use the [validation and benchmark guide](docs/benchmarks.md) for reproducible checks.

## Build the docs

Use Python 3.11+ from the repository root:

```sh
python -m pip install -r docs/requirements.txt
python -m sphinx -n -W --keep-going -b html docs build/docs
```
