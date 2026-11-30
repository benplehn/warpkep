# warpkep

Two-body Kepler propagation and Lambert transfers in C++17 and CUDA. Lambert supports short and long arcs and a requested number of revolutions.

| Interface | Kepler | Lambert |
| --- | --- | --- |
| CPU C++ (internal) | FP32 / FP64 | FP64 |
| C++ CUDA batches | FP32 / FP64 | FP64 |
| Python/CuPy batches | FP64 | FP64 |

The CUDA and Python numerical interfaces are experimental.

## Build and test on CPU

Use a C++17 compiler and CMake 3.24+.

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/cpu --parallel
ctest --test-dir build/cpu --output-on-failure
```

## Documentation

- [CUDA and Python setup](docs/index.md)
- [API, units and failure codes](docs/api.md)
- [Benchmarks and validation](docs/benchmarks.md)
- [Contributing](CONTRIBUTING.md)

## Examples

- [C++ multi-revolution Lambert](examples/lambert_multi_rev.cpp) checks both solutions by propagating to the arrival point.
- [Rendezvous](tests/test_python_rendezvous.py) evaluates and refines a date grid.
- [Flyby](examples/flyby.py) checks periapsis at an encounter. [Flyby search](examples/flyby_search.py) refines the encounter date and compares beam pruning with exhaustive matching.

[Apache-2.0 license](LICENSE)
