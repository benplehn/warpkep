# warpkep

C++17 and CUDA solvers for two-body Kepler propagation and Lambert transfers. See the [README](https://github.com/benplehn/warpkep/blob/main/README.md#build-and-test-on-cpu) for the CPU build and trajectory examples.

## C++ CUDA

With CMake 3.24+, a CUDA toolkit, a supported host compiler and a compatible NVIDIA GPU:

```sh
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DWARPKEP_ENABLE_CUDA=ON -DWARPKEP_RUN_GPU_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/gpu --parallel
ctest --test-dir build/gpu --output-on-failure
```

In another CMake project, use `add_subdirectory(warpkep)` and link `warpkep` for CPU or `warpkep::cuda` for CUDA. For compile-only builds, set the target architecture explicitly and leave GPU tests off. The [CI workflow](https://github.com/benplehn/warpkep/blob/main/.github/workflows/ci.yml) has a Docker example.

## Python and CuPy

Python 3.10+ is required. `python -m pip install .` installs the CPU package with `warpkep.version()`. For the numerical APIs, install [compatible CuPy](https://docs.cupy.dev/en/stable/install.html) and build the CUDA extension:

```sh
python -m pip install . \
  -Ccmake.define.WARPKEP_ENABLE_CUDA=ON \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=native \
  -Ccmake.define.BUILD_TESTING=OFF
```

The [Python API](api.md#pythoncupy) includes a runnable propagation example. The flyby scripts also use NumPy, and `flyby_search.py` uses SciPy.

```{toctree}
:maxdepth: 1

api
benchmarks
```
