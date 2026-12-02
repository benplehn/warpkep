# Benchmarks and validation

## CPU baseline

```sh
cmake -S . -B build/bench-cpu -DCMAKE_BUILD_TYPE=Release -DWARPKEP_BUILD_BENCHMARKS=ON
cmake --build build/bench-cpu --target warpkep_cpu_baseline --parallel
./build/bench-cpu/warpkep_cpu_baseline 1048576 16 9
```

Arguments are batch size, threads and repeats. CPU timings use scalar FP64 propagation with persistent workers. Validation runs outside the timed intervals. Set `-DWARPKEP_BENCHMARK_NATIVE=ON` for host-specific compilation of the Kepler benchmarks with `-march=native`.

## CUDA benchmarks

```sh
cmake -S . -B build/bench-gpu -DCMAKE_BUILD_TYPE=Release \
  -DWARPKEP_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native \
  -DWARPKEP_BUILD_BENCHMARKS=ON -DWARPKEP_BENCHMARK_NATIVE=ON
cmake --build build/bench-gpu --target warpkep_kepler_benchmark warpkep_lambert_benchmark --parallel
./build/bench-gpu/warpkep_kepler_benchmark --threads 16 \
  > build/bench-gpu/fp64.csv 2> build/bench-gpu/fp64.log
./build/bench-gpu/warpkep_kepler_benchmark --threads 16 --fp32 \
  > build/bench-gpu/fp32.csv 2> build/bench-gpu/fp32.log
./build/bench-gpu/warpkep_lambert_benchmark
```

The Kepler benchmark uses the same eight batch sizes and FP64 CPU reference in both runs. `--threads N` sets a limit of 1 to 256 and defaults to the hardware concurrency hint within that range.

| CSV fields | Measurement |
| --- | --- |
| `n`, `threads` | Batch size and CPU thread count |
| `cpu_serial_ms`, `cpu_parallel_ms` | Median CPU times. Parallel timing includes dispatch and completion for existing workers |
| `gpu_kernel_ms` | CUDA event timing with data resident |
| `gpu_total_ms` | Transfer in, one launch, transfer out and synchronization |
| `max_error_r`, `max_error_v` | Maximum position and velocity errors against CPU FP64 in normalized units |

Kepler uses nine samples after warm-up, with 32 launches per kernel sample. Timings exclude allocation, input packing and Python wrapper costs. Lambert times the resident FP64 kernel for one repeated short-arc, one-revolution case with two solutions.

### Example measurements

Medians for 1,048,576 trajectories on a shared KVM guest with 16 vCPUs (AMD Ryzen Threadripper PRO 9965WX) and a shared RTX PRO 6000 Blackwell Workstation Edition. Build `57163cc`, GCC 13.3 with `-O3 -march=native`, CUDA 12.8.93. GCC reported that the CPU loop over trajectories remained scalar.

| GPU precision | CPU FP64, serial | CPU FP64, 16 threads | GPU kernel | GPU with transfers |
| --- | ---: | ---: | ---: | ---: |
| FP64 | 168.7 ms | 13.38 ms | 12.76 ms | 14.86 ms |
| FP32 | 168.8 ms | 11.79 ms | 0.295 ms | 1.423 ms |

The FP32 row compares GPU FP32 with multithreaded CPU FP64. Across four runs, the 16-thread CPU median ranged from 11.74 to 14.40 ms. Across the eight FP32 batch sizes, the maximum normalized errors were `5.42e-6` in position and `1.69e-5` in velocity.

## End-to-end flyby search

The benchmark starts with candidate arrival dates and ends with the best admissible trajectory. Both methods include the periapsis check and total Δv. The validation compares flyby dates, verdicts, periapses and costs before timing.

Use a CUDA-enabled warpkep build with CuPy and SciPy. [Python setup](index.md#python-and-cupy)

```sh
python benchmarks/flyby_search_benchmark.py --sizes 3 30 300 --warmup 2 --repeats 5
```

Measured at commit `74fc943385e4` on a shared NVIDIA RTX PRO 6000 Blackwell Workstation Edition with CuPy 14.2.0. Each method used two warm-ups and five timed trials, with GPU synchronization before and after each trial. The table shows medians from a run without Nsight.

| Arrival dates | Brent (ms) | Batched bisection (ms) | Brent / batched |
| ---: | ---: | ---: | ---: |
| 3 | 24.884 | 28.874 | 0.862× |
| 30 | 249.939 | 29.071 | 8.598× |
| 300 | 2474.858 | 47.701 | 51.882× |

Brent had the lower median at three dates. Both methods selected an arrival at 1,010 s with a total Δv of 6.008701 km/s for all three batch sizes.

## Validation

Run the [CPU tests](https://github.com/benplehn/warpkep/blob/main/README.md#build-and-test-on-cpu) for analytical Kepler and Lambert cases. Lambert checks cover both arcs, flight-time residuals, arrival states, and the multirevolution threshold and partial-failure cases. CPU/GPU agreement tests the shared implementation. The independent comparisons cover Kepler.

### GPU execution

After the [CUDA build](index.md#c-cuda), run on an NVIDIA GPU:

```sh
ctest --test-dir build/gpu -L gpu --output-on-failure
./build/gpu/warpkep_test_kepler_gpu --samples build/gpu/gpu_samples.json
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  ./build/gpu/warpkep_test_kepler_gpu
python -m pytest -q tests/test_python_cuda.py tests/test_python_rendezvous.py
```

The pytest runs require the CUDA-enabled Python package. Kepler tests cover both precisions, block boundaries, empty and mixed batches, plus FP64 conserved quantities and round trips. FP32 checks compare 33 cases against CPU FP64 with scaled error limits of `1e-5`, or `2e-4` for the two ten-revolution cases. On the benchmark GPU, the largest scaled position and velocity errors were `9.34e-5` and `1.56e-5` after ten forward revolutions. Lambert GPU tests check roots, velocities, residuals and statuses against CPU FP64 for both arcs at `M = 0, 1, 2`.

### Independent Kepler references

The comparison uses FP64 samples, pykep 3.0.1, heyoka.py 7.10.1 and Barker's equation for exact parabolic cases.

```sh
cmake --build build/cpu --target warpkep_cpu_samples
./build/cpu/warpkep_cpu_samples > build/cpu/propagation_samples.json
docker build --platform linux/amd64 -f docker/Dockerfile.references -t warpkep-references:dev docker
docker run --rm --platform linux/amd64 -v "$PWD:/workspace:ro" -w /workspace \
  warpkep-references:dev python validation/compare_cpu_references.py build/cpu/propagation_samples.json
```

The comparison reports six known pykep divergences near or at the parabolic limit. heyoka must pass all cases. The same script accepts the FP64 samples exported by the GPU tests.

Hosted CI runs the CPU and independent reference checks and compiles CUDA. For new measurements, record the source revision, hardware, compiler flags, workload, precision, timing scope and observed errors.
