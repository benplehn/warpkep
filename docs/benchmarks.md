# Benchmarks

The Kepler benchmarks measure serial and parallel CPU propagation and compare CPU and GPU timings. The Lambert benchmark measures batched GPU solves.

## CPU baseline

```bash
cmake -S . -B build/bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DWARPKEP_BUILD_BENCHMARKS=ON \
  -DWARPKEP_ENABLE_CUDA=OFF
cmake --build build/bench --target warpkep_cpu_baseline --parallel 2
./build/bench/warpkep_cpu_baseline 200000 4 5
```

Arguments are `[count] [threads] [repeats]`, all positive integers. This example runs 200,000 propagations with four threads and five repeats. The benchmark reuses its CPU workers across repetitions and checks serial/parallel agreement outside the measured interval.

Set `-DWARPKEP_BENCHMARK_NATIVE=ON` at configure time to add `-march=native` to both Kepler benchmark executables when built. Use a Release build for the timing comparison and record the CPU model and available logical CPUs with the results.

## CPU/GPU comparison

On a CUDA machine:

```bash
cmake -S . -B build/bench-gpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DWARPKEP_BUILD_BENCHMARKS=ON \
  -DWARPKEP_BENCHMARK_NATIVE=ON \
  -DWARPKEP_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/bench-gpu --target warpkep_kepler_benchmark --parallel 2
./build/bench-gpu/warpkep_kepler_benchmark --threads 16 \
  > build/bench-gpu/fp64.csv 2> build/bench-gpu/fp64.log
./build/bench-gpu/warpkep_kepler_benchmark --fp32 --threads 16 \
  > build/bench-gpu/fp32.csv 2> build/bench-gpu/fp32.log
```

Both runs use the same workload and eight batch sizes from 1 to 1,048,576. The CPU baseline is FP64 in both runs. Use `--threads N` to choose a limit from 1 to 256. The default is the hardware concurrency hint within that range. Each batch uses at most one thread per trajectory. Parallel CPU timing includes dispatch and waiting for existing workers. Each CSV has the same columns, and the timing logs identify the GPU precision and thread limit.

| CSV column | Meaning |
| --- | --- |
| `n`, `threads` | Batch size and CPU parallelism |
| `cpu_serial_ms` | Median serial CPU propagation time |
| `cpu_parallel_ms` | Median parallel CPU propagation time |
| `gpu_kernel_ms` | Per-launch kernel time measured with CUDA events on resident data |
| `gpu_total_ms` | Input transfer, one launch, output/status/iteration transfers and synchronization |
| `max_error_r`, `max_error_v` | Maximum Euclidean position/velocity errors against CPU FP64 in normalized units |

GPU memory and pinned host buffers are allocated before timing. After a one-second warm-up, the program takes nine samples, with 32 launches per kernel timing sample. The measurement including transfers excludes allocation and CPU conversion from AoS to SoA. It does not include the Python/CuPy wrapper's allocation and binding costs.

The CPU and GPU use the same propagation code. Their agreement helps catch execution errors; the separate [reference comparisons](validation.md#independent-kepler-references) check numerical accuracy independently.

### Example measurements

One run on a shared NVIDIA RTX PRO 6000 Blackwell Workstation Edition (CUDA 12.8.93, GCC 13.3, Release, commit `7723601`) produced these medians in milliseconds.

| Trajectories | FP64 kernel | FP32 kernel | FP64 with transfers | FP32 with transfers |
| ---: | ---: | ---: | ---: | ---: |
| 262,144 | 3.545 | 0.103 | 4.094 | 0.396 |
| 1,048,576 | 12.742 | 0.295 | 14.838 | 1.424 |

Across the eight FP32 batches, the maximum position and velocity errors against CPU FP64 were `5.42e-6` and `1.69e-5` in normalized units.

## Lambert batches on CUDA

Configure `build/bench-gpu` as above and run the Lambert target on a CUDA machine.

```bash
cmake --build build/bench-gpu --target warpkep_lambert_benchmark --parallel 2
./build/bench-gpu/warpkep_lambert_benchmark
```

The benchmark repeats the same one-revolution short transfer in batches of 524,288, 1,048,576 and 524,288. After one warm-up launch per batch size, it reports median time per batch and transfers per second from nine samples of 32 launches. CUDA events measure work with arrays already on the GPU. Each transfer must return two solutions and a complete result. For comparisons of the numerical values, see [GPU validation](validation.md#gpu-execution).

## Reporting a result

Publish the CSV and metadata together, including:

- Source commit, compiler, build flags and arithmetic mode.
- CPU model, thread count, GPU model, driver and CUDA toolkit.
- Batch size, precision, input distribution and solver settings.
- Warm-up, number of repeats, use of medians, and success/failure counts.
- Accuracy checks and observed errors, using comparable inputs and tolerances for each method.
- Kernel time with data already on the GPU, time including transfers, and full application time where available.

Wait for asynchronous work to finish before stopping the timer. Timing the host launch call alone measures submission overhead. State which costs are included so readers can judge whether a measured speedup applies to their workload.
