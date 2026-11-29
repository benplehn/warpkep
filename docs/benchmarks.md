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

Both runs use the same workload and eight batch sizes from 1 to 1,048,576. The CPU baseline uses a scalar FP64 solve for each trajectory and distributes trajectories across threads. Use `--threads N` to choose a limit from 1 to 256. The default is the hardware concurrency hint within that range. Each batch uses at most one thread per trajectory. Parallel CPU timing includes dispatch and waiting for existing workers. Each CSV has the same columns, and the timing logs identify the GPU precision and thread limit.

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

The measurements ran on a shared KVM guest with 16 vCPUs on an AMD Ryzen Threadripper PRO 9965WX, one thread per guest core, and a shared NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU. The measurements used GCC 13.3 (`-O3 -march=native`), CUDA 12.8.93, and commit `57163cc`.

For 1,048,576 trajectories, the standalone CPU benchmark measured 85.8, 43.1, 23.3, 15.6, and 15.8 ms with 2, 4, 8, 12, and 16 threads respectively. At 16 threads, the generic Release build took 17.2 ms with either worker strategy, rounded to one decimal place. The earlier two-thread cap applied to the combined benchmark at commit `7723601`.

With `-march=native`, GCC's vectorization report still marked the outer loop over trajectories as a missed optimization.

The combined benchmark measured these medians in milliseconds for the same batch size. The FP32 row compares GPU FP32 with the multithreaded CPU FP64 baseline.

| GPU precision | CPU FP64, serial | CPU FP64, 16 threads | GPU kernel | GPU with transfers |
| --- | ---: | ---: | ---: | ---: |
| FP64 | 168.7 | 13.38 | 12.76 | 14.86 |
| FP32 | 168.8 | 11.79 | 0.295 | 1.423 |

Across the four combined runs, the 16-thread CPU median ranged from 11.74 to 14.40 ms. The two FP64 kernel medians were 12.76 and 12.81 ms. Both FP32 kernel medians rounded to 0.295 ms.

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
