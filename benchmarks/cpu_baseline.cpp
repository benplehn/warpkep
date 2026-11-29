#include "kepler_workload.hpp"

#include <warpkep/detail/kepler_cpu.hpp>
#include <warpkep/version.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using warpkep::detail::KeplerPropagationResult;
using warpkep::detail::KeplerPropagationStatus;


void check_results(
    const std::vector<KeplerPropagationResult<double>>& serial,
    const std::vector<KeplerPropagationResult<double>>& parallel
) {
    for (std::size_t i = 0; i < serial.size(); ++i) {
        const auto& a = serial[i];
        const auto& b = parallel[i];
        if (a.status != b.status || a.iterations != b.iterations) {
            throw std::runtime_error("Status/iteration mismatch at index " + std::to_string(i));
        }
        if (a.status != KeplerPropagationStatus::success) {
            throw std::runtime_error(
                "Propagation failed at index " + std::to_string(i) + ": "
                + warpkep::detail::propagation_status_name(a.status)
            );
        }
        for (std::size_t k = 0; k < 3; ++k) {
            if (!std::isfinite(a.state.position[k]) || !std::isfinite(a.state.velocity[k])
                || a.state.position[k] != b.state.position[k]
                || a.state.velocity[k] != b.state.velocity[k]) {
                throw std::runtime_error("State mismatch at index " + std::to_string(i));
            }
        }
    }
}

double measure(warpkep_bench::CpuBatch& batch) {
    const auto start = std::chrono::steady_clock::now();
    batch.run();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(stop - start).count();
}



} // namespace

int main(int argc, char** argv) {
    try {
        using warpkep_bench::max_cpu_threads;
        using warpkep_bench::positive_integer;

        if (argc > 4) {
            throw std::invalid_argument("Usage: warpkep_cpu_baseline [count] [threads] [repeats]");
        }
        const unsigned int hint = std::thread::hardware_concurrency();
        const std::size_t count = argc > 1 ? positive_integer(argv[1]) : 200000;
        const std::size_t threads = argc > 2 ? positive_integer(argv[2])
            : std::min<std::size_t>({std::max(1u, hint), count, max_cpu_threads});
        const std::size_t repeats = argc > 3 ? positive_integer(argv[3]) : 5;
        if (threads > count || threads > max_cpu_threads) {
            throw std::invalid_argument("Thread count must be <= count and <= " + std::to_string(max_cpu_threads));
        }

        const auto inputs = warpkep_bench::make_inputs(count);
        std::vector<KeplerPropagationResult<double>> serial(count), parallel(count);
        warpkep_bench::CpuBatch serial_batch(inputs, serial, 1);
        warpkep_bench::CpuBatch parallel_batch(inputs, parallel, threads);
        std::vector<double> serial_times, parallel_times;
        serial_times.reserve(repeats);
        parallel_times.reserve(repeats);

        // Warm both paths and check partitioning before timing.
        serial_batch.run();
        parallel_batch.run();
        check_results(serial, parallel);

        for (std::size_t trial = 0; trial < repeats; ++trial) {
            // Alternate order to reduce a systematic thermal/order bias.
            if (trial % 2 == 0) {
                serial_times.push_back(measure(serial_batch));
                parallel_times.push_back(measure(parallel_batch));
            } else {
                parallel_times.push_back(measure(parallel_batch));
                serial_times.push_back(measure(serial_batch));
            }
            check_results(serial, parallel); // Outside the timed interval.
        }

        const double serial_seconds = warpkep_bench::median(serial_times);
        const double parallel_seconds = warpkep_bench::median(parallel_times);
        if (serial_seconds <= 0.0 || parallel_seconds <= 0.0) {
            throw std::runtime_error("Batch too short for the clock: increase count");
        }
        std::cout << "warpkep " << warpkep::version() << '\n'
                  << "Compiler: " << __VERSION__ << '\n'
                  << "Workload: normalized two-body, mu=1, FP64\n"
                  << "Propagations per batch: " << count << '\n'
                  << "Hardware concurrency hint: " << hint << '\n'
                  << "Threads used: " << threads << '\n'
                  << "Timed repeats: " << repeats << '\n'
                  << "Failures: 0\n"
                  << "Serial/parallel states, statuses and iterations: identical\n"
                  << "Timing includes dispatch and completion with persistent CPU workers.\n"
                  << "Worker creation, allocation, warm-up and checks run outside timing.\n"
                  << std::fixed << std::setprecision(3)
                  << "Serial median: " << serial_seconds * 1000.0 << " ms\n"
                  << "Parallel median: " << parallel_seconds * 1000.0 << " ms\n"
                  << "Serial throughput: " << static_cast<double>(count) / serial_seconds
                  << " propagations/s\n"
                  << "Parallel throughput: " << static_cast<double>(count) / parallel_seconds
                  << " propagations/s\n"
                  << "Speedup: " << serial_seconds / parallel_seconds << "x\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU baseline failed: " << error.what() << '\n';
        return 1;
    }
}
