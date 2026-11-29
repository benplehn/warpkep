#pragma once

#include <warpkep/detail/kepler_cpu.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

// Shared benchmark workload: the CPU and GPU benchmarks use the same inputs.
namespace warpkep_bench {

using warpkep::detail::CartesianState;
using warpkep::detail::KeplerPropagationResult;

struct Input {
    CartesianState<double> state;
    double dt;
};

// Fixed, normalized workload: circular, elliptic and hyperbolic states,
// with different orientations, radii and positive/negative durations.
// Generation is excluded from the measured interval.
inline std::vector<Input> make_inputs(std::size_t count) {
    const double pi = std::acos(-1.0);
    std::vector<Input> inputs(count);

    for (std::size_t i = 0; i < count; ++i) {
        const double angle = 2.0 * pi * static_cast<double>(i % 997) / 997.0;
        const double radius = 0.8 + 1.2 * static_cast<double>(i % 251) / 251.0;
        const double inclination = 0.6 * static_cast<double>(i % 127) / 127.0;
        const double speed_factor = (i % 3 == 0) ? 1.0 : (i % 3 == 1 ? 0.75 : 1.65);
        const double speed = speed_factor / std::sqrt(radius);  // mu = 1
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        inputs[i].state = {
            {radius * c, radius * s, 0.0},
            {-speed * s * std::cos(inclination),
             speed * c * std::cos(inclination),
             speed * std::sin(inclination)}
        };

        const double duration = 0.2 + 1.8 * static_cast<double>(i % 509) / 509.0;
        inputs[i].dt = (i % 2 == 0) ? duration : -duration;
    }
    return inputs;
}

// Each call writes only [begin, end); inputs are shared read-only.
inline void propagate_range(
    const std::vector<Input>& inputs,
    std::vector<KeplerPropagationResult<double>>& outputs,
    std::size_t begin, std::size_t end
) noexcept {
    for (std::size_t i = begin; i < end; ++i) {
        outputs[i] = warpkep::detail::propagate_kepler_cpu<double>(
            inputs[i].state, inputs[i].dt, 1.0
        );
    }
}


// Single caller, with equally sized, stable buffers and 1 <= thread_count <= batch size.
// Workers keep their contiguous ranges and the caller processes the last range.
class CpuBatch {
public:
    CpuBatch(
        const std::vector<Input>& inputs,
        std::vector<KeplerPropagationResult<double>>& outputs,
        std::size_t thread_count
    ) : inputs_(inputs), outputs_(outputs) {
        const std::size_t base = inputs.size() / thread_count;
        const std::size_t extra = inputs.size() % thread_count;
        const auto boundary = [&](std::size_t t) {
            return t * base + std::min(t, extra);
        };
        caller_begin_ = boundary(thread_count - 1);
        workers_.reserve(thread_count - 1);
        try {
            for (std::size_t t = 0; t + 1 < thread_count; ++t) {
                workers_.emplace_back(&CpuBatch::worker, this, boundary(t), boundary(t + 1));
            }
        } catch (...) {
            stop_workers();
            throw;
        }
    }

    ~CpuBatch() { stop_workers(); }
    CpuBatch(const CpuBatch&) = delete;
    CpuBatch& operator=(const CpuBatch&) = delete;

    void run() {
        if (workers_.empty()) {
            propagate_range(inputs_, outputs_, 0, inputs_.size());
            return;
        }

        {
            const std::lock_guard<std::mutex> lock(mutex_);
            pending_ = workers_.size();
            ++generation_;
        }
        start_.notify_all();
        propagate_range(inputs_, outputs_, caller_begin_, inputs_.size());
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [&] { return pending_ == 0; });
    }

private:
    void worker(std::size_t begin, std::size_t end) {
        std::size_t last_generation = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            start_.wait(lock, [&] { return stopping_ || generation_ != last_generation; });
            if (stopping_) {
                return;
            }
            last_generation = generation_;
            lock.unlock();
            propagate_range(inputs_, outputs_, begin, end);
            lock.lock();
            if (--pending_ == 0) {
                done_.notify_one();
            }
        }
    }

    void stop_workers() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        start_.notify_all();
        for (auto& worker : workers_) {
            worker.join();
        }
    }

    const std::vector<Input>& inputs_;
    std::vector<KeplerPropagationResult<double>>& outputs_;
    std::size_t caller_begin_ = 0;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    std::size_t generation_ = 0;
    std::size_t pending_ = 0;
    bool stopping_ = false;
};

inline constexpr std::size_t max_cpu_threads = 256;

inline std::size_t positive_integer(const char* argument) {
    const std::string_view text(argument);
    std::size_t value = 0;
    const auto* end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value == 0) {
        throw std::invalid_argument("Arguments must fit a positive size_t");
    }
    return value;
}


inline double median(std::vector<double> times) {
    std::sort(times.begin(), times.end());
    const std::size_t middle = times.size() / 2;
    return (times.size() % 2 == 0)
        ? 0.5 * (times[middle - 1] + times[middle]) : times[middle];
}

} // namespace warpkep_bench
