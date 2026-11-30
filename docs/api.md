# Solver API

## Units and inputs

Use one body-centred inertial frame and consistent units for positions (L), velocities (L/T), relative durations (T) and `mu` (L³/T²). Subtract absolute epochs before converting to the solver's precision. Inputs must be finite, with non-zero positions and positive `mu`. Applications supply ephemerides and check mission constraints.

- **Kepler** accepts positive, negative and zero durations. A valid zero-duration request returns the input with zero iterations. For non-zero durations, radial motion and zero initial velocity are unsupported.
- **Lambert** requires a strictly positive flight time. It rejects collinear and nearly collinear endpoints when the cross product of unit position vectors has norm at most `64 × epsilon`. The short arc uses the direction about `r1 × r2` with angle below π. The long arc uses the opposite direction and an angle above π. `M` adds that many complete revolutions before the final arc.

## C++ CPU

Scalar routines live under `warpkep::detail` and may change during development.

| Header under `warpkep/detail/` | Entry point | Returns |
| --- | --- | --- |
| `kepler_cpu.hpp` | `propagate_kepler_cpu(initial, dt, mu, options = {})` | Cartesian state, status and iterations (FP32 or FP64) |
| `lambert_cpu.hpp` | `solve_lambert_cpu<double>(r1, r2, dt, mu, arc, options = {})` | Departure and arrival velocities, status and iterations for `M = 0` |
| `lambert_multi_rev_cpu.hpp` | `solve_lambert_multi_rev_cpu<double>(r1, r2, dt, mu, arc, M, options = {})` | Branch slots, overall status and minimum-time diagnostics |

To try several revolution counts, check the result of `prepare_lambert_geometry` once and call `solve_lambert_multi_rev_prepared(prepared.geometry, mu, arc, M)` for each count. Prepare the geometry again if either endpoint, the duration, `mu` or the arc changes. [Runnable C++ example](https://github.com/benplehn/warpkep/blob/main/examples/lambert_multi_rev.cpp)

### Lambert branches

`M = 0` has one active slot. `M > 0` has two fixed slots in left/right order, and a successful right branch stays in slot 1 if the left branch fails. Iterate up to `slot_count` and read only slots with `result.status == success`. `solution_count` counts successful slots. Failed slots hold NaN velocities and root.

For `M > 0`, the solver compares the dimensionless flight time with the minimum for the requested arc and revolution count.

| Outcome | Meaning |
| --- | --- |
| `no_solution` | Below the minimum-time tolerance band |
| `near_minimum` | Inside the band, where distinct roots cannot be resolved at working precision |
| `success` | Both branches above the band met the solver criteria |

`complete` is true for a resolved request, including `no_solution`. Partial results and `near_minimum` have `complete = false`. Check `minimum.status` before reading its diagnostics. [Lambert formulation by Dario Izzo](https://arxiv.org/abs/1403.2705)

### Tolerances

Kepler defaults to 64 refinement iterations and a relative equation residual tolerance of `8 × epsilon`. Lambert defaults to 64 iterations each for root refinement and the minimum search. The relative time residual, absolute minimum bracket width and relative threshold tolerances default to `1e-12` and must lie strictly between 0 and 1. A multirevolution root must also lie strictly on the requested side of the minimum bracket. The minimum-time band incorporates an estimate of numerical uncertainty. Position and velocity error depend on the geometry and input scales.

Both status enums provide `success`, `invalid_input`, `unsupported_case`, `not_converged` and `numerical_failure`. Lambert also provides `no_solution` and `near_minimum`. Failed Kepler states and failed scalar Lambert velocities contain NaNs.

## C++ CUDA

Link `warpkep::cuda`. The launchers enqueue work on the caller's stream and use caller-owned device buffers. Each component, status and iteration array must hold at least `n` elements. Keep outputs disjoint from inputs and each other. Keep the buffers and stream alive until execution completes. Check the launch result and stream completion before reading outputs. An empty batch accepts null pointers.

| Header under `warpkep/cuda/` | Launcher | Buffers |
| --- | --- | --- |
| `kepler.hpp` | `launch_kepler_soa_float` or `launch_kepler_soa_double` | Six components per state in `rx, ry, rz, vx, vy, vz` order, one duration/status/iteration count per trajectory and shared `mu` |
| `lambert.hpp` | `launch_lambert_multi_rev_soa_double` | Two three-component position views, one duration per transfer, shared `mu`, arc, `M` and options. Allocate both output slots even for `M = 0` |

The Lambert launcher writes departure and arrival velocities, root, status and iterations per slot. It also writes the overall status, `slot_count`, `solution_count` and `complete` for each transfer.

## Python/CuPy

Use C-contiguous `float64` CuPy inputs on the same device. Produce them on that device's current stream or establish a dependency on the producing stream first. Both calls allocate outputs and return ready-to-use CuPy arrays.

### Kepler

`warpkep.propagate_kepler(states, durations, *, mu=1.0)` takes a `(6, N)` state array in `rx, ry, rz, vx, vy, vz` order and `(N,)` durations. It returns `(out, statuses, iterations)`. `out` has the same shape and dtype as `states`, and the diagnostics are `(N,)` arrays of `int32`.

```python
from math import pi

import cupy as cp
import warpkep
from warpkep import _cuda

states = cp.array([[1], [0], [0], [0], [1], [0]], dtype=cp.float64)
dt = cp.array([pi / 2], dtype=cp.float64)
out, statuses, _ = warpkep.propagate_kepler(states, dt)
if statuses[0].item() != _cuda.SUCCESS:
    raise RuntimeError("Kepler propagation failed")
print(out[:, 0].get())  # Approximately [0, 1, 0, -1, 0, 0].
```

### Lambert

`warpkep.solve_lambert(departures, arrivals, durations, *, mu=1.0, revolutions=0, long_arc=False)` takes two `(3, N)` position arrays and `(N,)` flight times in disjoint buffers. The tuple is ordered as follows.

| Returned arrays in order | Shape and dtype |
| --- | --- |
| `departure_velocities`, `arrival_velocities` | `(2, 3, N)`, `float64` |
| `roots` | `(2, N)`, `float64` |
| `branch_statuses`, `iterations` | `(2, N)`, `int32` |
| `statuses`, `slot_count`, `solution_count`, `complete` | `(N,)`, `int32` |

Check each active slot's status before using its velocities. `warpkep._cuda` exports the shared five status constants. Lambert adds `5` for `no_solution` and `6` for `near_minimum`. Array contract violations or invalid batch parameters raise exceptions. Individual numerical failures are reported in the status arrays. Discard the batch if CUDA execution raises an error.
