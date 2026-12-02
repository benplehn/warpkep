import argparse
import contextlib
import io
import statistics
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import flyby_search as fs  

T_C_WINDOW = (990.0, 1010.0)  # fenêtre des dates d'arrivée (s)
REFERENCE_DV = 6.008701       # meilleur Δv total du TD16 pour 3 dates (km/s)


def arrival_dates(n):
    """n dates d'arrivée régulièrement espacées dans T_C_WINDOW."""
    return np.linspace(*T_C_WINDOW, n).tolist()


def full_search(t_c_values, r_a, state_c_ref):
    """Recherche complète : un Brent par t_c, puis le meilleur trajet admissible."""
    with contextlib.redirect_stdout(io.StringIO()):
        results = [fs.evaluate_arrival(t_c, r_a, state_c_ref) for t_c in t_c_values]
    results = [r for r in results if r is not None]
    admissible = [r for r in results if r["feasible"]]
    best = min(admissible, key=lambda r: r["dv_total"]) if admissible else None

    return results, admissible, best


def count_evaluations(t_c_values, r_a, state_c_ref):
    """Essai non chronométré : compte les appels de f(t_b) faits par Brent et les bornes."""
    original = fs.flyby_residual_at
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    fs.flyby_residual_at = counted
    try:
        outcome = full_search(t_c_values, r_a, state_c_ref)
    finally:
        fs.flyby_residual_at = original
    return outcome, calls


def timed_run(t_c_values, r_a, state_c_ref):
    """Un essai chronométré, GPU synchronisé avant et après."""
    device = cp.cuda.Device()
    device.synchronize()
    start = time.perf_counter()
    full_search(t_c_values, r_a, state_c_ref)
    device.synchronize()
    return (time.perf_counter() - start) * 1e3



def main():
    parser = argparse.ArgumentParser(description="Temps de bout en bout de la recherche de survol")
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 30, 300], help="nombres de dates d'arrivée à tester")
    parser.add_argument("--warmup", type=int, default=2, help="essais d'échauffement")
    parser.add_argument("--repeats", type=int, default=5, help="essais chronométrés")
    args = parser.parse_args()

    log = sys.stderr
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    print(f"GPU : {props['name'].decode()}, CuPy {cp.__version__}", file=log)

    # A, C et l'état de référence de C sont communs à tous les essais
    r_a, r_c = fs.compute_points_a_and_c()
    state_c_ref = cp.ascontiguousarray(cp.concatenate((r_c, fs.circular_velocity_xy(r_c))))

    print("n_dates,solved,admissible,evaluations,best_t_c,best_dv, median_ms,min_ms,max_ms,median_ms_per_date")
    for n in args.sizes:
        t_c_values = arrival_dates(n)

        # 1. Validation, hors chronométrage
        (results, admissible, best), calls = count_evaluations(t_c_values, r_a, state_c_ref)
        assert best is not None, f"n = {n} : aucun trajet admissible"
        if n == 3:
            assert abs(best["dv_total"] - REFERENCE_DV) < 1e-6, best["dv_total"]
            assert best["t_c"] == 1010.0, best["t_c"]
            print(f"n = 3 : Δv = {best['dv_total']:.6f} km/s, contrôle TD16 OK", file=log)

        # 2. Échauffement
        for _ in range(args.warmup):
            full_search(t_c_values, r_a, state_c_ref)

        # 3. Mesures
        times = [timed_run(t_c_values, r_a, state_c_ref) for _ in range(args.repeats)]
        median = statistics.median(times)
        print(f"n = {n:4d} : médiane {median:9.2f} ms sur {args.repeats} essais, {calls} évaluations de f", file=log)
        print(f"{n},{len(results)},{len(admissible)},{calls},{best['t_c']:.6f}, {best['dv_total']:.6f},{median:.3f},{min(times):.3f},{max(times):.3f},"
              f"{median / n:.3f}")


if __name__ == "__main__":
    main()



