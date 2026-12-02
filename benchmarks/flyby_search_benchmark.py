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
REFERENCE_DV = 6.008701       # meilleur Δv total pour 3 dates (km/s)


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

    # Vérifier les dates de survol avant le chronométrage.
    dates = [990.0, 1000.0, 1010.0]
    reference = [fs.evaluate_arrival(t_c, r_a, state_c_ref) for t_c in dates]
    assert all(row is not None and row["feasible"] for row in reference)

    t_c_gpu = cp.asarray(dates, dtype=cp.float64)
    states_c = fs.states_of_c_at(t_c_gpu, state_c_ref)
    r_c_columns = states_c[:3]
    roots_gpu = fs.bisect_flyby_dates(r_a, r_c_columns, t_c_gpu)
    roots_brent = np.array([row["t_b"] for row in reference])
    roots_batch = roots_gpu.get()
    np.testing.assert_allclose(roots_batch, roots_brent, rtol=0.0, atol=1e-6)
    print("Écart maximal sur t_B (s) :", np.max(np.abs(roots_batch - roots_brent)), file=log)

    # Vérifier le survol et le coût avant le chronométrage.
    state_b = fs.compute_states_of_b(roots_gpu)
    v_dep_a, v_in, v_out, v_arr_c = fs.solve_both_arcs(
        r_a, r_c_columns, state_b[:3], roots_gpu, t_c_gpu
    )
    v_a = fs.circular_velocity_xy(r_a)[:, None]
    dv_total = (
        cp.linalg.norm(v_dep_a - v_a, axis=0)
        + cp.linalg.norm(states_c[3:] - v_arr_c, axis=0)
    ).get()
    v_b_host, v_in_host, v_out_host = cp.stack((state_b[3:], v_in, v_out)).get()

    for i, row in enumerate(reference):
        feasible, r_p = fs.check_flyby(
            v_b_host[:, i], v_in_host[:, i], v_out_host[:, i],
            mu_b=fs.MU_B, r_min=fs.R_MIN, speed_atol=1e-8,
        )
        assert feasible == row["feasible"], f"Verdict différent à t_C = {dates[i]:g} s"
        assert r_p is not None and row["r_p"] is not None, f"Périastre absent à t_C = {dates[i]:g} s"
        assert abs(r_p - row["r_p"]) < 1e-3, f"Écart de périastre à t_C = {dates[i]:g} s"
        assert abs(dv_total[i] - row["dv_total"]) < 1e-8, f"Écart de Δv à t_C = {dates[i]:g} s"

    best_index = int(np.argmin(dv_total))
    assert dates[best_index] == 1010.0
    assert round(float(dv_total[best_index]), 6) == REFERENCE_DV
    print(f"t_C = {dates[best_index]:g} s, Δv = {dv_total[best_index]:.6f} km/s", file=log)

    print("n_dates,solved,admissible,evaluations,best_t_c,best_dv, median_ms,min_ms,max_ms,median_ms_per_date")
    for n in args.sizes:
        t_c_values = arrival_dates(n)

        # 1. Validation, hors chronométrage
        (results, admissible, best), calls = count_evaluations(t_c_values, r_a, state_c_ref)
        assert best is not None, f"n = {n} : aucun trajet admissible"
        if n == 3:
            assert abs(best["dv_total"] - REFERENCE_DV) < 1e-6, best["dv_total"]
            assert best["t_c"] == 1010.0, best["t_c"]
            print(f"n = 3 : Δv = {best['dv_total']:.6f} km/s, contrôle OK", file=log)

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



