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
import flyby_search as fs  # noqa: E402

T_C_WINDOW = (990.0, 1010.0)
REFERENCE_DV = 6.008701


def arrival_dates(n):
    """Renvoie n dates d'arrivée régulièrement espacées dans T_C_WINDOW."""
    return np.linspace(*T_C_WINDOW, n).tolist()


def select_best(results):
    admissible = [row for row in results if row["feasible"]]
    best = min(admissible, key=lambda row: row["dv_total"]) if admissible else None
    return results, admissible, best


def full_search(t_c_values, r_a, state_c_ref):
    """Recherche complète avec un Brent par date d'arrivée."""
    with contextlib.redirect_stdout(io.StringIO()):
        results = [fs.evaluate_arrival(t_c, r_a, state_c_ref) for t_c in t_c_values]
    return select_best([row for row in results if row is not None])


def full_search_batch(t_c_values, r_a, state_c_ref):
    """Recherche complète avec la dichotomie et le Lambert final par lots."""
    t_c_gpu = cp.asarray(t_c_values, dtype=cp.float64)
    states_c = fs.states_of_c_at(t_c_gpu, state_c_ref)
    roots = fs.bisect_flyby_dates(r_a, states_c[:3], t_c_gpu)

    solved = cp.flatnonzero(cp.isfinite(roots))
    if solved.size == 0:
        return [], [], None

    t_b_gpu = roots[solved]
    t_c_gpu = t_c_gpu[solved]
    states_c = states_c[:, solved]
    state_b = fs.compute_states_of_b(t_b_gpu)
    v_dep_a, v_in, v_out, v_arr_c = fs.solve_both_arcs(
        r_a, states_c[:3], state_b[:3], t_b_gpu, t_c_gpu
    )
    v_a = fs.circular_velocity_xy(r_a)[:, None]
    dv_a_gpu = cp.linalg.norm(v_dep_a - v_a, axis=0)
    dv_c_gpu = cp.linalg.norm(states_c[3:] - v_arr_c, axis=0)
    dates_b, dates_c, dv_a, dv_c = cp.stack((t_b_gpu, t_c_gpu, dv_a_gpu, dv_c_gpu)).get()
    v_b_host, v_in_host, v_out_host = cp.stack((state_b[3:], v_in, v_out)).get()

    results = []
    for i, t_c in enumerate(dates_c):
        v_b, v_in_i, v_out_i = v_b_host[:, i], v_in_host[:, i], v_out_host[:, i]
        feasible, r_p = fs.check_flyby(
            v_b, v_in_i, v_out_i, mu_b=fs.MU_B, r_min=fs.R_MIN, speed_atol=1e-8,
        )
        results.append({
            "t_c": float(t_c), "t_b": float(dates_b[i]), "r_p": r_p, "feasible": feasible,
            "dv_a": float(dv_a[i]), "dv_c": float(dv_c[i]), "dv_total": float(dv_a[i] + dv_c[i]),
            "v_in": v_in_i, "v_out": v_out_i, "v_b": v_b,
        })
    return select_best(results)


def check_equivalence(reference, batch):
    assert [row["t_c"] for row in reference] == [row["t_c"] for row in batch]
    roots_brent = np.array([row["t_b"] for row in reference])
    roots_batch = np.array([row["t_b"] for row in batch])
    np.testing.assert_allclose(roots_batch, roots_brent, rtol=0.0, atol=1e-6)

    for brent_row, batch_row in zip(reference, batch):
        date = brent_row["t_c"]
        assert batch_row["feasible"] == brent_row["feasible"], f"Verdict différent à t_C = {date:g} s"
        r_p_brent, r_p_batch = brent_row["r_p"], batch_row["r_p"]
        assert (r_p_brent is None) == (r_p_batch is None), f"Périastre différent à t_C = {date:g} s"
        if r_p_brent is not None:
            assert abs(r_p_batch - r_p_brent) < 1e-3, f"Écart de périastre à t_C = {date:g} s"
        assert abs(batch_row["dv_total"] - brent_row["dv_total"]) < 1e-8, f"Écart de Δv à t_C = {date:g} s"

    return np.max(np.abs(roots_batch - roots_brent), initial=0.0)


def timed_run(search, t_c_values, r_a, state_c_ref):
    """Chronomètre une recherche complète avec synchronisation GPU avant et après."""
    device = cp.cuda.Device()
    device.synchronize()
    start = time.perf_counter()
    search(t_c_values, r_a, state_c_ref)
    device.synchronize()
    return (time.perf_counter() - start) * 1e3


def main():
    parser = argparse.ArgumentParser(description="Temps de bout en bout de la recherche de survol")
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 30, 300],
                        help="nombres de dates d'arrivée à tester")
    parser.add_argument("--warmup", type=int, default=2, help="essais d'échauffement par méthode")
    parser.add_argument("--repeats", type=int, default=5, help="essais chronométrés par méthode")
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("--sizes et --repeats doivent être positifs, --warmup doit être positif ou nul")

    log = sys.stderr
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    print(f"GPU : {props['name'].decode()}, CuPy {cp.__version__}", file=log)

    r_a, r_c = fs.compute_points_a_and_c()
    state_c_ref = cp.ascontiguousarray(cp.concatenate((r_c, fs.circular_velocity_xy(r_c))))
    searches = (full_search, full_search_batch)

    print("n_dates,brent_ms,batch_ms,speedup")
    for n in args.sizes:
        inputs = (arrival_dates(n), r_a, state_c_ref)

        # Validation des dates, verdicts, périastres et coûts hors chronométrage.
        reference, _, best_brent = full_search(*inputs)
        results, _, best_batch = full_search_batch(*inputs)
        max_root_error = check_equivalence(reference, results)
        assert best_brent is not None and best_batch is not None, f"n = {n} : aucun trajet admissible"
        assert best_batch["t_c"] == best_brent["t_c"], f"n = {n} : meilleure arrivée différente"
        if n == 3:
            assert len(reference) == 3 and all(row["feasible"] for row in reference)
            assert all(row["r_p"] is not None for row in reference)
            assert best_batch["t_c"] == 1010.0
            assert round(best_batch["dv_total"], 6) == REFERENCE_DV

        print(f"n = {n} : écart maximal sur t_B = {max_root_error:.3e} s, "
              f"meilleur t_C = {best_batch['t_c']:g} s, Δv = {best_batch['dv_total']:.6f} km/s", file=log)

        for _ in range(args.warmup):
            for search in searches:
                search(*inputs)

        samples = [[timed_run(search, *inputs) for search in searches] for _ in range(args.repeats)]
        brent_samples, batch_samples = zip(*samples)
        brent_ms = statistics.median(brent_samples)
        batch_ms = statistics.median(batch_samples)
        print(f"{n},{brent_ms:.3f},{batch_ms:.3f},{brent_ms / batch_ms:.3f}", flush=True)


if __name__ == "__main__":
    main()
