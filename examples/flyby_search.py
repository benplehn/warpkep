"""
Une sonde tourne autour d'un corps central et frôle un corps B à t = 0. Sa trajectoire se compose de deux arcs képlériens, c'est-à-dire de
deux morceaux d'orbite autour du corps central

    A ──(arc d'approche)──► B ──(arc de départ)──► C
   t_a                     t_b                    t_c

  - arc d'approche : le véhicule part du point A à t_a et arrive en B 
  - arc de départ  : le véhicule repart de B et arrive au point C à t_c

Au moment du survol, le véhicule est à la position de B, mais l'assistance gravitationnelle change brusquement sa vitesse. 
On a donc 2 vitesses en B à t = 0: une juste avant le survol et une juste après.


1. On calcule les points A et C à partir de l'état du véhicule au survol:
     - pour A, il fait remonter le temps au VÉHICULE sur son arc d'approche, de t = 0 jusqu'à t_a
     - pour C, il fait avancer le VÉHICULE sur son arc de départ, de t = 0 jusqu'à t_c.
   A et C restent ensuite fixes.
2. On essaie plusieurs dates de survol t_b autour de 0. Pour chacune, on calcule la position du CORPS B à cette date (B se déplace sur son orbite).
3. Pour chaque t_b, on résout deux problèmes de Lambert. Un problème de Lambert pose la question : « quelle orbite relie deux positions données en une durée donnée ? »
     - A → B(t_b) en (t_b − t_a)  →  vitesse d'arrivée du véhicule en B 
     - B(t_b) → C en (t_c − t_b)  →  vitesse de départ du véhicule de B
4. Contrôle : pour t_b = 0, on doit retrouver les deux vitesses de l'énoncé
5. Brent cherche seul la date t_b où le flyby est gratuit (|v∞,in| = |v∞,out|) puis check_flyby vérifie le périastre et on chiffre le coût Δv en A et en C.
6. On compare trois dates d'arrivée en C (C devient un corps en orbite circulaire) et on garde le trajet admissible le moins cher.
7. Sur un mini-cas à deux arcs entrants, on montre qu'un beam search de largeur 1 trié sur le coût déjà dépensé, perd l'unique solution que l'exhaustif trouve.
8. On applique la même comparaison aux arcs Lambert de l'étape 6 : chaque trajet est coupé en un arc A → B et un arc B → C datés, puis l'exhaustif et le beam (K = 1, 2, 3) cherchent le meilleur raccord en B sur ce même ensemble d'arcs.
"""

import cupy as cp
import numpy as np
from scipy.optimize import brentq
import warpkep
from flyby import check_flyby

MU_CENTRAL = 1e7  # paramètre gravitationnel du corps central (km³/s²)
T_A = -1000.0     # date à laquelle le véhicule est en A (s)
T_C = 1000.0      # date à laquelle le véhicule est en C (s)

# Corps B
MU_B = 9.0e4      # paramètre gravitationnel de B (km³/s²)
R_MIN = 4000.0    # rayon de périastre minimal autorisé (km)

# Position du survol à t = 0 (c'est aussi la position de B à t = 0).
R_FLYBY = [100_000.0, 0.0, 0.0]        # km
# Vitesse du véhicule juste avant le survol (fin de l'arc d'approche).
V_BEFORE_FLYBY = [3.0, 10.0, 0.0]      # km/s
# Vitesse du véhicule juste après le survol (début de l'arc de départ).
V_AFTER_FLYBY = [0.0, 13.0, 0.0]       # km/s

# État du corps B à t = 0 : même position que le véhicule, vitesse propre de B.
STATE_B_T0 = R_FLYBY + [0.0, 10.0, 0.0]

# Dates de survol testées (s). t_b = 0 correspond au cas de l'énoncé.
T_B_CANDIDATES = [-200.0, -100.0, 0.0, 100.0, 200.0]
T_C_CANDIDATES = [990.0, 1000.0, 1010.0]   # dates d'arrivée testées (s)
T_B_BRACKET = (-100.0, 100.0)              # intervalle de recherche de Brent (s)

DATE_ATOL = 1e-9   # tolérance pour dire que deux arcs passent en B « à la même date » (s)

def as_columns(*vectors):
    """Range des vecteurs en colonnes dans un tableau GPU contigu."""
    return cp.ascontiguousarray(cp.array(vectors, dtype=cp.float64).T)


def tile_column(vector, n):
    """Répète un vecteur colonne n fois : (k,) → (k, n)."""
    return cp.ascontiguousarray(cp.repeat(vector[:, None], n, axis=1))


def propagate(states, dates):
    """Propage chaque état (colonne) de t = 0 jusqu'à sa date et vérifie le succès."""
    dates = cp.asarray(dates, dtype=cp.float64)
    propagated, statuses, _ = warpkep.propagate_kepler(states, dates, mu=MU_CENTRAL)
    assert cp.all(statuses == 0).item(), f"échec de propagation : {statuses}"
    return propagated


def fmt(v):
    """Affiche un vecteur 3D de façon lisible."""
    return "[" + " ".join(f"{x:9.4f}" for x in v) + "]"


def compute_points_a_and_c():
    """Retrouver A et C à partir de l'état du véhicule au survol."""
    # Deux états du véhicule au même endroit (le survol) à t = 0 :
    #   colonne 0 : sur l'arc d'approche (vitesse avant le survol) 
    #   colonne 1 : sur l'arc de départ  (vitesse après le survol).
    vehicle_at_flyby = as_columns(
        R_FLYBY + V_BEFORE_FLYBY,
        R_FLYBY + V_AFTER_FLYBY,
    )

    # Colonne 0 : on remonte le temps jusqu'à T_A, ce qui donne le point A
    # Colonne 1 : on avance jusqu'à T_C, ce qui donne le point C
    vehicle = propagate(vehicle_at_flyby, [T_A, T_C])

    r_a = vehicle[:3, 0]
    r_c = vehicle[:3, 1]
    return r_a, r_c


def _propagate_b(t_b):
    t_b = cp.asarray(t_b, dtype=cp.float64)
    state_b_ref = cp.asarray(STATE_B_T0, dtype=cp.float64)
    return warpkep.propagate_kepler(
        tile_column(state_b_ref, t_b.size), t_b, mu=MU_CENTRAL
    )


def compute_states_of_b(t_b):
    """Calcule l'état du corps B à chaque date de survol."""
    states, statuses, _ = _propagate_b(t_b)
    assert cp.all(statuses == 0).item(), f"échec de propagation : {statuses}"
    return states


def _solve_flyby_batch(r_a, r_c_columns, r_b, tof_in, tof_out):
    # Les n arcs A → B précèdent les n arcs B → C dans le même lot.
    departures = cp.ascontiguousarray(
        cp.concatenate((tile_column(r_a, r_b.shape[1]), r_b), axis=1)
    )
    arrivals = cp.ascontiguousarray(cp.concatenate((r_b, r_c_columns), axis=1))
    durations = cp.concatenate((tof_in, tof_out))
    return warpkep.solve_lambert(
        departures, arrivals, durations, mu=MU_CENTRAL, revolutions=0, long_arc=False
    )


def solve_both_arcs(r_a, r_c, r_b, t_b, t_c=T_C):
    """Résoudre A → B et B → C par Lambert pour chaque date t_b.

    t_c : date d'arrivée en C (s), T_C par défaut.
    r_c : position commune (3,) ou positions de C par date, de forme (3, N).
    """
    n = t_b.size
    r_c_columns = tile_column(r_c, n) if r_c.ndim == 1 else r_c
    if r_c_columns.shape != (3, n):
        raise ValueError("Il faut une position de C par colonne.")

    # Durées de vol de chaque arc, elles doivent être strictement positives
    tof_in = t_b - T_A    # durée de A → B
    tof_out = t_c - t_b   # durée de B → C
    assert cp.all((tof_in > 0.0) & (tof_out > 0.0)).item()

    v_depart, v_arrive, _, branch_statuses, _, lambert_statuses, _, solution_count, complete = (
        _solve_flyby_batch(r_a, r_c_columns, r_b, tof_in, tof_out)
    )
    assert cp.all(lambert_statuses == 0).item(), lambert_statuses
    assert cp.all(solution_count == 1).item(), solution_count
    assert cp.all(complete == 1).item(), complete
    assert cp.all(branch_statuses[0] == 0).item(), branch_statuses[0]

    # Le premier indice choisit la solution (ici la seule, l'indice 0)
    v_dep_a = v_depart[0, :, :n]  # départ de A
    v_in = v_arrive[0, :, :n]     # arrivée en B
    v_out = v_depart[0, :, n:]    # départ de B
    v_arr_c = v_arrive[0, :, n:]  # arrivée en C
    return v_dep_a, v_in, v_out, v_arr_c


def flyby_velocities_at(t, r_a, r_c, t_c=T_C):
    """Pour une date de survol t : vitesses en A, en B (entrée et sortie), en C, et vitesse de B."""
    dates = cp.asarray([t], dtype=cp.float64)
    state_b = compute_states_of_b(dates)
    v_dep_a, v_in, v_out, v_arr_c = solve_both_arcs(
        r_a, r_c, state_b[:3], dates, t_c
    )
    return v_dep_a[:, 0], v_in[:, 0], v_out[:, 0], v_arr_c[:, 0], state_b[3:, 0]


def flyby_residual_at(t, r_a, r_c, t_c=T_C):
    """f(t) = |v∞,out| − |v∞,in| à la date t ; c'est la fonction dont Brent cherche le zéro."""
    _, v_in, v_out, _, v_b = flyby_velocities_at(t, r_a, r_c, t_c)
    speed_in = cp.linalg.norm(v_in - v_b)
    speed_out = cp.linalg.norm(v_out - v_b)
    return (speed_out - speed_in).item()


def flyby_residual_batch(t_b, r_a, r_c_columns, t_c):
    """Renvoie les N résidus sur le GPU pour les dates CuPy t_b et t_c de forme (N,).

    r_c_columns contient les positions de C aux dates t_c, de forme (3, N).
    Un échec de propagation ou de Lambert donne NaN pour la date concernée.
    """
    t_b = cp.asarray(t_b, dtype=cp.float64)
    t_c = cp.asarray(t_c, dtype=cp.float64)
    if t_b.ndim != 1 or t_c.shape != t_b.shape or r_c_columns.shape != (3, t_b.size):
        raise ValueError("Il faut une date t_b, une date t_c et une position de C par colonne.")

    n = t_b.size
    state_b, b_statuses, _ = _propagate_b(t_b)
    (
        v_depart, v_arrive, _, branch_statuses, _, statuses, _, solution_count, complete
    ) = _solve_flyby_batch(r_a, r_c_columns, state_b[:3], t_b - T_A, t_c - t_b)

    v_b = state_b[3:]
    speed_in = cp.linalg.norm(v_arrive[0, :, :n] - v_b, axis=0)
    speed_out = cp.linalg.norm(v_depart[0, :, n:] - v_b, axis=0)
    arc_ok = (statuses == 0) & (branch_statuses[0] == 0) & (solution_count == 1) & (complete == 1)
    return cp.where((b_statuses == 0) & arc_ok[:n] & arc_ok[n:], speed_out - speed_in, cp.nan)


def bisect_flyby_dates(r_a, r_c_columns, t_c):
    """Cherche en 36 tours une date t_b par arrivée et renvoie le tableau sur le GPU.

    Une racine exacte reste figée. Un intervalle sans racine encadrée ou dont
    un résidu nécessaire est non fini donne NaN.
    """
    t_c = cp.asarray(t_c, dtype=cp.float64)
    lo = cp.full(t_c.shape, T_B_BRACKET[0], dtype=cp.float64)
    hi = cp.full_like(lo, T_B_BRACKET[1])
    f_lo = flyby_residual_batch(lo, r_a, r_c_columns, t_c)
    f_hi = flyby_residual_batch(hi, r_a, r_c_columns, t_c)

    root_lo = f_lo == 0.0
    root_hi = f_hi == 0.0
    bracketed = cp.isfinite(f_lo) & cp.isfinite(f_hi) & (cp.signbit(f_lo) != cp.signbit(f_hi))
    valid = root_lo | root_hi | bracketed
    lo = cp.where(root_hi & ~root_lo, hi, lo)
    hi = cp.where(root_lo, lo, hi)

    for _ in range(36):
        mid = (lo + hi) / 2
        f_mid = flyby_residual_batch(mid, r_a, r_c_columns, t_c)
        active = valid & (lo != hi)
        finite = cp.isfinite(f_mid)
        valid &= ~active | finite
        active &= finite

        exact = f_mid == 0.0
        same_sign = cp.signbit(f_mid) == cp.signbit(f_lo)
        move_lo = active & (exact | same_sign)
        move_hi = active & (exact | ~same_sign)
        lo = cp.where(move_lo, mid, lo)
        f_lo = cp.where(move_lo, f_mid, f_lo)
        hi = cp.where(move_hi, mid, hi)

    return cp.where(valid, (lo + hi) / 2, cp.nan)


def circular_velocity_xy(position):
    """Vitesse circulaire prograde au point donné dans le plan xy."""
    x, y, _ = position
    radius = cp.linalg.norm(position)
    tangent = cp.stack((-y, x, cp.zeros_like(x))) / radius
    return cp.sqrt(MU_CENTRAL / radius) * tangent


def states_of_c_at(t_c, state_c_ref):
    """Propage l'état de référence de C à T_C vers les N dates CuPy t_c."""
    return propagate(tile_column(state_c_ref, t_c.size), t_c - T_C)


def state_of_c_at(t_c, state_c_ref):
    """Position et vitesse du corps C à la date t_c.

    state_c_ref est l'état de C à T_C ; on le propage de (t_c − T_C).
    """
    state = propagate(tile_column(state_c_ref, 1), [t_c - T_C])
    return state[:3, 0], state[3:, 0]


def evaluate_arrival(t_c, r_a, state_c_ref):
    """Un trajet complet A → B → C pour une date d'arrivée t_c.

    Retourne un dict, ou None si Brent n'a pas de racine dans T_B_BRACKET.
    """
    r_c_tc, v_c_tc = state_of_c_at(t_c, state_c_ref)

    # Brent n'a le droit de démarrer que si f change de signe entre les bornes.
    lo, hi = T_B_BRACKET
    f_lo = flyby_residual_at(lo, r_a, r_c_tc, t_c)
    f_hi = flyby_residual_at(hi, r_a, r_c_tc, t_c)
    if f_lo * f_hi > 0.0:
        print(f"t_c = {t_c:.0f} s : f({lo:+.0f}) = {f_lo:+.3e}, f({hi:+.0f}) = {f_hi:+.3e}" " → même signe, pas de racine encadrée")
        return None

    t_root, info = brentq(flyby_residual_at, lo, hi, args=(r_a, r_c_tc, t_c), full_output=True)
    assert info.converged

    # Vitesses à la date de survol trouvée
    v_dep_a, v_in, v_out, v_arr_c, v_b = flyby_velocities_at(t_root, r_a, r_c_tc, t_c)

    # Périastre : le survol est-il admissible ?
    feasible, r_p = check_flyby(v_b.get(), v_in.get(), v_out.get(), mu_b=MU_B, r_min=R_MIN, speed_atol=1e-8)

    # Coût : départ depuis l'orbite circulaire en A, arrivée sur le mouvement de C
    dv_a = cp.linalg.norm(v_dep_a - circular_velocity_xy(r_a)).item()
    dv_c = cp.linalg.norm(v_c_tc - v_arr_c).item()

    # On retourne un dict avec toutes les informations du trajet
    return {"t_c": t_c, "t_b": t_root, "r_p": r_p, "feasible": feasible, "dv_a": dv_a, "dv_c": dv_c, "dv_total": dv_a + dv_c, "v_in": v_in.get(), "v_out": v_out.get(), "v_b": v_b.get()}

def compare_arrivals(r_a, r_c):
    """Compare les trajets pour plusieurs dates d'arrivée en C.
    
    Retourne la liste des trajets (un dict par t_c)
    """
    # État de référence de C à T_C : position r_c, vitesse circulaire.
    state_c_ref = cp.ascontiguousarray(cp.concatenate((r_c, circular_velocity_xy(r_c))))

    results = [evaluate_arrival(t_c, r_a, state_c_ref) for t_c in T_C_CANDIDATES]
    results = [r for r in results if r is not None]

    print(f"\n{'t_c (s)':>8} | {'t_b (s)':>12} | {'r_p (km)':>10} | " f"{'Δv total (km/s)':>16} | admissible")
    for r in results:
        rp_text = "—" if r["r_p"] is None else f"{r['r_p']:.2f}"
        verdict = "oui" if r["feasible"] else "non"
        print(f"{r['t_c']:8.0f} | {r['t_b']:+12.6f} | {rp_text:>10} | " f"{r['dv_total']:16.6f} | {verdict}")
    
    # Contrôle : la ligne t_c = 1000 s doit retrouver le trajet de référence.
    ref = next(r for r in results if r["t_c"] == T_C)
    assert abs(ref["dv_total"] - 6.038943) < 1e-6, ref["dv_total"]

    # Le meilleur trajet, parmi les seuls survols admissibles
    admissible = [r for r in results if r["feasible"]]
    assert admissible, "aucun trajet admissible"
    best = min(admissible, key=lambda r: r["dv_total"])
    print(f"\nMeilleur trajet : t_c = {best['t_c']:.0f} s, t_b = {best['t_b']:+.6f} s, " f"Δv total = {best['dv_total']:.6f} km/s")
    return results


def toy_flyby_case():
    """Deux arcs entrants au même B, à la même date, un arc sortant."""
    v_b = np.array([0.0, 10.0, 0.0])     # vitesse du corps B (km/s)
    v_out = np.array([0.0, 13.0, 0.0])   # vitesse de sortie, arc sortant unique (km/s)
    arrival_cost = 0.5                   # coût d'arrivée fictif (km/s)
    incoming_arcs = [
        {"name": "arc 1", "v_in": np.array([4.0, 10.0, 0.0]), "cost": 1.0},
        {"name": "arc 2", "v_in": np.array([3.0, 10.0, 0.0]), "cost": 2.0},
    ]
    return v_b, v_out, arrival_cost, incoming_arcs


def exhaustive_reference():
    """Recherche exhaustive sur un mini-graphe de raccords en B.

    Deux arcs entrants arrivent au même B à la même date, un seul arc sortant.
    On teste TOUS les raccords (entrant → sortant) avec check_flyby puis on garde le moins cher parmi ceux qui sont acceptés.
    """

    v_b, v_out, arrival_cost, incoming_arcs = toy_flyby_case()
    best = None
    for arc in incoming_arcs:
        # Normes des vitesses relatives à B, pour comprendre le verdict
        speed_in = np.linalg.norm(arc["v_in"] - v_b)
        speed_out = np.linalg.norm(v_out - v_b)

        feasible, r_p = check_flyby(v_b, arc["v_in"], v_out,
                                    mu_b=MU_B, r_min=R_MIN, speed_atol=1e-8)
        print(f"{arc['name']} : |v∞,in| = {speed_in:.3f}, |v∞,out| = {speed_out:.3f}, " f"r_p = {r_p}, {'accepté' if feasible else 'rejeté'}")
        if not feasible:
            continue

        total = arc["cost"] + arrival_cost
        if best is None or total < best["total"]:
            best = {"name": arc["name"], "total": total, "r_p": r_p}

    # Contrôles attendus par l'énoncé
    assert best is not None, "aucun raccord accepté"
    assert best["name"] == "arc 2", best
    assert abs(best["total"] - 2.5) < 1e-12, best
    print(f"Exhaustif : meilleur trajet = {best['name']}, coût total = {best['total']:.1f} km/s")
    return best


def beam_search(k):
    """Beam search de largeur k sur le mini-cas.

    1. On trie les arcs entrants par coût déjà dépensé et on garde les k premiers
       La coupe a lieu AVANT de tester le raccord en B
    2. On teste le raccord des seuls arcs conservés avec check_flyby et on ajoute le coût d'arrivée aux trajets admissibles et on garde le moins cher

    Retourne le meilleur trajet (dict), ou None si le beam ne trouve rien.
    """
    v_b, v_out, arrival_cost, incoming_arcs = toy_flyby_case()

    # Étape 1 : élagage sur le coût déjà dépensé, sans regarder la suite
    beam = sorted(incoming_arcs, key=lambda arc: arc["cost"])[:k]
    print(f"K = {k} : beam conservé = {[arc['name'] for arc in beam]}")

    # Étape 2 : raccord en B pour les arcs conservés seulement
    best = None
    for arc in beam:
        feasible, r_p = check_flyby(v_b, arc["v_in"], v_out,
                                    mu_b=MU_B, r_min=R_MIN, speed_atol=1e-8)
        print(f"  {arc['name']} : {'accepté' if feasible else 'rejeté'}, r_p = {r_p}")
        if not feasible:
            continue

        total = arc["cost"] + arrival_cost
        if best is None or total < best["total"]:
            best = {"name": arc["name"], "total": total, "r_p": r_p}

    if best is None:
        print(f"  K = {k} : aucun trajet trouvé")
    else:
        print(f"  K = {k} : {best['name']}, coût total = {best['total']:.1f} km/s")
    return best

def check_grid(r_a, r_c):
    """Tableau des 5 dates de survol et contrôle à t_b = 0.

    Pour chaque t_b de T_B_CANDIDATES, on résout A → B(t_b) et B(t_b) → C,
    puis on affiche le résidu f(t_b) = |v∞,out| − |v∞,in|.
    À t_b = 0, on doit retrouver les vitesses de l'énoncé et f = 0.
    """
    t_b = cp.asarray(T_B_CANDIDATES, dtype=cp.float64)

    # État de B à chaque date, puis les deux arcs de Lambert
    states_b = compute_states_of_b(t_b)
    r_b = states_b[:3, :]
    v_b = states_b[3:, :]
    _, v_in, v_out, _ = solve_both_arcs(r_a, r_c, r_b, t_b)

    # Normes des vitesses relatives à B, une par date (axis=0 : on écrase vx, vy, vz)
    speed_in = cp.linalg.norm(v_in - v_b, axis=0)
    speed_out = cp.linalg.norm(v_out - v_b, axis=0)
    residual = speed_out - speed_in

    # Contrôle sur la date de l'énoncé (t_b = 0)
    i0 = T_B_CANDIDATES.index(0.0)
    cp.testing.assert_array_equal(r_b[:, i0], cp.asarray(R_FLYBY))
    cp.testing.assert_allclose(v_in[:, i0], cp.asarray(V_BEFORE_FLYBY), atol=1e-8, rtol=0)
    cp.testing.assert_allclose(v_out[:, i0], cp.asarray(V_AFTER_FLYBY), atol=1e-8, rtol=0)
    assert abs(residual[i0].item()) < 1e-8

    print(f"A = {fmt(r_a.get())} km")
    print(f"C = {fmt(r_c.get())} km\n")
    print(f"{'t_b (s)':>8} | {'v_in (km/s)':^31} | {'v_out (km/s)':^31} | {'f(t_b) (km/s)':>15}")
    for t, vi, vo, f in zip(t_b.get(), v_in.T.get(), v_out.T.get(), residual.get()):
        print(f"{t:8.0f} | {fmt(vi)} | {fmt(vo)} | {f:+15.8e}")
    print("\nContrôle t_b = 0 : on retrouve bien les vitesses de l'énoncé.\n")


def check_brent(r_a, r_c):
    """Brent retrouve la date de survol, puis on vérifie et chiffre le trajet.

    1. Brent cherche le t_B où f(t_B) = 0 dans T_B_BRACKET, sans connaître la date témoin.
    2. check_flyby vérifie que le survol est admissible (r_p ≥ R_MIN).
    3. On calcule le coût : Δv au départ de A et à l'arrivée en C.
    """
    # Brent : il ne reçoit que les deux bornes
    lo, hi = T_B_BRACKET
    t_root, info = brentq(flyby_residual_at, lo, hi, args=(r_a, r_c), full_output=True)
    f_root = flyby_residual_at(t_root, r_a, r_c)
    print(f"Brent : t_B = {t_root:+.3e} s, f(t_B) = {f_root:+.3e} km/s, "
          f"{info.iterations} itérations, convergé = {info.converged}")
    assert info.converged
    assert abs(t_root) < 1e-5
    assert abs(f_root) < 1e-8

    # Le survol est-il physiquement possible ?
    v_dep_a, v_in, v_out, v_arr_c, v_b = flyby_velocities_at(t_root, r_a, r_c)
    feasible, r_p = check_flyby(v_b.get(), v_in.get(), v_out.get(),
                                mu_b=MU_B, r_min=R_MIN, speed_atol=1e-8)
    assert feasible, f"Survol refusé à t_B = {t_root:.6g} s, r_p = {r_p}"
    assert abs(r_p - 4142.14) < 0.01
    print(f"Survol accepté, r_p = {r_p:.2f} km")

    # Coût : on part de l'orbite circulaire en A et on arrive sur l'orbite circulaire en C
    dv_a = cp.linalg.norm(v_dep_a - circular_velocity_xy(r_a)).item()
    dv_c = cp.linalg.norm(circular_velocity_xy(r_c) - v_arr_c).item()
    print(f"Δv départ A  = {dv_a:.6f} km/s")
    print(f"Δv arrivée C = {dv_c:.6f} km/s")
    print(f"Δv total     = {dv_a + dv_c:.6f} km/s\n")


def check_beam_vs_exhaustive():
    """Le beam search de largeur 1 rate la solution que l'exhaustif trouve."""
    reference = exhaustive_reference()

    # K = 1 : le beam garde l'arc 1, le moins cher, qui sera rejeté en B
    assert beam_search(1) is None

    # K = 2 : le beam garde tout et retrouve l'exhaustif
    best_k2 = beam_search(2)
    assert best_k2 is not None
    assert best_k2["name"] == reference["name"]
    assert abs(best_k2["total"] - reference["total"]) < 1e-12


def build_arc_sets(results):
    """Coupe chaque trajet de la 16D.2 en deux arcs datés.

    Arc entrant A → B : date en B, vitesse d'arrivée en B, coût Δv_A.
    Arc sortant B → C : date en B, vitesse de départ de B, coût Δv_C.
    """
    incoming, outgoing = [], []
    for r in results:
        label = f"t_c = {r['t_c']:.0f} s"
        incoming.append({"name": f"A→B ({label})", "t_b": r["t_b"],
                         "v_in": r["v_in"], "v_b": r["v_b"], "cost": r["dv_a"]})
        outgoing.append({"name": f"B→C ({label})", "t_b": r["t_b"], "t_c": r["t_c"],
                         "v_out": r["v_out"], "cost": r["dv_c"]})
    return incoming, outgoing


def search_lambert_arcs(incoming, outgoing, k=None):
    """Recherche sur les arcs Lambert : exhaustive si k=None, beam de largeur k sinon.

    1. On classe les arcs entrants par Δv_A (coût déjà dépensé) et on garde les k premiers.
    2. Pour chaque arc conservé, on essaie les sorties qui partent de B à la même date,
       on vérifie le raccord avec check_flyby, puis on ajoute Δv_C.

    Retourne (meilleur trajet ou None, nombre de raccords testés).
    """
    kept = sorted(incoming, key=lambda arc: arc["cost"])
    if k is not None:
        kept = kept[:k]

    best, n_tests = None, 0
    for arc_in in kept:
        for arc_out in outgoing:
            # Un raccord n'a de sens que si les deux arcs passent en B au même instant
            if abs(arc_out["t_b"] - arc_in["t_b"]) > DATE_ATOL:
                continue

            n_tests += 1
            feasible, r_p = check_flyby(arc_in["v_b"], arc_in["v_in"], arc_out["v_out"],
                                        mu_b=MU_B, r_min=R_MIN, speed_atol=1e-8)
            if not feasible:
                continue

            total = arc_in["cost"] + arc_out["cost"]
            if best is None or total < best["total"]:
                best = {"total": total, "t_b": arc_in["t_b"], "t_c": arc_out["t_c"],
                        "r_p": r_p, "arcs": (arc_in["name"], arc_out["name"])}
    return best, n_tests


def check_beam_on_lambert_arcs(results):
    """ Exhaustif contre beam (K = 1, 2, 3) sur les mêmes arcs Lambert."""
    incoming, outgoing = build_arc_sets(results)   # calculés une seule fois

    print(f"\n{'recherche':>10} | {'Δv total (km/s)':>16} | {'t_B (s)':>10} | "
          f"{'t_C (s)':>7} | raccords testés")
    runs = [("exhaustif", None), ("K = 1", 1), ("K = 2", 2), ("K = 3", 3)]
    found = {}
    for label, k in runs:
        best, n_tests = search_lambert_arcs(incoming, outgoing, k)
        found[label] = best
        if best is None:
            print(f"{label:>10} | {'aucun':>16} | {'—':>10} | {'—':>7} | {n_tests}")
        else:
            print(f"{label:>10} | {best['total']:16.6f} | {best['t_b']:+10.6f} | "
                  f"{best['t_c']:7.0f} | {n_tests}")

    # L'exhaustif retrouve le meilleur trajet de la 16D.2
    ref = found["exhaustif"]
    assert ref is not None
    assert abs(ref["total"] - 6.008701) < 1e-6, ref
    assert abs(ref["t_b"] - 5.060227) < 1e-6, ref
    assert ref["t_c"] == 1010.0, ref

    # K = 3 garde les trois arcs entrants, donc il doit faire comme l'exhaustif
    best3 = found["K = 3"]
    assert best3 is not None and abs(best3["total"] - ref["total"]) < 1e-12


def main():
    r_a, r_c = compute_points_a_and_c()
    check_grid(r_a, r_c)                   # Tableau des 5 dates
    check_brent(r_a, r_c)                  # Brent, périastre, Δv
    results = compare_arrivals(r_a, r_c)   # Trois dates d'arrivée (arcs calculés ici, une fois)
    check_beam_vs_exhaustive()             # Beam contre exhaustif, mini-cas
    check_beam_on_lambert_arcs(results)    # Beam contre exhaustif, arcs Lambert


if __name__ == "__main__":
    main()
