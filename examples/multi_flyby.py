import warpkep
import cupy as cp
import math 
from flyby import check_flyby
from flyby_search import (
    R_FLYBY, #position de survol de B (km)
    V_AFTER_FLYBY, #vitesse du vehicule juste après le survol de B (km/s)
    as_columns, # range un état (6,) en colonne (6,1)
    propagate, #propage de t=0 jusquà la date demande
    circular_velocity_xy, #vitesse propre du corps C
    fmt, #affichage
    V_BEFORE_FLYBY, 
    MU_CENTRAL, 
    compute_points_a_and_c,
    compute_states_of_b,
    states_of_c_at,
    STATE_B_T0,
    tile_column,
    MU_B,
    R_MIN

)

T_A = -1000.0   # départ (s)
T_B = 0.0      # premier survol (s)
T_C = 1000.0   # deuxième survol (s)
T_D = 2000.0   # arrivée (s)

V_INF_EXPECTED = 3.050819   # km/s
DEFLECTION_C = math.pi / 3  # déviation imposée au survol de C (rad), soit 60°

MU_C = 90_000.0   # km³/s²
R_MIN_C = 4000.0  # km
FLYBY_ATOL = 1e-8   # tolérance sur |f| pour un survol balistique (km/s)

# 3 regles slicing
# 1) On separe les axes apr des virgules et attention, out[:3] veut donc dire exactement out[:3, :].
# 2) a:b veut dire de a à b avec a inclus et b exclut
# 3) un nombre seul supprime l axe, une tranche le garde. e
                        # Expression	Ce que tu prends sur les colonnes	Forme
                        # out[:3, 0]	l'entier 0 → l'axe disparaît	(3,)
                        # out[:3, 0:1]	la tranche 0:1 → l'axe reste	(3, 1)

def vehicle_state_at_c():
    """État du véhicule à son arrivée en C. Retourne (r_c, v_in_c), formes (3,)."""
    etat_b = as_columns(R_FLYBY + V_AFTER_FLYBY)   # listes concaténées → (6, 1)
    out = propagate(etat_b, [T_C - T_B])           # durée de B à C, une date par colonne
    r_c = out[:3, 0]       # (3,)
    v_in_c = out[3:, 0]    # (3,)
    return r_c, v_in_c


def velocity_of_c(r_c):
    """Vitesse propre du corps C (orbite circulaire prograde dans xy)."""
    return circular_velocity_xy(cp.ravel(r_c)) # ravel applait un vecteur. ex: (6,1) devient (6,)


def v_inf_in_at_c(v_in_c, v_c):
    """Vitesse asymptotique entrante au deuxième survol : v∞,C⁻."""
    return v_in_c - v_c


def rotate_xy(vector, angle_rad):
    """Fait tourner un vecteur d'un angle angle_rad (rad) autour de l'axe z."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)

    rotation = cp.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1]], dtype=cp.float64)
    
    return rotation @ vector

def v_inf_out_at_c(v_inf_in, deflection_rad):
    """Vitesse asymptotique sortante au deuxième survol : v∞,C⁺."""
    return rotate_xy(v_inf_in, deflection_rad)

def v_out_at_c(v_c, v_inf_out):
    """Vitesse du véhicule après le survol de C, dans le repère central."""
    return v_inf_out + v_c

def check_flyby_at_c(v_c, v_in_c, v_out_c):
    """Le survol de C est-il admissible ? Retourne (feasible, r_p)."""
    return check_flyby(v_c.get(), v_in_c.get(), v_out_c.get(), mu_b=MU_C, r_min=R_MIN_C, speed_atol=1e-8)

def periapsis_radius(speed_inf, deflection_rad, mu):
    """r_p théorique pour une déviation donnée."""
    return (mu / speed_inf**2) * ((1 / math.sin(deflection_rad / 2)) - 1)

def vehicle_state_at_d(r_c, v_out_c):
    """Propage le véhicule après le deuxième survol."""
    states = cp.concatenate((r_c, v_out_c)) # (6,) car chacun est (3,)
    states_contiguous_c = as_columns(states) # (6, 1)

    out = propagate(states_contiguous_c, [T_D - T_C]) # (6, 1)

    r_d = out[:3, 0] #(3,)
    v_in_d = out[3:, 0] # (3,)

    return r_d, v_in_d


def solve_three_arcs(r_a, r_b, r_c, r_d):
    """Résout simultanément les trois arcs Lambert sur GPU
    Retourne (v_depart, v_arrive), de forme (3, 3) : la colonne j correspond à l'arc j
    """
    departures = as_columns(r_a, r_b, r_c) # (3,3)
    arrivals = as_columns(r_b, r_c, r_d) # (3,3)
    durations = cp.asarray([T_B - T_A, T_C - T_B, T_D - T_C], dtype=cp.float64) # (3,)
    v_depart, v_arrive, _, branch_statuses, _, statuses, _, solution_count, complete = warpkep.solve_lambert(departures, arrivals, durations, mu=MU_CENTRAL, revolutions=0, long_arc=False)

    # Mêmes vérifications que solve_both_arcs dans flyby_search
    assert cp.all(statuses == 0).item(), statuses
    assert cp.all(solution_count == 1).item(), solution_count
    assert cp.all(complete == 1).item(), complete
    assert cp.all(branch_statuses[0] == 0).item(), branch_statuses[0]

    return v_depart[0], v_arrive[0] # branche 0 → (3, 3) chacun

def ephemeris_b(dates_b):
    """État de B (6, n) aux dates dates_b. Référence : STATE_B_T0 à t = 0."""
    return compute_states_of_b(dates_b)

def ephemeris_c(dates_c, r_c, v_c):
    """État de C (6, n) aux dates dates_c. Référence : (r_c, v_c) à T_C."""
    states_c_reference = cp.concatenate((r_c, v_c))  #( 6,)
    return states_of_c_at(dates_c, states_c_reference) #(6, n)


def solve_arc_grid(r_a, r_d, dates_b, dates_c, states_b, states_c):
    """35 arcs Lambert en un appel. Retourne (v_depart, v_arrive), formes (3, 35)."""

    n_b, n_c = dates_b.size, dates_c.size
    pos_b = states_b[:3] # (3, 5) positions de B
    pos_c = states_c[:3]  # (3, 5) positions de C

    # Lot AB : départ A (répété), arrivée en B, durée t_b − T_A
    dep_ab = tile_column(r_a, n_b) # (3, 5)
    arr_ab = pos_b
    tof_ab = dates_b - T_A

    # Lot BC : chaque B face à chaque C
    dep_bc = cp.repeat(pos_b, n_c, axis=1) # (3, 25)
    arr_bc = cp.tile(pos_c, (1, n_b)) # (3, 5) → (3, 25)
    tof_bc = cp.tile(dates_c, n_b) - cp.repeat(dates_b, n_c) # (25,)

    # Lot CD : départ C, arrivée D (répété), durée T_D − t_c
    dep_cd = pos_c  # (3, 5)
    arr_cd = tile_column(r_d, n_c)  # (3, 5)
    tof_cd = T_D - dates_c

    # Concaténation
    departures = cp.ascontiguousarray(cp.concatenate((dep_ab, dep_bc, dep_cd), axis=1)) # (3, 35)
    arrivals = cp.ascontiguousarray(cp.concatenate((arr_ab, arr_bc, arr_cd), axis=1))  # (3, 35)
    durations = cp.concatenate((tof_ab, tof_bc, tof_cd))

    # Appel au solveur
    v_depart, v_arrive, _, branch_statuses, _, statuses, _, solution_count, complete = warpkep.solve_lambert(departures, arrivals, durations, mu=MU_CENTRAL, revolutions=0, long_arc=False)

    # Mêmes vérifications que solve_both_arcs dans flyby_search
    assert cp.all(statuses == 0).item(), statuses
    assert cp.all(solution_count == 1).item(), solution_count
    assert cp.all(complete == 1).item(), complete
    assert cp.all(branch_statuses[0] == 0).item(), branch_statuses[0]

    return v_depart[0], v_arrive[0]


def gather_flyby_velocities(v_dep_grid, v_arr_grid, states_b, states_c):
    """Vitesses des deux survols pour les n_b × n_c trajectoires, (3, n_b·n_c) chacune.

    Retourne (v_in_b, v_out_b, v_body_b, v_in_c, v_out_c, v_body_c)
    """
    n_b, n_c = states_b.shape[1], states_c.shape[1]
    i = cp.repeat(cp.arange(n_b), n_c)
    j = cp.tile(cp.arange(n_c), n_b)
    idx_ab = i
    idx_bc = n_b + i * n_c + j
    idx_cd = n_b + n_b * n_c + j
    return (v_arr_grid[:, idx_ab], v_dep_grid[:, idx_bc], states_b[3:, i], v_arr_grid[:, idx_bc], v_dep_grid[:, idx_cd], states_c[3:, j])


def flyby_residuals(v_dep_grid, v_arr_grid, states_b, states_c):
    """Résidus f_B et f_C des n_b × n_c trajectoires, formes (n_b, n_c).

    f = |v∞⁺| − |v∞⁻| ; f = 0 signifie un survol balistique (gratuit)
    """
    n_b, n_c = states_b.shape[1], states_c.shape[1]
    v_in_b, v_out_b, v_body_b, v_in_c, v_out_c, v_body_c = gather_flyby_velocities(v_dep_grid, v_arr_grid, states_b, states_c)
    f_b, _, _ = flyby_periapsis(v_in_b, v_out_b, v_body_b, MU_B)
    f_c, _, _ = flyby_periapsis(v_in_c, v_out_c, v_body_c, MU_C)
    return f_b.reshape(n_b, n_c), f_c.reshape(n_b, n_c)


def flyby_periapsis(v_in, v_out, v_body, mu):
    """Version GPU de check_flyby pour N survols
    v_in, v_out, v_body : (3, N). Retourne (f, r_p, delta), formes (N,)
    f = |v∞⁺| − |v∞⁻| ; r_p = rayon de périastre nécessaire pour la déviation.
    Cas dégénérés (vitesse nulle, déviation nulle): r_p vaut inf ou nan, filtré ensuite.
    """
    v_inf_in = v_in - v_body                              # (3, N) repère du corps
    v_inf_out = v_out - v_body                            # (3, N)
    speed_in = cp.linalg.norm(v_inf_in, axis=0)           # (N,)
    speed_out = cp.linalg.norm(v_inf_out, axis=0)         # (N,)
    f = speed_out - speed_in                              # (N,) résidu

    # Angle de déviation, comme dans check_flyby (arctan2 : robuste près de 0° et 180°)
    cross_norm = cp.linalg.norm(cp.cross(v_inf_in, v_inf_out, axis=0), axis=0)  # (N,)
    dot = cp.sum(v_inf_in * v_inf_out, axis=0)            # (N,) produit scalaire colonne par colonne
    delta = cp.arctan2(cross_norm, dot)                   # (N,) dans [0, π]

    # Périastre: e = 1 / sin(δ/2), r_p = μ (e − 1) / v∞²
    eccentricity = 1.0 / cp.sin(delta / 2.0)
    r_p = mu * (eccentricity - 1.0) / speed_in**2
    return f, r_p, delta

def flyby_feasibility_grid(v_dep_grid, v_arr_grid, states_b, states_c):
    """Masque (n_b, n_c) des trajectoires admissibles, et r_p,B, r_p,C (n_b, n_c).

    Admissible : les deux survols sont balistiques (|f| ≤ FLYBY_ATOL), avec une
    déviation non nulle et un périastre fini, au-dessus du minimum de chaque corps.
    """
    n_b, n_c = states_b.shape[1], states_c.shape[1]
    v_in_b, v_out_b, v_body_b, v_in_c, v_out_c, v_body_c = gather_flyby_velocities(v_dep_grid, v_arr_grid, states_b, states_c)

    f_b, r_p_b, delta_b = flyby_periapsis(v_in_b, v_out_b, v_body_b, MU_B)
    f_c, r_p_c, delta_c = flyby_periapsis(v_in_c, v_out_c, v_body_c, MU_C)

    feasible = (
        (cp.abs(f_b) <= FLYBY_ATOL) & (cp.abs(f_c) <= FLYBY_ATOL)
        & (delta_b > 0) & (delta_c > 0)
        & cp.isfinite(r_p_b) & cp.isfinite(r_p_c)
        & (r_p_b >= R_MIN) & (r_p_c >= R_MIN_C)
    )
    return (feasible.reshape(n_b, n_c), r_p_b.reshape(n_b, n_c), r_p_c.reshape(n_b, n_c))
    
def main():
    # Arrivée en C
    r_c, v_in_c = vehicle_state_at_c()
    v_c = velocity_of_c(r_c)
    v_inf = v_inf_in_at_c(v_in_c, v_c)              # repère central → repère de C

    # Déviation et retour au repère central
    v_inf_out = v_inf_out_at_c(v_inf, DEFLECTION_C)  # rotation dans le repère de C
    v_out_c = v_out_at_c(v_c, v_inf_out)             # repère de C → repère central

    # Normes: un seul passage GPU → CPU par grandeur
    speed_in = cp.linalg.norm(v_inf).item()
    speed_out = cp.linalg.norm(v_inf_out).item()
    cos_angle = (cp.dot(v_inf, v_inf_out) / (speed_in * speed_out)).item()
    angle_deg = math.degrees(math.acos(min(1.0, max(-1.0, cos_angle))))

    print(f"r_c      = {fmt(r_c.get())} km")
    print(f"v_in,C   = {fmt(v_in_c.get())} km/s")
    print(f"v_C      = {fmt(v_c.get())} km/s")
    print(f"v∞,C⁻    = {fmt(v_inf.get())} km/s   |v∞⁻| = {speed_in:.6f} km/s")
    print(f"v∞,C⁺    = {fmt(v_inf_out.get())} km/s   |v∞⁺| = {speed_out:.6f} km/s")
    print(f"v_out,C  = {fmt(v_out_c.get())} km/s")
    print(f"déviation = {angle_deg:.6f}°")

    # Contrôles arrivée
    assert r_c.shape == (3,) and v_in_c.shape == (3,)
    assert abs(r_c[2].item()) < 1e-9, "le mouvement doit rester dans le plan xy"
    assert abs(speed_in - V_INF_EXPECTED) < 1e-6, speed_in

    # Contrôles déviation
    assert v_inf_out.shape == (3,) and v_out_c.shape == (3,)
    assert abs(speed_out - speed_in) < 1e-12, speed_out - speed_in
    assert abs(angle_deg - 60.0) < 1e-9, angle_deg
    print("Contrôles OK : norme de v∞ conservée, déviation de 60°.")

    # Faisabilité physique du survol de C
    feasible, r_p = check_flyby_at_c(v_c, v_in_c, v_out_c)
    r_p_theory = periapsis_radius(speed_in, DEFLECTION_C, MU_C)
    print(f"r_p (check_flyby) = {r_p:.3f} km")
    print(f"r_p (formule)     = {r_p_theory:.3f} km")

    assert feasible, f"survol de C refusé, r_p = {r_p}"
    assert abs(r_p - 9670.0) < 1.0, r_p
    assert abs(r_p - r_p_theory) < 1e-6, r_p - r_p_theory
    print(f"Survol de C admissible : r_p = {r_p:.1f} km ≥ {R_MIN_C:.0f} km.")

    # Arc C → D
    r_d, v_in_d = vehicle_state_at_d(r_c, v_out_c)
    print(f"r_d      = {fmt(r_d.get())} km")
    print(f"v_in,D   = {fmt(v_in_d.get())} km/s")

    assert r_d.shape == (3,) and v_in_d.shape == (3,)
    assert abs(r_d[2].item()) < 1e-9, "r_d sort du plan xy"
    assert abs(v_in_d[2].item()) < 1e-12, "v_in,D sort du plan xy"
    print("Contrôle OK : le mouvement reste dans le plan xy.")


    # Reconstruction par Lambert : on ne garde que les positions et les dates
    r_a, _ = compute_points_a_and_c()   # le 2e retour est r_c, qu'on a déjà
    r_b = cp.asarray(R_FLYBY, dtype=cp.float64)

    v_depart, v_arrive = solve_three_arcs(r_a, r_b, r_c, r_d)

    # (nom, vitesse retrouvée par Lambert, vitesse construite avant)
    checks = [
        ("arrivée en B", v_arrive[:, 0], cp.asarray(V_BEFORE_FLYBY, dtype=cp.float64)),
        ("départ de B",  v_depart[:, 1], cp.asarray(V_AFTER_FLYBY, dtype=cp.float64)),
        ("arrivée en C", v_arrive[:, 1], v_in_c),
        ("départ de C",  v_depart[:, 2], v_out_c),
        ("arrivée en D", v_arrive[:, 2], v_in_d),
    ]
    for name, lambert, reference in checks:
        error = cp.linalg.norm(lambert - reference).item()
        print(f"{name:13s} : {fmt(lambert.get())} km/s   écart = {error:.2e}")
        cp.testing.assert_allclose(lambert, reference, atol=1e-8, rtol=0)
    print("Contrôle OK : Lambert retrouve les 5 vitesses de la trajectoire.")

    dates_b = cp.array([-100, -50, 0, 50, 100], dtype=cp.float64)
    dates_c = cp.array([900, 950, 1000, 1050, 1100], dtype=cp.float64)
    states_b = ephemeris_b(dates_b)              # (6, 5)
    states_c = ephemeris_c(dates_c, r_c, v_c)    # (6, 5)

    print(f"\n{'t_b (s)':>8} | {'r_B (km)':^31} || {'t_c (s)':>8} | {'r_C (km)':^31}")
    for tb, rb, tc, rc in zip(dates_b.get(), states_b[:3].T.get(), dates_c.get(), states_c[:3].T.get()):
        print(f"{tb:8.0f} | {fmt(rb)} || {tc:8.0f} | {fmt(rc)}")

    # Formes
    assert states_b.shape == (6, 5) and states_c.shape == (6, 5)
    
    # Colonne centrale = état de référence au bit près (durée nulle)
    cp.testing.assert_array_equal(states_b[:, 2], cp.asarray(STATE_B_T0, dtype=cp.float64))
    cp.testing.assert_array_equal(states_c[:, 2], cp.concatenate((r_c, v_c)))

    # 35 arcs Lambert en un appel
    r_d_ref = r_d   # D est fixe
    v_dep_grid, v_arr_grid = solve_arc_grid(r_a, r_d_ref, dates_b, dates_c, states_b, states_c)
    assert v_dep_grid.shape == (3, 35) and v_arr_grid.shape == (3, 35)

    # Colonnes 2, 17, 32 de la grille ↔ arcs 0, 1, 2 de la trajectoire témoin
    for grid_col, ref_col in ((2, 0), (17, 1), (32, 2)):
        cp.testing.assert_allclose(v_dep_grid[:, grid_col], v_depart[:, ref_col], atol=1e-10, rtol=0)
        cp.testing.assert_allclose(v_arr_grid[:, grid_col], v_arrive[:, ref_col], atol=1e-10, rtol=0)
    print("Contrôle OK : les arcs 2, 17 et 32 de la grille retrouvent la trajectoire témoin.")


    # Résidus des deux survols
    f_b, f_c = flyby_residuals(v_dep_grid, v_arr_grid, states_b, states_c)
    assert f_b.shape == (5, 5) and f_c.shape == (5, 5)

    for name, f in (("f_B", f_b), ("f_C", f_c)):
        print(f"\n{name} (km/s) — lignes : t_b, colonnes : t_c")
        print(" " * 8 + "".join(f"{tc:>12.0f}" for tc in dates_c.get()))
        for tb, row in zip(dates_b.get(), f.get()):
            print(f"{tb:8.0f}" + "".join(f"{x:+12.4e}" for x in row))

    assert abs(f_b[2, 2].item()) < 1e-8, f_b[2, 2]
    assert abs(f_c[2, 2].item()) < 1e-8, f_c[2, 2]
    print("\nContrôle OK : f_B et f_C sont nuls pour la trajectoire témoin (2, 2).")

    # Trajectoires admissibles
    feasible_grid, r_p_b, r_p_c = flyby_feasibility_grid(v_dep_grid, v_arr_grid, states_b, states_c)
    assert feasible_grid.shape == (5, 5)

    print("\nAdmissibles (lignes : t_b, colonnes : t_c)")
    print(" " * 8 + "".join(f"{tc:>7.0f}" for tc in dates_c.get()))
    for tb, row in zip(dates_b.get(), feasible_grid.get()):
        print(f"{tb:8.0f}" + "".join(f"{'oui' if ok else '·':>7}" for ok in row))

    n_feasible = int(feasible_grid.sum().item())
    print(f"\n{n_feasible} trajectoire(s) admissible(s) sur {feasible_grid.size}")
    print(f"Témoin (2, 2) : r_p,B = {r_p_b[2, 2].item():.2f} km, r_p,C = {r_p_c[2, 2].item():.2f} km")

    assert feasible_grid[2, 2].item()
    assert abs(r_p_b[2, 2].item() - 4142.14) < 0.01, r_p_b[2, 2]
    assert abs(r_p_c[2, 2].item() - 9669.62) < 0.01, r_p_c[2, 2]
    print("Contrôle OK : la version GPU retrouve les périastres de check_flyby.")




if __name__ == "__main__":
    main()