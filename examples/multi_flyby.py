import cupy as cp

from flyby_search import (
    R_FLYBY, #position de survol de B (km)
    V_AFTER_FLYBY, #vitesse du vehicule juste après le survol de B (km/s)
    as_columns, # range un état (6,) en colonne (6,1)
    propagate, #propage de t=0 jusquà la date demande
    circular_velocity_xy, #vitesse propre du corps C
    fmt, #affichage
)


T_B = 0.0      # premier survol (s)
T_C = 1000.0   # deuxième survol (s)
T_D = 2000.0   # arrivée (s)

V_INF_EXPECTED = 3.050819   # km/s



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


def rotate(vector, angle_rad):
    """Fait tourner un angle 3D d'un angle angle_rad (rad) autour de l'axe z."""
    c, s = math.cos(angle_rad), math-sin(angle_rad)

    rotation = cp.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1]], dtype=cp.float64)
    
    return rotation @ vector

def v_inf_out_at_c(v_inf_in, deflection_rad):
    """Vitesse asymptotique sortante au deuxième survol : v∞,C⁺."""
    return rotate(v_inf_in, deflection_rad)

def v_out_at_c(v_c, v_inf_out):
    """Vitesse du véhicule après le survol de C, dans le repère central."""
    return v_inf_out + v_C


def main():
    r_c, v_in_c = vehicle_state_at_c()
    v_c = velocity_of_c(r_c)
    v_inf = v_inf_in_at_c(v_in_c, v_c)
    v_inf_out = v_inf_out_at_c(v_inf, cp.pi / 3)

    speed = cp.linalg.norm(v_inf).item() # e pas oublier le .item(), car cp renvoit un tabelau CuPy à 0 dimension (cupy.ndarray, shape (), en memoire GPU). 

    print(f"r_c = {fmt(r_c.get())} km")
    print(f"v_in,C = {v_in_c.get()} km/s")
    print(f"v_C    = {v_c.get()} km/s")
    print(f"v∞,C⁻  = {v_inf.get()} km/s")
    print(f"|v∞,C⁻| = {speed:.6f} km/s")

    assert r_c.shape == (3,) and v_in_c.shape == (3,)
    assert abs(r_c[2].item()) < 1e-9, "le mouvement doit rester dans le plan xy"
    assert abs(speed - V_INF_EXPECTED) < 1e-6, speed
    print("Contrôle OK : on retrouve le Δv d'arrivée")



if __name__ == "__main__":
    main()