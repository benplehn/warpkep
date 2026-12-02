from pathlib import Path

import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("scipy")


@pytest.fixture
def flyby(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import flyby_search as flyby

    return flyby


def test_flyby_residual_batch_matches_individual_solves(flyby, monkeypatch):
    r_a, r_c = flyby.compute_points_a_and_c()
    state_c_ref = cp.concatenate((r_c, flyby.circular_velocity_xy(r_c)))
    arrival_dates = [990.0, 1000.0, 1010.0]
    t_c = cp.asarray(arrival_dates)
    t_b = cp.zeros_like(t_c)
    r_c_columns = flyby.states_of_c_at(t_c, state_c_ref)[:3]
    assert r_c_columns.shape == (3, 3)

    expected = cp.asarray([
        flyby.flyby_residual_at(0.0, r_a, flyby.state_of_c_at(date, state_c_ref)[0], date)
        for date in arrival_dates
    ])
    lambert = flyby.warpkep.solve_lambert
    calls = []

    def record_lambert(departures, arrivals, durations, **options):
        calls.append((departures.shape, arrivals, durations))
        return lambert(departures, arrivals, durations, **options)

    monkeypatch.setattr(flyby.warpkep, "solve_lambert", record_lambert)
    residuals = flyby.flyby_residual_batch(t_b, r_a, r_c_columns, t_c)

    assert len(calls) == 1
    departure_shape, arrivals, durations = calls[0]
    assert departure_shape == arrivals.shape == (3, 6)
    cp.testing.assert_array_equal(arrivals[:, 3:], r_c_columns)
    cp.testing.assert_array_equal(durations[3:], t_c - t_b)
    assert isinstance(residuals, cp.ndarray)
    assert residuals.shape == (3,)
    cp.testing.assert_allclose(residuals, expected, rtol=0, atol=1e-10)
    assert abs(residuals[1].item()) < 1e-10

    t_b[0] = flyby.T_A
    partial = flyby.flyby_residual_batch(t_b, r_a, r_c_columns, t_c)
    assert cp.isnan(partial[0]).item()
    cp.testing.assert_allclose(partial[1:], residuals[1:], rtol=0, atol=1e-10)


def test_bisect_flyby_dates_matches_brent(flyby):
    r_a, r_c = flyby.compute_points_a_and_c()
    state_c_ref = cp.concatenate((r_c, flyby.circular_velocity_xy(r_c)))
    arrival_dates = [990.0, 1000.0, 1010.0]
    t_c = cp.asarray(arrival_dates)
    r_c_columns = flyby.states_of_c_at(t_c, state_c_ref)[:3]

    roots = flyby.bisect_flyby_dates(r_a, r_c_columns, t_c)
    brent = cp.asarray([flyby.evaluate_arrival(date, r_a, state_c_ref)["t_b"] for date in arrival_dates])

    assert isinstance(roots, cp.ndarray)
    assert roots.shape == (3,)
    cp.testing.assert_allclose(roots, brent, rtol=0, atol=1e-6)


def test_bisect_flyby_dates_freezes_zeros_and_masks_failures(flyby, monkeypatch):
    roots_ref = cp.asarray([-100.0, 100.0, 0.0, 20.0, 150.0, -15.0])
    lanes = cp.arange(roots_ref.size)
    probes = []

    def residual(t_b, _r_a, _r_c_columns, _t_c):
        probes.append(t_b.copy())
        return cp.where((lanes == 5) & (t_b == 0.0), cp.nan, t_b - roots_ref)

    monkeypatch.setattr(flyby, "flyby_residual_batch", residual)
    roots = flyby.bisect_flyby_dates(cp.zeros(3), cp.zeros((3, lanes.size)), cp.zeros(lanes.size))

    assert len(probes) == 38
    frozen_probes = cp.stack(probes[2:])[:, :3]
    cp.testing.assert_array_equal(frozen_probes, cp.broadcast_to(roots_ref[:3], (36, 3)))
    cp.testing.assert_array_equal(roots[:3], roots_ref[:3])
    cp.testing.assert_allclose(roots[3:4], roots_ref[3:4], rtol=0, atol=1e-8)
    assert cp.isnan(roots[4:]).all().item()
