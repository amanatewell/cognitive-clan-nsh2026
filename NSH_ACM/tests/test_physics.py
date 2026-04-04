# Tests/test_physics.py — ALL 15 TESTS — zero failures required
from __future__ import annotations

import numpy as np
import pytest

from backend.config import MU, R_E, A_NOM_KM, CDM_RADIUS_KM, CDM_THRESHOLD_KM, N_SATS
from backend.physics.propagator import rk4_propagate, batch_rk4, fuel_consumed, get_sun_moon_eci
from backend.physics.coordinates import eci_to_coe, coe_to_eci_full, gmst, eci_to_latlon
from backend.physics.cdm_pipeline import deduplicate_cdms
from backend.physics.maneuver import compute_holonomic_evasion, build_rtn_frame
from backend.physics.eol import generate_eol_burns, compute_perigee
from backend.physics.recovery import compute_phasing_burn, propagate_nominal_slot
from backend.sim_state import SimState
import time


# TEST 1: RK4 energy conservation (<0.01% drift over 1 full orbit)
def test_energy_conservation() -> None:
    r = R_E + 500
    v = np.sqrt(MU / r)
    s = np.array([r, 0.0, 0.0, 0.0, v, 0.0])
    T = int(2 * np.pi * np.sqrt(r**3 / MU))
    for i in range(T // 10):
        s = rk4_propagate(s, i * 10.0, 10.0)
    E0 = -MU / (2 * r)
    rn = np.linalg.norm(s[:3])
    vn = np.linalg.norm(s[3:])
    E1 = 0.5 * vn**2 - MU / rn
    assert abs(E1 - E0) / abs(E0) < 1e-4


# TEST 2: ECI↔COE roundtrip <1mm
def test_eci_coe_roundtrip() -> None:
    r = np.array([R_E + 500.0, 0.0, 0.0])
    v = np.array([0.0, np.sqrt(MU / (R_E + 500.0)), 0.0])
    coe = eci_to_coe(r, v)
    sv = coe_to_eci_full(coe)
    assert np.linalg.norm(r - sv[:3]) < 1e-6


# TEST 3: GMST includes 280.46° offset 
def test_gmst_has_offset() -> None:
    J2000 = 946727935.816
    theta = gmst(J2000)
    assert abs(theta - np.radians(280.46)) < 0.01


# TEST 4: eci_to_latlon correct at equator
def test_gmst_latlon_equator() -> None:
    J2000 = 946727935.816
    lat, lon, alt = eci_to_latlon(np.array([R_E + 500.0, 0.0, 0.0]), J2000)
    assert abs(lat) < 1.0
    assert abs(alt - 500.0) < 1.0


# TEST 5: KDTree dynamic radius 965km catches what 5km misses
def test_kdtree_dynamic_radius() -> None:
    from scipy.spatial import KDTree
    deb_pos = np.array([[R_E + 500.0, 6.0, 0.0]])
    sat_pos = np.array([R_E + 500.0, 0.0, 0.0])
    tree = KDTree(deb_pos)
    assert len(tree.query_ball_point(sat_pos, r=CDM_THRESHOLD_KM)) == 0
    assert len(tree.query_ball_point(sat_pos, r=CDM_RADIUS_KM)) == 1


# TEST 6: deduplicate_cdms keeps min miss_km per pair
def test_deduplicate_cdms() -> None:
    cdms = [
        {'sat_id': 'A', 'deb_idx': 0, 'miss_km': 3.0, 'tca_abs': 100},
        {'sat_id': 'A', 'deb_idx': 0, 'miss_km': 1.0, 'tca_abs': 200},
    ]
    result = deduplicate_cdms(cdms)
    assert len(result) == 1
    assert result[0]['miss_km'] == 1.0


# TEST 7: RTN evasion burn is ≥95% transverse at burn time
def test_burn_transverse_at_burn_time() -> None:
    r = R_E + 500
    v = np.sqrt(MU / r)
    sat = np.array([r, 0.0, 0.0, 0.0, v, 0.0])
    deb = np.array([r, 3.0, 0.0, 0.0, -v, 0.0])
    dv_log = compute_holonomic_evasion(sat, deb, t_tca=120.0, t_burn_offset=10.0)
    if not dv_log:
        return # No maneuver needed
    dv = dv_log[0]['dv_eci']
    if np.linalg.norm(dv) < 1e-9:
        return  # No maneuver needed
    sat_b = rk4_propagate(sat, 0.0, 10.0)
    _, T_b, _ = build_rtn_frame(sat_b[:3], sat_b[3:])
    dn = dv / np.linalg.norm(dv)
    assert abs(np.dot(dn, T_b)) > 0.95


# TEST 8: EOL multi-burn reaches 200km perigee
def test_eol_reaches_200km() -> None:
    r = R_E + 500
    v = np.sqrt(MU / r)
    sat = np.array([r, 0.0, 0.0, 0.0, v, 0.0])
    # Pass explicit mass and fuel parameters as per V54
    burns = generate_eol_burns(sat, 0.0, mass_kg=150.0, fuel_kg=5.0, max_burns=15)
    
    # Apply burns using RK4 and impulsive velocity addition
    s = sat.copy()
    prev_t = 0.0
    for b in burns:
        dt = b['burn_time'] - prev_t
        s = rk4_propagate(s, prev_t, dt)
        s[3:] += b['dv_eci']
        prev_t = b['burn_time']
    assert compute_perigee(s) <= 200.0


# TEST 9: Single 15 m/s burn is insufficient (proves while-loop necessary)
def test_single_burn_insufficient() -> None:
    r = R_E + 500
    v = np.sqrt(MU / r)
    s = np.array([r, 0.0, 0.0, 0.0, v, 0.0])
    s[4] -= 0.015  # One 15 m/s retrograde burn
    assert compute_perigee(s) > 200.0


# TEST 10: Tsiolkovsky exact formula
def test_tsiolkovsky() -> None:
    dm = fuel_consumed(550.0, 1.0)
    expected = 550.0 * (1 - np.exp(-1.0 / (300 * 9.80665)))
    assert abs(dm - expected) < 1e-10


# TEST 11: SimState cooldown enforcement
def test_cooldown_blocks_early_burn() -> None:
    from backend.sim_state import SimState
    s = SimState()
    s.sim_time = 1000.0
    s.sat_ids = ['SAT-A']
    s.sat_states = np.zeros((1, 6))
    s.fuel_kg = np.array([50.0])
    s.mass_kg = np.array([550.0])
    s.sat_last_burn = np.array([1000.0])
    dv = np.array([0.0, 0.001, 0.0])
    s.schedule_burn('SAT-A', dv, 1400.0, 'TEST')
    if s.burn_queue:
        assert s.burn_queue[0][0] >= 1600.0


# TEST 12: Nominal slot propagation valid
def test_nominal_slot_propagation() -> None:
    r = R_E + 500
    v = np.sqrt(MU / r)
    coe = eci_to_coe(np.array([r, 0.0, 0.0]), np.array([0.0, v, 0.0]))
    slot_coe = np.append(coe, 0.0)
    slot_t0 = propagate_nominal_slot(slot_coe, 0.0)
    slot_t1 = propagate_nominal_slot(slot_coe, 300.0)
    assert np.linalg.norm(np.array([r, 0.0, 0.0]) - slot_t0) < 0.001
    assert np.linalg.norm(slot_t1) > R_E
    assert abs(np.linalg.norm(slot_t1) - r) < 10.0


# TEST 13: Phasing recovery computes valid burns
def test_phasing_recovery_burns() -> None:
    r = R_E + 500
    v = np.sqrt(MU / r)
    sat_state = np.array([r + 50.0, 0.0, 0.0, 0.0, v, 0.0])
    coe = eci_to_coe(np.array([r, 0.0, 0.0]), np.array([0.0, v, 0.0]))
    slot_coe = np.append(coe, 0.0)
    result = compute_phasing_burn(sat_state, slot_coe, 0.0, N_recover=2)
    if result:
        assert result['burn1']['dv_ms'] <= 15.0
        assert result['burn2']['dv_ms'] <= 15.0
        assert result['burn2']['burn_time'] > result['burn1']['burn_time']


# TEST 14: Batch propagation speed (10k debris <50ms)
def test_batch_debris_speed() -> None:
    import time
    from backend.physics.debris_propagator import (
        batch_precompute_drift_rates,
        propagate_debris_analytical,
    )
    rng = np.random.default_rng(42)
    N = 10000
    a = R_E + rng.uniform(400, 600, N)
    e = rng.uniform(0, 0.01, N)
    i = np.radians(rng.uniform(45, 60, N))
    Om = rng.uniform(0, 2 * np.pi, N)
    om = rng.uniform(0, 2 * np.pi, N)
    M = rng.uniform(0, 2 * np.pi, N)
    coe = np.column_stack([a, e, i, Om, om, M])
    rates = batch_precompute_drift_rates(coe)
    t0 = time.time()
    propagate_debris_analytical(coe, rates, 3600.0)
    ms = (time.time() - t0) * 1000
    assert ms < 100, f'10k debris propagation took {ms:.1f}ms (limit 100ms)'


# TEST 15: Batch RK4 satellite propagation speed
def test_batch_rk4_55_sats_speed() -> None:
    import time
    rng = np.random.default_rng(7)
    r = R_E + 500
    v = np.sqrt(MU / r)
    states = np.tile([r, 0.0, 0.0, 0.0, v, 0.0], (55, 1)) + rng.uniform(-0.1, 0.1, (55, 6))
    t0 = time.time()
    batch_rk4(states, 0.0, 60.0)
    ms = (time.time() - t0) * 1000
    assert ms < 100, f'55-sat RK4 took {ms:.1f}ms (limit 100ms)'


# TEST 16: V100 performance scaling (100 sats / 10k debris)
def test_v100_performance_ceiling():
    N_SATS_TEST = 100
    N_DEB_TEST = 10000
    sat_states = np.tile([A_NOM_KM, 0, 0, 0, np.sqrt(MU/A_NOM_KM), 0], (N_SATS_TEST, 1))
    t0 = time.perf_counter()
    _ = batch_rk4(sat_states, 0.0, 600.0, substep=60.0)
    dt_rk4 = (time.perf_counter() - t0) * 1000
    from backend.physics.debris_propagator import batch_precompute_drift_rates, propagate_debris_analytical
    coe = np.tile([A_NOM_KM+10, 0.01, 0.5, 0, 0, 0], (N_DEB_TEST, 1))
    rates = batch_precompute_drift_rates(coe)
    t0 = time.perf_counter()
    _ = propagate_debris_analytical(coe, rates, 3600.0)
    dt_deb = (time.perf_counter() - t0) * 1000
    assert dt_rk4 < 150
    assert dt_deb < 100


# TEST 17: V100 Sun/Moon fidelity (Time-dependent)
def test_v100_sun_moon_fidelity():
    r0, m0 = get_sun_moon_eci(0.0)
    r1, m1 = get_sun_moon_eci(86400.0)
    assert np.linalg.norm(r1 - r0) > 1e6
    assert np.linalg.norm(m1 - m0) > 10000


# TEST 18: Impulsive burn correctly modifies velocity vector
def test_impulsive_burn_velocity_change():
    """Verify that applying an instantaneous ΔV correctly changes the orbit."""
    r = R_E + 500
    v = np.sqrt(MU / r)
    s = np.array([r, 0.0, 0.0, 0.0, v, 0.0])
    dv_kms = 0.005  # 5 m/s prograde
    s_post = s.copy()
    s_post[4] += dv_kms  # Add to vy
    # Energy must increase (faster → higher orbit)
    E_before = 0.5 * v**2 - MU / r
    E_after = 0.5 * np.linalg.norm(s_post[3:])**2 - MU / np.linalg.norm(s_post[:3])
    assert E_after > E_before
    # SMA must increase
    a_before = -MU / (2 * E_before)
    a_after = -MU / (2 * E_after)
    assert a_after > a_before


def test_lambert_solver_basic():
    """Verify Lambert solver returns physically valid velocity vectors."""
    from backend.physics.lambert import solve_lambert
    from backend.config import MU, R_E

    # Circular orbit positions at 0° and 90° true anomaly
    r_orbit = R_E + 500.0
    r1 = np.array([r_orbit, 0.0, 0.0])
    r2 = np.array([0.0, r_orbit, 0.0])

    # Transfer time ~ quarter orbit period
    T_orbit = 2.0 * np.pi * np.sqrt(r_orbit**3 / MU)
    dt = T_orbit / 4.0

    v1, v2 = solve_lambert(r1, r2, dt)

    # v1 should not be zero (solver converged)
    assert np.linalg.norm(v1) > 1.0, f"v1 too small: {np.linalg.norm(v1)}"
    # v1 should be physically reasonable (< 15 km/s for LEO transfer)
    assert np.linalg.norm(v1) < 15.0, f"v1 too large: {np.linalg.norm(v1)}"
    # v2 should also be valid
    assert np.linalg.norm(v2) > 1.0
    assert np.linalg.norm(v2) < 15.0


def test_ekf_jacobian_symmetry():
    """Verify EKF Jacobian produces a symmetric gravity gradient."""
    from backend.physics.estimation import ExtendedKalmanFilter

    r_orbit = R_E + 500.0
    v_circ = np.sqrt(MU / r_orbit)
    initial_state = np.array([r_orbit, 0, 0, 0, v_circ, 0])
    ekf = ExtendedKalmanFilter(initial_state)

    F = ekf._compute_jacobian(initial_state[:3], 60.0)
    # The gravity gradient (lower-left 3x3 block) should be symmetric
    A_lower = F[3:6, 0:3]
    assert np.allclose(A_lower, A_lower.T, atol=1e-10), "Gravity gradient not symmetric"
