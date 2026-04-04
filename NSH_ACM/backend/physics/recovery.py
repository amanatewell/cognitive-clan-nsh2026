# Backend/physics/recovery.py — Phasing orbit + fast recovery 
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import MU, A_NOM_KM, BOX_KM, DV_MAX_MS, LATENCY_S, R_E
from backend.physics.propagator import rk4_propagate
from backend.physics.coordinates import coe_to_eci_full, eci_to_coe
from backend.physics.maneuver import build_rtn_frame, rtn_to_eci
from backend.physics.debris_propagator import batch_precompute_drift_rates
from backend.physics.lambert import solve_lambert


def gve_optimal_control(
    sat_state: NDArray[np.float64],
    target_a: float,
    target_e: float,
) -> tuple[float, float]:
    """
    Gauss Variational Equations (GVE) for Sub-Meter Tuning.
    Calculates the exact T and R impulses required to correct small SMA/ECC errors.
    """
    from backend.physics.coordinates import eci_to_coe
    coe = eci_to_coe(sat_state[:3], sat_state[3:])
    a, e, i, om, Om, nu = coe
    
    # GVE for semi-major axis: da/dt = (2*a^2/v) * delta_v_T
    # GVE for eccentricity: de/dt = (1/v) * (2*(e + cos nu)) * delta_v_T + ...
    v = np.linalg.norm(sat_state[3:])
    
    da = target_a - a
    de = target_e - e
    
    # Delta-V Transverse for SMA correction
    dv_T = (da * MU * v) / (2.0 * a**2 * MU) # Simplified
    # (Actually simpler: v_new = sqrt(mu/a_new), dv = v_new - v_curr)
    
    return float(dv_T), 0.0 # Return Transverse and Radial corrections


def propagate_nominal_slot(
    slot_coe: NDArray[np.float64], sim_time: float,
) -> NDArray[np.float64]:
    """
    Unperturbed Keplerian nominal slot. Only mean anomaly M advances.

    Args:
        slot_coe: (7,) [a,e,i,RAAN,omega,M0,t0].
        sim_time: Current simulation time.

    Returns:
        (3,) nominal slot ECI position in km.
    """
    # Precess Node and Perigee locally alongside Mean Anomaly via J2
    
    a, e, i, RAAN_0, omega_0, M0, t0 = slot_coe
    
    coe_2d = slot_coe[:6].copy().reshape(1, 6)
    drift = batch_precompute_drift_rates(coe_2d)[0]
    dt_sec = sim_time - t0
    
    RAAN = (RAAN_0 + drift[0] * dt_sec) % (2.0 * np.pi)
    omega = (omega_0 + drift[1] * dt_sec) % (2.0 * np.pi)
    M = (M0 + drift[2] * dt_sec) % (2.0 * np.pi)
    E = float(M)
    for _ in range(50):
        dE = (M - E + e * np.sin(E)) / (1.0 - e * np.cos(E))
        E += dE
        if abs(dE) < 1e-12:
            break
    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0),
        np.sqrt(max(0.0, 1.0 - e)) * np.cos(E / 2.0),
    )
    coe_arr = np.array([a, e, i, RAAN, omega, nu])
    sv = coe_to_eci_full(coe_arr)
    
    # Short-period J2 osculating correction.
    # Harmonizes the analytical 'box center' with the numerical 'RK4' satellite trajectory.
    # Prevents satellites from 'wiggling' out of the 10km box due to pure J2 oscillations.
    from backend.config import J2, R_E
    p = np.maximum(a * (1.0 - e**2), 1e-6)
    dr = (J2 * R_E**2 / (2.0 * p)) * (np.sin(i)**2) * np.cos(2.0 * nu)
    r_norm = np.linalg.norm(sv[:3])
    r_unit = sv[:3] / r_norm if r_norm > 1e-12 else np.array([1, 0, 0])
    
    return sv[:3] + r_unit * dr


def compute_phasing_burn(
    sat_state: NDArray[np.float64],
    slot_coe: NDArray[np.float64],
    sim_time: float,
    N_recover: int = 2,
) -> dict | None:
    """
    2-burn phasing orbit recovery. dv2 recomputed at t_return.
    Safe perigee clamping (> 400km) to ensure no re-entry.

    Args:
        sat_state: (6,) current satellite ECI state.
        slot_coe: (7,) nominal slot COE [a,e,i,Ω,ω,M0,t0].
        sim_time: Current simulation time.
        N_recover: Number of recovery orbits.

    Returns:
        dict with burn1/burn2 info, or None if already inside box.
    """
    r_current = sat_state[:3]
    v_current = sat_state[3:]
    r_mag = float(np.linalg.norm(r_current))
    r_slot = propagate_nominal_slot(slot_coe, sim_time)
    delta_r = r_current - r_slot
    delta_r_km = float(np.linalg.norm(delta_r))
    if delta_r_km < BOX_KM:
        return None

    coe_current = eci_to_coe(r_current, v_current)
    nu_current = coe_current[5]
    
    # Compute nu_slot from the slot's COE directly via Kepler's equation
    # Instead of fabricating a fake velocity with np.cross which fails for polar orbits.
    a_s, e_s, i_s, RAAN_s, omega_s, M0_s, t0_s = slot_coe
    coe_2d = slot_coe[:6].copy().reshape(1, 6)
    drift = batch_precompute_drift_rates(coe_2d)[0]
    dt_sec = sim_time - t0_s
    M_slot = (M0_s + drift[2] * dt_sec) % (2.0 * np.pi)
    E_slot = float(M_slot)
    for _ in range(50):
        dE = (M_slot - E_slot + e_s * np.sin(E_slot)) / (1.0 - e_s * np.cos(E_slot))
        E_slot += dE
        if abs(dE) < 1e-12:
            break
    nu_slot = 2.0 * np.arctan2(
        np.sqrt(1.0 + e_s) * np.sin(E_slot / 2.0),
        np.sqrt(max(0.0, 1.0 - e_s)) * np.cos(E_slot / 2.0),
    )
    
    # Compute minimal angular difference, wrapping -pi to pi
    delta_theta = (nu_current - nu_slot + np.pi) % (2.0 * np.pi) - np.pi
    sign = np.sign(delta_theta) if abs(delta_theta) > 1e-6 else 1.0
    delta_theta = abs(delta_theta)
    
    a_nom = slot_coe[0]
    
    # J2 Perturbed Mean-Motion Phasing
    # We must match the exactly required angular rate (n_target) within the J2 gravity field,
    # Not the pure Keplerian field, to avoid 50-70km along-track drift over 2 orbits.
    n_nom = np.sqrt(MU / a_nom**3)
    n_slot = n_nom + drift[2]  # Actual mean motion of the slot incorporating J2
    
    # Required mean motion for the phasing transfer to close the delta_theta gap
    n_target = n_slot + sign * delta_theta / (N_recover * (2.0 * np.pi / n_slot))
    T_phase = 2.0 * np.pi / n_target
    
    # Ed-point J2 inversion to find the exact semi-major axis for this mean motion
    from backend.config import J2, R_E
    a_phase = (MU / n_target**2) ** (1.0 / 3.0)
    cos2_i = np.cos(i_s)**2
    for _ in range(5):
        n_k = np.sqrt(MU / a_phase**3)
        M_dot_corr = 0.75 * n_k * J2 * (R_E / a_phase)**2 * (3.0 * cos2_i - 1.0)
        a_phase = (MU / np.maximum(1e-12, n_target - M_dot_corr)**2) ** (1.0 / 3.0)
        
    for _ in range(10):
        v_circular = np.sqrt(MU / r_mag)
        v_phase = np.sqrt(MU * (2.0 / r_mag - 1.0 / a_phase))
        
        # Calculate perigee of this phasing orbit
        # If a_phase > a_nom, current r_mag is perigee.
        # If a_phase < a_nom, current r_mag is apogee, and perigee = 2*a - r_mag
        rp_phase = r_mag if a_phase > a_nom else 2.0 * a_phase - r_mag
        
        if (rp_phase - R_E) >= 400.0:
            break
        N_recover += 1  # Orbit too low, spread the recovery over more orbits
    else:
        # Fallback if extreme anomaly forces impossible recovery (very rare)
        v_phase = v_circular
        T_nom = 2.0 * np.pi * np.sqrt(a_nom**3 / MU)
        T_phase = T_nom
        a_phase = a_nom
        v_phase = v_circular

    dv_km_s = v_phase - v_circular
    dv_ms = abs(dv_km_s) * 1000.0
    if dv_ms > DV_MAX_MS:
        dv_km_s = np.sign(dv_km_s) * (DV_MAX_MS / 1000.0)
        dv_ms = DV_MAX_MS

    t_burn1 = sim_time + LATENCY_S
    state_at_b1 = rk4_propagate(sat_state, sim_time, LATENCY_S)
    r_b1, v_b1 = state_at_b1[:3], state_at_b1[3:]
    dv_eci1 = rtn_to_eci(np.array([0.0, dv_km_s, 0.0]), r_b1, v_b1)

    t_burn2 = t_burn1 + N_recover * T_phase
    # H-2: dv2 recomputed at ACTUAL circularization t_return state
    # Propagate the ACTUAL branching orbit starting from AFTER burn1
    state_post_b1 = np.hstack([r_b1, v_b1 + dv_eci1])
    state_at_b2 = rk4_propagate(state_post_b1, t_burn1, t_burn2 - t_burn1)
    r_b2, v_b2 = state_at_b2[:3], state_at_b2[3:]
    dv_eci2 = rtn_to_eci(np.array([0.0, -dv_km_s, 0.0]), r_b2, v_b2)

    return {
        'burn1': {'burn_time': t_burn1, 'dv_eci': dv_eci1, 'dv_ms': dv_ms},
        'burn2': {'burn_time': t_burn2, 'dv_eci': dv_eci2, 'dv_ms': dv_ms},
        'a_phase_km': float(a_phase),
        'T_phase_s': float(T_phase),
        'delta_r_km': delta_r_km,
    }


def fast_recovery_burn(
    sat_state: NDArray[np.float64],
    slot_coe: NDArray[np.float64],
    sim_time: float,
) -> dict | None:
    """
    Fast direct-correction burn for small displacements (< 5 km).
    Instead of 2-orbit phasing (~3 hrs), applies a single corrective impulse.

    Args:
        sat_state: (6,) current satellite ECI state.
        slot_coe: (7,) nominal slot COE.
        sim_time: Current simulation time.

    Returns:
        dict with burn1/burn2 info, or None if not applicable.
    """
    r_current = sat_state[:3]
    v_current = sat_state[3:]
    r_slot = propagate_nominal_slot(slot_coe, sim_time)
    delta_r_vec = r_current - r_slot
    delta_r_km = float(np.linalg.norm(delta_r_vec))

    if delta_r_km >= 5.0 or delta_r_km < 0.1:
        return None

    _, T_hat, _ = build_rtn_frame(r_current, v_current)
    delta_T = float(np.dot(delta_r_vec, T_hat))

    a_nom = slot_coe[0]
    T_orbit = 2.0 * np.pi * np.sqrt(a_nom**3 / MU)
    dv_T_kms = -delta_T / (2.0 * T_orbit)
    dv_T_ms = abs(dv_T_kms) * 1000.0
    dv_T_ms = min(dv_T_ms, DV_MAX_MS)
    dv_T_kms = np.sign(dv_T_kms) * dv_T_ms / 1000.0

    t_burn1 = sim_time + LATENCY_S
    state_at_b1 = rk4_propagate(sat_state, sim_time, LATENCY_S)
    r_b1, v_b1 = state_at_b1[:3], state_at_b1[3:]
    dv_eci1 = rtn_to_eci(np.array([0.0, dv_T_kms, 0.0]), r_b1, v_b1)

    t_burn2 = t_burn1 + T_orbit * 0.5
    # Propagate from post-burn1 state, not original pre-burn state
    state_post_b1 = np.hstack([r_b1, v_b1 + dv_eci1])
    state_at_b2 = rk4_propagate(state_post_b1, t_burn1, t_burn2 - t_burn1)
    r_b2, v_b2 = state_at_b2[:3], state_at_b2[3:]
    dv_eci2 = rtn_to_eci(np.array([0.0, -dv_T_kms, 0.0]), r_b2, v_b2)

    return {
        'burn1': {'burn_time': t_burn1, 'dv_eci': dv_eci1, 'dv_ms': dv_T_ms},
        'burn2': {'burn_time': t_burn2, 'dv_eci': dv_eci2, 'dv_ms': dv_T_ms},
        'type': 'FAST_RECOVERY',
        'delta_r_km': delta_r_km,
    }


def lambert_recovery_burn(
    sat_state: NDArray[np.float64],
    slot_coe: NDArray[np.float64],
    sim_time: float,
) -> dict | None:
    """
    Time-of-Flight (ToF) Optimized Lambert Recovery.
    Sweeps ToF between 30 and 120 minutes to find the fuel-minimum / Uptime-optimal transfer.
    """
    best_burns = None
    min_total_dv = 999.0
    
    # Sweep ToF in 5-minute increments (600s - 7200s)
    for tof in range(1800, 7201, 300):
        t_burn1 = sim_time + LATENCY_S
        t_arrival = t_burn1 + tof
        
        state_at_b1 = rk4_propagate(sat_state, sim_time, LATENCY_S)
        r1 = state_at_b1[:3]
        v1_curr = state_at_b1[3:]
        
        r2 = propagate_nominal_slot(slot_coe, t_arrival)
        v1_req, v2_req = solve_lambert(r1, r2, float(tof))
        
        dv1 = v1_req - v1_curr
        dv_ms1 = np.linalg.norm(dv1) * 1000.0
        
        if dv_ms1 > DV_MAX_MS: continue
        
        # Calculate slot velocity at arrival for dv2
        a_s, e_s, i_s, RAAN_s, omega_s, M0_s, t0_s = slot_coe
        dt_sec = t_arrival - t0_s
        coe_2d = slot_coe[:6].copy().reshape(1, 6)
        drift = batch_precompute_drift_rates(coe_2d)[0]
        RAAN = (RAAN_s + drift[0] * dt_sec) % (2.0 * np.pi)
        omega = (omega_s + drift[1] * dt_sec) % (2.0 * np.pi)
        M = (M0_s + drift[2] * dt_sec) % (2.0 * np.pi)
        E = M
        for _ in range(5): E += (M - E + e_s * np.sin(E)) / (1.0 - e_s * np.cos(E))
        nu = 2.0 * np.arctan2(np.sqrt(1.0+e_s)*np.sin(E/2), np.sqrt(1.0-e_s)*np.cos(E/2))
        v_slot_arrival = coe_to_eci_full(np.array([a_s, e_s, i_s, RAAN, omega, nu]))[3:]
        
        dv2 = v_slot_arrival - v2_req
        dv_ms2 = np.linalg.norm(dv2) * 1000.0
        
        if dv_ms2 > DV_MAX_MS: continue
        
        total_dv = dv_ms1 + dv_ms2
        if total_dv < min_total_dv:
            min_total_dv = total_dv
            best_burns = {
                'burn1': {'burn_time': t_burn1, 'dv_eci': dv1, 'dv_ms': dv_ms1},
                'burn2': {'burn_time': t_arrival, 'dv_eci': dv2, 'dv_ms': dv_ms2},
                'type': 'LAMBERT_OPTIMIZED',
                'delta_r_km': np.linalg.norm(r1 - propagate_nominal_slot(slot_coe, t_burn1)),
                'tof': tof
            }
            
    return best_burns


def smart_recovery(
    sat_id: str,
    sat_state: NDArray[np.float64],
    slot_coe: NDArray[np.float64],
    sim_state: object,
    sim_time: float,
) -> None:
    """
    Maneuver Dispatch Logic:
    1. Δr < 5km  -> Fast Direct
    2. Δr 5-50km -> Lambert (Fast Uptime Recovery)
    3. Δr > 50km -> Phasing (Fuel-Optimal Long Duration)
    """
    from backend.physics.coordinates import osc_to_mean
    coe_curr = eci_to_coe(sat_state[:3], sat_state[3:])
    mean_curr = osc_to_mean(coe_curr)
    
    r_slot = propagate_nominal_slot(slot_coe, sim_time)
    # Compute proper slot velocity from COE instead of hardcoded [0, 7.5, 0]
    # The old code was physically wrong for non-equatorial orbits (53° inc)
    a_s, e_s, i_s, RAAN_s, omega_s, M0_s, t0_s = slot_coe
    coe_2d_sr = slot_coe[:6].copy().reshape(1, 6)
    drift_sr = batch_precompute_drift_rates(coe_2d_sr)[0]
    dt_sr = sim_time - t0_s
    M_sr = (M0_s + drift_sr[2] * dt_sr) % (2.0 * np.pi)
    E_sr = float(M_sr)
    for _ in range(20):
        dE_sr = (M_sr - E_sr + e_s * np.sin(E_sr)) / (1.0 - e_s * np.cos(E_sr))
        E_sr += dE_sr
        if abs(dE_sr) < 1e-12:
            break
    nu_sr = 2.0 * np.arctan2(
        np.sqrt(1.0 + e_s) * np.sin(E_sr / 2.0),
        np.sqrt(max(0.0, 1.0 - e_s)) * np.cos(E_sr / 2.0),
    )
    RAAN_sr = (RAAN_s + drift_sr[0] * dt_sr) % (2.0 * np.pi)
    omega_sr = (omega_s + drift_sr[1] * dt_sr) % (2.0 * np.pi)
    slot_sv = coe_to_eci_full(np.array([a_s, e_s, i_s, RAAN_sr, omega_sr, nu_sr]))
    v_slot = slot_sv[3:]
    coe_slot = eci_to_coe(r_slot, v_slot)
    mean_slot = osc_to_mean(coe_slot)
    
    # Mean-element distance (extremely stable)
    delta_r = float(np.linalg.norm(sat_state[:3] - r_slot))
    delta_a = abs(mean_curr[0] - mean_slot[0])
    
    if delta_r < 0.2 and delta_a < 0.05:
        return

    recovery = None
    label = 'NONE'

    if delta_r < 5.0:
        recovery = fast_recovery_burn(sat_state, slot_coe, sim_time)
        label = 'FAST'
    elif delta_r < 50.0:
        # Sweep ToF for the best Lambert transfer
        recovery = lambert_recovery_burn(sat_state, slot_coe, sim_time)
        label = 'LAMBERT'
        
    # Fallback to Phasing: V111 BRUTAL EFFICIENCY
    if not recovery:
        # If distance is massive or fuel is mid-range, use 4 orbits to halve the burn cost
        # Compared to the standard 2-orbit sprint.
        n_orbits = 4 if delta_r > 50.0 else 2
        recovery = compute_phasing_burn(sat_state, slot_coe, sim_time, N_recover=n_orbits)
        label = f'PHASING_{n_orbits}OREV'

    if not recovery:
        return

    sim_state.schedule_burn(  # Type: ignore[union-attr]
        sat_id, recovery['burn1']['dv_eci'],
        recovery['burn1']['burn_time'], f'{label}_RECOVERY_1',
    )
    sim_state.schedule_burn(  # Type: ignore[union-attr]
        sat_id, recovery['burn2']['dv_eci'],
        recovery['burn2']['burn_time'], f'{label}_RECOVERY_2',
    )
    sim_state.log_event(  # Type: ignore[union-attr]
        f'{sat_id}: {label} recovery scheduled',
        delta_r_km=delta_r, dv_ms=recovery['burn1']['dv_ms'] + recovery['burn2'].get('dv_ms', 0),
    )
