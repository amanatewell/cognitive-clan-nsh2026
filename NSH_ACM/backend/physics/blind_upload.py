# Backend/physics/blind_upload.py — Ground station LOS + blind pre-upload 
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import R_E, LATENCY_S
from backend.physics.propagator import rk4_propagate
from backend.physics.coordinates import gmst
from backend.physics.debris_propagator import propagate_debris_analytical


GROUND_STATIONS = [
    {'id': 'GS-001', 'lat': 13.0333, 'lon':  77.5167, 'elev': 820,  'mask': 5.0},
    {'id': 'GS-002', 'lat': 78.2297, 'lon':  15.4077, 'elev': 400,  'mask': 5.0},
    {'id': 'GS-003', 'lat': 35.4266, 'lon': -116.8900, 'elev': 1000, 'mask': 10.0},
    {'id': 'GS-004', 'lat': -53.1500, 'lon': -70.9167, 'elev': 30,   'mask': 5.0},
    {'id': 'GS-005', 'lat': 28.5450, 'lon':  77.1926, 'elev': 225,  'mask': 15.0},
    {'id': 'GS-006', 'lat': -77.8463, 'lon': 166.6682, 'elev': 10,   'mask': 5.0},
]


def check_los(sat_eci: NDArray[np.float64], theta: float) -> str | None:
    """
    Check line-of-sight to any ground station.

    Args:
        sat_eci: (3,) or (6,) satellite ECI (position used).
        theta: GMST angle in radians.

    Returns:
        Ground station ID if visible, None otherwise.
    """
    sat_pos = sat_eci[:3] if len(sat_eci) > 3 else sat_eci

    for gs in GROUND_STATIONS:
        lat_r = np.radians(gs['lat'])
        lon_r = np.radians(gs['lon'])
        
        # WGS84 Geodetic Geocentric Distortion
        # Compute exact N-Radius over the oblate spheroid instead of spherical R_E.
        # This prevents polar ground stations from being hallucinated 22km in the air.
        f_wgs84 = 1.0 / 298.257223563
        e2_wgs84 = 2.0 * f_wgs84 - f_wgs84**2
        s_lat = np.sin(lat_r)
        c_lat = np.cos(lat_r)
        N_phi = R_E / np.sqrt(1.0 - e2_wgs84 * s_lat**2)
        h_elev = gs['elev'] / 1000.0
        
        r_gs_ecef = np.array([
            (N_phi + h_elev) * c_lat * np.cos(lon_r),
            (N_phi + h_elev) * c_lat * np.sin(lon_r),
            (N_phi * (1.0 - e2_wgs84) + h_elev) * s_lat,
        ])
        
        # ECEF → ECI rotation
        ct, st = np.cos(theta), np.sin(theta)
        r_gs_eci = np.array([
            r_gs_ecef[0] * ct - r_gs_ecef[1] * st,
            r_gs_ecef[0] * st + r_gs_ecef[1] * ct,
            r_gs_ecef[2],
        ])
        rho_vec = sat_pos - r_gs_eci
        rho = np.linalg.norm(rho_vec)
        if rho < 1.0:
            continue
        zenith = r_gs_eci / np.linalg.norm(r_gs_eci)
        sin_el = np.dot(rho_vec / rho, zenith)
        el_deg = float(np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0))))
        if el_deg >= gs['mask']:
            return gs['id']
    return None


def find_last_los_window(
    sat_state: NDArray[np.float64],
    sim_time: float,
    t_burn_target: float,
    scan_res: float = 30.0,
) -> float:
    """
    Scan forward to find last LOS window before burn.

    Args:
        sat_state: (6,) satellite ECI state.
        sim_time: Current simulation time.
        t_burn_target: Target burn time.
        scan_res: Scan resolution in seconds.

    Returns:
        Time of last LOS window, or -1.0 if none found.
    """
    t_deadline = t_burn_target - LATENCY_S
    last_los = -1.0
    t = sim_time
    while t <= t_deadline:
        dt = t - sim_time
        sat_prop = rk4_propagate(sat_state, sim_time, dt)
        theta = gmst(t)
        if check_los(sat_prop, theta) is not None:
            last_los = t
        t += scan_res
    return last_los


def schedule_blind_evasion(state: object) -> int:
    """
    Blind Mission Persistence.
    When in a LOS window, proactively upload evasion sequences for ANY
    conjunction that might occur during the NEXT blackout zone.
    """
    scheduled = 0
    with state.lock:  # Type: ignore[union-attr]
        sim_time = state.sim_time  # Type: ignore[union-attr]
        cdms = list(state.active_cdms)  # Type: ignore[union-attr]
        sat_ids = list(state.sat_ids)
        sat_states = state.sat_states.copy()
        debris_coe = state.debris_coe.copy()
        drift_rates = state.drift_rates.copy()
        fuel_kg = state.fuel_kg.copy()
        
    for cdm in cdms:
        # Only process high-risk CDMs
        if cdm['miss_km'] >= 1.5:
            continue
            
        sat_id = cdm['sat_id']
        sat_idx = sat_ids.index(sat_id)
        sat_state = sat_states[sat_idx]
        t_tca = cdm['tca_abs']
        
        # Section 5.4: We check if we are CURRENTLY in LOS.
        # If yes, we check if the optimized burn for this threat is feasible.
        theta_now = gmst(sim_time)
        if check_los(sat_state, theta_now) is None:
            continue
            
        # Already scheduled / No point if TCA is too soon
        if t_tca < sim_time + LATENCY_S:
            continue

        # Use the high-fidelity optimizer instead of the "dumb" 2m/s burn
        from backend.optimizer import compute_minimum_dv_evasion
        
        # We target the burn to happen while we STILL have LOS, or at least 10s from now.
        t_burn = sim_time + LATENCY_S + 1.0 # Schedule for immediately after delay
        t_burn_offset = t_burn - sim_time
        
        # Extract primary debris state
        deb_idx = cdm['deb_idx']
        d_coe = debris_coe[deb_idx:deb_idx+1]
        d_drift = drift_rates[deb_idx:deb_idx+1]
        deb_pos = propagate_debris_analytical(d_coe, d_drift, 0)[0]
        deb_pos_dt = propagate_debris_analytical(d_coe, d_drift, 0.01)[0]
        deb_vel = (deb_pos_dt - deb_pos) / 0.01  # 10ms step for curvature accuracy
        deb_state = np.hstack([deb_pos, deb_vel])
        
        local_cdms = [c for c in cdms if c['sat_id'] == sat_id]

        dv_eci = compute_minimum_dv_evasion(
            sat_state, deb_state, t_tca - sim_time, t_burn_offset,
            local_cdms, debris_coe, drift_rates, sim_time,
            deb_idx, state, sat_ids, sat_idx, fuel_kg[sat_idx]
        )
        
        if np.linalg.norm(dv_eci) < 1e-9:
            continue
            
        # Upload while we have LOS!
        # Note: schedule_burn  will double check LOS anyway.
        ok = state.schedule_burn(sat_id, dv_eci, t_burn, 'BLIND_OPTIMAL_EV_BUFFER')  # Type: ignore[union-attr]
        if ok:
            scheduled += 1
            # Mark for recovery
            from backend.physics.recovery import fast_recovery_burn, propagate_nominal_slot
            post_ev_state = rk4_propagate(sat_state, 0.0, t_burn_offset)
            post_ev_state[3:] += dv_eci
            recovery = fast_recovery_burn(post_ev_state, state.slot_coe[sat_idx], t_burn) # Type: ignore[union-attr]
            if recovery:
                state.schedule_burn(sat_id, recovery['burn1']['dv_eci'], recovery['burn1']['burn_time'], 'BLIND_RECOVERY_1') # Type: ignore[union-attr]
                state.schedule_burn(sat_id, recovery['burn2']['dv_eci'], recovery['burn2']['burn_time'], 'BLIND_RECOVERY_2') # Type: ignore[union-attr]

    return scheduled
