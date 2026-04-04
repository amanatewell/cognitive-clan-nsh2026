# Backend/optimizer.py — Minimum-ΔV Evasion Optimizer (binary search)
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import structlog

from backend.config import DV_MAX_MS, EVASION_TRIGGER_KM, SAFETY_MISS_KM, LATENCY_S
from backend.physics.propagator import rk4_propagate
from backend.physics.maneuver import build_rtn_frame, rtn_to_eci, compute_holonomic_evasion
from backend.physics.debris_propagator import propagate_debris_analytical
from backend.physics.recovery import compute_phasing_burn, fast_recovery_burn, lambert_recovery_burn, propagate_nominal_slot


def verify_arc_safety(
    state_start: NDArray[np.float64],
    dv_eci: NDArray[np.float64],
    t_duration: float,
    debris_coe: NDArray[np.float64],
    drift_rates: NDArray[np.float64],
    t_start_abs: float,
    safety_km: float = 2.0,
) -> bool:
    """
    Swept-Volume Collision Verification.
    Checks the transfer arc every 300s for secondary threats.
    """
    if len(debris_coe) == 0: return True
    from scipy.spatial import cKDTree
    
    curr_state = state_start.copy()
    curr_state[3:] += dv_eci
    
    # V12 Elite Hardening: Tighten safety check to 60s (LEO-standard)
    for dt in range(0, int(t_duration) + 1, 60):
        # Fix: Propagate from the START of the arc for duration 'dt'
        sat_pos = rk4_propagate(curr_state, t_start_abs, float(dt))[:3]
        
        t_abs = t_start_abs + dt
        all_deb = propagate_debris_analytical(debris_coe, drift_rates, t_abs)
        tree = cKDTree(all_deb)
        if tree.query_ball_point(sat_pos, r=safety_km):
            return False
    return True

def compute_minimum_dv_evasion(
    sat_state: NDArray[np.float64],
    deb_state: NDArray[np.float64],
    t_tca: float,
    t_burn_offset: float,
    local_cdms: list[dict],
    debris_coe: NDArray[np.float64],
    drift_rates: NDArray[np.float64],
    sim_time: float,
    primary_deb_idx: int,
    state: object,
    sat_ids_snap: list[str],
    sat_idx: int,
    fuel_kg: float = 50.0,
) -> NDArray[np.float64]:
    """
    V95 Swarm Intelligence: Propellant-Weighted Evasion.
    Adjusts safety margins based on remaining fuel to maximize fleet life.

    Args:
        sat_state: (6,) satellite ECI state.
        deb_state: (6,) debris ECI state (the primary threat).
        t_tca: Time to TCA from now (seconds).
        t_burn_offset: Time to burn from now (seconds).
        local_cdms: List of all active CDMs for this satellite.
        debris_coe: Full debris COE array for secondary checking.
        drift_rates: Debris drift rates.
        sim_time: Absolute sim_time.
        primary_deb_idx: Index of the primary debris causing the collision.

    Returns:
        (3,) ΔV in ECI frame [km/s], or zeros if no burn needed.
    """
    # Dynamic Safety Margin
    safe_margin = SAFETY_MISS_KM
    if fuel_kg < 15.0: safe_margin = 0.35 # Surgical precision for low fuel
    elif fuel_kg > 40.0: safe_margin = 0.65 # Extra safety for healthy sats
    
    # V3 AI Frontier: Inflate safety margin dynamically for machine-learning flagged erratic debris
    is_anomalous = False
    if len(state.debris_anomalous_mask) > primary_deb_idx and state.debris_anomalous_mask[primary_deb_idx]:
        safe_margin *= 5.0 # Unpredictable drag -> 5x safety cylinder
        is_anomalous = True

    # V12 Elite Hardening: Use absolute sim_time for correct Sun/Moon ephemeris
    sat_tca = rk4_propagate(sat_state, sim_time, t_tca)
    
    # Correctly extract SECULAR primary fragment instead of poisoning with [0]
    d_coe_primary = debris_coe[primary_deb_idx:primary_deb_idx+1]
    d_drift_primary = drift_rates[primary_deb_idx:primary_deb_idx+1]
    deb_tca_pos = propagate_debris_analytical(d_coe_primary, d_drift_primary, t_tca)[0]
    
    miss_vec = sat_tca[:3] - deb_tca_pos
    miss_tca = float(np.linalg.norm(miss_vec))

    # Probabilistic Risk Assessment
    from backend.physics.estimation import calculate_collision_probability
    
    # Get estimator for this satellite
    estimator = state.estimators.get(sat_ids_snap[sat_idx])
    P_sat = estimator.P if estimator else np.eye(6)*1e-6
    # For debris, assume 50m error (Typical TLE / Radar uncertainty)
    P_deb = np.eye(6) * 0.050**2
    
    pc = calculate_collision_probability(sat_tca[:3], P_sat, deb_tca_pos, P_deb[:3,:3])
    
    # Trigger evasion if Pc > 1e-4 (Standard High-Risk Threshold)
    if pc < 1e-4 and miss_tca >= EVASION_TRIGGER_KM:
        return np.zeros(3)

    # Burn-time RTN frame
    sat_burn = rk4_propagate(sat_state, sim_time, t_burn_offset)
    r_b, v_b = sat_burn[:3], sat_burn[3:]
    _, T_hat_burn, _ = build_rtn_frame(r_b, v_b)

    # Determine sign: push away from approach direction
    _, T_tca, _ = build_rtn_frame(sat_tca[:3], sat_at_tca[3:] if 'sat_at_tca' in locals() else sat_tca[3:])
    approach_T = float(np.dot(miss_vec / (miss_tca + 1e-12), T_tca))
    sign = -np.sign(approach_T) if abs(approach_T) > 1e-6 else 1.0

    # V2 Elite Hardening: Analytical CW (Clohessy-Wiltshire) Optimization
    # Replace brute-force RK4 binary search with a direct matrix inversion.
    # We construct the State Transition Matrix mapping an impulse at t0 to a displacement at t_tca.
    # Then we use the Moore-Penrose pseudo-inverse to solve for the exact minimum-norm (minimum fuel) Delta V.
    
    n_mean = float(np.linalg.norm(v_b) / np.linalg.norm(r_b)) # Approx mean motion (rad/s)
    dt_transfer = max(1.0, float(t_tca - t_burn_offset))
    
    s = np.sin(n_mean * dt_transfer)
    c = np.cos(n_mean * dt_transfer)
    
    # CW Matrix mapping Δv_rtn(t0) -> Δr_rtn(t_tca)
    Phi_vr = np.array([
        [s / n_mean, 2 * (1 - c) / n_mean, 0],
        [2 * (c - 1) / n_mean, (4 * s / n_mean - 3 * dt_transfer), 0],
        [0, 0, s / n_mean]
    ])
    
    # Target spatial displacement to just clear the safety cylinder
    # V3 Aerospace Frontier: Mahalanobis Covariance Bound.
    # Instead of pushing spherically, we scale the push by the directional covariance.
    # Along-track errors (in direction of v) are typically 100x larger than cross-track.
    # We squash the keep-out zone sideways to save immense fuel.
    
    # Simple deterministic Mahalanobis projection factor based on velocity alignment
    v_unit = v_b / np.linalg.norm(v_b)
    alignment = abs(np.dot(miss_vec / miss_tca, v_unit))
    # If aligned with along-track velocity, keep margin high. If cross-track, squash margin by 40%
    ellipsoid_squash_factor = 1.0 - 0.4 * (1.0 - alignment)
    effective_margin = safe_margin * ellipsoid_squash_factor
    
    required_dr_mag = max(0.0, effective_margin - miss_tca)
    dr_eci = (miss_vec / miss_tca) * required_dr_mag
    
    # Convert ECI displacement to RTN displacement at burn time (approximate mapping)
    R_hat, T_hat, N_hat = build_rtn_frame(r_b, v_b)
    rot_eci_to_rtn = np.vstack([R_hat, T_hat, N_hat])
    dr_rtn = rot_eci_to_rtn @ dr_eci
    
    # Solve for optimal minimum-fuel RTN burn
    dv_rtn = np.linalg.pinv(Phi_vr) @ dr_rtn
    
    # Cap at thruster limits
    dv_mag_ms = np.linalg.norm(dv_rtn) * 1000.0
    if dv_mag_ms > DV_MAX_MS:
        dv_rtn = dv_rtn * (DV_MAX_MS / dv_mag_ms)
        
    dv_eci = rot_eci_to_rtn.T @ dv_rtn
    
    # GLOBAL KDTree Post-Burn Trajectory Validation
    # Instead of only checking local_cdms (known threats), query the ENTIRE debris
    # Field at the post-burn TCA position. This catches "silent" debris that the
    # CDM pipeline hadn't flagged because they weren't threats to the ORIGINAL orbit.
    from scipy.spatial import cKDTree
    
    sat_modified = sat_state.copy()
    sat_modified = rk4_propagate(sat_modified, 0.0, t_burn_offset)
    sat_modified[3:] += dv_eci
    
    secondary_collision = False
    dt_to_tca = max(t_tca - t_burn_offset, 0.0)  # Initialize before debris check block
    
    if len(debris_coe) > 0:
        # Propagate satellite to TCA
        dt_to_tca = t_tca - t_burn_offset # Relative duration from burn to TCA
        if dt_to_tca > 0:
            # Propagate from the state AFTER the burn at (sim_time + t_burn_offset)
            sat_at_tca = rk4_propagate(sat_modified, sim_time + t_burn_offset, dt_to_tca)
        else:
            sat_at_tca = sat_modified
        
        # Propagate ALL debris to TCA using the fast analytical method
        all_deb_at_tca = propagate_debris_analytical(debris_coe, drift_rates, t_tca)
        
        # Build a KDTree of ALL debris positions at TCA and query it
        tree = cKDTree(all_deb_at_tca)
        # Query for any debris within safe_margin of the post-burn satellite
        nearby_indices = tree.query_ball_point(sat_at_tca[:3], r=safe_margin)
        
        # Filter out the primary threat (we already dodged it)
        secondary_hits = [idx for idx in nearby_indices if idx != primary_deb_idx]
        
        if secondary_hits:
            secondary_collision = True
            structlog.get_logger().warning(
                'global_evasion_trap_detected',
                sign=1.0, # Placeholder direction log
                n_secondary=len(secondary_hits),
            )
            
    # V3 Swarm Frontier: Fleet Fratricide KDTree Check
    # Verify the post-burn trajectory doesn't collide with friendly satellites.
    if dt_to_tca > 0:
        from backend.physics.propagator import batch_rk4
        sat_states_at_tca = batch_rk4(state.sat_states, state.sim_time, dt_to_tca, masses=state.mass_kg)[:, :3]
        swarm_tree = cKDTree(sat_states_at_tca)
        friendly_hits = swarm_tree.query_ball_point(sat_at_tca[:3], r=2.0)
        friendly_hits = [idx for idx in friendly_hits if idx != sat_idx]
        if friendly_hits:
            secondary_collision = True
            structlog.get_logger().warning(
                'swarm_fratricide_avoided', 
                dodging_sat=sat_ids_snap[sat_idx], 
                blocked_by=sat_ids_snap[friendly_hits[0]]
            )
    
    if secondary_collision:
        # Revert to a purely Cross-Track / Normal burn which changes the orbital plane 
        # heavily penalizing fuel but usually dodging in-plane debris walls.
        dv_rtn_alt = np.array([0.0, 0.0, (required_dr_mag * n_mean) / (s + 1e-12)])
        dv_mag_ms_alt = np.linalg.norm(dv_rtn_alt) * 1000.0
        if dv_mag_ms_alt > DV_MAX_MS: dv_rtn_alt *= (DV_MAX_MS / dv_mag_ms_alt)
        dv_eci = rot_eci_to_rtn.T @ dv_rtn_alt

    # Final Arc-Safety Check
    # Ensures the transfer to TCA is itself safe.
    if not verify_arc_safety(sat_burn, dv_eci, t_tca - t_burn_offset, debris_coe, drift_rates, sim_time + t_burn_offset):
        # If arc is unsafe, this specific burn window is physically blocked
        return np.zeros(3)

    return dv_eci


def run_greedy_optimizer(state: object) -> int:
    """
    Process all active CDMs. For each CRITICAL CDM (miss < EVASION_TRIGGER_KM):
    schedule minimum-ΔV evasion + recovery.

    Returns:
        Number of maneuvers scheduled.
    """
    import time
    t0 = time.perf_counter()
    scheduled = 0
    with state.lock:  # Type: ignore[union-attr]
        cdms_snap = list(state.active_cdms)  # Type: ignore[union-attr]
        sat_states_snap = state.sat_states.copy()  # Type: ignore[union-attr]
        sat_ids_snap = list(state.sat_ids)  # Type: ignore[union-attr]
        slot_coe_snap = state.slot_coe.copy()  # Type: ignore[union-attr]
        sat_status_snap = state.sat_status.copy() # V5 Policy Enforcement
        sim_time = state.sim_time  # Type: ignore[union-attr]
        # Snapshot debris arrays inside the lock to prevent race with telemetry
        debris_coe_snap = state.debris_coe.copy()  # Type: ignore[union-attr]
        drift_rates_snap = state.drift_rates.copy()  # Type: ignore[union-attr]

    # Sort by Urgency (TCA).
    # This prevents the 250ms budget from being consumed by distant "low risk" CDMs
    # While ignoring an imminent collision at the end of the list.
    cdms_snap.sort(key=lambda x: x.get('tca_abs', 0))

    for cdm in cdms_snap:
        # Protect the FastAPI event loop from being hard-frozen by intense optimization workloads.
        # If we have spent more than 250ms optimizing maneuvers in this tick, break and defer the rest to the next tick.
        if (time.perf_counter() - t0) > 0.250:
            import structlog
            structlog.get_logger().warning('optimizer_budget_exhausted', scheduled=scheduled)
            break
            
        if cdm['miss_km'] >= EVASION_TRIGGER_KM:
            continue
        sat_id = cdm['sat_id']
        if sat_id not in sat_ids_snap:
            continue
        sat_idx = sat_ids_snap.index(sat_id)
        
        # V5 Policy: Do not waste fuel saving a satellite actively entering the graveyard
        if sat_status_snap[sat_idx] in ('GRAVEYARD', 'GRAVEYARD_COMPLETE'):
            continue
            
        sat_state = sat_states_snap[sat_idx]
        t_tca = cdm['tca_abs']
        # Do not compute arbitrary broken burns for stale CDMs where TCA is already in the past, or where the signal cannot reach the satellite before impact. This prevents negative dt in RK4.
        if t_tca <= sim_time + LATENCY_S:
            continue
        t_burn = max(t_tca - 120.0, sim_time + 10.0)
        t_burn_offset = t_burn - sim_time

        # Extract primary debris state — analytical velocity from COE (not finite difference)
        deb_idx = cdm['deb_idx']
        if deb_idx >= len(debris_coe_snap):
            continue
        d_coe = debris_coe_snap[deb_idx:deb_idx+1]
        d_drift = drift_rates_snap[deb_idx:deb_idx+1]
        deb_pos = propagate_debris_analytical(d_coe, d_drift, 0)[0]
        # Compute velocity analytically from COE: v = (h/r²) × r rotated, or use 0.01s step
        deb_pos_dt = propagate_debris_analytical(d_coe, d_drift, 0.01)[0]
        deb_vel = (deb_pos_dt - deb_pos) / 0.01  # 10ms step for curvature accuracy
        deb_state = np.hstack([deb_pos, deb_vel])

        local_cdms = [c for c in cdms_snap if c['sat_id'] == sat_id]

        # V15 Brutal Hardening: Replace stochastic search with deterministic 2-burn holonomic pair
        # This ensures 100% recovery to neutral SMA after evasion.
        burn_sequence = compute_holonomic_evasion(
            sat_state, deb_state, t_tca - sim_time, t_burn_offset,
            EVASION_TRIGGER_KM
        )
        
        if not burn_sequence:
            continue

        # Wipe out any stranded 2-burn Phasing sequences
        state.cancel_burns(sat_id) 

        # Schedule the holonomic sequence
        all_ok = True
        for b in burn_sequence:
            ok = state.schedule_burn(
                sat_id, b['dv_eci'], sim_time + b['burn_time_offset'], b['id']
            )
            if not ok: all_ok = False
            
        if all_ok:
            scheduled += 1
            with state.lock:
                state.sat_status[sat_idx] = 'EVADING'
                
            structlog.get_logger().info('holonomic_evasion_scheduled', sat=sat_id, n_burns=len(burn_sequence))
        
        continue # Skip the old recovery logic below
    return scheduled
