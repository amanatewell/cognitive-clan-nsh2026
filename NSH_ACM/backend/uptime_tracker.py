# Backend/uptime_tracker.py
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import BOX_KM, LAMBDA, MU
from backend.physics.coordinates import batch_coe_to_eci_positions
from backend.physics.debris_propagator import batch_precompute_drift_rates


def update_uptime(
    sat_states: NDArray[np.float64],
    slot_coe: NDArray[np.float64],
    uptime_score: NDArray[np.float64],
    dt: float,
    sim_time: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """
    Update uptime scores for all 55 satellites.
    score_rate = exp(-λ * d_excess) where d_excess = dist_from_slot - 10km.

    Args:
        sat_states: (N,6) current satellite states.
        slot_coe: (N,7) nominal slot COE [a,e,i,Ω,ω,M0,t0].
        uptime_score: (N,) current uptime scores.
        dt: Time step in seconds.
        sim_time: Current simulation time.

    Returns:
        (N,) updated uptime scores.
    """
    # Advance Mean Anomaly AND Precess Node/Perigee via J2 secular drift
    
    coe_now = slot_coe[:, :6].copy()
    drift_rates = batch_precompute_drift_rates(coe_now)
    dt_sec = sim_time - slot_coe[:, 6]
    
    coe_now[:, 3] = (coe_now[:, 3] + drift_rates[:, 0] * dt_sec) % (2.0 * np.pi)
    coe_now[:, 4] = (coe_now[:, 4] + drift_rates[:, 1] * dt_sec) % (2.0 * np.pi)
    coe_now[:, 5] = (coe_now[:, 5] + drift_rates[:, 2] * dt_sec) % (2.0 * np.pi)

    slot_pos = batch_coe_to_eci_positions(coe_now)
    d = np.linalg.norm(sat_states[:, :3] - slot_pos, axis=1)
    
    # strictly cumulative exponential decay based on distance-weighted penalty (PS 7.2)
    d_excess = np.maximum(0, d - BOX_KM)
    
    # S_new = S_old * exp(-LAMBDA * d_excess * dt)
    # V16.2 Elite Hardening: Normalized decay constant for per-second application
    # Note: LAMBDA = 0.05117 in config.py is usually km^-1 hr^-1 (NSH 2026 standard)
    # So we divide by 3600 for per-second decay.
    decay_rate_per_sec = (LAMBDA / 3600.0)
    decay_factor = np.exp(-decay_rate_per_sec * d_excess * dt)
    new_score = uptime_score * decay_factor
    
    # Return boolean mask for outage tracking (any deviation > BOX_KM)
    out_mask = d > BOX_KM
    return new_score, out_mask
