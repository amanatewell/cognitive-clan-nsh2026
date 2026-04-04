# Backend/physics/eol.py — Multi-burn de-orbit while-loop
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import MU, R_E, DV_MAX_MS, EOL_PERIGEE_KM, COOLDOWN_S
from backend.physics.maneuver import build_rtn_frame, rtn_to_eci
from backend.physics.propagator import rk4_propagate


def compute_perigee(state: NDArray[np.float64]) -> float:
    """
    Compute orbit perigee altitude from state vector.

    Args:
        state: (6,) ECI state [x,y,z,vx,vy,vz].

    Returns:
        Perigee altitude in km.
    """
    r, v = state[:3], state[3:]
    rn = np.linalg.norm(r)
    vn = np.linalg.norm(v)
    a = 1.0 / (2.0 / rn - vn**2 / MU)
    h = np.cross(r, v)
    e = max(np.sqrt(max(0.0, 1.0 - np.linalg.norm(h) ** 2 / (MU * a))), 0.0)
    return float(a * (1.0 - e) - R_E)


def time_to_apogee(state: NDArray[np.float64]) -> float:
    """
    Time from current position to next apogee.

    Args:
        state: (6,) ECI state.

    Returns:
        Time to apogee in seconds.
    """
    r, v = state[:3], state[3:]
    rn = np.linalg.norm(r)
    vn = np.linalg.norm(v)
    a = 1.0 / (2.0 / rn - vn**2 / MU)
    h = np.cross(r, v)
    e_mag = max(np.sqrt(max(0.0, 1.0 - np.linalg.norm(h) ** 2 / (MU * a))), 0.0)
    
    # Circular Eccentricity Anomaly
    # For e ~= 0, the eccentricity vector is completely bounded by floating point noise.
    # We bypass calculating meaningless/random True Anomalies to instantly insert circular constellations.
    if e_mag < 1e-4:
        return 0.0
        
    e_vec = np.cross(v, h) / MU - r / rn
    nu = np.arccos(np.clip(np.dot(e_vec / (e_mag + 1e-12), r / rn), -1.0, 1.0))
    if np.dot(r, v) < 0:
        nu = 2.0 * np.pi - nu
    E = 2.0 * np.arctan2(
        np.sqrt(max(0.0, 1.0 - e_mag)) * np.sin(nu / 2.0),
        np.sqrt(1.0 + e_mag) * np.cos(nu / 2.0),
    )
    M = E - e_mag * np.sin(E)
    dM = (np.pi - M) % (2.0 * np.pi)
    T = 2.0 * np.pi * np.sqrt(a**3 / MU)
    return float(dM / (2.0 * np.pi) * T)


def generate_eol_burns(
    sat_state: NDArray[np.float64],
    sim_time: float,
    mass_kg: float,
    fuel_kg: float,
    max_burns: int = 15,
) -> list[dict]:
    """
    While-loop: 15 m/s retrograde burns at each apogee until perigee ≤ 200km.

    Args:
        sat_state: (6,) satellite ECI state.
        sim_time: Current simulation time.
        max_burns: Maximum number of burns to schedule.

    Returns:
        List of burn dictionaries.
    """
    burns: list[dict] = []
    state = sat_state.copy()
    
    # Track relative timestamps to allow state chaining
    last_eval_time = sim_time  
    t_cursor = sim_time + 10.0

    curr_mass = mass_kg
    curr_fuel = fuel_kg
    
    from backend.config import ISP, g0

    while compute_perigee(state) > EOL_PERIGEE_KM and len(burns) < max_burns:
        if curr_fuel <= 1e-6:
            break
            
        t_apo = time_to_apogee(state)
        t_burn_abs = t_cursor + t_apo
        
        # Propagate from the CURRENT state over the delta duration
        state_at_burn = rk4_propagate(state, last_eval_time, t_burn_abs - last_eval_time)
        r_b, v_b = state_at_burn[:3], state_at_burn[3:]
        _, T_hat, _ = build_rtn_frame(r_b, v_b)
        
        dv_ms = DV_MAX_MS
        dm = curr_mass * (1.0 - np.exp(-dv_ms / (ISP * g0)))
        
        # Do not over-schedule burns beyond physical fuel capacity
        if dm > curr_fuel:
            # Reverse Tsiolkovsky to find maximum allowable Delta-V for the final dregs of fuel
            dv_ms = -ISP * g0 * np.log(1.0 - curr_fuel / curr_mass)
            dm = curr_fuel
            
        dv_eci = -(dv_ms / 1000.0) * T_hat  # Retrograde
        
        burns.append({
            'burn_id': f'EOL_BURN_{len(burns) + 1}',
            'burn_time': t_burn_abs,
            'dv_eci': dv_eci,
            'dv_ms': dv_ms,
        })
        state = state_at_burn.copy()
        state[3:] += dv_eci
        last_eval_time = t_burn_abs
        t_cursor = t_burn_abs + COOLDOWN_S
        
        curr_mass -= dm
        curr_fuel -= dm
        
        if compute_perigee(state) <= EOL_PERIGEE_KM or dm < 1e-6:
            break

    return burns
