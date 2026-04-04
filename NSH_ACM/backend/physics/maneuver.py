# Backend/physics/maneuver.py — RTN evasion at BURN TIME (not TCA)
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import MU, DV_MAX_MS
from backend.physics.propagator import rk4_propagate


def build_rtn_frame(
    r: NDArray[np.float64], v: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Build RTN (Radial-Transverse-Normal) unit vectors from position/velocity.

    Returns:
        (R_hat, T_hat, N_hat) unit vectors.
    """
    r_norm = np.linalg.norm(r)
    # Prevent Divide-By-Zero NaN injection on perfectly zeroed coordinate maps
    if r_norm < 1e-12:
        R_hat = np.array([1.0, 0.0, 0.0])
    else:
        R_hat = r / r_norm
        
    N_hat = np.cross(r, v)
    n_norm = np.linalg.norm(N_hat)
    # Prevent Divide-By-Zero NaN injection on perfectly parallel trajectories (e.g. zenith launches)
    if n_norm < 1e-12:
        N_hat = np.array([0.0, 0.0, 1.0])
    else:
        N_hat = N_hat / n_norm
        
    T_hat = np.cross(N_hat, R_hat)
    return R_hat, T_hat, N_hat


def rtn_to_eci(
    dv_rtn: NDArray[np.float64],
    r: NDArray[np.float64],
    v: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Convert ΔV from RTN frame to ECI frame at given position/velocity.

    Args:
        dv_rtn: (3,) ΔV in RTN frame [km/s].
        r: (3,) position in ECI [km].
        v: (3,) velocity in ECI [km/s].

    Returns:
        (3,) ΔV in ECI frame [km/s].
    """
    R_hat, T_hat, N_hat = build_rtn_frame(r, v)
    return dv_rtn[0] * R_hat + dv_rtn[1] * T_hat + dv_rtn[2] * N_hat


def compute_holonomic_evasion(
    sat_now: NDArray[np.float64],
    deb_now: NDArray[np.float64],
    t_tca: float,
    t_burn_offset: float,
    safety_margin: float = 0.5,
) -> list[dict]:
    """
    Holonomic 2-Burn Solver.
    
    Burn 1: Evasion at t_burn_offset.
    Burn 2: Phasing Recovery at t_burn_offset + T_orbit.
    
    This ensures that any change in semi-major axis (and thus period) 
    caused by the first burn is cancelled by the second, preventing
    secular slot-drift while maintaining the spatial displacement at TCA.
    """
    from backend.physics.coordinates import eci_to_coe
    from backend.physics.debris_propagator import batch_precompute_drift_rates, propagate_debris_analytical
    
    # 1. Predict state at TCA
    sat_tca = rk4_propagate(sat_now, 0.0, t_tca)
    d_coe = eci_to_coe(deb_now[:3], deb_now[3:])
    d_drift = batch_precompute_drift_rates(np.array([d_coe]))
    deb_tca_pos = propagate_debris_analytical(np.array([d_coe]), d_drift, t_tca)[0]
    
    miss_vec = sat_tca[:3] - deb_tca_pos
    miss_tca = float(np.linalg.norm(miss_vec))
    if miss_tca >= safety_margin:
        return []

    # 2. Compute required tangential impulse
    # Using Hill's / CW equations: dr_T ≈ 3 * dt * dv_T (approx)
    dt_transfer = max(t_tca - t_burn_offset, 10.0)
    deficit = safety_margin - miss_tca
    
    # dv_T_ms = (deficit / (3 * dt_transfer)) * 1000.0 (too small?)
    # NSH Practical: use 0.5m/s base impulse scaled by deficit
    dv_mag_ms = min(DV_MAX_MS * 0.5, max(1.0, deficit * 2.0))
    
    # Direction: push away from approaching debris in Transverse plane
    _, T_tca, _ = build_rtn_frame(sat_tca[:3], sat_tca[3:])
    approach_T = float(np.dot(miss_vec / (miss_tca + 1e-12), T_tca))
    sign = -np.sign(approach_T) if abs(approach_T) > 1e-6 else 1.0
    
    # 3. Construct ECI burns
    sat_burn1 = rk4_propagate(sat_now, 0.0, t_burn_offset)
    dv1_eci_mag = sign * dv_mag_ms / 1000.0
    dv_rtn = np.array([0.0, dv1_eci_mag, 0.0]) # km/s
    dv1_eci = rtn_to_eci(dv_rtn, sat_burn1[:3], sat_burn1[3:])
    
    # POST-BURN STATE for satellite 1
    sat1_post = sat_burn1.copy()
    sat1_post[3:6] += dv1_eci 
    
    # 4. Burn 2: Nullify SMA change exactly 1 orbit later
    # V17.3: Use J2-perturbed nodal period to find the recovery node
    a1 = eci_to_coe(sat1_post[:3], sat1_post[3:6])[0]
    # Secular J2 period correction: T_nodal = T_kepler * (1 - 1.5 * J2 * (Re/a)^2 * (4*cos(i)^2 - 1))
    i_rad = eci_to_coe(sat1_post[:3], sat1_post[3:6])[2]
    T_kepler = 2.0 * np.pi * np.sqrt(a1**3 / MU)
    T_nodal = T_kepler * (1.0 - 1.5 * 1.08263e-3 * (6378.137 / a1)**2 * (4.0 * np.cos(i_rad)**2 - 1.0))
    t_burn2 = t_burn_offset + T_nodal
    
    # Propagate the deviated satellite to the recovery node
    sat_burn2 = rk4_propagate(sat1_post, t_burn_offset, T_nodal)
    r2_mag = np.linalg.norm(sat_burn2[:3])
    v2_mag = np.linalg.norm(sat_burn2[3:6])
    
    # Re-calculate target velocity using the ORIGINAL nominal osculating SMA (a0)
    # Target: v = sqrt(mu * (2/r - 1/a0))
    a0 = eci_to_coe(sat_now[:3], sat_now[3:6])[0]
    v_target = np.sqrt(MU * (2.0 / r2_mag - 1.0 / a0))
    dv_mag2 = v_target - v2_mag
    
    # Apply purely in the Transverse direction at the recovery node
    _, T_burn2, _ = build_rtn_frame(sat_burn2[:3], sat_burn2[3:6])
    dv2_eci = dv_mag2 * T_burn2
    
    # 5. J2 Nodal Correction (V17.8 Elite)
    # Correct for secular nodal precession drift: dOm/dt
    # dOm = -1.5 * J2 * (Re/a)^2 * n * cos(i)
    n = np.sqrt(MU / a1**3)
    dOm_dt = -1.5 * 1.08263e-3 * (6378.137 / a1)**2 * n * np.cos(i_rad)
    node_drift = dOm_dt * T_nodal
    
    # Apply a subtle cross-track correction to Burn 2 to nullify this drift
    # This keeps the constellation planes perfectly aligned over 30+ days.
    _, _, N_burn2 = build_rtn_frame(sat_burn2[:3], sat_burn2[3:6])
    dv_nodal = (node_drift * a1 * n) / 1000.0 # Approximate km/s correction
    dv2_eci += dv_nodal * N_burn2

    return [
        {'dv_eci': dv1_eci, 'burn_time_offset': t_burn_offset, 'id': 'EVASION_H1'},
        {'dv_eci': dv2_eci, 'burn_time_offset': t_burn2, 'id': 'PHASING_H2'}
    ]
