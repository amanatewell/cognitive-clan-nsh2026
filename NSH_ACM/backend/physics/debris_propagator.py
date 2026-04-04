# Backend/physics/debris_propagator.py — Analytical J2 secular drift for 10k debris
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import MU, R_E, J2
from backend.physics.coordinates import batch_coe_to_eci_positions


def batch_precompute_drift_rates(
    debris_coe: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Precompute (RAAN_dot, omega_dot, M_dot) for all N debris objects.
    Call ONCE at startup or debris count change. Reuse for all propagation steps.

    Args:
        debris_coe: (N,6) COE array.

    Returns:
        (N,3) drift rates [RAAN_dot, omega_dot, M_dot] in rad/s.
    """
    a = np.maximum(debris_coe[:, 0], 1e-6)
    e = debris_coe[:, 1]
    i = debris_coe[:, 2]
    p = np.maximum(a * (1.0 - e**2), 1e-6)
    n = np.sqrt(MU / a**3)
    RE_p2 = (R_E / p) ** 2
    cos_i = np.cos(i)
    cos2_i = cos_i**2

    RAAN_dot = -1.5 * n * J2 * RE_p2 * cos_i
    omega_dot = 0.75 * n * J2 * RE_p2 * (5.0 * cos2_i - 1.0)
    M_dot_corr = 0.75 * n * J2 * RE_p2 * np.sqrt(1.0 - e**2) * (3.0 * cos2_i - 1.0)
    M_dot = n + M_dot_corr

    return np.stack([RAAN_dot, omega_dot, M_dot], axis=1)


def propagate_debris_analytical(
    coe0: NDArray[np.float64],
    drift_rates: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """
    Propagate N debris analytically for dt seconds.
    ~10k objects in <5ms via numpy broadcasting.

    Args:
        coe0: (N,6) initial COE array.
        drift_rates: (N,3) precomputed drift rates.
        dt: Propagation time in seconds.

    Returns:
        (N,3) ECI positions in km.
    """
    coe = coe0.copy()
    coe[:, 3] = (coe0[:, 3] + drift_rates[:, 0] * dt) % (2.0 * np.pi)  # RAAN
    coe[:, 4] = (coe0[:, 4] + drift_rates[:, 1] * dt) % (2.0 * np.pi)  # Omega
    coe[:, 5] = (coe0[:, 5] + drift_rates[:, 2] * dt) % (2.0 * np.pi)  # M

    # J2 Short-period osculating correction for alignment with RK4
    a = coe[:, 0]
    e = coe[:, 1]
    i_arr = coe[:, 2]
    M = coe[:, 5]

    E = M.copy()
    for _ in range(5):
        dE = (M - E + e * np.sin(E)) / (1.0 - e * np.cos(E))
        E = E + dE

    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0),
        np.sqrt(np.maximum(0.0, 1.0 - e)) * np.cos(E / 2.0)
    )

    p = a * (1.0 - e**2)
    dr = (J2 * R_E**2 / (2.0 * p)) * (np.sin(i_arr)**2) * np.cos(2.0 * nu)
    r_mean = a * (1.0 - e * np.cos(E))
    scale = (r_mean + dr) / r_mean
    
    # Clamp subterranean math so NaN poison does not leak
    # If the combined J2 scaling drives the semi-major axis below Earth's radius, hard-stop it
    scale = np.maximum(scale, (R_E + 1.0) / a)
    
    coe[:, 0] = a * scale  # Tricks the ECI batch converter into applying radial variation natively

    return batch_coe_to_eci_positions(coe)
