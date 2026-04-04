# Backend/physics/lambert.py — Universal Variables Lambert Solver
# Rewritten from scratch by J5 (Weber) — all NameErrors eliminated
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import MU


def solve_lambert(
    r1: NDArray[np.float64],
    r2: NDArray[np.float64],
    dt: float,
    mu: float = MU,
    prograde: bool = True,
    max_iter: int = 100,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Solve Lambert's problem using Universal Variables (Bate, Mueller, White).

    Args:
        r1: (3,) initial position vector [km].
        r2: (3,) final position vector [km].
        dt: Transfer time [seconds].
        mu: Gravitational parameter [km³/s²].
        prograde: If True, use the shorter (prograde) arc.
        max_iter: Max bisection iterations.

    Returns:
        (v1, v2): Departure and arrival velocity vectors [km/s].
    """
    if dt <= 0:
        return np.zeros(3), np.zeros(3)

    r1_mag = float(np.linalg.norm(r1))
    r2_mag = float(np.linalg.norm(r2))

    if r1_mag < 1e-6 or r2_mag < 1e-6:
        return np.zeros(3), np.zeros(3)

    cos_dnu = float(np.clip(np.dot(r1, r2) / (r1_mag * r2_mag), -1.0, 1.0))

    # Determine transfer angle from orbital plane orientation
    cross = np.cross(r1, r2)
    if prograde:
        dnu = np.arccos(cos_dnu) if cross[2] >= 0 else 2.0 * np.pi - np.arccos(cos_dnu)
    else:
        dnu = np.arccos(cos_dnu) if cross[2] < 0 else 2.0 * np.pi - np.arccos(cos_dnu)

    sin_dnu = np.sin(dnu)
    # Guard against degenerate (anti-parallel) geometry
    if abs(sin_dnu) < 1e-12:
        return np.zeros(3), np.zeros(3)

    A = sin_dnu * np.sqrt(r1_mag * r2_mag / (1.0 - cos_dnu))

    if abs(A) < 1e-12:
        return np.zeros(3), np.zeros(3)

    # --- Stumpff functions ---
    def stumpff_c2(psi: float) -> float:
        if psi > 1e-6:
            sp = np.sqrt(psi)
            return (1.0 - np.cos(sp)) / psi
        elif psi < -1e-6:
            sp = np.sqrt(-psi)
            return (1.0 - np.cosh(sp)) / psi
        else:
            return 1.0 / 2.0

    def stumpff_c3(psi: float) -> float:
        if psi > 1e-6:
            sp = np.sqrt(psi)
            return (sp - np.sin(sp)) / (psi * sp)
        elif psi < -1e-6:
            sp = np.sqrt(-psi)
            return (np.sinh(sp) - sp) / ((-psi) * sp)
        else:
            return 1.0 / 6.0

    # --- Bisection solver for ψ ---
    psi = 0.0
    psi_up = 4.0 * np.pi ** 2
    psi_low = -4.0 * np.pi

    for _ in range(max_iter):
        c2 = stumpff_c2(psi)
        c3 = stumpff_c3(psi)

        y = r1_mag + r2_mag + A * (psi * c3 - 1.0) / np.sqrt(max(c2, 1e-12))

        if A > 0 and y < 0:
            # Adjust lower bound to avoid negative y
            psi_low = psi
            psi = (psi + psi_up) / 2.0
            continue

        chi = np.sqrt(max(y / max(c2, 1e-12), 0.0))
        dt_new = (chi ** 3 * c3 + A * np.sqrt(max(y, 0.0))) / np.sqrt(mu)

        if abs(dt - dt_new) < 1e-6:
            break

        if dt_new < dt:
            psi_low = psi
        else:
            psi_up = psi

        psi = (psi_up + psi_low) / 2.0

    # --- Lagrange coefficients ---
    c2 = stumpff_c2(psi)
    c3 = stumpff_c3(psi)
    y = r1_mag + r2_mag + A * (psi * c3 - 1.0) / np.sqrt(max(c2, 1e-12))

    f = 1.0 - y / r1_mag
    g_val = A * np.sqrt(max(y / mu, 0.0))
    g_dot = 1.0 - y / r2_mag

    if abs(g_val) < 1e-12:
        return np.zeros(3), np.zeros(3)

    v1 = (r2 - f * r1) / g_val
    v2 = (g_dot * r2 - r1) / g_val

    return v1, v2
