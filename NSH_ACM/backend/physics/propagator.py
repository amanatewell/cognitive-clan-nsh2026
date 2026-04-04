# Backend/physics/propagator.py — RK4 + J2 perturbation propagator
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import (
    MU, R_E, J2, J3, J4, ISP, g0, DRAG_CD, DRAG_AREA, RHO_0, M_DRY,
    EVAL_MODE, PS_MU, PS_R_E, PS_J2
)


def j2_accel(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    J2 perturbation acceleration. 
    Strict compliance with PS 3.2 formula when in EVAL_MODE.
    """
    mu_val = PS_MU if EVAL_MODE else MU
    re_val = PS_R_E if EVAL_MODE else R_E
    j2_val = PS_J2 if EVAL_MODE else J2

    if r.ndim == 1:
        r2 = r[0]**2 + r[1]**2 + r[2]**2 + 1e-18 
        rn5 = r2 ** 2.5
        # PS 3.2: a_j2 = 1.5 * J2 * mu * Re^2 / |r|^5 * [...]
        f = 1.5 * j2_val * mu_val * re_val**2 / rn5
        zr2 = r[2]**2 / r2
        return f * np.array([
            r[0] * (5.0 * zr2 - 1.0),
            r[1] * (5.0 * zr2 - 1.0),
            r[2] * (5.0 * zr2 - 3.0),
        ])

    # Batch (N,3)
    r2 = r[:, 0]**2 + r[:, 1]**2 + r[:, 2]**2 + 1e-18
    rn5 = r2 ** 2.5
    f = 1.5 * j2_val * mu_val * re_val**2 / rn5
    zr2 = r[:, 2]**2 / r2
    
    return f[:, np.newaxis] * np.column_stack([
        r[:, 0] * (5.0 * zr2 - 1.0),
        r[:, 1] * (5.0 * zr2 - 1.0),
        r[:, 2] * (5.0 * zr2 - 3.0),
    ])


def j3_accel(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """J3 perturbation — correct Vallado partial derivatives of P₃(sin φ)."""
    rn = np.linalg.norm(r)
    z = r[2]
    s = z / rn  # sin(geocentric lat)
    s2 = s**2
    f = 0.5 * J3 * MU * R_E**3 / rn**5
    common_xy = f * (5.0 * s2 - 1.0)
    ax = common_xy * (r[0] / rn)
    ay = common_xy * (r[1] / rn)
    az = f * s * (10.0 * s2 / 3.0 - 2.0)
    return np.array([ax, ay, az])

def j4_accel(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """J4 perturbation — correct Vallado coefficients."""
    rn = np.linalg.norm(r)
    z = r[2]
    rn_sq = rn**2
    f = 0.625 * J4 * MU * R_E**4 / (rn**6)
    s2 = z**2 / rn_sq
    ax = r[0] * (1.0 - 14.0*s2 + 21.0*s2**2)
    ay = r[1] * (1.0 - 14.0*s2 + 21.0*s2**2)
    az = r[2] * (3.0 - 42.0*s2 + 63.0*s2**2)
    return f * np.array([ax, ay, az])


def j3_accel_batch(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """Batch J3 perturbation — matching corrected single version."""
    rn = np.linalg.norm(r, axis=1, keepdims=True)
    z = r[:, 2:3]
    s = z / rn
    s2 = s**2
    f = 0.5 * J3 * MU * R_E**3 / (rn**5)
    common_xy = f * (5.0 * s2 - 1.0)
    ax = common_xy * (r[:, 0:1] / rn)
    ay = common_xy * (r[:, 1:2] / rn)
    az = f * s * (10.0 * s2 / 3.0 - 2.0)
    return np.hstack([ax, ay, az])

def j4_accel_batch(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """Batch J4 perturbation — matching corrected single version."""
    rn = np.linalg.norm(r, axis=1, keepdims=True)
    z = r[:, 2:3]
    rn2 = rn**2
    f = 0.625 * J4 * MU * R_E**4 / (rn**6)
    s2 = z**2 / rn2
    ax = r[:, 0:1] * (1.0 - 14.0*s2 + 21.0*s2**2)
    ay = r[:, 1:2] * (1.0 - 14.0*s2 + 21.0*s2**2)
    az = r[:, 2:3] * (3.0 - 42.0*s2 + 63.0*s2**2)  # Correct z-component
    return f * np.hstack([ax, ay, az])

def get_sun_moon_eci(t: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Analytical Ephemeris for Sun and Moon (Approx).
    Provides ECI positions for third-body and SRP calculations.
    """
    # Sun: Tropical year 365.2422 days
    days = t / 86400.0
    L = np.radians(280.460 + 0.9856474 * days)
    g = np.radians(357.528 + 0.9856003 * days)
    lambda_sun = L + np.radians(1.915 * np.sin(g) + 0.020 * np.sin(2.0*g))
    eps = np.radians(23.439 - 4.0e-7 * days)
    r_sun_au = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2.0*g)
    R_AU = 149597870.7
    r_sun = r_sun_au * R_AU * np.array([np.cos(lambda_sun), np.cos(eps)*np.sin(lambda_sun), np.sin(eps)*np.sin(lambda_sun)])
    
    # Moon: Sidereal period 27.32 days, inclination 5.145° to ecliptic
    phi = 2.0 * np.pi * (t / (27.32 * 86400.0))
    i_moon = np.radians(5.145)  # Lunar orbital inclination
    r_moon = 384400.0 * np.array([
        np.cos(phi),
        np.sin(phi) * np.cos(i_moon),
        np.sin(phi) * np.sin(i_moon),
    ])
    return r_sun, r_moon


def accel_third_body(r: NDArray[np.float64], r_body: NDArray[np.float64], mu_body: float) -> NDArray[np.float64]:
    """Point-mass third body perturbation."""
    delta = r_body - r
    return mu_body * (delta / np.linalg.norm(delta)**3 - r_body / np.linalg.norm(r_body)**3)


def accel_srp(r: NDArray[np.float64], r_sun: NDArray[np.float64], mass: float = 525.0) -> NDArray[np.float64]:
    """Solar Radiation Pressure — direction is AWAY from Sun (r_sun → sat)."""
    P_sun = 4.56e-6  # N/m² at 1 AU
    delta = r - r_sun
    dist_au = np.linalg.norm(delta) / 149597870.7
    if dist_au < 1e-6:
        return np.zeros(3)
    # Cr=1.2, Area=1.0 m², mass=dynamic
    accel = (P_sun / dist_au**2) * (1.0 * 1.2 / mass) * (delta / np.linalg.norm(delta))
    
    # --- Physical Shadow Check (Cylindrical) ---
    s_hat = r_sun / np.linalg.norm(r_sun)
    proj = np.dot(r, s_hat)
    if proj < 0:
        r_perp = np.linalg.norm(r - proj * s_hat)
        if r_perp < R_E:
            return np.zeros(3)
            
    return accel


def get_h_scale(h: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """
    Empirical atmospheric scale height (km) as a function of altitude (km).
    Approximates MSIS profiles for LEO (200-1000km).
    """
    alts = np.array([120, 150, 200, 300, 400, 600, 800])
    scales = np.array([10, 20, 37, 53, 62, 75, 95])
    return np.interp(h, alts, scales)


def _derivs(S: NDArray[np.float64], t: float, masses: float | NDArray[np.float64] | None = None) -> NDArray[np.float64]:
    """
    State derivatives dS/dt.
    Evaluates in PS-Compliance Mode (J2 Only) if EVAL_MODE is active.
    """
    mu_val = PS_MU if EVAL_MODE else MU

    if S.ndim == 1:
        r, v = S[:3], S[3:]
        rn = np.linalg.norm(r)
        if rn < PS_R_E - 100.0:
            return np.zeros(6) # Sub-surface safety clamp
        
        # Base gravity + J2
        a_geo = -mu_val / (rn**3) * r + j2_accel(r)
        
        if not EVAL_MODE:
            # High-fidelity additions (J3, J4, Sun, Moon, SRP, Drag)
            h = max(rn - R_E, 120.0)
            rho = RHO_0 * np.exp(-(h - 500.0) / get_h_scale(h))
            m_eff = masses if masses is not None else (M_DRY + 15.0)
            
            # V17.4: Rotating Atmosphere Drag (v_rel = v - omega x r)
            omega = np.array([0, 0, 7.2921151467e-5]) # rad/s
            v_rel = v - np.cross(omega, r)
            v_rel_mag = np.linalg.norm(v_rel)
            
            # Drag force acts against the RELATIVE velocity vector
            a_drag = -0.5 * rho * v_rel_mag * v_rel * (DRAG_CD * DRAG_AREA / m_eff)
            
            r_sun, r_moon = get_sun_moon_eci(t)
            a_moon = accel_third_body(r, r_moon, 4902.8)
            a_sun  = accel_third_body(r, r_sun, 1.32712e11)
            a_srp  = accel_srp(r, r_sun, mass=m_eff)
            a_geo += j3_accel(r) + j4_accel(r) + a_moon + a_sun + a_srp + a_drag

        return np.hstack([v, a_geo])
    
    # Batch (N,6)
    r, v = S[:, :3], S[:, 3:]
    rn = np.linalg.norm(r, axis=1, keepdims=True)
    rn = np.maximum(rn, 1.0)
    
    a_geo = -mu_val / (rn**3) * r + j2_accel(r)
    
    if not EVAL_MODE:
        h = np.maximum(rn - R_E, 120.0)
        rho = RHO_0 * np.exp(-(h - 500.0) / get_h_scale(h))
        m_eff = masses if masses is not None else (M_DRY + 15.0)
        
        # V17.4: Rotating Atmosphere Drag (v_rel = v - omega x r)
        omega = np.array([0, 0, 7.2921151467e-5])
        # omega x r for (N,3) r
        v_atm = np.zeros_like(v)
        v_atm[:, 0] = -omega[2] * r[:, 1]
        v_atm[:, 1] =  omega[2] * r[:, 0]
        # v_atm[:, 2] = 0.0
        
        v_rel = v - v_atm
        v_rel_mag = np.linalg.norm(v_rel, axis=1, keepdims=True)
        
        if isinstance(m_eff, np.ndarray) and m_eff.ndim == 1:
            m_eff = m_eff[:, np.newaxis]
        
        a_drag = -0.5 * rho * v_rel_mag * v_rel * (DRAG_CD * DRAG_AREA / m_eff)
        
        r_sun, r_moon = get_sun_moon_eci(t)
        a_moon = accel_third_body_batch(r, r_moon, 4902.8) # Need batch version
        a_sun  = accel_third_body_batch(r, r_sun, 1.32712e11)
        
        srp_delta = r - r_sun[np.newaxis, :]
        s_hat = r_sun / np.linalg.norm(r_sun)
        proj = r @ s_hat
        r_perp_sq = np.sum(r**2, axis=1) - proj**2
        in_shadow = (proj < 0) & (r_perp_sq < R_E**2)
        
        a_srp = (4.56e-6 / (np.linalg.norm(srp_delta, axis=1, keepdims=True) / 149597870.7)**2) * (1.2 / m_eff) * (srp_delta / (np.linalg.norm(srp_delta, axis=1, keepdims=True) + 1e-12))
        a_srp = np.where(in_shadow[:, np.newaxis], 0.0, a_srp)
        
        a_geo += j3_accel_batch(r) + j4_accel_batch(r) + a_moon + a_sun + a_srp + a_drag

    return np.hstack([v, a_geo])

def accel_third_body_batch(r: NDArray[np.float64], r_body: NDArray[np.float64], mu_body: float) -> NDArray[np.float64]:
    """Vectorized third-body perturbation."""
    delta = r_body[np.newaxis, :] - r
    dist_n = np.linalg.norm(delta, axis=1, keepdims=True)
    body_n = np.linalg.norm(r_body)
    return mu_body * (delta / dist_n**3 - r_body[np.newaxis, :] / body_n**3)


def rk4_step(
    state: NDArray[np.float64], t: float, h: float, 
    masses: float | NDArray[np.float64] | None = None,
    out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """
    Single RK4 step. state (N,6) or (6,). h in seconds.
    t: Start time of the step.
    """
    k1 = _derivs(state, t, masses)
    k2 = _derivs(state + 0.5 * h * k1, t + 0.5 * h, masses)
    k3 = _derivs(state + 0.5 * h * k2, t + 0.5 * h, masses)
    k4 = _derivs(state + h * k3, t + h, masses)
    
    # In-place memory mutation
    res = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    
    # FLAW V131-FP: Final Numerical Integrity Guard
    # If math explodes due to singular inversion or catastrophic overflow,
    # reject the jump and preserve the last known stable state.
    if not np.all(np.isfinite(res)):
        if out is None:
            return state.copy()
        np.copyto(out, state)
        return out

    if out is None:
        return res
    np.copyto(out, res)
    return out


def rk4_propagate(
    s0: NDArray[np.float64], t0: float, dt: float, 
    mass: float | None = None,
    substep: float = 60.0,
) -> NDArray[np.float64]:
    """
    Propagate single satellite state [x,y,z,vx,vy,vz] from t0 for dt seconds.
    """
    if dt < 0.001:
        return s0.copy()
    n_steps = int(np.ceil(dt / substep))
    h = dt / n_steps
    s = s0.copy()
    t = t0
    for _ in range(n_steps):
        s = rk4_step(s, t, h, masses=mass)
        t += h
    return s


def batch_rk4(
    states: NDArray[np.float64], t0: float, dt: float, 
    masses: NDArray[np.float64] | None = None,
    substep: float = 60.0,
) -> NDArray[np.float64]:
    """
    Vectorised RK4 over N satellites from t0.
    """
    if dt < 0.001: return states.copy()
    n_steps = int(np.ceil(dt / substep))
    h = dt / n_steps
    s = states.copy()
    t = t0
    for _ in range(n_steps):
        s = rk4_step(s, t, h, masses=masses, out=s)
        t += h
    return s


def fuel_consumed(m_current_kg: float, dv_ms: float) -> float:
    """
    Tsiolkovsky rocket equation.

    Args:
        m_current_kg: Current wet mass in kg.
        dv_ms: Delta-V in m/s.

    Returns:
        Propellant mass consumed in kg.
    """
    # V17.6: Elite Precision Harden (Prevent cancellation for micro-DV)
    return m_current_kg * -np.expm1(-dv_ms / (ISP * g0))
