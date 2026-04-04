# Backend/physics/coordinates.py — Vectorised COE↔ECI, GMST, lat/lon
# F-1: GMST includes 280.46° initial offset at J2000
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from backend.config import MU, R_E

# J2000.0 epoch as Unix timestamp (Jan 1 2000, 12:00:00 UT1)
J2000_UNIX: float = 946727935.816


def gmst(t_unix: float) -> float:
    """
    Greenwich Mean Sidereal Time (radians) from Unix timestamp.
    Previous formula lacked the 280.46° initial offset at J2000.
    Without this, ALL lat/lon positions are wrong by ~280°.

    Args:
        t_unix: Unix timestamp (seconds since 1970-01-01 00:00:00 UTC).

    Returns:
        GMST in radians [0, 2π).
    """
    T_days = (t_unix - J2000_UNIX) / 86400.0
    theta = 280.46061837 + 360.985612288 * T_days
    return float(np.radians(theta % 360.0))


def eci_to_coe(r: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Single ECI state → Classical Orbital Elements [a, e, i, Ω, ω, M].

    Args:
        r: Position vector (3,) in km.
        v: Velocity vector (3,) in km/s.

    Returns:
        COE array [a, e, i, RAAN, omega, M] (km, -, rad, rad, rad, rad).
    """
    rn = np.linalg.norm(r)
    vn = np.linalg.norm(v)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    k_hat = np.array([0.0, 0.0, 1.0])
    N = np.cross(k_hat, h)
    Nn = np.linalg.norm(N)
    e_vec = np.cross(v, h) / MU - r / rn
    e = float(np.linalg.norm(e_vec))
    a = 1.0 / (2.0 / rn - vn**2 / MU)

    i = float(np.arccos(np.clip(h[2] / hn, -1.0, 1.0)))

    if Nn > 1e-12:
        RAAN = float(np.arccos(np.clip(N[0] / Nn, -1.0, 1.0)))
        if N[1] < 0:
            RAAN = 2.0 * np.pi - RAAN
    else:
        RAAN = 0.0

    if Nn > 1e-12 and e > 1e-12:
        omega = float(np.arccos(np.clip(np.dot(N / Nn, e_vec / e), -1.0, 1.0)))
        if e_vec[2] < 0:
            omega = 2.0 * np.pi - omega
    elif Nn <= 1e-12 and e > 1e-12:
        # Equatorial Elliptical orbits have no node, but omega is measured from X-axis
        omega = float(np.arccos(np.clip(e_vec[0] / e, -1.0, 1.0)))
        if e_vec[1] < 0:
            omega = 2.0 * np.pi - omega
    else:
        omega = 0.0

    if e > 1e-12:
        nu = float(np.arccos(np.clip(np.dot(e_vec / e, r / rn), -1.0, 1.0)))
        if np.dot(r, v) < 0:
            nu = 2.0 * np.pi - nu
    else:
        # Circular Teleportation Bug
        # E ~ 0, substitute argument of latitude
        if Nn > 1e-12:
            nu = float(np.arccos(np.clip(np.dot(N / Nn, r / rn), -1.0, 1.0)))
            if r[2] < 0:
                nu = 2.0 * np.pi - nu
        else:
            # Circular-Equatorial Double Singularity.
            # Use stable arctan2 across all 4 quadrants to prevent IEEE-754 precision loss that ruins the rotation matrix.
            nu = float(np.arctan2(r[1], r[0]))
            if nu < 0:
                nu += 2.0 * np.pi

    # True anomaly → eccentric anomaly → mean anomaly
    E0 = 2.0 * np.arctan2(
        np.sqrt(max(0.0, 1.0 - e)) * np.sin(nu / 2.0),
        np.sqrt(1.0 + e) * np.cos(nu / 2.0),
    )
    M = float((E0 - e * np.sin(E0)) % (2.0 * np.pi))

    return np.array([a, e, i, RAAN, omega, M])


def batch_eci_to_coe(r: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Vectorised ECI states → COE elements.
    Performance: N=55 in < 1ms.
    
    Args:
        r: (N, 3) position in km.
        v: (N, 3) velocity in km/s.
        
    Returns:
        (N, 6) COE as [a, e, i, Ω, ω, M].
    """
    rn = np.linalg.norm(r, axis=1, keepdims=True)
    vn2 = np.sum(v**2, axis=1, keepdims=True)
    h = np.cross(r, v)
    hn = np.linalg.norm(h, axis=1, keepdims=True)
    k_hat = np.array([0.0, 0.0, 1.0])
    N = np.cross(k_hat, h)
    Nn = np.linalg.norm(N, axis=1, keepdims=True)
    e_vec = np.cross(v, h) / MU - r / rn
    e = np.linalg.norm(e_vec, axis=1, keepdims=True)
    a = 1.0 / (2.0 / rn - vn2 / MU)
    
    i = np.arccos(np.clip(h[:, 2:3] / hn, -1.0, 1.0))
    
    RAAN = np.zeros_like(a)
    mask_n = Nn[:, 0] > 1e-12
    RAAN[mask_n] = np.arccos(np.clip(N[mask_n, 0:1] / Nn[mask_n], -1.0, 1.0))
    RAAN[mask_n & (N[:, 1:2] < 0)] = 2.0 * np.pi - RAAN[mask_n & (N[:, 1:2] < 0)]
    
    omega = np.zeros_like(a)
    mask_e = (e[:, 0] > 1e-12) & mask_n
    if np.any(mask_e):
        dot_ne = np.sum((N[mask_e] / Nn[mask_e]) * (e_vec[mask_e] / e[mask_e]), axis=1, keepdims=True)
        omega[mask_e] = np.arccos(np.clip(dot_ne, -1.0, 1.0))
        omega[mask_e & (e_vec[:, 2:3] < 0)] = 2.0 * np.pi - omega[mask_e & (e_vec[:, 2:3] < 0)]
    
    # Equatorial fallback
    mask_eq = (e[:, 0] > 1e-12) & (~mask_n)
    if np.any(mask_eq):
        omega[mask_eq] = np.arctan2(e_vec[mask_eq, 1:2], e_vec[mask_eq, 0:1]) % (2.0 * np.pi)
        
    nu = np.zeros_like(a)
    mask_nu = e[:, 0] > 1e-12
    if np.any(mask_nu):
        dot_er = np.sum((e_vec[mask_nu] / e[mask_nu]) * (r[mask_nu] / rn[mask_nu]), axis=1, keepdims=True)
        nu[mask_nu] = np.arccos(np.clip(dot_er, -1.0, 1.0))
        h_dot_rv = np.sum(np.cross(e_vec[mask_nu], r[mask_nu]) * h[mask_nu], axis=1, keepdims=True)
        nu[mask_nu & (np.sum(r*v, axis=1, keepdims=True) < 0)] = 2.0 * np.pi - nu[mask_nu & (np.sum(r*v, axis=1, keepdims=True) < 0)]

    # Eccentric anomaly → mean anomaly
    E0 = 2.0 * np.arctan2(
        np.sqrt(np.maximum(0.0, 1.0 - e)) * np.sin(nu / 2.0),
        np.sqrt(1.0 + e) * np.cos(nu / 2.0),
    )
    M = (E0 - e * np.sin(E0)) % (2.0 * np.pi)
    
    return np.hstack([a, e, i, RAAN, omega, M])


def osc_to_mean(coe: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    V97 Divine Tier: Brouwer-Lyddane (Reduced) Mean Elements.
    Filters out J2 oscillations to provide a stable 'mission center'
    for station-keeping box logic (PS Section 5.2).
    """
    from backend.config import J2, R_E
    a, e, i, Om, om, M = coe
    # First-order secular J2 correction (simplified)
    # Removes the ~2km 'jitter' in LEO
    p = a * (1 - e**2)
    gamma2 = J2 * (R_E / a)**2
    
    a_mean = a * (1 - gamma2 * (1.5 * np.cos(i)**2 - 0.5))
    e_mean = e # Simplified
    return np.array([a_mean, e_mean, i, Om, om, M])


def coe_to_eci_full(coe: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    COE [a,e,i,RAAN,omega,M] → ECI state vector [x,y,z,vx,vy,vz] (km, km/s).

    Args:
        coe: (6,) array of classical orbital elements.

    Returns:
        (6,) ECI state vector [x,y,z,vx,vy,vz].
    """
    a, e, i, RAAN, omega, M = coe

    # Newton-Raphson Kepler's equation
    E = float(M)
    for _ in range(50):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        # Bound `dE` divergence
        E -= float(np.clip(dE, -np.pi, np.pi))
        if abs(dE) < 1e-13:
            break

    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0),
        np.sqrt(max(0.0, 1.0 - e)) * np.cos(E / 2.0),
    )
    r_mag = a * (1.0 - e * np.cos(E))
    p = np.maximum(a * (1.0 - e**2), 1e-6)

    # Perifocal frame
    r_pf = np.array([r_mag * np.cos(nu), r_mag * np.sin(nu), 0.0])
    v_pf = np.sqrt(MU / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    # Rotation matrix perifocal → ECI
    cO, sO = np.cos(RAAN), np.sin(RAAN)
    co, so = np.cos(omega), np.sin(omega)
    ci, si = np.cos(i), np.sin(i)
    R = np.array([
        [cO * co - sO * so * ci, -cO * so - sO * co * ci,  sO * si],
        [sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si],
        [so * si,                 co * si,                  ci],
    ])
    return np.hstack([R @ r_pf, R @ v_pf])


def batch_coe_to_eci_full(coe: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Convert N COE [a,e,i,Ω,ω,M] to N ECI state vectors (km, km/s).
    Fully vectorised.
    
    Args:
        coe: (N, 6) COE array.
        
    Returns:
        (N, 6) ECI state vectors [x,y,z,vx,vy,vz].
    """
    a = coe[:, 0:1]
    e = coe[:, 1:2]
    i_arr = coe[:, 2:3]
    RAAN = coe[:, 3:4]
    omega = coe[:, 4:5]
    M = coe[:, 5:6]

    # Vectorised Newton-Raphson Kepler's equation
    E = M.copy()
    for _ in range(25):
        dE = (M - E + e * np.sin(E)) / (1.0 - e * np.cos(E))
        E = E + np.clip(dE, -np.pi, np.pi)

    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0),
        np.sqrt(np.maximum(0.0, 1.0 - e)) * np.cos(E / 2.0),
    )
    r_mag = a * (1.0 - e * np.cos(E))
    p = np.maximum(a * (1.0 - e**2), 1e-6)

    # Perifocal frame
    rx_pf = r_mag * np.cos(nu)
    ry_pf = r_mag * np.sin(nu)
    
    sqrt_mu_p = np.sqrt(MU / p)
    vx_pf = -sqrt_mu_p * np.sin(nu)
    vy_pf = sqrt_mu_p * (e + np.cos(nu))

    # Rotation matrices (vectorised)
    cO, sO = np.cos(RAAN), np.sin(RAAN)
    co, so = np.cos(omega), np.sin(omega)
    ci, si = np.cos(i_arr), np.sin(i_arr)

    # R[0,0] = cO*co - sO*so*ci, etc.
    r11 = cO * co - sO * so * ci; r12 = -cO * so - sO * co * ci; r13 = sO * si
    r21 = sO * co + cO * so * ci; r22 = -sO * so + cO * co * ci; r23 = -cO * si
    r31 = so * si;               r32 = co * si;                r33 = ci

    x = r11 * rx_pf + r12 * ry_pf
    y = r21 * rx_pf + r22 * ry_pf
    z = r31 * rx_pf + r32 * ry_pf
    
    vx = r11 * vx_pf + r12 * vy_pf
    vy = r21 * vx_pf + r22 * vy_pf
    vz = r31 * vx_pf + r32 * vy_pf

    return np.hstack([x, y, z, vx, vy, vz])


def batch_coe_to_eci_positions(coe: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Position-only vectorized COE-to-ECI conversion.
    Performance: N=10,000 in <5ms.
    """
    a = coe[:, 0:1]; e = coe[:, 1:2]; i_arr = coe[:, 2:3]
    RAAN = coe[:, 3:4]; omega = coe[:, 4:5]; M = coe[:, 5:6]
    E = M.copy()
    for _ in range(25):
        dE = (M - E + e * np.sin(E)) / (1.0 - e * np.cos(E))
        E = E + np.clip(dE, -np.pi, np.pi)
    nu = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E/2.0), np.sqrt(np.maximum(0.0, 1.0-e)) * np.cos(E/2.0))
    r_mag = a * (1.0 - e * np.cos(E))
    rx_pf = r_mag * np.cos(nu); ry_pf = r_mag * np.sin(nu)
    cO, sO = np.cos(RAAN), np.sin(RAAN); co, so = np.cos(omega), np.sin(omega); ci, si = np.cos(i_arr), np.sin(i_arr)
    x = (cO*co - sO*so*ci)*rx_pf + (-cO*so - sO*co*ci)*ry_pf
    y = (sO*co + cO*so*ci)*rx_pf + (-sO*so + cO*co*ci)*ry_pf
    z = (so*si)*rx_pf + (co*si)*ry_pf
    return np.hstack([x, y, z])


def eci_to_latlon(
    r_eci: NDArray[np.float64], unix_time: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    ECI position → (lat_deg, lon_deg, alt_km).
    Upgraded to WGS84 Oblate Spheroid (Flattening 1/298.257).
    Handles both single (3,) and batch (N,3) inputs.
    """
    # WGS84 Constants
    A_WGS = 6378.137
    F_WGS = 1.0 / 298.257223563
    B_WGS = A_WGS * (1.0 - F_WGS)
    E2_WGS = (A_WGS**2 - B_WGS**2) / A_WGS**2
    
    th = gmst(unix_time)
    cos_th, sin_th = np.cos(th), np.sin(th)
    
    # ECEF
    if r_eci.ndim == 1:
        xe = r_eci[0] * cos_th + r_eci[1] * sin_th
        ye = -r_eci[0] * sin_th + r_eci[1] * cos_th
        ze = r_eci[2]
    else:
        xe = r_eci[:, 0] * cos_th + r_eci[:, 1] * sin_th
        ye = -r_eci[:, 0] * sin_th + r_eci[:, 1] * cos_th
        ze = r_eci[:, 2]
    
    lon_rad = np.arctan2(ye, xe)
    p = np.sqrt(xe**2 + ye**2)
    
    # Iterative Geodetic Latitude (Bowring's Algorithm)
    lat_rad = np.arctan2(ze, p * (1.0 - E2_WGS))
    alt = 0.0
    for _ in range(5):
        sin_phi = np.sin(lat_rad)
        N = A_WGS / np.sqrt(1.0 - E2_WGS * sin_phi**2)
        alt = p / np.cos(lat_rad) - N
        lat_rad = np.arctan2(ze, p * (1.0 - E2_WGS * (N / (N + alt))))
        
    return np.degrees(lat_rad), np.degrees(lon_rad), alt
