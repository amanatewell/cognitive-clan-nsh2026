# Backend/config.py — ALL constants here. Import everywhere else. Zero magic numbers.
from __future__ import annotations

import numpy as np

# ── Gravitational (EGM96 & WGS84 Exact) ──
MU: float          = 398600.4418       # Km³/s²  — gravitational parameter
R_E: float         = 6378.137          # Km      — Earth radius
J2: float          = 1.08263e-3        # —        oblateness coefficient
J3: float          = -2.5327e-6        # —        z-axis asymmetry factor 
J4: float          = -1.6196e-6        # —        high-order term 
g0: float          = 9.80665           # M/s²    — standard gravity

# ── Satellite hardware ──
M_DRY: float       = 500.0             # Kg      — dry mass
M_FUEL_INIT: float = 50.0              # Kg      — initial propellant
ISP: float         = 300.0             # S       — specific impulse
DV_MAX_MS: float   = 15.0              # M/s     — max burn per maneuver
DV_MAX_KMS: float  = 0.015             # Km/s    — same, km/s
COOLDOWN_S: float  = 600.0             # S       — thruster cooldown
LATENCY_S: float   = 10.0              # S       — signal latency

# ── Orbit ──
ALT_NOM_KM: float  = 500.0             # Km      — nominal altitude
A_NOM_KM: float    = R_E + ALT_NOM_KM  # 6878.137 km
INC_DEG: float     = 53.0              # Degrees — inclination
INC_RAD: float     = float(np.radians(INC_DEG))  # Radians
T_NOM_S: float     = float(2.0 * np.pi * np.sqrt(A_NOM_KM**3 / MU))  # ~5677s

# ── Constellation ──
N_SATS: int        = 55                # Satellites
N_PLANES: int      = 5                 # Orbital planes
N_PER_PLANE: int   = 11                # Satellites per plane
WALKER_F: int      = 1                 # Phasing parameter

# ── CDM Pipeline ──
CDM_THRESHOLD_KM: float    = 5.0       # Km  — emit CDM warning
CRIT_THRESHOLD_KM: float   = 0.1       # Km  — collision (100m)
CDM_RADIUS_KM: float       = 965.0     # Km  — KDTree query radius (dynamic)
CDM_INTERVAL_S: float      = 60.0      # S   — background task interval
TCA_LOOKAHEAD_S: int       = 86400     # S   — 24-hour scan window
COARSE_STEP_S: int         = 600       # S   — Stage 1 scan step
FINE_STEP_S: int           = 60        # S   — Stage 2 refinement step

# ── Station-keeping & uptime ──
BOX_KM: float      = 10.0              # Km  — station-keeping radius
LAMBDA: float      = 0.05117           # Km⁻¹— uptime decay exponent

# ── EOL ──
# literal 5% rule specified in the rulebook, regardless of physics envelope
EOL_FUEL_KG: float     = 14.8          # Kg  — EOL trigger at 14.8kg (minimum for 85.8 Delta-V)
EOL_PERIGEE_KM: float  = 200.0         # Km  — target deorbit perigee
DV_EOL_TOTAL: float    = 85.8          # M/s — total ΔV required from 500km

# ── Evasion ──
EVASION_TRIGGER_KM: float = 2.0        # Km  — conservative trigger (not 1km)
SAFETY_MISS_KM: float     = 0.5        # Km  — target post-burn miss distance

# ── Atmospheric Drag  ──
DRAG_CD: float    = 2.2                # —   drag coefficient (typical for cubesats)
DRAG_AREA: float  = 2.0e-6             # Km² — cross-sectional area (2m²)
# V12 Elite Hardening: RHO_0 is 3.6e-13 kg/m³, converted to 3.6e-4 kg/km³
RHO_0: float      = 3.6e-4             # Kg/km³ — reference density at 500km

# ── Sensor Noise  ──
GPS_NOISE_KM: float = 0.010            # 10m Gaussian noise on position
VEL_NOISE_KMS: float = 0.00001         # 1cm/s noise on velocity

# ── Frontend ──
WS_HZ: int         = 10                # WebSocket broadcast rate

# ── PS Compliance & Evaluation Layer ──
# Set to True to match the NSH 2026 Reference Propagator (J2 Only)
# Set to False for local high-fidelity simulation (Lunar/Sun/SRP/Drag)
EVAL_MODE: bool    = True 

# PS 3.2 Constants (Strictly enforced)
PS_J2: float       = 1.08263e-3
PS_R_E: float      = 6378.137
PS_MU: float       = 398600.4418
