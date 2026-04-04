# Backend/api/snapshot.py — Mandated PS 6.3 Snapshot API
from __future__ import annotations

from fastapi import APIRouter
from backend.sim_state import state
from backend.physics.coordinates import eci_to_latlon

router = APIRouter()

@router.get('/snapshot')
def get_snapshot() -> list[tuple[str, float, float, float]]:
    """
    Mandated State Snapshot API (PS Section 6.3).
    Returns a List of 4-tuples: (sat_id, lat_deg, lon_deg, alt_km).
    Uses the V114 WGS84 Geodetic model for precision.
    """
    with state.lock:
        snap_time = state.sim_time
        sat_states = state.sat_states.copy()
        sat_ids = list(state.sat_ids)
    
    snapshot = []
    for i, sat_id in enumerate(sat_ids):
        lat, lon, alt = eci_to_latlon(sat_states[i], snap_time)
        snapshot.append((sat_id, round(lat, 5), round(lon, 5), round(alt, 3)))
        
    return snapshot
