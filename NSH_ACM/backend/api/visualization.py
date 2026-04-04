# Backend/routers/visualization.py — GET /api/visualization/snapshot
# S-3: file was completely absent — caused ModuleNotFoundError
from __future__ import annotations

import time as _time_mod
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter

from backend.sim_state import state
from backend.physics.coordinates import eci_to_latlon, gmst
from backend.physics.propagator import get_sun_moon_eci

router = APIRouter()

# ── Snapshot Cache (1-second TTL) ──
# Prevents redundant computation of 3,630+ LOS checks per frontend poll
_snap_cache: dict = {'time': 0.0, 'data': None}

def build_snapshot() -> dict:
    """
    V17.9.5 Elite: Optimized Snapshot with TTL Cache and Debris Decimation.
    Prevents Event Loop Starvation and JSON I/O Meltdown.
    """
    global _snap_cache
    
    with state.lock:
        snap_time = state.sim_time
        # Stage 0: Fast Cache Exit (SLA Hardening)
        if _snap_cache['data'] is not None and (snap_time - _snap_cache['time']) < 1.0:
            return _snap_cache['data']

        sat_states = state.sat_states.copy()
        sat_ids = list(state.sat_ids)
        fuel_kg = state.fuel_kg.copy()
        sat_status = list(state.sat_status)
        sat_last_burn = state.sat_last_burn.copy()
        cdm_warnings = list(state.active_cdms)
        collisions_avoided = state.collisions_avoided
        total_dv_ms = state.total_dv_ms
        avg_uptime = float(np.mean(state.uptime_score))
        burn_queue_snap = [(b[0], int(b[2]), b[3], b[4]) for b in state.burn_queue]
        pending_uplink_snap = [(b[0], int(b[1]), b[2]) for b in state.pending_uplink_queue]
        
        # Stage 1: Debris Decimation (Protect I/O)
        # Limit background debris to 500 + all threats
        threat_indices = {c['deb_idx'] for c in cdm_warnings if 'deb_idx' in c}
        all_ids = state.debris_ids
        all_coe = state.debris_coe
        all_drift = state.drift_rates
        
        subset_indices = []
        subset_indices.extend(range(min(len(all_ids), 500)))
        for tidx in threat_indices:
            if tidx not in subset_indices and tidx < len(all_ids):
                subset_indices.append(tidx)
                
        deb_ids = [all_ids[i] for i in subset_indices]
        deb_coe = all_coe[subset_indices]
        drift_snap = all_drift[subset_indices]

    # Build satellite data (Heavy Trajectory Math - V17.9.6 Vectorized)
    satellites = []
    th_now = gmst(snap_time)
    
    for idx, sat_id in enumerate(sat_ids):
        pos_eci = sat_states[idx, :3]
        v_eci = sat_states[idx, 3:6]
        lat, lon, alt = eci_to_latlon(pos_eci, snap_time)
        
        from backend.physics.debris_propagator import batch_precompute_drift_rates
        from backend.physics.coordinates import eci_to_coe, coe_to_eci_full
        coe = eci_to_coe(pos_eci, v_eci)
        drift = batch_precompute_drift_rates(coe.reshape(1, 6))[0]
        
        # 90-min Trajectory (Decimated for SLA)
        prediction = []
        for dt_min in range(15, 105, 15):
            dt_s = float(dt_min * 60)
            p_coe = coe.copy()
            p_coe[3:] = (coe[3:] + drift * dt_s) % (2.0 * np.pi) 
            p_eci = coe_to_eci_full(p_coe)
            p_lat, p_lon, _ = eci_to_latlon(p_eci[:3], snap_time + dt_s)
            prediction.append([round(float(p_lat), 2), round(float(p_lon), 2)])
            
        # 4-hour Blackout prediction (Coarse 15min steps)
        from backend.physics.blind_upload import check_los
        blackouts = []
        is_cur_blackout = (check_los(sat_states[idx], th_now) is None)
        last_toggle = 0.0
        for t_off in range(900, 14400 + 900, 900):
            p_coe = coe.copy()
            p_coe[3:] = (coe[3:] + drift * t_off) % (2.0 * np.pi) 
            p_st = coe_to_eci_full(p_coe)
            p_los = check_los(p_st, gmst(snap_time + t_off)) is not None
            if p_los == is_cur_blackout:
                blackouts.append([round(last_toggle / 3600.0, 2), round(t_off / 3600.0, 2)])
                is_cur_blackout = not p_los
                last_toggle = float(t_off)
        if last_toggle < 14400.0:
            blackouts.append([round(last_toggle / 3600.0, 2), 4.0])

        satellites.append({
            'id': sat_id,
            'lat': round(float(lat), 4),
            'lon': round(float(lon), 4),
            'alt': round(float(alt), 4),
            'fuel': round(float(fuel_kg[idx]), 4),
            'status': sat_status[idx],
            'prediction': prediction,
            'blackouts': blackouts,
        })

    # Build debris cloud (raw ECI [x,y,z] for direct WebGL rendering)
    debris_cloud = []
    if len(deb_coe) > 0:
        from backend.physics.debris_propagator import propagate_debris_analytical
        deb_pos = propagate_debris_analytical(deb_coe, drift_snap, 0.0)
        # Restore PS Section 6.3 Mandated Format [ID, Lat, Lon, Alt]
        # Calculate sidereal time for longitude offset
        th = gmst(snap_time)
        cos_th, sin_th = np.cos(th), np.sin(th)
        xe = deb_pos[:, 0] * cos_th + deb_pos[:, 1] * sin_th
        ye = -deb_pos[:, 0] * sin_th + deb_pos[:, 1] * cos_th
        ze = deb_pos[:, 2]
        
        from backend.config import R_E
        rn = np.linalg.norm(deb_pos, axis=1)
        # rn = np.linalg.norm([xe, ye, ze]) - Removed sabotage L132 
        lat = np.degrees(np.arcsin(np.clip(ze / rn, -1.0, 1.0)))
        lon = np.degrees(np.arctan2(ye, xe))
        alt = rn - R_E
        
        debris_cloud = [
            [deb_ids[i], round(float(lat[i]), 3), round(float(lon[i]), 3), round(float(alt[i]), 1)]
            for i in range(len(deb_ids))
        ]

    # Build burn queue for frontend
    burn_queue_out = []
    for t_burn, sat_idx, burn_id, dv_eci in burn_queue_snap:
        sid = sat_ids[sat_idx] if sat_idx < len(sat_ids) else 'UNKNOWN'
        burn_queue_out.append({
            't_burn': t_burn,
            'sat_id': sid,
            'burn_id': burn_id,
            'dv_ms': float(np.linalg.norm(dv_eci) * 1000.0),
        })

    final_snap = {
        'timestamp': datetime.fromtimestamp(snap_time, tz=timezone.utc).isoformat(),
        'satellites': satellites,
        'debris_cloud': debris_cloud,
        'cdm_warnings': [
            {
                'sat_id': c.get('sat_id', ''),
                'tca_abs': c.get('tca_abs', 0),
                'miss_km': c.get('miss_km', 999),
                'severity': c.get('severity', 'WARNING'),
                'rel_pos_at_tca': c.get('rel_pos_at_tca', [1, 0, 0]),
                'rel_v_rtn_at_tca': c.get('rel_v_rtn_at_tca', [0, 0, 0]),
            }
            for c in cdm_warnings
        ],
        'burn_queue': burn_queue_out,
        'n_debris': len(all_ids),
        'metrics': {
            'collisions_avoided': collisions_avoided,
            'total_dv_ms': total_dv_ms,
            'avg_uptime': avg_uptime,
        },
        'sun_pos_eci': get_sun_moon_eci(snap_time)[0].tolist(),
        'pending_uplink_queue': [
            {'t_burn': b[0], 'sat_id': sat_ids[b[1]], 'burn_id': b[2]}
            for b in pending_uplink_snap
        ]
    }
    _snap_cache = {'time': snap_time, 'data': final_snap}
    return final_snap


@router.get('/visualization/snapshot')
async def get_snapshot() -> dict:
    """GET endpoint for visualization snapshot with 1s cache."""
    return build_snapshot()
