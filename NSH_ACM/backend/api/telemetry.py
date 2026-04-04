# Backend/routers/telemetry.py — POST /api/telemetry
# F-3: Debris dedup via upsert. Lock on state writes.
from __future__ import annotations

import numpy as np
from fastapi import APIRouter, BackgroundTasks
import structlog

from backend.models import TelemetryRequest, TelemetryResponse
from backend.sim_state import state
from backend.physics.coordinates import eci_to_coe
from backend.physics.debris_propagator import batch_precompute_drift_rates, propagate_debris_analytical
import asyncio

router = APIRouter()

def _process_debris_batch(debs):
    """CPU-bound geometry processing for 10k debris. Run in threadpool."""
    from backend.config import R_E
    coes = []
    ids = []
    for obj in debs:
        r = np.array([obj.r.x, obj.r.y, obj.r.z])
        v = np.array([obj.v.x, obj.v.y, obj.v.z])
        coe = eci_to_coe(r, v)
        perigee_km = coe[0] * (1.0 - coe[1]) - R_E
        if perigee_km >= 100.0:
            coes.append(coe)
            ids.append(obj.id)
            
    if coes:
        coes_arr = np.array(coes)
        drifts_arr = batch_precompute_drift_rates(coes_arr)
        return coes_arr, drifts_arr, ids
    return np.empty((0, 6)), np.empty((0, 3)), []

def _run_ml_anomaly_detection():
    """V5 Async AI: Run CPU-bound Machine Learning entirely off the main event loop thread."""
    with state.lock:
        if state.anomaly_detector is None or getattr(state, 'restoring_checkpoint', False):
            return
        if len(state.debris_ids) == 0:
            return
        # Extract features: semi-major axis, eccentricity, inclination (3 most discriminative COEs)
        features = state.debris_coe[:, 0:3].copy()
        
    try:
        preds = state.anomaly_detector.fit_predict(features)
        mask = (preds == -1)
        with state.lock:
            # Verify the array hasn't changed drastically while ML was computing
            if len(mask) == len(state.debris_coe):
                state.debris_anomalous_mask = mask
                if np.any(mask):
                    structlog.get_logger().info('ai_anomaly_detected_async', n_erratic=int(np.sum(mask)))
    except Exception:
        with state.lock:
            state.debris_anomalous_mask = np.zeros(len(state.debris_coe), dtype=bool)

@router.post('/telemetry', response_model=TelemetryResponse)
async def ingest_telemetry(req: TelemetryRequest, bg_tasks: BackgroundTasks) -> TelemetryResponse:
    """Ingest satellite and debris telemetry updates."""
    sats = [o for o in req.objects if o.type == 'SATELLITE']
    debs = [o for o in req.objects if o.type == 'DEBRIS']

    state.is_ingesting = True
    try:
        # Stage 1: Pre-Process (Offloaded to Worker Thread)
        deb_batch_coes_arr, deb_batch_drifts_arr, deb_batch_ids = await asyncio.to_thread(_process_debris_batch, debs)

        # 1. Update satellite positions (EKF FUSE)
        sat_updates = {}
        for obj in sats:
            noisy_z = np.array([obj.r.x, obj.r.y, obj.r.z, obj.v.x, obj.v.y, obj.v.z])
            sat_updates[obj.id] = noisy_z

        # Stage 2: Atomic Merge
        with state.lock:
            for sid, noisy_z in sat_updates.items():
                if sid in state.sat_ids:
                    idx = state.sat_ids.index(sid)
                    if sid in state.estimators:
                        ekf = state.estimators[sid]
                        ekf.update(noisy_z)
                        state.sat_states[idx] = ekf.x.tolist()
                    else:
                        state.sat_states[idx] = noisy_z.tolist()

            # Debris Upsert Merge
            existing_map = {did: i for i, did in enumerate(state.debris_ids)}
            to_add_ids = []
            to_add_coes = []
            to_add_drifts = []
            
            for i, did in enumerate(deb_batch_ids):
                if did in existing_map:
                    idx = existing_map[did]
                    state.debris_coe[idx] = deb_batch_coes_arr[i]
                    state.drift_rates[idx] = deb_batch_drifts_arr[i]
                else:
                    to_add_ids.append(did)
                    to_add_coes.append(deb_batch_coes_arr[i])
                    to_add_drifts.append(deb_batch_drifts_arr[i])
            
            if to_add_ids:
                state.debris_ids.extend(to_add_ids)
                state.debris_coe = np.vstack([state.debris_coe, np.array(to_add_coes)])
                state.drift_rates = np.vstack([state.drift_rates, np.array(to_add_drifts)])
                
            if len(state.debris_ids) > 0:
                state.telemetry_count += 1
                if state.telemetry_count % 10 == 0:
                    bg_tasks.add_task(_run_ml_anomaly_detection)
            else:
                state.drift_rates = np.empty((0, 3))
                state.debris_anomalous_mask = np.empty(0, dtype=bool)

    finally:
        state.is_ingesting = False

    return TelemetryResponse(
        status='ACK',
        processed_count=len(req.objects),
        active_cdm_warnings=len(state.active_cdms),
    )
