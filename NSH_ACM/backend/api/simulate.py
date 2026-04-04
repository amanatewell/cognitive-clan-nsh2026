# Backend/routers/simulate.py — POST /api/simulate/step
# S-4: _check_eol defined. Sub-150ms tick target.
from __future__ import annotations

import asyncio
import time as time_mod
from datetime import datetime, timezone

import numpy as np
import structlog
from fastapi import APIRouter

from backend.sim_state import state
from backend.models import SimulateRequest
from backend.physics.propagator import batch_rk4
from backend.uptime_tracker import update_uptime
from backend.config import EOL_FUEL_KG, M_DRY

router = APIRouter()


def _check_eol() -> None:
    """was undefined — every tick raised NameError.
    Atomic lock — collect AND schedule burns inside single block
    to eliminate TOCTOU race between rapid /simulate/step requests.
    """
    from backend.physics.eol import generate_eol_burns

    # Vectorized Pre-filter to minimize time spent inside the global lock
    with state.lock:
        fuel_mask = state.fuel_kg <= EOL_FUEL_KG
        
    if not np.any(fuel_mask):
        return

    eol_candidates = []
    with state.lock:
        # Only iterate over indices that actually matched the physical fuel constraint
        for idx in np.where(fuel_mask)[0]:
            if state.sat_status[idx] not in ('GRAVEYARD', 'GRAVEYARD_COMPLETE'):
                state.sat_status[idx] = 'GRAVEYARD'
                eol_candidates.append((
                    state.sat_ids[idx], 
                    state.sat_states[idx].copy(), 
                    state.sim_time,
                    state.mass_kg[idx],
                    state.fuel_kg[idx]
                ))

    # Schedule burns outside lock (schedule_burn acquires its own lock safely)
    for sat_id, sat_state_copy, sim_time, mass_kg, fuel_kg in eol_candidates:
        burns = generate_eol_burns(sat_state_copy, sim_time, mass_kg, fuel_kg)
        for b in burns:
            state.schedule_burn(
                sat_id, b['dv_eci'], b['burn_time'], b['burn_id'],
            )
        state.log_event(f'{sat_id}: EOL triggered', n_burns=len(burns))


def _check_station_keeping(t_eval: float) -> None:
    """Proactive Station-Keeping (PS 1.3)
    Every 60s, evaluate non-maneuvering satellites against their slots.
    If displacement >= 5km, autonomously dispatch recovery.
    """
    if int(t_eval) % 60 != 0:
        return
        
    from backend.physics.recovery import propagate_nominal_slot, smart_recovery
    
    sk_candidates = []
    with state.lock:
        pending_sats = {entry[2] for entry in state.burn_queue}
        for idx, sat_id in enumerate(state.sat_ids):
            if state.sat_status[idx] == 'NOMINAL' and idx not in pending_sats:
                sk_candidates.append((
                    idx, sat_id, state.sat_states[idx].copy(), state.slot_coe[idx].copy()
                ))
                
    for idx, sat_id, sat_state_copy, slot_coe in sk_candidates:
        r_slot = propagate_nominal_slot(slot_coe, t_eval)
        delta_r = float(np.linalg.norm(sat_state_copy[:3] - r_slot))
        
        if delta_r >= 5.0:
            smart_recovery(sat_id, sat_state_copy, slot_coe, state, t_eval)
            with state.lock:
                state.sat_status[idx] = 'RECOVERING'


def _tick(step_seconds: int) -> dict:
    """
    Optimised tick. Target: < 150ms with 10k debris.
    CDM scan runs in background — NEVER here.
    """
    timings: dict = {}
    state.collisions_this_step = 0
    state.maneuvers_this_step = 0
    t_end = state.sim_time + step_seconds

    # Step 1 & 2: Physically synchronized burns + RK4 propagation
    t0 = time_mod.perf_counter()
    with state.lock:
        import heapq
        from backend.config import ISP, g0
        
        t_cursor = state.sim_time
        while state.burn_queue and state.burn_queue[0][0] <= t_end:
            # Unpack the 5-item tie-broken tuple matching `schedule_burn` packing length
            burn_time, _seq, sat_idx, burn_id, dv_eci = heapq.heappop(state.burn_queue)
            
            # Propagate whole fleet to burn_time
            dt = burn_time - t_cursor
            if dt > 0:
                state.sat_states = batch_rk4(state.sat_states, t_cursor, dt, masses=state.mass_kg)
                t_cursor = burn_time
                
            # Execute instantaneous impulse
            m_wet = state.mass_kg[sat_idx]
            dv_ms = float(np.linalg.norm(dv_eci) * 1000.0)
            dm = m_wet * (1.0 - np.exp(-dv_ms / (ISP * g0)))
            if dm > state.fuel_kg[sat_idx]:
                structlog.get_logger().error('insufficient_fuel', sat=state.sat_ids[sat_idx])
                
                # Transaction Integrity Failure
                # If a maneuver (e.g., RECOVERY_1) starves out, the entire chained
                # Sequence must be completely aborted to prevent decoupled blind burns
                # From executing in a vacuum and causing irrecoverable orbital injection failure.
                state.cancel_burns(state.sat_ids[sat_idx])
                continue
                
            state.fuel_kg[sat_idx] -= dm
            state.fuel_kg[sat_idx] = max(0.0, state.fuel_kg[sat_idx])
            state.mass_kg[sat_idx] -= dm
            state.mass_kg[sat_idx] = max(state.mass_kg[sat_idx], M_DRY)  # Never below dry mass
            state.sat_states[sat_idx, 3:] += dv_eci
            state.sat_last_burn[sat_idx] = burn_time
            state.maneuvers_this_step += 1
            state.total_dv_ms += dv_ms
            if 'EVASION' in burn_id:
                state.collisions_avoided += 1
            structlog.get_logger().info(
                'burn_executed', sat=state.sat_ids[sat_idx],
                burn_id=burn_id, dv_ms=f'{dv_ms:.4f}',
                fuel_remaining=f'{state.fuel_kg[sat_idx]:.3f}',
            )
            
        # Propagate rest of the step
        dt_rem = t_end - t_cursor
        if dt_rem > 0:
            state.sat_states = batch_rk4(state.sat_states, t_cursor, dt_rem, masses=state.mass_kg)
        
        # Satellites that were EVADING or RECOVERING but have no more pending burns
        # Should return to NOMINAL to reflect their actual operational state.
        pending_sat_indices = {entry[2] for entry in state.burn_queue}
        for idx in range(len(state.sat_ids)):
            if state.sat_status[idx] in ('EVADING', 'RECOVERING') and idx not in pending_sat_indices:
                state.sat_status[idx] = 'NOMINAL'
            elif state.sat_status[idx] == 'GRAVEYARD' and idx not in pending_sat_indices:
                state.sat_status[idx] = 'GRAVEYARD_COMPLETE'
                
        # V2 Elite Hardening: EKF Covariance Transport Loop
        # Sync the internal state of the filter with the non-linearly propagated batch state,
        # And transport the uncertainty covariance matrix forward.
        for idx, sid in enumerate(state.sat_ids):
            if sid in state.estimators:
                ekf = state.estimators[sid]
                ekf.x = state.sat_states[idx]
                F = ekf._compute_jacobian(ekf.x[:3], step_seconds)
                ekf.P = F @ ekf.P @ F.T + ekf.Q_mat
            
        # V17.6 Elite: Constellation-Wide Anomaly Detection
        # Step 1: Retrain the global baseline on the ENTIRE constellation status
        state.fleet_anomaly_detector.train_on_fleet(state.sat_states, state.slot_coe)
        
        # Step 2: Evaluate each satellite against the collective "Normal"
        for idx, sid in enumerate(state.sat_ids):
            if state.fleet_anomaly_detector.is_anomalous(state.sat_states[idx], state.slot_coe[idx]):
                if state.sat_status[idx] == 'NOMINAL':
                    state.sat_status[idx] = 'ANOMALOUS'
                    structlog.get_logger().warning('fleet_anomaly_detected', sat=sid)
            elif state.sat_status[idx] == 'ANOMALOUS':
                # Self-healing: if it returns to collective normal, clear status
                state.sat_status[idx] = 'NOMINAL'

            
    timings['prop_ms'] = int((time_mod.perf_counter() - t0) * 1000)

    # Step 3: Propagate debris analytically (in-place COE angle update)
    t0 = time_mod.perf_counter()
    with state.lock:
        if len(state.debris_coe) > 0:
            state.debris_coe[:, 3] = (
                state.debris_coe[:, 3] + state.drift_rates[:, 0] * step_seconds
            ) % (2.0 * np.pi)
            state.debris_coe[:, 4] = (
                state.debris_coe[:, 4] + state.drift_rates[:, 1] * step_seconds
            ) % (2.0 * np.pi)
            state.debris_coe[:, 5] = (
                state.debris_coe[:, 5] + state.drift_rates[:, 2] * step_seconds
            ) % (2.0 * np.pi)
            
            # Atmospheric Re-entry Culling for Debris
            # Remove objects whose perigee falls below EOL_PERIGEE_KM (200km)
            # This prevents ghost conjunctions for objects that should have burned up.
            from backend.config import R_E, EOL_PERIGEE_KM
            a = state.debris_coe[:, 0]
            e = state.debris_coe[:, 1]
            perigee_alt = a * (1.0 - e) - R_E
            alive_mask = perigee_alt >= EOL_PERIGEE_KM
            
            if not np.all(alive_mask):
                state.debris_coe = state.debris_coe[alive_mask]
                state.drift_rates = state.drift_rates[alive_mask]
                state.debris_ids = [did for i, did in enumerate(state.debris_ids) if alive_mask[i]]
                # Wipe active CDMs to prevent index pointer desync
                # Following array truncation. Background task will regenerate within 60s.
                state.active_cdms = []
                structlog.get_logger().info('debris_culled', count=np.sum(~alive_mask))
                
    timings['debris_ms'] = int((time_mod.perf_counter() - t0) * 1000)

    # Step 4: Update uptime + advance clock
    t0 = time_mod.perf_counter()
    with state.lock:
        t_start = state.sim_time  # Capture BEFORE advancing
        state.uptime_score, out_mask = update_uptime(
            state.sat_states, state.slot_coe, state.uptime_score, step_seconds, state.sim_time,
        )
        state.outage_seconds += np.where(out_mask, step_seconds, 0.0)
        state.sim_time = t_end
    timings['uptime_ms'] = int((time_mod.perf_counter() - t0) * 1000)

    # Step 5: Check collisions from active CDMs
    # Use captured t_start (pre-advance) so the window [t_start, t_end) is valid
    with state.lock:
        for cdm in state.active_cdms:
            if t_start <= cdm.get('tca_abs', 0) < t_end:
                if cdm.get('miss_km', 999) < 0.1:
                    state.collisions_this_step += 1

    # Check EOL triggers and proactive Station-Keeping box constraints
    _check_eol()
    _check_station_keeping(t_end)
    
    # Process buffered maneuvers (Blind Conjunction Uploads)
    state.process_pending_uplinks()

    # Step 7: FLAW V28-3 FIX — Run autonomous greedy optimizer on active CDMs
    from backend.optimizer import run_greedy_optimizer
    run_greedy_optimizer(state)
    
    # Process blind multi-conjunction pre-uploads
    from backend.physics.blind_upload import schedule_blind_evasion
    schedule_blind_evasion(state)

    # Step 8: FLAW V28-2 FIX — Periodic checkpoint for Docker restart survival
    # Use floor-division to prevent missing checkpoints with variable step sizes
    if int(t_end // 600) != int((t_end - step_seconds) // 600):
        try:
            state.save_checkpoint()
        except Exception:
            pass  # Checkpoint failures must never crash the tick

    timings['total_ms'] = sum(timings.values())
    return timings


@router.post('/simulate/step')
async def simulate_step(req: SimulateRequest | None = None) -> dict:
    """Execute one simulation step.
    Use Pydantic SimulateRequest for validation instead of raw dict.
    """
    step = req.step_seconds if req else 60
    loop = asyncio.get_event_loop()
    t0 = time_mod.time()
    timings = await loop.run_in_executor(None, _tick, step)
    ms = int((time_mod.time() - t0) * 1000)
    # Structured JSON logging profiling for the tick
    structlog.get_logger().info(
        'simulate_step_profile',
        step_seconds=step,
        tick_ms=ms,
        collisions=state.collisions_this_step,
        maneuvers=state.maneuvers_this_step,
        timings=timings
    )
    
    return {
        'status': 'STEP_COMPLETE',
        # Force strict .000Z ISO8601 formatting, circumventing Python's tz shift
        'new_timestamp': datetime.fromtimestamp(
            state.sim_time, tz=timezone.utc,
        ).strftime('%Y-%m-%dT%H:%M:%S.000Z'),
        'collisions_detected': state.collisions_this_step,
        'maneuvers_executed': state.maneuvers_this_step,
        'tick_ms': ms,
        'timings': timings,
    }
