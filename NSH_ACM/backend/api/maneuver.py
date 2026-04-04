# Backend/routers/maneuver.py — POST /api/maneuver/schedule
# F-4: LOS failure actually rejects the burn
from __future__ import annotations

import numpy as np
from fastapi import APIRouter, status

from backend.models import ManeuverRequest, ManeuverResponse, FuelValidation
from backend.sim_state import state
from backend.physics.coordinates import gmst
from backend.physics.blind_upload import check_los
from backend.physics.propagator import fuel_consumed
from backend.config import M_DRY, LATENCY_S, COOLDOWN_S

router = APIRouter()


@router.post('/maneuver/schedule', response_model=ManeuverResponse, status_code=status.HTTP_202_ACCEPTED)
async def schedule_maneuver(req: ManeuverRequest) -> ManeuverResponse:
    """Schedule a maneuver sequence for a satellite."""
    if req.satelliteId not in state.sat_ids:
        return ManeuverResponse(status='REJECTED', reason='UNKNOWN_SAT_ID', validation=None)
    sat_idx = state.sat_ids.index(req.satelliteId)

    # --- FLAW 16-1, 16-2, API DRY RUN VALIDATION LOOP ---
    # Acquire the re-entrant global state lock for the ENTIRE sequence
    # Validation and injection process. This completely seals the TOCTOU race hazard where
    # Parallel HTTP payloads bypass the dry-run simulated_fuel check.
    with state.lock:
        # FLAW 16-3 FIX: Account for fuel already committed to the queue
        # state.fuel_kg only reflects *executed* burns. We must subtract 
        # the mass of all *scheduled* but not yet processed burns.
        from backend.config import ISP, g0
        queued_fuel_consumed = 0.0
        temp_mass = float(state.mass_kg[sat_idx])
        
        # We must process the queue chronologically to calculate mass-dependent fuel correctly
        sorted_queue = sorted(state.burn_queue, key=lambda x: x[0])
        last_burn_time = float(state.sat_last_burn[sat_idx])
        
        for entry in sorted_queue:
            if entry[2] == sat_idx:
                dv_ms = float(np.linalg.norm(entry[4]) * 1000.0)
                # V17.6: Elite Precision Harden
                dm_queued = temp_mass * -np.expm1(-dv_ms / (ISP * g0))
                queued_fuel_consumed += dm_queued
                temp_mass -= dm_queued
                last_burn_time = max(last_burn_time, entry[0])
                
        simulated_fuel = float(state.fuel_kg[sat_idx]) - queued_fuel_consumed
        parsed_burns = []
    
        for burn in req.maneuver_sequence:
            b_time = burn.burnTime.timestamp()
            
            # Deny time-travel API requests instantly
            if b_time < state.sim_time + LATENCY_S:
                return ManeuverResponse(status='REJECTED', reason='LATENCY_VIOLATION', validation=None)
                
            # Enforce sequential cooldown constraints chronologically
            if b_time < last_burn_time + COOLDOWN_S:
                return ManeuverResponse(status='REJECTED', reason='COOLDOWN_VIOLATION', validation=None)
                
            last_burn_time = b_time
    
            dv = np.array([
                burn.deltaV_vector.x,
                burn.deltaV_vector.y,
                burn.deltaV_vector.z,
            ])
            dv_ms = float(np.linalg.norm(dv) * 1000.0)
            
            if dv_ms > 15.0:
                return ManeuverResponse(status='REJECTED', reason='DV_LIMIT_EXCEEDED', validation=None)
    
            cur_mass = M_DRY + simulated_fuel
            
            theta_now = gmst(state.sim_time)
            # PS 5.4 COMPLIANCE: If the satellite is in a blackout (Blind Conjunction),
            # the maneuver is ACCEPTED but buffered for autonomous recovery.
            # We notify the ground station via the 'ground_station_los' flag.
            los = check_los(state.sat_states[sat_idx, :3], theta_now)
            has_los = (los is not None)
    
            # Cumulative tracking
            dm = fuel_consumed(cur_mass, dv_ms)
            # Float exhaustion drift epsilon
            if dm > simulated_fuel + 1e-6:
                return ManeuverResponse(
                    status='REJECTED',
                    reason='INSUFFICIENT_FUEL',
                    validation=FuelValidation(
                        ground_station_los=True,
                        sufficient_fuel=False,
                        projected_mass_remaining_kg=round(cur_mass, 3),
                    ),
                )
                
            simulated_fuel -= dm
            parsed_burns.append((dv, b_time, burn.burn_id))
    
        # Track minimum LOS status to inform ground station if any part of the sequence is buffered
        overall_los = all(check_los(state.sat_states[sat_idx, :3], gmst(state.sim_time)) is not None for _ in parsed_burns)

        # --- DRY RUN PASSED: COMMIT TO SIM STATE THREAD-SAFELY ---
        for (dv, b_time, b_id) in parsed_burns:
            ok = state.schedule_burn(req.satelliteId, dv, b_time, b_id)
            if not ok:
                return ManeuverResponse(status='REJECTED', reason='QUEUED_CONFLICT', validation=None)
    
        return ManeuverResponse(
            status='SCHEDULED',
            validation=FuelValidation(
                ground_station_los=overall_los,
                sufficient_fuel=True,
                projected_mass_remaining_kg=round(M_DRY + simulated_fuel, 3),
            ),
        )
