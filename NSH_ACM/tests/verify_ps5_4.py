import numpy as np
import sys
import os

# Ensure backend is importable
sys.path.append(os.getcwd())

from backend.physics.coordinates import gmst
from backend.physics.blind_upload import check_los
from backend.sim_state import state
from backend.config import N_SATS

def test_blind_conjunction_buffering():
    print("--- PS 5.4 BLIND CONJUNCTION BUFFERING TEST ---")
    
    # Initialize basic state for testing
    state.sat_ids = ["SAT-Alpha-01"] + [f"SAT-{i}" for i in range(1, N_SATS)]
    state.sat_states = np.zeros((N_SATS, 6))
    
    # Position: Over-the-pole gaps (180 deg) usually have poor LOS
    # Position sat exactly opposite to any Ground Station
    s0 = np.array([6878.0, 0, 0, 0, 7.6, 0])
    state.sat_states[0] = s0
    state.sim_time = 0.0
    
    # Ensure LOS is None for this specific location
    theta = gmst(0.0)
    los = check_los(s0[:3], theta)
    print(f"Initial LOS: {los}")
    
    # 1. Manually schedule burn (simulating API logic)
    print("Scheduling burn during blackout...")
    ok = state.schedule_burn("SAT-Alpha-01", np.array([0, 0.01, 0]), 3600.0)
    
    print(f"Schedule Burn Result: {ok}")
    print(f"Pending Uplink Queue Len: {len(state.pending_uplink_queue)}")
    print(f"Active Burn Queue Len: {len(state.burn_queue)}")
    
    # 2. Verify Buffering
    if len(state.pending_uplink_queue) == 1 and len(state.burn_queue) == 0:
        print("RESULT: PASS (Maneuver Buffered during Blackout)")
    else:
        print("RESULT: FAIL (Maneuver not buffered correctly)")
        sys.exit(1)

if __name__ == '__main__':
    test_blind_conjunction_buffering()
