import sys
import os
import numpy as np

sys.path.append(os.getcwd())

from backend.config import MU
from backend.physics.maneuver import compute_holonomic_evasion
from backend.physics.coordinates import eci_to_coe
from backend.physics.propagator import rk4_propagate

def test_holonomic_phasing():
    print("--- HOLONOMIC PHASING VERIFICATION ---")
    
    # 1. Sat in circular orbit
    a0 = 6378.137 + 500.0
    v0 = np.sqrt(MU / a0)
    s0 = np.array([a0, 0, 0, 0, v0, 0])
    
    # 2. Debris approaching (same orbit, 100m overlap)
    # Sat at [a0, 0, 0], Debris at [a0, 0.1, 0]
    deb_s0 = np.array([a0, 0.1, 0, 0, v0, 0])
    t_tca = 0.1 
    t_burn = 0.0 
    
    print(f"Initial a: {a0:.3f} km")
    
    # Internal diagnostic check to see what compute_holonomic_evasion sees
    from backend.physics.coordinates import eci_to_coe as etc
    from backend.physics.debris_propagator import batch_precompute_drift_rates, propagate_debris_analytical
    sat_tca_diag = rk4_propagate(s0, 0.0, t_tca)
    d_coe = etc(deb_s0[:3], deb_s0[3:])
    d_drift = batch_precompute_drift_rates(np.array([d_coe]))
    deb_tca_pos = propagate_debris_analytical(np.array([d_coe]), d_drift, t_tca)[0]
    diag_miss = np.linalg.norm(sat_tca_diag[:3] - deb_tca_pos)
    print(f"DEBUG: miss_tca={diag_miss:.6f} km, safety_margin=0.5 km")

    burns = compute_holonomic_evasion(s0, deb_s0, t_tca, t_burn)
    print(f"Scheduled {len(burns)} burns: {[b['id'] for b in burns]}")
    
    assert len(burns) == 2, "Should schedule 2 burns"
    
    # 4. Check post-burn 1 a (Semi-Major Axis)
    dv1 = burns[0]['dv_eci']
    s1 = s0.copy() + np.hstack([np.zeros(3), dv1]) # Simplified jump at t=0
    coe1 = eci_to_coe(s1[:3], s1[3:])
    a1 = coe1[0]
    print(f"Burn 1 ({burns[0]['id']}): Δv = {np.linalg.norm(dv1)*1000:.3f} m/s")
    print(f"Post-Burn 1 a: {a1:.3f} km (Δa = {a1 - a0:.6f} km)")
    
    # 5. Check post-burn 2 a (Return to nominal)
    t_rec = burns[1]['burn_time_offset']
    s_pre_rec = rk4_propagate(s1, 0.0, t_rec)
    dv2 = burns[1]['dv_eci']
    s2 = s_pre_rec.copy()
    s2[3:6] += dv2
    
    coe2 = eci_to_coe(s2[:3], s2[3:])
    a2 = coe2[0]
    
    print(f"Burn 2 ({burns[1]['id']}): Δv = {np.linalg.norm(dv2)*1000:.3f} m/s")
    print(f"Final SMA Drift: {abs(a2 - a0)*1000.0:.6f} meters")
    
    # The holonomic pair should nullify SMA change
    error_m = abs(a2 - a0) * 1000.0
    assert error_m < 0.1, f"SMA did not return to nominal: {error_m:.6f}m"
    
    print("RESULT: PASS")

if __name__ == "__main__":
    test_holonomic_phasing()
