import sys
import os
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.append(os.getcwd())

from backend.config import EVAL_MODE, PS_MU, PS_J2, PS_R_E
from backend.physics.propagator import rk4_propagate
from backend.physics.coordinates import coe_to_eci_full

def test_j2_drift():
    print(f"--- J2 DRIFT VERIFICATION (EVAL_MODE={EVAL_MODE}) ---")
    
    # 1. Setup a standard LEO orbit
    a = 6878.137
    e = 0.001
    inc = np.radians(53.0)
    Om = 0.0
    w = 0.0
    nu = 0.0
    coe = np.array([a, e, inc, Om, w, nu])
    s0 = coe_to_eci_full(coe)
    
    # 2. Propagate for 1 orbit (~5677s)
    T = 2 * np.pi * np.sqrt(a**3 / PS_MU)
    print(f"Propagating for {T:.2f}s...")
    
    s_f = rk4_propagate(s0, 0.0, T)
    
    # 3. Analytical J2 RAAN Drift (approx)
    # dOm/dt = -1.5 * J2 * (Re/a(1-e2))2 * n * cos(i)
    n = np.sqrt(PS_MU / a**3)
    p = a * (1 - e**2)
    dOm_dt = -1.5 * PS_J2 * (PS_R_E / p)**2 * n * np.cos(inc)
    expected_dOm = dOm_dt * T
    
    from backend.physics.coordinates import eci_to_coe
    coe_f = eci_to_coe(s_f[:3], s_f[3:])
    actual_dOm = coe_f[3] - Om
    if actual_dOm > np.pi: actual_dOm -= 2*np.pi
    if actual_dOm < -np.pi: actual_dOm += 2*np.pi
    
    error = abs(actual_dOm - expected_dOm)
    print(f"Expected RAAN Drift: {np.degrees(expected_dOm):.6f} deg")
    print(f"Actual RAAN Drift:   {np.degrees(actual_dOm):.6f} deg")
    print(f"Error:               {np.degrees(error):.6f} deg")
    
    assert error < 1e-4, f"J2 drift error too high: {error}"
    print("RESULT: PASS")

if __name__ == "__main__":
    test_j2_drift()
