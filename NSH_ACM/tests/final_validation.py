import numpy as np
import pytest
from backend.physics.propagator import _derivs, rk4_step, get_sun_moon_eci, accel_srp, rk4_propagate
from backend.physics.coordinates import eci_to_coe
from backend.physics.estimation import ExtendedKalmanFilter, AnomalyDetector
from backend.config import R_E, M_DRY

def test_srp_eclipsing():
    """Verify SRP is zeroed when satellite is in Earth's shadow."""
    t = 0.0
    r_sun, _ = get_sun_moon_eci(t)
    sun_unit = r_sun / np.linalg.norm(r_sun)
    
    # Night side: Position sat exactly behind Earth relative to Sun
    r_sat_night = -sun_unit * (R_E + 100.0) 
    a_srp_night = accel_srp(r_sat_night, r_sun, mass=500.0)
    
    assert np.all(a_srp_night == 0), "SRP must be zero in Earth's shadow"
    
    # Day side: Position sat between Earth and Sun
    r_sat_day = sun_unit * (R_E + 100.0)
    a_srp_day = accel_srp(r_sat_day, r_sun, mass=500.0)
    
    assert np.linalg.norm(a_srp_day) > 0, "SRP must be non-zero in sunlight"
    print("SRP Eclipsing: PASS")


import sys
from backend.physics import propagator as prop

def test_secular_drag():
    """Verify atmospheric drag causes SMA decay over 24 hours."""
    # V17.4 Elite Hardening: Force EVAL_MODE=False to enable drag for this test
    # Even if the global system is in EVAL_MODE for J2 parity.
    orig_eval = prop.EVAL_MODE
    orig_j2 = prop.J2
    orig_j3 = prop.J3
    orig_j4 = prop.J4
    
    try:
        prop.EVAL_MODE = False
        prop.J2 = 0.0
        prop.J3 = 0.0
        prop.J4 = 0.0
        
        # 500km circular orbit
        v_circ = np.sqrt(398600.4418 / (R_E + 500.0))
        s0 = np.array([R_E + 500.0, 0.0, 0.0, 0.0, v_circ, 0.0])
        
        # Propagate 24 hours with rotating atmosphere drag enabled
        dt = 86400.0
        # Increased resolution for 24h drag integration
        s_final = rk4_propagate(s0, 0.0, dt, substep=30.0) 
        
        coe0 = eci_to_coe(s0[:3], s0[3:])
        coe_f = eci_to_coe(s_final[:3], s_final[3:])
        
        decay_m = (coe0[0] - coe_f[0]) * 1000.0
        print(f"Isolated Drag SMA Decay over 24h: {decay_m:.4f} meters")
        
        # We expect > 1m of decay for a 500km orbit with RHO_0 = 3.6e-4 kg/km^3
        assert decay_m > 0.5, f"Drag decay too small or negative: {decay_m:.4f}m. Check RHO_0 and v_rel."
        print("Secular Drag: PASS")
        
    finally:
        # Revert module state
        prop.EVAL_MODE = orig_eval
        prop.J2 = orig_j2
        prop.J3 = orig_j3
        prop.J4 = orig_j4

def test_anomaly_detection():
    """Verify Isolation Forest detects a large orbital anomaly relative to fleet baseline."""
    # Slot at 500km circular
    a_nom = R_E + 500.0
    slot_coe = np.array([a_nom, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    
    # Establish a "Fleet" of 5 satellites for the baseline
    detector = AnomalyDetector(window_size=10)
    v_mag = np.sqrt(398600.4418 / a_nom)
    
    # Feed nominal fleet data to establish "Collective Normal"
    for _ in range(30):
        # 5 satellites with 1m GPS noise to create a robust cluster
        noise = np.random.normal(0, 1e-3, (5, 6))
        fleet_states = np.tile(np.array([a_nom, 0, 0, 0, v_mag, 0]), (5, 1)) + noise
        fleet_slots = np.tile(slot_coe, (5, 1))
        detector.train_on_fleet(fleet_states, fleet_slots)
        
    s_nom = np.array([a_nom, 0, 0, 0, v_mag, 0])
    assert not detector.is_anomalous(s_nom, slot_coe), "Nominal data should not be anomalous"
    
    # Inject MASSIVE ANOMALY: 500km SMA change
    v_mag_anom = np.sqrt(398600.4418 / (a_nom + 500.0))
    s_anom = np.array([a_nom + 500.0, 0, 0, 0, v_mag_anom, 0])
    
    assert detector.is_anomalous(s_anom, slot_coe), "Huge 500km jump must be anomalous relative to fleet baseline"
    print("Anomaly Detection: PASS")

def test_ekf_convergence():
    """Verify EKF covariance decreases after update."""
    s_true = np.array([R_E+500, 0, 0, 0, 7.6, 0])
    ekf = ExtendedKalmanFilter(s_true + 1.0) # Start with error
    
    p_init = np.trace(ekf.P)
    ekf.update(s_true) # Measurement is perfect truth
    p_post = np.trace(ekf.P)
    
    assert p_post < p_init, "Covariance must decrease after measurement update"

if __name__ == "__main__":
    # Manual execution
    try:
        test_srp_eclipsing()
        test_secular_drag()
        test_anomaly_detection()
        test_ekf_convergence()
        print("\nALL FINAL VALIDATION TESTS PASSED.")
        sys.exit(0)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nFAILED: {e}")
        sys.exit(1)
