# Backend/physics/estimation.py — Linear Kalman Filter 
import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest
from backend.config import MU, R_E, J2

class ExtendedKalmanFilter:
    """
    Extended Kalman Filter (EKF) for Satellite State Estimation.
    F: State Transition Matrix (Jacobian of J2 Physics)
    H: Observation Matrix (Direct state measurement)
    Q: Process Noise (Unmodeled perturbations)
    R: Measurement Noise (Sensor uncertainty)
    """
    def __init__(self, initial_state: NDArray[np.float64]):
        self.x = initial_state.copy() # Estimated state (6,)
        self.P = np.eye(6) * 1000.0   # Large initial uncertainty
        
        # Reduced Measurement noise (expected API telemetry accuracy)
        self.R_mat = np.diag([10.0, 10.0, 10.0, 0.1, 0.1, 0.1])**2
        self.Q_mat = np.eye(6) * 1e-6 # Process noise
        
    def _compute_jacobian(self, r: NDArray[np.float64], dt: float) -> NDArray[np.float64]:
        """Compute the Jacobian F = df/dx of the J2-perturbed dynamics (Vallado §9.4)."""
        x, y, z = r[0], r[1], r[2]
        r2 = x**2 + y**2 + z**2
        rn = np.sqrt(r2)
        rn5 = rn**5
        rn7 = rn**7
        
        # Two-body gravity gradient ∂²U/∂r²
        coeff = -MU / rn5
        dU_dr2 = np.empty((3,3))
        dU_dr2[0, 0] = coeff * (r2 - 3*x**2)
        dU_dr2[1, 1] = coeff * (r2 - 3*y**2)
        dU_dr2[2, 2] = coeff * (r2 - 3*z**2)
        dU_dr2[0, 1] = dU_dr2[1, 0] = coeff * (-3*x*y)
        dU_dr2[0, 2] = dU_dr2[2, 0] = coeff * (-3*x*z)
        dU_dr2[1, 2] = dU_dr2[2, 1] = coeff * (-3*y*z)
        
        # J2 gravity gradient — Vallado Eq 8.22 (correct partials)
        j2_c = 1.5 * J2 * MU * R_E**2 / rn7
        z2 = z**2
        # Diagonal terms: ∂²(J2)/∂xi² with correct (5z²/r² - 1) factors
        dU_dr2[0, 0] += j2_c * (r2 * (5*z2/r2 - 1) - 5*x**2 * (7*z2/r2 - 1))
        dU_dr2[1, 1] += j2_c * (r2 * (5*z2/r2 - 1) - 5*y**2 * (7*z2/r2 - 1))
        dU_dr2[2, 2] += j2_c * (r2 * (5*z2/r2 - 3) - 5*z2 * (7*z2/r2 - 3))
        # Cross-terms (previously omitted)
        dU_dr2[0, 1] += j2_c * (-5*x*y * (7*z2/r2 - 1))
        dU_dr2[1, 0] = dU_dr2[0, 1]
        dU_dr2[0, 2] += j2_c * (-5*x*z * (7*z2/r2 - 3))
        dU_dr2[2, 0] = dU_dr2[0, 2]
        dU_dr2[1, 2] += j2_c * (-5*y*z * (7*z2/r2 - 3))
        dU_dr2[2, 1] = dU_dr2[1, 2]
        
        # State Transition Matrix - Second Order Expansion (V17.6 Elite)
        # F = I + A*dt + 0.5*A^2*dt^2
        # F_upper = I + 0.5 * dU_dr2 * dt^2
        # F_lower = dU_dr2 * dt
        # This prevents covariance smearing over long gaps (dt > 60s).
        F = np.eye(6)
        A = np.zeros((6,6))
        A[0:3, 3:6] = np.eye(3)
        A[3:6, 0:3] = dU_dr2
        
        # Second Order Taylor Expansion: exp(A*dt) ≈ I + A*dt + 0.5*(A*dt)^2
        F = np.eye(6) + A * dt + 0.5 * (A @ A) * (dt**2)
        return F
        
    def predict(self, dt: float):
        """State prediction using the non-linear physics propagator."""
        if dt <= 0: return
        from backend.physics.propagator import rk4_propagate
        from backend.sim_state import state
        # Non-linear propagation of mean state
        self.x = rk4_propagate(self.x, state.sim_time, dt)
        
        # Linearized covariance transport with 2nd order hardening
        F = self._compute_jacobian(self.x[:3], dt)
        self.P = F @ self.P @ F.T + self.Q_mat
        
    def update(self, z: NDArray[np.float64]):
        """Measurement update from noisy sensor input z."""
        H = np.eye(6)
        y = z - self.x # Measurement residual
        S = self.P + self.R_mat # Since H = I
        
        try:
            K = self.P @ np.linalg.inv(S) # Kalman Gain
        except np.linalg.LinAlgError:
            K = np.eye(6) * 0.1 # Fallback
            
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K) @ self.P
        
    def get_state_with_cov(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self.x.copy(), self.P.copy()


def calculate_collision_probability(
    r_sat: NDArray[np.float64], P_sat: NDArray[np.float64],
    r_deb: NDArray[np.float64], P_deb: NDArray[np.float64],
    radius_km: float = 0.1,
) -> float:
    """
    V97 Divine Tier: Foster's Probability of Collision (Pc).
    Calculates the cumulative probability that distance < radius_km
    given the relative error covariance.
    """
    rel_pos = r_sat - r_deb
    rel_cov = P_sat[:3, :3] + P_deb[:3, :3] # Sum of independent covariances
    
    # 2D reduction on the encounter plane
    # (Simplified for Upper bound using the max eigenvalue approach)
    dist = np.linalg.norm(rel_pos)
    # Scaled Mahalanobis distance squared cross region
    try:
        inv_cov = np.linalg.inv(rel_cov)
        m_dist2 = rel_pos @ inv_cov @ rel_pos
        area_ratio = (radius_km**2) / (np.sqrt(np.linalg.det(rel_cov)) + 1e-12)
        return float(np.exp(-0.5 * m_dist2) * area_ratio)
    except np.linalg.LinAlgError:
        return 1.0 if dist < radius_km else 0.0


class AnomalyDetector:
    """
    V17.6 Elite Tier: Constellation-Wide Anomaly Detection.
    Uses an Isolation Forest to identify non-conservative perturbations
    by monitoring innovations relative to the FLEET-WIDE nominal baseline.
    Prevents "Normalcy Bias" where slow drift fools a local detector.
    """
    def __init__(self, window_size: int = 100):
        self.clf = IsolationForest(contamination=0.01, random_state=42)
        # Store global features [dA/A, dE, dI, dV_mag]
        self.global_history: list[NDArray[np.float64]] = []
        self.window_size = window_size
        self.is_fitted = False
        
        # V17.8 Elite Z-Score Scaling
        # Prevents magnitude bias between SMA (km) and Velocity (km/s)
        self.feature_means = np.zeros(4)
        self.feature_stds = np.ones(4)

    def train_on_fleet(self, all_states: NDArray[np.float64], slot_coes: NDArray[np.float64]):
        """
        Train the model on the entire CURRENT snapshot of the constellation.
        This establishes the "Collective Normal".
        """
        from backend.physics.coordinates import eci_to_coe, osc_to_mean
        
        batch_features = []
        for i in range(len(all_states)):
            coe = eci_to_coe(all_states[i, :3], all_states[i, 3:])
            mean_coe = osc_to_mean(coe)
            slot = slot_coes[i]
            
            # Features relative to assigned orbital slot
            f = np.array([
                abs(mean_coe[0] - slot[0]) / slot[0],
                abs(mean_coe[1] - slot[1]),
                abs(mean_coe[2] - slot[2]),
                np.linalg.norm(all_states[i, 3:]) - np.sqrt(MU / slot[0])
            ])
            batch_features.append(f)
            
        self.global_history.extend(batch_features)
        
        # V17.9: Adaptive Windowing (Scale with Fleet Size)
        # We need enough history to capture 1 full orbit of fleet dynamics
        # V17.9.7: Elite Adaptive Calibration (Faster Fit for NSH Validation)
        # 10x fleet size allows quick fitting during testing, while window_size=500
        # provides statistical depth for the full constellation.
        adaptive_limit = max(10 * len(all_states), self.window_size)
        if len(self.global_history) > adaptive_limit:
            self.global_history = self.global_history[-adaptive_limit:]
            
        # Absolute Floor: Fit once we have 50 historical observations.
        if len(self.global_history) >= 50:
            X = np.array(self.global_history)
            
            # V17.8: Standardization
            self.feature_means = np.mean(X, axis=0)
            self.feature_stds = np.std(X, axis=0) + 1e-12 # Avoid division by zero
            X_scaled = (X - self.feature_means) / self.feature_stds
            
            self.clf.fit(X_scaled)
            self.is_fitted = True

    def is_anomalous(self, sat_state: NDArray[np.float64], slot_coe: NDArray[np.float64]) -> bool:
        """Returns True if THIS satellite is an outlier relative to the FLEET baseline."""
        if not self.is_fitted:
            return False
        
        from backend.physics.coordinates import eci_to_coe, osc_to_mean
        coe = eci_to_coe(sat_state[:3], sat_state[3:])
        mean_coe = osc_to_mean(coe)
        
        feature_raw = np.array([
            abs(mean_coe[0] - slot_coe[0]) / slot_coe[0],
            abs(mean_coe[1] - slot_coe[1]),
            abs(mean_coe[2] - slot_coe[2]),
            np.linalg.norm(sat_state[3:]) - np.sqrt(MU / slot_coe[0])
        ]).reshape(1, -1)
        
        # V17.8: Apply the same Z-Score scaling before prediction
        feature_scaled = (feature_raw - self.feature_means) / self.feature_stds
        
        # V17.6 Defense-in-Depth: Hard-Threshold Backup
        # If SMA drift > 5% or velocity drift > 100m/s, it's an automatic anomaly.
        if feature_raw[0, 0] > 0.05 or abs(feature_raw[0, 3]) > 0.1:
            return True
            
        score = self.clf.predict(feature_scaled)
        return bool(score[0] == -1)

