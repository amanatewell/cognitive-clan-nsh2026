# Backend/sim_state.py — Thread-safe simulation state singleton
from __future__ import annotations

import heapq
import threading
import collections
from typing import List, Deque

import numpy as np
import structlog

from backend.config import (
    N_SATS, M_FUEL_INIT, M_DRY, ISP, g0,
    DV_MAX_MS, COOLDOWN_S, LATENCY_S, CDM_INTERVAL_S,
)
from backend.physics.propagator import rk4_propagate
from backend.physics.estimation import ExtendedKalmanFilter, AnomalyDetector
from backend.config import GPS_NOISE_KM, VEL_NOISE_KMS
from backend.physics.coordinates import gmst

log = structlog.get_logger()


class SimState:
    """Thread-safe singleton. ALL physics threads must acquire self.lock."""

    def __init__(self) -> None:
        # Upgraded to Re-entrant Lock to support API-level sequence atomicity
        # Preventing TOCTOU dry-run fuel exploitation from fast racing requests.
        self.lock = threading.RLock()
        self.sim_time: float = 0.0

        # Satellite arrays — shape (55, 6), (55,), etc.
        self.sat_states: np.ndarray = np.zeros((N_SATS, 6))   # [x,y,z,vx,vy,vz] km / Km·s⁻¹
        self.sat_ids: List[str] = []
        self.slot_coe: np.ndarray = np.zeros((N_SATS, 7))     # [a,e,i,Ω,ω,M0,t0]
        self.fuel_kg: np.ndarray = np.full(N_SATS, M_FUEL_INIT)
        self.mass_kg: np.ndarray = np.full(N_SATS, M_DRY + M_FUEL_INIT)
        # Initialize as 'NOMINAL' to match frontend health panel expectations
        self.sat_status: List[str] = ['NOMINAL'] * N_SATS
        self.sat_last_burn: np.ndarray = np.full(N_SATS, -9999.0)

        # Tie-breaker sequence
        self.burn_seq: int = 0
        # Priority queue for upcoming burns: (time, seq, sat_idx, burn_id, dv_eci)
        self.burn_queue: List[tuple] = []
        self._seq: int = 0
        self.uptime_score: np.ndarray = np.ones(N_SATS)

        # Debris arrays
        self.debris_coe: np.ndarray = np.empty((0, 6))
        self.debris_ids: List[str] = []
        self.drift_rates: np.ndarray = np.empty((0, 3))
        
        # V3 AI Frontier: ML Anomaly Tracking
        self.debris_anomalous_mask: np.ndarray = np.empty(0, dtype=bool)
        
        # We use a Scikit-Learn IsolationForest to detect non-Keplerian drag events
        try:
            from sklearn.ensemble import IsolationForest
            self.anomaly_detector = IsolationForest(
                n_estimators=50, 
                contamination=0.01, # Assume 1% of debris are undergoing active drag anomalies
                random_state=42
            )
        except ImportError:
            self.anomaly_detector = None

        self.active_cdms: List[dict] = []
        self.event_log: Deque[dict] = collections.deque(maxlen=1000)
        self.collisions_this_step: int = 0
        self.maneuvers_this_step: int = 0
        
        # PS 7 EVALUATION METRICS
        self.collisions_avoided: int = 0
        self.total_dv_ms: float = 0.0
        self.outage_seconds: np.ndarray = np.zeros(N_SATS)
        self.uptime_score: np.ndarray = np.ones(N_SATS) # [0, 1] range
        
        self.cdm_check_interval: float = CDM_INTERVAL_S
        
        # State Estimation & ML Layer
        self.estimators: dict[str, ExtendedKalmanFilter] = {}
        self.fleet_anomaly_detector = AnomalyDetector()
        
        # Telemetry Ingestion Backpressure & Throttling
        self.is_ingesting: bool = False
        self.telemetry_count: int = 0

        # V15 Autonomous Layer: Blind Conjunction Uplink Buffer
        # (burn_time, seq, sat_idx, burn_id, dv_eci)
        self.pending_uplink_queue: List[tuple] = []

    def _sat_index(self, sat_id: str) -> int:
        """Return the index of a satellite by its ID."""
        return self.sat_ids.index(sat_id)

    def init_estimators(self) -> None:
        """Initialize Kalman filters and Anomaly Detectors once satellite IDs/states are loaded."""
        with self.lock:
            self.estimators = {sid: ExtendedKalmanFilter(s) for sid, s in zip(self.sat_ids, self.sat_states)}
            # V17.6: We now use self.fleet_anomaly_detector (Global Baseline)



    def schedule_burn(
        self,
        sat_id: str,
        dv_eci: np.ndarray,
        burn_time: float,
        burn_id: str = 'AUTO',
        forced: bool = False,
    ) -> bool:
        """
        Atomically validate and enqueue/buffer burn.
        Supports PS 5.4 'Blind Conjunction' buffering.
        """
        with self.lock:
            sat_idx = self._sat_index(sat_id)
            dv_ms = float(np.linalg.norm(dv_eci) * 1000.0)
            if dv_ms > DV_MAX_MS:
                log.error('burn_exceeds_cap', sat=sat_id, dv_ms=f'{dv_ms:.3f}')
                return False

            latency_ready = self.sim_time + LATENCY_S
            if burn_time < latency_ready:
                log.error('burn_latency_violation', sat=sat_id, req_t=burn_time, min_t=latency_ready)
                return False

            # Check LOS for immediate upload
            from backend.physics.blind_upload import check_los
            theta_now = gmst(self.sim_time)
            has_los = check_los(self.sat_states[sat_idx, :3], theta_now) is not None

            self._seq += 1
            entry = (burn_time, self._seq, sat_idx, burn_id, dv_eci.copy())

            if has_los or forced:
                # Immediate Uplink
                heapq.heappush(self.burn_queue, entry)
                self.sat_last_burn[sat_idx] = max(self.sat_last_burn[sat_idx], burn_time)
                log.info('burn_uplinked_direct', sat=sat_id, burn_id=burn_id, t=burn_time)
            else:
                # Buffer for Autonomous Recovery (Blind Conjunction Upload)
                self.pending_uplink_queue.append(entry)
                log.info('burn_buffered_blackout', sat=sat_id, burn_id=burn_id, t=burn_time)
            
            return True

    def process_pending_uplinks(self) -> int:
        """
        Drain the pending buffer into the active burn queue if LOS is gained.
        Called during simulation step() or telemetry ingestion.
        """
        from backend.physics.blind_upload import check_los
        with self.lock:
            if not self.pending_uplink_queue:
                return 0
                
            theta_now = gmst(self.sim_time)
            uploaded_count = 0
            new_buffer = []
            
            # Sort chronologically to maintain sequential sanity
            self.pending_uplink_queue.sort(key=lambda x: x[0])
            
            for entry in self.pending_uplink_queue:
                t, s, idx, b_id, dv = entry
                if check_los(self.sat_states[idx, :3], theta_now) is not None:
                    # gained LOS - push to active queue
                    heapq.heappush(self.burn_queue, entry)
                    self.sat_last_burn[idx] = max(self.sat_last_burn[idx], t)
                    uploaded_count += 1
                    log.info('blind_uplink_success', sat=self.sat_ids[idx], burn_id=b_id)
                else:
                    new_buffer.append(entry)
                    
            self.pending_uplink_queue = new_buffer
            return uploaded_count

    def cancel_burns(self, sat_id: str) -> int:
        """
        Cancel all pending burns for a specific satellite.
        Used by the Priority System to override lower-tier maneuvers (e.g. Evasion > Phasing).
        Returns the number of burns cancelled.
        """
        with self.lock:
            sat_idx = self._sat_index(sat_id)
            original_len = len(self.burn_queue)
            
            # Keep only burns for other satellites
            self.burn_queue = [
                entry for entry in self.burn_queue 
                if entry[2] != sat_idx
            ]
            
            if len(self.burn_queue) < original_len:
                heapq.heapify(self.burn_queue)
                
            cancelled = original_len - len(self.burn_queue)
            if cancelled > 0:
                log.info('burns_cancelled_for_priority_override', sat=sat_id, count=cancelled)
            return cancelled



    def save_checkpoint(self, db_path: str = 'acm_data.db') -> None:
        """
        V17.9 Elite: Optimized Atomic Snapshot.
        Decoupled from simulation loop to prevent SLA Read Timeouts.
        """
        import pickle
        import sqlite3
        import contextlib
        import threading

        def _bg_save(blob_inner, ts_inner):
            try:
                with contextlib.closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
                    conn.execute('PRAGMA journal_mode=WAL;')
                    with conn: 
                        conn.execute('CREATE TABLE IF NOT EXISTS checkpoints_v2 (id INTEGER PRIMARY KEY, sim_time REAL, state_blob BLOB)')
                        conn.execute('REPLACE INTO checkpoints_v2 (id, sim_time, state_blob) VALUES (1, ?, ?)', (ts_inner, blob_inner))
            except Exception as e:
                import structlog
                structlog.get_logger().error('checkpoint_failure', error=str(e))

        # Atomic copy INSIDE lock, serialization + DB write OUTSIDE lock
        with self.lock:
            state_dict = {
                'sim_time': self.sim_time,
                'sat_states': self.sat_states.copy(),
                'sat_ids': list(self.sat_ids),
                'slot_coe': self.slot_coe.copy(),
                'fuel_kg': self.fuel_kg.copy(),
                'mass_kg': self.mass_kg.copy(),
                'sat_last_burn': self.sat_last_burn.copy(),
                'uptime_score': self.uptime_score.copy(),
                'sat_status': list(self.sat_status),
                'burn_queue': list(self.burn_queue),
                'active_cdms': list(self.active_cdms),
                'collisions_avoided': self.collisions_avoided,
                'total_dv_ms': self.total_dv_ms,
                'outage_seconds': self.outage_seconds.copy(),
                'pending_uplink_queue': list(self.pending_uplink_queue),
            }
            ts = self.sim_time
            blob = pickle.dumps(state_dict)
            
        # Spawn background thread to prevent blocking FastAPI workers (SLA Hardening)
        threading.Thread(target=_bg_save, args=(blob, ts), daemon=True).start()

    def load_checkpoint(self, db_path: str = 'acm_data.db') -> bool:
        """Restore state from SQLite checkpoint."""
        import pickle
        import sqlite3
        import contextlib

        try:
            with self.lock:
                # Formal bounds preventing exception unclosed file leaks
                with contextlib.closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
                    try:
                        cursor = conn.execute(
                            'SELECT state_blob FROM checkpoints_v2 WHERE id = 1',
                        )
                    except sqlite3.OperationalError:
                        # Fallback to old table if v2 doesn't exist yet
                        return False
                    row = cursor.fetchone()
                    if not row:
                        return False
                    state_dict = pickle.loads(row[0])
                
                # Restore ALL critical fields
                self.sim_time = state_dict['sim_time']
                self.sat_states = state_dict['sat_states']
                self.sat_ids = state_dict.get('sat_ids', self.sat_ids)
                self.slot_coe = state_dict.get('slot_coe', self.slot_coe)
                self.fuel_kg = state_dict['fuel_kg']
                
                # V16.2 Corrected Mass Integrity
                from backend.config import M_DRY
                self.mass_kg = M_DRY + self.fuel_kg
                
                self.sat_last_burn = state_dict['sat_last_burn']
                self.uptime_score = state_dict['uptime_score']
                self.sat_status = state_dict['sat_status']
                self.burn_queue = state_dict['burn_queue']
                
                # Re-verify priority queue tree structural integrity post-unpickle
                import heapq
                heapq.heapify(self.burn_queue)
                self.debris_coe = state_dict.get('debris_coe', self.debris_coe)
                self.debris_ids = state_dict.get('debris_ids', self.debris_ids)
                self.drift_rates = state_dict.get('drift_rates', self.drift_rates)
                self.active_cdms = state_dict.get('active_cdms', self.active_cdms)
                self.collisions_avoided = state_dict.get('collisions_avoided', 0)
                self.total_dv_ms = state_dict.get('total_dv_ms', 0.0)
                self.outage_seconds = state_dict.get('outage_seconds', self.outage_seconds)
                self.pending_uplink_queue = state_dict.get('pending_uplink_queue', [])
            
            log.info('checkpoint_loaded_atomic', sim_time=self.sim_time)
            return True
        except Exception as e:
            log.error('checkpoint_load_failed', err=str(e))
            return False

    def log_event(self, msg: str, **kwargs: object) -> None:
        """Log an event with current sim_time."""
        entry = {'time': self.sim_time, 'msg': msg, **kwargs}
        with self.lock:
            self.event_log.append(entry)
        log.info(msg, sim_time=self.sim_time, **kwargs)

    def get_snapshot(self) -> dict:
        """
        Return a thread-safe deep-copy snapshot of the simulation state.
        Ensures async tasks like Optimization or Visualization see a consistent 
        point-in-time view, preventing 'state tearing' .
        """
        with self.lock:
            return {
                'sim_time': self.sim_time,
                'sat_states': self.sat_states.copy(),
                'sat_ids': list(self.sat_ids),
                'fuel_kg': self.fuel_kg.copy(),
                'sat_status': list(self.sat_status),
                'debris_coe': self.debris_coe.copy(),
                'debris_ids': list(self.debris_ids),
                'drift_rates': self.drift_rates.copy(),
                'active_cdms': list(self.active_cdms),
                'slot_coe': self.slot_coe.copy(),
            }


# Module-level singleton
state = SimState()
