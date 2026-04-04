# Stress_test.py — Run 3 consecutive times before submission. All must pass.
from __future__ import annotations

import sys
import time

import numpy as np
import requests

BASE = 'http://localhost:8000'
N_DEBRIS = 10000
TICK_MAX_MS = 500
FAILS: list[str] = []


def chk(cond: bool, msg: str) -> None:
    if not cond:
        FAILS.append(msg)
        print(f'  FAIL: {msg}')
    else:
        print(f'  PASS: {msg}')


def gen_debris(n: int) -> list[dict]:
    rng = np.random.default_rng(42)
    objs = []
    for i in range(n):
        r = 6378.137 + rng.uniform(400, 600)
        v = np.sqrt(398600.4418 / r)
        objs.append({
            'id': f'DEB-{i:05d}',
            'type': 'DEBRIS',
            'r': {
                'x': float(r),
                'y': float(rng.uniform(-50, 50)),
                'z': float(rng.uniform(-50, 50)),
            },
            'v': {
                'x': float(rng.uniform(-0.3, 0.3)),
                'y': float(v + rng.uniform(-0.05, 0.05)),
                'z': 0.0,
            },
        })
    return objs


if __name__ == "__main__":
    print('=== NSH 2026 STRESS TEST ===\n')

    print('Test 1: Health endpoint')
    try:
        r = requests.get(f'{BASE}/health', timeout=5)
        chk(r.status_code == 200, 'GET /health returns 200')
        chk('status' in r.json(), 'Health has status field')
        chk(r.json().get('status') == 'OK', 'status is OK')
    except Exception as e:
        chk(False, f'Health endpoint unreachable: {e}')

    print('\nTest 2: Debris bulk ingestion')
    try:
        t0 = time.time()
        r = requests.post(
            f'{BASE}/api/telemetry',
            json={'timestamp': '2026-03-12T08:00:00Z', 'objects': gen_debris(N_DEBRIS)},
            timeout=60,
        )
        elapsed = time.time() - t0
        chk(r.status_code == 200, 'Debris ingestion 200')
        chk(elapsed < 30.0, f'Ingest time {elapsed:.2f}s (limit 30s)')
    except Exception as e:
        chk(False, f'Ingestion failed: {e}')

    print('\nTest 3: simulate/step × 3 (each < 500ms with 10k debris)')
    try:
        for trial in range(1, 4):
            t0 = time.time()
            r = requests.post(
                f'{BASE}/api/simulate/step',
                json={'step_seconds': 60},
                timeout=10,
            )
            ms = int((time.time() - t0) * 1000)
            chk(r.status_code == 200, f'Trial {trial}: step returns 200')
            chk(r.json().get('status') == 'STEP_COMPLETE', f'Trial {trial}: STEP_COMPLETE')
            chk(ms < TICK_MAX_MS, f'Trial {trial}: tick {ms}ms (limit {TICK_MAX_MS}ms)')
    except Exception as e:
        chk(False, f'Simulation failed: {e}')

    print('\nTest 4: Visualization snapshot structure')
    try:
        r = requests.get(f'{BASE}/api/visualization/snapshot', timeout=5)
        chk(r.status_code == 200, 'Snapshot returns 200')
        snap = r.json()
        chk('satellites' in snap, 'Snapshot has satellites key')
        chk('debris_cloud' in snap, 'Snapshot has debris_cloud key')
        chk('cdm_warnings' in snap, 'Snapshot has cdm_warnings key')
    except Exception as e:
        chk(False, f'Snapshot failed: {e}')

    print('\nTest 5: Maneuver endpoint reachable')
    try:
        r = requests.post(
            f'{BASE}/api/maneuver/schedule',
            json={
                'satelliteId': 'SAT-Alpha-01',
                'maneuver_sequence': [{
                    'burn_id': 'STRESS_BURN',
                    'burnTime': '2026-03-12T09:00:10Z',
                    'deltaV_vector': {'x': 0.001, 'y': 0.005, 'z': -0.001},
                }],
            },
            timeout=5,
        )
        chk(r.status_code in (200, 202, 422, 400), 'Maneuver endpoint reachable')
    except Exception as e:
        chk(False, f'Maneuver endpoint unreachable: {e}')

    print()
    if FAILS:
        print(f'RESULT: {len(FAILS)} FAILURE(S):')
        for f in FAILS:
            print(f'  - {f}')
        sys.exit(1)
    else:
        print('RESULT: ALL TESTS PASSED — ready for submission')
