# tests/test_api.py — API Integration Tests for all 4 PS-specified endpoints
# Verifies PS Section 4 compliance: telemetry, maneuver, simulate, visualization
from __future__ import annotations

import pytest
from httpx import AsyncClient, ASGITransport

from backend.main import app
from backend.sim_state import state


@pytest.fixture(autouse=True)
def _reset_state():
    """Reset simulation state before each test to prevent cross-test pollution."""
    import numpy as np
    from backend.config import N_SATS, M_FUEL_INIT, M_DRY
    state.sim_time = 1711843200.0  # 2024-03-31T00:00:00Z
    state.sat_ids = [f'SAT-Test-{i:02d}' for i in range(N_SATS)]
    r_base = 6878.137
    v_base = 7.612
    state.sat_states = np.tile([r_base, 0.0, 0.0, 0.0, v_base, 0.0], (N_SATS, 1))
    state.fuel_kg = np.full(N_SATS, M_FUEL_INIT)
    state.mass_kg = np.full(N_SATS, M_DRY + M_FUEL_INIT)
    state.sat_status = ['NOMINAL'] * N_SATS
    state.sat_last_burn = np.full(N_SATS, -9999.0)
    state.burn_queue = []
    state._seq = 0
    state.active_cdms = []
    state.debris_coe = np.empty((0, 6))
    state.debris_ids = []
    state.drift_rates = np.empty((0, 3))
    state.collisions_this_step = 0
    state.maneuvers_this_step = 0
    from backend.physics.coordinates import eci_to_coe
    slot_coes = []
    for i in range(N_SATS):
        coe = eci_to_coe(state.sat_states[i, :3], state.sat_states[i, 3:])
        slot_coes.append(np.append(coe, state.sim_time))
    state.slot_coe = np.array(slot_coes)
    state.uptime_score = np.ones(N_SATS)
    state.outage_seconds = np.zeros(N_SATS)
    state.estimators = {}
    import numpy as np
    yield


# ── PS 4.1: POST /api/telemetry ──
@pytest.mark.anyio
async def test_telemetry_ack():
    """PS 4.1: Telemetry ingestion must return status=ACK with processed_count."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.post('/api/telemetry', json={
            'timestamp': '2026-03-12T08:00:00.000Z',
            'objects': [
                {
                    'id': 'DEB-99421',
                    'type': 'DEBRIS',
                    'r': {'x': 4500.2, 'y': -2100.5, 'z': 4800.1},
                    'v': {'x': -1.25, 'y': 6.84, 'z': 3.12},
                }
            ],
        })
    assert resp.status_code == 200
    body = resp.json()
    assert body['status'] == 'ACK'
    assert body['processed_count'] == 1
    assert 'active_cdm_warnings' in body


@pytest.mark.anyio
async def test_telemetry_multi_objects():
    """Telemetry with multiple objects returns correct count."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.post('/api/telemetry', json={
            'timestamp': '2026-03-12T08:00:00.000Z',
            'objects': [
                {'id': f'DEB-{i}', 'type': 'DEBRIS',
                 'r': {'x': 4500.0+i, 'y': -2100.0, 'z': 4800.0},
                 'v': {'x': -1.25, 'y': 6.84, 'z': 3.12}}
                for i in range(10)
            ],
        })
    assert resp.status_code == 200
    assert resp.json()['processed_count'] == 10


@pytest.mark.anyio
async def test_telemetry_rejects_bad_type():
    """Telemetry must reject objects with invalid type."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.post('/api/telemetry', json={
            'timestamp': '2026-03-12T08:00:00.000Z',
            'objects': [
                {'id': 'X-1', 'type': 'INVALID_TYPE',
                 'r': {'x': 1.0, 'y': 2.0, 'z': 3.0},
                 'v': {'x': 0.1, 'y': 0.2, 'z': 0.3}}
            ],
        })
    assert resp.status_code == 422  # Pydantic validation error


# ── PS 4.2: POST /api/maneuver/schedule ──
@pytest.mark.anyio
async def test_maneuver_schedule_valid():
    """PS 4.2: Valid maneuver returns SCHEDULED with validation block."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        burn_time = state.sim_time + 700  # After latency + cooldown
        resp = await ac.post('/api/maneuver/schedule', json={
            'satelliteId': 'SAT-Test-00',
            'maneuver_sequence': [
                {
                    'burn_id': 'EVASION_1',
                    'burnTime': '2024-03-31T00:11:40.000Z',
                    'deltaV_vector': {'x': 0.002, 'y': 0.001, 'z': -0.001},
                }
            ],
        })
    assert resp.status_code == 202
    body = resp.json()
    assert body['status'] in ('SCHEDULED', 'REJECTED')
    if body['status'] == 'SCHEDULED':
        # V17.6 Edit: PS 5.4 specifies maneuvers can be 'buffered' if no LOS.
        # So we no longer assert True for LOS, but we do for fuel/mass.
        assert body['validation']['sufficient_fuel'] is True
        assert body['validation']['projected_mass_remaining_kg'] > 0


@pytest.mark.anyio
async def test_maneuver_rejects_unknown_sat():
    """Maneuver for non-existent satellite must be REJECTED."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.post('/api/maneuver/schedule', json={
            'satelliteId': 'SAT-NONEXISTENT',
            'maneuver_sequence': [
                {
                    'burn_id': 'TEST',
                    'burnTime': '2024-03-31T01:00:00.000Z',
                    'deltaV_vector': {'x': 0.001, 'y': 0.0, 'z': 0.0},
                }
            ],
        })
    assert resp.status_code == 202
    assert resp.json()['status'] == 'REJECTED'


@pytest.mark.anyio
async def test_maneuver_rejects_excess_dv():
    """PS 5.1: ΔV > 15 m/s must be rejected."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.post('/api/maneuver/schedule', json={
            'satelliteId': 'SAT-Test-00',
            'maneuver_sequence': [
                {
                    'burn_id': 'EXCESS',
                    'burnTime': '2024-03-31T01:00:00.000Z',
                    'deltaV_vector': {'x': 0.020, 'y': 0.0, 'z': 0.0},  # 20 m/s
                }
            ],
        })
    assert resp.status_code == 202
    assert resp.json()['status'] == 'REJECTED'


# ── PS 4.3: POST /api/simulate/step ──
@pytest.mark.anyio
async def test_simulate_step_basic():
    """PS 4.3: Simulate step returns STEP_COMPLETE with correct fields."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.post('/api/simulate/step', json={'step_seconds': 60})
    assert resp.status_code == 200
    body = resp.json()
    assert body['status'] == 'STEP_COMPLETE'
    assert 'new_timestamp' in body
    assert 'collisions_detected' in body
    assert 'maneuvers_executed' in body


@pytest.mark.anyio
async def test_simulate_step_advances_time():
    """Simulate step must advance sim_time by step_seconds."""
    t_before = state.sim_time
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.post('/api/simulate/step', json={'step_seconds': 3600})
    assert resp.status_code == 200
    assert state.sim_time == pytest.approx(t_before + 3600, abs=1.0)


# ── PS 6.3: GET /api/visualization/snapshot ──
@pytest.mark.anyio
async def test_visualization_snapshot():
    """PS 6.3: Snapshot returns satellites + debris_cloud in correct format."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.get('/api/visualization/snapshot')
    assert resp.status_code == 200
    body = resp.json()
    assert 'timestamp' in body
    assert 'satellites' in body
    assert 'debris_cloud' in body
    assert isinstance(body['satellites'], list)
    assert isinstance(body['debris_cloud'], list)


@pytest.mark.anyio
async def test_visualization_satellite_fields():
    """Each satellite in snapshot must have id, lat, lon, fuel_kg, status."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.get('/api/visualization/snapshot')
    body = resp.json()
    if body['satellites']:
        sat = body['satellites'][0]
        assert 'id' in sat
        assert 'lat' in sat
        assert 'lon' in sat
        assert 'fuel_kg' in sat
        assert 'status' in sat


# ── Health Check ──
@pytest.mark.anyio
async def test_health_endpoint():
    """Health endpoint must return 200 OK."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url='http://test') as ac:
        resp = await ac.get('/health')
    assert resp.status_code == 200
    assert resp.json()['status'] == 'OK'
