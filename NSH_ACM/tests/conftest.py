# Tests/conftest.py
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import MU, R_E, A_NOM_KM


@pytest.fixture
def nominal_sat_state() -> np.ndarray:
    """Circular orbit at 500km altitude."""
    r = A_NOM_KM
    v = np.sqrt(MU / r)
    return np.array([r, 0.0, 0.0, 0.0, v, 0.0])


@pytest.fixture
def client() -> TestClient:
    """FastAPI test client."""
    from backend.main import app
    return TestClient(app)


@pytest.fixture
def cdm_scenario() -> dict:
    """Head-on conjunction scenario."""
    r = A_NOM_KM
    v = np.sqrt(MU / r)
    return {
        'sat': np.array([r, 0.0, 0.0, 0.0, v, 0.0]),
        'deb': np.array([r, 0.05, 0.0, 0.0, -v, 0.0]),
        'tca': 120.0,
        'miss_km': 0.05,
    }
