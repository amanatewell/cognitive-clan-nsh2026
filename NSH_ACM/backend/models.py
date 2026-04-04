# Backend/models.py — Pydantic v2 schemas for all API endpoints
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


# ── Shared ──
class Vec3(BaseModel):
    """3D vector (km or km/s)."""
    x: float = Field(allow_inf_nan=False, ge=-1e9, le=1e9)
    y: float = Field(allow_inf_nan=False, ge=-1e9, le=1e9)
    z: float = Field(allow_inf_nan=False, ge=-1e9, le=1e9)


# ── Telemetry ──
class SpaceObject(BaseModel):
    """Single space object from telemetry feed."""
    id: str
    type: str = Field(..., pattern='^(SATELLITE|DEBRIS)$')
    r: Vec3
    v: Vec3


class TelemetryRequest(BaseModel):
    """POST /api/telemetry request body."""
    timestamp: str
    objects: List[SpaceObject] = Field(..., max_length=15000)


class TelemetryResponse(BaseModel):
    """POST /api/telemetry response body."""
    status: str
    processed_count: int
    active_cdm_warnings: int


# ── Maneuver ──
class BurnCommand(BaseModel):
    """Single burn in a maneuver sequence."""
    burn_id: str = 'MANUAL'
    burnTime: datetime
    deltaV_vector: Vec3


class ManeuverRequest(BaseModel):
    """POST /api/maneuver/schedule request body."""
    satelliteId: str
    maneuver_sequence: List[BurnCommand] = Field(..., max_length=100)


class FuelValidation(BaseModel):
    """Fuel / LOS validation result."""
    ground_station_los: bool
    sufficient_fuel: bool
    projected_mass_remaining_kg: float


class ManeuverResponse(BaseModel):
    """POST /api/maneuver/schedule response body."""
    status: str  # SCHEDULED | REJECTED
    reason: Optional[str] = None # V14 Diagnostic
    validation: Optional[FuelValidation] = None


# ── Simulation ──
class SimulateRequest(BaseModel):
    """POST /api/simulate/step request body."""
    step_seconds: int = Field(default=60, ge=1, le=86400)


class SimulateResponse(BaseModel):
    """POST /api/simulate/step response body."""
    status: str
    new_timestamp: str
    collisions_detected: int
    maneuvers_executed: int
    tick_ms: int
