from datetime import datetime
from pydantic import BaseModel, Field


class TelemetryMessage(BaseModel):
    """One CAN-bus snapshot from a connected vehicle (1 Hz)."""
    vin: str
    ts: datetime
    battery_voltage: float = Field(description="12V battery voltage")
    brake_pressure_bar: float
    coolant_temp_c: float
    engine_rpm: int
    odometer_km: float
    dtc_codes: list[str] = []


class Alert(BaseModel):
    vin: str
    component: str
    anomaly_score: float
    failure_window_days: tuple[int, int]
    recommended_action: str
    created_at: datetime
