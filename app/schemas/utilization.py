from pydantic import BaseModel, ConfigDict, field_validator
from typing import Dict, Optional
from datetime import datetime


class MachineUtilizationItem(BaseModel):
    runtime: float
    downtime: float
    idle: float = 0.0
    total_available_time: float
    total_available_time_formatted: str
    utilization_percent: float
    undetected_time: float
    offline_time: float = 0.0
    total_time: float = 0.0
    product_count: Optional[int] = None


class UtilizationSyncRequest(BaseModel):
    data: Dict[str, MachineUtilizationItem]


class MachineUtilizationDBResponse(BaseModel):
    mc_id: str
    runtime: float
    downtime: float
    idle: float = 0.0
    total_available_time: float
    total_available_time_formatted: str
    utilization_percent: float
    undetected_time: float
    offline_time: float = 0.0
    total_time: float = 0.0
    product_count: int = 0
    updated_at: datetime
    image_url: Optional[str] = None

    @field_validator("product_count", mode="before")
    @classmethod
    def _coerce_none_product_count(cls, v):
        return 0 if v is None else v

    model_config = ConfigDict(from_attributes=True)


class UtilizationHistoryItem(BaseModel):
    mc_id: str
    runtime_seconds: float
    downtime_seconds: float
    idle_seconds: float
    total_seconds: float
    utilization_percent: float
