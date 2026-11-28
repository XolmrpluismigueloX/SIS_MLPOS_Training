"""Esquemas Pydantic de entrada y salida para la API FastAPI."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
    algorithm: str | None = None


class ModelInfoResponse(BaseModel):
    version_id: str
    algorithm: str
    created_at: str
    last_train_period: str
    feature_count: int
    feature_columns: list[str]
    metrics: dict[str, float]
    top_feature_importances: dict[str, float]


class PredictRequest(BaseModel):
    horizon: int = Field(default=3, ge=1, le=24, description="Numero de meses a pronosticar.")
    region: str | None = Field(default=None, description="Filtro opcional de region (ej. LIMA).")
    nivel_eess: str | None = Field(default=None, description="Filtro opcional de nivel EESS (0, I, II, III).")


class PredictionItem(BaseModel):
    region: str
    nivel_eess: str
    periodo: str
    horizon_step: int
    predicted_atenciones: float


class PredictResponse(BaseModel):
    model_version: str
    horizon: int
    count: int
    predictions: list[PredictionItem]


class ReloadResponse(BaseModel):
    status: str
    model_version: str
    algorithm: str
    metadata: dict[str, Any]
