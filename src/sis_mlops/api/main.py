"""Servicio FastAPI con endpoints /health, /model/info, /predict y /model/reload."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, status

from sis_mlops.api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)
from sis_mlops.exceptions import InferenceError, ModelNotFoundError
from sis_mlops.inference.predictor import RecursiveForecaster
from sis_mlops.logging_config import get_logger, setup_logging
from sis_mlops.persistence.joblib_manager import extract_bundle_metadata, load_model_bundle
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.settings import AppConfig, EnvSettings, load_config, load_settings
from sis_mlops.training.trainer import ModelBundle

logger = get_logger(__name__)


class ModelState:
    """Mantiene en memoria el modelo champion activo y la historia mensual para inferencia."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.bundle: ModelBundle | None = None
        self.history_df: pd.DataFrame | None = None

    def load(self) -> ModelBundle:
        registry = LocalModelRegistry(self.config.paths.registry_dir)
        try:
            self.bundle = registry.load_champion()
        except ModelNotFoundError:
            latest = self.config.paths.models_dir / "latest_model.joblib"
            self.bundle = load_model_bundle(latest)

        history_path = self.config.paths.interim_dir / "atenciones_monthly.parquet"
        if history_path.exists():
            self.history_df = pd.read_parquet(history_path)
        else:
            self.history_df = None

        logger.info("API cargo modelo version=%s (%s)", self.bundle.version_id, self.bundle.algorithm)
        return self.bundle


def create_app(
    config: AppConfig | None = None,
    settings: EnvSettings | None = None,
) -> FastAPI:
    """Factory de la aplicacion FastAPI (facilita pruebas con configuraciones aisladas)."""
    cfg = config or load_config()
    env = settings or load_settings()
    setup_logging(level=env.log_level, log_dir=cfg.paths.logs_dir)

    state = ModelState(cfg)
    try:
        state.load()
    except Exception as exc:
        logger.warning("API iniciada sin modelo precargado (ejecute pipeline/train): %s", exc)

    app = FastAPI(
        title=cfg.api.title,
        version=cfg.api.version,
        description="API de pronostico mensual de atenciones del Seguro Integral de Salud (SIS).",
    )
    app.state.model_state = state

    def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        if env.api_key and x_api_key != env.api_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="API key invalida o ausente.",
            )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        loaded = state.bundle is not None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            model_loaded=loaded,
            model_version=state.bundle.version_id if state.bundle else None,
            algorithm=state.bundle.algorithm if state.bundle else None,
        )

    @app.get(
        "/model/info",
        response_model=ModelInfoResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["model"],
    )
    def model_info() -> ModelInfoResponse:
        if state.bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No hay ningun modelo cargado.",
            )
        b = state.bundle
        return ModelInfoResponse(
            version_id=b.version_id,
            algorithm=b.algorithm,
            created_at=b.created_at,
            last_train_period=b.last_train_period,
            feature_count=len(b.feature_columns),
            feature_columns=b.feature_columns,
            metrics=b.metrics,
            top_feature_importances=dict(list(b.feature_importances.items())[:10]),
        )

    @app.post(
        "/predict",
        response_model=PredictResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["inference"],
    )
    def predict(payload: PredictRequest) -> PredictResponse:
        if state.bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No hay ningun modelo cargado.",
            )
        if state.history_df is None:
            history_path = Path(cfg.paths.interim_dir) / "atenciones_monthly.parquet"
            if not history_path.exists():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="No existe el historico mensual preprocesado para generar pronosticos.",
                )
            state.history_df = pd.read_parquet(history_path)

        forecaster = RecursiveForecaster(state.bundle, cfg)
        try:
            preds_df = forecaster.forecast(
                history_df=state.history_df,
                horizon=payload.horizon,
                region=payload.region,
                nivel_eess=payload.nivel_eess,
            )
        except InferenceError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        items = [
            PredictionItem(
                region=str(row["region"]),
                nivel_eess=str(row["nivel_eess"]),
                periodo=pd.Timestamp(row["periodo"]).strftime("%Y-%m-%d"),
                horizon_step=int(row["horizon_step"]),
                predicted_atenciones=float(row["predicted_atenciones"]),
            )
            for _, row in preds_df.iterrows()
        ]
        return PredictResponse(
            model_version=state.bundle.version_id,
            horizon=payload.horizon,
            count=len(items),
            predictions=items,
        )

    @app.post(
        "/model/reload",
        response_model=ReloadResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["model"],
    )
    def reload_model() -> ReloadResponse:
        try:
            bundle = state.load()
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        meta: dict[str, Any] = extract_bundle_metadata(bundle)
        return ReloadResponse(
            status="reloaded",
            model_version=bundle.version_id,
            algorithm=bundle.algorithm,
            metadata=meta,
        )

    return app


def get_default_app() -> FastAPI:
    return create_app()
