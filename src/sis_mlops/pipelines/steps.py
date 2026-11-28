"""Patron Pipeline y PipelineStep con inyeccion de dependencias via PipelineContext."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.data.eda import run_eda
from sis_mlops.data.ingestion import ingest_silver_data
from sis_mlops.data.minio_client import build_repository
from sis_mlops.data.preprocessing import preprocess_monthly_series
from sis_mlops.data.validation import validate_ingested_data
from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.features.feature_engineering import build_features
from sis_mlops.inference.predictor import RecursiveForecaster
from sis_mlops.logging_config import get_logger
from sis_mlops.monitoring.model_performance import evaluate_model_monitoring
from sis_mlops.persistence.joblib_manager import load_model_bundle, save_model_bundle
from sis_mlops.persistence.model_registry import LocalModelRegistry, register_candidate_model
from sis_mlops.settings import AppConfig, EnvSettings, HyperparametersConfig
from sis_mlops.training.evaluator import evaluate_holdout_predictions
from sis_mlops.training.optimization import optimize_hyperparameters
from sis_mlops.training.trainer import ModelBundle, train_model

logger = get_logger(__name__)


@dataclass
class PipelineContext:
    """Contenedor de dependencias compartidas entre etapas del pipeline."""

    config: AppConfig
    hyperparams: HyperparametersConfig
    settings: EnvSettings
    store: dict[str, Any] = field(default_factory=dict)


class PipelineStep(ABC):
    """Contrato base para cada etapa encadenable o ejecutable por separado."""

    name: str

    @abstractmethod
    def run(self, ctx: PipelineContext) -> PipelineContext:
        """Ejecuta la etapa actualizando `ctx.store` y artefactos en disco."""


class Pipeline:
    """Orquestador secuencial de instancias PipelineStep."""

    def __init__(self, steps: list[PipelineStep], name: str = "sis-pipeline") -> None:
        self.steps = steps
        self.name = name

    def run(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Iniciando pipeline '%s' (%d etapas)", self.name, len(self.steps))
        for step in self.steps:
            logger.info("Ejecutando etapa: %s", step.name)
            ctx = step.run(ctx)
        logger.info("Pipeline '%s' finalizado correctamente.", self.name)
        return ctx


class IngestStep(PipelineStep):
    name = "ingest"

    def __init__(
        self,
        source_override: str | None = None,
        local_dir_override: Path | None = None,
    ) -> None:
        self.source_override = source_override
        self.local_dir_override = local_dir_override

    def run(self, ctx: PipelineContext) -> PipelineContext:
        repo = build_repository(
            ctx.config,
            ctx.settings,
            source_override=self.source_override,
            local_dir_override=self.local_dir_override,
        )
        result = ingest_silver_data(repo, ctx.config)
        ctx.store["ingested_path"] = result.output_path
        ctx.store["ingestion_result"] = result
        return ctx


class ValidateStep(PipelineStep):
    name = "validate"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        raw_path = Path(ctx.store.get("ingested_path", ctx.config.paths.raw_dir / "atenciones_ingested.parquet"))
        df = pd.read_parquet(raw_path)
        report = validate_ingested_data(df, ctx.config)
        ctx.store["ingested_df"] = df
        ctx.store["validation_report"] = report
        return ctx


class PreprocessStep(PipelineStep):
    name = "preprocess"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        df = ctx.store.get("ingested_df")
        if df is None:
            raw_path = ctx.config.paths.raw_dir / "atenciones_ingested.parquet"
            df = pd.read_parquet(raw_path)
        monthly_df, summary = preprocess_monthly_series(df, ctx.config)
        ctx.store["monthly_df"] = monthly_df
        ctx.store["monthly_path"] = summary.output_path
        ctx.store["preprocessing_summary"] = summary
        return ctx


class EdaStep(PipelineStep):
    name = "eda"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        monthly_df = ctx.store.get("monthly_df")
        if monthly_df is None:
            monthly_path = ctx.config.paths.interim_dir / "atenciones_monthly.parquet"
            monthly_df = pd.read_parquet(monthly_path)
        summary = run_eda(monthly_df, ctx.config)
        ctx.store["eda_summary"] = summary
        return ctx


class FeaturesStep(PipelineStep):
    name = "features"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        monthly_df = ctx.store.get("monthly_df")
        if monthly_df is None:
            monthly_path = ctx.config.paths.interim_dir / "atenciones_monthly.parquet"
            monthly_df = pd.read_parquet(monthly_path)
        out_path = ctx.config.paths.processed_dir / "features.parquet"
        features_df = build_features(monthly_df, ctx.config, output_path=out_path)
        ctx.store["features_df"] = features_df
        ctx.store["features_path"] = out_path
        return ctx


class OptimizeStep(PipelineStep):
    name = "optimize"

    def __init__(self, n_trials: int = 30, timeout: int | None = None) -> None:
        self.n_trials = n_trials
        self.timeout = timeout

    def run(self, ctx: PipelineContext) -> PipelineContext:
        features_df = ctx.store.get("features_df")
        if features_df is None:
            features_df = pd.read_parquet(ctx.config.paths.processed_dir / "features.parquet")
        opt_result = optimize_hyperparameters(
            features_df=features_df,
            config=ctx.config,
            hyperparams_cfg=ctx.hyperparams,
            n_trials=self.n_trials,
            timeout=self.timeout,
        )
        ctx.store["best_params"] = opt_result["best_params"]
        ctx.store["optimization_result"] = opt_result
        return ctx


class TrainStep(PipelineStep):
    name = "train"

    def __init__(self, algorithm_override: str | None = None) -> None:
        self.algorithm_override = algorithm_override

    def run(self, ctx: PipelineContext) -> PipelineContext:
        features_df = ctx.store.get("features_df")
        if features_df is None:
            features_df = pd.read_parquet(ctx.config.paths.processed_dir / "features.parquet")

        params_override = ctx.store.get("best_params")
        if params_override is None:
            algo = (self.algorithm_override or ctx.config.model.algorithm).lower()
            opt_file = ctx.config.paths.experiments_dir / f"best_hyperparameters_{algo}.json"
            if opt_file.exists():
                loaded = json.loads(opt_file.read_text(encoding="utf-8"))
                params_override = loaded.get("best_params")

        outcome = train_model(
            features_df=features_df,
            config=ctx.config,
            hyperparams_cfg=ctx.hyperparams,
            params_override=params_override,
            algorithm_override=self.algorithm_override,
        )
        artifacts = save_model_bundle(outcome.bundle, ctx.config.paths.models_dir, stem="latest_model")
        holdout_path = ctx.config.paths.evaluation_dir / "holdout_predictions.parquet"
        holdout_path.parent.mkdir(parents=True, exist_ok=True)
        outcome.holdout_predictions.to_parquet(holdout_path, index=False)

        ctx.store["model_bundle"] = outcome.bundle
        ctx.store["model_artifacts"] = artifacts
        ctx.store["holdout_predictions"] = outcome.holdout_predictions
        ctx.store["training_outcome"] = outcome
        return ctx


class EvaluateStep(PipelineStep):
    name = "evaluate"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        holdout_df = ctx.store.get("holdout_predictions")
        if holdout_df is None:
            holdout_path = ctx.config.paths.evaluation_dir / "holdout_predictions.parquet"
            holdout_df = pd.read_parquet(holdout_path)

        bundle: ModelBundle | None = ctx.store.get("model_bundle")
        importances = bundle.feature_importances if bundle is not None else None
        if importances is None:
            latest_joblib = ctx.config.paths.models_dir / "latest_model.joblib"
            if latest_joblib.exists():
                importances = load_model_bundle(latest_joblib).feature_importances

        report = evaluate_holdout_predictions(
            holdout_df=holdout_df,
            config=ctx.config,
            feature_importances=importances,
        )
        ctx.store["evaluation_report"] = report
        return ctx


class RegisterStep(PipelineStep):
    name = "register"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        bundle: ModelBundle | None = ctx.store.get("model_bundle")
        if bundle is None:
            bundle = load_model_bundle(ctx.config.paths.models_dir / "latest_model.joblib")
        reg_result = register_candidate_model(bundle, ctx.config, ctx.settings)
        ctx.store["registration_result"] = reg_result
        return ctx


class PredictStep(PipelineStep):
    name = "predict"

    def __init__(
        self,
        horizon: int | None = None,
        region: str | None = None,
        nivel_eess: str | None = None,
        output_path: Path | None = None,
    ) -> None:
        self.horizon = horizon
        self.region = region
        self.nivel_eess = nivel_eess
        self.output_path = output_path

    def run(self, ctx: PipelineContext) -> PipelineContext:
        bundle = _load_champion_or_latest(ctx)
        monthly_df = ctx.store.get("monthly_df")
        if monthly_df is None:
            monthly_df = pd.read_parquet(ctx.config.paths.interim_dir / "atenciones_monthly.parquet")

        h = self.horizon if self.horizon is not None else ctx.config.inference.default_horizon
        dest = self.output_path or (ctx.config.paths.predictions_dir / f"forecast_h{h}.csv")
        forecaster = RecursiveForecaster(bundle, ctx.config)
        preds_df = forecaster.forecast(
            history_df=monthly_df,
            horizon=h,
            region=self.region,
            nivel_eess=self.nivel_eess,
            output_path=dest,
        )
        ctx.store["predictions_df"] = preds_df
        ctx.store["predictions_path"] = dest
        return ctx


class MonitorStep(PipelineStep):
    name = "monitor"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        bundle = _load_champion_or_latest(ctx)
        features_df = ctx.store.get("features_df")
        if features_df is None:
            features_df = pd.read_parquet(ctx.config.paths.processed_dir / "features.parquet")

        report = evaluate_model_monitoring(features_df, bundle, ctx.config)
        ctx.store["monitoring_report"] = report
        return ctx


def _load_champion_or_latest(ctx: PipelineContext) -> ModelBundle:
    registry = LocalModelRegistry(ctx.config.paths.registry_dir)
    try:
        return registry.load_champion()
    except ModelNotFoundError:
        latest = ctx.config.paths.models_dir / "latest_model.joblib"
        return load_model_bundle(latest)
