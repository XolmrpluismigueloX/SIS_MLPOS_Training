"""Configuracion tipada (Pydantic) combinando YAML versionado y secretos en .env."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from sis_mlops.exceptions import ConfigurationError


class ProjectConfig(BaseModel):
    name: str = "sis-mlops"
    seed: int = 42


class PathsConfig(BaseModel):
    raw_dir: Path = Path("datasets/raw")
    interim_dir: Path = Path("datasets/interim")
    processed_dir: Path = Path("datasets/processed")
    synthetic_dir: Path = Path("datasets/synthetic")
    models_dir: Path = Path("models")
    registry_dir: Path = Path("models/registry")
    experiments_dir: Path = Path("experiments")
    reports_dir: Path = Path("reports")
    eda_dir: Path = Path("reports/eda")
    evaluation_dir: Path = Path("reports/evaluation")
    predictions_dir: Path = Path("reports/predictions")
    monitoring_dir: Path = Path("reports/monitoring")
    logs_dir: Path = Path("logs")


class DataConfig(BaseModel):
    source: Literal["minio", "local"] = "local"
    minio_bucket: str = "analitica-datos"
    minio_prefix: str = "silver/sis/"
    ignore_filenames: list[str] = Field(default_factory=lambda: ["_SUCCESS", "_SUCCESS.json"])
    silver_columns: list[str] = Field(default_factory=list)
    ingest_columns: list[str] = Field(
        default_factory=lambda: [
            "ano",
            "mes",
            "region",
            "nivel_eess",
            "sexo",
            "grupo_edad",
            "atenciones",
        ]
    )
    group_columns: list[str] = Field(
        default_factory=lambda: [
            "ano",
            "mes",
            "region",
            "nivel_eess",
            "sexo",
            "grupo_edad",
        ]
    )
    series_key: list[str] = Field(default_factory=lambda: ["region", "nivel_eess"])
    target_column: str = "atenciones"
    valid_niveles: list[str] = Field(default_factory=lambda: ["0", "I", "II", "III"])
    min_year: int = 2017
    max_year: int = 2030


class ValidationConfig(BaseModel):
    max_null_ratio: float = 0.05
    min_series_count: int = 1
    min_months_coverage: int = 18
    allow_negative_target: bool = False


class PreprocessingConfig(BaseModel):
    drop_incomplete_last_month: bool = True
    incomplete_month_ratio_threshold: float = 0.50
    outlier_iqr_multiplier: float = 3.0
    min_series_months: int = 12
    fill_missing_months_value: float = 0.0


class FeaturesConfig(BaseModel):
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 6, 12])
    rolling_windows: list[int] = Field(default_factory=lambda: [3, 6, 12])
    ewm_alpha: float = 0.3
    categorical_columns: list[str] = Field(default_factory=lambda: ["region", "nivel_eess"])
    drop_na_after_features: bool = True


class SplitConfig(BaseModel):
    val_months: int = 6
    test_months: int = 6
    cv_n_splits: int = 4
    cv_val_months: int = 3


class ModelConfig(BaseModel):
    algorithm: Literal["xgboost", "random_forest"] = "xgboost"
    early_stopping_rounds: int = 50
    retrain_full_history: bool = True
    primary_metric: str = "wape"
    exclude_niveles_in_core_metrics: list[str] = Field(default_factory=lambda: ["0"])


class RegistryConfig(BaseModel):
    champion_alias: str = "champion"
    min_improvement_ratio: float = 0.0
    enable_mlflow: bool = False
    mlflow_experiment_name: str = "sis-mlops-forecasting"
    mlflow_model_name: str = "sis-atenciones-forecaster"


class InferenceConfig(BaseModel):
    default_horizon: int = 3
    max_horizon: int = 24
    clip_negative_predictions: bool = True


class MonitoringConfig(BaseModel):
    psi_warning_threshold: float = 0.10
    psi_critical_threshold: float = 0.25
    ks_pvalue_threshold: float = 0.05
    wape_degradation_threshold: float = 0.15
    reference_window_months: int = 12
    current_window_months: int = 6
    monitored_features: list[str] = Field(
        default_factory=lambda: [
            "lag_1",
            "lag_12",
            "rolling_mean_3",
            "rolling_mean_12",
            "ewm_mean",
            "momentum",
        ]
    )


class ApiConfig(BaseModel):
    title: str = "SIS MLOps Forecasting API"
    version: str = "0.1.0"
    host: str = "0.0.0.0"
    port: int = 8010


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)

    def resolve_paths(self, base_dir: Path) -> AppConfig:
        """Resuelve todas las rutas relativas respecto a base_dir."""
        resolved: dict[str, Path] = {}
        for field_name, path_value in self.paths.model_dump().items():
            p = Path(path_value)
            resolved[field_name] = p if p.is_absolute() else (base_dir / p).resolve()
        return self.model_copy(update={"paths": PathsConfig(**resolved)})


class AlgorithmHyperparams(BaseModel):
    base_params: dict[str, Any] = Field(default_factory=dict)
    optuna_space: dict[str, dict[str, Any]] = Field(default_factory=dict)


class HyperparametersConfig(BaseModel):
    xgboost: AlgorithmHyperparams = Field(default_factory=AlgorithmHyperparams)
    random_forest: AlgorithmHyperparams = Field(default_factory=AlgorithmHyperparams)

    def for_algorithm(self, algorithm: str) -> AlgorithmHyperparams:
        if not hasattr(self, algorithm):
            raise ConfigurationError(f"Algoritmo no configurado en hyperparameters.yaml: {algorithm}")
        return getattr(self, algorithm)  # type: ignore[no-any-return]


class EnvSettings(BaseSettings):
    """Variables de entorno y secretos (.env)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_source: Literal["minio", "local"] | None = None
    local_data_dir: str | None = None

    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = ""
    minio_secret_key: str = ""
    minio_secure: bool = False
    minio_bucket: str | None = None
    minio_prefix: str | None = None

    mlflow_enabled: bool | None = None
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    mlflow_s3_endpoint_url: str = "http://host.docker.internal:9000"

    api_host: str | None = None
    api_port: int | None = None
    api_key: str = ""

    log_level: str = "INFO"


def find_project_root(start: Path | None = None) -> Path:
    """Encuentra la raiz del proyecto buscando config/config.yaml o pyproject.toml."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "config" / "config.yaml").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return current


def load_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> AppConfig:
    """Carga config/config.yaml y resuelve rutas respecto al proyecto."""
    root = base_dir.resolve() if base_dir is not None else find_project_root()
    path = config_path or (root / "config" / "config.yaml")
    if not path.exists():
        raise ConfigurationError(f"Archivo de configuracion no encontrado: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg = AppConfig(**raw)
    except Exception as exc:
        raise ConfigurationError(f"Error al parsear {path}: {exc}") from exc
    return cfg.resolve_paths(root)


def load_hyperparameters(
    hyperparams_path: Path | None = None,
    base_dir: Path | None = None,
) -> HyperparametersConfig:
    """Carga config/hyperparameters.yaml."""
    root = base_dir.resolve() if base_dir is not None else find_project_root()
    path = hyperparams_path or (root / "config" / "hyperparameters.yaml")
    if not path.exists():
        raise ConfigurationError(f"Archivo de hiperparametros no encontrado: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return HyperparametersConfig(**raw)
    except Exception as exc:
        raise ConfigurationError(f"Error al parsear {path}: {exc}") from exc


def load_settings(env_file: Path | None = None) -> EnvSettings:
    """Carga variables de entorno desde el entorno y archivo .env."""
    if env_file is not None and env_file.exists():
        return EnvSettings(_env_file=str(env_file))  # type: ignore[call-arg]
    return EnvSettings()
