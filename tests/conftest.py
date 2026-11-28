"""Fixtures compartidas para pruebas unitarias y extremo a extremo."""

from __future__ import annotations

from pathlib import Path

import pytest

from sis_mlops.data.synthetic import generate_synthetic_silver
from sis_mlops.pipelines.steps import PipelineContext
from sis_mlops.settings import (
    AppConfig,
    EnvSettings,
    HyperparametersConfig,
    load_config,
    load_hyperparameters,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def isolated_config(tmp_path: Path) -> AppConfig:
    """Carga config.yaml pero redirige todas las rutas de salida a tmp_path."""
    cfg = load_config(config_path=PROJECT_ROOT / "config" / "config.yaml", base_dir=tmp_path)
    cfg.data.source = "local"
    cfg.split.val_months = 4
    cfg.split.test_months = 4
    cfg.split.cv_n_splits = 2
    cfg.split.cv_val_months = 2
    cfg.monitoring.reference_window_months = 6
    cfg.monitoring.current_window_months = 4
    return cfg


@pytest.fixture()
def fast_hyperparams() -> HyperparametersConfig:
    """Hiperparametros livianos para acelerar pruebas unitarias y e2e."""
    hp = load_hyperparameters(hyperparams_path=PROJECT_ROOT / "config" / "hyperparameters.yaml")
    hp.xgboost.base_params["n_estimators"] = 40
    hp.xgboost.base_params["max_depth"] = 4
    hp.xgboost.base_params["n_jobs"] = 1
    hp.random_forest.base_params["n_estimators"] = 20
    hp.random_forest.base_params["max_depth"] = 6
    hp.random_forest.base_params["n_jobs"] = 1
    return hp


@pytest.fixture()
def env_settings(isolated_config: AppConfig) -> EnvSettings:
    return EnvSettings(
        data_source="local",
        local_data_dir=str(isolated_config.paths.synthetic_dir),
        mlflow_enabled=False,
        api_key="",
        log_level="WARNING",
    )


@pytest.fixture()
def synthetic_silver_dir(isolated_config: AppConfig) -> Path:
    """Genera 3 anios (36 meses) de datos Silver sinteticos para 3 regiones x 4 niveles."""
    regions = [
        ("LIMA", "LIMA", 1.0),
        ("ÁNCASH", "ANCASH", 0.35),
        ("JUNÍN", "JUNIN", 0.30),
    ]
    generate_synthetic_silver(
        output_dir=isolated_config.paths.synthetic_dir,
        start_year=2023,
        end_year=2025,
        regions=regions,
        seed=42,
    )
    return isolated_config.paths.synthetic_dir


@pytest.fixture()
def pipeline_context(
    isolated_config: AppConfig,
    fast_hyperparams: HyperparametersConfig,
    env_settings: EnvSettings,
) -> PipelineContext:
    return PipelineContext(
        config=isolated_config,
        hyperparams=fast_hyperparams,
        settings=env_settings,
    )
