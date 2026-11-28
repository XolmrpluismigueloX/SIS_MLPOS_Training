"""Pruebas de CLI (Typer), configuracion y manejo de errores."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from sis_mlops.cli import app
from sis_mlops.data.minio_client import build_repository
from sis_mlops.exceptions import ConfigurationError, DataIngestionError, InferenceError
from sis_mlops.inference.predictor import RecursiveForecaster
from sis_mlops.settings import AppConfig, EnvSettings, load_config, load_hyperparameters

runner = CliRunner()


def test_cli_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in [
        "seed",
        "ingest",
        "validate",
        "preprocess",
        "eda",
        "features",
        "optimize",
        "train",
        "evaluate",
        "register",
        "predict",
        "monitor",
        "pipeline",
        "serve",
    ]:
        assert cmd in result.stdout


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_config(config_path=tmp_path / "nonexistent.yaml")


def test_load_hyperparameters_invalid_algorithm_raises() -> None:
    hp = load_hyperparameters(
        hyperparams_path=Path(__file__).resolve().parent.parent / "config" / "hyperparameters.yaml"
    )
    with pytest.raises(ConfigurationError):
        hp.for_algorithm("catboost_unknown")


def test_build_repository_invalid_source_raises(isolated_config: AppConfig, env_settings: EnvSettings) -> None:
    with pytest.raises(DataIngestionError):
        build_repository(isolated_config, env_settings, source_override="gcs")


def test_recursive_forecaster_invalid_horizon_raises(isolated_config: AppConfig) -> None:
    class _DummyBundle:
        min_period_origin = "2023-01-01"

    forecaster = RecursiveForecaster(_DummyBundle(), isolated_config)  # type: ignore[arg-type]
    with pytest.raises(InferenceError):
        forecaster.forecast(history_df=None, horizon=0)  # type: ignore[arg-type]
