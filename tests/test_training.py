"""Pruebas de split temporal, entrenamiento Strategy/Factory, evaluacion y Optuna."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.data.ingestion import ingest_silver_data
from sis_mlops.data.minio_client import build_repository
from sis_mlops.data.preprocessing import preprocess_monthly_series
from sis_mlops.features.feature_engineering import build_features
from sis_mlops.settings import AppConfig, EnvSettings, HyperparametersConfig
from sis_mlops.training.evaluator import compute_regression_metrics, evaluate_holdout_predictions
from sis_mlops.training.optimization import optimize_hyperparameters
from sis_mlops.training.split import expanding_window_splits, temporal_train_val_test_split
from sis_mlops.training.trainer import ModelFactory, train_model


def _build_test_features(
    synthetic_silver_dir: Path, isolated_config: AppConfig, env_settings: EnvSettings
) -> pd.DataFrame:
    repo = build_repository(isolated_config, env_settings, local_dir_override=synthetic_silver_dir)
    res = ingest_silver_data(repo, isolated_config)
    monthly, _ = preprocess_monthly_series(pd.read_parquet(res.output_path), isolated_config)
    return build_features(monthly, isolated_config)


def test_temporal_split_is_strictly_chronological(
    synthetic_silver_dir: Path, isolated_config: AppConfig, env_settings: EnvSettings
) -> None:
    feat = _build_test_features(synthetic_silver_dir, isolated_config, env_settings)
    split = temporal_train_val_test_split(feat, val_months=4, test_months=4)

    assert split.train["periodo"].max() < split.val["periodo"].min()
    assert split.val["periodo"].max() < split.test["periodo"].min()
    assert split.val["periodo"].nunique() == 4
    assert split.test["periodo"].nunique() == 4


def test_expanding_window_splits_expand_monotonically(
    synthetic_silver_dir: Path, isolated_config: AppConfig, env_settings: EnvSettings
) -> None:
    feat = _build_test_features(synthetic_silver_dir, isolated_config, env_settings)
    folds = expanding_window_splits(feat, n_splits=2, val_months=2)
    assert len(folds) == 2
    assert len(folds[1][0]) > len(folds[0][0])
    assert folds[0][0]["periodo"].max() < folds[0][1]["periodo"].min()


def test_compute_regression_metrics_exact() -> None:
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert np.isclose(m["wape"], 20.0 / 600.0, atol=1e-5)
    assert np.isclose(m["mae"], 20.0 / 3.0, atol=1e-3)
    assert m["r2"] > 0.98


def test_train_xgboost_and_random_forest_strategies(
    synthetic_silver_dir: Path,
    isolated_config: AppConfig,
    fast_hyperparams: HyperparametersConfig,
    env_settings: EnvSettings,
) -> None:
    feat = _build_test_features(synthetic_silver_dir, isolated_config, env_settings)

    xgb_outcome = train_model(feat, isolated_config, fast_hyperparams, algorithm_override="xgboost")
    assert xgb_outcome.bundle.algorithm == "xgboost"
    assert xgb_outcome.test_core_metrics["wape"] < 0.25
    assert len(xgb_outcome.bundle.feature_columns) == 22

    rf_outcome = train_model(feat, isolated_config, fast_hyperparams, algorithm_override="random_forest")
    assert rf_outcome.bundle.algorithm == "random_forest"
    assert rf_outcome.test_core_metrics["wape"] < 0.30

    eval_report = evaluate_holdout_predictions(
        xgb_outcome.holdout_predictions,
        isolated_config,
        feature_importances=xgb_outcome.bundle.feature_importances,
    )
    assert "core_levels" in eval_report
    assert (isolated_config.paths.evaluation_dir / "evaluation_report.json").exists()
    assert (isolated_config.paths.evaluation_dir / "series_metrics.csv").exists()
    assert (isolated_config.paths.evaluation_dir / "actual_vs_predicted.png").exists()


def test_model_factory_unknown_algorithm_raises() -> None:
    import pytest

    from sis_mlops.exceptions import TrainingError

    with pytest.raises(TrainingError):
        ModelFactory.create("unknown_algo", {})


def test_optuna_optimization_runs_and_saves_json(
    synthetic_silver_dir: Path,
    isolated_config: AppConfig,
    fast_hyperparams: HyperparametersConfig,
    env_settings: EnvSettings,
) -> None:
    feat = _build_test_features(synthetic_silver_dir, isolated_config, env_settings)
    fast_hyperparams.xgboost.optuna_space["n_estimators"] = {"type": "int", "low": 20, "high": 40}
    result = optimize_hyperparameters(
        feat,
        isolated_config,
        fast_hyperparams,
        n_trials=2,
    )
    assert result["algorithm"] == "xgboost"
    assert result["n_trials"] == 2
    assert (isolated_config.paths.experiments_dir / "best_hyperparameters_xgboost.json").exists()
