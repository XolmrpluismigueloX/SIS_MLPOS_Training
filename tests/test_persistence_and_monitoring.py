"""Pruebas de persistencia (Joblib + UBJSON), registro champion/challenger y monitoreo (PSI/KS)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.data.ingestion import ingest_silver_data
from sis_mlops.data.minio_client import build_repository
from sis_mlops.data.preprocessing import preprocess_monthly_series
from sis_mlops.features.feature_engineering import build_features
from sis_mlops.monitoring.data_drift import compute_psi, detect_data_drift
from sis_mlops.monitoring.model_performance import evaluate_model_monitoring
from sis_mlops.persistence.joblib_manager import load_model_bundle, save_model_bundle
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.settings import AppConfig, EnvSettings, HyperparametersConfig
from sis_mlops.training.trainer import train_model


def test_joblib_and_ubjson_persistence(
    synthetic_silver_dir: Path,
    isolated_config: AppConfig,
    fast_hyperparams: HyperparametersConfig,
    env_settings: EnvSettings,
) -> None:
    repo = build_repository(isolated_config, env_settings, local_dir_override=synthetic_silver_dir)
    res = ingest_silver_data(repo, isolated_config)
    monthly, _ = preprocess_monthly_series(pd.read_parquet(res.output_path), isolated_config)
    feat = build_features(monthly, isolated_config)
    outcome = train_model(feat, isolated_config, fast_hyperparams)

    artifacts = save_model_bundle(outcome.bundle, isolated_config.paths.models_dir, stem="test_model")
    assert artifacts.joblib_path.exists()
    assert artifacts.ubjson_path is not None and artifacts.ubjson_path.exists()
    assert artifacts.metadata_path.exists()

    reloaded = load_model_bundle(artifacts.joblib_path)
    assert reloaded.version_id == outcome.bundle.version_id
    assert reloaded.algorithm == "xgboost"


def test_champion_challenger_promotion_policy(
    synthetic_silver_dir: Path,
    isolated_config: AppConfig,
    fast_hyperparams: HyperparametersConfig,
    env_settings: EnvSettings,
) -> None:
    repo = build_repository(isolated_config, env_settings, local_dir_override=synthetic_silver_dir)
    res = ingest_silver_data(repo, isolated_config)
    monthly, _ = preprocess_monthly_series(pd.read_parquet(res.output_path), isolated_config)
    feat = build_features(monthly, isolated_config)
    bundle1 = train_model(feat, isolated_config, fast_hyperparams).bundle
    bundle1.version_id = "v1"
    bundle1.metrics["wape"] = 0.080

    registry = LocalModelRegistry(isolated_config.paths.registry_dir)
    r1 = registry.register_and_evaluate(bundle1, metric_name="wape")
    assert r1.promoted is True

    # Challenger peor -> NO promueve
    bundle2 = train_model(feat, isolated_config, fast_hyperparams).bundle
    bundle2.version_id = "v2"
    bundle2.metrics["wape"] = 0.095
    r2 = registry.register_and_evaluate(bundle2, metric_name="wape")
    assert r2.promoted is False
    assert registry.get_champion_metadata()["version_id"] == "v1"

    # Challenger mejor -> SI promueve
    bundle3 = train_model(feat, isolated_config, fast_hyperparams).bundle
    bundle3.version_id = "v3"
    bundle3.metrics["wape"] = 0.050
    r3 = registry.register_and_evaluate(bundle3, metric_name="wape")
    assert r3.promoted is True
    assert registry.get_champion_metadata()["version_id"] == "v3"


def test_psi_and_drift_detection(isolated_config: AppConfig) -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(1000.0, 100.0, size=500)
    same = rng.normal(1000.0, 100.0, size=500)
    shifted = rng.normal(1600.0, 120.0, size=500)

    assert compute_psi(ref, same) < 0.10
    assert compute_psi(ref, shifted) > 0.25

    ref_df = pd.DataFrame({"lag_1": ref, "rolling_mean_3": ref})
    cur_df = pd.DataFrame({"lag_1": shifted, "rolling_mean_3": shifted})
    report = detect_data_drift(ref_df, cur_df, isolated_config)
    assert report.drift_detected is True
    assert "lag_1" in report.critical_features


def test_model_monitoring_report_generation(
    synthetic_silver_dir: Path,
    isolated_config: AppConfig,
    fast_hyperparams: HyperparametersConfig,
    env_settings: EnvSettings,
) -> None:
    repo = build_repository(isolated_config, env_settings, local_dir_override=synthetic_silver_dir)
    res = ingest_silver_data(repo, isolated_config)
    monthly, _ = preprocess_monthly_series(pd.read_parquet(res.output_path), isolated_config)
    feat = build_features(monthly, isolated_config)
    bundle = train_model(feat, isolated_config, fast_hyperparams).bundle

    mon_report = evaluate_model_monitoring(feat, bundle, isolated_config)
    assert mon_report.model_version == bundle.version_id
    assert (isolated_config.paths.monitoring_dir / "monitoring_report.json").exists()
