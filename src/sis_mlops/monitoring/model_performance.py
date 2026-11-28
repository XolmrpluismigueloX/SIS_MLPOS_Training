"""Monitoreo de degradacion del modelo en produccion y decision de reentrenamiento."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sis_mlops.features.feature_engineering import apply_categorical_dtypes
from sis_mlops.logging_config import get_logger
from sis_mlops.monitoring.data_drift import DriftReport, detect_data_drift
from sis_mlops.settings import AppConfig
from sis_mlops.training.evaluator import compute_regression_metrics
from sis_mlops.training.trainer import ModelBundle

logger = get_logger(__name__)


@dataclass
class MonitoringReport:
    timestamp: str
    model_version: str
    reference_wape: float
    current_wape: float
    wape_degradation_ratio: float
    degradation_detected: bool
    drift_detected: bool
    retrain_recommended: bool
    drift: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_model_monitoring(
    features_df: pd.DataFrame,
    bundle: ModelBundle,
    config: AppConfig,
    output_path: Path | None = None,
) -> MonitoringReport:
    """Evalua drift (PSI/KS) y degradacion de WAPE comparando ventana de referencia vs actual."""
    work = features_df.copy()
    work["periodo"] = pd.to_datetime(work["periodo"])
    periods = pd.DatetimeIndex(work["periodo"].unique()).sort_values()

    cur_win = config.monitoring.current_window_months
    ref_win = config.monitoring.reference_window_months

    if len(periods) <= cur_win:
        current_df = work
        reference_df = work
    else:
        cur_periods = set(periods[-cur_win:])
        ref_slice = periods[max(0, len(periods) - cur_win - ref_win) : -cur_win]
        ref_periods = set(ref_slice)
        current_df = work[work["periodo"].isin(cur_periods)].copy()
        reference_df = work[work["periodo"].isin(ref_periods)].copy()

    drift_report: DriftReport = detect_data_drift(reference_df, current_df, config)

    # Evaluar WAPE del champion sobre la ventana actual
    cur_typed, _ = apply_categorical_dtypes(
        current_df,
        categories=bundle.categories,
        cat_columns=bundle.categorical_columns,
    )
    preds = np.clip(bundle.strategy.predict(cur_typed[bundle.feature_columns]), 0.0, None)
    target_col = config.data.target_column
    current_metrics = compute_regression_metrics(cur_typed[target_col].to_numpy(), preds)
    current_wape = float(current_metrics["wape"])
    reference_wape = float(bundle.metrics.get("test_wape", bundle.metrics.get("wape", current_wape)))

    degradation_ratio = (
        round((current_wape - reference_wape) / reference_wape, 6) if reference_wape > 1e-9 else 0.0
    )

    degradation_detected = degradation_ratio > config.monitoring.wape_degradation_threshold
    retrain_recommended = drift_report.drift_detected or degradation_detected

    report = MonitoringReport(
        timestamp=datetime.now(UTC).isoformat(),
        model_version=bundle.version_id,
        reference_wape=round(reference_wape, 6),
        current_wape=round(current_wape, 6),
        wape_degradation_ratio=degradation_ratio,
        degradation_detected=degradation_detected,
        drift_detected=drift_report.drift_detected,
        retrain_recommended=retrain_recommended,
        drift=drift_report.to_dict(),
    )

    dest = output_path or (config.paths.monitoring_dir / "monitoring_report.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Monitoreo completado: ref_WAPE=%.4f | cur_WAPE=%.4f | drift=%s | degradacion=%s | retrain=%s",
        reference_wape,
        current_wape,
        report.drift_detected,
        report.degradation_detected,
        report.retrain_recommended,
    )
    return report
