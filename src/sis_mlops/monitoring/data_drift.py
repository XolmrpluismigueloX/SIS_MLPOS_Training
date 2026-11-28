"""Deteccion de data drift usando Population Stability Index (PSI) y test de Kolmogorov-Smirnov."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from sis_mlops.settings import AppConfig


@dataclass
class FeatureDriftResult:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    status: str  # "ok" | "warning" | "critical"


@dataclass
class DriftReport:
    reference_rows: int
    current_rows: int
    drift_detected: bool
    critical_features: list[str] = field(default_factory=list)
    warning_features: list[str] = field(default_factory=list)
    features: list[FeatureDriftResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Calcula el Population Stability Index (PSI) entre distribucion de referencia y actual."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 6)


def detect_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    config: AppConfig,
) -> DriftReport:
    """Evalua PSI y test de Kolmogorov-Smirnov sobre las variables monitoreadas."""
    results: list[FeatureDriftResult] = []
    critical: list[str] = []
    warnings: list[str] = []

    for col in config.monitoring.monitored_features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        psi = compute_psi(ref_vals, cur_vals)
        ks_res = ks_2samp(ref_vals, cur_vals)
        ks_stat = round(float(ks_res.statistic), 6)
        ks_pval = round(float(ks_res.pvalue), 6)

        if psi >= config.monitoring.psi_critical_threshold:
            status = "critical"
            critical.append(col)
        elif psi >= config.monitoring.psi_warning_threshold or ks_pval < config.monitoring.ks_pvalue_threshold:
            status = "warning"
            warnings.append(col)
        else:
            status = "ok"

        results.append(
            FeatureDriftResult(
                feature=col,
                psi=psi,
                ks_statistic=ks_stat,
                ks_pvalue=ks_pval,
                status=status,
            )
        )

    return DriftReport(
        reference_rows=int(len(reference_df)),
        current_rows=int(len(current_df)),
        drift_detected=len(critical) > 0,
        critical_features=critical,
        warning_features=warnings,
        features=results,
    )
