"""Evaluacion del modelo: MAE, RMSE, MAPE, sMAPE, WAPE, R2, baselines, metricas por serie y graficos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula MAE, RMSE, MAPE, sMAPE, WAPE (principal) y R2."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    abs_err = np.abs(yt - yp)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))

    denom_wape = float(np.sum(np.abs(yt)))
    wape = float(np.sum(abs_err) / denom_wape) if denom_wape > 0 else 0.0

    non_zero = np.abs(yt) > 1e-9
    mape = float(np.mean(abs_err[non_zero] / np.abs(yt[non_zero]))) if np.any(non_zero) else 0.0

    smape_denom = np.abs(yt) + np.abs(yp)
    smape_valid = smape_denom > 1e-9
    smape = float(np.mean(2.0 * abs_err[smape_valid] / smape_denom[smape_valid])) if np.any(smape_valid) else 0.0

    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 6),
        "smape": round(smape, 6),
        "wape": round(wape, 6),
        "r2": round(r2, 6),
    }


def evaluate_holdout_predictions(
    holdout_df: pd.DataFrame,
    config: AppConfig,
    feature_importances: dict[str, float] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Compara el modelo contra baselines naive y seasonal naive, calcula metricas por serie y graficos."""
    out = output_dir or config.paths.evaluation_dir
    out.mkdir(parents=True, exist_ok=True)

    target_col = config.data.target_column
    work = holdout_df.copy()
    work["periodo"] = pd.to_datetime(work["periodo"])

    y_true = work[target_col].to_numpy(dtype=float)
    y_pred = work["y_pred"].to_numpy(dtype=float)
    y_naive = work["lag_1"].to_numpy(dtype=float)
    y_seasonal = work["lag_12"].to_numpy(dtype=float)

    model_global = compute_regression_metrics(y_true, y_pred)
    naive_global = compute_regression_metrics(y_true, y_naive)
    seasonal_global = compute_regression_metrics(y_true, y_seasonal)

    # Metricas core (niveles I, II, III excluyendo nivel 0)
    excluded = {n.upper() for n in config.model.exclude_niveles_in_core_metrics}
    core_mask = ~work["nivel_eess"].astype(str).str.upper().isin(excluded)
    if core_mask.any():
        cm = core_mask.to_numpy()
        model_core = compute_regression_metrics(y_true[cm], y_pred[cm])
        naive_core = compute_regression_metrics(y_true[cm], y_naive[cm])
        seasonal_core = compute_regression_metrics(y_true[cm], y_seasonal[cm])
    else:
        model_core, naive_core, seasonal_core = model_global, naive_global, seasonal_global

    best_baseline_wape = min(naive_core["wape"], seasonal_core["wape"])
    wape_improvement_vs_best_baseline = (
        round((best_baseline_wape - model_core["wape"]) / best_baseline_wape, 6) if best_baseline_wape > 0 else 0.0
    )

    # Metricas por serie
    series_rows: list[dict[str, Any]] = []
    for keys, grp in work.groupby(list(config.data.series_key), observed=True):
        region, nivel = keys if isinstance(keys, tuple) else (keys, "")
        m = compute_regression_metrics(
            grp[target_col].to_numpy(dtype=float),
            grp["y_pred"].to_numpy(dtype=float),
        )
        series_rows.append(
            {
                "region": str(region),
                "nivel_eess": str(nivel),
                "n_months": int(len(grp)),
                "actual_sum": round(float(grp[target_col].sum()), 2),
                "pred_sum": round(float(grp["y_pred"].sum()), 2),
                **m,
            }
        )
    series_df = pd.DataFrame(series_rows).sort_values("wape")
    series_csv = out / "series_metrics.csv"
    series_df.to_csv(series_csv, index=False)

    # Graficos
    # 1. Real vs Predicho nacional en holdout
    agg = work.groupby("periodo")[[target_col, "y_pred", "lag_1"]].sum().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(agg.index, agg[target_col], marker="o", label="Real", linewidth=2)
    ax.plot(agg.index, agg["y_pred"], marker="s", label="Modelo", linewidth=2)
    ax.plot(agg.index, agg["lag_1"], linestyle="--", label="Naive (mes anterior)", alpha=0.75)
    ax.set_title("Holdout Test: Real vs Pronostico (Total Nacional)")
    ax.set_xlabel("Periodo")
    ax.set_ylabel("Atenciones")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "actual_vs_predicted.png", dpi=120)
    plt.close(fig)

    # 2. Comparacion de WAPE vs baselines
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["Modelo", "Naive (t-1)", "Seasonal Naive (t-12)"]
    values = [model_core["wape"] * 100, naive_core["wape"] * 100, seasonal_core["wape"] * 100]
    bars = ax.bar(labels, values, color=["#2b6cb0", "#a0aec0", "#718096"])
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Comparacion de WAPE en Test (Niveles I, II, III)")
    for bar, val in zip(bars, values, strict=False):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}%", ha="center", va="bottom")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "wape_vs_baselines.png", dpi=120)
    plt.close(fig)

    # 3. Importancia de variables
    if feature_importances:
        top_items = list(feature_importances.items())[:12][::-1]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh([k for k, _ in top_items], [v for _, v in top_items], color="#2f855a")
        ax.set_title("Importancia de Variables (Top 12)")
        ax.set_xlabel("Importancia relativa")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "feature_importances.png", dpi=120)
        plt.close(fig)

    report: dict[str, Any] = {
        "global": {
            "model": model_global,
            "naive": naive_global,
            "seasonal_naive": seasonal_global,
        },
        "core_levels": {
            "excluded_niveles": sorted(excluded),
            "model": model_core,
            "naive": naive_core,
            "seasonal_naive": seasonal_core,
            "wape_improvement_vs_best_baseline": wape_improvement_vs_best_baseline,
        },
        "series_count": int(len(series_df)),
        "artifacts": {
            "series_metrics_csv": str(series_csv),
            "actual_vs_predicted_png": str(out / "actual_vs_predicted.png"),
            "wape_vs_baselines_png": str(out / "wape_vs_baselines.png"),
        },
    }

    report_path = out / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Evaluacion guardada en %s | WAPE core=%.2f%% (mejora vs baseline=%.1f%%)",
        report_path,
        model_core["wape"] * 100.0,
        wape_improvement_vs_best_baseline * 100.0,
    )
    return report
