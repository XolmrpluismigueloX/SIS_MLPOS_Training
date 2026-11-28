"""Ingenieria de 22 variables predictoras estrictamente sin fuga de informacion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.exceptions import FeatureEngineeringError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

FEATURE_COLUMNS: list[str] = [
    # Identidad de la serie (2)
    "region",
    "nivel_eess",
    # Rezagos / lags (5)
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    # Ventanas moviles (6)
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12",
    "rolling_std_3",
    "rolling_std_6",
    "rolling_std_12",
    # Suavizado y nivel (3)
    "ewm_mean",
    "expanding_mean",
    "momentum",
    # Calendario (6)
    "month",
    "quarter",
    "year",
    "month_sin",
    "month_cos",
    "time_index",
]


def get_feature_columns(config: AppConfig) -> list[str]:
    """Devuelve la lista ordenada de columnas predictoras segun la configuracion."""
    cols: list[str] = list(config.features.categorical_columns)
    for lag in config.features.lags:
        cols.append(f"lag_{lag}")
    for w in config.features.rolling_windows:
        cols.append(f"rolling_mean_{w}")
    for w in config.features.rolling_windows:
        cols.append(f"rolling_std_{w}")
    cols.extend(["ewm_mean", "expanding_mean", "momentum"])
    cols.extend(["month", "quarter", "year", "month_sin", "month_cos", "time_index"])
    return cols


def apply_categorical_dtypes(
    df: pd.DataFrame,
    categories: dict[str, list[str]] | None = None,
    cat_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Convierte columnas categoricas a pandas.Categorical con categorias consistentes."""
    cols = cat_columns or ["region", "nivel_eess"]
    out = df.copy()
    learned: dict[str, list[str]] = {}
    for col in cols:
        if col not in out.columns:
            continue
        if categories is not None and col in categories:
            cats = categories[col]
        else:
            cats = sorted(out[col].astype(str).unique().tolist())
        out[col] = pd.Categorical(out[col].astype(str), categories=cats)
        learned[col] = cats
    return out, learned


def build_features(
    df: pd.DataFrame,
    config: AppConfig,
    output_path: Path | None = None,
    drop_na: bool | None = None,
    min_period_origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Construye las 22 variables predictoras usando solo historia disponible hasta t-1.

    Parameters
    ----------
    df:
        DataFrame mensual preprocesado con columnas `region`, `nivel_eess`, `periodo`, `atenciones`.
    config:
        Configuracion de la aplicacion.
    output_path:
        Si se proporciona, persiste el resultado en formato Parquet.
    drop_na:
        Si eliminar filas iniciales sin historia suficiente (por defecto `config.features.drop_na_after_features`).
    min_period_origin:
        Origen temporal para `time_index` (util en inferencia recursiva para mantener continuidad).
    """
    required = {*config.data.series_key, "periodo", config.data.target_column}
    missing = required - set(df.columns)
    if missing:
        raise FeatureEngineeringError(f"Columnas faltantes para feature engineering: {sorted(missing)}")
    if df.empty:
        raise FeatureEngineeringError("No se pueden generar features sobre un DataFrame vacio.")

    series_key = list(config.data.series_key)
    target_col = config.data.target_column

    work = df.copy()
    work["periodo"] = pd.to_datetime(work["periodo"])
    work = work.sort_values([*series_key, "periodo"]).reset_index(drop=True)

    grouped_target = work.groupby(series_key, sort=False)[target_col]

    # 1. Rezagos (lags)
    for lag in config.features.lags:
        work[f"lag_{lag}"] = grouped_target.shift(lag)

    # 2. Ventanas moviles sobre valores rezagados (shift(1) garantiza 0 fuga)
    shifted = grouped_target.shift(1)
    work["_shifted_y"] = shifted
    shifted_grouped = work.groupby(series_key, sort=False)["_shifted_y"]

    for w in config.features.rolling_windows:
        work[f"rolling_mean_{w}"] = shifted_grouped.transform(
            lambda s, win=w: s.rolling(window=win, min_periods=win).mean()
        )
    for w in config.features.rolling_windows:
        work[f"rolling_std_{w}"] = shifted_grouped.transform(
            lambda s, win=w: s.rolling(window=win, min_periods=win).std(ddof=0)
        )

    # 3. Suavizado y nivel (sobre serie rezagada en t-1)
    alpha = config.features.ewm_alpha
    work["ewm_mean"] = shifted_grouped.transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean())
    work["expanding_mean"] = shifted_grouped.transform(lambda s: s.expanding(min_periods=1).mean())
    if "lag_1" in work.columns and "lag_3" in work.columns:
        work["momentum"] = work["lag_1"] - work["lag_3"]
    else:
        work["momentum"] = shifted_grouped.diff(2)

    work = work.drop(columns=["_shifted_y"])

    # 4. Variables de calendario
    origin = min_period_origin if min_period_origin is not None else work["periodo"].min()
    work["month"] = work["periodo"].dt.month.astype(int)
    work["quarter"] = work["periodo"].dt.quarter.astype(int)
    work["year"] = work["periodo"].dt.year.astype(int)
    work["month_sin"] = np.sin(2.0 * np.pi * work["month"] / 12.0)
    work["month_cos"] = np.cos(2.0 * np.pi * work["month"] / 12.0)
    work["time_index"] = (
        (work["periodo"].dt.year - origin.year) * 12 + (work["periodo"].dt.month - origin.month)
    ).astype(int)

    feature_cols = get_feature_columns(config)
    should_drop_na = config.features.drop_na_after_features if drop_na is None else drop_na
    if should_drop_na:
        before = len(work)
        work = work.dropna(subset=feature_cols).reset_index(drop=True)
        logger.info("Features generadas: %d -> %d filas tras eliminar NaNs iniciales", before, len(work))

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        work.to_parquet(output_path, index=False)
        logger.info("Dataset de features (%d predictores) guardado en %s", len(feature_cols), output_path)

    return work
