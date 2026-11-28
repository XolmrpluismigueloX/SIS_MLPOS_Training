"""Preprocesamiento: normalizacion de texto/tildes, periodo mensual, meses faltantes y outliers IQR."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.exceptions import PreprocessingError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


@dataclass
class PreprocessingSummary:
    output_path: Path
    input_rows: int
    output_rows: int
    series_count: int
    months_count: int
    dropped_incomplete_last_month: bool
    clipped_outliers: int


def normalize_text(value: object) -> str:
    """Normaliza texto: elimina tildes/diacriticos, colapsa espacios y convierte a mayusculas."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return " ".join(ascii_text.upper().split())


def preprocess_monthly_series(
    df: pd.DataFrame,
    config: AppConfig,
    output_path: Path | None = None,
) -> tuple[pd.DataFrame, PreprocessingSummary]:
    """Limpia los datos ingestados y construye la grilla mensual completa por region x nivel_eess."""
    if df.empty:
        raise PreprocessingError("No se puede preprocesar un DataFrame vacio.")

    input_rows = len(df)
    target_col = config.data.target_column
    work = df.copy()

    # 1. Normalizar texto y tildes en claves de serie
    for col in config.data.series_key:
        if col not in work.columns:
            raise PreprocessingError(f"Falta columna de clave de serie: '{col}'")
        work[col] = work[col].map(normalize_text)

    # 2. Construir periodo desde ano + mes y filtrar invalidos
    work["ano_num"] = pd.to_numeric(work["ano"], errors="coerce")
    work["mes_num"] = pd.to_numeric(work["mes"], errors="coerce")
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")

    valid_mask = (
        work["ano_num"].between(config.data.min_year, config.data.max_year)
        & work["mes_num"].between(1, 12)
        & work[target_col].notna()
        & (work[target_col] >= 0)
        & (work["region"] != "")
        & (work["nivel_eess"].isin([n.upper() for n in config.data.valid_niveles]))
    )
    dropped_invalid = int((~valid_mask).sum())
    if dropped_invalid > 0:
        logger.warning("Descartados %d registros invalidos durante preprocesamiento.", dropped_invalid)

    work = work.loc[valid_mask].copy()
    if work.empty:
        raise PreprocessingError("No quedaron registros validos tras la limpieza inicial.")

    work["periodo"] = pd.to_datetime(
        {
            "year": work["ano_num"].astype(int),
            "month": work["mes_num"].astype(int),
            "day": 1,
        }
    )

    # 3. Agregar a nivel de serie mensual (region x nivel_eess x periodo)
    series_key = list(config.data.series_key)
    monthly = (
        work.groupby([*series_key, "periodo"], as_index=False)[target_col]
        .sum()
        .sort_values([*series_key, "periodo"])
        .reset_index(drop=True)
    )

    # 4. Detectar y descartar ultimo mes incompleto si el volumen cae abruptamente
    dropped_last = False
    if config.preprocessing.drop_incomplete_last_month:
        totals_by_month = monthly.groupby("periodo")[target_col].sum().sort_index()
        if len(totals_by_month) >= 7:
            last_period = totals_by_month.index[-1]
            trailing_median = float(totals_by_month.iloc[-7:-1].median())
            last_value = float(totals_by_month.iloc[-1])
            threshold = config.preprocessing.incomplete_month_ratio_threshold
            if trailing_median > 0 and (last_value / trailing_median) < threshold:
                logger.warning(
                    "Ultimo mes %s detectado como incompleto (%.0f vs mediana %.0f); descartado.",
                    last_period.strftime("%Y-%m"),
                    last_value,
                    trailing_median,
                )
                monthly = monthly[monthly["periodo"] < last_period].copy()
                dropped_last = True

    # 5. Completar meses vacios con 0 para cada serie sobre el rango global
    all_periods = pd.date_range(
        start=monthly["periodo"].min(),
        end=monthly["periodo"].max(),
        freq="MS",
    )
    unique_series = monthly[series_key].drop_duplicates().reset_index(drop=True)

    full_grid = unique_series.merge(
        pd.DataFrame({"periodo": all_periods}),
        how="cross",
    )
    complete = full_grid.merge(monthly, on=[*series_key, "periodo"], how="left")
    complete[target_col] = complete[target_col].fillna(config.preprocessing.fill_missing_months_value).astype(float)

    # Filtrar series con longitud menor al minimo configurado
    series_lengths = complete.groupby(series_key)["periodo"].transform("count")
    complete = complete[series_lengths >= config.preprocessing.min_series_months].copy()
    if complete.empty:
        raise PreprocessingError("Ninguna serie cumple la longitud minima configurada.")

    # 6. Recortar outliers por serie usando rango intercuartilico (IQR)
    iqr_mult = config.preprocessing.outlier_iqr_multiplier
    clipped_total = 0
    complete = complete.sort_values([*series_key, "periodo"]).reset_index(drop=True)

    for _, group_idx in complete.groupby(series_key, sort=False).groups.items():
        vals = complete.loc[group_idx, target_col].to_numpy(dtype=float)
        q1, q3 = np.percentile(vals, [25, 75])
        iqr = q3 - q1
        if iqr > 0:
            lower = max(0.0, q1 - iqr_mult * iqr)
            upper = q3 + iqr_mult * iqr
            clipped = np.clip(vals, lower, upper)
            clipped_total += int(np.sum(clipped != vals))
            complete.loc[group_idx, target_col] = clipped

    dest = output_path or (config.paths.interim_dir / "atenciones_monthly.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    complete.to_parquet(dest, index=False)

    n_series = int(complete[series_key].drop_duplicates().shape[0])
    n_months = int(complete["periodo"].nunique())
    logger.info(
        "Preprocesamiento completado: %d series x %d meses = %d filas (outliers recortados=%d) -> %s",
        n_series,
        n_months,
        len(complete),
        clipped_total,
        dest,
    )
    summary = PreprocessingSummary(
        output_path=dest,
        input_rows=input_rows,
        output_rows=len(complete),
        series_count=n_series,
        months_count=n_months,
        dropped_incomplete_last_month=dropped_last,
        clipped_outliers=clipped_total,
    )
    return complete, summary
