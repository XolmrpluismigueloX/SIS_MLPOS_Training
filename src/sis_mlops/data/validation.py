"""Validacion de calidad de datos sobre el dataset ingestado con reporte JSON."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.exceptions import DataValidationError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    passed: bool
    row_count: int
    column_count: int
    missing_columns: list[str] = field(default_factory=list)
    null_ratios: dict[str, float] = field(default_factory=dict)
    non_numeric_target_count: int = 0
    negative_target_count: int = 0
    duplicate_group_rows: int = 0
    series_count: int = 0
    months_covered: int = 0
    missing_months: list[str] = field(default_factory=list)
    min_period: str | None = None
    max_period: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_ingested_data(
    df: pd.DataFrame,
    config: AppConfig,
    report_path: Path | None = None,
    raise_on_failure: bool = True,
) -> ValidationReport:
    """Ejecuta reglas de calidad sobre los datos ingestados y persiste un reporte JSON."""
    errors: list[str] = []
    warnings: list[str] = []

    required_cols = list(config.data.ingest_columns)
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        errors.append(f"Columnas requeridas faltantes: {missing_cols}")

    row_count = int(len(df))
    if row_count == 0:
        errors.append("El dataset ingestado esta vacio.")

    null_ratios: dict[str, float] = {}
    if row_count > 0:
        for col in df.columns:
            empty_mask = df[col].isna() | (df[col].astype(str).str.strip() == "")
            ratio = float(empty_mask.mean())
            null_ratios[col] = round(ratio, 6)
            if col in required_cols and ratio > config.validation.max_null_ratio:
                errors.append(
                    f"Columna '{col}' supera el umbral de nulos ({ratio:.2%} > {config.validation.max_null_ratio:.2%})."
                )

    target_col = config.data.target_column
    non_numeric_count = 0
    negative_count = 0
    if target_col in df.columns and row_count > 0:
        numeric_target = pd.to_numeric(df[target_col], errors="coerce")
        non_numeric_count = int(numeric_target.isna().sum())
        if non_numeric_count > 0:
            warnings.append(f"Se detectaron {non_numeric_count} valores no numericos en '{target_col}'.")
        negative_count = int((numeric_target < 0).sum())
        if negative_count > 0 and not config.validation.allow_negative_target:
            errors.append(f"Se detectaron {negative_count} valores negativos en '{target_col}'.")

    group_cols = [c for c in config.data.group_columns if c in df.columns]
    duplicate_rows = 0
    if group_cols and row_count > 0:
        duplicate_rows = int(df.duplicated(subset=group_cols).sum())
        if duplicate_rows > 0:
            warnings.append(f"Existen {duplicate_rows} filas duplicadas sobre {group_cols}.")

    series_count = 0
    series_cols = [c for c in config.data.series_key if c in df.columns]
    if len(series_cols) == len(config.data.series_key) and row_count > 0:
        series_count = int(df[series_cols].drop_duplicates().shape[0])
        if series_count < config.validation.min_series_count:
            errors.append(f"Cobertura insuficiente de series ({series_count} < {config.validation.min_series_count}).")

    months_covered = 0
    missing_months: list[str] = []
    min_period: str | None = None
    max_period: str | None = None
    if {"ano", "mes"}.issubset(df.columns) and row_count > 0:
        years = pd.to_numeric(df["ano"], errors="coerce")
        months = pd.to_numeric(df["mes"], errors="coerce")
        valid_mask = years.notna() & months.notna() & months.between(1, 12)
        if valid_mask.any():
            periods = pd.to_datetime(
                {
                    "year": years[valid_mask].astype(int),
                    "month": months[valid_mask].astype(int),
                    "day": 1,
                }
            )
            unique_periods = pd.DatetimeIndex(periods.unique()).sort_values()
            months_covered = int(len(unique_periods))
            min_period = unique_periods.min().strftime("%Y-%m")
            max_period = unique_periods.max().strftime("%Y-%m")

            full_range = pd.date_range(unique_periods.min(), unique_periods.max(), freq="MS")
            missing = full_range.difference(unique_periods)
            missing_months = [d.strftime("%Y-%m") for d in missing]
            if missing_months:
                warnings.append(
                    f"Huecos temporales globales detectados ({len(missing_months)} meses): {missing_months[:6]}"
                )
            if months_covered < config.validation.min_months_coverage:
                errors.append(
                    f"Cobertura temporal insuficiente ({months_covered} meses < "
                    f"{config.validation.min_months_coverage})."
                )
        else:
            errors.append("No se encontraron combinaciones validas de ano y mes.")

    report = ValidationReport(
        passed=len(errors) == 0,
        row_count=row_count,
        column_count=int(df.shape[1]),
        missing_columns=missing_cols,
        null_ratios=null_ratios,
        non_numeric_target_count=non_numeric_count,
        negative_target_count=negative_count,
        duplicate_group_rows=duplicate_rows,
        series_count=series_count,
        months_covered=months_covered,
        missing_months=missing_months,
        min_period=min_period,
        max_period=max_period,
        errors=errors,
        warnings=warnings,
    )

    dest = report_path or (config.paths.reports_dir / "validation_report.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    if report.passed:
        logger.info(
            "Validacion EXITOSA: %d filas | %d series | %d meses (%s a %s) | reporte: %s",
            report.row_count,
            report.series_count,
            report.months_covered,
            report.min_period,
            report.max_period,
            dest,
        )
    else:
        logger.error("Validacion FALLIDA con %d errores: %s", len(errors), errors)
        if raise_on_failure:
            raise DataValidationError("; ".join(errors))

    return report
