"""Ingesta escalable desde capa Silver (MinIO o local) con proyeccion de columnas y pre-agregacion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sis_mlops.data.minio_client import ParquetRepository
from sis_mlops.exceptions import DataIngestionError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    output_path: Path
    files_processed: int
    raw_rows_read: int
    aggregated_rows: int


def ingest_silver_data(
    repository: ParquetRepository,
    config: AppConfig,
    output_path: Path | None = None,
) -> IngestionResult:
    """Lee solo las columnas requeridas de cada Parquet y pre-agrega por mes en streaming."""
    parquet_files = repository.list_parquet_files()
    if not parquet_files:
        raise DataIngestionError("No se encontraron archivos Parquet validos para ingestar.")

    ingest_cols = list(config.data.ingest_columns)
    group_cols = list(config.data.group_columns)
    target_col = config.data.target_column

    partial_frames: list[pd.DataFrame] = []
    total_raw_rows = 0

    for idx, file_id in enumerate(parquet_files, start=1):
        df = repository.read_parquet(file_id, columns=ingest_cols)
        if df.empty:
            continue

        total_raw_rows += len(df)
        missing_cols = [c for c in ingest_cols if c not in df.columns]
        if missing_cols:
            raise DataIngestionError(f"El archivo {file_id} no contiene las columnas requeridas: {missing_cols}")

        # Normalizar tipos basicos para pre-agregacion segura por archivo
        for col in group_cols:
            df[col] = df[col].astype("string").str.strip().fillna("")

        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        grouped = df.groupby(group_cols, dropna=False, as_index=False)[target_col].sum(min_count=1)
        partial_frames.append(grouped)

        if idx % 50 == 0 or idx == len(parquet_files):
            logger.info(
                "Ingesta progreso: %d/%d archivos | filas crudas acumuladas=%d",
                idx,
                len(parquet_files),
                total_raw_rows,
            )

    if not partial_frames:
        raise DataIngestionError("Todos los archivos Parquet estaban vacios.")

    combined = pd.concat(partial_frames, ignore_index=True)
    aggregated = combined.groupby(group_cols, dropna=False, as_index=False)[target_col].sum(min_count=1)

    dest = output_path or (config.paths.raw_dir / "atenciones_ingested.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    aggregated.to_parquet(dest, index=False)

    logger.info(
        "Ingesta completada: %d archivos | %d filas crudas -> %d filas pre-agregadas en %s",
        len(parquet_files),
        total_raw_rows,
        len(aggregated),
        dest,
    )
    return IngestionResult(
        output_path=dest,
        files_processed=len(parquet_files),
        raw_rows_read=total_raw_rows,
        aggregated_rows=len(aggregated),
    )
