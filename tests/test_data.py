"""Pruebas unitarias de datos: sinteticos, ingesta, validacion, preprocesamiento y EDA."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sis_mlops.data.eda import run_eda
from sis_mlops.data.ingestion import ingest_silver_data
from sis_mlops.data.minio_client import LocalParquetRepository, build_repository
from sis_mlops.data.preprocessing import normalize_text, preprocess_monthly_series
from sis_mlops.data.validation import validate_ingested_data
from sis_mlops.exceptions import DataValidationError
from sis_mlops.settings import AppConfig, EnvSettings


def test_synthetic_silver_schema_and_success_file(synthetic_silver_dir: Path, isolated_config: AppConfig) -> None:
    repo = LocalParquetRepository(
        root_dir=synthetic_silver_dir,
        ignore_filenames=isolated_config.data.ignore_filenames,
    )
    files = repo.list_parquet_files()
    assert len(files) == 6  # 3 anios x 2 semestres
    assert all(not f.endswith("_SUCCESS.json") for f in files)

    sample_df = pd.read_parquet(files[0])
    assert len(sample_df.columns) == 21
    assert set(sample_df.columns) == set(isolated_config.data.silver_columns)
    assert all(pd.api.types.is_string_dtype(dtype) for dtype in sample_df.dtypes)


def test_ingest_projects_columns_and_preaggregates(
    synthetic_silver_dir: Path, isolated_config: AppConfig, env_settings: EnvSettings
) -> None:
    repo = build_repository(isolated_config, env_settings, local_dir_override=synthetic_silver_dir)
    result = ingest_silver_data(repo, isolated_config)
    assert result.files_processed == 6
    assert result.output_path.exists()
    df = pd.read_parquet(result.output_path)
    assert list(df.columns) == isolated_config.data.ingest_columns
    assert result.aggregated_rows <= result.raw_rows_read


def test_validation_passes_on_valid_data_and_fails_on_negative(
    synthetic_silver_dir: Path, isolated_config: AppConfig, env_settings: EnvSettings
) -> None:
    repo = build_repository(isolated_config, env_settings, local_dir_override=synthetic_silver_dir)
    res = ingest_silver_data(repo, isolated_config)
    df = pd.read_parquet(res.output_path)

    report = validate_ingested_data(df, isolated_config)
    assert report.passed is True
    assert report.months_covered == 36
    assert (isolated_config.paths.reports_dir / "validation_report.json").exists()

    bad_df = df.copy()
    bad_df.loc[0, "atenciones"] = -100.0
    with pytest.raises(DataValidationError):
        validate_ingested_data(bad_df, isolated_config, raise_on_failure=True)


def test_normalize_text_strips_accents() -> None:
    assert normalize_text("  Áncash  ") == "ANCASH"
    assert normalize_text("Junín") == "JUNIN"
    assert normalize_text("Huánuco") == "HUANUCO"


def test_preprocess_normalizes_fills_missing_and_clips_outliers(
    synthetic_silver_dir: Path, isolated_config: AppConfig, env_settings: EnvSettings
) -> None:
    repo = build_repository(isolated_config, env_settings, local_dir_override=synthetic_silver_dir)
    res = ingest_silver_data(repo, isolated_config)
    df = pd.read_parquet(res.output_path)

    # Inyectar un outlier extremo y un hueco temporal en una serie
    df.loc[
        (df["region"].isin(["LIMA"])) & (df["nivel_eess"] == "I") & (df["ano"] == "2024") & (df["mes"] == "06"),
        "atenciones",
    ] = 9_999_999.0
    df = df[~((df["region"] == "LIMA") & (df["nivel_eess"] == "II") & (df["ano"] == "2024") & (df["mes"] == "03"))]

    monthly, summary = preprocess_monthly_series(df, isolated_config)
    assert summary.series_count == 12  # 3 regiones normalizadas x 4 niveles
    assert set(monthly["region"].unique()) == {"LIMA", "ANCASH", "JUNIN"}
    assert summary.clipped_outliers >= 1
    assert len(monthly) == 12 * summary.months_count


def test_preprocess_drops_incomplete_last_month(isolated_config: AppConfig) -> None:
    rows = []
    for m in pd.date_range("2023-01-01", periods=15, freq="MS"):
        val = 1000.0 if m < pd.Timestamp("2024-03-01") else 100.0
        rows.append(
            {
                "ano": str(m.year),
                "mes": f"{m.month:02d}",
                "region": "LIMA",
                "nivel_eess": "I",
                "sexo": "FEMENINO",
                "grupo_edad": "30-59",
                "atenciones": val,
            }
        )
    df = pd.DataFrame(rows)
    monthly, summary = preprocess_monthly_series(df, isolated_config)
    assert summary.dropped_incomplete_last_month is True
    assert monthly["periodo"].max() == pd.Timestamp("2024-02-01")


def test_eda_generates_json_markdown_and_charts(
    synthetic_silver_dir: Path, isolated_config: AppConfig, env_settings: EnvSettings
) -> None:
    repo = build_repository(isolated_config, env_settings, local_dir_override=synthetic_silver_dir)
    res = ingest_silver_data(repo, isolated_config)
    monthly, _ = preprocess_monthly_series(pd.read_parquet(res.output_path), isolated_config)
    summary = run_eda(monthly, isolated_config)

    assert summary["series_count"] == 12
    assert (isolated_config.paths.eda_dir / "eda_summary.json").exists()
    assert (isolated_config.paths.eda_dir / "eda_report.md").exists()
    assert (isolated_config.paths.eda_dir / "national_trend.png").exists()


def test_ingest_handles_uppercase_and_accented_parquet_columns(
    tmp_path: Path, isolated_config: AppConfig, env_settings: EnvSettings
) -> None:
    upper_dir = tmp_path / "upper_silver"
    upper_dir.mkdir(parents=True, exist_ok=True)
    df_upper = pd.DataFrame(
        {
            "AÑO": ["2024", "2024"],
            "MES": ["01", "01"],
            "REGION": ["LIMA", "LIMA"],
            "NIVEL_EESS": ["I", "I"],
            "SEXO": ["FEMENINO", "FEMENINO"],
            "GRUPO_EDAD": ["30-59", "30-59"],
            "ATENCIONES": ["100", "250"],
            "PROVINCIA": ["LIMA", "LIMA"],
        }
    )
    df_upper.to_parquet(upper_dir / "OPENDATA_DS_01_2024.parquet", index=False)

    repo = build_repository(isolated_config, env_settings, local_dir_override=upper_dir)
    res = ingest_silver_data(repo, isolated_config)
    ingested = pd.read_parquet(res.output_path)
    assert list(ingested.columns) == isolated_config.data.ingest_columns
    assert float(ingested["atenciones"].iloc[0]) == 350.0
