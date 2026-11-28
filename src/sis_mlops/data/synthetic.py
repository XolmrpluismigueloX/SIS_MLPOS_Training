"""Generador de datos sinteticos con el mismo esquema Silver de MinIO (21 columnas string)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)

# Regiones representativas con variantes de tildes para probar normalizacion
DEFAULT_REGIONS: list[tuple[str, str, float]] = [
    ("LIMA", "LIMA", 1.00),
    ("ÁNCASH", "ANCASH", 0.34),
    ("AREQUIPA", "AREQUIPA", 0.42),
    ("CUSCO", "CUSCO", 0.38),
    ("PIURA", "PIURA", 0.45),
    ("LA LIBERTAD", "LA LIBERTAD", 0.40),
    ("JUNÍN", "JUNIN", 0.32),
    ("HUÁNUCO", "HUANUCO", 0.25),
    ("CAJAMARCA", "CAJAMARCA", 0.36),
    ("LORETO", "LORETO", 0.28),
]

NIVEL_BASE_VOLUME: dict[str, float] = {
    "0": 8.0,
    "I": 45_000.0,
    "II": 18_000.0,
    "III": 9_500.0,
}

SEXOS = ["MASCULINO", "FEMENINO"]
GRUPOS_EDAD = ["00-11", "12-17", "18-29", "30-59", "60+"]
PLANES = ["SIS GRATUITO", "SIS PARA TODOS"]
SERVICIOS = [("056", "CONSULTA EXTERNA"), ("062", "ATENCION PREVENTIVA")]


def generate_synthetic_silver(
    output_dir: Path,
    start_year: int = 2021,
    end_year: int = 2025,
    regions: list[tuple[str, str, float]] | None = None,
    seed: int = 42,
    include_anomalies: bool = True,
) -> list[Path]:
    """Genera particiones Parquet Silver (anio=YYYY/semestre=S1|S2) con 21 columnas string.

    Incluye `_SUCCESS.json`, variantes con/sin tilde, vacios en provincia/distrito
    y los 4 niveles de establecimiento (0, I, II, III).
    """
    rng = np.random.default_rng(seed)
    region_specs = regions or DEFAULT_REGIONS
    output_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []

    month_counter = 0
    for year in range(start_year, end_year + 1):
        for semester, months in [("S1", range(1, 7)), ("S2", range(7, 13))]:
            part_dir = output_dir / f"anio={year}" / f"semestre={semester}"
            part_dir.mkdir(parents=True, exist_ok=True)
            rows: list[dict[str, str]] = []

            for month in months:
                month_counter += 1
                seasonal = 1.0 + 0.14 * np.sin(2.0 * np.pi * (month - 1) / 12.0)
                trend = 1.0 + 0.004 * month_counter

                for reg_accent, reg_plain, reg_scale in region_specs:
                    for nivel, base_vol in NIVEL_BASE_VOLUME.items():
                        # Total mensual aproximado de la serie region x nivel
                        expected_total = base_vol * reg_scale * seasonal * trend
                        noise = float(rng.normal(1.0, 0.04))
                        series_total = max(1.0, expected_total * noise)

                        # Distribuir en combinaciones sexo x grupo_edad
                        n_splits = len(SEXOS) * len(GRUPOS_EDAD)
                        weights = rng.dirichlet(np.ones(n_splits) * 2.0)
                        split_idx = 0
                        for sexo in SEXOS:
                            for grupo in GRUPOS_EDAD:
                                val = max(0, int(round(series_total * weights[split_idx])))
                                split_idx += 1
                                # Alterna tildes ocasionalmente para probar normalizacion
                                region_raw = reg_accent if (include_anomalies and rng.random() < 0.35) else reg_plain
                                cod_srv, desc_srv = SERVICIOS[split_idx % len(SERVICIOS)]
                                provincia = "" if (include_anomalies and rng.random() < 0.1) else f"PROV_{reg_plain}"
                                distrito = "" if (include_anomalies and rng.random() < 0.1) else f"DIST_{reg_plain}"
                                rows.append(
                                    {
                                        "ano": str(year),
                                        "mes": f"{month:02d}",
                                        "region": region_raw,
                                        "provincia": provincia,
                                        "ubigeo_distrito": "150101",
                                        "distrito": distrito,
                                        "cod_unidad_ejecutora": "001",
                                        "desc_unidad_ejecutora": f"UE_{reg_plain}",
                                        "cod_ipress": f"000{nivel}",
                                        "ipress": f"IPRESS_{reg_plain}_{nivel}",
                                        "nivel_eess": nivel,
                                        "plan_seguro": PLANES[split_idx % len(PLANES)],
                                        "cod_servicio": cod_srv,
                                        "desc_servicio": desc_srv,
                                        "sexo": sexo,
                                        "grupo_edad": grupo,
                                        "atenciones": str(val),
                                        "_anio_origen": str(year),
                                        "_semestre_origen": semester,
                                        "_archivo_origen": f"sis_{year}_{semester}.parquet",
                                        "_archivo_interno": "part-00000.parquet",
                                    }
                                )

            df = pd.DataFrame(rows).astype(str)
            parquet_path = part_dir / f"part-{year}-{semester}.parquet"
            df.to_parquet(parquet_path, index=False)
            written_files.append(parquet_path)

            # Archivo _SUCCESS.json que la ingesta debe ignorar
            success_path = part_dir / "_SUCCESS.json"
            success_path.write_text(
                json.dumps({"status": "SUCCESS", "rows": len(df)}),
                encoding="utf-8",
            )

    logger.info(
        "Datos sinteticos Silver generados: %d archivos Parquet en %s (%d-%d)",
        len(written_files),
        output_dir,
        start_year,
        end_year,
    )
    return written_files
