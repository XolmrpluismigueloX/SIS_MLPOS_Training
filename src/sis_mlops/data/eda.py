"""Analisis Exploratorio de Datos (EDA) reproducible: resumen JSON, reporte Markdown y graficos PNG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


def run_eda(
    df: pd.DataFrame,
    config: AppConfig,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Genera artefactos de EDA reproducibles sobre la tabla mensual preprocesada."""
    out = output_dir or config.paths.eda_dir
    out.mkdir(parents=True, exist_ok=True)

    target_col = config.data.target_column
    work = df.copy()
    work["periodo"] = pd.to_datetime(work["periodo"])
    work["month"] = work["periodo"].dt.month

    total_attentions = float(work[target_col].sum())
    n_series = int(work[list(config.data.series_key)].drop_duplicates().shape[0])
    n_months = int(work["periodo"].nunique())
    min_period = work["periodo"].min().strftime("%Y-%m")
    max_period = work["periodo"].max().strftime("%Y-%m")

    by_nivel = work.groupby("nivel_eess")[target_col].agg(["sum", "mean", "median", "count"]).reset_index()
    by_nivel["share_pct"] = (by_nivel["sum"] / max(total_attentions, 1.0)) * 100.0

    by_region = work.groupby("region")[target_col].sum().sort_values(ascending=False)
    top_regions = {str(k): round(float(v), 2) for k, v in by_region.head(10).items()}

    national_monthly = work.groupby("periodo")[target_col].sum().sort_index()
    seasonality = work.groupby("month")[target_col].mean().sort_index()

    summary: dict[str, Any] = {
        "rows": int(len(work)),
        "series_count": n_series,
        "months_count": n_months,
        "period_range": {"min": min_period, "max": max_period},
        "total_atenciones": round(total_attentions, 2),
        "mean_series_month": round(float(work[target_col].mean()), 2),
        "median_series_month": round(float(work[target_col].median()), 2),
        "zero_ratio": round(float((work[target_col] == 0).mean()), 6),
        "by_nivel_eess": [
            {
                "nivel_eess": str(row["nivel_eess"]),
                "sum": round(float(row["sum"]), 2),
                "mean": round(float(row["mean"]), 2),
                "median": round(float(row["median"]), 2),
                "share_pct": round(float(row["share_pct"]), 4),
            }
            for _, row in by_nivel.iterrows()
        ],
        "top_10_regions": top_regions,
    }

    # 1. Guardar resumen JSON
    summary_path = out / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Graficos PNG
    charts: list[str] = []

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(national_monthly.index, national_monthly.values, marker="o", linewidth=1.8)
    ax.set_title("Atenciones Mensuales SIS - Total Nacional")
    ax.set_xlabel("Periodo")
    ax.set_ylabel("Atenciones")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p1 = out / "national_trend.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    charts.append(p1.name)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(by_nivel["nivel_eess"].astype(str), by_nivel["sum"].values, color="#2b6cb0")
    ax.set_title("Volumen Total de Atenciones por Nivel EESS")
    ax.set_xlabel("Nivel EESS")
    ax.set_ylabel("Atenciones")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = out / "volume_by_nivel.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    charts.append(p2.name)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    top10 = by_region.head(10).iloc[::-1]
    ax.barh(top10.index.astype(str), top10.values, color="#2f855a")
    ax.set_title("Top 10 Regiones por Volumen Total de Atenciones")
    ax.set_xlabel("Atenciones")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    p3 = out / "top_regions.png"
    fig.savefig(p3, dpi=120)
    plt.close(fig)
    charts.append(p3.name)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(seasonality.index, seasonality.values, marker="s", color="#c05621", linewidth=2)
    ax.set_xticks(range(1, 13))
    ax.set_title("Estacionalidad Promedio por Mes del Anio")
    ax.set_xlabel("Mes")
    ax.set_ylabel("Promedio de Atenciones por Serie")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p4 = out / "monthly_seasonality.png"
    fig.savefig(p4, dpi=120)
    plt.close(fig)
    charts.append(p4.name)

    # 3. Reporte Markdown
    md_lines = [
        "# Reporte de Analisis Exploratorio (EDA) - SIS MLOps",
        "",
        "## Resumen general",
        f"- **Filas (serie x mes)**: {summary['rows']:,}",
        f"- **Series unicas (`region x nivel_eess`)**: {summary['series_count']}",
        f"- **Meses cubiertos**: {summary['months_count']} ({min_period} a {max_period})",
        f"- **Total de atenciones**: {summary['total_atenciones']:,.0f}",
        f"- **Proporcion de ceros**: {summary['zero_ratio']:.2%}",
        "",
        "## Distribucion por `nivel_eess`",
        "| Nivel | Total Atenciones | Media | Mediana | Participacion (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in summary["by_nivel_eess"]:
        md_lines.append(
            f"| {item['nivel_eess']} | {item['sum']:,.0f} | {item['mean']:,.1f} | "
            f"{item['median']:,.1f} | {item['share_pct']:.2f}% |"
        )
    md_lines.extend(["", "## Graficos generados"])
    for chart in charts:
        md_lines.append(f"- `{chart}`")

    md_path = out / "eda_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    logger.info("EDA generado en %s (%d graficos + JSON + Markdown)", out, len(charts))
    return summary
