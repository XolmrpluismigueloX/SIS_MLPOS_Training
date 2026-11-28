"""CLI unica con Typer: python main.py <comando>."""

from __future__ import annotations

import json
from pathlib import Path

import typer
import uvicorn

from sis_mlops.api.main import create_app
from sis_mlops.data.synthetic import generate_synthetic_silver
from sis_mlops.logging_config import setup_logging
from sis_mlops.pipelines.inference_pipeline import run_inference_pipeline
from sis_mlops.pipelines.steps import (
    EdaStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    MonitorStep,
    OptimizeStep,
    PipelineContext,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)
from sis_mlops.pipelines.training_pipeline import run_training_pipeline
from sis_mlops.settings import load_config, load_hyperparameters, load_settings

app = typer.Typer(
    name="sis-mlops",
    help="CLI de sis-mlops: pronostico mensual de atenciones del Seguro Integral de Salud (SIS).",
    add_completion=False,
)


def _build_context(config_path: Path | None = None) -> PipelineContext:
    cfg = load_config(config_path=config_path)
    hp = load_hyperparameters()
    env = load_settings()
    setup_logging(level=env.log_level, log_dir=cfg.paths.logs_dir)
    return PipelineContext(config=cfg, hyperparams=hp, settings=env)


@app.command()
def seed(
    start_year: int = typer.Option(2021, help="Anio inicial de datos sinteticos."),
    end_year: int = typer.Option(2025, help="Anio final de datos sinteticos."),
    output_dir: Path | None = typer.Option(None, help="Directorio destino (por defecto datasets/synthetic)."),
) -> None:
    """Genera datos sinteticos con el mismo esquema Silver de MinIO (21 columnas string)."""
    ctx = _build_context()
    dest = output_dir or ctx.config.paths.synthetic_dir
    files = generate_synthetic_silver(
        output_dir=dest,
        start_year=start_year,
        end_year=end_year,
        seed=ctx.config.project.seed,
    )
    typer.echo(f"Generados {len(files)} archivos Parquet Silver sinteticos en {dest}")


@app.command()
def ingest(
    source: str | None = typer.Option(None, help="Fuente de datos: 'minio' o 'local'."),
    local_dir: Path | None = typer.Option(None, help="Directorio local de Parquets si source=local."),
) -> None:
    """Ingesta escalable con proyeccion de columnas y pre-agregacion mensual."""
    ctx = _build_context()
    IngestStep(source_override=source, local_dir_override=local_dir).run(ctx)
    res = ctx.store["ingestion_result"]
    typer.echo(
        f"Ingesta OK: {res.files_processed} archivos | "
        f"{res.raw_rows_read} -> {res.aggregated_rows} filas ({res.output_path})"
    )


@app.command()
def validate() -> None:
    """Valida calidad de los datos ingestados y genera reports/validation_report.json."""
    ctx = _build_context()
    ValidateStep().run(ctx)
    report = ctx.store["validation_report"]
    typer.echo(
        f"Validacion OK: {report.row_count} filas | {report.series_count} series | {report.months_covered} meses"
    )


@app.command()
def preprocess() -> None:
    """Normaliza texto/tildes, construye periodo mensual, completa meses y recorta outliers IQR."""
    ctx = _build_context()
    PreprocessStep().run(ctx)
    s = ctx.store["preprocessing_summary"]
    typer.echo(f"Preprocesamiento OK: {s.series_count} series x {s.months_count} meses ({s.output_path})")


@app.command()
def eda() -> None:
    """Genera resumen JSON, reporte Markdown y graficos PNG de EDA."""
    ctx = _build_context()
    EdaStep().run(ctx)
    typer.echo(f"EDA generado en {ctx.config.paths.eda_dir}")


@app.command()
def features() -> None:
    """Genera las 22 variables predictoras sin fuga de informacion."""
    ctx = _build_context()
    FeaturesStep().run(ctx)
    typer.echo(f"Features guardadas en {ctx.store['features_path']}")


@app.command()
def optimize(
    n_trials: int = typer.Option(30, min=1, help="Numero de ensayos de Optuna."),
    timeout: int | None = typer.Option(None, help="Tiempo maximo en segundos."),
) -> None:
    """Optimiza hiperparametros con Optuna (TPE + MedianPruner) y CV expansiva."""
    ctx = _build_context()
    OptimizeStep(n_trials=n_trials, timeout=timeout).run(ctx)
    res = ctx.store["optimization_result"]
    typer.echo(f"Optuna OK [{res['algorithm']}]: mejor CV WAPE={res['best_cv_wape']:.4f}")


@app.command()
def train(
    algorithm: str | None = typer.Option(None, help="Algoritmo: 'xgboost' o 'random_forest'."),
) -> None:
    """Entrena el modelo global con split temporal, early stopping y reentrenamiento final."""
    ctx = _build_context()
    TrainStep(algorithm_override=algorithm).run(ctx)
    outcome = ctx.store["training_outcome"]
    typer.echo(
        f"Entrenamiento OK [{outcome.bundle.algorithm} {outcome.bundle.version_id}] | "
        f"test WAPE={outcome.test_metrics['wape']:.4f} | core WAPE={outcome.test_core_metrics['wape']:.4f}"
    )


@app.command()
def evaluate() -> None:
    """Evalua el modelo contra baselines naive y seasonal naive, generando metricas y graficos."""
    ctx = _build_context()
    EvaluateStep().run(ctx)
    report = ctx.store["evaluation_report"]
    core = report["core_levels"]["model"]
    typer.echo(f"Evaluacion OK | core WAPE={core['wape']:.4f} | MAPE={core['mape']:.4f} | R2={core['r2']:.4f}")


@app.command()
def register() -> None:
    """Registra el modelo candidato y lo promueve a champion solo si mejora el WAPE."""
    ctx = _build_context()
    RegisterStep().run(ctx)
    res = ctx.store["registration_result"]
    typer.echo(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))


@app.command()
def predict(
    horizon: int = typer.Option(3, min=1, max=24, help="Horizonte de pronostico en meses."),
    region: str | None = typer.Option(None, help="Region especifica (opcional)."),
    nivel_eess: str | None = typer.Option(None, help="Nivel EESS especifico (opcional)."),
    output: Path | None = typer.Option(None, help="Archivo de salida CSV o Parquet."),
) -> None:
    """Genera pronostico recursivo multi-mes con el modelo champion."""
    ctx = _build_context()
    run_inference_pipeline(
        ctx,
        horizon=horizon,
        region=region,
        nivel_eess=nivel_eess,
        output_path=output,
    )
    typer.echo(f"Pronostico generado ({len(ctx.store['predictions_df'])} filas) en {ctx.store['predictions_path']}")


@app.command()
def monitor(
    retrain: bool = typer.Option(
        False, "--retrain", help="Dispara reentrenamiento automatico si hay drift o degradacion."
    ),
) -> None:
    """Evalua data drift (PSI + KS) y degradacion del WAPE."""
    ctx = _build_context()
    MonitorStep().run(ctx)
    report = ctx.store["monitoring_report"]
    typer.echo(
        f"Monitoreo | drift={report.drift_detected} | degradacion={report.degradation_detected} | "
        f"retrain_recommended={report.retrain_recommended}"
    )
    if retrain and report.retrain_recommended:
        typer.echo("Reentrenamiento automatico disparado por monitoreo...")
        run_training_pipeline(ctx, run_eda=False, run_optimize=False)
        typer.echo("Reentrenamiento completado.")


@app.command()
def pipeline(
    eda_flag: bool = typer.Option(False, "--eda", help="Ejecutar analisis exploratorio (EDA)."),
    optimize_flag: bool = typer.Option(False, "--optimize", help="Ejecutar optimizacion Optuna antes de entrenar."),
    n_trials: int = typer.Option(30, min=1, help="Numero de trials si --optimize esta activo."),
    source: str | None = typer.Option(None, help="Fuente de datos: 'minio' o 'local'."),
) -> None:
    """Ejecuta el pipeline completo de entrenamiento de extremo a extremo."""
    ctx = _build_context()
    run_training_pipeline(
        ctx,
        run_eda=eda_flag,
        run_optimize=optimize_flag,
        n_trials=n_trials,
        source_override=source,
    )
    reg = ctx.store["registration_result"]
    typer.echo(
        f"Pipeline completado | version={reg.version_id} | promoted={reg.promoted} | "
        f"{reg.metric_name}={reg.challenger_metric:.4f}"
    )


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Host de escucha (por defecto config/env)."),
    port: int | None = typer.Option(None, help="Puerto de escucha (por defecto 8010)."),
) -> None:
    """Levanta la API FastAPI con Uvicorn."""
    cfg = load_config()
    env = load_settings()
    api_host = host or env.api_host or cfg.api.host
    api_port = port or env.api_port or cfg.api.port
    fastapi_app = create_app(config=cfg, settings=env)
    uvicorn.run(fastapi_app, host=api_host, port=api_port)


def main() -> None:
    app()
