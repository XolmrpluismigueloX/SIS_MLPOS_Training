"""Pipeline de inferencia batch multi-mes."""

from __future__ import annotations

from pathlib import Path

from sis_mlops.pipelines.steps import Pipeline, PipelineContext, PredictStep


def run_inference_pipeline(
    ctx: PipelineContext,
    horizon: int | None = None,
    region: str | None = None,
    nivel_eess: str | None = None,
    output_path: Path | None = None,
) -> PipelineContext:
    """Ejecuta pronostico recursivo batch usando el modelo champion registrado."""
    pipeline = Pipeline(
        steps=[
            PredictStep(
                horizon=horizon,
                region=region,
                nivel_eess=nivel_eess,
                output_path=output_path,
            )
        ],
        name="inference-pipeline",
    )
    return pipeline.run(ctx)
