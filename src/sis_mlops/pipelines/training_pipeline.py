"""Pipeline completo de entrenamiento extremo a extremo."""

from __future__ import annotations

from pathlib import Path

from sis_mlops.pipelines.steps import (
    EdaStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    OptimizeStep,
    Pipeline,
    PipelineContext,
    PipelineStep,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)


def run_training_pipeline(
    ctx: PipelineContext,
    run_eda: bool = False,
    run_optimize: bool = False,
    n_trials: int = 30,
    source_override: str | None = None,
    local_dir_override: Path | None = None,
) -> PipelineContext:
    """Ejecuta ingest -> validate -> preprocess -> [eda] -> features -> [optimize] -> train -> evaluate -> register."""
    steps: list[PipelineStep] = [
        IngestStep(source_override=source_override, local_dir_override=local_dir_override),
        ValidateStep(),
        PreprocessStep(),
    ]
    if run_eda:
        steps.append(EdaStep())
    steps.append(FeaturesStep())
    if run_optimize:
        steps.append(OptimizeStep(n_trials=n_trials))
    steps.extend([TrainStep(), EvaluateStep(), RegisterStep()])

    pipeline = Pipeline(steps=steps, name="training-pipeline")
    return pipeline.run(ctx)
