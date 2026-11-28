"""Wrapper MLflow pyfunc para servir y registrar ModelBundle de sis-mlops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sis_mlops.features.feature_engineering import apply_categorical_dtypes
from sis_mlops.persistence.joblib_manager import load_model_bundle

try:
    import mlflow.pyfunc as _mlflow_pyfunc

    _BASE_CLASS: type[Any] = _mlflow_pyfunc.PythonModel
except ImportError:  # pragma: no cover - mlflow es dependencia opcional

    class _FallbackPythonModel:
        """Fallback cuando mlflow no esta instalado en el entorno local."""

    _BASE_CLASS = _FallbackPythonModel


class SisForecasterPyfunc(_BASE_CLASS):  # type: ignore[misc, valid-type]
    """Modelo MLflow pyfunc que envuelve un ModelBundle persistido en Joblib."""

    def __init__(self) -> None:
        self.bundle: Any = None

    def load_context(self, context: Any) -> None:
        artifact_path = Path(context.artifacts["model_bundle"])
        self.bundle = load_model_bundle(artifact_path)

    def predict(self, context: Any, model_input: pd.DataFrame) -> np.ndarray:
        if self.bundle is None:
            raise RuntimeError("El modelo pyfunc no ha sido cargado.")
        df_typed, _ = apply_categorical_dtypes(
            model_input,
            categories=self.bundle.categories,
            cat_columns=self.bundle.categorical_columns,
        )
        X = df_typed[self.bundle.feature_columns]
        preds = self.bundle.strategy.predict(X)
        return np.asarray(np.clip(preds, 0.0, None), dtype=float)
