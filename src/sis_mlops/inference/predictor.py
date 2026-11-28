"""Pronostico recursivo multi-mes reutilizando exactamente las mismas 22 variables del entrenamiento."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.data.preprocessing import normalize_text
from sis_mlops.exceptions import InferenceError
from sis_mlops.features.feature_engineering import apply_categorical_dtypes, build_features
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig
from sis_mlops.training.trainer import ModelBundle

logger = get_logger(__name__)


class RecursiveForecaster:
    """Genera pronosticos mensuales recursivos (1 a N meses) para todas o un subconjunto de series."""

    def __init__(self, bundle: ModelBundle, config: AppConfig) -> None:
        self.bundle = bundle
        self.config = config
        self._origin = pd.Timestamp(bundle.min_period_origin)

    def forecast(
        self,
        history_df: pd.DataFrame,
        horizon: int | None = None,
        region: str | None = None,
        nivel_eess: str | None = None,
        output_path: Path | None = None,
    ) -> pd.DataFrame:
        """Aplica el modelo recursivamente mes a mes, retroalimentando los lags."""
        h = horizon if horizon is not None else self.config.inference.default_horizon
        if h < 1 or h > self.config.inference.max_horizon:
            raise InferenceError(f"Horizonte invalido ({h}). Debe estar entre 1 y {self.config.inference.max_horizon}.")

        series_key = list(self.config.data.series_key)
        target_col = self.config.data.target_column

        work = history_df[[*series_key, "periodo", target_col]].copy()
        work["periodo"] = pd.to_datetime(work["periodo"])
        work["region"] = work["region"].map(normalize_text)
        work["nivel_eess"] = work["nivel_eess"].map(normalize_text)

        if region is not None:
            norm_reg = normalize_text(region)
            work = work[work["region"] == norm_reg].copy()
        if nivel_eess is not None:
            norm_niv = normalize_text(nivel_eess)
            work = work[work["nivel_eess"] == norm_niv].copy()

        if work.empty:
            raise InferenceError(
                f"No existe historia disponible para los filtros region={region}, nivel_eess={nivel_eess}."
            )

        work = work.sort_values([*series_key, "periodo"]).reset_index(drop=True)
        unique_series = work[series_key].drop_duplicates().reset_index(drop=True)
        last_period = work["periodo"].max()

        step_predictions: list[pd.DataFrame] = []

        for step in range(1, h + 1):
            next_period = last_period + pd.DateOffset(months=step)
            future_rows = unique_series.copy()
            future_rows["periodo"] = next_period
            future_rows[target_col] = np.nan

            combined = pd.concat([work, future_rows], ignore_index=True)
            featured = build_features(
                combined,
                config=self.config,
                output_path=None,
                drop_na=False,
                min_period_origin=self._origin,
            )

            step_frame = featured[featured["periodo"] == next_period].copy()
            step_typed, _ = apply_categorical_dtypes(
                step_frame,
                categories=self.bundle.categories,
                cat_columns=self.bundle.categorical_columns,
            )

            X_step = step_typed[self.bundle.feature_columns]
            preds = self.bundle.strategy.predict(X_step)
            if self.config.inference.clip_negative_predictions:
                preds = np.clip(preds, 0.0, None)

            pred_df = step_frame[[*series_key, "periodo"]].copy()
            pred_df["horizon_step"] = step
            pred_df["predicted_atenciones"] = np.round(preds, 2)
            step_predictions.append(pred_df)

            # Retroalimentar la prediccion al historico para los lags del mes siguiente
            append_rows = pred_df[[*series_key, "periodo"]].copy()
            append_rows[target_col] = preds
            work = pd.concat([work, append_rows], ignore_index=True)

        result = (
            pd.concat(step_predictions, ignore_index=True).sort_values([*series_key, "periodo"]).reset_index(drop=True)
        )
        result["model_version"] = self.bundle.version_id

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_path.suffix == ".csv":
                result.to_csv(output_path, index=False)
            else:
                result.to_parquet(output_path, index=False)
            logger.info(
                "Pronosticos recursivos (%d filas, horizonte=%d) guardados en %s",
                len(result),
                h,
                output_path,
            )

        return result
