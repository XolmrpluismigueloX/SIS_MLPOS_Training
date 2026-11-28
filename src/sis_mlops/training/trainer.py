"""Patron Strategy y Factory para entrenamiento de modelos de regresion sobre series de tiempo."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

from sis_mlops.exceptions import TrainingError
from sis_mlops.features.feature_engineering import apply_categorical_dtypes, get_feature_columns
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig
from sis_mlops.training.evaluator import compute_regression_metrics
from sis_mlops.training.split import temporal_train_val_test_split

logger = get_logger(__name__)


class ModelStrategy(ABC):
    """Interfaz Strategy para algoritmos de regresion intercambiables."""

    name: str

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = dict(params)
        self.best_iteration: int | None = None

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        early_stopping_rounds: int | None = None,
    ) -> ModelStrategy:
        """Entrena el modelo."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Genera predicciones."""

    @abstractmethod
    def get_feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        """Devuelve importancia de variables normalizada."""

    def save_native(self, path: Path) -> Path | None:
        """Guarda artefacto nativo si el algoritmo lo soporta (ej. UBJSON en XGBoost)."""
        return None


class XGBoostStrategy(ModelStrategy):
    """Implementacion Strategy con XGBoost Regressor y categoricas nativas."""

    name = "xgboost"

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self.model: XGBRegressor | None = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        early_stopping_rounds: int | None = None,
    ) -> XGBoostStrategy:
        init_params = dict(self.params)
        init_params.setdefault("enable_categorical", True)
        init_params.setdefault("tree_method", "hist")
        init_params.setdefault("objective", "reg:squarederror")

        use_es = X_val is not None and y_val is not None and early_stopping_rounds is not None
        if use_es:
            init_params["early_stopping_rounds"] = early_stopping_rounds
        else:
            init_params.pop("early_stopping_rounds", None)

        self.model = XGBRegressor(**init_params)
        if use_es and X_val is not None and y_val is not None:
            self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            best_iter = getattr(self.model, "best_iteration", None)
            self.best_iteration = (
                int(best_iter) + 1 if best_iter is not None else int(init_params.get("n_estimators", 100))
            )
        else:
            self.model.fit(X_train, y_train, verbose=False)
            self.best_iteration = int(init_params.get("n_estimators", 100))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise TrainingError("XGBoostStrategy no ha sido entrenado.")
        return np.asarray(self.model.predict(X), dtype=float)

    def get_feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        if self.model is None:
            return {}
        importances = np.asarray(self.model.feature_importances_, dtype=float)
        total = float(importances.sum())
        if total > 0:
            importances = importances / total
        return {
            name: round(float(val), 6)
            for name, val in sorted(
                zip(feature_names, importances, strict=False),
                key=lambda item: item[1],
                reverse=True,
            )
        }

    def save_native(self, path: Path) -> Path | None:
        if self.model is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        return path


class RandomForestStrategy(ModelStrategy):
    """Implementacion Strategy alternativa con RandomForestRegressor."""

    name = "random_forest"

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self.pipeline: SklearnPipeline | None = None
        self._feature_order: list[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        early_stopping_rounds: int | None = None,
    ) -> RandomForestStrategy:
        cat_cols = [
            c
            for c in X_train.columns
            if isinstance(X_train[c].dtype, pd.CategoricalDtype) or X_train[c].dtype == object
        ]
        num_cols = [c for c in X_train.columns if c not in cat_cols]
        self._feature_order = [*cat_cols, *num_cols]

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    cat_cols,
                ),
                ("num", "passthrough", num_cols),
            ]
        )
        rf_params = dict(self.params)
        rf = RandomForestRegressor(**rf_params)
        self.pipeline = SklearnPipeline(steps=[("prep", preprocessor), ("model", rf)])
        self.pipeline.fit(X_train, y_train)
        self.best_iteration = int(rf_params.get("n_estimators", 300))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise TrainingError("RandomForestStrategy no ha sido entrenado.")
        return np.asarray(self.pipeline.predict(X), dtype=float)

    def get_feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        if self.pipeline is None:
            return {}
        rf: RandomForestRegressor = self.pipeline.named_steps["model"]
        importances = np.asarray(rf.feature_importances_, dtype=float)
        total = float(importances.sum())
        if total > 0:
            importances = importances / total
        ordered_names = self._feature_order or feature_names
        return {
            name: round(float(val), 6)
            for name, val in sorted(
                zip(ordered_names, importances, strict=False),
                key=lambda item: item[1],
                reverse=True,
            )
        }


class ModelFactory:
    """Factory para instanciar la estrategia de modelo configurada."""

    _REGISTRY: dict[str, type[ModelStrategy]] = {
        "xgboost": XGBoostStrategy,
        "random_forest": RandomForestStrategy,
    }

    @classmethod
    def create(cls, algorithm: str, params: dict[str, Any]) -> ModelStrategy:
        key = algorithm.lower()
        if key not in cls._REGISTRY:
            raise TrainingError(f"Algoritmo '{algorithm}' no soportado. Disponibles: {sorted(cls._REGISTRY)}")
        return cls._REGISTRY[key](params)


@dataclass
class ModelBundle:
    """Artefacto completo de modelo listo para persistencia e inferencia."""

    strategy: ModelStrategy
    algorithm: str
    feature_columns: list[str]
    categorical_columns: list[str]
    categories: dict[str, list[str]]
    min_period_origin: str
    last_train_period: str
    hyperparameters: dict[str, Any]
    best_iteration: int | None
    metrics: dict[str, float]
    feature_importances: dict[str, float]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    version_id: str = field(default_factory=lambda: datetime.now(UTC).strftime("v%Y%m%dT%H%M%SZ"))


@dataclass
class TrainingOutcome:
    bundle: ModelBundle
    holdout_predictions: pd.DataFrame
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    test_core_metrics: dict[str, float]


def train_model(
    features_df: pd.DataFrame,
    config: AppConfig,
    hyperparams_cfg: HyperparametersConfig,
    params_override: dict[str, Any] | None = None,
    algorithm_override: str | None = None,
) -> TrainingOutcome:
    """Entrena el modelo global con split temporal, early stopping y reentrenamiento final."""
    algorithm = (algorithm_override or config.model.algorithm).lower()
    algo_cfg = hyperparams_cfg.for_algorithm(algorithm)
    params = dict(algo_cfg.base_params)
    if params_override:
        params.update(params_override)

    feature_cols = get_feature_columns(config)
    target_col = config.data.target_column
    cat_cols = list(config.features.categorical_columns)

    df_typed, categories = apply_categorical_dtypes(features_df, categories=None, cat_columns=cat_cols)
    df_typed["periodo"] = pd.to_datetime(df_typed["periodo"])

    split = temporal_train_val_test_split(
        df_typed,
        val_months=config.split.val_months,
        test_months=config.split.test_months,
    )

    # 1. Entrenamiento inicial en train con early stopping sobre validacion
    eval_strategy = ModelFactory.create(algorithm, params)
    eval_strategy.fit(
        split.train[feature_cols],
        split.train[target_col],
        X_val=split.val[feature_cols],
        y_val=split.val[target_col],
        early_stopping_rounds=config.model.early_stopping_rounds,
    )

    val_pred = np.clip(eval_strategy.predict(split.val[feature_cols]), 0.0, None)
    test_pred = np.clip(eval_strategy.predict(split.test[feature_cols]), 0.0, None)

    val_metrics = compute_regression_metrics(split.val[target_col].to_numpy(), val_pred)
    test_metrics = compute_regression_metrics(split.test[target_col].to_numpy(), test_pred)

    # Metricas core excluyendo nivel_eess = "0" (documentado en seccion 1.6 y 1.7)
    excluded = {n.upper() for n in config.model.exclude_niveles_in_core_metrics}
    core_mask = ~split.test["nivel_eess"].astype(str).str.upper().isin(excluded)
    if core_mask.any():
        test_core_metrics = compute_regression_metrics(
            split.test.loc[core_mask, target_col].to_numpy(),
            test_pred[core_mask.to_numpy()],
        )
    else:
        test_core_metrics = dict(test_metrics)

    holdout_df = split.test[[*config.data.series_key, "periodo", target_col, "lag_1", "lag_12"]].copy()
    holdout_df["y_pred"] = test_pred

    best_iter = eval_strategy.best_iteration
    logger.info(
        "Evaluacion holdout [%s] | best_iter=%s | test WAPE=%.4f | core WAPE=%.4f | R2=%.4f",
        algorithm,
        best_iter,
        test_metrics["wape"],
        test_core_metrics["wape"],
        test_core_metrics["r2"],
    )

    # 2. Reentrenamiento final con todo el historico usando el numero optimo de arboles
    prod_params = dict(params)
    if config.model.retrain_full_history:
        if algorithm == "xgboost" and best_iter is not None:
            prod_params["n_estimators"] = max(10, int(best_iter))
        prod_strategy = ModelFactory.create(algorithm, prod_params)
        prod_strategy.fit(
            df_typed[feature_cols],
            df_typed[target_col],
            X_val=None,
            y_val=None,
            early_stopping_rounds=None,
        )
    else:
        prod_strategy = eval_strategy

    importances = prod_strategy.get_feature_importances(feature_cols)

    # Origen temporal para time_index (periodo correspondiente a time_index == 0)
    min_idx_row = df_typed.loc[df_typed["time_index"].idxmin()]
    origin_ts = pd.Timestamp(min_idx_row["periodo"]) - pd.DateOffset(months=int(min_idx_row["time_index"]))

    bundle = ModelBundle(
        strategy=prod_strategy,
        algorithm=algorithm,
        feature_columns=feature_cols,
        categorical_columns=cat_cols,
        categories=categories,
        min_period_origin=origin_ts.strftime("%Y-%m-%d"),
        last_train_period=df_typed["periodo"].max().strftime("%Y-%m-%d"),
        hyperparameters=prod_params,
        best_iteration=best_iter,
        metrics={
            "val_wape": val_metrics["wape"],
            "test_wape": test_metrics["wape"],
            "test_core_wape": test_core_metrics["wape"],
            "test_core_mape": test_core_metrics["mape"],
            "test_core_r2": test_core_metrics["r2"],
            "test_mae": test_metrics["mae"],
            "test_rmse": test_metrics["rmse"],
            "wape": test_metrics["wape"],
        },
        feature_importances=importances,
    )

    return TrainingOutcome(
        bundle=bundle,
        holdout_predictions=holdout_df,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_core_metrics=test_core_metrics,
    )
