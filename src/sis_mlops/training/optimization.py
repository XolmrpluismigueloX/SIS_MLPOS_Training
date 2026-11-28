"""Optimizacion de hiperparametros con Optuna (TPE + MedianPruner) y CV de ventana expansiva."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from sis_mlops.features.feature_engineering import apply_categorical_dtypes, get_feature_columns
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig
from sis_mlops.training.evaluator import compute_regression_metrics
from sis_mlops.training.split import expanding_window_splits
from sis_mlops.training.trainer import ModelFactory

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest_params(trial: optuna.Trial, search_space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    suggested: dict[str, Any] = {}
    for name, spec in search_space.items():
        ptype = spec.get("type", "float")
        if ptype == "int":
            suggested[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif ptype == "float":
            suggested[name] = trial.suggest_float(
                name,
                float(spec["low"]),
                float(spec["high"]),
                log=bool(spec.get("log", False)),
            )
        elif ptype == "categorical":
            suggested[name] = trial.suggest_categorical(name, list(spec["choices"]))
    return suggested


def optimize_hyperparameters(
    features_df: pd.DataFrame,
    config: AppConfig,
    hyperparams_cfg: HyperparametersConfig,
    n_trials: int = 30,
    timeout: int | None = None,
    algorithm_override: str | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Ejecuta Optuna minimizando WAPE promedio sobre folds de ventana expansiva."""
    algorithm = (algorithm_override or config.model.algorithm).lower()
    algo_cfg = hyperparams_cfg.for_algorithm(algorithm)
    feature_cols = get_feature_columns(config)
    target_col = config.data.target_column
    cat_cols = list(config.features.categorical_columns)

    df_typed, _ = apply_categorical_dtypes(features_df, cat_columns=cat_cols)
    df_typed["periodo"] = pd.to_datetime(df_typed["periodo"])

    # Reservar test_months finales para no optimizar sobre el conjunto de prueba
    periods = pd.DatetimeIndex(df_typed["periodo"].unique()).sort_values()
    if len(periods) > config.split.test_months + config.split.cv_n_splits * config.split.cv_val_months + 6:
        dev_periods = set(periods[: -config.split.test_months])
        dev_df = df_typed[df_typed["periodo"].isin(dev_periods)].copy()
    else:
        dev_df = df_typed

    folds = expanding_window_splits(
        dev_df,
        n_splits=config.split.cv_n_splits,
        val_months=config.split.cv_val_months,
    )

    def objective(trial: optuna.Trial) -> float:
        params = dict(algo_cfg.base_params)
        params.update(_suggest_params(trial, algo_cfg.optuna_space))
        fold_wapes: list[float] = []

        for step_idx, (tr_df, va_df) in enumerate(folds):
            strategy = ModelFactory.create(algorithm, params)
            strategy.fit(
                tr_df[feature_cols],
                tr_df[target_col],
                X_val=va_df[feature_cols],
                y_val=va_df[target_col],
                early_stopping_rounds=config.model.early_stopping_rounds,
            )
            preds = np.clip(strategy.predict(va_df[feature_cols]), 0.0, None)
            wape = compute_regression_metrics(va_df[target_col].to_numpy(), preds)["wape"]
            fold_wapes.append(wape)

            trial.report(float(np.mean(fold_wapes)), step=step_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_wapes))

    sampler = optuna.samplers.TPESampler(seed=config.project.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(3, n_trials // 5))
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    best_params = dict(algo_cfg.base_params)
    best_params.update(study.best_params)

    result = {
        "algorithm": algorithm,
        "n_trials": len(study.trials),
        "best_cv_wape": round(float(study.best_value), 6),
        "best_params": best_params,
    }

    dest = output_path or (config.paths.experiments_dir / f"best_hyperparameters_{algorithm}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Optuna completado [%s]: %d trials | mejor CV WAPE=%.4f | guardado en %s",
        algorithm,
        len(study.trials),
        study.best_value,
        dest,
    )
    return result
