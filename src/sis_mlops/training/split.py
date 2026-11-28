"""Particion temporal estricta (train -> val -> test) y validacion cruzada de ventana expansiva."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from sis_mlops.exceptions import TrainingError


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end: pd.Timestamp
    val_end: pd.Timestamp
    test_end: pd.Timestamp


def temporal_train_val_test_split(
    df: pd.DataFrame,
    val_months: int = 6,
    test_months: int = 6,
    date_col: str = "periodo",
) -> TemporalSplit:
    """Divide el dataset cronologicamente sin mezcla aleatoria.

    Los ultimos `test_months` meses conforman test, los `val_months` previos
    conforman validacion y todo el historico anterior conforma train.
    """
    if date_col not in df.columns:
        raise TrainingError(f"Columna de fecha '{date_col}' no existe en el dataset.")

    periods = pd.DatetimeIndex(pd.to_datetime(df[date_col]).unique()).sort_values()
    min_required = val_months + test_months + 6
    if len(periods) < min_required:
        raise TrainingError(
            f"Insuficientes meses ({len(periods)}) para split temporal (requiere al menos {min_required} meses)."
        )

    test_periods = set(periods[-test_months:])
    val_periods = set(periods[-(val_months + test_months) : -test_months])
    train_periods = set(periods[: -(val_months + test_months)])

    dt_series = pd.to_datetime(df[date_col])
    train_df = df[dt_series.isin(train_periods)].copy().reset_index(drop=True)
    val_df = df[dt_series.isin(val_periods)].copy().reset_index(drop=True)
    test_df = df[dt_series.isin(test_periods)].copy().reset_index(drop=True)

    return TemporalSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        train_end=max(train_periods),
        val_end=max(val_periods),
        test_end=max(test_periods),
    )


def expanding_window_splits(
    df: pd.DataFrame,
    n_splits: int = 4,
    val_months: int = 3,
    date_col: str = "periodo",
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Genera folds de validacion cruzada de ventana expansiva para optimizacion."""
    periods = pd.DatetimeIndex(pd.to_datetime(df[date_col]).unique()).sort_values()
    total_val = n_splits * val_months
    if len(periods) <= total_val + 6:
        raise TrainingError(
            f"Insuficientes meses ({len(periods)}) para {n_splits} folds expansivos de {val_months} meses."
        )

    dt_series = pd.to_datetime(df[date_col])
    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    start_val_idx = len(periods) - total_val

    for fold in range(n_splits):
        val_start = start_val_idx + fold * val_months
        val_end = val_start + val_months
        train_p = set(periods[:val_start])
        val_p = set(periods[val_start:val_end])
        tr = df[dt_series.isin(train_p)].copy().reset_index(drop=True)
        va = df[dt_series.isin(val_p)].copy().reset_index(drop=True)
        splits.append((tr, va))

    return splits
