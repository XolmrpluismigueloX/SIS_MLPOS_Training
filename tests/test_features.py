"""Pruebas unitarias de ingenieria de variables (22 predictores sin fuga de informacion)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sis_mlops.features.feature_engineering import (
    FEATURE_COLUMNS,
    apply_categorical_dtypes,
    build_features,
    get_feature_columns,
)
from sis_mlops.settings import AppConfig


def _sample_monthly_df(n_months: int = 24) -> pd.DataFrame:
    periods = pd.date_range("2023-01-01", periods=n_months, freq="MS")
    rows = []
    for reg in ["LIMA", "ANCASH"]:
        for niv in ["I", "II"]:
            for idx, p in enumerate(periods):
                rows.append(
                    {
                        "region": reg,
                        "nivel_eess": niv,
                        "periodo": p,
                        "atenciones": float(1000 + idx * 25 + (100 if reg == "LIMA" else 0)),
                    }
                )
    return pd.DataFrame(rows)


def test_feature_count_is_22(isolated_config: AppConfig) -> None:
    cols = get_feature_columns(isolated_config)
    assert len(cols) == 22
    assert cols == FEATURE_COLUMNS


def test_build_features_no_data_leakage(isolated_config: AppConfig) -> None:
    df = _sample_monthly_df(24)
    feat_original = build_features(df, isolated_config, drop_na=True)

    # Perturbar el valor real del ultimo mes t y verificar que ninguna feature en t cambie
    last_period = df["periodo"].max()
    df_perturbed = df.copy()
    df_perturbed.loc[df_perturbed["periodo"] == last_period, "atenciones"] = 999_999.0
    feat_perturbed = build_features(df_perturbed, isolated_config, drop_na=True)

    feature_cols = get_feature_columns(isolated_config)
    orig_last = feat_original[feat_original["periodo"] == last_period][feature_cols].reset_index(drop=True)
    pert_last = feat_perturbed[feat_perturbed["periodo"] == last_period][feature_cols].reset_index(drop=True)

    pd.testing.assert_frame_equal(orig_last, pert_last)


def test_lags_and_rolling_exact_values(isolated_config: AppConfig) -> None:
    df = _sample_monthly_df(20)
    feat = build_features(df, isolated_config, drop_na=True)
    lima_i = feat[(feat["region"] == "LIMA") & (feat["nivel_eess"] == "I")].sort_values("periodo")
    first_row = lima_i.iloc[0]

    # En idx=12 (mes 13), y=1100 + 12*25 = 1400; lag_1 debe ser 1375 y lag_12 debe ser 1100
    assert np.isclose(first_row["lag_1"], 1375.0)
    assert np.isclose(first_row["lag_12"], 1100.0)
    assert np.isclose(first_row["rolling_mean_3"], np.mean([1325.0, 1350.0, 1375.0]))
    assert np.isclose(first_row["momentum"], first_row["lag_1"] - first_row["lag_3"])


def test_apply_categorical_dtypes_preserves_categories() -> None:
    df = _sample_monthly_df(4)
    typed, cats = apply_categorical_dtypes(df)
    assert isinstance(typed["region"].dtype, pd.CategoricalDtype)
    assert cats["region"] == ["ANCASH", "LIMA"]
    assert cats["nivel_eess"] == ["I", "II"]
