"""Pruebas extremo a extremo: pipeline completo, inferencia recursiva y API FastAPI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from sis_mlops.api.main import create_app
from sis_mlops.pipelines.inference_pipeline import run_inference_pipeline
from sis_mlops.pipelines.steps import MonitorStep, PipelineContext
from sis_mlops.pipelines.training_pipeline import run_training_pipeline
from sis_mlops.settings import AppConfig, EnvSettings


def test_end_to_end_training_inference_monitoring_and_api(
    synthetic_silver_dir: Path,
    pipeline_context: PipelineContext,
) -> None:
    # 1. Pipeline completo de entrenamiento con EDA
    ctx = run_training_pipeline(
        pipeline_context,
        run_eda=True,
        run_optimize=False,
        source_override="local",
        local_dir_override=synthetic_silver_dir,
    )
    assert ctx.store["registration_result"].promoted is True

    # 2. Inferencia recursiva a 3 meses
    ctx = run_inference_pipeline(ctx, horizon=3)
    preds_df = ctx.store["predictions_df"]
    assert len(preds_df) == 12 * 3  # 12 series x 3 meses
    assert (preds_df["predicted_atenciones"] >= 0).all()
    assert set(preds_df["horizon_step"].unique()) == {1, 2, 3}

    # 3. Monitoreo
    ctx = MonitorStep().run(ctx)
    assert "monitoring_report" in ctx.store

    # 4. API FastAPI (/health, /model/info, /predict, /model/reload)
    app = create_app(config=ctx.config, settings=ctx.settings)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["model_loaded"] is True

    r_info = client.get("/model/info")
    assert r_info.status_code == 200
    assert r_info.json()["feature_count"] == 22

    r_pred = client.post("/predict", json={"horizon": 3, "region": "Áncash", "nivel_eess": "I"})
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["count"] == 3
    assert all(item["region"] == "ANCASH" and item["nivel_eess"] == "I" for item in body["predictions"])

    r_reload = client.post("/model/reload")
    assert r_reload.status_code == 200
    assert r_reload.json()["status"] == "reloaded"

    r_dash = client.get("/dashboard")
    assert r_dash.status_code == 200
    assert "SIS MLOps" in r_dash.text

    r_series = client.get("/series")
    assert r_series.status_code == 200
    assert "ANCASH" in r_series.json()["regions"]

    r_hist = client.get("/history", params={"region": "Áncash", "nivel_eess": "I", "months": 6})
    assert r_hist.status_code == 200
    assert len(r_hist.json()["points"]) == 6

    r_img = client.get("/reports/eda/national_trend.png")
    assert r_img.status_code == 200


def test_api_key_authentication_when_configured(
    synthetic_silver_dir: Path,
    pipeline_context: PipelineContext,
) -> None:
    ctx = run_training_pipeline(
        pipeline_context,
        run_eda=False,
        run_optimize=False,
        source_override="local",
        local_dir_override=synthetic_silver_dir,
    )
    secured_settings = EnvSettings(
        data_source="local",
        local_data_dir=str(synthetic_silver_dir),
        api_key="super-secret-key",
        log_level="WARNING",
    )
    app = create_app(config=ctx.config, settings=secured_settings)
    client = TestClient(app)

    # /health siempre publico
    assert client.get("/health").status_code == 200
    # /model/info sin API key -> 401
    assert client.get("/model/info").status_code == 401
    # /model/info con API key valida -> 200
    assert client.get("/model/info", headers={"X-API-Key": "super-secret-key"}).status_code == 200


def test_api_handles_missing_model_gracefully(isolated_config: AppConfig, env_settings: EnvSettings) -> None:
    app = create_app(config=isolated_config, settings=env_settings)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "degraded"
    assert r_health.json()["model_loaded"] is False
    assert client.get("/model/info").status_code == 503
