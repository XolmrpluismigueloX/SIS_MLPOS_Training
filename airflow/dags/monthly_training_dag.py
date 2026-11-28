"""DAG de Apache Airflow: entrenamiento mensual del modelo SIS MLOps."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

WORKDIR = os.environ.get("SIS_MLOPS_WORKDIR", "/opt/sis-mlops")

default_args = {
    "owner": "sis-mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="sis_monthly_training",
    description="Entrenamiento mensual completo (ingest -> validate -> preprocess -> eda -> features -> train -> evaluate -> register).",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="0 3 5 * *",  # Dia 5 de cada mes a las 03:00
    catchup=False,
    tags=["sis-mlops", "training"],
) as dag:
    run_pipeline = BashOperator(
        task_id="run_training_pipeline",
        bash_command=f"cd {WORKDIR} && python main.py pipeline --eda",
    )

    reload_api = BashOperator(
        task_id="reload_api_model",
        bash_command=(
            "curl -fsS -X POST http://host.docker.internal:${API_PORT:-8010}/model/reload "
            "-H \"X-API-Key: ${API_KEY:-}\" || true"
        ),
    )

    run_pipeline >> reload_api
