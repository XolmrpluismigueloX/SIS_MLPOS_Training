"""DAG de Apache Airflow: monitoreo semanal de drift (PSI/KS) y degradacion."""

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
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="sis_weekly_monitoring",
    description="Monitoreo semanal de data drift (PSI + KS) y degradacion de WAPE con reentrenamiento automatico.",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="0 6 * * 1",  # Todos los lunes a las 06:00
    catchup=False,
    tags=["sis-mlops", "monitoring"],
) as dag:
    refresh_data = BashOperator(
        task_id="refresh_features",
        bash_command=(
            f"cd {WORKDIR} && python main.py ingest && python main.py validate "
            "&& python main.py preprocess && python main.py features"
        ),
    )

    monitor_and_retrain = BashOperator(
        task_id="monitor_and_retrain",
        bash_command=f"cd {WORKDIR} && python main.py monitor --retrain",
    )

    refresh_data >> monitor_and_retrain
