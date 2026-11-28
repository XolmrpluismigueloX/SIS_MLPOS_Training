"""DAG de Apache Airflow: inferencia batch mensual con el modelo champion."""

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
    dag_id="sis_batch_inference",
    description="Pronostico recursivo batch para horizontes de 3 y 6 meses.",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="0 5 6 * *",  # Dia 6 de cada mes a las 05:00
    catchup=False,
    tags=["sis-mlops", "inference"],
) as dag:
    forecast_3m = BashOperator(
        task_id="forecast_3_months",
        bash_command=f"cd {WORKDIR} && python main.py predict --horizon 3",
    )

    forecast_6m = BashOperator(
        task_id="forecast_6_months",
        bash_command=f"cd {WORKDIR} && python main.py predict --horizon 6",
    )

    forecast_3m >> forecast_6m
