# sis-mlops

Pronóstico de las atenciones mensuales del **Seguro Integral de Salud (SIS, Perú)** con aprendizaje supervisado (**XGBoost Regressor**) y prácticas MLOps de extremo a extremo.

## Arquitectura (ADR-001)

Monolito modular en Python (`src/sis_mlops`) con separación clara por responsabilidades y patrones de diseño:

- **Pipeline**: `Pipeline` y `PipelineStep` encadenables o ejecutables de forma independiente.
- **Strategy + Factory**: `ModelStrategy` (`XGBoostStrategy`, `RandomForestStrategy`) seleccionable desde `config/config.yaml` (`model.algorithm`) sin modificar código.
- **Repository + Factory**: `MinioParquetRepository` y `LocalParquetRepository` tras el contrato `ParquetRepository`.
- **Adapter**: `MinioStorage` (SDK MinIO) y `MLflowModelRegistry` (MLflow Tracking & Model Registry).
- **Dependency Injection**: `PipelineContext` inyecta configuración tipada (Pydantic), hiperparámetros y secretos `.env`.

### Estructura del proyecto

```text
sis-mlops/
├── config/
│   ├── config.yaml              # Comportamiento del pipeline, features, split, modelo y monitoreo
│   └── hyperparameters.yaml     # Hiperparámetros base y espacio de búsqueda Optuna
├── src/sis_mlops/
│   ├── settings.py              # Configuración tipada (Pydantic) YAML + .env
│   ├── cli.py                   # CLI única (Typer)
│   ├── exceptions.py · logging_config.py
│   ├── data/                    # minio_client · ingestion · validation · preprocessing · eda · synthetic
│   ├── features/                # feature_engineering (22 predictores sin fuga)
│   ├── training/                # split · trainer · evaluator · optimization
│   ├── persistence/             # joblib_manager · model_registry · mlflow_pyfunc
│   ├── inference/               # predictor (pronóstico recursivo multi-mes)
│   ├── monitoring/              # data_drift (PSI + KS) · model_performance
│   ├── pipelines/               # steps · training_pipeline · inference_pipeline
│   └── api/                     # FastAPI (/health, /model/info, /predict, /model/reload)
├── tests/                       # Pruebas unitarias y extremo a extremo (pytest)
├── airflow/dags/                # Entrenamiento mensual, monitoreo semanal e inferencia batch
├── docker/                      # Dockerfiles de MLflow y Airflow
├── notebooks/                   # Experimentación reutilizando el paquete
├── main.py · pyproject.toml · Dockerfile · docker-compose.yml · dvc.yaml · .gitlab-ci.yml
└── docs/PROMPT_Y_ARQUITECTURA.md
```

## Metodología y variables predictoras (22)

- **Unidad de pronóstico**: una serie mensual por combinación `region × nivel_eess`.
- **Variables (estrictamente hasta `t - 1`, sin fuga)**:
  - Identidad (2): `region`, `nivel_eess` (categóricas nativas).
  - Rezagos (5): `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`.
  - Ventanas móviles (6): `rolling_mean_3/6/12`, `rolling_std_3/6/12`.
  - Suavizado y nivel (3): `ewm_mean` (α = 0.3), `expanding_mean`, `momentum`.
  - Calendario (6): `month`, `quarter`, `year`, `month_sin`, `month_cos`, `time_index`.
- **Partición temporal**: `train → validación (6 meses) → test (6 meses)` con *early stopping* y reentrenamiento final con todo el histórico.
- **Métrica principal**: **WAPE** = Σ|y − ŷ| / Σ|y|, comparada contra baselines *naive* (`t-1`) y *seasonal naive* (`t-12`).

## Inicio rápido local (sin MinIO)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

# 1. Generar datos sintéticos con el esquema Silver de 21 columnas string
python main.py seed

# 2. Ejecutar el pipeline completo (ingesta -> validación -> preprocesamiento -> EDA -> features -> train -> evaluate -> register)
python main.py pipeline --eda

# 3. Pronóstico recursivo a 3 meses y monitoreo
python main.py predict --horizon 3
python main.py monitor

# 4. Levantar la API FastAPI (puerto 8010)
python main.py serve
```

## Comandos disponibles

```bash
python main.py seed
python main.py ingest | validate | preprocess | eda | features
python main.py optimize --n-trials 30
python main.py train | evaluate | register
python main.py predict --horizon 3 [--region LIMA --nivel-eess I]
python main.py monitor [--retrain]
python main.py pipeline [--eda] [--optimize] [--n-trials 30]
python main.py serve
```

## Calidad y pruebas

```bash
ruff check src tests main.py
mypy --config-file pyproject.toml src
pytest -v
```

## Despliegue en servidor Contabo (Ubuntu 24.04 · `/u01/sis-mlops`)

MinIO corre como servicio `systemd` en el host (`:9000`) y Kong ocupa el puerto `8000`; la API escucha en `127.0.0.1:8010`.

```bash
cd /u01/sis-mlops
cp .env.example .env
# Editar .env con DATA_SOURCE=minio y credenciales de MinIO

# Construir imagen y ejecutar entrenamiento
docker compose build api
docker compose --profile jobs run --rm trainer pipeline --eda

# Levantar API y MLflow (escuchan solo en 127.0.0.1)
docker compose up -d api mlflow

# Opcional: levantar Apache Airflow
docker compose --profile airflow up -d airflow
```

Acceso remoto seguro por túnel SSH:

```bash
ssh -L 8010:127.0.0.1:8010 -L 5000:127.0.0.1:5000 -L 8080:127.0.0.1:8080 usuario@servidor-contabo
```
