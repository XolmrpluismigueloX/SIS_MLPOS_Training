"""Registro de modelos champion/challenger (local) y Adapter para MLflow Model Registry."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sis_mlops.exceptions import ModelNotFoundError, ModelPersistenceError
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import (
    extract_bundle_metadata,
    load_model_bundle,
    save_model_bundle,
)
from sis_mlops.settings import AppConfig, EnvSettings
from sis_mlops.training.trainer import ModelBundle

logger = get_logger(__name__)


@dataclass
class RegistrationResult:
    version_id: str
    promoted: bool
    reason: str
    metric_name: str
    challenger_metric: float
    previous_champion_metric: float | None
    champion_path: str
    mlflow_run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LocalModelRegistry:
    """Registro local con politica champion/challenger basada en mejora de metrica (menor es mejor)."""

    def __init__(self, registry_dir: Path) -> None:
        self.registry_dir = registry_dir
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.registry_dir / "registry.json"

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"champion": None, "versions": []}
        return json.loads(self.index_path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    def _save_index(self, data: dict[str, Any]) -> None:
        self.index_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def register_and_evaluate(
        self,
        bundle: ModelBundle,
        metric_name: str = "wape",
        min_improvement_ratio: float = 0.0,
    ) -> RegistrationResult:
        """Versiona el challenger y lo promueve a champion solo si mejora la metrica."""
        index = self._load_index()
        version_dir = self.registry_dir / bundle.version_id
        artifacts = save_model_bundle(bundle, version_dir, stem="model")

        if metric_name not in bundle.metrics:
            raise ModelPersistenceError(
                f"Metrica '{metric_name}' no encontrada en bundle.metrics ({list(bundle.metrics)})."
            )
        challenger_val = float(bundle.metrics[metric_name])
        current_champ = index.get("champion")
        prev_val: float | None = (
            float(current_champ["metrics"][metric_name])
            if current_champ and metric_name in current_champ.get("metrics", {})
            else None
        )

        promoted = False
        if prev_val is None:
            promoted = True
            reason = "Primer modelo registrado: promovido a champion."
        else:
            required_threshold = prev_val * (1.0 - min_improvement_ratio)
            if challenger_val < required_threshold:
                promoted = True
                reason = (
                    f"Mejora en {metric_name}: {challenger_val:.6f} < {required_threshold:.6f} "
                    f"(champion previo={prev_val:.6f})."
                )
            else:
                reason = (
                    f"No supera al champion en {metric_name}: {challenger_val:.6f} >= "
                    f"{required_threshold:.6f} (champion actual={prev_val:.6f})."
                )

        entry = {
            **extract_bundle_metadata(bundle),
            "joblib_path": str(artifacts.joblib_path),
            "ubjson_path": str(artifacts.ubjson_path) if artifacts.ubjson_path else None,
            "promoted": promoted,
            "registered_at": datetime.now(UTC).isoformat(),
        }
        index["versions"].append(entry)

        champion_dir = self.registry_dir / "champion"
        champion_joblib = champion_dir / "model.joblib"
        if promoted:
            champion_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(artifacts.joblib_path, champion_joblib)
            if artifacts.ubjson_path and artifacts.ubjson_path.exists():
                shutil.copy2(artifacts.ubjson_path, champion_dir / "model.ubj")
            shutil.copy2(artifacts.metadata_path, champion_dir / "model_metadata.json")
            index["champion"] = {
                **entry,
                "champion_joblib_path": str(champion_joblib),
            }

        self._save_index(index)
        logger.info(
            "Registro local [%s]: promoted=%s | %s",
            bundle.version_id,
            promoted,
            reason,
        )
        return RegistrationResult(
            version_id=bundle.version_id,
            promoted=promoted,
            reason=reason,
            metric_name=metric_name,
            challenger_metric=challenger_val,
            previous_champion_metric=prev_val,
            champion_path=str(champion_joblib),
        )

    def get_champion_metadata(self) -> dict[str, Any]:
        index = self._load_index()
        champ = index.get("champion")
        if not champ:
            raise ModelNotFoundError(f"No existe ningun modelo champion registrado en {self.registry_dir}.")
        return champ  # type: ignore[no-any-return]

    def load_champion(self) -> ModelBundle:
        champ = self.get_champion_metadata()
        path = Path(champ.get("champion_joblib_path", self.registry_dir / "champion" / "model.joblib"))
        return load_model_bundle(path)


class MLflowModelRegistry:
    """Adapter opcional para registrar experimentos y modelos en MLflow Tracking / Registry."""

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        model_name: str,
        champion_alias: str = "champion",
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.model_name = model_name
        self.champion_alias = champion_alias

    def log_and_register(
        self,
        bundle: ModelBundle,
        joblib_path: Path,
        ubjson_path: Path | None,
        promote_champion: bool,
    ) -> str | None:
        try:
            import mlflow
            from mlflow.tracking import MlflowClient

            from sis_mlops.persistence.mlflow_pyfunc import SisForecasterPyfunc
        except ImportError:
            logger.warning("MLflow esta habilitado pero el paquete 'mlflow' no esta instalado; omitido.")
            return None

        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

        with mlflow.start_run(run_name=f"{bundle.algorithm}-{bundle.version_id}") as run:
            mlflow.log_params(
                {k: str(v) for k, v in bundle.hyperparameters.items()}
                | {"algorithm": bundle.algorithm, "version_id": bundle.version_id}
            )
            mlflow.log_metrics(bundle.metrics)
            mlflow.log_artifact(str(joblib_path), artifact_path="bundle")
            if ubjson_path and ubjson_path.exists():
                mlflow.log_artifact(str(ubjson_path), artifact_path="native")

            model_info = mlflow.pyfunc.log_model(
                artifact_path="pyfunc_model",
                python_model=SisForecasterPyfunc(),
                artifacts={"model_bundle": str(joblib_path)},
                registered_model_name=self.model_name,
            )

            if promote_champion and getattr(model_info, "registered_model_version", None):
                client = MlflowClient(tracking_uri=self.tracking_uri)
                client.set_registered_model_alias(
                    name=self.model_name,
                    alias=self.champion_alias,
                    version=str(model_info.registered_model_version),
                )

            logger.info("Run registrado en MLflow: run_id=%s", run.info.run_id)
            return str(run.info.run_id)


def register_candidate_model(
    bundle: ModelBundle,
    config: AppConfig,
    settings: EnvSettings,
) -> RegistrationResult:
    """Ejecuta el registro champion/challenger local y sincroniza con MLflow si esta habilitado."""
    local_registry = LocalModelRegistry(config.paths.registry_dir)
    result = local_registry.register_and_evaluate(
        bundle=bundle,
        metric_name=config.model.primary_metric,
        min_improvement_ratio=config.registry.min_improvement_ratio,
    )

    mlflow_enabled = settings.mlflow_enabled if settings.mlflow_enabled is not None else config.registry.enable_mlflow
    if mlflow_enabled:
        version_dir = config.paths.registry_dir / bundle.version_id
        mlflow_adapter = MLflowModelRegistry(
            tracking_uri=settings.mlflow_tracking_uri,
            experiment_name=config.registry.mlflow_experiment_name,
            model_name=config.registry.mlflow_model_name,
            champion_alias=config.registry.champion_alias,
        )
        try:
            result.mlflow_run_id = mlflow_adapter.log_and_register(
                bundle=bundle,
                joblib_path=version_dir / "model.joblib",
                ubjson_path=version_dir / "model.ubj" if (version_dir / "model.ubj").exists() else None,
                promote_champion=result.promoted,
            )
        except Exception as exc:
            logger.warning("No se pudo sincronizar con MLflow (%s): %s", settings.mlflow_tracking_uri, exc)

    return result
