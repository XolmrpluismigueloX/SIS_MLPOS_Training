"""Persistencia de modelos en Joblib (bundle completo) y UBJSON (booster nativo XGBoost)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from sis_mlops.exceptions import ModelNotFoundError, ModelPersistenceError
from sis_mlops.logging_config import get_logger
from sis_mlops.training.trainer import ModelBundle

logger = get_logger(__name__)


@dataclass
class SavedArtifacts:
    joblib_path: Path
    ubjson_path: Path | None
    metadata_path: Path


def save_model_bundle(
    bundle: ModelBundle,
    output_dir: Path,
    stem: str = "latest_model",
) -> SavedArtifacts:
    """Guarda el ModelBundle en Joblib, el booster nativo en UBJSON (si aplica) y metadata JSON."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib_path = output_dir / f"{stem}.joblib"
        joblib.dump(bundle, joblib_path, compress=3)

        ubjson_path: Path | None = None
        native_candidate = output_dir / f"{stem}.ubj"
        saved_native = bundle.strategy.save_native(native_candidate)
        if saved_native is not None:
            ubjson_path = saved_native

        metadata = extract_bundle_metadata(bundle)
        metadata["joblib_path"] = str(joblib_path)
        metadata["ubjson_path"] = str(ubjson_path) if ubjson_path else None
        metadata_path = output_dir / f"{stem}_metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        raise ModelPersistenceError(f"Error guardando artefactos del modelo en {output_dir}: {exc}") from exc

    logger.info(
        "Modelo persistido: joblib=%s | ubjson=%s",
        joblib_path,
        ubjson_path,
    )
    return SavedArtifacts(
        joblib_path=joblib_path,
        ubjson_path=ubjson_path,
        metadata_path=metadata_path,
    )


def load_model_bundle(joblib_path: Path) -> ModelBundle:
    """Carga un ModelBundle desde disco."""
    if not joblib_path.exists():
        raise ModelNotFoundError(f"Artefacto de modelo no encontrado: {joblib_path}")
    try:
        bundle = joblib.load(joblib_path)
    except Exception as exc:
        raise ModelPersistenceError(f"Error cargando modelo desde {joblib_path}: {exc}") from exc
    if not isinstance(bundle, ModelBundle):
        raise ModelPersistenceError(f"El archivo {joblib_path} no contiene un ModelBundle valido.")
    return bundle


def extract_bundle_metadata(bundle: ModelBundle) -> dict[str, Any]:
    """Extrae un diccionario serializable a JSON con los metadatos del ModelBundle."""
    return {
        "version_id": bundle.version_id,
        "algorithm": bundle.algorithm,
        "created_at": bundle.created_at,
        "feature_columns": bundle.feature_columns,
        "categorical_columns": bundle.categorical_columns,
        "min_period_origin": bundle.min_period_origin,
        "last_train_period": bundle.last_train_period,
        "best_iteration": bundle.best_iteration,
        "hyperparameters": bundle.hyperparameters,
        "metrics": bundle.metrics,
        "top_feature_importances": dict(list(bundle.feature_importances.items())[:10]),
    }
