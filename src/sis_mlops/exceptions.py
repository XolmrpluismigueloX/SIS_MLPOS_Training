"""Excepciones de dominio para sis-mlops."""

from __future__ import annotations


class SisMlopsError(Exception):
    """Excepcion base del paquete sis_mlops."""


class ConfigurationError(SisMlopsError):
    """Error al cargar o validar la configuracion YAML o variables de entorno."""


class DataIngestionError(SisMlopsError):
    """Error durante la lectura o pre-agregacion de datos Silver."""


class DataValidationError(SisMlopsError):
    """Error cuando los datos incumplen las reglas criticas de calidad."""


class PreprocessingError(SisMlopsError):
    """Error durante la limpieza y construccion de series mensuales."""


class FeatureEngineeringError(SisMlopsError):
    """Error al generar variables predictoras."""


class TrainingError(SisMlopsError):
    """Error durante el entrenamiento, validacion u optimizacion del modelo."""


class ModelPersistenceError(SisMlopsError):
    """Error al guardar, cargar o registrar artefactos del modelo."""


class ModelNotFoundError(ModelPersistenceError):
    """Error cuando no existe un modelo champion o artefacto solicitado."""


class InferenceError(SisMlopsError):
    """Error durante la generacion de pronosticos recursivos."""


class MonitoringError(SisMlopsError):
    """Error durante el calculo de drift o degradacion del modelo."""
