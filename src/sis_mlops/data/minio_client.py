"""Adapter de MinIO y patron Repository/Factory para fuentes de archivos Parquet."""

from __future__ import annotations

import io
import unicodedata
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd
import pyarrow.parquet as pq

from sis_mlops.exceptions import DataIngestionError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings

logger = get_logger(__name__)


@runtime_checkable
class ParquetRepository(Protocol):
    """Contrato comun para listar y leer archivos Parquet proyectando columnas."""

    def list_parquet_files(self) -> list[str]:
        """Lista las rutas/claves de archivos .parquet validos."""
        ...

    def read_parquet(self, identifier: str, columns: list[str] | None = None) -> pd.DataFrame:
        """Lee un archivo Parquet proyectando solo las columnas solicitadas."""
        ...


class MinioStorage:
    """Adapter sobre el SDK oficial de MinIO."""

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        secure: bool = False,
    ) -> None:
        try:
            from minio import Minio
        except ImportError as exc:
            raise DataIngestionError("El paquete 'minio' no esta instalado.") from exc

        self._client = Minio(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )
        self.endpoint = endpoint

    def list_objects(self, bucket: str, prefix: str) -> list[str]:
        """Lista los nombres de objetos recursivamente bajo un prefijo."""
        try:
            objects = self._client.list_objects(bucket, prefix=prefix, recursive=True)
            return [obj.object_name for obj in objects if obj.object_name]
        except Exception as exc:
            raise DataIngestionError(f"Error listando objetos en MinIO ({bucket}/{prefix}): {exc}") from exc

    def get_object_bytes(self, bucket: str, object_name: str) -> bytes:
        """Descarga un objeto completo en memoria como bytes."""
        response = None
        try:
            response = self._client.get_object(bucket, object_name)
            return response.read()
        except Exception as exc:
            raise DataIngestionError(f"Error descargando objeto {bucket}/{object_name}: {exc}") from exc
        finally:
            if response is not None:
                response.close()
                response.release_conn()


class MinioParquetRepository:
    """Repositorio de archivos Parquet almacenados en la capa Silver de MinIO."""

    def __init__(
        self,
        storage: MinioStorage,
        bucket: str,
        prefix: str,
        ignore_filenames: list[str] | None = None,
    ) -> None:
        self._storage = storage
        self.bucket = bucket
        self.prefix = prefix
        self.ignore_filenames = set(ignore_filenames or ["_SUCCESS", "_SUCCESS.json"])

    def list_parquet_files(self) -> list[str]:
        all_objects = self._storage.list_objects(self.bucket, self.prefix)
        valid = [obj for obj in all_objects if obj.endswith(".parquet") and Path(obj).name not in self.ignore_filenames]
        valid.sort()
        logger.info("Encontrados %d archivos Parquet en MinIO %s/%s", len(valid), self.bucket, self.prefix)
        return valid

    def read_parquet(self, identifier: str, columns: list[str] | None = None) -> pd.DataFrame:
        raw_bytes = self._storage.get_object_bytes(self.bucket, identifier)
        buffer = io.BytesIO(raw_bytes)
        parquet_file = pq.ParquetFile(buffer)
        selected_cols, rename_map = _resolve_columns(parquet_file.schema_arrow.names, columns)
        table = parquet_file.read(columns=selected_cols)
        df = table.to_pandas()
        return df.rename(columns=rename_map) if rename_map else df


class LocalParquetRepository:
    """Repositorio de archivos Parquet en el sistema de archivos local (desarrollo/pruebas)."""

    def __init__(
        self,
        root_dir: Path,
        ignore_filenames: list[str] | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.ignore_filenames = set(ignore_filenames or ["_SUCCESS", "_SUCCESS.json"])

    def list_parquet_files(self) -> list[str]:
        if not self.root_dir.exists():
            raise DataIngestionError(f"Directorio local de datos no existe: {self.root_dir}")
        files = sorted(
            str(p) for p in self.root_dir.rglob("*.parquet") if p.is_file() and p.name not in self.ignore_filenames
        )
        logger.info("Encontrados %d archivos Parquet locales en %s", len(files), self.root_dir)
        return files

    def read_parquet(self, identifier: str, columns: list[str] | None = None) -> pd.DataFrame:
        path = Path(identifier)
        parquet_file = pq.ParquetFile(path)
        selected_cols, rename_map = _resolve_columns(parquet_file.schema_arrow.names, columns)
        table = parquet_file.read(columns=selected_cols)
        df = table.to_pandas()
        return df.rename(columns=rename_map) if rename_map else df


def _normalize_column_name(name: str) -> str:
    """Normaliza nombres de columnas (mayusculas/tildes/enie: AÑO -> ano, REGION -> region)."""
    nfkd = unicodedata.normalize("NFKD", name.strip())
    ascii_name = "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()
    if ascii_name == "anio":
        return "ano"
    return ascii_name


def _resolve_columns(
    available: list[str], requested: list[str] | None
) -> tuple[list[str] | None, dict[str, str]]:
    """Mapea columnas canonicas solicitadas a nombres reales del Parquet (case/accent-insensitive)."""
    if requested is None:
        return None, {}
    norm_to_physical = {_normalize_column_name(col): col for col in available}
    selected: list[str] = []
    rename_map: dict[str, str] = {}
    for req in requested:
        phys = norm_to_physical.get(_normalize_column_name(req))
        if phys is not None:
            selected.append(phys)
            if phys != req:
                rename_map[phys] = req
    if not selected:
        raise DataIngestionError(
            f"Ninguna de las columnas solicitadas {requested} existe en el Parquet ({available})."
        )
    return selected, rename_map


def build_repository(
    config: AppConfig,
    settings: EnvSettings,
    source_override: str | None = None,
    local_dir_override: Path | None = None,
) -> ParquetRepository:
    """Factory que construye el repositorio de datos (MinIO o local)."""
    source = (source_override or settings.data_source or config.data.source).lower()

    if source == "minio":
        bucket = settings.minio_bucket or config.data.minio_bucket
        prefix = settings.minio_prefix or config.data.minio_prefix
        storage = MinioStorage(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
        return MinioParquetRepository(
            storage=storage,
            bucket=bucket,
            prefix=prefix,
            ignore_filenames=config.data.ignore_filenames,
        )

    if source == "local":
        if local_dir_override is not None:
            local_dir = local_dir_override
        elif settings.local_data_dir:
            p = Path(settings.local_data_dir)
            local_dir = p if p.is_absolute() else (config.paths.synthetic_dir.parent.parent / p)
        else:
            local_dir = config.paths.synthetic_dir
        return LocalParquetRepository(
            root_dir=local_dir,
            ignore_filenames=config.data.ignore_filenames,
        )

    raise DataIngestionError(f"Fuente de datos no soportada: '{source}'. Use 'minio' o 'local'.")
