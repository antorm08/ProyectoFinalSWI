"""Verifica y sirve el snapshot M4 sin depender de scikit-learn ni leer microdatos."""

import hashlib
import hmac
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

from app.core.config import DATA_DIR
from app.smartretail.profiles_contract import Catalog, Cohort, Digest, Evaluation, ModelDetail

DIRECTORY = Path(os.getenv("SMARTRETAIL_PROFILES_DIR", DATA_DIR / "smartretail" / "perfiles-enaho-v1"))


class ArtifactError(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class Manifest(BaseModel):
    version: Literal[1]
    perfiles_sha256: Digest
    modelo_sha256: Digest | None


class Snapshot(BaseModel):
    version: Literal[1]
    snapshot_id: Literal["perfiles-enaho-v1"]
    fuente: Literal["INEI · ENAHO"]
    fuentes_sha256: dict[str, Digest]
    fecha_cobertura: tuple[Literal[2024], Literal[2025]]
    protocolo_sha256: Digest
    versiones: dict[str, str]
    variables: list[str]
    advertencias: list[str]
    estado: Literal["disponible", "sin_configuracion_aprobada"]
    evaluacion: Evaluation
    cohortes: dict[int, Cohort]

    @model_validator(mode="after")
    def check_edition(self):
        variables = ["antiguedad_meses", "personas_ocupadas", "meses_operados_12m", "registro", "contabilidad", "lugar"]
        if self.variables != variables or len(self.fuentes_sha256) != 6 or not self.advertencias:
            raise ValueError("La edición no tiene las variables o la procedencia esperadas.")
        selected = self.evaluacion.seleccion
        if self.estado == "disponible":
            if (set(self.cohortes) != {2024, 2025} or selected is None or selected.rechazos
                    or not self.evaluacion.transferencia or any(
                        k != c.cohorte or c.k != selected.k or c.metodo != selected.algoritmo for k, c in self.cohortes.items()
                    )):
                raise ValueError("Cohortes incoherentes con el experimento.")
        elif self.cohortes:
            raise ValueError("No se pueden publicar cohortes de un modelo no aprobado.")
        return self


def verified(name, maximum, digest=None):
    path = DIRECTORY / name
    if path.is_symlink() or path.resolve().parent != DIRECTORY.resolve():
        raise ValueError("Ruta de snapshot incompatible.")
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum or (digest and not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), digest)):
        raise ValueError("El snapshot no supera el control de tamaño y huella.")
    return raw


def load():
    try:
        manifest = Manifest.model_validate_json(verified("manifest.json", 4096))
        data = Snapshot.model_validate_json(verified("perfiles.json", 600_000, manifest.perfiles_sha256))
        if (manifest.modelo_sha256 is not None) != (data.estado == "disponible"):
            raise ValueError("Estado incompatible con el manifiesto.")
        if manifest.modelo_sha256:
            verified("modelo.json", 250_000, manifest.modelo_sha256)
        return data
    except FileNotFoundError as exc:
        raise ArtifactError("artefacto_ausente", "No está instalado el snapshot M4 de perfiles ENAHO.") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise ArtifactError("artefacto_incompatible", "El snapshot M4 no supera la verificación de integridad.") from exc


def catalog(model=False):
    contract = ModelDetail if model else Catalog
    try:
        snapshot = load()
    except ArtifactError as error:
        return contract(estado=error.code, advertencias=[str(error)])
    details = {"variables": snapshot.variables, "evaluacion": snapshot.evaluacion} if model else {}
    return contract(estado=snapshot.estado, cohortes=sorted(snapshot.cohortes), snapshot_id=snapshot.snapshot_id,
                    advertencias=snapshot.advertencias, **details)
