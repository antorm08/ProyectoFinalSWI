"""Carga un pipeline local aprobado; la API no procesa ENAHO ni ajusta modelos."""

from functools import lru_cache
import hashlib
import hmac
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import re
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from app.core.config import DATA_DIR
from app.services.smartretail.sales_support import CATEGORICAL, FEATURES, LIMITS, NUMERIC, reasons
from app.smartretail.sales_contract import ModelMetrics, Option, SalesCatalog, SalesInfo, SalesInput, SalesMeta, SalesResult

SALES_DIR = Path(os.getenv("SMARTRETAIL_SALES_DIR", DATA_DIR / "smartretail" / "ventas-enaho-v1"))
REGIONS = dict(zip((f"{i:02}" for i in range(1, 26)), (
    "Amazonas", "Áncash", "Apurímac", "Arequipa", "Ayacucho", "Cajamarca", "Callao", "Cusco", "Huancavelica",
    "Huánuco", "Ica", "Junín", "La Libertad", "Lambayeque", "Lima", "Loreto", "Madre de Dios", "Moquegua",
    "Pasco", "Piura", "Puno", "San Martín", "Tacna", "Tumbes", "Ucayali",
)))


def labels(*names):
    return {str(i): name for i, name in enumerate(names, 1)}


CODES = {
    "departamento": REGIONS,
    "registro": labels("Persona natural con RUC", "Persona jurídica", "Sin registro (sin RUC)"),
    "contabilidad": labels("Contabilidad completa", "Libros de ingresos y gastos SUNAT", "Apuntes personales", "No lleva cuentas"),
    "lugar": labels("Ambulante", "Domicilio de clientes", "Vehículo", "Puesto improvisado en vía pública",
                    "Puesto improvisado en mercado", "Puesto fijo en vía pública", "Local fijo en mercado",
                    "Tienda, taller u otro local", "Ambiente exclusivo en vivienda", "Habitaciones de su vivienda", "Otro"),
}
ALLOWED_MODELS = {"ridge_log", "hgb_log", "cuantil_log"}


class SalesError(Exception):
    def __init__(self, code: Literal["artefacto_ausente", "artefacto_incompatible", "modelo_no_aprobado"], message: str):
        self.code = code
        super().__init__(message)


class Report(BaseModel):
    modelo_elegido_2024: str | None
    candidato_diagnostico: str
    referencia_2024: str
    publicable: bool
    desarrollo_2024: dict[str, ModelMetrics]
    retrospectiva_2025: dict[str, ModelMetrics]
    soporte_2024: dict[str, int]
    soporte_2025: dict[str, int]


class Support(BaseModel):
    categorias: dict[str, list[str]]
    rangos: dict[str, tuple[int, int]]
    cruces: dict[str, str]
    min_categoria: int = Field(ge=20)
    min_cruce: int = Field(ge=30)


class Snapshot(BaseModel):
    version: Literal[1]
    snapshot_id: Literal["ventas-enaho-v1"]
    fuentes_sha256: dict[str, str]
    protocolo_sha256: str
    versiones: dict[str, str]
    reporte: Report
    etiquetas: dict[str, str]
    ciiu: dict[str, str]
    soporte: Support
    variables: list[str]


def read(name, maximum, digest=None):
    path = SALES_DIR / name
    if path.is_symlink() or path.resolve().parent != SALES_DIR.resolve():
        raise ValueError("Ruta de artefacto no válida.")
    with path.open("rb") as source:
        raw = source.read(maximum + 1)
    if len(raw) > maximum or (digest is not None and not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), digest)):
        raise ValueError("Huella o tamaño no válidos.")
    return raw


@lru_cache(maxsize=2)
def deserialize(raw: bytes):
    # Solo para bytes verificados de un directorio controlado por el operador.
    pipeline = joblib.load(BytesIO(raw))
    if not isinstance(pipeline, Pipeline) or list(pipeline.feature_names_in_) != FEATURES:
        raise ValueError("Pipeline incompatible.")
    return pipeline


def load():
    try:
        manifest = json.loads(read("manifest.json", 4096))
        digest = manifest["modelo_sha256"]
        report_digest = manifest["reporte_sha256"]
        if manifest["version"] != 1 or not re.fullmatch(r"[a-f0-9]{64}", report_digest):
            raise ValueError("Manifiesto incompatible.")
        meta = Snapshot.model_validate_json(read("evaluacion.json", 1_000_000, report_digest))
        if (meta.variables != FEATURES or set(meta.soporte.categorias) != set(CATEGORICAL)
                or set(meta.soporte.rangos) != set(NUMERIC)
                or any(a > b for a, b in meta.soporte.rangos.values())
                or any(k not in meta.ciiu for k in meta.soporte.categorias["ciiu4"])
                or any(k not in CODES[c] for c in CODES for k in meta.soporte.categorias[c])
                or not re.fullmatch(r"[a-f0-9]{64}", meta.protocolo_sha256)
                or len(meta.fuentes_sha256) != 6
                or any(not re.fullmatch(r"[a-f0-9]{64}", d) for d in meta.fuentes_sha256.values())):
            raise ValueError("Contrato de variables o soporte incompatible.")
        if not meta.reporte.publicable:
            if digest is not None:
                raise ValueError("Artefacto de un modelo no aprobado.")
            return meta, None
        if (meta.reporte.modelo_elegido_2024 not in ALLOWED_MODELS or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or any(meta.versiones[p] != version(p) for p in ("scikit-learn", "numpy", "pandas", "scipy", "joblib"))):
            raise ValueError("Modelo o dependencias incompatibles.")
        return meta, deserialize(read("modelo.joblib", 10_000_000, digest))
    except FileNotFoundError as exc:
        raise SalesError("artefacto_ausente", "No está instalado el artefacto de estimación ENAHO.") from exc
    except (ValueError, KeyError, TypeError, OSError, ImportError, AttributeError, EOFError, UnpicklingError) as exc:
        raise SalesError("artefacto_incompatible", "El artefacto de estimación no pudo verificarse.") from exc


def catalog():
    try:
        meta, pipeline = load()
    except SalesError as error:
        return SalesCatalog(estado=error.code)
    if pipeline is None:
        return SalesCatalog(estado="modelo_no_aprobado")
    options = {**CODES, "ciiu4": meta.ciiu}
    return SalesCatalog(estado="disponible", rangos=meta.soporte.rangos,
                        campos={c: [Option(valor=k, etiqueta=options[c][k]) for k in meta.soporte.categorias[c]]
                                for c in CATEGORICAL})


def info():
    try:
        meta, pipeline = load()
    except SalesError as error:
        return SalesInfo(estado=error.code, advertencias=LIMITS)
    return SalesInfo(estado="disponible" if pipeline else "modelo_no_aprobado", snapshot_id=meta.snapshot_id,
                     modelo=meta.reporte.modelo_elegido_2024 if pipeline else None,
                     candidato_diagnostico=meta.reporte.candidato_diagnostico,
                     referencia=meta.reporte.referencia_2024, etiquetas=meta.etiquetas,
                     desarrollo_2024=meta.reporte.desarrollo_2024, retrospectiva_2025=meta.reporte.retrospectiva_2025,
                     soporte_2024=meta.reporte.soporte_2024, soporte_2025=meta.reporte.soporte_2025, advertencias=LIMITS)


def estimate(profile: SalesInput):
    meta, pipeline = load()
    if profile.ciiu4 not in meta.ciiu:
        raise ValueError("La clase CIIU no pertenece al catálogo minorista ENAHO.")
    if pipeline is None:
        raise SalesError("modelo_no_aprobado", "Ningún modelo superó el protocolo de publicación. No se devuelve una cifra.")
    fields = profile.model_dump()
    blockers = reasons(fields, meta.soporte.model_dump())
    support = {"motivos": blockers, "umbral_cruce": meta.soporte.min_cruce,
               "tramo_antecedentes": None if blockers else meta.soporte.cruces[f"{profile.ciiu4[:3]}:{profile.lugar}"]}
    shared = {"metodo": meta.reporte.modelo_elegido_2024, "evidencia_soporte": support, "meta": SalesMeta(advertencias=LIMITS)}
    if blockers:
        return SalesResult(estado="sin_soporte", referencia_pen=None, **shared)
    raw = float(pipeline.predict(pd.DataFrame([fields], columns=FEATURES))[0])
    with np.errstate(over="ignore"):
        reference = float(np.exp(raw) - 1)
    if not np.isfinite(reference):
        raise SalesError("artefacto_incompatible", "El pipeline no produjo una cifra finita.")
    return SalesResult(estado="estimado", referencia_pen=max(0., reference), **shared)
