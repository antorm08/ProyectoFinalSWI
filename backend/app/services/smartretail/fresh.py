"""Verificación y carga local de TorchScript; no importa torchvision ni entrena."""

from functools import lru_cache
import hashlib
import hmac
from io import BytesIO
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.core.config import DATA_DIR
from app.services.smartretail.fresh_input import MEAN, SIZE, STD, TAXONOMY, decode, tensor_array
from app.smartretail.fresh_contract import Catalog, Category, Digest, FreshResult, Metrics, ModelInfo, ResultMeta, Review

DIRECTORY = Path(os.getenv("SMARTRETAIL_FRESH_DIR", DATA_DIR / "smartretail" / "frescos-v1"))
METHODS = {"mayoria", "color_logistica", "mobilenet_congelada", "mobilenet_parcial"}


class FreshError(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class Manifest(BaseModel):
    version: Literal[1]
    reporte_sha256: Digest
    modelo_sha256: Digest


class Input(BaseModel):
    size: Literal[160]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    resize: Literal["pad_bilinear_rgb128_exif"]


class Snapshot(BaseModel):
    version: Literal[1]
    taxonomia_version: Literal["frescos-v1"]
    modelo: Literal["mobilenet_congelada", "mobilenet_parcial"]
    modelo_sha256: Digest
    entrada: Input
    categorias: list[Category]
    validacion: dict[str, Metrics]
    prueba_revisitada: dict[str, Metrics]
    dataset: dict
    rendimiento: dict
    revision: Review
    versiones: dict[str, str]
    advertencias: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def check_edition(self):
        if [(c.coarse_id, c.original, c.clase_id, c.etiqueta_es) for c in self.categorias] != list(TAXONOMY):
            raise ValueError("Taxonomía no coincide.")
        if self.entrada.mean != MEAN or self.entrada.std != STD:
            raise ValueError("Normalización incompatible.")
        for metrics in (self.validacion, self.prueba_revisitada):
            if set(metrics) != METHODS:
                raise ValueError("Evaluación incompleta.")
            for m in metrics.values():
                if ([c.clase_id for c in m.por_clase] != [t[2] for t in TAXONOMY]
                        or len(m.confusion) != len(TAXONOMY)
                        or any(len(row) != len(TAXONOMY) or sum(row) != m.por_clase[i].soporte
                               for i, row in enumerate(m.confusion))):
                    raise ValueError("Matriz de confusión incompatible.")
        if any(r.umbral != self.revision.umbral for r in (self.revision.validacion, self.revision.prueba_revisitada)):
            raise ValueError("Regla de revisión inconsistente.")
        return self


def read(name, limit, digest=None):
    path = DIRECTORY / name
    if path.is_symlink() or path.resolve().parent != DIRECTORY.resolve():
        raise ValueError("Ruta de artefacto inválida.")
    with path.open("rb") as source:
        raw = source.read(limit + 1)
    if len(raw) > limit or (digest and not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), digest)):
        raise ValueError("Huella o tamaño de artefacto inválido.")
    return raw


@lru_cache(maxsize=1)
def deserialize(raw):
    import torch

    model = torch.jit.load(BytesIO(raw), map_location="cpu").eval()
    with torch.inference_mode():
        score = model(torch.zeros((1, 3, SIZE, SIZE)))
        if score.shape != (1, len(TAXONOMY)) or not torch.isfinite(score).all():
            raise ValueError("Salida incompatible con la taxonomía.")
    return model


def load():
    try:
        manifest = Manifest.model_validate_json(read("manifest.json", 4096))
        snapshot = Snapshot.model_validate_json(read("evaluacion.json", 250_000, manifest.reporte_sha256))
        if snapshot.modelo_sha256 != manifest.modelo_sha256:
            raise ValueError("Huellas incompatibles.")
        return snapshot, deserialize(read("modelo.pt", 25_000_000, manifest.modelo_sha256))
    except FileNotFoundError as exc:
        raise FreshError("artefacto_ausente", "El modelo de frescos no está instalado.") from exc
    except (ValueError, ImportError, RuntimeError, OSError, AttributeError, TypeError) as exc:
        raise FreshError("artefacto_incompatible", "El artefacto no supera la verificación de frescos en CPU.") from exc


def catalog(details=False):
    kind = ModelInfo if details else Catalog
    try:
        report, _ = load()
    except FreshError as exc:
        return kind(estado=exc.code, advertencias=[str(exc)])
    shared = dict(estado="disponible", categorias=report.categorias, taxonomia_version=report.taxonomia_version,
                  advertencias=report.advertencias)
    extra = report.model_dump(include={"modelo", "modelo_sha256", "dataset", "rendimiento",
                                      "validacion", "prueba_revisitada", "revision", "versiones"}) if details else {}
    return kind(**shared, **extra)


def review_state(max_score, threshold):
    if threshold is None:
        return "revisar", "revision_siempre"
    return ("revisar", "puntuacion_insuficiente") if max_score < threshold else ("sugerencia", None)


def classify(image):
    rgb, _ = decode(image)
    report, model = load()
    import torch

    try:
        with torch.inference_mode():
            logits = model(torch.from_numpy(tensor_array(rgb))[None])
            if logits.shape != (1, len(TAXONOMY)) or not torch.isfinite(logits).all():
                raise ValueError("Salida incompatible.")
            scores = logits.softmax(1)[0]
            best = torch.argsort(scores, descending=True, stable=True)[:3].tolist()
    except (ValueError, RuntimeError) as exc:
        raise FreshError("artefacto_incompatible", "El modelo no produjo puntuaciones válidas.") from exc
    top = [{"clase_id": report.categorias[i].clase_id, "etiqueta_es": report.categorias[i].etiqueta_es,
            "puntuacion": float(scores[i])} for i in best]
    state, reason = review_state(top[0]["puntuacion"], report.revision.umbral)
    return FreshResult(estado=state, categoria=top[0]["clase_id"] if state == "sugerencia" else None,
                       top_k=top, taxonomia_version=report.taxonomia_version, revision_motivo=reason,
                       meta=ResultMeta(modelo=report.modelo, modelo_sha256=report.modelo_sha256, advertencias=report.advertencias))
