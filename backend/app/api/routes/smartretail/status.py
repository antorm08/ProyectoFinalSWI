"""Disponibilidad de la aplicación principal, independiente de /api/health."""

from collections.abc import Callable
import logging
from typing import Literal, TypeVar

from fastapi import APIRouter
from pydantic import BaseModel

from app.services.smartretail import documents, fresh, market, profiles, sales
from app.smartretail.market_contract import IndicatorStatus

router = APIRouter(prefix="/smartretail/v1")
logger = logging.getLogger(__name__)
State = Literal["disponible", "parcial", "ausente", "invalido", "no_disponible"]


class Capability(BaseModel):
    estado: State


class ModuleStatus(Capability):
    texto_libre: Capability | None = None
    corpus_oficial: Capability | None = None


class Status(BaseModel):
    modulos: dict[Literal["M1", "M2", "M3", "M4", "M5"], ModuleStatus]
    indicadores: list[IndicatorStatus]
    categorias_visuales: int | None
    documentos_oficiales: int | None
    edicion_corpus: str | None


T = TypeVar("T")


def isolate(check: Callable[[], T]) -> T | None:
    try:
        return check()
    except Exception:
        logger.exception("No se pudo comprobar una capacidad de SmartRetail")
        return None


ARTIFACT_STATES: dict[str, State] = {
    "disponible": "disponible",
    "artefacto_ausente": "ausente",
    "corpus_ausente": "ausente",
    "snapshot_no_disponible": "ausente",
    "artefacto_incompatible": "invalido",
    "corpus_invalido": "invalido",
    "snapshot_invalido": "invalido",
}


def artifact_state(code: str | None) -> State:
    return ARTIFACT_STATES.get(code, "no_disponible") if code else "no_disponible"


def check_text():
    result = documents.summarize(
        "Este texto comprueba el resumen extractivo. Una segunda oración permite comprobar el ranking.",
        None, None, 1,
    )
    return result.oraciones_resumen == 1


@router.get("/estado", response_model=Status, tags=["SmartRetail · Estado"])
def status():
    sale = isolate(sales.catalog)
    image = isolate(fresh.catalog)
    groups = isolate(profiles.catalog)
    indicators = [isolate(lambda: market.indicator_status(key)) for key in market.SPECS]
    indicators = [item for item in indicators if item is not None]
    available = sum(i.disponible for i in indicators)
    if available:
        market_state = "disponible" if available == len(market.SPECS) else "parcial"
    elif any(i.motivo == "snapshot_invalido" for i in indicators):
        market_state = "invalido"
    else:
        market_state = "ausente" if len(indicators) == len(market.SPECS) else "no_disponible"
    corpus = isolate(documents.catalog)
    corpus_state = artifact_state("disponible" if corpus and corpus.disponible else corpus.motivo if corpus else None)
    text = isolate(check_text)
    if not text:
        document_state = "no_disponible"
        if corpus_state == "disponible":
            corpus_state = "no_disponible"
    else:
        document_state = "disponible" if corpus_state == "disponible" else "parcial"

    return Status(
        modulos={
            "M1": ModuleStatus(estado=artifact_state(sale.estado if sale else None)),
            "M2": ModuleStatus(estado=market_state),
            "M3": ModuleStatus(estado=artifact_state(image.estado if image else None)),
            "M4": ModuleStatus(estado=artifact_state(groups.estado if groups else None)),
            "M5": ModuleStatus(
                estado=document_state,
                texto_libre=Capability(estado="disponible" if text else "no_disponible"),
                corpus_oficial=Capability(estado=corpus_state),
            ),
        },
        indicadores=indicators,
        categorias_visuales=len(image.categorias) if image and image.estado == "disponible" else None,
        documentos_oficiales=len(corpus.documentos) if corpus_state == "disponible" else None,
        edicion_corpus=corpus.snapshot_id if corpus_state == "disponible" else None,
    )
