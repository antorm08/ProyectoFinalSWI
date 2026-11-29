"""API independiente del simulador de órdenes de PERÚ COMPRAS."""
import logging
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, StringConstraints

from app.services import peru_montos as service

router = APIRouter(prefix="/peru/v1/montos", tags=["M1 Perú · simulador retrospectivo"])
logger = logging.getLogger(__name__)


class EstimateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    familia: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
    ruc_entidad: Annotated[str, StringConstraints(min_length=11, max_length=11, pattern=r"^[0-9]{11}$")]


class EstimateOutput(BaseModel):
    monto_estimado_pen: float
    moneda: Literal["PEN"] = "PEN"
    modo: Literal["simulador_academico_retrospectivo"] = "simulador_academico_retrospectivo"
    modelo: Literal["HistGradientBoostingRegressor"] = "HistGradientBoostingRegressor"
    version: str
    corte_ajuste: str
    artefacto_sha256: str
    antecedentes_par: int


def snapshot() -> service.Snapshot:
    try:
        return service.get_snapshot()
    except service.Unavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/catalogos", responses={503: {"description": "Snapshot no disponible o incompatible"}})
def catalogs():
    return {"version": service.VERSION, "corte_ajuste": service.CUT,
            "minimo_antecedentes": service.MIN_GROUP, "familias": snapshot().catalog}


@router.post("/estimar", response_model=EstimateOutput, responses={
    422: {"description": "Entrada inválida, categoría desconocida o par sin soporte"},
    503: {"description": "Snapshot no disponible, incompatible o error de inferencia"},
})
def estimate(body: EstimateInput):
    loaded = snapshot()
    try:
        amount, count = loaded.estimate(body.familia, body.ruc_entidad)
    except service.UnsupportedCase as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Falló la inferencia del simulador M1 Perú")
        raise HTTPException(503, "No se pudo ejecutar el modelo peruano; no se generó un importe.") from exc
    return EstimateOutput(monto_estimado_pen=amount, version=service.VERSION, corte_ajuste=service.CUT,
                          artefacto_sha256=service.MODEL_HASH, antecedentes_par=count)


@router.get("/diagnostico", response_class=Response,
            responses={200: {"content": {"image/png": {}}}, 503: {"description": "Gráfico no disponible"}})
def diagnostic():
    try:
        png = service.verified_bytes(service.DIRECTORY, service.CHART_FILE, service.CHART_HASH)
    except service.Unavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return Response(png, media_type="image/png")
