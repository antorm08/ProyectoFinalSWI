"""Rutas HTTP del pronóstico de mercado peruano."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from app.services.smartretail import market
from app.smartretail.market_contract import Indicator, MarketCatalog, MarketForecast, MarketHistory


router = APIRouter(prefix="/smartretail/v1/mercado", tags=["SmartRetail · Mercado"])
HistoryMonths = Annotated[int, Query(ge=12, le=120)]
ForecastMonths = Annotated[int, Query(ge=1, le=3)]


def _indicator(indicator: str) -> Indicator:
    if indicator not in market.SPECS:
        raise HTTPException(404, {"codigo": "indicador_desconocido", "mensaje": "Indicador comercial no reconocido."})
    return indicator


@router.get("/indicadores", response_model=MarketCatalog)
def indicators() -> MarketCatalog:
    return MarketCatalog(indicadores=[market.indicator_status(key) for key in market.SPECS])


@router.get("/historico", response_model=MarketHistory)
def historical(indicador: str, historico_meses: HistoryMonths = 36) -> MarketHistory:
    try:
        return market.historical(_indicator(indicador), historico_meses)
    except market.SnapshotUnavailable as error:
        raise HTTPException(503, {"codigo": error.code, "mensaje": error.message}) from error


@router.get("/pronostico", response_model=MarketForecast)
def projection(indicador: str, horizonte_meses: ForecastMonths = 1, historico_meses: HistoryMonths = 36) -> MarketForecast:
    try:
        return market.projection(_indicator(indicador), horizonte_meses, historico_meses)
    except market.SnapshotUnavailable as error:
        raise HTTPException(503, {"codigo": error.code, "mensaje": error.message}) from error
