"""Contratos mensuales del perfil SmartRetail, independientes de Olist."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat, StringConstraints


Month = Annotated[str, StringConstraints(pattern=r"^[0-9]{4}-(0[1-9]|1[0-2])$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Positive = Annotated[FiniteFloat, Field(gt=0)]
Indicator = Literal["produce_ciiu_4711", "bcrp_pn01767am"]
Unit = Literal["PEN_MILLONES", "INDICE_2007_100"]
Horizon = Literal[1, 2, 3]


class Coverage(BaseModel):
    desde: Month
    hasta: Month


class MarketSource(BaseModel):
    id: str
    institucion: str
    url: Annotated[str, StringConstraints(pattern=r"^https://")]
    sha256: Digest
    descargado_el: date
    fecha_publicacion: date
    publicacion_nota: str
    edicion: str
    nota: str
    cobertura: Coverage


class ModelInfo(BaseModel):
    id: str
    etiqueta: str
    configuracion: dict


class EvaluationMetric(BaseModel):
    escenario: Literal["principal", "rezago_simulado", "choque_2020_2021"]
    horizonte_meses: Horizon
    modelo: str
    etiqueta: str
    desde: Month
    hasta: Month
    n: int = Field(ge=0)
    fallidos: int = Field(ge=0)
    n_mase: int = Field(ge=0)
    mae: FiniteFloat | None
    rmse: FiniteFloat | None
    mase: FiniteFloat | None
    sesgo: FiniteFloat | None


class EvaluationPoint(BaseModel):
    mes: Month
    observado: Positive
    pronostico: Positive
    horizonte_meses: Horizon


class Observation(BaseModel):
    mes: Month
    valor: Positive


class MarketPoint(Observation):
    tipo: Literal["historico", "pronostico"]
    inferior: None = None
    superior: None = None


class MarketMeta(BaseModel):
    schema_version: Literal[1] = 1
    modo: Literal["retrospectivo_snapshot_revisado"] = "retrospectivo_snapshot_revisado"
    fuentes: list[MarketSource]
    snapshot_id: str
    modelo_id: str
    advertencias: list[str]


class MarketHistory(BaseModel):
    indicador: Indicator
    unidad: Unit
    frecuencia: Literal["mensual"]
    ultimo_mes_observado: Month
    serie: list[MarketPoint]
    meta: MarketMeta


class MarketForecast(MarketHistory):
    horizonte_meses: Horizon
    metodo: str
    modelo: ModelInfo
    referencia: str
    evaluacion: list[EvaluationMetric]
    observado_vs_pronostico: list[EvaluationPoint]


class IndicatorStatus(BaseModel):
    id: Indicator
    etiqueta: str
    institucion: str
    unidad: Unit
    disponible: bool
    ultimo_mes_observado: Month | None = None
    modelo: str | None = None
    motivo: Literal["snapshot_no_disponible", "snapshot_invalido"] | None = None


class MarketCatalog(BaseModel):
    indicadores: list[IndicatorStatus]
