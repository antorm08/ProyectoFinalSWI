"""Contrato M1: referencia transversal, no pronóstico."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

Code = Annotated[str, StringConstraints(pattern=r"^47\d{2}$")]
Region = Annotated[str, StringConstraints(pattern=r"^(0[1-9]|1[0-9]|2[0-5])$")]
Status = Literal["disponible", "artefacto_ausente", "artefacto_incompatible", "modelo_no_aprobado"]


class SalesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ciiu4: Code
    departamento: Region
    antiguedad_meses: int = Field(strict=True, ge=0, le=1187)
    personas_ocupadas: int = Field(strict=True, ge=1, le=98)
    meses_operados_12m: int = Field(strict=True, ge=0, le=12)
    registro: Literal["1", "2", "3"]
    contabilidad: Literal["1", "2", "3", "4"]
    lugar: Literal["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]


class Option(BaseModel):
    valor: str
    etiqueta: str


class SalesCatalog(BaseModel):
    estado: Status
    campos: dict[str, list[Option]] = Field(default_factory=dict)
    rangos: dict[str, tuple[int, int]] = Field(default_factory=dict)


class Metrics(BaseModel):
    n: int = Field(ge=1)
    mae: FiniteFloat
    rmse: FiniteFloat
    medae: FiniteFloat
    r2: FiniteFloat | None
    sesgo: FiniteFloat
    sd_estimacion: FiniteFloat
    fraccion_subestimada: FiniteFloat


class ModelMetrics(BaseModel):
    comun: Metrics | None
    ponderado: Metrics | None
    cola: Metrics | None
    todos: Metrics | None


class SalesInfo(BaseModel):
    estado: Status
    snapshot_id: str | None = None
    modelo: str | None = None
    candidato_diagnostico: str | None = None
    referencia: str | None = None
    etiquetas: dict[str, str] = Field(default_factory=dict)
    desarrollo_2024: dict[str, ModelMetrics] = Field(default_factory=dict)
    retrospectiva_2025: dict[str, ModelMetrics] = Field(default_factory=dict)
    soporte_2024: dict[str, int] | None = None
    soporte_2025: dict[str, int] | None = None
    advertencias: list[str]


class SalesMeta(BaseModel):
    modo: Literal["referencia_transversal"] = "referencia_transversal"
    fuente: Literal["INEI · ENAHO"] = "INEI · ENAHO"
    evaluacion: Literal["retrospectiva_no_independiente"] = "retrospectiva_no_independiente"
    advertencias: list[str]


class SupportEvidence(BaseModel):
    tramo_antecedentes: str | None = None
    umbral_cruce: int
    motivos: list[str]


class SalesResult(BaseModel):
    estado: Literal["estimado", "sin_soporte"]
    referencia_pen: FiniteFloat | None = Field(ge=0)
    moneda: Literal["PEN"] = "PEN"
    metodo: str
    cohorte: Literal["ENAHO 2024"] = "ENAHO 2024"
    evidencia_soporte: SupportEvidence
    meta: SalesMeta
