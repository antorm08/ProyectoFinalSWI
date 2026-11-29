"""Contratos del resumen documental de SmartRetail Perú."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, model_validator

Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Method = Literal["lead_k", "textrank", "textrank_mmr"]
Count = Annotated[int, Field(ge=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Page = Annotated[int, Field(gt=0)]


class SummaryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    texto: str | None = Field(default=None, min_length=20, max_length=200_000)
    documento_id: Slug | None = None
    seccion_id: Slug | None = None
    n_oraciones: int = Field(default=3, ge=1, le=15, strict=True)
    tecnica: Method = "textrank_mmr"

    @model_validator(mode="after")
    def valid_mode(self):
        if (self.texto is None) == (self.documento_id is None) or (self.seccion_id and not self.documento_id):
            raise ValueError("Envía texto o un documento del catálogo; solo un documento admite sección.")
        return self


class SectionInfo(BaseModel):
    id: Slug
    titulo: str
    paginas: list[Page] = Field(min_length=1)
    oraciones: int = Field(ge=2)
    palabras: int = Field(ge=20)


class DocumentInfo(BaseModel):
    id: Slug
    titulo: str
    institucion: str
    url: HttpUrl
    publicacion_url: HttpUrl
    fecha_publicacion: date
    periodo_referencia: str
    sha256: Digest
    paginas: list[Page] = Field(min_length=1)
    condiciones: str
    extraccion: str
    limitaciones: str
    secciones: list[SectionInfo] = Field(min_length=1)


class Citation(BaseModel):
    texto: str
    pagina: Page | None = None
    folio_impreso: Page | None = None
    seccion: Slug | None = None
    orden: Page


class SummaryResult(BaseModel):
    resumen: str
    oraciones_originales: Count
    oraciones_resumen: Count
    palabras_originales: Count
    palabras_resumen: Count
    ratio_compresion: Fraction
    tecnica: Method
    citas: list[Citation]
    documento: DocumentInfo | None = None
    advertencias: list[str]


class DocumentCatalog(BaseModel):
    disponible: bool
    motivo: Literal["corpus_ausente", "corpus_invalido"] | None = None
    snapshot_id: Slug | None = None
    documentos: list[DocumentInfo]


class MethodMetrics(BaseModel):
    tecnica: Method
    casos: Count
    fidelidad_literal: Fraction
    fidelidad_numerica: Fraction
    trazabilidad: Fraction
    orden: Fraction
    redundancia_media: Fraction
    ratio_compresion_medio: Fraction
    mediana_ms: float = Field(ge=0, allow_inf_nan=False)


class TechniqueInfo(BaseModel):
    id: Method
    nombre: str
    descripcion: str
    configuracion: dict[str, float | int]
    modo_evaluacion: Literal["diagnostico_retrospectivo"] = "diagnostico_retrospectivo"
    evaluacion_humana: Literal["pendiente"] = "pendiente"
    rouge: None = None
    metricas: list[MethodMetrics]
    opciones: dict[Method, str]
    por_defecto_provisional: Literal[True] = True
