"""Contratos de sugerencias visuales; las puntuaciones no están calibradas."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Score = Annotated[float, Field(ge=0, le=1)]
State = Literal["disponible", "artefacto_ausente", "artefacto_incompatible"]


class Category(BaseModel):
    clase_id: str
    etiqueta_es: str
    original: str
    coarse_id: int


class Alternative(BaseModel):
    clase_id: str
    etiqueta_es: str
    puntuacion: Score


class ResultMeta(BaseModel):
    modelo: str
    modelo_sha256: Digest
    puntuaciones: Literal["softmax_no_calibradas"] = "softmax_no_calibradas"
    validacion_local: Literal["pendiente"] = "pendiente"
    advertencias: list[str]


class FreshResult(BaseModel):
    estado: Literal["sugerencia", "revisar"]
    categoria: str | None
    top_k: list[Alternative] = Field(min_length=3, max_length=3)
    taxonomia_version: Literal["frescos-v1"]
    revision_motivo: Literal["puntuacion_insuficiente", "revision_siempre"] | None
    meta: ResultMeta

    @model_validator(mode="after")
    def check_suggestion(self):
        if (self.estado == "sugerencia") != (self.categoria == self.top_k[0].clase_id and self.revision_motivo is None):
            raise ValueError("sugerencia incoherente")
        if self.estado == "revisar" and (self.categoria is not None or self.revision_motivo is None):
            raise ValueError("revisión incoherente")
        return self


class ClassMetrics(BaseModel):
    clase_id: str
    precision: Score
    recall: Score
    f1: Score
    soporte: int = Field(ge=0)


class Metrics(BaseModel):
    accuracy: Score
    balanced_accuracy: Score
    precision_macro: Score
    recall_macro: Score
    f1_macro: Score
    por_clase: list[ClassMetrics]
    confusion: list[list[Annotated[int, Field(ge=0)]]]


class Coverage(BaseModel):
    umbral: Score | None
    n: int = Field(ge=0)
    total: int = Field(gt=0)
    cobertura: Score
    accuracy_aceptadas: Score | None


class Review(BaseModel):
    umbral: Score | None
    validacion: Coverage
    prueba_revisitada: Coverage
    fuera_taxonomia_val: dict[str, int]
    curva: list[dict[str, Coverage]]


class Catalog(BaseModel):
    estado: State
    categorias: list[Category] = Field(default_factory=list)
    taxonomia_version: Literal["frescos-v1"] | None = None
    advertencias: list[str] = Field(default_factory=list)


class ModelInfo(Catalog):
    modelo: str | None = None
    modelo_sha256: Digest | None = None
    validacion: dict[str, Metrics] = Field(default_factory=dict)
    prueba_revisitada: dict[str, Metrics] = Field(default_factory=dict)
    dataset: dict | None = None
    rendimiento: dict | None = None
    revision: Review | None = None
    versiones: dict[str, str] = Field(default_factory=dict)
    validacion_local: Literal["pendiente"] = "pendiente"
