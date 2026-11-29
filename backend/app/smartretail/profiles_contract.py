"""Contratos M4 exclusivamente agregados."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

State = Literal["disponible", "artefacto_ausente", "artefacto_incompatible", "sin_configuracion_aprobada"]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Fraction = Annotated[float, Field(ge=0, le=1)]
Index = Annotated[float, Field(ge=-1, le=1)]
VisibleCount = Annotated[int, Field(ge=20)]
Algorithm = Literal["kmeans", "ward", "reglas"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Cell(Contract):
    codigo: str
    etiqueta: str
    n: VisibleCount
    proporcion: Fraction


class Distribution(Contract):
    celdas: list[Cell]
    suprimidas: bool


class MedianValues(Contract):
    antiguedad_meses: FiniteFloat
    personas_ocupadas: FiniteFloat
    meses_operados_12m: FiniteFloat


class Profile(Contract):
    id: Annotated[str, StringConstraints(pattern=r"^P[1-6]$")]
    nombre: str
    n: Annotated[int, Field(ge=30)]
    proporcion: Fraction
    proporcion_ponderada: Fraction | None
    medianas: MedianValues
    registro_proporcion: Fraction | None
    ventas_mediana_pen: FiniteFloat | None
    lugar_mayoritario: str
    contabilidad_mayoritaria: str
    distribuciones: dict[Literal["lugar", "contabilidad", "registro", "actividad", "departamento"], Distribution]
    pca1: FiniteFloat
    pca2: FiniteFloat

    @model_validator(mode="after")
    def check_cells(self):
        for table in self.distribuciones.values():
            total = sum(row.n for row in table.celdas)
            if (len({row.codigo for row in table.celdas}) != len(table.celdas)
                    or any(abs(row.n / self.n - row.proporcion) > 1e-8 for row in table.celdas)
                    or (self.n - total < 20 if table.suprimidas else self.n != total)):
                raise ValueError("La distribución incumple los denominadores o la supresión.")
        return self


class Brief(Contract):
    silhouette: Index
    ari_estabilidad: Index
    ari_transferencia: Index | None


class Cohort(Contract):
    cohorte: Literal[2024, 2025]
    n_incluidos: int = Field(ge=30)
    n_excluidos: int = Field(ge=0)
    k: int = Field(ge=2, le=6)
    metodo: Literal["kmeans", "ward"]
    perfiles: list[Profile]
    varianza_pca: tuple[Fraction, Fraction]
    evaluacion: Brief

    @model_validator(mode="after")
    def check_sizes(self):
        if (len({p.id for p in self.perfiles}) != self.k or len(self.perfiles) != self.k
                or sum(p.n for p in self.perfiles) != self.n_incluidos
                or any(abs(p.proporcion - p.n / self.n_incluidos) > 1e-8 for p in self.perfiles)
                or sum(self.varianza_pca) > 1.000001):
            raise ValueError("La cobertura agregada no concuerda con los perfiles.")
        return self


class Metrics(Contract):
    silhouette: Index
    davies_bouldin: FiniteFloat
    calinski_harabasz: FiniteFloat
    n_por_grupo: list[VisibleCount | None]
    proporcion_por_grupo: list[Fraction | None]
    segundos_ajuste: FiniteFloat


class AriSummary(Contract):
    mediana: Index
    min: Index
    max: Index
    p10: Index
    p90: Index
    n: int = Field(ge=1)


class Comparison(Metrics):
    algoritmo: Algorithm
    k: int
    semillas_ari: AriSummary | None = None
    rasgos_por_grupo: list[int] = Field(default_factory=list)
    ari_vs_reglas: Index | None = None
    ari_fidelidad_centroides: Index | None = None
    bootstrap_ari: AriSummary | None = None
    sensibilidad_ari: dict[str, Index] = Field(default_factory=dict)
    sensibilidad_mediana: Index | None = None
    rechazos: list[str] = Field(default_factory=list)


class Transfer(Contract):
    ari_reajuste: Index
    metricas: Metrics
    modo: Literal["retrospectiva_mismas_filas_2025"]
    segundos_reajuste: FiniteFloat | None = None


class Evaluation(Contract):
    baseline: Comparison
    candidatos: list[Comparison]
    seleccion: Comparison | None
    transferencia: Transfer | None
    bloqueo_transferencia: str | None = None


class Catalog(Contract):
    estado: State
    fuente: Literal["INEI · ENAHO"] = "INEI · ENAHO"
    cohortes: list[int] = Field(default_factory=list)
    snapshot_id: str | None = None
    advertencias: list[str] = Field(default_factory=list)


class ModelDetail(Catalog):
    variables: list[str] = Field(default_factory=list)
    evaluacion: Evaluation | None = None
