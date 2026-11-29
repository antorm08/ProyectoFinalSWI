"""Carga snapshots puntuales JSON. No entrena ni accede a las fuentes remotas."""

import hashlib
import hmac
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import DATA_DIR
from app.smartretail.market_contract import (
    Digest, EvaluationMetric, EvaluationPoint, Horizon, Indicator, IndicatorStatus, MarketForecast,
    MarketHistory, MarketMeta, MarketPoint, MarketSource, ModelInfo, Month, Observation, Unit,
)


SNAPSHOT_DIR = Path(os.getenv("SMARTRETAIL_SNAPSHOT_DIR", DATA_DIR / "smartretail" / "market-v1"))
SPECS = {
    "produce_ciiu_4711": ("Supermercados e hipermercados · PRODUCE", "PRODUCE", "PEN_MILLONES", "produce-retail-2026-08"),
    "bcrp_pn01767am": ("Índice del sector comercio · BCRP", "BCRPData", "INDICE_2007_100", "bcrp-comercio-2026-09"),
}
MODELS = {"ultimo", "estacional_12", "promedio_3", "holt_winters", "ets", "sarima"}
SCENARIOS = {"principal", "rezago_simulado", "choque_2020_2021"}


class SnapshotUnavailable(Exception):
    def __init__(self, code: Literal["snapshot_no_disponible", "snapshot_invalido"]):
        self.code = code
        self.message = ("El snapshot del indicador no está instalado."
                        if code == "snapshot_no_disponible"
                        else "El snapshot del indicador es incompatible o no supera la verificación de integridad.")
        super().__init__(self.message)


class ManifestEntry(BaseModel):
    sha256: Digest
    evaluacion_sha256: Digest
    fuente_sha256: Digest


class Manifest(BaseModel):
    schema_version: Literal[1]
    snapshot_id: str = Field(pattern=r"^[a-z0-9-]{1,80}$")
    indicadores: dict[Indicator, ManifestEntry]


class Snapshot(BaseModel):
    schema_version: Literal[1]
    snapshot_id: str
    indicador: Indicator
    unidad: Unit
    frecuencia: Literal["mensual"]
    fuente: MarketSource
    fecha_corte: Month
    modelo: ModelInfo
    referencia: str
    versiones: dict[str, str]
    evaluacion_modo: Literal["retrospectivo_snapshot_revisado"]
    protocolo_sha256: Digest
    evaluacion: list[EvaluationMetric]
    observado_vs_pronostico: list[EvaluationPoint]
    observaciones: list[Observation] = Field(min_length=12)
    futuro: list[Observation] = Field(min_length=3, max_length=3)
    advertencias: list[str] = Field(min_length=1)


def _month(value: str) -> int:
    year, month = map(int, value.split("-"))
    if not year:
        raise ValueError("año cero")
    return 12 * year + month


def _read(root: Path, name: str, limit: int) -> bytes:
    path = root / name
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError("snapshot redirigido")
    if not path.is_file():
        raise FileNotFoundError(name)
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("snapshot excede tamaño máximo")
    return payload


def _compare(snapshot: Snapshot, manifest: Manifest, indicator: Indicator, entry: ManifestEntry) -> None:
    _, institution, unit, source_id = SPECS[indicator]
    if (snapshot.snapshot_id, snapshot.indicador, snapshot.unidad, snapshot.fuente.id, snapshot.fuente.institucion,
            snapshot.fuente.sha256) != (manifest.snapshot_id, indicator, unit, source_id, institution, entry.fuente_sha256):
        raise ValueError("proveniencia incompatible")
    history = snapshot.observaciones
    months = [_month(p.mes) for p in history]
    if (any(b - a != 1 for a, b in zip(months, months[1:]))
            or snapshot.fuente.cobertura.desde != history[0].mes
            or snapshot.fuente.cobertura.hasta != history[-1].mes
            or snapshot.fecha_corte != history[-1].mes
            or [_month(p.mes) for p in snapshot.futuro] != [months[-1] + h for h in (1, 2, 3)]):
        raise ValueError("cobertura incompatible")
    keys = [(r.escenario, r.horizonte_meses, r.modelo) for r in snapshot.evaluacion]
    if len(keys) != len(set(keys)) or set(keys) != {(s, h, m) for s in SCENARIOS for h in (1, 2, 3) for m in MODELS}:
        raise ValueError("métricas incompletas")
    if snapshot.modelo.id not in MODELS:
        raise ValueError("modelo desconocido")
    history_values = {p.mes: p.valor for p in history}
    for horizon in (1, 2, 3):
        row = next(r for r in snapshot.evaluacion
                   if (r.escenario, r.horizonte_meses, r.modelo) == ("principal", horizon, snapshot.modelo.id))
        points = [p for p in snapshot.observado_vs_pronostico if p.horizonte_meses == horizon]
        if (not points or row.fallidos or row.n != len(points) or row.mae is None
                or points[0].mes != row.desde or points[-1].mes != row.hasta
                or any(_month(b.mes) - _month(a.mes) != 1 for a, b in zip(points, points[1:]))
                or any(history_values.get(p.mes) != p.observado for p in points)):
            raise ValueError("comparación retrospectiva incompatible")


def load_snapshot(indicator: Indicator) -> Snapshot:
    try:
        manifest = Manifest.model_validate_json(_read(SNAPSHOT_DIR, "manifest.json", 32_768))
        entry = manifest.indicadores.get(indicator)
        if entry is None:
            raise FileNotFoundError(indicator)
        raw = _read(SNAPSHOT_DIR, f"{indicator}.json", 2_000_000)
        if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), entry.sha256):
            raise ValueError("huella inválida")
        snapshot = Snapshot.model_validate_json(raw)
        _compare(snapshot, manifest, indicator, entry)
        return snapshot
    except FileNotFoundError as exc:
        raise SnapshotUnavailable("snapshot_no_disponible") from exc
    except (ValueError, OSError, RuntimeError) as exc:
        raise SnapshotUnavailable("snapshot_invalido") from exc


def indicator_status(indicator: Indicator) -> IndicatorStatus:
    label, institution, unit, _ = SPECS[indicator]
    base = {"id": indicator, "etiqueta": label, "institucion": institution, "unidad": unit}
    try:
        snapshot = load_snapshot(indicator)
    except SnapshotUnavailable as error:
        return IndicatorStatus(**base, disponible=False, motivo=error.code)
    return IndicatorStatus(**base, disponible=True, ultimo_mes_observado=snapshot.fecha_corte,
                           modelo=snapshot.modelo.etiqueta)


def _history(snapshot: Snapshot, history: int) -> dict:
    return {
        "indicador": snapshot.indicador, "unidad": snapshot.unidad, "frecuencia": snapshot.frecuencia,
        "ultimo_mes_observado": snapshot.fecha_corte,
        "serie": [MarketPoint(mes=p.mes, valor=p.valor, tipo="historico") for p in snapshot.observaciones[-history:]],
        "meta": MarketMeta(fuentes=[snapshot.fuente], snapshot_id=snapshot.snapshot_id,
                           modelo_id=snapshot.modelo.id, advertencias=snapshot.advertencias),
    }


def historical(indicator: Indicator, history: int) -> MarketHistory:
    return MarketHistory(**_history(load_snapshot(indicator), history))


def projection(indicator: Indicator, horizon: Horizon, history: int) -> MarketForecast:
    snapshot = load_snapshot(indicator)
    body = _history(snapshot, history)
    body["serie"].extend(MarketPoint(mes=p.mes, valor=p.valor, tipo="pronostico") for p in snapshot.futuro[:horizon])
    return MarketForecast(**body, horizonte_meses=horizon, metodo=snapshot.modelo.etiqueta, modelo=snapshot.modelo,
                          referencia=snapshot.referencia, evaluacion=snapshot.evaluacion,
                          observado_vs_pronostico=snapshot.observado_vs_pronostico)
