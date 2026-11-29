"""Backtest mensual y exportación offline de pronósticos puntuales verificados."""

import argparse
from collections.abc import Callable
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import re
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from ml.smartretail.market_data import MANIFEST, prepare, shift_month, write_json


PROTOCOL = MANIFEST.with_name("market_protocol.json")
LABELS = {
    "ultimo": "Último valor",
    "estacional_12": "Ingenuo estacional",
    "promedio_3": "Promedio de tres meses",
    "holt_winters": "Holt-Winters",
    "ets": "ETS(A, Ad, A)",
    "sarima": "SARIMA(0,1,1)(0,1,1)[12]",
}
PRIMARY = "principal"
LAGGED = "rezago_simulado"
STRESS = "choque_2020_2021"


def forecast(values: np.ndarray, model: str, config: dict, steps: int) -> np.ndarray:
    if model == "ultimo":
        output = np.repeat(values[-1], steps)
    elif model == "estacional_12":
        output = np.resize(values[-config["period"]:], steps)
    elif model == "promedio_3":
        output = np.repeat(values[-config["window"]:].mean(), steps)
    else:
        # Modelar en escala relativa facilita convergencia sin alterar las unidades
        # publicadas. El factor se estima solo dentro del origen.
        factor = float(np.median(values))
        scaled = values / factor
        params = {k: v for k, v in config.items() if k not in ("kind", "maxiter")}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            if model == "holt_winters":
                fit = ExponentialSmoothing(scaled, initialization_method="estimated", **params).fit()
            elif model == "ets":
                fit = ETSModel(scaled, initialization_method="estimated", **params).fit(
                    maxiter=config["maxiter"], disp=False
                )
            elif model == "sarima":
                fit = SARIMAX(scaled, **params).fit(maxiter=config["maxiter"], disp=False)
            else:
                raise ValueError(f"modelo desconocido: {model}")
            info = fit.mle_retvals
            if (not bool(info.get("success", info.get("converged", True)))
                    or any(issubclass(w.category, ConvergenceWarning) for w in caught)):
                raise ValueError("ajuste no convergente")
            output = np.asarray(fit.forecast(steps), dtype=float) * factor
    output = np.asarray(output, dtype=float)
    if output.shape != (steps,) or not np.isfinite(output).all() or (output <= 0).any():
        raise ValueError("pronóstico no positivo, no finito o de longitud incorrecta")
    return output


def metrics(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["pronostico"] is not None]
    error = [r["pronostico"] - r["observado"] for r in valid]
    scaled = [abs(r["pronostico"] - r["observado"]) / r["escala_mase"]
              for r in valid if r["escala_mase"] > 0]
    n = len(error)
    return {
        "n": n, "fallidos": len(rows) - n, "n_mase": len(scaled),
        "mae": sum(abs(e) for e in error) / n if n else None,
        "rmse": math.sqrt(sum(e * e for e in error) / n) if n else None,
        "mase": sum(scaled) / len(scaled) if scaled else None,
        "sesgo": sum(error) / n if n else None,
    }


def windows(months: list[str], protocol: dict):
    """Evalúa los mismos meses objetivo para cada horizonte de cada escenario."""
    for i, target in enumerate(months):
        for scenario, lag in ((PRIMARY, 0), (LAGGED, protocol["simulated_release_lag_months"]), (STRESS, 0)):
            eligible = (protocol["stress_start"] <= target <= protocol["stress_end"]
                        if scenario == STRESS else target >= protocol["evaluation_start"])
            if not eligible:
                continue
            for horizon in protocol["horizons"]:
                origin = i - horizon
                cutoff = origin - lag
                if cutoff < 23:
                    raise ValueError(f"sin dos ciclos disponibles: {target}, h={horizon}")
                yield scenario, horizon, i, origin, cutoff


def backtest(series: dict, protocol: dict, predictor: Callable = forecast) -> tuple[list[dict], list[dict]]:
    observations = series["observaciones"]
    months = [p["mes"] for p in observations]
    values = np.array([p["valor"] for p in observations], dtype=float)
    folds = list(windows(months, protocol))
    max_steps = max(h + o - c for _, h, _, o, c in folds)
    models = protocol["models"]
    estimates: dict[int, dict] = {}
    for cutoff in sorted({c for _, _, _, _, c in folds}):
        train = values[:cutoff + 1]
        scale = float(np.abs(train[12:] - train[:-12]).mean())
        at_cutoff = {}
        for model, config in models.items():
            try:
                output = predictor(train, model, config, max_steps)
            except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
                at_cutoff[model] = (None, str(exc))
            else:
                at_cutoff[model] = (output, None)
        estimates[cutoff] = {"escala_mase": scale, "modelos": at_cutoff}

    groups: dict[tuple, list[dict]] = {}
    points = []
    for scenario, h, i, origin, cutoff in folds:
        for model, (output, error) in estimates[cutoff]["modelos"].items():
            row = {
                "escenario": scenario, "horizonte_meses": h, "modelo": model, "mes": months[i],
                "origen": months[origin], "ultimo_mes_disponible": months[cutoff],
                "observado": float(values[i]), "pronostico": None if output is None else float(output[i-cutoff-1]),
                "escala_mase": estimates[cutoff]["escala_mase"], "error_ajuste": error,
            }
            points.append(row)
            groups.setdefault((scenario, h, model), []).append(row)
    summary = [
        {"escenario": scenario, "horizonte_meses": h, "modelo": model, "etiqueta": LABELS[model],
         "desde": rows[0]["mes"], "hasta": rows[-1]["mes"], **metrics(rows)}
        for (scenario, h, model), rows in groups.items()
    ]
    return summary, points


def select(summary: list[dict], protocol: dict) -> tuple[str, str, dict]:
    scores = {(r["escenario"], r["horizonte_meses"], r["modelo"]): r for r in summary}
    models = protocol["models"]
    horizons = protocol["horizons"]
    scenarios = (PRIMARY, LAGGED)
    baselines = [m for m, c in models.items() if c["kind"] == "baseline"]
    reference = {(s, h): min(baselines, key=lambda m: scores[s, h, m]["mae"])
                 for s in scenarios for h in horizons}
    rules = protocol["selection"]
    decisions = {}
    for m, config in models.items():
        if config["kind"] != "candidate":
            continue
        reasons = []
        if any(scores[s, h, m]["fallidos"] > rules["max_failed_primary_or_lagged"] for s in scenarios for h in horizons):
            reasons.append("ajustes fallidos en ventana principal o rezago simulado")
        else:
            improvements = {
                (s, h): 1 - (scores[s, h, m]["mae"] / baseline if baseline else
                             (1 if scores[s, h, m]["mae"] == 0 else math.inf))
                for (s, h), base in reference.items() for baseline in [scores[s, h, base]["mae"]]
            }
            if improvements[PRIMARY, 1] < rules["min_improvement_h1"]:
                reasons.append("mejora insuficiente a un mes")
            if sum(improvements[PRIMARY, h] > 0 for h in horizons) < rules["min_horizons_better_than_best_baseline"]:
                reasons.append("mejora en menos de dos horizontes principales")
            if min(improvements.values()) < -rules["max_relative_degradation"]:
                reasons.append("degradación frente a una referencia en algún horizonte o rezago")
        decisions[m] = reasons
    accepted = [m for m, failures in decisions.items() if not failures]
    baseline = reference[PRIMARY, 1]
    selected = min(accepted, key=lambda m: (scores[PRIMARY, 1, m]["mae"], scores[PRIMARY, 2, m]["mae"])) if accepted else baseline
    return selected, baseline, {
        "candidatos_rechazos": decisions,
        "mejores_referencias": [{"escenario": s, "horizonte_meses": h, "modelo": m}
                               for (s, h), m in reference.items()],
    }


def versions() -> dict:
    return {"python": platform.python_version(),
            **{p: version(p) for p in ("numpy", "pandas", "scipy", "statsmodels", "xlrd", "threadpoolctl")}}


def export(records: dict, protocol: dict, protocol_hash: str, output: Path, snapshot_id: str) -> dict:
    if not re.fullmatch(r"[a-z0-9-]{1,80}", snapshot_id):
        raise ValueError("identificador de snapshot inválido")
    output.mkdir(parents=True)  # no sobrescritura
    packages = versions()
    manifest = {"schema_version": 1, "snapshot_id": snapshot_id, "indicadores": {}}
    for indicator, series in records.items():
        print(f"Evaluando {indicator}…", flush=True)
        summary, points = backtest(series, protocol)
        model, baseline, decision = select(summary, protocol)
        observations = series["observaciones"]
        cutoff = observations[-1]["mes"]
        future = forecast(np.array([p["valor"] for p in observations]), model, protocol["models"][model], 3)
        selected_eval = [
            {k: row[k] for k in ("mes", "observado", "pronostico", "horizonte_meses")}
            for row in points if row["escenario"] == PRIMARY and row["modelo"] == model
        ]
        warnings_ = [
            series["fuente"]["nota"],
            "Proyección desde el último mes observado, no desde hoy. Evaluación retrospectiva sobre cifras revisadas; no reproduce la disponibilidad histórica.",
            "El rezago de un mes es una simulación, no una evaluación con vintages históricos. No se publican intervalos.",
        ]
        report = {
            "indicador": indicator, "unidad": series["unidad"], "frecuencia": "mensual",
            "fecha_corte": cutoff, "snapshot_id": snapshot_id, "validacion": series["validacion"],
            "fuente": series["fuente"], "snapshot_fuente": series["snapshot_fuente"],
            "protocolo": protocol, "protocolo_sha256": protocol_hash, "versiones": packages,
            "seleccion": {"modelo": model, "referencia": baseline, **decision},
            "metricas": summary, "puntos": points, "limitaciones": warnings_,
        }
        report_file = output / f"{indicator}.evaluation.json"
        write_json(report_file, report)
        payload = {
            "schema_version": 1, "snapshot_id": snapshot_id,
            "indicador": indicator, "unidad": series["unidad"], "frecuencia": "mensual",
            "fuente": series["fuente"], "fecha_corte": cutoff,
            "modelo": {"id": model, "etiqueta": LABELS[model], "configuracion": protocol["models"][model]},
            "referencia": LABELS[baseline], "versiones": packages,
            "evaluacion_modo": protocol["evaluation_mode"], "protocolo_sha256": protocol_hash,
            "evaluacion": summary, "observado_vs_pronostico": selected_eval,
            "observaciones": observations,
            "futuro": [{"mes": shift_month(cutoff, h), "valor": float(value)}
                       for h, value in enumerate(future, 1)],
            "advertencias": warnings_,
        }
        payload_file = output / f"{indicator}.json"
        write_json(payload_file, payload)
        manifest["indicadores"][indicator] = {
            "sha256": hashlib.sha256(payload_file.read_bytes()).hexdigest(),
            "evaluacion_sha256": hashlib.sha256(report_file.read_bytes()).hexdigest(),
            "fuente_sha256": series["fuente"]["sha256"],
        }
        print(f"{indicator}: {LABELS[model]}; referencia {LABELS[baseline]}", flush=True)
    # El manifiesto se escribe al final: el servicio no acepta una corrida parcial.
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-id", default="market-v1")
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    try:
        with threadpool_limits(limits=1):
            export(prepare(args.root, previous=args.previous), json.loads(raw),
                   hashlib.sha256(raw).hexdigest(), args.output, args.snapshot_id)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"Exportación M2 no disponible: {exc}\n")


if __name__ == "__main__":
    main()
