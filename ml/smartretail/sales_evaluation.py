"""Evaluación offline de referencia transversal ENAHO."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from app.services.smartretail.sales_support import CATEGORICAL, FEATURES, LIMITS, NUMERIC, fit_support, support_mask
from ml.smartretail.enaho import HOME, prepare
from ml.smartretail.verify_sources import MANIFEST

PROTOCOL = MANIFEST.with_name("sales_protocol.json")
LABELS = {
    "global": "Mediana global", "lugar": "Mediana por lugar", "comparable": "Mediana de comparables",
    "ridge_log": "Ridge en log1p", "hgb_log": "HistGradientBoosting en log1p",
    "cuantil_log": "Regresión de mediana en log1p",
}


def fit(frame, model, protocol, weighted=False, no_management=False):
    cfg = protocol["candidatos"][model]
    estimators = {"ridge_log": Ridge, "hgb_log": HistGradientBoostingRegressor, "cuantil_log": QuantileRegressor}
    cat = [c for c in CATEGORICAL if not no_management or c not in ("registro", "contabilidad")]
    prep = ColumnTransformer([
        ("numeros", StandardScaler(), NUMERIC),
        ("categorias", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                    sparse_output=False), cat),
    ])
    pipeline = Pipeline([("prep", prep), ("regresion", estimators[model](**cfg))])
    args = {"regresion__sample_weight": frame.peso.to_numpy() / frame.peso.mean()} if weighted else {}
    pipeline.fit(frame[FEATURES], np.log1p(frame.e17t), **args)
    return pipeline


def inverse(log_prediction, smear=1.0):
    return np.maximum(0, np.exp(log_prediction) * smear - 1)


def comparable(data):
    return list(zip(data.ciiu4.str[:3], data.lugar, data.registro))


def baselines(train, test, min_n):
    global_median = float(train.e17t.median())
    location = train.groupby("lugar").e17t.agg(["size", "median"])
    medians = location.loc[location["size"].ge(min_n), "median"].to_dict()
    groups = train.assign(celda=comparable(train)).groupby("celda").e17t.agg(["size", "median"])
    group_med = groups.loc[groups["size"].ge(min_n), "median"].to_dict()
    place = np.array([medians.get(v, global_median) for v in test.lugar])
    return {
        "global": np.full(len(test), global_median), "lugar": place,
        "comparable": np.array([group_med.get(k, fallback) for k, fallback in zip(comparable(test), place)]),
    }


def metrics(observed, predicted, weight=None):
    y, p = np.asarray(observed, float), np.asarray(predicted, float)
    if weight is not None:
        w = np.asarray(weight, float)
        keep = np.isfinite(w) & (w > 0)
        y, p, w = y[keep], p[keep], w[keep]
    else:
        w = np.ones(len(y))
    if not len(y):
        return None
    e = p - y
    absolute = np.abs(e)
    order = np.argsort(absolute)
    median = (float(np.median(absolute)) if weight is None else
              float(absolute[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]))
    avg = lambda v: float(np.average(v, weights=w))
    mse = avg(e ** 2)
    variance = avg((y - avg(y)) ** 2)
    return {"n": len(y), "mae": avg(absolute), "rmse": mse ** .5, "medae": median,
            "r2": 1 - mse / variance if variance > 0 else None,
            "sesgo": avg(e), "sd_estimacion": avg((p - avg(p)) ** 2) ** .5,
            "fraccion_subestimada": avg(e < 0)}


def folds(frame, protocol):
    if frame.groupby(HOME).grupo.nunique().gt(1).any():
        raise ValueError("Un hogar aparece en más de un grupo de validación.")
    return GroupKFold(n_splits=protocol["folds"]).split(frame, groups=frame.grupo)


def assess(train, test, protocol):
    x = test[FEATURES]
    p = baselines(train, test, protocol["soporte"]["ciiu3_lugar_min"])
    fitted = {m: fit(train, m, protocol) for m in protocol["candidatos"]}
    for key, obj in fitted.items():
        p[key] = inverse(obj.predict(x))
    ridge = fitted["ridge_log"]
    # Duan como diagnóstico de escala de la media; no equivalente a una mediana.
    smear = float(np.mean(np.exp(np.log1p(train.e17t) - ridge.predict(train[FEATURES]))))
    p["ridge_smear_diag"] = inverse(ridge.predict(x), smear)
    p["ridge_sin_gestion_diag"] = inverse(fit(train, "ridge_log", protocol, no_management=True).predict(x))
    output = test[["e17t", "peso", "grupo", "ciiu4", "departamento", "lugar"]].rename(columns={"lugar": "codigo_lugar"}).copy()
    output["soporte"] = support_mask(x, fit_support(train, protocol["soporte"]))
    output["cola"] = test.e17t.ge(train.e17t.quantile(.95))
    return output.assign(**p), fitted


def summarize(rows, methods):
    supported = rows.loc[rows.soporte]
    return {m: {
        "comun": metrics(supported.e17t, supported[m]),
        "ponderado": metrics(supported.e17t, supported[m], supported.peso),
        "cola": metrics(supported.loc[supported.cola, "e17t"], supported.loc[supported.cola, m]),
        "todos": metrics(rows.e17t, rows[m]),
    } for m in methods}


def gate(stat, ref, criteria):
    pairs = [("comun", "rmse", "max_degradacion_rmse"), ("ponderado", "mae", "max_degradacion_mae_ponderado"),
             ("cola", "mae", "max_degradacion_mae_cola")]
    return (stat["comun"] is not None and ref["comun"] is not None
            and stat["comun"]["mae"] <= (1 - criteria["mejora_mae_min"]) * ref["comun"]["mae"]
            and all(stat[k] is not None and ref[k] is not None and
                    stat[k][metric] <= (1 + criteria[threshold]) * ref[k][metric] for k, metric, threshold in pairs))


def bootstrap(rows, candidate, reference):
    temp = rows.loc[rows.soporte].copy()
    delta = (temp[candidate] - temp.e17t).abs() - (temp[reference] - temp.e17t).abs()
    groups = temp.assign(delta=delta).groupby("grupo").delta.agg(["sum", "size"])
    rng = np.random.default_rng(2024)
    draws = rng.integers(0, len(groups), size=(500, len(groups)))
    diffs = groups["sum"].to_numpy()[draws].sum(axis=1) / groups["size"].to_numpy()[draws].sum(axis=1)
    return [float(x) for x in np.quantile(diffs, [.025, .975])]


def segments(rows, model, baseline):
    output = {}
    for col in ("ciiu4", "departamento", "codigo_lugar"):
        output[col] = {str(k): {"modelo": metrics(g.e17t, g[model]), "referencia": metrics(g.e17t, g[baseline])}
                       for k, g in rows.loc[rows.soporte].groupby(col) if len(g) >= 20}
    return output


def compare(data, protocol):
    train, retrospective = data[2024], data[2025]
    methods = list(LABELS) + ["ridge_smear_diag", "ridge_sin_gestion_diag"]
    items = []
    for i, (tr, va) in enumerate(folds(train, protocol)):
        result, _ = assess(train.iloc[tr], train.iloc[va], protocol)
        items.append(result.assign(fold=i))
    oof = pd.concat(items)
    dev = summarize(oof, methods)
    base = min(protocol["baselines"], key=lambda k: dev[k]["comun"]["mae"])
    rule = protocol["criterio"]
    eligible, stability = [], {}
    for method in protocol["candidatos"]:
        wins = sum(metrics(f.loc[f.soporte, "e17t"], f.loc[f.soporte, method])["mae"] <
                   metrics(f.loc[f.soporte, "e17t"], f.loc[f.soporte, base])["mae"] for f in items if f.soporte.any())
        stability[method] = wins
        if wins >= rule["min_folds_con_mejora"] and gate(dev[method], dev[base], rule):
            eligible.append(method)
    best = min((dev[m]["comun"]["mae"] for m in eligible), default=0)
    choice = next((m for m in ("ridge_log", "cuantil_log", "hgb_log")
                   if m in eligible and dev[m]["comun"]["mae"] <= best * (1 + rule["margen_simplicidad"])), None)
    holdout, fitted = assess(train, retrospective, protocol)
    hold = summarize(holdout, methods)
    candidate = choice or min(protocol["candidatos"], key=lambda k: dev[k]["comun"]["mae"])
    # 2025 no cambia la técnica elegida en 2024; sirve solo de compuerta retrospectiva.
    publish = bool(choice and gate(hold[choice], hold[base], rule))
    if train.peso.notna().all():
        holdout["peso_ajuste_diag"] = inverse(fit(train, candidate, protocol, weighted=True).predict(retrospective[FEATURES]))
        hold["peso_ajuste_diag"] = summarize(holdout, ["peso_ajuste_diag"])["peso_ajuste_diag"]
    report = {
        "modelo_elegido_2024": choice, "candidato_diagnostico": candidate, "referencia_2024": base,
        "publicable": publish, "folds_ganados": stability, "desarrollo_2024": dev, "retrospectiva_2025": hold,
        "soporte_2024": {"total": len(oof), "dentro": int(oof.soporte.sum())},
        "soporte_2025": {"total": len(holdout), "dentro": int(holdout.soporte.sum())},
        "p95_2024_pen": float(train.e17t.quantile(.95)),
        "bootstrap_delta_mae_2025": bootstrap(holdout, candidate, base),
        "segmentos_2025": segments(holdout, candidate, base),
    }
    return report, fitted.get(choice)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build(root, output):
    protocol_raw = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_raw)
    data, counts, titles, sources = prepare(root)
    report, pipeline = compare(data, protocol)
    output.mkdir(parents=True)
    metadata = {
        "version": 1, "snapshot_id": "ventas-enaho-v1", "fuentes_sha256": sources,
        "protocolo_sha256": hashlib.sha256(protocol_raw).hexdigest(), "protocolo": protocol,
        "versiones": {p: version(p) for p in ("scikit-learn", "numpy", "pandas", "scipy", "joblib")},
        "conteos": counts, "reporte": report, "etiquetas": LABELS, "ciiu": titles,
        "soporte": fit_support(data[2024], protocol["soporte"]), "variables": FEATURES,
        "python": platform.python_version(),
        "cohortes": {"ajuste": "ENAHO 2024", "comparacion": "ENAHO 2025 retrospectiva no independiente",
                     "poblacion": "Actividad principal propia, compra y venta de mercaderías, CIIU Rev.4 división 47"},
        "preprocesamiento": {"numericos": "StandardScaler", "categoricos": "OneHotEncoder min_frequency=20",
                             "objetivo": "log1p(e17t)", "inversa": "max(0, exp(pred)-1)"},
        "limitaciones": LIMITS,
    }
    file = output / "evaluacion.json"
    write(file, metadata)
    manifest = {"version": 1, "reporte_sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "modelo_sha256": None}
    if report["publicable"]:
        file = output / "modelo.joblib"
        joblib.dump(pipeline, file, compress=3)
        manifest["modelo_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    write(output / "manifest.json", manifest)
    print(json.dumps({"conteos": counts, "modelo": report["modelo_elegido_2024"],
                      "publicable": report["publicable"], "referencia": report["referencia_2024"],
                      "soporte": report["soporte_2025"]}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        build(args.root, args.output)


if __name__ == "__main__":
    main()
