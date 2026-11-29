"""M1: evaluación retrospectiva del monto total de una orden peruana en PEN."""
from __future__ import annotations

import argparse
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from .data import INPUT, MONTHS, sha256, verified_data, write_json

FIELDS = ["orden", "formalizacion", "mes_origen", "familia", "ruc_entidad", "ruc_proveedor",
          "procedimiento", "total_centimos"]
FEATURES = ("familia", "ruc_entidad")
SPECS = {"familia_pen": (FEATURES[:1], False), "familia_log": (FEATURES[:1], True),
         "familia_entidad_pen": (FEATURES, False), "familia_entidad_log": (FEATURES, True)}
BASELINES = ("mediana_global", "mediana_familia", "mediana_familia_entidad")
DIAG = "condicional_procedimiento_observado"
QUARTERS = ("2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01", "2025-01-01")
FINAL = ("2025-01-01", "2026-01-01")
LAG = 30  # supuesto, no fecha observada de publicación
MIN_GROUP = 30
MIN_IMPROVEMENT = .05
SEED = 42
HGB_PARAMS = dict(loss="absolute_error", max_iter=100, learning_rate=.08, max_leaf_nodes=15,
                  min_samples_leaf=100, l2_regularization=2., early_stopping=False, random_state=SEED)


def read_orders(run):
    path, df, releases, meta = verified_data(run, FIELDS)
    raw_path = INPUT / "ordenes_peru_compras_2022_2025_COMPLETO.csv"
    if sha256(raw_path) != meta["fuente_sha256"]:
        raise ValueError("El CSV original no coincide con el derivado")
    if (len(df) != 448_009 or not df["orden"].is_unique or df["total_centimos"].le(0).any()
            or any(df[c].eq("").any() for c in FIELDS if c not in ("formalizacion", "total_centimos"))
            or df["formalizacion"].isna().any() or not df["formalizacion"].dt.strftime("%Y-%m").eq(df["mes_origen"]).all()
            or not df["ruc_entidad"].str.fullmatch(r"[0-9]{11}").all()
            or not df["ruc_proveedor"].str.fullmatch(r"[0-9]{11}").all()):
        raise ValueError("Derivado incompatible con la población auditada")
    if not pd.PeriodIndex(releases["mes_origen"], freq="M").equals(MONTHS):
        raise ValueError("Lotes mensuales incompletos o desordenados")
    if releases["ultimo_proceso"].isna().any():
        raise ValueError("Falta una marca de proceso del lote")
    return path, df.assign(y=df["total_centimos"] / 100), releases, meta


def split_asof(df, releases, start, end, lag=LAG):
    """Evaluación por formalización; un lote íntegro debe estar disponible *antes* del origen."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end or lag < 0:
        raise ValueError("Cortes o retardo inválidos")
    availability = df["mes_origen"].map(releases.set_index("mes_origen")["ultimo_proceso"])
    if availability.isna().any():
        raise ValueError("Hay órdenes sin lote")
    prior = df["formalizacion"].lt(start)
    ready = availability.add(pd.Timedelta(days=lag)).lt(start)
    train = df.loc[prior & ready]
    test = df.loc[df["formalizacion"].ge(start) & df["formalizacion"].lt(end)]
    if train.empty or test.empty:
        raise ValueError("Corte sin historia o sin población a evaluar")
    return train, test, {"desde": str(start.date()), "hasta_exclusivo": str(end.date()),
                         "n_ajuste": len(train), "n_evaluacion": len(test),
                         "no_disponibles_al_corte": int((prior & ~ready).sum()),
                         "ultimo_mes_de_ajuste": train["mes_origen"].max(),
                         "ultima_disponibilidad_simulada": str(availability.loc[train.index].max() + pd.Timedelta(days=lag))}


def feature_frame(frame: pd.DataFrame, cols) -> pd.DataFrame:
    """Selecciona las únicas variables admitidas; no acepta columnas nuevas en la especificación."""
    if tuple(cols) not in (FEATURES[:1], FEATURES):
        raise ValueError("Características fuera de la lista blanca")
    return frame.loc[:, list(cols)]


def model_for(cols, log):
    feature_frame(pd.DataFrame(columns=FEATURES), cols)
    pipeline = make_pipeline(
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                       min_frequency=50, max_categories=128),
        HistGradientBoostingRegressor(categorical_features=[True] * len(cols), **HGB_PARAMS),
    )
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1) if log else pipeline


def group_median(train, cases, keys, fallback):
    stat = train.groupby(keys, sort=False)["y"].agg(["median", "size"])
    stat = stat.loc[stat["size"].ge(MIN_GROUP), "median"]
    index = cases[keys[0]] if len(keys) == 1 else pd.MultiIndex.from_frame(cases[list(keys)])
    values = stat.reindex(index).to_numpy()
    return np.where(np.isnan(values), fallback, values)


def admissible_baselines(train, cases):
    median = np.full(len(cases), train["y"].median())
    family = group_median(train, cases, ["familia"], median)
    entity_family = group_median(train, cases, list(FEATURES), family)
    return dict(zip(BASELINES, (median, family, entity_family)))


def metrics(y, predicted):
    y, p = np.asarray(y, float), np.asarray(predicted, float)
    if not len(y) or y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("No se pueden puntuar predicciones vacías, incompatibles o no finitas")
    errors = p - y
    ae = abs(errors)
    score = r2_score(y, p, force_finite=False) if len(y) > 1 and np.ptp(y) else None
    return {"n": len(y), "mae_pen": float(ae.mean()), "rmse_pen": float(np.sqrt(np.mean(errors**2))),
            "medae_pen": float(np.median(ae)), "r2": float(score) if score is not None else None,
            "sesgo_pen": float(errors.mean()), "wape": float(ae.sum() / y.sum())}


def target_profile(df):
    values = df["y"]
    return {"n": len(df), "media": float(values.mean()), "total": int(df["total_centimos"].sum()) / 100,
            **dict(zip(("min", "p10", "p25", "mediana", "p75", "p90", "p95", "p99", "max"),
                       [float(v) for v in values.quantile([0, .10, .25, .50, .75, .90, .95, .99, 1])]))}


def exploration(df, meta):
    """Desarrollo sin importes de 2025. El perfil total se publica solo después de congelar."""
    dev = df.loc[df["formalizacion"].lt(FINAL[0])]
    group = lambda frame, key: {str(k): target_profile(g) for k, g in frame.groupby(key, sort=True)}
    return {"fuente_sha256": meta["fuente_sha256"], "filas_validas_total": len(df), "duplicados": 0,
            "vacios_campos_leidos": {c: 0 for c in FIELDS}, "familias_total": df["familia"].nunique(),
            "ruc_entidad_total": df["ruc_entidad"].nunique(), "ruc_proveedor_total": df["ruc_proveedor"].nunique(),
            "dmy_por_mes": meta["formato_dmy_por_mes"], "desarrollo": target_profile(dev),
            "familia_desarrollo": group(dev, "familia"), "procedimiento_desarrollo": group(dev, "procedimiento"),
            "anio_desarrollo": group(dev, dev["formalizacion"].dt.year),
            "mes_desarrollo": group(dev, "mes_origen")}


def explore(run):
    path, df, _, meta = read_orders(run)
    out = path / "montos"
    out.mkdir()
    report = exploration(df, meta)
    write_json(out / "eda_desarrollo.json", report)
    print("EDA preajuste (sin importes 2025):", report["desarrollo"], flush=True)


def predict(model, cases, cols, known, fallback):
    p = np.maximum(model.predict(feature_frame(cases, cols)), 0.)
    return np.where(cases["familia"].isin(known), p, fallback)


def conditional_diagnostic(train, cases):
    """Referencia *retrospectiva* por etiqueta observada, no predictor elegible ni input del HGB."""
    eligible = admissible_baselines(train, cases)
    conditional = group_median(train, cases, ["familia", "procedimiento"], eligible["mediana_familia"])
    return metrics(cases["y"], conditional), conditional


def descriptive_alternative(train, cases):
    """Mide la transferencia de cuartiles históricos; no es un intervalo predictivo."""
    grouped = train.groupby("familia", sort=False)["y"]
    supports = grouped.size()
    bands = grouped.quantile([.25, .75]).unstack().loc[supports.ge(MIN_GROUP)]
    by_case = bands.reindex(cases["familia"])
    valid = by_case.notna().all(axis=1).to_numpy()
    low, high = by_case.to_numpy().T
    return {"ordenes_con_referencia": int(valid.sum()), "sin_referencia": int((~valid).sum()),
            "fraccion_dentro_de_cuartiles_historicos": float(((cases["y"].to_numpy() >= low)
                                                          & (cases["y"].to_numpy() <= high))[valid].mean()),
            "anchura_mediana_pen": float(np.median((high - low)[valid])),
            "nota": "Cuartiles descriptivos de órdenes anteriores por familia, no calibrados ni operativos."}


def participation(df):
    result = {}
    for key in ("ruc_entidad", "ruc_proveedor"):
        grouped = df.groupby(key)["total_centimos"].agg(["size", "sum"])
        result[key] = {"n": len(grouped), "solo_una_orden": int(grouped["size"].eq(1).sum()),
                       "proporcion_ordenes_top10_por_volumen": float(grouped["size"].nlargest(10).sum() / len(df)),
                       "proporcion_monto_top10_por_monto": float(grouped["sum"].nlargest(10).sum() / grouped["sum"].sum())}
    return result


def pooled_scores(folds):
    return {name: metrics(np.concatenate([f["real"] for f in folds]), np.concatenate([f[name] for f in folds]))
            for name in folds[0] if name != "real"}


def slices(test, predictions, tail):
    def grouped(groups):
        rows = []
        for label, group in groups:
            result = {"grupo": str(label), "n": len(group)}
            for name, p in predictions.items():
                for key, val in metrics(group["y"], p[group.index]).items():
                    if key != "n":
                        result[f"{name}.{key}"] = val
            rows.append(result)
        return pd.DataFrame(rows)
    return {"familia": grouped(test.groupby("familia", sort=True)),
            "procedimiento": grouped(test.groupby("procedimiento", sort=True)),
            "mes": grouped(test.groupby("mes_origen", sort=True)),
            "cola": grouped(test.groupby(pd.cut(test["y"], [-np.inf, *tail, np.inf],
                                               labels=["hasta_p95", "p95_a_p99", "mayor_p99"]), observed=True))}


def plot(out: Path, test, predictions, selected, base, by_month):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real = test["y"].to_numpy()
    pred = predictions[selected]
    errors = pred - real
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    hb = ax[0].hexbin(real, pred, xscale="log", yscale="log", gridsize=55, mincnt=1, bins="log")
    lo, hi = real.min(), real.max()
    ax[0].plot([lo, hi], [lo, hi], "--", color="grey")
    fig.colorbar(hb, ax=ax[0], label="Órdenes")
    ax[0].set(xlabel="Real (S/, escala log)", ylabel="Estimado (S/, escala log)", title="Real frente a estimado")
    sym = np.sign(errors) * np.log10(1 + np.abs(errors))
    ax[1].hist(sym, bins=65)
    ax[1].axvline(0, color="grey")
    ax[1].set(xlabel="signo(error) × log10(1 + |error en S/|)", ylabel="Órdenes", title="Distribución de errores")
    for name, label in [(selected, "HGB"), (base, "Baseline fijado")]:
        ax[2].plot(by_month["grupo"], by_month[f"{name}.mae_pen"], marker="o", label=label)
    ax[2].tick_params(axis="x", rotation=75)
    ax[2].set(ylabel="MAE (S/)", title="Prueba retrospectiva 2025 por mes")
    ax[2].legend()
    fig.savefig(out / "diagnosticos_2025.png", dpi=145)
    plt.close(fig)


def experiment(run):
    path, df, releases, meta = read_orders(run)
    out = path / "montos"
    if not (out / "eda_desarrollo.json").is_file():
        raise ValueError("Ejecuta primero el análisis con --eda")
    if any(p.is_file() and p.name != "eda_desarrollo.json" for p in out.iterdir()):
        raise FileExistsError("Usa una corrida nueva; no sobrescribir evaluación ni selección")

    all_folds, audit, importance_context = [], [], None
    for start, end in zip(QUARTERS, QUARTERS[1:]):
        train, val, manifest = split_asof(df, releases, start, end)
        known = frozenset(train["familia"])
        y = val["y"].to_numpy()
        p = admissible_baselines(train, val)
        for name, (cols, log) in SPECS.items():
            model = model_for(cols, log).fit(feature_frame(train, cols), train["y"])
            p[name] = predict(model, val, cols, known, p["mediana_global"])
        d, _ = conditional_diagnostic(train, val)
        audit.append({**manifest, "metricas": {key: metrics(y, v) for key, v in p.items()},
                      "diagnostico_no_admisible": d})
        all_folds.append({"real": y, **p})
        importance_context = (train, val)
        print(f"Desarrollo {start}: {len(train)} ajuste · {len(val)} validación", flush=True)

    development = pooled_scores(all_folds)
    best = min(SPECS, key=lambda k: (development[k]["mae_pen"], len(SPECS[k][0]), k))
    comparator = min(BASELINES, key=lambda k: (development[k]["mae_pen"], k))
    cols, log = SPECS[best]
    selection = {"candidato": best, "variables": cols, "log1p": log, "baseline": comparator,
                 "parametros": HGB_PARAMS, "criterio": "MAE PEN agrupado 2024; empate menos variables y nombre",
                 "umbral_mejora": MIN_IMPROVEMENT, "rezago_sup_dias": LAG,
                 "fuente_sha256": meta["fuente_sha256"], "codigo_sha256": sha256(Path(__file__))}
    write_json(out / "seleccion_previa_2025.json", selection)
    print("Selección 2024 congelada:", best, comparator, flush=True)

    imp_train, imp_val = importance_context
    imp_model = model_for(cols, log).fit(feature_frame(imp_train, cols), imp_train["y"])
    importance_fn = lambda estimator, x, y: -metrics(
        y, predict(estimator, x, cols, frozenset(imp_train["familia"]), imp_train["y"].median())
    )["mae_pen"]
    imp = permutation_importance(imp_model, feature_frame(imp_val, cols), imp_val["y"],
                                 scoring=importance_fn, n_repeats=5, random_state=SEED)
    importance = {c: {"delta_mae_pen": float(mean), "desv": float(std)}
                  for c, mean, std in zip(cols, imp.importances_mean, imp.importances_std)}

    train, test, final_split = split_asof(df, releases, *FINAL)
    test = test.reset_index(drop=True)
    model = model_for(cols, log).fit(feature_frame(train, cols), train["y"])
    known = frozenset(train["familia"])
    seen_entity = frozenset(train["ruc_entidad"])
    p = admissible_baselines(train, test)
    p[best] = predict(model, test, cols, known, p["mediana_global"])
    scores = {name: metrics(test["y"], pred) for name, pred in p.items()}
    diag_metrics, diag_values = conditional_diagnostic(train, test)

    thresholds = [float(q) for q in train["y"].quantile([.95, .99])]
    by = slices(test, {**p, DIAG: diag_values}, thresholds)
    wins = int((by["mes"][f"{best}.mae_pen"] < by["mes"][f"{comparator}.mae_pen"]).sum())
    gain = 1 - scores[best]["mae_pen"] / scores[comparator]["mae_pen"]
    gates = {
        "mejora_al_menos_5pct_vs_baseline_fijado": gain >= MIN_IMPROVEMENT,
        "no_superado_por_otro_baseline_admisible": scores[best]["mae_pen"] <= min(scores[b]["mae_pen"] for b in BASELINES),
        "gana_al_menos_8_de_12_meses": wins >= 8,
        "disponibilidad_y_utilidad_operativa_verificadas": False,
    }
    artifact = out / "candidato_offline.joblib"
    with artifact.open("xb") as f:
        joblib.dump({"schema": 1, "estado": "candidato_offline", "pipeline": model, "seleccion": selection,
                     "familias_conocidas": sorted(known), "mediana_global": float(train["y"].median())}, f)
    loaded = joblib.load(artifact)
    np.testing.assert_allclose(p[best], predict(loaded["pipeline"], test, cols,
                                               loaded["familias_conocidas"], loaded["mediana_global"]), rtol=0, atol=1e-9)
    for group, content in by.items():
        content.to_csv(out / f"errores_{group}.csv", index=False, mode="x")
    test[["orden", "mes_origen", "familia", "procedimiento", "y"]].assign(**p).to_csv(
        out / "predicciones_2025.csv.gz", index=False, mode="x", compression={"method": "gzip", "mtime": 1})
    plot(out, test, p, best, comparator, by["mes"])
    report = {
        "seleccion": selection, "split_final": final_split, "cortes_2024": audit, "desarrollo": development,
        "prueba": scores, "diagnostico_procedimiento_no_admisible": {"2025": diag_metrics,
            "nota": "Referencia con procedimiento observado a posteriori; no participa en la elección ni en la inferencia."},
        "ganancia_mae_vs_baseline": gain, "meses_ganados": wins, "umbrales_cola_pen": thresholds,
        "explicacion": {"ventana": ["2024-10-01", "2025-01-01"], "permutacion": importance},
        "cobertura": {"familia_nueva": int((~test["familia"].isin(known)).sum()),
                      "entidad_nueva": int((~test["ruc_entidad"].isin(seen_entity)).sum()),
                      "familia_menos_30_o_nueva": int((test["familia"].map(train["familia"].value_counts()).fillna(0) < MIN_GROUP).sum())},
        "perfil_objetivo": {"total": target_profile(df), "ajuste_final": target_profile(train),
                            "prueba_2025": target_profile(test),
                            "procedimiento_2025": {k: target_profile(g) for k, g in test.groupby("procedimiento")}},
        "participacion_total": participation(df),
        "alternativa_descriptiva": descriptive_alternative(train, test),
        "aceptacion": gates, "integrado": False,
        "versiones": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                      "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
        "archivos_sha256": {p.name: sha256(p) for p in sorted(out.iterdir())},
    }
    write_json(out / "metricas.json", report)
    print("MAE 2025:", {k: m["mae_pen"] for k, m in scores.items()}, "criterios:", gates, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True)
    cli.add_argument("--eda", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=2):
        (explore if args.eda else experiment)(args.run)
