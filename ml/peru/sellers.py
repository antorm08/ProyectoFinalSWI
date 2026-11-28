"""K-Means de actividad comercial; no mide entrega, pagos ni desempeño."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .data import sha256, verified_data, write_json

FEATURES = ["n_ordenes", "monto_soles", "n_entidades", "n_familias", "meses_activos"]
FIELDS = ["orden", "ruc_proveedor", "ruc_entidad", "familia", "formalizacion", "total_centimos", "estado"]
MIN_ORDERS = 5
REFERENCE, TEST = 2024, 2025
SEED, RESAMPLES = 42, 20
MIN_SILHOUETTE, MIN_SHARE, MIN_BOOT_ARI = 0.25, 0.05, 0.75
MIN_TEMPORAL_ARI, MIN_REFIT_ARI = 0.50, 0.70


def profiles_for_year(df: pd.DataFrame, year: int, minimum: int = MIN_ORDERS,
                      without_reversed: bool = False) -> tuple[pd.DataFrame, dict]:
    selected = df.loc[df["formalizacion"].dt.year.eq(year)].copy()
    if without_reversed:
        selected = selected.loc[~selected["estado"].isin(["RESUELTA", "ORDEN DE COMPRA NULA"])]
    selected["periodo"] = selected["formalizacion"].dt.to_period("M")
    grouped = selected.groupby("ruc_proveedor", sort=True).agg(
        n_ordenes=("orden", "size"), monto_centimos=("total_centimos", "sum"),
        n_entidades=("ruc_entidad", "nunique"), n_familias=("familia", "nunique"),
        meses_activos=("periodo", "nunique"),
    )
    included = grouped.loc[grouped["n_ordenes"].ge(minimum)].copy()
    amount = int(grouped["monto_centimos"].sum())
    audit = {
        "anio": year, "min_ordenes": minimum, "ruc_observados": len(grouped), "ruc_incluidos": len(included),
        "ruc_excluidos": len(grouped) - len(included), "ordenes_observadas": len(selected),
        "ordenes_incluidas": int(included["n_ordenes"].sum()), "monto_centimos_observado": amount,
        "monto_centimos_incluido": int(included["monto_centimos"].sum()),
    }
    included["monto_soles"] = included.pop("monto_centimos") / 100
    return included[FEATURES], audit


def pipeline(k: int, seed: int = SEED) -> Pipeline:
    return Pipeline([
        ("log", FunctionTransformer(np.log1p, validate=False)),
        ("scale", StandardScaler()),
        ("km", KMeans(n_clusters=k, n_init=20, random_state=seed)),
    ])


def quality(model: Pipeline, x: pd.DataFrame, labels: np.ndarray) -> dict:
    sizes = pd.Series(labels).value_counts().sort_index()
    counts = sizes.reindex(range(model["km"].n_clusters), fill_value=0)
    transformed = model[:-1].transform(x)
    return {
        "silhouette": float(silhouette_score(transformed, labels)) if 1 < len(sizes) < len(labels) else None,
        "tamano_minimo_relativo": float(counts.min() / len(x)),
        "tamanos": {int(key): int(val) for key, val in counts.items()},
        "inercia_media_por_ruc": float(np.square(model.transform(x).min(axis=1)).mean()),
    }


def same_supplier(before: pd.DataFrame, after: pd.DataFrame, model: Pipeline) -> dict:
    """Compara ventanas independientes con los centroides de referencia congelados."""
    common = before.index.intersection(after.index)
    if len(common) < 2:
        raise ValueError("No hay suficientes proveedores comparables")
    left, right = model.predict(before.loc[common]), model.predict(after.loc[common])
    transitions = pd.crosstab(pd.Series(left, name="referencia"), pd.Series(right, name="evaluacion"))
    return {"ruc_comunes": len(common), "solo_referencia": len(before) - len(common),
            "solo_evaluacion": len(after) - len(common),
            "ari": float(adjusted_rand_score(left, right)), "proporcion_mismo_grupo": float(np.mean(left == right)),
            "transiciones": {str(a): {str(b): int(n) for b, n in row.items()} for a, row in transitions.iterrows()}}


def sweep(reference: pd.DataFrame, previous: pd.DataFrame) -> tuple[dict, dict]:
    rows, models = {}, {}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(reference), size=(RESAMPLES, len(reference)))
    for k in range(2, 9):
        model = pipeline(k).fit(reference)
        labels = model.predict(reference)
        repeats = [float(adjusted_rand_score(labels, pipeline(k, seed).fit(reference).predict(reference)))
                   for seed in (8, 23, 67)]
        bootstrap = [float(adjusted_rand_score(labels, pipeline(k).fit(reference.iloc[draw]).predict(reference)))
                     for draw in draws]
        props = quality(model, reference, labels)
        props.update(ari_reinicio_min=min(repeats), ari_bootstrap_mediana=float(np.median(bootstrap)),
                     ari_bootstrap_p10=float(np.quantile(bootstrap, 0.1)), ari_bootstrap=bootstrap,
                     referencia_2024_vs_2023=same_supplier(reference, previous, model))
        props["elegible_desarrollo"] = (
            (props["silhouette"] or 0.0) >= MIN_SILHOUETTE
            and props["tamano_minimo_relativo"] >= MIN_SHARE and props["ari_bootstrap_p10"] >= MIN_BOOT_ARI)
        rows[k] = props
        models[k] = model
        print(f"K-Means k={k}: Silhouette={props['silhouette']:.3f}, ARI bootstrap p10={props['ari_bootstrap_p10']:.3f}",
              flush=True)
    return rows, models


def describe(frame: pd.DataFrame, labels: np.ndarray) -> tuple[dict, list]:
    groups = frame.assign(grupo=labels).groupby("grupo")
    ordered = groups["n_ordenes"].median().sort_values(kind="stable").index
    names = {
        int(group): (f"{'Menor' if rank == 1 else 'Mayor'} volumen observado" if len(ordered) == 2
                     else f"Nivel {rank} de {len(ordered)} por volumen observado")
        for rank, group in enumerate(ordered, 1)
    }
    profiles = []
    for group, table in groups:
        quantiles = table[FEATURES].quantile([0.25, 0.50, 0.75])
        profiles.append({"grupo": int(group), "etiqueta": names[group], "n_ruc": len(table),
                         "ordenes": int(table["n_ordenes"].sum()), "monto_soles": round(table["monto_soles"].sum(), 2),
                         "p25": quantiles.loc[0.25].to_dict(), "mediana": quantiles.loc[0.50].to_dict(),
                         "p75": quantiles.loc[0.75].to_dict()})
    return names, profiles


def sensitivity(df: pd.DataFrame, reference: pd.DataFrame, model: Pipeline, k: int) -> dict:
    base = model.predict(reference)
    less = reference.drop(columns="monto_soles")
    labels = pipeline(k).fit(less).predict(less)
    variants = {"sin_monto_ari": float(adjusted_rand_score(base, labels))}
    for minimum, without_reversed in ((2, False), (10, False), (MIN_ORDERS, True)):
        variant, audit = profiles_for_year(df, REFERENCE, minimum, without_reversed)
        common = reference.index.intersection(variant.index)
        alternate = pipeline(k).fit(variant)
        key = "sin_resueltas_ni_nulas" if without_reversed else f"minimo_{minimum}_ordenes"
        variants[key] = {
            "ruc_comunes": len(common), "ruc_incluidos": audit["ruc_incluidos"],
            "ari": float(adjusted_rand_score(model.predict(reference.loc[common]), alternate.predict(variant.loc[common]))),
        }
    return variants


def experiment(name: str) -> dict:
    path, df, _, data_meta = verified_data(name, FIELDS)
    out = path / "kmeans"
    out.mkdir(exist_ok=False)
    data = {year: profiles_for_year(df, year) for year in (2022, 2023, REFERENCE, TEST)}
    reference, _ = data[REFERENCE]
    test, _ = data[TEST]
    sweep_results, models = sweep(reference, data[2023][0])
    eligible = [k for k, props in sweep_results.items() if props["elegible_desarrollo"]]
    k = max(eligible or sweep_results, key=lambda n: (sweep_results[n]["silhouette"], -n))
    model = models[k]
    ref_labels, test_labels = model.predict(reference), model.predict(test)
    names, ref_profiles = describe(reference, ref_labels)
    _, test_profiles = describe(test, test_labels)
    for profile in test_profiles:
        profile["etiqueta"] = names[profile["grupo"]]
    temporal = same_supplier(reference, test, model)
    refit = pipeline(k).fit(test)
    ari_refit = float(adjusted_rand_score(test_labels, refit.predict(test)))
    q_test = quality(model, test, test_labels)
    gates = {
        "elegible_en_desarrollo": bool(eligible),
        "silhouette_2025_minimo_025": (q_test["silhouette"] or 0.0) >= MIN_SILHOUETTE,
        "cada_grupo_2025_al_menos_5pct": q_test["tamano_minimo_relativo"] >= MIN_SHARE,
        "ari_refit_2025_al_menos_070": ari_refit >= MIN_REFIT_ARI,
        "ari_temporal_mismo_ruc_al_menos_050": temporal["ari"] >= MIN_TEMPORAL_ARI,
    }

    artifact = out / "candidato_2024.joblib"
    with artifact.open("xb") as stream:
        joblib.dump({"schema": 1, "anio_referencia": REFERENCE, "min_ordenes": MIN_ORDERS,
                     "features": FEATURES, "pipeline": model, "etiquetas": names}, stream)
    np.testing.assert_array_equal(joblib.load(artifact)["pipeline"].predict(test), test_labels)
    pd.concat([
        reference.assign(anio=REFERENCE, grupo=ref_labels, etiqueta=[names[i] for i in ref_labels]),
        test.assign(anio=TEST, grupo=test_labels, etiqueta=[names[i] for i in test_labels]),
    ]).to_csv(out / "asignaciones_locales.csv.gz", mode="x",
              compression={"method": "gzip", "compresslevel": 4, "mtime": 1})
    report = {
        "schema": 1, "fuente_sha256": data_meta["fuente_sha256"],
        "datos_sha256": sha256(path / "datos.json"), "codigo_sha256": sha256(Path(__file__)),
        "versiones": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "objetivo": "Perfiles de actividad por RUC y año; no miden cumplimiento ni desempeño",
        "features": FEATURES, "ventana": "año calendario por formalización", "semilla": SEED,
        "k_seleccionado": k, "min_ordenes": MIN_ORDERS, "anio_referencia": REFERENCE, "prueba_final": TEST,
        "bootstrap_replicas": RESAMPLES, "n_init": 20, "cobertura": {y: meta for y, (_, meta) in data.items()},
        "criterios_desarrollo": {"silhouette_minimo": MIN_SILHOUETTE, "fraccion_minima_grupo": MIN_SHARE,
                                "ari_bootstrap_p10_minimo": MIN_BOOT_ARI},
        "barrido": sweep_results, "perfiles_2024": ref_profiles, "perfiles_2025_centroides_fijos": test_profiles,
        "prueba": {**q_test, "ari_con_refit_en_2025": ari_refit, "estabilidad_mismo_ruc": temporal},
        "sensibilidad_2024": sensitivity(df, reference, model, k),
        "aceptacion": {"criterios": gates, "supera_criterios_operativos": all(gates.values())},
        "artefacto_recarga_verificada": True,
        "archivos_sha256": {p.name: sha256(p) for p in sorted(out.iterdir())},
    }
    write_json(out / "metricas.json", report)
    print(json.dumps({"k": k, "prueba": report["prueba"], "aceptacion": report["aceptacion"]},
                     ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    with threadpool_limits(limits=1):
        experiment(parser.parse_args().run)
