"""Exporta perfiles, métricas y centroides agregados; no exporta filas ENAHO."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from app.services.smartretail.sales import CODES
from ml.smartretail.enaho import prepare
from ml.smartretail.profile_experiment import FEATURES, NUMERIC, experiment
from ml.smartretail.verify_sources import MANIFEST

PROTOCOL = MANIFEST.with_name("profiles_protocol.json")
WARNINGS = [
    "Perfiles descriptivos de la muestra, no tipos naturales ni calificaciones de negocios.",
    "ENAHO 2025 ya se exploró y la transferencia es retrospectiva; no demuestra estabilidad longitudinal.",
    "No usar para crédito, sanciones, riesgo, supervivencia ni inferencia causal.",
    "PCA muestra centroides agregados; las distancias en dos dimensiones solo aproximan el espacio del modelo.",
    "Ponderar con factora07 es un contraste descriptivo, no una estimación del universo de negocios.",
]


def suppress_partition_counts(counts, minimum):
    suppressed = {i for i, n in enumerate(counts) if 0 < n < minimum}
    if suppressed:
        visible = sorted((n, i) for i, n in enumerate(counts) if i not in suppressed and n > 0)
        while visible and (len(suppressed) < 2 or sum(counts[i] for i in suppressed) < minimum):
            _, other = visible.pop(0)
            suppressed.add(other)
    return suppressed


def distribution(series, labels, minimum):
    # Incorporar no observados al denominador y suprimirlos si no pasan el mínimo.
    counts = series.fillna("no_observado").value_counts()
    items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    suppressed = suppress_partition_counts([int(n) for _, n in items], minimum)
    return {"celdas": [{"codigo": str(key), "etiqueta": labels.get(key, "No observado" if key == "no_observado" else str(key)),
                        "n": int(n), "proporcion": float(n / len(series))}
                       for i, (key, n) in enumerate(items) if i not in suppressed],
            "suprimidas": bool(suppressed)}


def dominant(distribution_):
    cells = distribution_["celdas"]
    return cells[0]["etiqueta"] if cells and cells[0]["proporcion"] >= 0.5 else "Sin mayoría visible"


def profile(frame, id_, projection, minimum, labels):
    n = len(frame)
    distributions = {field: distribution(frame[field], names, minimum) for field, names in labels.items()}
    registered = int(frame.registro.isin(["1", "2"]).sum())
    # No permitir que el total registrado revele un subtipo en combinación con
    # la tabla de registro si quedó una categoría visible y otra suprimida.
    registry = distributions["registro"]
    possible_difference = registry["suprimidas"] and any(c["codigo"] in ("1", "2") for c in registry["celdas"])
    registered_share = registered / n if registered >= minimum and n - registered >= minimum and not possible_difference else None
    sales = frame.e17t.dropna()
    return {"id": id_, "nombre": "", "n": n, "proporcion": 0.0, "proporcion_ponderada": None,
            "medianas": {col: float(frame[col].median()) for col in NUMERIC},
            "registro_proporcion": registered_share,
            "ventas_mediana_pen": float(sales.median()) if len(sales) >= minimum else None,
            "lugar_mayoritario": dominant(distributions["lugar"]),
            "contabilidad_mayoritaria": dominant(distributions["contabilidad"]),
            "distribuciones": distributions, "pca1": round(float(projection[0]), 3), "pca2": round(float(projection[1]), 3)}


def cohorts(data, learned, classes, protocol, report, counts):
    _, train_x, train_labels, _, test_x, test_labels = learned
    pca = PCA(n_components=2, svd_solver="full").fit(train_x)
    names = {"lugar": CODES["lugar"], "contabilidad": CODES["contabilidad"], "registro": CODES["registro"],
             "actividad": {key[:3]: f"CIIU {key[:3]}" for key in classes}, "departamento": CODES["departamento"]}
    train = data[2024].assign(actividad=data[2024].ciiu4.str[:3])
    test = data[2025].assign(actividad=data[2025].ciiu4.str[:3])
    order = sorted(range(report["seleccion"]["k"]), key=lambda i: (-int((train_labels == i).sum()), i))
    labels_2024 = {}
    public = {}
    for year, frame, matrix, allocation in ((2024, train, train_x, train_labels), (2025, test, test_x, test_labels)):
        published = []
        joined_weight = float(frame.peso.sum())
        complete_weights = frame.peso.notna().all() and joined_weight > 0
        for j, original_id in enumerate(order, 1):
            mask = allocation == original_id
            group = frame.loc[mask]
            pca_center = pca.transform(matrix[mask].mean(axis=0, keepdims=True))[0]
            p = profile(group, f"P{j}", pca_center, protocol["privacidad"]["min_celda"], names)
            p["proporcion"] = len(group) / len(frame)
            p["proporcion_ponderada"] = float(group.peso.sum() / joined_weight) if complete_weights else None
            if year == 2024:
                work = ("Operación todo el año" if p["medianas"]["meses_operados_12m"] == 12
                        else "Operación parte del año")
                people = "una persona típica" if p["medianas"]["personas_ocupadas"] == 1 else "más de una persona típica"
                labels_2024[p["id"]] = f"{work} · {people}"
            p["nombre"] = labels_2024[p["id"]]
            published.append(p)
        public[str(year)] = {"cohorte": year, "n_incluidos": len(frame),
                             "n_excluidos": counts[year]["minorista"] - len(frame),
                             "k": report["seleccion"]["k"], "metodo": report["seleccion"]["algoritmo"],
                             "perfiles": published, "varianza_pca": pca.explained_variance_ratio_.tolist(),
                             "evaluacion": {"silhouette": (report["seleccion"] if year == 2024 else report["transferencia"]["metricas"])["silhouette"],
                                            "ari_estabilidad": report["seleccion"]["bootstrap_ari"]["mediana"],
                                            "ari_transferencia": report["transferencia"]["ari_reajuste"] if year == 2025 else None}}
    return public, order, pca


def safe_comparison(report, minimum):
    def safe(row):
        counts = row["n_por_grupo"]
        invisible = suppress_partition_counts(counts, minimum)
        return {**row, "n_por_grupo": [None if i in invisible else n for i, n in enumerate(counts)],
                "proporcion_por_grupo": [None if i in invisible else p for i, p in enumerate(row["proporcion_por_grupo"])]}
    return {"baseline": safe(report["baseline"]), "candidatos": [safe(row) for row in report["candidatos"]],
            "seleccion": safe(report["seleccion"]) if report["seleccion"] else None,
            "transferencia": {**report["transferencia"], "metricas": safe(report["transferencia"]["metricas"])}
            if "transferencia" in report else None,
            "bloqueo_transferencia": report.get("bloqueo_transferencia")}


def dump(path, payload):
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def build(root, output):
    proto = PROTOCOL.read_bytes()
    protocol = json.loads(proto)
    data, counts, classes, sources = prepare(root, require_sales=False)
    report, trained = experiment(data[2024], data[2025], protocol)
    versions = {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")}
    meta = {"version": 1, "snapshot_id": protocol["version"], "fuente": "INEI · ENAHO",
            "fuentes_sha256": sources, "fecha_cobertura": [2024, 2025],
            "protocolo_sha256": hashlib.sha256(proto).hexdigest(), "versiones": {"python": platform.python_version(), **versions},
            "conteos": counts, "variables": list(FEATURES), "advertencias": WARNINGS,
            "estado": "disponible" if trained is not None else "sin_configuracion_aprobada",
            "evaluacion": safe_comparison(report, protocol["privacidad"]["min_celda"])}
    output.mkdir(parents=True)
    # Este JSON de modelo es local; los coeficientes sin proyección no se sirven.
    model_hash = None
    if trained is not None:
        public, order, pca = cohorts(data, trained, classes, protocol, report, counts)
        rep, _, _, centers, _, _ = trained
        model_hash = dump(output / "modelo.json", {
            "version": 1, "snapshot_id": protocol["version"], "algoritmo": report["seleccion"]["algoritmo"],
            "k": report["seleccion"]["k"], "pipeline": rep, "centroides_2024": centers[order].tolist(),
            "pca": {"media": pca.mean_.tolist(), "componentes": pca.components_.tolist()},
            "sin_asignacion_individual": True, "protocolo": protocol,
        })
    else:
        public = {}
    digest = dump(output / "perfiles.json", {**meta, "cohortes": public})
    dump(output / "manifest.json", {"version": 1, "perfiles_sha256": digest, "modelo_sha256": model_hash})
    print(json.dumps({"conteos": counts, "seleccion": report["seleccion"],
                      "estado": meta["estado"], "perfiles_sha256": digest}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        build(args.root, args.output)


if __name__ == "__main__":
    main()
