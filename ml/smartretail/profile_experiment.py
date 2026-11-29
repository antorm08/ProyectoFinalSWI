"""Experimento reproducible de clustering mixto ENAHO; solo offline."""

from collections import Counter
import math
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances

NUMERIC = ("antiguedad_meses", "personas_ocupadas", "meses_operados_12m")
CATEGORICAL = ("registro", "contabilidad", "lugar")
FEATURES = NUMERIC + CATEGORICAL


def encode(data, cfg, bounds, levels):
    blocks = {}
    for col, (lo, hi) in bounds.items():
        values = np.clip(data[col].to_numpy(dtype=float), lo, hi)
        if cfg["transformacion"] == "log" and col != "meses_operados_12m":
            values, lo, hi = np.log1p(values), float(np.log1p(lo)), float(np.log1p(hi))
        blocks[col] = ((values - lo) / (hi - lo or 1))[:, None]
    for col, categories in levels.items():
        supported = categories[:-1]
        values = data[col].where(data[col].isin(supported), "otros").to_numpy()
        blocks[col] = (values[:, None] == np.array(categories)[None, :]).astype(float) / np.sqrt(2)
    return blocks


def fit_representation(train, cfg):
    excluded = cfg.get("excluir", ())
    bounds = {col: [float(train[col].quantile(q, interpolation="nearest")) for q in cfg["percentiles"]]
              for col in NUMERIC if col not in excluded}
    levels = {col: sorted(train[col].value_counts().loc[lambda s: s.ge(cfg["min_categoria"])].index) + ["otros"]
              for col in CATEGORICAL if col not in excluded}
    blocks = encode(train, cfg, bounds, levels)
    # E||X-X'||² = 2 suma de varianzas. No dar más peso a una familia
    # por tener más columnas ni a categorías raras por estandarizar dummies.
    families = (("numerica", bounds, 1.0), ("categorica", levels, cfg["peso_categorico"]))
    scales = {}
    for _, keys, weight in families:
        spread = sum(float(blocks[k].var(axis=0).sum()) for k in keys)
        scales.update({k: (math.sqrt(weight / spread) if spread > 1e-10 else 0.) for k in keys})
    return {"configuracion": cfg, "limites": bounds, "niveles": levels, "escalas": scales}


def transform(data, rep):
    blocks = encode(data, rep["configuracion"], rep["limites"], rep["niveles"])
    return np.hstack([values * rep["escalas"][col] for col, values in blocks.items()])


def rule_labels(data):
    fixed = data.lugar.isin(["6", "7", "8", "9", "10"])
    return np.select([data.registro.isin(["1", "2"]), fixed], [0, 1], default=2)


def kmeans(x, k, seed):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)


def means(x, labels, k):
    return np.vstack([x[labels == i].mean(axis=0) for i in range(k)])


def assign(x, centroids):
    return cdist(x, centroids, metric="sqeuclidean").argmin(axis=1)


def metric(x, labels, distances, elapsed):
    _, counts = np.unique(labels, return_counts=True)
    if len(counts) < 2 or len(counts) == len(x):
        raise ValueError("La partición no tiene entre 2 y n−1 grupos.")
    return {"silhouette": float(silhouette_score(distances, labels, metric="precomputed")),
            "davies_bouldin": float(davies_bouldin_score(x, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(x, labels)),
            "n_por_grupo": counts.tolist(), "proporcion_por_grupo": (counts / len(x)).tolist(),
            "segundos_ajuste": float(elapsed)}


def distance_matrix(x):
    out = euclidean_distances(x)
    np.fill_diagonal(out, 0.)
    return out


def group_resamples(data, cfg):
    groups = list(data.groupby("grupo", sort=True).indices.values())
    rng = np.random.default_rng(cfg["semilla"])
    for _ in range(cfg["replicas"]):
        yield np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])


def amount_stats(values):
    return {"mediana": float(np.median(values)), "min": float(np.min(values)), "max": float(np.max(values)),
            "p10": float(np.quantile(values, .1)), "p90": float(np.quantile(values, .9)), "n": len(values)}


def descriptors(frame, partition, cfg):
    counts = []
    for i in np.unique(partition):
        own, others = frame.loc[partition == i], frame.loc[partition != i]
        numeric = sum(abs(own[c].median() - others[c].median()) >= cfg["delta_numerico"][c] for c in NUMERIC)
        categorical = 0
        for c in CATEGORICAL:
            own_prior = own[c].value_counts(normalize=True)
            other_prior = others[c].value_counts(normalize=True)
            categorical += bool(own_prior.sub(other_prior, fill_value=0).abs().ge(cfg["delta_categoria"]).any())
        counts.append(int(numeric + categorical))
    return counts


def refit_all(x, ks, seed):
    started = perf_counter()
    tree = linkage(x, method="ward")
    ward = cut_tree(tree, n_clusters=ks)
    ward_time = perf_counter() - started
    labels = {("ward", k): (ward[:, i], ward_time) for i, k in enumerate(ks)}
    for k in ks:
        started = perf_counter()
        labels["kmeans", k] = (kmeans(x, k, seed), perf_counter() - started)
    return labels


def fit_one(x, method, k, seed):
    if method == "kmeans":
        return kmeans(x, k, seed)
    return cut_tree(linkage(x, method="ward"), n_clusters=[k])[:, 0]


def experiment(train, retrospective, protocol):
    cfg, ks, seeds = protocol["base"], protocol["k_evaluados"], protocol["semillas"]
    criteria = protocol["criterios"]
    base_rep = fit_representation(train, cfg)
    x = transform(train, base_rep)
    start = perf_counter()
    rules = rule_labels(train)
    elapsed = perf_counter() - start
    partitions = refit_all(x, ks, seeds[0])
    distances = distance_matrix(x)
    baseline = {"algoritmo": "reglas", "k": len(np.unique(rules)), **metric(x, rules, distances, elapsed)}
    rows, boot, varied = {}, {}, {}
    for (method, k), (labels, duration) in partitions.items():
        seeds_ari = [adjusted_rand_score(labels, kmeans(x, k, seed)) for seed in seeds[1:]] if method == "kmeans" else None
        rows[method, k] = {"algoritmo": method, "k": k, **metric(x, labels, distances, duration),
                           "semillas_ari": amount_stats(seeds_ari) if seeds_ari else None,
                           "rasgos_por_grupo": descriptors(train, labels, criteria),
                           "ari_vs_reglas": float(adjusted_rand_score(rules, labels)),
                           "ari_fidelidad_centroides": float(adjusted_rand_score(labels, assign(x, means(x, labels, k))))}
        boot[method, k], varied[method, k] = [], {}
    del distances
    for indices in group_resamples(train, protocol["bootstrap"]):
        sampled = train.iloc[indices]
        rep = fit_representation(sampled, cfg)
        sample_x, anchor_x = transform(sampled, rep), transform(train, rep)
        for key, (labels, _) in refit_all(sample_x, ks, seeds[0]).items():
            predicted = assign(anchor_x, means(sample_x, labels, key[1]))
            boot[key].append(adjusted_rand_score(partitions[key][0], predicted))
    for variation in protocol["sensibilidades"]:
        rep = fit_representation(train, {**cfg, **{k: v for k, v in variation.items() if k != "id"}})
        varied_x = transform(train, rep)
        for key, (labels, _) in refit_all(varied_x, ks, seeds[0]).items():
            varied[key][variation["id"]] = float(adjusted_rand_score(partitions[key][0], labels))
    eligible = []
    for key, row in rows.items():
        sensitivity = varied[key]
        sensitivity_family = [v for key_, v in sensitivity.items() if key_ not in ("sin_gestion", "sin_lugar")]
        med = float(np.median(sensitivity_family))
        boot_stats = amount_stats(boot[key])
        reasons = []
        if min(row["n_por_grupo"]) < protocol["privacidad"]["min_perfil"] or min(row["proporcion_por_grupo"]) < criteria["fraccion_min"]:
            reasons.append("grupo_pequeno")
        if row["silhouette"] < criteria["silhouette_min"]:
            reasons.append("separacion_debil")
        if min(row["rasgos_por_grupo"]) < criteria["rasgos_min"]:
            reasons.append("rasgos_insuficientes")
        if boot_stats["mediana"] < criteria["ari_mediana_min"] or (row["semillas_ari"] and row["semillas_ari"]["mediana"] < criteria["ari_mediana_min"]):
            reasons.append("inestabilidad")
        if med < criteria["sensibilidad_min"]:
            reasons.append("sensible_a_representacion")
        if key[0] == "ward" and row["ari_fidelidad_centroides"] < criteria["ari_ward_asignacion_min"]:
            reasons.append("regla_transferencia_no_fiel")
        row.update(bootstrap_ari=boot_stats, sensibilidad_ari=sensitivity, sensibilidad_mediana=med, rechazos=reasons)
        if not reasons:
            eligible.append(key)
    best_stability = max((rows[key]["bootstrap_ari"]["mediana"] for key in eligible), default=0.)
    best = min((key for key in eligible if rows[key]["bootstrap_ari"]["mediana"] >= best_stability - criteria["margen_estabilidad"]),
               key=lambda key: (key[1], -rows[key]["bootstrap_ari"]["mediana"], -rows[key]["silhouette"], key[0]), default=None)
    result = {"baseline": baseline, "candidatos": list(rows.values()), "seleccion": rows.get(best)}
    if best is None:
        return result, None
    k = best[1]
    labels = partitions[best][0]
    centers = means(x, labels, k)
    start = perf_counter()
    test_x = transform(retrospective, base_rep)
    transfer = assign(test_x, centers)
    transfer_time = perf_counter() - start
    start = perf_counter()
    test_fit = fit_one(test_x, best[0], k, seeds[0])
    refit_time = perf_counter() - start
    distances = distance_matrix(test_x)
    if len(np.unique(transfer)) < 2 or min(np.bincount(transfer, minlength=k)) < protocol["privacidad"]["min_perfil"]:
        result["bloqueo_transferencia"] = "Tamaño mínimo insuficiente en 2025."
        return result, None
    result["transferencia"] = {"ari_reajuste": float(adjusted_rand_score(transfer, test_fit)),
                               "metricas": metric(test_x, transfer, distances, transfer_time),
                               "segundos_reajuste": refit_time,
                               "modo": "retrospectiva_mismas_filas_2025"}
    return result, (base_rep, x, labels, centers, test_x, transfer)
