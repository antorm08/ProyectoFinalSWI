"""Comparación congelada y exportación CPU de clasificación de frescos."""

import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
from time import perf_counter
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torchvision.models import mobilenet_v2

from app.services.smartretail.fresh_input import MEAN, SIZE, STD, TAXONOMY, decode, resize, tensor_array
from ml.smartretail.grocery import REVISION, audit, verify
from ml.smartretail.verify_sources import MANIFEST

PROTOCOL = MANIFEST.with_name("vision_protocol.json")
METHODS = ("mayoria", "color_logistica", "mobilenet_congelada", "mobilenet_parcial")
CLASSES = list(range(len(TAXONOMY)))


class ImageClassifier(nn.Module):
    def __init__(self, prefix, tail, head):
        super().__init__()
        self.prefix, self.tail, self.head = prefix, tail, head

    def forward(self, x):
        return self.head(self.tail(self.prefix(x)).mean(dim=(2, 3)))


def color_features(rgb, bins):
    pixels = np.asarray(resize(rgb), dtype=np.float32) / 255
    h, w, _ = pixels.shape
    tiles = (pixels, pixels[:h//2, :w//2], pixels[:h//2, w//2:], pixels[h//2:, :w//2], pixels[h//2:, w//2:])
    features = []
    for tile in tiles:
        rgb_flat = tile.reshape(-1, 3)
        features.extend(rgb_flat.mean(0))
        features.extend(rgb_flat.std(0))
        for ch in rgb_flat.T:
            features.extend(np.histogram(ch, bins=bins, range=(0, 1))[0] / len(ch))
    return np.asarray(features)


def classify_metrics(y, pred):
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    return dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                precision_macro=float(precision.mean()), recall_macro=float(recall.mean()), f1_macro=float(f1.mean()),
                por_clase=[dict(clase_id=TAXONOMY[i][2], precision=float(precision[i]), recall=float(recall[i]),
                                f1=float(f1[i]), soporte=int(support[i])) for i in CLASSES],
                confusion=confusion_matrix(y, pred, labels=CLASSES).tolist())


def review_metrics(probabilities, y, threshold):
    accepted = (np.zeros(len(y), dtype=bool) if threshold is None else probabilities.max(1) >= threshold)
    n = int(accepted.sum())
    return dict(umbral=threshold, n=n, total=len(y), cobertura=n / len(y),
                accuracy_aceptadas=float((probabilities.argmax(1)[accepted] == y[accepted]).mean()) if n else None)


def select_threshold(scores, y, criteria):
    points = [review_metrics(scores, y, float(v)) for v in sorted(set(scores.max(1)))]
    candidates = [row for row in points if row["cobertura"] >= criteria["min_val_coverage"]
                  and row["accuracy_aceptadas"] is not None and row["accuracy_aceptadas"] >= criteria["min_val_accuracy_accepted"]]
    return max(candidates, key=lambda r: (r["cobertura"], r["umbral"]))["umbral"] if candidates else None


def choose_models(rows, gate):
    def eligible(method):
        v = rows[method]
        return (v["f1_macro"] >= gate["min_macro_f1"]
                and min(r["recall"] for r in v["por_clase"]) >= gate["min_recall"]
                and v["f1_macro"] - rows["color_logistica"]["f1_macro"] >= gate["min_improvement_over_color"])
    frozen, partial = METHODS[2:]
    if eligible(frozen) and (not eligible(partial) or rows[partial]["f1_macro"] - rows[frozen]["f1_macro"] < gate["simplicity_margin"]):
        return frozen
    return partial if eligible(partial) else None


def vectorize_split(archive, rows, stem, protocol, augment=False, colors=True):
    all_features, all_y, histograms = [], [], []
    batch_size = protocol["batch"]
    with torch.no_grad():
        for index in range(0, len(rows), batch_size):
            batch = rows[index:index + batch_size]
            images = [decode(archive.read(entry.path))[0] for entry in batch]
            xx = torch.from_numpy(np.stack([tensor_array(x) for x in images]))
            if colors:
                histograms.extend(color_features(rgb, protocol["logistic"]["bins_rgb"]) for rgb in images)
            y = [entry.y for entry in batch]
            if augment:
                xx = torch.cat([xx, torch.flip(xx, dims=[-1])])
                y += y
            all_features.append(stem(xx))
            all_y.extend(y)
    return torch.cat(all_features), torch.tensor(all_y), np.asarray(histograms)


def batches(y, bs, rng):
    return torch.randperm(len(y), generator=rng).split(bs)


def trained_heads(stem, initial_tail, x, y, seed, protocol):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    tail = deepcopy(initial_tail).eval()
    with torch.no_grad():
        frozen = torch.cat([tail(xb).mean((2, 3)) for xb in x.split(protocol["batch"])])
    head = nn.Linear(frozen.shape[1], len(TAXONOMY))
    optimize = torch.optim.AdamW(head.parameters(), lr=protocol["frozen"]["lr"])
    loss = nn.CrossEntropyLoss(weight=(y.bincount().float().mean() / y.bincount().float()).sqrt())
    for _ in range(protocol["frozen"]["epochs"]):
        for ix in batches(y, protocol["batch"], rng):
            optimize.zero_grad()
            loss(head(frozen[ix]), y[ix]).backward()
            optimize.step()
    fixed = ImageClassifier(stem, deepcopy(tail), deepcopy(head)).eval()
    optimize = torch.optim.AdamW([*tail.parameters(), *head.parameters()], lr=protocol["partial"]["lr"])
    for _ in range(protocol["partial"]["epochs"]):
        for ix in batches(y, protocol["batch"], rng):
            optimize.zero_grad()
            pooled = tail(x[ix]).mean((2, 3))  # BN fijado en modo eval; se afinan parámetros de cola y cabeza.
            loss(head(pooled), y[ix]).backward()
            optimize.step()
    return {METHODS[2]: fixed, METHODS[3]: ImageClassifier(stem, tail, head).eval()}


def mobile_scores(model, embeddings, bs):
    with torch.inference_mode():
        logits = torch.cat([model.head(model.tail(x).mean((2, 3))) for x in embeddings.split(bs)])
    return logits.softmax(dim=1).numpy()


def elapsed(fn, warmups=10, n=50):
    for _ in range(warmups):
        fn()
    samples = []
    for _ in range(n):
        t = perf_counter()
        fn()
        samples.append((perf_counter() - t) * 1000)
    return dict(p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)), n=n, warmup=warmups)


def to_script(model):
    raw = BytesIO()
    torch.jit.save(torch.jit.freeze(torch.jit.script(model.eval())), raw)
    payload = raw.getvalue()
    return payload, torch.jit.load(BytesIO(payload), map_location="cpu").eval()


def checked_eval(archive, original, portable, rows, cached, bs):
    differences = []
    with torch.inference_mode():
        for i in range(0, len(rows), bs):
            rgb = [decode(archive.read(e.path))[0] for e in rows[i:i+bs]]
            x = torch.from_numpy(np.stack([tensor_array(im) for im in rgb]))
            actual = portable(x)
            expected = original(x)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(actual.softmax(1), torch.from_numpy(cached[i:i+bs]), atol=1e-4, rtol=1e-4)
            differences.append(float((actual - expected).abs().max()))
    return max(differences)


def run(root, output, protocol_raw):
    protocol = json.loads(protocol_raw)
    torch.set_num_threads(protocol["threads"])
    torch.use_deterministic_algorithms(True)
    if protocol["size"] != SIZE:
        raise ValueError("Tamaño incompatible con el preprocesador de inferencia.")
    sources = verify(root)
    zip_src = sources["grocery-natural-fc80ba9"]
    weight_src = sources["mobilenet-v2-inicializacion"]
    backbone = mobilenet_v2(weights=None)
    weights = (root / weight_src.file).read_bytes()
    if hashlib.sha256(weights).hexdigest() != weight_src.sha256:
        raise ValueError("Huella de pesos incompatible.")
    backbone.load_state_dict(torch.load(BytesIO(weights), map_location="cpu", weights_only=True))
    stem = backbone.features[:-protocol["partial"]["tail_blocks"]].eval().requires_grad_(False)
    tail = backbone.features[-protocol["partial"]["tail_blocks"]:].eval()
    with ZipFile(root / zip_src.file) as archive:
        rows, data_audit = audit(archive, protocol)
        active = {s: [e for e in subset if e.y is not None] for s, subset in rows.items()}
        print("Auditoría:", {k: v for k, v in data_audit.items() if k != "resoluciones"}, flush=True)
        x, y, color_train = vectorize_split(archive, active["train"], stem, protocol, augment=True)
        xv, yv, color_val = vectorize_split(archive, active["val"], stem, protocol)
        majority = int(y.bincount().argmax())
        logistic = make_pipeline(StandardScaler(), LogisticRegression(C=protocol["logistic"]["C"], max_iter=1000,
                                                                       class_weight="balanced", random_state=protocol["seed"]))
        logistic.fit(color_train, [entry.y for entry in active["train"]])
        candidates = trained_heads(stem, tail, x, y, protocol["seed"], protocol)
        val_scores = {method: mobile_scores(model, xv, protocol["batch"]) for method, model in candidates.items()}
        valid = {METHODS[0]: classify_metrics(yv.numpy(), np.full(len(yv), majority)),
                 METHODS[1]: classify_metrics(yv.numpy(), logistic.predict(color_val)),
                 **{m: classify_metrics(yv.numpy(), s.argmax(1)) for m, s in val_scores.items()}}
        chosen = choose_models(valid, protocol["gate"])
        print("Validación F1 macro:", {m: v["f1_macro"] for m, v in valid.items()}, "elección:", chosen, flush=True)
        if chosen is None:
            raise ValueError("Ningún modelo supera la compuerta de validación; no se publica artefacto.")
        threshold = select_threshold(val_scores[chosen], yv.numpy(), protocol["review"])
        stability = {m: [valid[m]["f1_macro"]] for m in candidates}
        for seed in protocol["stability_seeds"]:
            for m, model in trained_heads(stem, tail, x, y, seed, protocol).items():
                stability[m].append(classify_metrics(yv.numpy(), mobile_scores(model, xv, protocol["batch"]).argmax(1))["f1_macro"])
        # Selección, hipótesis, semillas y umbral ya fijados: recién se mide test.
        xt, yt, color_test = vectorize_split(archive, active["test"], stem, protocol)
        test_scores = {m: mobile_scores(model, xt, protocol["batch"]) for m, model in candidates.items()}
        test = {METHODS[0]: classify_metrics(yt.numpy(), np.full(len(yt), majority)),
                METHODS[1]: classify_metrics(yt.numpy(), logistic.predict(color_test)),
                **{m: classify_metrics(yt.numpy(), scores.argmax(1)) for m, scores in test_scores.items()}}
        example = archive.read(active["val"][0].path)
        rgb = decode(example)[0]
        tensor = torch.from_numpy(tensor_array(rgb))[None]
        logistic_bytes = BytesIO()
        joblib.dump(logistic, logistic_bytes)
        performance = {
            METHODS[0]: {**elapsed(lambda: majority), "bytes": len(str(majority).encode())},
            METHODS[1]: {**elapsed(lambda: logistic.predict([color_features(rgb, protocol["logistic"]["bins_rgb"])])),
                         "bytes": len(logistic_bytes.getvalue())},
        }
        state, exported = {}, {}
        for m, model in candidates.items():
            state[m], exported[m] = to_script(model)
            with torch.inference_mode():
                performance[m] = {**elapsed(lambda: exported[m](tensor)), "bytes": len(state[m])}
        max_diff = checked_eval(archive, candidates[chosen], exported[chosen], active["test"], test_scores[chosen], protocol["batch"])
        with torch.inference_mode():
            end_to_end = elapsed(lambda: exported[chosen](torch.from_numpy(tensor_array(decode(example)[0]))[None]).softmax(1))
        outside = [e for e in rows["val"] if e.y is None]
        with torch.inference_mode():
            outside_scores = torch.cat([
                exported[chosen](torch.from_numpy(np.stack([tensor_array(decode(archive.read(e.path))[0])
                                                              for e in outside[i:i+protocol["batch"]]]))).softmax(1)
                for i in range(0, len(outside), protocol["batch"])
            ]).max(1).values.numpy()
        outside_accepted = int((outside_scores >= threshold).sum()) if threshold is not None else 0
    sha = hashlib.sha256(state[chosen]).hexdigest()
    report = dict(
        version=1, taxonomia_version=protocol["version"], modelo=chosen, modelo_sha256=sha,
        categorias=[dict(clase_id=slug, etiqueta_es=es, original=en, coarse_id=id_) for id_, en, slug, es in TAXONOMY],
        entrada=dict(size=SIZE, mean=MEAN, std=STD, resize="pad_bilinear_rgb128_exif"),
        dataset=dict(nombre="Grocery Store Dataset", url=f"https://github.com/marcusklasson/GroceryStoreDataset/tree/{REVISION}",
                     revision=REVISION, sha256=zip_src.sha256, auditoria=data_audit,
                     terminos="Repositorio MIT, citar Klasson et al.; no redistribuir imágenes icónicas ni fotos en esta entrega."),
        inicializacion=dict(nombre="MobileNet_V2_Weights.IMAGENET1K_V2", sha256=weight_src.sha256,
                             url="https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth"),
        validacion=valid, prueba_revisitada=test, revision=dict(umbral=threshold,
            validacion=review_metrics(val_scores[chosen], yv.numpy(), threshold),
            prueba_revisitada=review_metrics(test_scores[chosen], yt.numpy(), threshold),
            fuera_taxonomia_val=dict(n=len(outside), aceptadas=outside_accepted),
            curva=[dict(val=review_metrics(val_scores[chosen], yv.numpy(), t),
                        test=review_metrics(test_scores[chosen], yt.numpy(), t)) for t in (0.0, 0.5, 0.7, 0.9, 0.97)]),
        rendimiento=dict(operaciones=performance, extremo_a_extremo=end_to_end, hilos=protocol["threads"],
                         cpu=platform.processor(), plataforma=platform.platform(), tamano_tensor=SIZE),
        paridad_max_error_logits=max_diff, estabilidad_f1_macro=stability, protocolo=protocol,
        protocolo_sha256=hashlib.sha256(protocol_raw).hexdigest(),
        versiones={p: version(p) for p in ("torch", "torchvision", "numpy", "pillow", "scikit-learn")},
        advertencias=["Puntuaciones softmax sin calibrar. Un valor alto no descarta objetos fuera del conjunto.",
                      "Dataset internacional; validación externa con fotografías peruanas pendiente.",
                      "Sugerencias de categoría, no SKU, marcas, variedad, calidad, maduración, precio, peso ni seguridad alimentaria."])
    output.mkdir(parents=True)
    (output / "modelo.pt").write_bytes(state[chosen])
    raw = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    (output / "evaluacion.json").write_bytes(raw)
    (output / "manifest.json").write_text(json.dumps(dict(version=1, reporte_sha256=hashlib.sha256(raw).hexdigest(),
                                                           modelo_sha256=sha), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"modelo": chosen, "umbral": threshold,
                      "validacion": {k: v["f1_macro"] for k, v in valid.items()},
                      "test_revisitado": {k: v["f1_macro"] for k, v in test.items()}, "sha256": sha}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output debe ser un directorio nuevo")
    with threadpool_limits(limits=4):
        run(args.root, args.output, PROTOCOL.read_bytes())


if __name__ == "__main__":
    main()
