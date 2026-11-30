import hashlib
import json
import os
from pathlib import Path
import sys
from io import BytesIO
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.main import app
from app.services.smartretail import fresh
from app.services.smartretail.fresh_input import MEAN, STD, ImageError, decode, tensor_array
from ml.smartretail import grocery

BASE = "/api/smartretail/v1/catalogo"
SOURCES = os.getenv("SMARTRETAIL_GROCERY_ROOT")
LOCAL = fresh.DIRECTORY
INSTALLED = (LOCAL / "manifest.json").is_file()
PROTOCOL = json.loads((ROOT / "docs/smartretail/vision_protocol.json").read_bytes())


def image_bytes(img, fmt="PNG", **options):
    buf = BytesIO()
    img.save(buf, fmt, **options)
    return buf.getvalue()


def tiny():
    return image_bytes(Image.new("RGB", (20, 30), (30, 40, 50)))


class FreshInputTest(unittest.TestCase):
    def test_rgb_alpha_and_tensor_normalization(self):
        rgb, original = decode(image_bytes(Image.new("RGBA", (20, 40), (0, 255, 0, 0))))
        self.assertEqual(original[0], "RGBA")
        self.assertEqual(rgb.getpixel((2, 2)), (128, 128, 128))
        self.assertEqual(tensor_array(rgb).shape, (3, 160, 160))
        self.assertEqual(tensor_array(rgb).dtype, np.float32)
        np.testing.assert_allclose(tensor_array(rgb)[:, 80, 80], (128 / 255 - np.array(MEAN)) / STD,
                                   atol=1e-6)
        np.testing.assert_array_equal(tensor_array(rgb), tensor_array(rgb))

    def test_exif_rotate_and_real_format(self):
        exif = Image.Exif()
        exif[274] = 6
        rotated, _ = decode(image_bytes(Image.new("RGB", (48, 32)), fmt="JPEG", exif=exif))
        self.assertEqual(rotated.size, (32, 48))
        with self.assertRaisesRegex(ImageError, "JPEG y PNG"):
            decode(image_bytes(Image.new("RGB", (32, 32)), "GIF"))
        with self.assertRaisesRegex(ImageError, "corrupta"):
            decode(tiny()[:30])
        with self.assertRaisesRegex(ImageError, "megapíxeles"):
            decode(image_bytes(Image.new("1", (5000, 4001))))

    def test_threshold_boundary_and_review_always(self):
        self.assertEqual(fresh.review_state(.65, .8), ("revisar", "puntuacion_insuficiente"))
        self.assertEqual(fresh.review_state(.8, .8), ("sugerencia", None))
        self.assertEqual(fresh.review_state(.99, None), ("revisar", "revision_siempre"))


class DatasetTest(unittest.TestCase):
    @unittest.skipUnless(SOURCES, "requiere Grocery Store Dataset y pesos originales")
    def test_official_zip_decoding_labels_and_disjointness(self):
        root = Path(SOURCES)
        verified = grocery.verify(root)
        self.assertEqual(verified["grocery-natural-fc80ba9"].sha256,
                         "13e7c675ce247c1769d873a622420c5405ac7da8b71510adbd994460f474fd84")
        with ZipFile(root / "grocery.zip") as z:
            rows, summary = grocery.audit(z, PROTOCOL)
        self.assertEqual(summary["oficial"], dict(train=2640, val=296, test=2485))
        sets = [{row.path for row in rows[s]} for s in grocery.SPLITS]
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
        for subset in rows.values():
            self.assertFalse([e for e in subset if e.y is not None and e.fine in (14, 75)])
        self.assertEqual(summary["por_clase"]["val"], [22, 15, 5, 5, 5, 15, 5, 8])
        self.assertEqual(summary["exactos"], {})

    def test_metric_and_export_for_cpu_pair(self):
        import torch
        from ml.smartretail.vision_train import classify_metrics, review_metrics, select_threshold, to_script

        labels = np.arange(8)
        m = classify_metrics(labels, labels[::-1])
        self.assertEqual((m["accuracy"], m["f1_macro"]), (0, 0))
        self.assertEqual(np.array(m["confusion"]).trace(), 0)
        ranks = np.eye(8) * .9 + .1 / 8
        threshold = select_threshold(ranks, labels, PROTOCOL["review"])
        self.assertEqual(review_metrics(ranks, labels, threshold)["cobertura"], 1)
        network = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 8)).eval()
        raw, exported = to_script(network)
        self.assertGreater(len(raw), 0)
        x = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
        torch.testing.assert_close(network(x), exported(x))


class FreshApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def send(self, data, file="foto.png", media="image/png"):
        return self.client.post(f"{BASE}/clasificar", files={"imagen": (file, data, media)})

    def test_explicit_errors_and_model_absence(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(fresh, "DIRECTORY", Path(directory)):
            self.assertEqual(self.client.get(f"{BASE}/modelo").json()["estado"], "artefacto_ausente")
            self.assertEqual(self.send(tiny()).status_code, 503)
            self.assertEqual(self.send(b"not an image").status_code, 400)
            self.assertEqual(self.send(b"a" * (5 * 1024 * 1024 + 1)).status_code, 413)
            self.assertEqual(self.client.post(f"{BASE}/clasificar").status_code, 422)

    @unittest.skipUnless(INSTALLED and SOURCES, "requiere snapshot real y fuente Grocery")
    def test_real_photo_matches_torchscript_and_model_header(self):
        import torch

        report, model = fresh.load()
        with ZipFile(Path(SOURCES) / "grocery.zip") as archive:
            photos = grocery.manifests(archive, {14, 75})
            example = archive.read(next(e.path for e in photos["test"] if e.coarse == 0))
            # Qué foto queda bajo el corte depende del artefacto entrenado (el ajuste en CPU varía entre equipos):
            # se busca una foto de validación fuera de la taxonomía que el modelo instalado puntúe bajo su umbral.
            low_score = None
            for entry in (e for e in photos["val"] if e.y is None):
                raw = archive.read(entry.path)
                with torch.inference_mode():
                    top = model(torch.from_numpy(tensor_array(decode(raw)[0]))[None]).softmax(1).max()
                if report.revision.umbral is not None and float(top) < report.revision.umbral:
                    low_score = raw
                    break
        self.assertIsNotNone(low_score, "Ninguna foto fuera de la taxonomía queda bajo el umbral de revisión.")
        # El MIME/extension no se usan como prueba de formato: sí los bytes JPEG.
        response = self.send(example, "archivo.txt", "text/plain")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(response.headers["X-Model-SHA256"], report.modelo_sha256)
        self.assertEqual(len(data["top_k"]), 3)
        with torch.inference_mode():
            tensor = torch.from_numpy(tensor_array(decode(example)[0]))[None]
            scores = model(tensor).softmax(1)[0]
        self.assertEqual(data["top_k"][0]["clase_id"], report.categorias[int(scores.argmax())].clase_id)
        self.assertAlmostEqual(data["top_k"][0]["puntuacion"], float(scores.max()))
        self.assertEqual(data["meta"]["validacion_local"], "pendiente")
        detail = self.client.get(f"{BASE}/modelo").json()
        self.assertEqual(len(detail["categorias"]), 8)
        self.assertEqual(len(detail["prueba_revisitada"][detail["modelo"]]["confusion"]), 8)
        review = self.send(low_score).json()
        self.assertEqual(review["estado"], "revisar")
        self.assertIsNone(review["categoria"])
        self.assertEqual(review["revision_motivo"], "puntuacion_insuficiente")

    @unittest.skipUnless(INSTALLED, "requiere snapshot real")
    def test_rehashed_wrong_taxonomy_and_corrupted_model(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(fresh, "DIRECTORY", Path(directory)) as path, \
                patch.object(fresh, "deserialize") as deserialize:
            local = LOCAL
            manifest = json.loads((local / "manifest.json").read_bytes())
            report = (local / "evaluacion.json").read_bytes()
            (path / "evaluacion.json").write_bytes(report)
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (path / "modelo.pt").write_bytes(b"cambiado")
            self.assertEqual(self.client.get(f"{BASE}/categorias").json()["estado"], "artefacto_incompatible")
            changed = json.loads(report)
            changed["categorias"][0]["clase_id"] = "invalido"
            raw = json.dumps(changed).encode()
            (path / "evaluacion.json").write_bytes(raw)
            manifest["reporte_sha256"] = hashlib.sha256(raw).hexdigest()
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(self.client.get(f"{BASE}/modelo").json()["estado"], "artefacto_incompatible")
            deserialize.assert_not_called()
