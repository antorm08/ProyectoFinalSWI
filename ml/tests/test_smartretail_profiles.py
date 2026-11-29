import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.main import app
from app.services.smartretail import profiles
from ml.smartretail import enaho, profile_experiment as ex, profile_snapshot as export

BASE = "/api/smartretail/v1/perfiles"
LOCAL = profiles.DIRECTORY
CFG = json.loads(export.PROTOCOL.read_bytes())


def sample(n=120):
    i = np.arange(n)
    return pd.DataFrame({"antiguedad_meses": np.where(i < n // 2, 60 + i % 20, 1 + i % 5),
                         "personas_ocupadas": 1 + i % 2, "meses_operados_12m": np.where(i < n // 2, 12, 2),
                         "lugar": np.where(i < n // 2, "10", "1"), "registro": np.where(i % 3, "3", "1"),
                         "contabilidad": np.where(i % 4, "4", "3"), "grupo": [f"g{j//3}" for j in i]})


class ExperimentTest(unittest.TestCase):
    def test_population_without_sales_preserves_eligible_observations(self):
        key = dict(conglome="000001", vivienda="001", hogar="01", codperso="01")
        raw = dict(key, activida="1", nconglome="123", ubigeo="150101", e13b=2, e17t=999999,
                   factora07=1.5, e6a=1, e6b=3, e8a=1, e9a=12, e1=3, e1b=4, e2=1, e3=np.nan, e4a5=np.nan)
        employment = pd.DataFrame([dict(key, p506r4=4721, p507=2)])
        data = pd.DataFrame([raw, dict(raw, activida="2")])
        joined, counts = enaho.join_main(data, employment)
        self.assertEqual(counts["principal"], 1)
        kept = enaho.retail(joined, counts, {"4721"}, 2024, require_sales=False)
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept.e17t.isna().all())
        self.assertEqual(counts["salto_local"], 1)
        self.assertFalse({"e3", "e4a5", "e17t", "grupo", "peso", *enaho.KEY} & set(ex.FEATURES))
        self.assertEqual(len(enaho.retail(joined, counts, {"4721"}, 2024)), 0)

    def test_representation_balances_families_and_maps_novel_values(self):
        data = sample()
        rep = ex.fit_representation(data, CFG["base"])
        x = ex.transform(data, rep)
        self.assertAlmostEqual(x[:, :3].var(axis=0).sum(), 1.0, places=8)
        self.assertAlmostEqual(x[:, 3:].var(axis=0).sum(), 1.0, places=8)
        unknown = data.iloc[:2].assign(lugar="no_visto", antiguedad_meses=9999)
        y = ex.transform(unknown, rep)
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(x.shape[1], y.shape[1])
        self.assertNotIn("no_visto", rep["niveles"]["lugar"])
        distances = ex.distance_matrix(x)
        np.testing.assert_allclose(distances, distances.T, atol=1e-10)
        np.testing.assert_array_equal(distances.diagonal(), np.zeros(len(x)))

    def test_group_resampling_and_metrics(self):
        data = sample()
        config = CFG["bootstrap"]
        first = list(ex.group_resamples(data, config))
        second = list(ex.group_resamples(data, config))
        self.assertEqual(len(first), config["replicas"])
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
            self.assertTrue(all(c % 3 == 0 for c in data.iloc[a].grupo.value_counts()))
        with threadpool_limits(limits=1):
            x = ex.transform(data, ex.fit_representation(data, CFG["base"]))
            a = ex.kmeans(x, 2, 2024)
            b = ex.kmeans(x, 2, 2024)
            ward = ex.fit_one(x, "ward", 2, 2024)
            self.assertEqual(adjusted_rand_score(a, b), 1)
            for labels in (a, ward, ex.rule_labels(data)):
                scores = ex.metric(x, labels, ex.distance_matrix(x), 0.1)
                self.assertEqual(sum(scores["n_por_grupo"]), len(data))
                self.assertGreaterEqual(scores["silhouette"], -1)
                self.assertLessEqual(scores["silhouette"], 1)

    def test_suppression_and_complementary_suppression(self):
        data = pd.Series(["a"] * 50 + ["b"] * 23 + ["c"] * 2)
        result = export.distribution(data, {}, 20)
        self.assertTrue(result["suprimidas"])
        self.assertEqual([r["codigo"] for r in result["celdas"]], ["a"])
        self.assertEqual(result["celdas"][0]["proporcion"], 50 / 75)
        self.assertEqual(export.suppress_partition_counts([0, 90, 10], 20), {1, 2})
        profile = sample(60).assign(registro=["1"] * 29 + ["2"] + ["3"] * 30, e17t=100)
        p = export.profile(profile, "P1", [0, 0], 20, {"registro": {}, "lugar": {}, "contabilidad": {}})
        self.assertEqual(p["ventas_mediana_pen"], 100)
        self.assertTrue(all(row["n"] >= 20 for row in p["distribuciones"]["registro"]["celdas"]))

    @unittest.skipUnless(os.getenv("SMARTRETAIL_ENAHO_ROOT"), "requiere ZIP y diccionarios ENAHO")
    def test_real_sources_and_transfer_pool(self):
        rows, counts, _, hashes = enaho.prepare(Path(os.environ["SMARTRETAIL_ENAHO_ROOT"]), require_sales=False)
        self.assertEqual([len(rows[2024]), len(rows[2025])], [4890, 3420])
        self.assertEqual(counts[2025]["excluidos_hogar_repetido"], 1314)
        self.assertEqual(len(hashes), 6)
        self.assertEqual(enaho.remove_repeat_homes(rows[2024], rows[2025])[1], 0)


class ProfilesApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_missing_unknown_and_bad_query_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(profiles, "DIRECTORY", Path(tmp)):
            for path, status in [("?cohorte=2019", 404), ("?cohorte=bad", 422), ("?cohorte=2024", 503)]:
                self.assertEqual(self.client.get(BASE + path).status_code, status)
            self.assertEqual(self.client.get(f"{BASE}/cohortes").json()["estado"], "artefacto_ausente")
            self.assertEqual(self.client.post(BASE, json={"persona": "99"}).status_code, 405)

    @unittest.skipUnless((LOCAL / "modelo.json").is_file(), "requiere snapshot real aprobado")
    def test_real_aggregate_contract_and_no_individual_records(self):
        self.assertEqual(self.client.get(f"{BASE}/cohortes").json()["cohortes"], [2024, 2025])
        for y, n in ((2024, 4890), (2025, 3420)):
            result = self.client.get(BASE, params={"cohorte": y})
            self.assertEqual(result.status_code, 200, result.text)
            data = result.json()
            self.assertEqual(data["n_incluidos"], n)
            self.assertEqual(sum(p["n"] for p in data["perfiles"]), n)
            self.assertEqual(len(data["perfiles"]), data["k"])
            self.assertFalse({"conglome", "vivienda", "hogar", "codperso"} & set(result.text.split('"')))
            for p in data["perfiles"]:
                self.assertTrue(all(cell["n"] >= 20 for t in p["distribuciones"].values() for cell in t["celdas"]))
        model = self.client.get(f"{BASE}/modelo").json()
        self.assertEqual(len(model["evaluacion"]["candidatos"]), 10)
        self.assertEqual(len(model["evaluacion"]["seleccion"]["sensibilidad_ari"]), 6)

    @unittest.skipUnless((LOCAL / "modelo.json").is_file(), "requiere snapshot real aprobado")
    def test_hash_and_rehashed_small_cell_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(profiles, "DIRECTORY", Path(tmp)):
            directory = Path(tmp)
            manifest = json.loads((LOCAL / "manifest.json").read_bytes())
            full = json.loads((LOCAL / "perfiles.json").read_bytes())
            (directory / "modelo.json").write_bytes((LOCAL / "modelo.json").read_bytes())
            for alter_digest in (False, True):
                full["cohortes"]["2024"]["perfiles"][0]["distribuciones"]["lugar"]["celdas"][0]["n"] = 2
                payload = json.dumps(full).encode()
                if alter_digest:
                    manifest["perfiles_sha256"] = hashlib.sha256(payload).hexdigest()
                (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                (directory / "perfiles.json").write_bytes(payload)
                error = self.client.get(BASE)
                self.assertEqual(error.status_code, 503)
                self.assertEqual(error.json()["detail"]["codigo"], "artefacto_incompatible")
