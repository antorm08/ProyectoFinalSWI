import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.main import app
from app.services.smartretail import sales
from app.services.smartretail.sales_support import FEATURES, fit_support, reasons, support_mask
from ml.smartretail import enaho, sales_evaluation as ev

BASE = "/api/smartretail/v1/estimacion"
INPUT = dict(ciiu4="4721", departamento="15", antiguedad_meses=36, personas_ocupadas=1,
             meses_operados_12m=12, registro="3", contabilidad="4", lugar="10")
LOCAL = sales.SALES_DIR


def raw():
    row = dict(conglome="000001", vivienda="001", hogar="01", codperso="01", activida="1",
               nconglome="005123", ubigeo="150101", e13b=2, e17t=500, factora07=1.5,
               e6a=3, e6b=4, e8a=1, e9a=12, e1=3, e1b=4, e2=1, e3=np.nan, e4a5=np.nan)
    main = pd.DataFrame([row, dict(row, activida="2"), dict(row, codperso="02", e17t=999999),
                         dict(row, codperso="03", e6b=99), dict(row, codperso="04", e13b=0)])
    work = main[enaho.KEY].drop_duplicates().assign(p506r4=4721, p507=2)
    return main, work


class PipelineTest(unittest.TestCase):
    def test_stata_projection_keeps_text_and_requires_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pd.DataFrame({"ID": ["001", "009"], "X": [1, 2]}).to_stata(path / "source.dta", write_index=False)
            with ZipFile(path / "bundle.zip", "w") as archive:
                archive.write(path / "source.dta", "d/source.dta")
            data = enaho.read_member(path / "bundle.zip", "source.dta", ["id"])
            self.assertEqual(data.id.tolist(), ["001", "009"])
            with self.assertRaisesRegex(ValueError, "faltan"):
                enaho.read_member(path / "bundle.zip", "source.dta", ["otra"])

    def test_filters_and_structural_skip_never_impute_no(self):
        main, work = raw()
        joined, counts = enaho.join_main(main, work)
        self.assertEqual(counts["principal"], 4)
        filtered = enaho.retail(joined, counts, {"4721"}, 2024)
        self.assertEqual(counts["salto_local"], 3)
        self.assertEqual(counts["local_salto_inconsistente"], 0)
        self.assertEqual(counts["ventas_validas"], 2)
        self.assertEqual(counts["predictores_invalidos_por_campo"]["antiguedad_meses"], 1)
        self.assertEqual(filtered.e17t.tolist(), [500])
        self.assertNotIn("e4a5", filtered.columns)
        self.assertEqual(set(filtered[FEATURES].columns), set(INPUT))

    def test_join_rejects_person_or_activity_duplicates(self):
        main, work = raw()
        for one, two in [(pd.concat([main, main]), work), (main, pd.concat([work, work]))]:
            with self.assertRaisesRegex(ValueError, "repetidas"):
                enaho.join_main(one, two)
        with self.assertRaisesRegex(ValueError, "no textual"):
            enaho.join_main(main.assign(conglome=1), work)

    def test_holdout_detects_household_even_with_different_person_or_annual_cluster(self):
        main, _ = raw()
        row = main.iloc[:1]
        comparison = pd.concat([row.assign(codperso="99"), row.assign(conglome="999999"),
                                row.assign(conglome="999999", nconglome="0")], ignore_index=True)
        kept, repeated = enaho.remove_repeat_homes(row, comparison)
        self.assertEqual(repeated, 2)
        self.assertEqual(len(kept), 1)

    def test_group_split_fit_schema_and_fold_local_support(self):
        frame = pd.DataFrame([dict(INPUT, ciiu4="4721" if i < 30 else "4799", conglome=f"{i//10:03}",
                                   vivienda="001", hogar="01", grupo=f"g{i//10}", e17t=100 + 11 * i, peso=1)
                              for i in range(40)])
        protocol = json.loads(ev.PROTOCOL.read_bytes())
        for a, b in ev.folds(frame, dict(protocol, folds=4)):
            train, test = frame.iloc[a], frame.iloc[b]
            self.assertFalse(set(train.grupo) & set(test.grupo))
            estimator = ev.fit(train, "ridge_log", protocol)
            self.assertEqual(list(estimator.feature_names_in_), FEATURES)
            self.assertTrue(np.isfinite(estimator.predict(test[FEATURES])).all())
        rule = fit_support(frame.iloc[:30], protocol["soporte"])
        self.assertFalse(support_mask(frame.iloc[30:], rule).any())
        self.assertTrue(reasons(dict(INPUT, ciiu4="4799"), rule))

    def test_metric_sign_weighting_and_log_inverse(self):
        a = ev.metrics([100, 200], [90, 220])
        self.assertEqual((a["mae"], a["medae"], a["sesgo"], a["n"]), (15, 15, 5, 2))
        b = ev.metrics([100, 200], [90, 220], [3, 1])
        self.assertEqual((b["mae"], b["medae"], b["sesgo"]), (12.5, 10, -2.5))
        np.testing.assert_allclose(ev.inverse(np.log1p([100, 200])), [100, 200])

    @unittest.skipUnless(os.getenv("SMARTRETAIL_ENAHO_ROOT"), "requiere ZIP y diccionarios ENAHO verificados")
    def test_real_stata_cohort_and_no_repeated_homes(self):
        data, counts, classes, digests = enaho.prepare(Path(os.environ["SMARTRETAIL_ENAHO_ROOT"]))
        self.assertEqual([len(data[2024]), len(data[2025])], [4890, 3420])
        self.assertEqual(counts[2025]["excluidos_hogar_repetido"], 1314)
        self.assertEqual(enaho.remove_repeat_homes(data[2024], data[2025])[1], 0)
        self.assertEqual(len(digests), 6)
        self.assertIn("4711", classes)


class SalesApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_missing_artifact_and_bad_request_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sales, "SALES_DIR", Path(tmp)):
            self.assertEqual(self.client.get(f"{BASE}/catalogos").json()["estado"], "artefacto_ausente")
            self.assertEqual(self.client.post(f"{BASE}/ventas-referencia", json=INPUT).status_code, 503)
            for data in [{}, dict(INPUT, e17t=700), dict(INPUT, personas_ocupadas="1"), dict(INPUT, departamento="99"),
                         dict(INPUT, lugar="13"), dict(INPUT, registro=None)]:
                self.assertEqual(self.client.post(f"{BASE}/ventas-referencia", json=data).status_code, 422)

    @unittest.skipUnless((LOCAL / "modelo.joblib").is_file(), "requiere pipeline aprobado real")
    def test_real_prediction_differs_from_abstention_and_invalid_ciiu(self):
        good = self.client.post(f"{BASE}/ventas-referencia", json=INPUT)
        self.assertEqual(good.status_code, 200, good.text)
        self.assertEqual(good.json()["estado"], "estimado")
        self.assertGreater(good.json()["referencia_pen"], 0)
        _, pipeline = sales.load()
        expected = ev.inverse(pipeline.predict(pd.DataFrame([INPUT], columns=FEATURES)))[0]
        self.assertAlmostEqual(good.json()["referencia_pen"], expected)
        for profile in (dict(INPUT, personas_ocupadas=20), dict(INPUT, ciiu4="4711")):
            out = self.client.post(f"{BASE}/ventas-referencia", json=profile)
            self.assertEqual(out.json()["estado"], "sin_soporte")
            self.assertIsNone(out.json()["referencia_pen"])
        self.assertEqual(self.client.post(f"{BASE}/ventas-referencia", json=dict(INPUT, ciiu4="4700")).status_code, 422)
        info = self.client.get(f"{BASE}/modelo").json()
        self.assertEqual(info["retrospectiva_2025"][info["modelo"]]["comun"]["n"], 3255)

    @unittest.skipUnless((LOCAL / "modelo.joblib").is_file(), "requiere pipeline aprobado real")
    def test_digest_and_compatibility_checked_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sales, "SALES_DIR", Path(tmp)), \
                patch.object(sales, "deserialize") as deserialize:
            path = Path(tmp)
            report = json.loads((LOCAL / "evaluacion.json").read_bytes())
            manifest = json.loads((LOCAL / "manifest.json").read_bytes())
            (path / "evaluacion.json").write_bytes((LOCAL / "evaluacion.json").read_bytes())
            (path / "modelo.joblib").write_bytes(b"changed")
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            self.assertEqual(self.client.get(f"{BASE}/modelo").json()["estado"], "artefacto_incompatible")
            report["versiones"]["scikit-learn"] = "0"
            raw = json.dumps(report).encode()
            (path / "evaluacion.json").write_bytes(raw)
            manifest["reporte_sha256"] = hashlib.sha256(raw).hexdigest()
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            self.assertEqual(self.client.get(f"{BASE}/modelo").json()["estado"], "artefacto_incompatible")
            deserialize.assert_not_called()
