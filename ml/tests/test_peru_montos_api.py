"""Contrato de la demo, integridad y paridad con la evaluación congelada."""
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.main import app
from app.services import peru_montos as service
from ml.peru import montos

BASE = "/api/peru/v1/montos"
CASE = {"familia": "ÚTILES DE ESCRITORIO, PAPELES Y CARTONES", "ruc_entidad": "20221150733"}


class PeruMontosAPITest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_validation_only_two_strict_fields(self):
        for body in ({}, {**CASE, "TOTAL": 12}, {**CASE, "IGV": 12}, {**CASE, "formalizacion": "2025-01-02"},
                     {**CASE, "familia": "  "}, {**CASE, "familia": "a" * 257},
                     {**CASE, "ruc_entidad": 20221150733}, {**CASE, "ruc_entidad": "012"}, {**CASE, "familia": None}):
            with self.subTest(body=body), patch.object(service, "get_snapshot") as load:
                self.assertEqual(self.client.post(f"{BASE}/estimar", json=body).status_code, 422)
                load.assert_not_called()

    def test_missing_artifact_blocks_catalog_and_prediction(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(service, "DIRECTORY", Path(temp)), \
                patch.object(service, "_snapshot", None):
            for response in (self.client.get(f"{BASE}/catalogos"), self.client.post(f"{BASE}/estimar", json=CASE)):
                self.assertEqual(response.status_code, 503)
                self.assertIn("Falta candidato_offline.joblib", response.json()["detail"])
                self.assertNotIn("monto_estimado_pen", response.json())

    def test_hash_mismatch_before_deserializing(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / service.MODEL_FILE).write_bytes(b"untrusted")
            with patch.object(service.joblib, "load") as load, self.assertRaisesRegex(service.Unavailable, "huella"):
                service.Snapshot(Path(temp))
            load.assert_not_called()

    def test_compatible_version_and_cached_load(self):
        with patch.object(service.sklearn, "__version__", "0.0"), patch.object(service.joblib, "load") as load:
            with self.assertRaisesRegex(service.Unavailable, "scikit-learn"):
                service.Snapshot(service.DIRECTORY)
            load.assert_not_called()
        with patch.object(service, "_snapshot", None), patch.object(service.joblib, "load", wraps=joblib.load) as load:
            self.assertIs(service.get_snapshot(), service.get_snapshot())
            self.assertEqual(load.call_count, 1)
            self.assertEqual(tuple(service.get_snapshot().pipeline.feature_names_in_), montos.FEATURES)

    def test_catalog_and_unsupported_inputs(self):
        res = self.client.get(f"{BASE}/catalogos")
        self.assertEqual(res.status_code, 200, res.text)
        snapshot = service.get_snapshot()
        public = {(f["familia"], e["ruc_entidad"]): e["antecedentes"] for f in res.json()["familias"]
                  for e in f["entidades"]}
        self.assertEqual(public, snapshot.support)
        self.assertEqual(len(public), 2768)
        self.assertTrue(all(n >= montos.MIN_GROUP for n in public.values()))
        low_ruc = next(r for r in sorted(snapshot.entities) if (CASE["familia"], r) not in public)
        for body, message in (({**CASE, "familia": "No existe"}, "Familia desconocida"),
                              ({**CASE, "ruc_entidad": "00000000000"}, "Entidad desconocida"),
                              ({**CASE, "ruc_entidad": low_ruc}, "no tiene 30")):
            res = self.client.post(f"{BASE}/estimar", json=body)
            self.assertEqual(res.status_code, 422)
            self.assertIn(message, res.json()["detail"])

    def test_prediction_matches_pipeline_and_recorded_2025_cases(self):
        snapshot = service.get_snapshot()
        _, orders, releases, _ = montos.read_orders("m1_montos_v1")
        train, test, _ = montos.split_asof(orders, releases, *montos.FINAL)
        counts = train.groupby(list(montos.FEATURES)).size()
        self.assertEqual(snapshot.support, {pair: count for pair, count in counts.items() if count >= montos.MIN_GROUP})
        with gzip.open(service.DIRECTORY / "predicciones_2025.csv.gz", "rt", encoding="utf-8") as csvfile:
            recorded = pd.read_csv(csvfile, usecols=["orden", "familia_entidad_log"]).set_index("orden")
        representatives = test[test.apply(lambda r: (r["familia"], r["ruc_entidad"]) in snapshot.support, axis=1)]
        representatives = representatives.drop_duplicates("familia").head(5)
        self.assertEqual(len(representatives), 5)
        with threadpool_limits(limits=2):
            expected = montos.predict(snapshot.pipeline, representatives, montos.FEATURES,
                                      frozenset(train["familia"]), train["y"].median())
        for (_, row), value in zip(representatives.iterrows(), expected):
            res = self.client.post(f"{BASE}/estimar", json={key: row[key] for key in montos.FEATURES})
            self.assertEqual(res.status_code, 200, res.text)
            body = res.json()
            self.assertEqual(set(body), {"monto_estimado_pen", "moneda", "modo", "modelo", "version",
                                         "corte_ajuste", "artefacto_sha256", "antecedentes_par"})
            self.assertEqual(body["moneda"], "PEN")
            self.assertEqual(body["modo"], "simulador_academico_retrospectivo")
            self.assertEqual(body["artefacto_sha256"], service.MODEL_HASH)
            self.assertAlmostEqual(body["monto_estimado_pen"], float(value), places=8)
            self.assertAlmostEqual(body["monto_estimado_pen"], recorded.at[row["orden"], "familia_entidad_log"], places=8)

    def test_inference_failure_and_original_chart(self):
        with patch.object(service.get_snapshot().pipeline, "predict", return_value=[float("nan")]), \
                self.assertLogs("app.api.routes.peru_montos", level="ERROR"):
            res = self.client.post(f"{BASE}/estimar", json=CASE)
        self.assertEqual(res.status_code, 503, res.text)
        self.assertNotIn("monto_estimado_pen", res.json())
        chart = self.client.get(f"{BASE}/diagnostico")
        self.assertEqual(chart.status_code, 200)
        self.assertEqual(chart.headers["content-type"], "image/png")
        self.assertEqual(chart.content, (service.DIRECTORY / service.CHART_FILE).read_bytes())

    def test_versioned_metrics_are_unchanged(self):
        frozen = json.loads((service.DIRECTORY / "metricas.json").read_text(encoding="utf-8"))
        test = frozen["prueba"]
        model = test["familia_entidad_log"]
        self.assertEqual((round(model["mae_pen"], 2), round(model["rmse_pen"], 2), round(model["r2"], 5)),
                         (17757.08, 216580.66, -.00100))
        self.assertEqual(round(test["mediana_familia_entidad"]["mae_pen"], 2), 17718.41)
