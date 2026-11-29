import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))
from app.main import app
from app.services.smartretail import market


BASE = "/api/smartretail/v1/mercado"
PRODUCE = "produce_ciiu_4711"
BCRP = "bcrp_pn01767am"
LOCAL = market.SNAPSHOT_DIR


class MarketAPITest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_validates_indicators_and_horizons(self):
        self.assertEqual(self.client.get(f"{BASE}/pronostico?indicador=otros").status_code, 404)
        for horizon in (0, 4, "abc", "1.5"):
            response = self.client.get(f"{BASE}/pronostico?indicador={PRODUCE}&horizonte_meses={horizon}")
            self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get(f"{BASE}/historico?indicador={BCRP}&historico_meses=121").status_code, 422)

    def test_empty_or_corrupt_does_not_return_fabricated_values(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(market, "SNAPSHOT_DIR", Path(tmp)):
            root = Path(tmp)
            catalog = self.client.get(f"{BASE}/indicadores").json()["indicadores"]
            self.assertEqual({x["id"] for x in catalog}, {PRODUCE, BCRP})
            self.assertTrue(all(not x["disponible"] and x["motivo"] == "snapshot_no_disponible" for x in catalog))
            response = self.client.get(f"{BASE}/pronostico?indicador={PRODUCE}")
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("serie", response.json())

            entry = dict.fromkeys(("sha256", "evaluacion_sha256", "fuente_sha256"), "a"*64)
            (root / "manifest.json").write_text(json.dumps({
                "schema_version": 1, "snapshot_id": "v1", "indicadores": {PRODUCE: entry},
            }), encoding="utf-8")
            (root / f"{PRODUCE}.json").write_bytes(b"{}")
            error = self.client.get(f"{BASE}/historico?indicador={PRODUCE}")
            self.assertEqual(error.status_code, 503)
            self.assertEqual(error.json()["detail"]["codigo"], "snapshot_invalido")
            availability = {d["id"]: d for d in self.client.get(f"{BASE}/indicadores").json()["indicadores"]}
            self.assertEqual(availability[BCRP]["motivo"], "snapshot_no_disponible")

    @unittest.skipUnless((LOCAL / "manifest.json").is_file(), "requiere el snapshot real de M2")
    def test_real_snapshots_and_routes_are_consistent(self):
        manifest = json.loads((LOCAL / "manifest.json").read_bytes())
        response = self.client.get(f"{BASE}/indicadores")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(all(i["disponible"] for i in response.json()["indicadores"]))
        for indicator, unit, last, observations in (
            (PRODUCE, "PEN_MILLONES", "2026-08", 152),
            (BCRP, "INDICE_2007_100", "2026-09", 393),
        ):
            with self.subTest(indicator=indicator):
                snapshot = market.load_snapshot(indicator)
                self.assertEqual(len(snapshot.observaciones), observations)
                evidence = (LOCAL / f"{indicator}.evaluation.json").read_bytes()
                self.assertEqual(hashlib.sha256(evidence).hexdigest(), manifest["indicadores"][indicator]["evaluacion_sha256"])
                history = self.client.get(f"{BASE}/historico", params={"indicador": indicator, "historico_meses": 12})
                self.assertEqual(history.status_code, 200)
                self.assertEqual(len(history.json()["serie"]), 12)
                for horizon in (1, 2, 3):
                    r = self.client.get(f"{BASE}/pronostico", params={
                        "indicador": indicator, "horizonte_meses": horizon, "historico_meses": 12,
                    })
                    self.assertEqual(r.status_code, 200, r.text)
                    d = r.json()
                    self.assertEqual(d["unidad"], unit)
                    self.assertEqual(d["ultimo_mes_observado"], last)
                    self.assertEqual(d["meta"]["modo"], "retrospectivo_snapshot_revisado")
                    self.assertEqual(d["serie"][:12], history.json()["serie"])
                    self.assertEqual(len(d["serie"]), 12 + horizon)
                    self.assertTrue(all(p["tipo"] == "pronostico" and p["inferior"] is None and p["superior"] is None
                                        for p in d["serie"][12:]))
                    self.assertEqual(len(d["evaluacion"]), 54)

    @unittest.skipUnless((LOCAL / "manifest.json").is_file(), "requiere el snapshot real de M2")
    def test_rehashed_wrong_unit_or_gap_is_still_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(market, "SNAPSHOT_DIR", Path(tmp)):
            root = Path(tmp)
            for field in ("unidad", "futuro"):
                payload = json.loads((LOCAL / f"{PRODUCE}.json").read_bytes())
                if field == "unidad":
                    payload["unidad"] = "INDICE_2007_100"
                else:
                    payload["futuro"][0]["mes"] = "2026-12"
                data = json.dumps(payload).encode()
                manifest = json.loads((LOCAL / "manifest.json").read_bytes())
                manifest["indicadores"][PRODUCE]["sha256"] = hashlib.sha256(data).hexdigest()
                (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                (root / f"{PRODUCE}.json").write_bytes(data)
                response = self.client.get(f"{BASE}/pronostico?indicador={PRODUCE}")
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["detail"]["codigo"], "snapshot_invalido")
