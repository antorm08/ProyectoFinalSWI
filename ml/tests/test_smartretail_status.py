from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.main import app
from app.services.smartretail import documents, fresh, market, sales

BASE = "/api/smartretail/v1"


class SmartRetailStatusTest(TestCase):
    def test_absent_corrupt_and_unexpected_failures_are_independent(self):
        with TemporaryDirectory() as tmp, TestClient(app) as client:
            missing = Path(tmp) / "missing"
            corrupt = Path(tmp) / "corrupt"
            corrupt.mkdir()
            (corrupt / "manifest.json").write_text("{}", encoding="utf-8")
            with (
                patch.object(sales, "SALES_DIR", missing),
                patch.object(fresh, "DIRECTORY", corrupt),
                patch.object(documents, "CORPUS_DIR", missing),
                patch.object(market, "indicator_status", side_effect=RuntimeError("verification failed")),
            ):
                response = client.get(f"{BASE}/estado")
                self.assertEqual(response.status_code, 200)
                status = response.json()
                self.assertEqual(status["indicadores"], [])
                self.assertEqual(status["modulos"]["M1"]["estado"], "ausente")
                self.assertEqual(status["modulos"]["M2"]["estado"], "no_disponible")
                self.assertEqual(status["modulos"]["M3"]["estado"], "invalido")
                self.assertIsNone(status["categorias_visuales"])
                self.assertEqual(status["modulos"]["M5"], {
                    "estado": "parcial",
                    "texto_libre": {"estado": "disponible"},
                    "corpus_oficial": {"estado": "ausente"},
                })
                result = client.post(f"{BASE}/documentos/resumir", json={
                    "texto": "Este comercio analiza sus resultados antes de tomar decisiones.",
                    "n_oraciones": 1,
                })
                self.assertEqual(result.status_code, 200)

    def test_document_backend_failure_cannot_report_processing_ready(self):
        with TestClient(app) as client, patch.object(documents, "summarize", side_effect=RuntimeError):
            status = client.get(f"{BASE}/estado").json()
            module = status["modulos"]["M5"]
            self.assertEqual(module["estado"], "no_disponible")
            self.assertEqual(module["texto_libre"]["estado"], "no_disponible")
            self.assertNotEqual(module["corpus_oficial"]["estado"], "disponible")
            self.assertIsNone(status["documentos_oficiales"])
