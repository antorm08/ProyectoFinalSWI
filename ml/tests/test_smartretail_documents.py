"""Regresión del NLP y contratos M5; humo PDF requiere originales locales."""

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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.main import app
from app.services.smartretail import documents as docs
from app.services.smartretail import extractive as nlp

BASE = "/api/smartretail/v1/documentos"
LOCAL = docs.CORPUS_DIR
PRODUCE = "produce-boletin-2026-01"
INEI = "inei-servicios-2026-09"
TEXT = ("La Sra. Ramos anotó una variación de 6,79% el 18/09/2026. "
        "El Dr. Duarte registró S/ 1.234,50 en su informe. "
        "El dato figura en el art. 5 del documento.")


class ExtractiveTests(unittest.TestCase):
    def test_spanish_abbreviations_and_numbers(self):
        sentences = [s.texto for s in nlp.segment(TEXT)]
        self.assertEqual(len(sentences), 3)
        self.assertEqual(nlp.NUMBER.findall(sentences[0]), ["6,79%", "18/09/2026"])
        self.assertIn("S/ 1.234,50", sentences[1])
        self.assertIn("art. 5", sentences[2])
        self.assertEqual(len(nlp.segment("La guía dice p. ej. que el grupo creció.\n\n¿Dónde figura el dato?")), 2)
        self.assertEqual(nlp.segment("???? 100 100 100 100"), [])

    def test_methods_equal_budget_and_extract_in_reading_order(self):
        source = nlp.segment(TEXT + " " + TEXT)
        for method in nlp.METHODS:
            selected = nlp.choose(source, 2, method)
            self.assertEqual(selected, sorted(set(selected)))
            self.assertEqual(len(selected), 2)
            self.assertTrue(all(i < 3 for i in selected))
        self.assertEqual(nlp.choose(source, 2, "lead_k"), [0, 1])

    def test_rank_and_mmr_on_clique_with_nonredundant_alternative(self):
        sim = np.array([[0, .95, .12], [.95, 0, .12], [.12, .12, 0]])
        rank = nlp.textrank_scores(sim)
        self.assertGreater(rank[0], rank[2])
        self.assertEqual(nlp.mmr_select(rank, sim, 2, .7, .6), [0, 2])
        self.assertGreater(nlp.redundancy(["Los precios suben", "Los precios suben"]),
                           nlp.redundancy(["Los precios suben", "Venta de acero"]))


class DocumentsTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_free_text_without_corpus_has_no_source_or_pages(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(docs, "CORPUS_DIR", Path(temp)):
            response = self.client.post(f"{BASE}/resumir", json={"texto": TEXT, "n_oraciones": 2})
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            self.assertIsNone(data["documento"])
            self.assertEqual(data["oraciones_resumen"], 2)
            self.assertEqual(data["oraciones_originales"], 3)
            self.assertEqual(data["ratio_compresion"], data["palabras_resumen"] / data["palabras_originales"])
            self.assertTrue(all(x["pagina"] is None and x["seccion"] is None and x["texto"] in TEXT for x in data["citas"]))
            self.assertEqual(self.client.get(f"{BASE}/tecnica").json()["metricas"], [])

    def test_validation_and_short_warning(self):
        for body in ({}, {"texto": " " * 50}, {"texto": "123 456 " * 5},
                     {"texto": "a" * 200001}, {"texto": TEXT, "documento_id": INEI},
                     {"texto": TEXT, "n_oraciones": 16}, {"texto": TEXT, "n_oraciones": 1.5},
                     {"texto": TEXT, "seccion_id": "ramas"}):
            with self.subTest(keys=list(body)):
                self.assertEqual(self.client.post(f"{BASE}/resumir", json=body).status_code, 422)
        r = self.client.post(f"{BASE}/resumir", json={"texto": "Un catálogo oficial conserva sus referencias.", "n_oraciones": 9})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["oraciones_resumen"], 1)
        self.assertTrue(any("demasiado corto" in x for x in r.json()["advertencias"]))

    @unittest.skipUnless((LOCAL / "manifest.json").is_file(), "requiere el corpus real de M5")
    def test_all_methods_and_compatible_default_in_both_modes(self):
        for entry in ({"texto": TEXT}, {"documento_id": INEI, "seccion_id": "ramas"}):
            for method in nlp.METHODS:
                r = self.client.post(f"{BASE}/resumir", json={**entry, "tecnica": method})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["tecnica"], method)
            self.assertEqual(self.client.post(f"{BASE}/resumir", json=entry).json()["tecnica"], "textrank_mmr")
            self.assertEqual(self.client.post(f"{BASE}/resumir", json={**entry, "tecnica": "desconocida"}).status_code, 422)

    def test_absent_and_corrupt_corpus_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(docs, "CORPUS_DIR", Path(temp)):
            path = Path(temp)
            self.assertEqual(self.client.get(BASE).json()["motivo"], "corpus_ausente")
            r = self.client.post(f"{BASE}/resumir", json={"documento_id": PRODUCE})
            self.assertEqual(r.status_code, 503)
            (path / "manifest.json").write_text(json.dumps(dict(version=1, snapshot_id="documentos-v1", corpus_sha256="a"*64)), encoding="utf8")
            (path / "corpus.json").write_bytes(b"{}")
            self.assertEqual(self.client.get(BASE).json()["motivo"], "corpus_invalido")
            self.assertEqual(self.client.get(f"{BASE}/{PRODUCE}").json()["detail"]["codigo"], "corpus_invalido")

    @unittest.skipUnless((LOCAL / "manifest.json").is_file(), "requiere el corpus real de M5")
    def test_official_sources_pages_and_not_found(self):
        catalog = self.client.get(BASE).json()
        self.assertTrue(catalog["disponible"])
        self.assertEqual({d["id"] for d in catalog["documentos"]}, {INEI, PRODUCE})
        self.assertEqual(self.client.get(f"{BASE}/falta").status_code, 404)
        self.assertEqual(self.client.post(f"{BASE}/resumir", json={"documento_id": INEI, "seccion_id": "falta"}).status_code, 404)
        for id_, section, page, folio, expected in [
            (INEI, "ramas", 2, 2, "4,22%"), (PRODUCE, "coyuntura", 4, 3, "9.5%"),
        ]:
            meta = self.client.get(f"{BASE}/{id_}").json()
            response = self.client.post(f"{BASE}/resumir", json={"documento_id": id_, "seccion_id": section, "n_oraciones": 15, "tecnica": "lead_k"})
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual(body["documento"], meta)
            self.assertLessEqual(body["oraciones_resumen"], 5)
            self.assertEqual(body["citas"][0]["pagina"], page)
            self.assertEqual(body["citas"][0]["folio_impreso"], folio)
            self.assertIn(expected, body["citas"][0]["texto"])
        technique = self.client.get(f"{BASE}/tecnica").json()
        self.assertEqual(technique["evaluacion_humana"], "pendiente")
        self.assertEqual(len(technique["metricas"]), 3)

    @unittest.skipUnless((LOCAL / "manifest.json").is_file(), "requiere el corpus real de M5")
    def test_rehashed_incompatible_page_is_not_served(self):
        corpus = json.loads((LOCAL / "corpus.json").read_bytes())
        corpus["documentos"][0]["fragmentos"]["panorama"][0]["pagina"] = 50
        raw = json.dumps(corpus).encode()
        manifest = json.loads((LOCAL / "manifest.json").read_bytes())
        manifest["corpus_sha256"] = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as temp, patch.object(docs, "CORPUS_DIR", Path(temp)):
            root = Path(temp)
            (root / "corpus.json").write_bytes(raw)
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(self.client.get(BASE).json()["motivo"], "corpus_invalido")


@unittest.skipUnless(os.getenv("SMARTRETAIL_DOCUMENT_SOURCE_ROOT"), "requiere los PDF fijados y PyMuPDF offline")
class OfflineTests(unittest.TestCase):
    def test_real_pdf_extraction_evaluation_and_folios(self):
        from ml.smartretail import document_corpus as corpus
        root = Path(os.environ["SMARTRETAIL_DOCUMENT_SOURCE_ROOT"])
        docs_ = corpus.prepare(root)
        self.assertEqual([d.meta.paginas for d in docs_], [[1, 2, 3], [4, 5, 17, 18]])
        self.assertIsNone(docs_[0].fragmentos["panorama"][0].folio_impreso)
        for doc in docs_:
            for anchors in doc.fragmentos.values():
                self.assertFalse(any(corpus.EXCLUDED.match(x.texto) for x in anchors))
        factoring = docs_[1].fragmentos["factoring"]
        self.assertTrue(any("5,804" in f.texto and f.pagina == 17 for f in factoring))
        chosen, rows, details = corpus.evaluate(docs_, json.loads(corpus.PROTOCOL.read_bytes()))
        self.assertEqual(chosen, "lead_k")  # criterio diagnóstico, no predeterminado de servicio
        self.assertEqual(len(details), 24)
        self.assertTrue(all(row["trazabilidad"] == row["fidelidad_numerica"] == 1 for row in rows))
        with self.assertRaisesRegex(ValueError, "bloque incompatible"):
            corpus.clean_blocks(["Nota: se excluyen estas cifras de la tabla."])

    def test_checks_hash_before_pdf_parse_and_rejects_blank_page(self):
        from ml.smartretail import document_corpus as corpus
        root = Path(os.environ["SMARTRETAIL_DOCUMENT_SOURCE_ROOT"])
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp)
            payload = bytearray((root / "inei2026.pdf").read_bytes())
            payload[-1] ^= 1
            (bad / "inei2026.pdf").write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                corpus.prepare(bad)
        with corpus.pymupdf.open() as pdf:
            pdf.new_page()
            with self.assertRaisesRegex(ValueError, "capa no compatible"):
                corpus.extract(pdf, {"secciones": [{"id": "test", "bloques": [[1, [0], "Inicio"]]}]}, {})
