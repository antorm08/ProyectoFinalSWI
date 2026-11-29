"""Pruebas del contrato de datos mensual; el smoke real es optativo."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml.smartretail import market_data as market
from ml.smartretail.verify_sources import Source


def xls_rows(*rows):
    header = [[""] * 9 for _ in range(7)]
    header[3][1] = "(Miles de nuevos soles)"
    header[5][1] = "Años / Mes"
    header[5][3:] = [f"CLASE CIIU {c}" for c in market.PRODUCE_CIIU]
    header[6][2] = "TOTAL"
    return [*header, ["", "2025 a/", *([""] * 7)], *rows]


def xls_row(month, total=24_000, values=None):
    return ["", month, total, *(values if values is not None else [4_000] * 6)]


class MarketDataTest(unittest.TestCase):
    def test_months_and_units(self):
        self.assertEqual(market.normalize_month("Agost", 2025), "2025-08")
        self.assertEqual(market.normalize_month("Set", 2025), "2025-09")
        self.assertEqual(market.normalize_month("Apr. 2026"), "2026-04")
        self.assertEqual(market.shift_month("2025-12", 2), "2026-02")
        points, checks = market.produce_rows(xls_rows(xls_row("Ago"), xls_row("Set")))
        self.assertEqual(points, [("2025-08", 4.0), ("2025-09", 4.0)])
        self.assertEqual(checks["totales_conciliados"], 2)
        self.assertEqual(checks["filas_anuales_ignoradas"], 1)

    def test_missing_duplicate_gap_and_anomaly_fail_without_filling(self):
        for rows, error in [
            (xls_rows(xls_row("Ene", values=[None] + [4_000] * 5)), "faltante"),
            (xls_rows(xls_row("Ene"), xls_row("Ene")), "duplicado"),
            (xls_rows(xls_row("Ene"), xls_row("Mar")), "hueco"),
            (xls_rows(xls_row("Ene", total=23)), "no concilia"),
            (xls_rows(xls_row("Ene", total=138, values=[23] * 6)), "escala anómala"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                market.produce_rows(rows)

    def test_bcrp_does_not_convert_nd_to_zero_or_accept_wrong_order(self):
        doc = {"config": {"series": [{"name": n} for n in (
            "Índice 2007 = 100 - Comercio", "Monto - Segmentos minoristas - Microcomercios",
            "Pagos - Número - Segmentos minoristas - Microcomercios",
        )]}, "periods": [
            {"name": "Ene.2024", "values": ["121.5", "n.d.", "n.d."]},
            {"name": "Feb.2024", "values": ["122.0", "n.d.", "n.d."]},
        ]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bcrp.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(market.read_bcrp(path)[0], [("2024-01", 121.5), ("2024-02", 122.0)])
            doc["periods"][0]["values"][0] = "n.d."
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "faltante"):
                market.read_bcrp(path)
            doc["config"]["series"].reverse()
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "config.series"):
                market.read_bcrp(path)

    def test_revision_keeps_coverage_and_units(self):
        def vintage(value, unit="PEN_MILLONES", month="2025-01"):
            return {"indicador": "produce_ciiu_4711", "unidad": unit, "frecuencia": "mensual",
                    "observaciones": [{"mes": month, "valor": value}]}
        stats = market.revision_stats(vintage(108), vintage(100))
        self.assertAlmostEqual(stats["max_relativa"], 0.08)
        for incompatible in (vintage(120), vintage(100, "INDICE_2007_100"), vintage(100, month="2025-02")):
            with self.assertRaisesRegex(ValueError, "revisión incompatible"):
                market.revision_stats(incompatible, vintage(100))

    def test_download_verifies_bytes_and_does_not_overwrite(self):
        import io
        good = b'{"data": 1}'
        source = Source("fixture", "one.json", "json", len(good), hashlib.sha256(good).hexdigest(), ("M2",), None)
        def response(payload):
            stream = io.BytesIO(payload)
            stream.geturl = lambda: "https://example.org/data"
            return stream
        with tempfile.TemporaryDirectory() as temp, patch.object(
            market, "get_market_sources", return_value=("v1", {"fixture": (source, {"url": "https://example.org/data"})})
        ), patch.object(market, "urlopen", side_effect=[response(b'{"data": 2}'), response(good)]) as fetch:
            root = Path(temp) / "originals"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                market.download(root)
            self.assertFalse(root.exists())
            market.download(root)
            with self.assertRaisesRegex(ValueError, "directorio nuevo"):
                market.download(root)
            self.assertEqual((root / source.file).read_bytes(), good)
            self.assertEqual(fetch.call_count, 2)

    @unittest.skipUnless(os.getenv("SMARTRETAIL_SOURCE_ROOT"), "requiere los XLS/JSON fijados y xlrd offline")
    def test_real_pinned_snapshots(self):
        data = market.prepare(Path(os.environ["SMARTRETAIL_SOURCE_ROOT"]))
        p, b = (data[key] for key in ("produce_ciiu_4711", "bcrp_pn01767am"))
        self.assertEqual(p["validacion"]["totales_conciliados"], 152)
        self.assertEqual(b["validacion"]["n"], 393)
        self.assertAlmostEqual(p["observaciones"][-1]["valor"], 2246.397538682)
        self.assertAlmostEqual(b["observaciones"][-1]["valor"], 229.604221584381)
