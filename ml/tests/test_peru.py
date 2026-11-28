"""Controles de las capas peruanas; los experimentos no entrenan con fixtures."""
import json
import os
import unittest

import pandas as pd

from ml.peru.data import INPUT, MONTHS, SOURCE_FIELDS, cents, derive, parse_date, run_path, sha256, verified_data
from ml.peru.demand import BUFFER, available_through, series_from_dates, targets
from ml.peru.sellers import FEATURES, profiles_for_year

CSV = INPUT / "ordenes_peru_compras_2022_2025_COMPLETO.csv"
RUN = os.environ.get("COMMERCEAI_PERU_RUN")


class DatesAndAmounts(unittest.TestCase):
    def test_junio_se_interpreta_en_orden_dia_mes(self):
        raw = pd.Series(["30/06/2024 23:05", "3/06/2024 00:00", "2024-06-30 23:05:00"])
        parsed, dmy = parse_date(raw)
        self.assertEqual(parsed.dt.strftime("%Y-%m-%d").tolist(), ["2024-06-30", "2024-06-03", "2024-06-30"])
        self.assertEqual(dmy.tolist(), [True, True, False])
        with self.assertRaisesRegex(ValueError, "Fecha inválida"):
            parse_date(pd.Series(["31/06/2024 00:00"]))

    def test_centimos_no_imputan_igv(self):
        self.assertEqual(cents(pd.Series(["0", "1673.8", "10972.70"])).tolist(), [0, 167380, 1097270])
        with self.assertRaisesRegex(ValueError, "Importe inválido"):
            cents(pd.Series(["1.000"]))

    def test_ruta_de_corrida_no_acepta_traversal(self):
        with self.assertRaises(ValueError):
            run_path("../salidas")
        with self.assertRaises(ValueError):
            run_path(r"data\peru")

    def test_semanas_lunes_a_domingo_de_horizonte_completo(self):
        weeks = targets(pd.Timestamp("2025-12-01"), "semanal")
        self.assertEqual([d.day for d in weeks], [7, 14, 21, 28])


@unittest.skipUnless(CSV.is_file(), "Dataset oficial local no disponible")
class OrdersReadOnly(unittest.TestCase):
    def test_recorte_derivado_basado_en_archivo_real(self):
        raw = pd.read_csv(CSV, usecols=SOURCE_FIELDS, sep=";", nrows=30, dtype=str, keep_default_na=False)
        derived, formats = derive(raw)
        self.assertEqual(len(derived), len(raw))
        self.assertTrue(derived["formalizacion"].dt.strftime("%Y-%m").eq("2022-01").all())
        self.assertTrue(derived["ruc_proveedor"].str.fullmatch(r"[0-9]{11}").all())
        self.assertTrue(all(not mapping for mapping in formats.values()))
        self.assertTrue(derived["sub_total_centimos"].add(derived["igv_centimos"]).eq(derived["total_centimos"]).all())


@unittest.skipUnless(RUN, "Define COMMERCEAI_PERU_RUN después de ejecutar los experimentos")
class RealExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cols = ["orden", "ruc_proveedor", "ruc_entidad", "formalizacion", "total_centimos", "familia", "estado"]
        cls.run_dir, cls.orders, cls.releases, cls.data = verified_data(RUN, cols)

    def test_cobertura_completa_y_ausencia_no_imputada(self):
        daily, series = series_from_dates(self.orders["formalizacion"])
        self.assertEqual(len(daily), 1461)
        self.assertEqual(int(daily.isna().sum()), 322)
        self.assertEqual(len(series["mensual"]), 48)
        self.assertEqual(int(series["mensual"].sum()), 448_009)
        self.assertEqual(int(series["mensual"].loc["2024-06-30"]), 7_880)
        self.assertEqual(int(self.orders["total_centimos"].sum()), 759_341_840_943)
        self.assertEqual(self.orders["orden"].nunique(), len(self.orders))
        self.assertEqual(self.data["fuente_sha256"], sha256(CSV))

    def test_corte_asof_excluye_mes_generado_despues_del_origen(self):
        self.assertEqual(available_through(self.releases, pd.Timestamp("2025-01-01"), BUFFER),
                         pd.Timestamp("2024-11-30"))
        self.assertEqual(len(MONTHS), len(self.releases))
        late = self.releases.copy()
        late.loc[late["mes_origen"].eq("2024-10"), "ultimo_proceso"] = pd.Timestamp("2025-01-05")
        self.assertEqual(available_through(late, pd.Timestamp("2025-01-01"), BUFFER), pd.Timestamp("2024-09-30"))

    def test_backtests_no_usaron_periodos_futuros_y_artefactos_verificados(self):
        for module in ("sarimax", "kmeans"):
            path = self.run_dir / module
            report = json.loads((path / "metricas.json").read_text(encoding="utf-8"))
            self.assertEqual(report["fuente_sha256"], self.data["fuente_sha256"])
            for name, digest in report["archivos_sha256"].items():
                self.assertEqual(sha256(path / name), digest)
        for freq, points in (("mensual", 12), ("semanal", 48)):
            predictions = pd.read_csv(self.run_dir / "sarimax" / f"backtest_{freq}.csv",
                                      parse_dates=["origen", "ultimo_lote", "ultimo_entrenamiento", "periodo"])
            self.assertTrue((predictions["ultimo_entrenamiento"] <= predictions["ultimo_lote"]).all())
            self.assertTrue((predictions["ultimo_lote"] < predictions["origen"]).all())
            self.assertTrue((predictions["origen"] <= predictions["periodo"]).all())
            final = predictions[predictions["etapa"].eq("prueba")]
            self.assertTrue(final["origen"].dt.year.eq(2025).all())
            self.assertEqual(final["periodo"].nunique(), points)
            self.assertEqual(final["origen"].nunique(), 12)

    def test_perfiles_anuales_sin_mezclar_datos_2025(self):
        frame, audit = profiles_for_year(self.orders, 2024)
        other, other_audit = profiles_for_year(self.orders, 2025)
        self.assertEqual(list(frame.columns), FEATURES)
        self.assertTrue(frame.index.is_unique and other.index.is_unique)
        self.assertTrue(frame["meses_activos"].between(1, 12).all() and frame["n_ordenes"].ge(5).all())
        self.assertEqual((audit["ordenes_observadas"], other_audit["ordenes_observadas"]), (102_901, 91_110))


if __name__ == "__main__":
    unittest.main()
