"""Pruebas de M1 sobre registros peruanos; no producen artefactos de servicio."""
import json
import os
import unittest

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml.peru.data import INPUT, run_path, sha256
from ml.peru.montos import (BASELINES, FEATURES, FIELDS, FINAL, LAG, QUARTERS, SPECS,
                            admissible_baselines, feature_frame, metrics, model_for, predict, read_orders, split_asof)


class ModelContract(unittest.TestCase):
    def test_especificaciones_excluyen_fechas_identificadores_e_importes(self):
        for cols, log in SPECS.values():
            model_for(cols, log)
            self.assertIn(cols, (FEATURES[:1], FEATURES))
        for prohibited in ("y", "total_centimos", "sub_total_centimos", "igv_centimos",
                           "procedimiento", "formalizacion", "proceso", "orden", "ruc_proveedor"):
            with self.assertRaises(ValueError):
                model_for((*FEATURES, prohibited), False)
        self.assertNotIn("sub_total_centimos", FIELDS)
        self.assertNotIn("igv_centimos", FIELDS)


@unittest.skipUnless(os.environ.get("COMMERCEAI_MONTOS_RUN"), "Requiere la corrida local de M1")
class RealOrders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path, cls.orders, cls.releases, cls.meta = read_orders(os.environ["COMMERCEAI_MONTOS_RUN"])
        cls.out = cls.path / "montos"
        cls.report = json.loads((cls.out / "metricas.json").read_text(encoding="utf-8"))

    def test_unicidad_soles_junio_y_procedencia(self):
        orders = self.orders
        self.assertEqual(len(orders), 448_009)
        self.assertEqual(orders["orden"].nunique(), len(orders))
        self.assertEqual(orders.loc[orders["mes_origen"].eq("2024-06")].shape[0], 7_880)
        self.assertEqual({col: values.get("2024-06") for col, values in self.meta["formato_dmy_por_mes"].items()},
                         {"formalizacion": 7880, "proceso": 7880, "ultimo_estado": 7880})
        self.assertEqual(orders["total_centimos"].sum(), 759_341_840_943)
        np.testing.assert_array_equal(np.rint(orders["y"] * 100), orders["total_centimos"])
        self.assertEqual(orders["familia"].nunique(), 33)
        self.assertEqual(self.meta["fuente_sha256"], sha256(INPUT / "ordenes_peru_compras_2022_2025_COMPLETO.csv"))

    def test_cortes_purga_y_prueba_intacta(self):
        for start, end in [*zip(QUARTERS, QUARTERS[1:]), FINAL]:
            train, cases, audit = split_asof(self.orders, self.releases, start, end)
            self.assertTrue(train.index.intersection(cases.index).empty)
            release = train["mes_origen"].map(self.releases.set_index("mes_origen")["ultimo_proceso"])
            self.assertTrue(release.add(pd.Timedelta(days=LAG)).lt(pd.Timestamp(start)).all())
            self.assertTrue(train["formalizacion"].lt(start).all())
            self.assertTrue(cases["formalizacion"].ge(start).all() and cases["formalizacion"].lt(end).all())
            self.assertGreater(audit["no_disponibles_al_corte"], 0)
        self.assertEqual(len(cases), 91_110)

    def test_baselines_no_ven_montos_post_y_degradan_para_desconocidos(self):
        train = self.orders[self.orders["formalizacion"].dt.year.eq(2022)]
        cases = self.orders[self.orders["formalizacion"].dt.year.eq(2025)].iloc[:3000].copy()
        original = admissible_baselines(train, cases)
        perturbed = admissible_baselines(train, cases.assign(y=np.nan, procedimiento=""))
        for key in BASELINES:
            np.testing.assert_array_equal(original[key], perturbed[key])
        fallback = admissible_baselines(train, cases.assign(familia="", ruc_entidad=""))
        np.testing.assert_array_equal(fallback["mediana_familia_entidad"], fallback["mediana_global"])
        self.assertGreater(np.unique(original["mediana_familia"]).size, 1)

    def test_transformacion_recarga_e_inferencia_reproducible(self):
        out = self.out
        artifact = out / "candidato_offline.joblib"
        for file, digest in self.report["archivos_sha256"].items():
            self.assertEqual(sha256(out / file), digest)
        saved = joblib.load(artifact)
        spec = saved["seleccion"]
        train, cases, _ = split_asof(self.orders, self.releases, *FINAL)
        cols = spec["variables"]
        actual = cases.iloc[:5000]
        with threadpool_limits(limits=2):
            saved_p = predict(saved["pipeline"], actual, cols, saved["familias_conocidas"], saved["mediana_global"])
            rebuilt = model_for(cols, spec["log1p"]).fit(feature_frame(train, cols), train["y"])
            new_p = predict(rebuilt, actual.assign(y=np.nan), cols, saved["familias_conocidas"], saved["mediana_global"])
        np.testing.assert_allclose(saved_p, new_p, atol=1e-9, rtol=0)
        self.assertTrue(np.isfinite(saved_p).all() and (saved_p > 0).all())
        self.assertGreater(np.unique(saved_p).size, 1)
        encoded = getattr(rebuilt, "regressor_", rebuilt).steps[0][1]
        missing = actual.iloc[:2].assign(familia="", ruc_entidad="")
        self.assertTrue(np.isnan(encoded.transform(feature_frame(missing, cols))).all())
        with threadpool_limits(limits=2):
            missing_p = predict(rebuilt, missing, cols, saved["familias_conocidas"], saved["mediana_global"])
        np.testing.assert_array_equal(missing_p, np.full(2, saved["mediana_global"]))

    def test_metricas_salen_del_archivo_de_prueba_y_no_publican_el_condicional(self):
        predictions = pd.read_csv(self.out / "predicciones_2025.csv.gz")
        for key, report in self.report["prueba"].items():
            measured = metrics(predictions["y"], predictions[key])
            self.assertEqual(measured["n"], 91_110)
            for field in ("mae_pen", "rmse_pen", "medae_pen", "r2"):
                self.assertAlmostEqual(measured[field], report[field], places=7)
        self.assertNotIn("condicional_procedimiento_observado", predictions)
        self.assertFalse(self.report["integrado"])


if __name__ == "__main__":
    unittest.main()
