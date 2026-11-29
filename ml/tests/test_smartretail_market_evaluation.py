import json
import unittest

import numpy as np

from ml.smartretail.market_data import shift_month
from ml.smartretail import market_evaluation as evaluation


class MarketEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads(evaluation.PROTOCOL.read_bytes())

    def test_each_forecast_uses_only_information_at_cutoff(self):
        series = {"observaciones": [{"mes": shift_month("2015-01", i), "valor": float(i + 1)}
                                    for i in range(108)]}
        calls = []
        def predictor(train, model, config, steps):
            calls.append((model, len(train)))
            return np.arange(1, steps + 1) + train[-1]
        summary, points = evaluation.backtest(series, self.protocol, predictor)
        self.assertTrue(points)
        self.assertTrue(all(r["mae"] == 0 and r["n"] > 0 for r in summary))
        self.assertEqual(len(set(calls)), len(calls))  # un ajuste por origen/modelo, reutilizado
        for point in points:
            lag = int(point["escenario"] == evaluation.LAGGED)
            self.assertEqual(point["ultimo_mes_disponible"], shift_month(point["origen"], -lag))
            self.assertEqual(point["mes"], shift_month(point["origen"], point["horizonte_meses"]))

    def test_metrics_count_failures_and_mase_missing_denominator(self):
        rows = [{"pronostico": 12, "observado": 10, "escala_mase": 1},
                {"pronostico": 8, "observado": 12, "escala_mase": 0},
                {"pronostico": None, "observado": 12, "escala_mase": 1}]
        result = evaluation.metrics(rows)
        self.assertEqual(result, dict(n=2, fallidos=1, n_mase=1, mae=3, rmse=10**0.5, mase=2, sesgo=-1))

    def test_baseline_predictions(self):
        values = np.arange(1.0, 25.0)
        for model, expected in [("ultimo", [24, 24, 24]), ("estacional_12", [13, 14, 15]),
                                ("promedio_3", [23, 23, 23])]:
            np.testing.assert_array_equal(evaluation.forecast(values, model, self.protocol["models"][model], 3), expected)

    def test_model_selection_uses_lagged_and_failed_adjustments(self):
        baseline = "estacional_12"
        summary = []
        for s in [evaluation.PRIMARY, evaluation.LAGGED]:
            for h in (1, 2, 3):
                for m in self.protocol["models"]:
                    summary.append({"escenario": s, "horizonte_meses": h, "modelo": m,
                                    "mae": {"ets": 7, "holt_winters": 6, "sarima": 12,
                                            baseline: 10}.get(m, 12), "fallidos": int(m == "holt_winters")})
        self.assertEqual(evaluation.select(summary, self.protocol)[:2], ("ets", baseline))
        next(r for r in summary if (r["escenario"], r["horizonte_meses"], r["modelo"]) ==
             (evaluation.LAGGED, 3, "ets"))["mae"] = 11
        self.assertEqual(evaluation.select(summary, self.protocol)[:2], (baseline, baseline))
