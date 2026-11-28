"""Pronóstico retrospectivo de órdenes formalizadas; no usa el calendario de Olist."""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults
from threadpoolctl import threadpool_limits

from .data import END, MONTHS, START, sha256, verified_data, write_json

BUFFER = 7
SENSITIVITY_BUFFER = 30
FREQ = {"mensual": "ME", "semanal": "W-SUN"}
BASELINES = ("ultimo_periodo", "promedio_reciente", "ingenuo_estacional", "promedio_estacional")


@dataclass(frozen=True)
class Spec:
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0)
    calendar: bool = False


SPECS = {
    "mensual": {
        "ar1": Spec((1, 0, 0)),
        "nivel_ma1": Spec((0, 1, 1)),
        "ar1_calendario": Spec((1, 0, 0), calendar=True),
        "ar1_estacional12": Spec((1, 0, 0), (1, 0, 0, 12)),
    },
    "semanal": {
        "ar1": Spec((1, 0, 0)),
        "nivel_ma1": Spec((0, 1, 1)),
        "ar1_calendario": Spec((1, 0, 0), calendar=True),
        "ar2_calendario": Spec((2, 0, 0), calendar=True),
    },
}


def series_from_dates(dates: pd.Series, start: str = START, end: str = END) -> tuple[pd.Series, dict]:
    if dates.isna().any():
        raise ValueError("Hay órdenes sin una fecha analítica válida")
    counts = dates.dt.normalize().value_counts()
    daily = counts.reindex(pd.date_range(start, end, freq="D")).rename("ordenes_registradas")
    if daily.sum() != len(dates):
        raise ValueError("Hay órdenes fuera de la ventana")
    result = {name: daily.resample(freq).sum(min_count=1) for name, freq in FREQ.items()}
    weekly = result["semanal"]
    # Una semana cruza el límite inicial/final; nunca comparar un conteo parcial con uno completo.
    result["semanal"] = weekly.loc[
        ((weekly.index - pd.Timedelta(days=6)) >= pd.Timestamp(start)) & (weekly.index <= pd.Timestamp(end))
    ].asfreq(FREQ["semanal"])
    return daily, result


def available_through(releases: pd.DataFrame, origin: pd.Timestamp, lag: int) -> pd.Timestamp:
    """Último fin de mes disponible en un prefijo continuo, no un sello de publicación."""
    months = pd.PeriodIndex(releases["mes_origen"], freq="M")
    if not months.equals(MONTHS):
        raise ValueError("No se pueden construir cortes con lotes mensuales faltantes o desordenados")
    fit_months = months[months < origin.to_period("M")]
    if not len(fit_months):
        raise ValueError("El origen no tiene ningún mes de historia")
    for month, instant in zip(fit_months, releases["ultimo_proceso"].iloc[:len(fit_months)]):
        if pd.isna(instant) or instant + pd.Timedelta(days=lag) > origin:
            return (month - 1).end_time.normalize()
    return fit_months[-1].end_time.normalize()


def targets(origin: pd.Timestamp, freq: str) -> pd.DatetimeIndex:
    if freq == "mensual":
        return pd.date_range(origin, periods=1, freq=FREQ[freq])
    first_monday = origin + pd.Timedelta(days=(-origin.day_of_week) % 7)
    return pd.date_range(first_monday, periods=4, freq=FREQ[freq])


def calendar(index: pd.DatetimeIndex, freq: str) -> pd.DataFrame:
    if freq == "mensual":
        # Conteo lunes-viernes, NO días hábiles oficiales; sin feriados ni eventos aprendidos.
        workdays = [np.busday_count(x.replace(day=1).date(), (x + pd.Timedelta(days=1)).date()) for x in index]
        return pd.DataFrame({"lunes_a_viernes": workdays, "enero": index.month == 1,
                             "febrero": index.month == 2}, index=index, dtype=float)
    weeks = [pd.date_range(x - pd.Timedelta(days=6), periods=7) for x in index]
    phase = (index - pd.Timestamp("2000-01-01")).days * (2 * np.pi / 365.2425)
    return pd.DataFrame({"sin_anual": np.sin(phase), "cos_anual": np.cos(phase),
                         "fraccion_enero": [np.mean(w.month == 1) for w in weeks],
                         "fraccion_febrero": [np.mean(w.month == 2) for w in weeks]}, index=index)


def fit(train: pd.Series, spec: Spec, freq: str):
    if not len(train) or train.isna().any():
        raise ValueError("Entrenamiento con períodos no observados")
    exog = calendar(train.index, freq) if spec.calendar else None
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        result = SARIMAX(np.log1p(train), exog=exog, order=spec.order,
                         seasonal_order=spec.seasonal_order, trend="c" if spec.order[1] == 0 else "n"
                         ).fit(maxiter=140, disp=False)
    return result, sorted({str(w.message) for w in notices})


def forecast(result, index: pd.DatetimeIndex, spec: Spec, freq: str) -> pd.DataFrame:
    exog = calendar(index, freq) if spec.calendar else None
    prediction = result.get_forecast(steps=len(index), exog=exog)
    with np.errstate(over="raise", invalid="raise"):
        point = np.maximum(np.expm1(prediction.predicted_mean.to_numpy()), 0)
        lower, upper = np.maximum(np.expm1(prediction.conf_int(alpha=0.2).to_numpy().T), 0)
    values = pd.DataFrame({"pronostico": point, "inferior80": lower, "superior80": upper}, index=index)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("El pronóstico contiene resultados no finitos")
    return values


def simple_forecasts(train: pd.Series, future: pd.DatetimeIndex, freq: str) -> dict[str, pd.Series]:
    period = 12 if freq == "mensual" else 52
    offset = pd.offsets.MonthEnd if freq == "mensual" else lambda n: pd.Timedelta(weeks=n)
    previous = [train.reindex(future - offset(period * n)).to_numpy() for n in range(1, 4)]
    values = {
        "ultimo_periodo": train.iloc[-1],
        "promedio_reciente": train.iloc[-(3 if freq == "mensual" else 4):].mean(),
        "ingenuo_estacional": previous[0],
        "promedio_estacional": pd.DataFrame(previous).mean().to_numpy(),
    }
    return {key: pd.Series(x, index=future, dtype=float) for key, x in values.items()}


def backtest(series: pd.Series, releases: pd.DataFrame, year: int, freq: str,
             specs: dict[str, Spec], lag: int) -> tuple[pd.DataFrame, list]:
    records, diagnostics = [], []
    for origin in pd.date_range(f"{year}-01-01", periods=12, freq="MS"):
        cutoff = available_through(releases, origin, lag)
        train = series.loc[:cutoff]
        evaluation = targets(origin, freq)
        actual = series.reindex(evaluation)
        future = pd.date_range(train.index[-1], evaluation[-1], freq=FREQ[freq])[1:]
        if actual.isna().any() or not evaluation.isin(future).all():
            raise ValueError(f"Ventana incompleta: {freq}, {origin.date()}")

        def add(model: str, predictions: pd.DataFrame, converged: bool = True) -> None:
            for period, row in predictions.reindex(evaluation).iterrows():
                records.append({"origen": origin, "ultimo_lote": cutoff, "ultimo_entrenamiento": train.index[-1],
                                "frecuencia": freq, "periodo": period, "modelo": model,
                                "real": actual.loc[period], "convergio": converged, **row.to_dict()})

        for model, pred in simple_forecasts(train, future, freq).items():
            add(model, pred.to_frame("pronostico"))
        for model, spec in specs.items():
            try:
                result, notices = fit(train, spec, freq)
                converged = bool(result.mle_retvals["converged"])
                pred = forecast(result, future, spec, freq)
                add(model, pred, converged)
                if notices or not converged:
                    diagnostics.append({"origen": str(origin.date()), "modelo": model,
                                        "convergio": converged, "avisos": notices})
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
                diagnostics.append({"origen": str(origin.date()), "modelo": model, "error": str(exc)})
    return pd.DataFrame(records), diagnostics


def metrics(frame: pd.DataFrame, models, expected_points: int) -> dict:
    output = {}
    for name in models:
        rows = frame.loc[frame["modelo"].eq(name)].dropna(subset=["pronostico"])
        complete = len(rows) == expected_points
        stats = {"puntos": len(rows), "origenes": rows["origen"].nunique(), "completo": complete,
                 "origenes_convergentes": rows.loc[rows["convergio"], "origen"].nunique()}
        if complete:
            errors = rows["pronostico"] - rows["real"]
            stats.update(mae=float(errors.abs().mean()), rmse=float(np.sqrt(errors.pow(2).mean())),
                         sesgo=float(errors.mean()), wape=float(errors.abs().sum() / rows["real"].sum()))
            if "inferior80" in rows and rows["inferior80"].notna().all():
                stats["cobertura80"] = float(rows["real"].between(rows["inferior80"], rows["superior80"]).mean())
                stats["ancho_medio80"] = float((rows["superior80"] - rows["inferior80"]).mean())
        output[name] = stats
    return output


def acceptance(report: dict) -> dict:
    stats = report["prueba"][report["modelo_seleccionado"]]
    baseline = report["prueba"][report["baseline_seleccionado"]]
    best = min(report["prueba"][key]["mae"] for key in BASELINES)
    gates = {
        "12_origenes_convergentes_en_desarrollo": report["seleccion_dev_convergente"],
        "12_origenes_convergentes_en_prueba": stats["completo"] and stats["origenes_convergentes"] == 12,
        "mejora_mae_al_menos_5pct_vs_baseline_fijado": stats.get("mae", np.inf) <= 0.95 * baseline["mae"],
        "no_superado_por_otros_baselines_en_prueba": stats.get("mae", np.inf) <= best,
        "gana_al_menos_7_de_12_origenes": report["victorias_sobre_baseline"] >= 7,
        "cobertura_80_al_menos_60pct": stats.get("cobertura80", 0.0) >= 0.60,
        "ajuste_final_convergente": report["artefacto"]["convergio"],
    }
    return {"criterios": gates, "supera_criterios_retrospectivos": all(gates.values())}


def experiment(name: str) -> dict:
    path, df, releases, data_meta = verified_data(name, ["formalizacion"])
    out = path / "sarimax"
    out.mkdir(exist_ok=False)
    daily, all_series = series_from_dates(df["formalizacion"])
    daily.to_frame().assign(sin_registros=daily.isna()).to_csv(out / "diaria_cobertura.csv", index_label="fecha")
    report = {"schema": 1, "fuente_sha256": data_meta["fuente_sha256"],
              "datos_sha256": sha256(path / "datos.json"), "codigo_sha256": sha256(Path(__file__)),
              "versiones": {"pandas": pd.__version__, "numpy": np.__version__, "statsmodels": statsmodels.__version__},
              "desarrollo": 2024, "prueba_final": 2025, "demora_supuesta_dias": BUFFER,
              "sensibilidad_dias": SENSITIVITY_BUFFER, "frecuencias": {}}
    for freq, series in all_series.items():
        print(f"SARIMAX {freq}: comenzando orígenes 2024", flush=True)
        points = 12 if freq == "mensual" else 48
        series.to_csv(out / f"serie_{freq}.csv", index_label="fin_periodo", header=["ordenes_registradas"])
        dev, dev_notes = backtest(series, releases, 2024, freq, SPECS[freq], BUFFER)
        scores = metrics(dev, [*BASELINES, *SPECS[freq]], points)
        eligible = [m for m in SPECS[freq] if scores[m]["completo"] and scores[m]["origenes_convergentes"] == 12]
        if not eligible:
            # Evaluar el mejor ajuste completo para diagnóstico, aunque no sea utilizable.
            eligible = [m for m in SPECS[freq] if scores[m]["completo"]]
        if not eligible:
            raise RuntimeError(f"No hubo ningún candidato completo durante el desarrollo {freq}")
        chosen = min(eligible, key=lambda m: (scores[m]["mae"], m))
        baseline = min(BASELINES, key=lambda m: (scores[m]["mae"], m))
        print(f"SARIMAX {freq}: 2024 seleccionó {chosen} frente a {baseline}", flush=True)
        test, notes = backtest(series, releases, 2025, freq, {chosen: SPECS[freq][chosen]}, BUFFER)
        sensitivity, sens_notes = backtest(series, releases, 2025, freq, {chosen: SPECS[freq][chosen]}, SENSITIVITY_BUFFER)
        if "pronostico" not in test:
            raise RuntimeError("Backtest sin pronósticos")
        test = test.assign(error_absoluto=(test["pronostico"] - test["real"]).abs())
        per_origin = test.pivot_table(index="origen", columns="modelo", values="error_absoluto", aggfunc="mean")
        wins = int(per_origin[chosen].lt(per_origin[baseline]).sum()) if chosen in per_origin else 0

        fitted, final_notices = fit(series, SPECS[freq][chosen], freq)
        artifact = out / f"candidato_{freq}.pkl"
        with artifact.open("xb") as stream:
            fitted.save(stream)
        with artifact.open("rb") as stream:
            loaded = SARIMAXResults.load(stream)
        future = pd.date_range(series.index[-1], periods=3, freq=FREQ[freq])[1:]
        np.testing.assert_allclose(forecast(fitted, future, SPECS[freq][chosen], freq),
                                   forecast(loaded, future, SPECS[freq][chosen], freq), rtol=0, atol=1e-9)

        pd.concat([dev.assign(etapa="desarrollo"), test.assign(etapa="prueba"),
                   sensitivity.assign(etapa="sensibilidad")], ignore_index=True
                  ).to_csv(out / f"backtest_{freq}.csv", index=False)
        result = {
            "observaciones": len(series), "ordenes_en_periodos_completos": int(series.sum()),
            "periodos_no_observados": int(series.isna().sum()), "inicio": str(series.index[0].date()),
            "fin": str(series.index[-1].date()), "periodos_pronosticados_por_origen": points // 12,
            "especificaciones": {m: asdict(spec) for m, spec in SPECS[freq].items()},
            "modelo_seleccionado": chosen, "baseline_seleccionado": baseline,
            "seleccion_dev_convergente": scores[chosen]["origenes_convergentes"] == 12,
            "desarrollo": scores, "prueba": metrics(test, [*BASELINES, chosen], points),
            "sensibilidad": metrics(sensitivity, [*BASELINES, chosen], points),
            "victorias_sobre_baseline": wins, "diagnosticos": {
                "desarrollo": dev_notes, "prueba": notes, "sensibilidad": sens_notes, "ajuste_final": final_notices},
            "artefacto": {"archivo": artifact.name, "sha256": sha256(artifact), "recarga_verificada": True,
                          "convergio": bool(fitted.mle_retvals["converged"])},
        }
        result["aceptacion"] = acceptance(result)
        report["frecuencias"][freq] = result
        print(f"SARIMAX {freq}: MAE 2025 {result['prueba'][chosen].get('mae')}; {result['aceptacion']}", flush=True)
    report["archivos_sha256"] = {p.name: sha256(p) for p in sorted(out.iterdir())}
    write_json(out / "metricas.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    with threadpool_limits(limits=1):
        experiment(parser.parse_args().run)
