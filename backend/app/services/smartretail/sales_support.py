"""Reglas de soporte derivadas solo del entrenamiento y sin claves de encuesta."""

import pandas as pd

NUMERIC = ["antiguedad_meses", "personas_ocupadas", "meses_operados_12m"]
CATEGORICAL = ["ciiu4", "departamento", "registro", "contabilidad", "lugar"]
FEATURES = NUMERIC + CATEGORICAL
LIMITS = [
    "Referencia estadística de ventas declaradas del mes anterior; no pronostica las ventas de un negocio.",
    "No estima utilidad, no garantiza ingresos y no debe usarse para evaluar crédito.",
    "ENAHO 2024 es desarrollo. ENAHO 2025 ya se exploró: comparación retrospectiva, no validación independiente.",
    "Las ventas altas pueden quedar muy subestimadas. No se publican intervalos de predicción.",
]


def fit_support(x: pd.DataFrame, protocol: dict) -> dict:
    minimum = protocol["categoria_min"]
    group = protocol["ciiu3_lugar_min"]
    # Nunca publicar conteos pequeños, solo categorías/grupos que superaron el mínimo.
    combos = (x.ciiu4.str[:3] + ":" + x.lugar).value_counts()
    return {
        "categorias": {col: sorted(x[col].value_counts().loc[lambda s: s.ge(minimum)].index.tolist())
                       for col in CATEGORICAL},
        "rangos": {col: [int(x[col].quantile(p, interpolation="nearest")) for p in protocol["rango_percentiles"]]
                   for col in NUMERIC},
        "cruces": {k: ("100_o_mas" if v >= 100 else f"{group}_a_99") for k, v in combos.items() if v >= group},
        "min_categoria": minimum, "min_cruce": group,
    }


def support_mask(x: pd.DataFrame, rule: dict):
    mask = (x.ciiu4.str[:3] + ":" + x.lugar).isin(rule["cruces"])
    for col, values in rule["categorias"].items():
        mask &= x[col].isin(values)
    for col, (lo, hi) in rule["rangos"].items():
        mask &= x[col].between(lo, hi)
    return mask


def reasons(x: dict, rule: dict) -> list[str]:
    result = [f"Categoría con pocos antecedentes: {col}." for col, values in rule["categorias"].items()
              if x[col] not in values]
    result.extend(f"Valor fuera del intervalo observado de soporte: {col}." for col, (lo, hi) in rule["rangos"].items()
                  if not lo <= x[col] <= hi)
    if f"{x['ciiu4'][:3]}:{x['lugar']}" not in rule["cruces"]:
        result.append("La combinación de grupo comercial y lugar tiene pocos antecedentes.")
    return result
