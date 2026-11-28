"""Capa auditable de órdenes y disponibilidad aproximada para los experimentos."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "commerceai_peru_consolidacion" / "salidas"
OUTPUT = ROOT / "data" / "peru_compras"
START, END = "2022-01-01", "2025-12-31"
MONTHS = pd.period_range(START, END, freq="M")
ORDERS = "ordenes.csv.gz"
RELEASES = "lotes_mensuales.csv"
SOURCE_FIELDS = [
    "FUENTE_MES", "FUENTE_ARCHIVO", "ORDEN_ELECTRÓNICA", "RUC_PROVEEDOR",
    "RUC_ENTIDAD", "ACUERDO_MARCO", "TIPO_PROCEDIMIENTO", "ESTADO_ORDEN_ELECTRÓNICA",
    "FECHA_FORMALIZACIÓN", "FECHA_PROCESO", "FECHA_ÚLTIMO_ESTADO", "SUB_TOTAL", "IGV", "TOTAL",
]
DATE_FIELDS = {
    "FECHA_FORMALIZACIÓN": "formalizacion", "FECHA_PROCESO": "proceso",
    "FECHA_ÚLTIMO_ESTADO": "ultimo_estado",
}
CODE = r"^((?:[A-Z]+-)+\d{4}-\d+)\s+"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def run_path(name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,59}", name):
        raise ValueError("Usa un identificador de corrida con letras, números, guiones o _")
    path = (OUTPUT / name).resolve()
    if not path.is_relative_to(ROOT.resolve()) or path != ROOT.resolve() / "data" / "peru_compras" / name:
        raise ValueError("La salida debe estar en data/peru_compras/ sin redirecciones")
    return path


def parse_date(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Interpretación explícita y sin inferencia ambigua MM/DD."""
    iso = values.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
    dmy = values.str.fullmatch(r"\d{1,2}/\d{2}/\d{4} \d{2}:\d{2}")
    parsed = pd.to_datetime(values.where(iso), format="%Y-%m-%d %H:%M:%S", errors="coerce")
    parsed.loc[dmy] = pd.to_datetime(values.loc[dmy], format="%d/%m/%Y %H:%M", errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"Fecha inválida en {values.name}: {parsed.isna().sum()} filas")
    return parsed, dmy


def cents(values: pd.Series) -> pd.Series:
    if not values.str.fullmatch(r"[0-9]+(?:\.[0-9]{1,2})?").all():
        raise ValueError(f"Importe inválido en {values.name}")
    parts = values.str.extract(r"^([0-9]+)(?:\.([0-9]{1,2}))?$")
    return parts[0].astype("int64") * 100 + parts[1].fillna("").str.ljust(2, "0").astype("int64")


def derive(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.rename(columns={
        "FUENTE_MES": "mes_origen", "FUENTE_ARCHIVO": "archivo_origen",
        "ORDEN_ELECTRÓNICA": "orden", "RUC_PROVEEDOR": "ruc_proveedor",
        "RUC_ENTIDAD": "ruc_entidad", "ACUERDO_MARCO": "acuerdo",
        "TIPO_PROCEDIMIENTO": "procedimiento", "ESTADO_ORDEN_ELECTRÓNICA": "estado",
    }).copy()
    if df["orden"].eq("").any() or df["orden"].duplicated().any():
        raise ValueError("Órdenes vacías o repetidas")
    for col in ("ruc_proveedor", "ruc_entidad"):
        if not df[col].str.fullmatch(r"[0-9]{11}").all():
            raise ValueError(f"Formato de identificador inválido: {col}")
    formats = {}
    for raw_col, typed_col in DATE_FIELDS.items():
        df[typed_col], dmy = parse_date(df.pop(raw_col))
        formats[typed_col] = df.loc[dmy, "mes_origen"].value_counts().sort_index().to_dict()
    if not df["formalizacion"].dt.strftime("%Y-%m").eq(df["mes_origen"]).all():
        raise ValueError("Mes de formalización diferente del mes de origen después del parseo")
    if not ((df["formalizacion"] <= df["ultimo_estado"]) & (df["ultimo_estado"] < df["proceso"])).all():
        raise ValueError("Orden cronológico de fechas inválido")
    for name in ("SUB_TOTAL", "IGV", "TOTAL"):
        df[name.lower() + "_centimos"] = cents(df.pop(name))
    if not (df["sub_total_centimos"] + df["igv_centimos"]).eq(df["total_centimos"]).all():
        raise ValueError("Importes sin conciliar")
    if df["total_centimos"].le(0).any():
        raise ValueError("TOTAL debe ser positivo")
    df["codigo_acuerdo"] = df["acuerdo"].str.extract(CODE, expand=False).fillna("")
    df["familia"] = df["acuerdo"].str.replace(CODE, "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    if df["familia"].eq("").any():
        raise ValueError("Familia vacía después de normalizar")
    return df, formats


def prepare(name: str) -> dict:
    out = run_path(name)
    if out.exists():
        raise FileExistsError(f"Ya existe la corrida {out}; elige otro identificador")
    manifest_path = INPUT / "manifiesto_consolidacion.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = INPUT / "ordenes_peru_compras_2022_2025_COMPLETO.csv"
    digest = sha256(source)
    if (digest != manifest["sha256_salida"] or manifest["salida"] != source.name
            or manifest["estado"] != "COMPLETO"):
        raise ValueError("El CSV completo no coincide con su manifiesto")
    raw = pd.read_csv(source, usecols=SOURCE_FIELDS, sep=";", encoding="utf-8-sig",
                      dtype=str, keep_default_na=False)
    df, formats = derive(raw)
    by_month = df.groupby("mes_origen", sort=True)
    releases = by_month.agg(
        archivo=("archivo_origen", "first"), n_archivos=("archivo_origen", "nunique"),
        n_ordenes=("orden", "size"), ultimo_proceso=("proceso", "max"),
    )
    sources = {f["mes"]: (f["archivo"], f["filas"]) for f in manifest["fuentes"]}
    actual = dict(zip(releases.index, zip(releases["archivo"], releases["n_ordenes"])))
    if (list(releases.index) != list(MONTHS.astype(str)) or actual != sources
            or not releases["n_archivos"].eq(1).all() or len(df) != manifest["total_registros"]):
        raise ValueError("Cobertura, procedencia o conteos inconsistentes")

    out.mkdir(parents=True)
    df.to_csv(out / ORDERS, index=False, mode="x", compression={"method": "gzip", "compresslevel": 4, "mtime": 1})
    releases.drop(columns="n_archivos").to_csv(out / RELEASES, mode="x")
    daily = df["formalizacion"].dt.normalize().value_counts().reindex(pd.date_range(START, END))
    summary = {
        "schema": 1, "python": platform.python_version(), "pandas": pd.__version__,
        "fuente_sha256": digest, "manifiesto_sha256": sha256(manifest_path),
        "codigo_sha256": sha256(Path(__file__)), "n_ordenes": len(df),
        "meses": len(releases), "periodo": [START, END],
        "formato_dmy_por_mes": formats, "familias_descriptivas": df["familia"].nunique(),
        "dias_sin_registros_por_anio": daily.isna().groupby(daily.index.year).sum().to_dict(),
        "total_centimos": int(df["total_centimos"].sum()),
        "artefactos_sha256": {item: sha256(out / item) for item in (ORDERS, RELEASES)},
    }
    write_json(out / "datos.json", summary)
    return summary


def verified_data(name: str, fields: list[str]) -> tuple[Path, pd.DataFrame, pd.DataFrame, dict]:
    path = run_path(name)
    meta = json.loads((path / "datos.json").read_text(encoding="utf-8"))
    if meta["schema"] != 1 or any(sha256(path / item) != meta["artefactos_sha256"][item] for item in (ORDERS, RELEASES)):
        raise ValueError("La capa derivada no coincide con datos.json")
    date_cols = set(fields).intersection(DATE_FIELDS.values())
    dtypes = {col: ("int64" if col.endswith("_centimos") else str) for col in fields if col not in date_cols}
    df = pd.read_csv(path / ORDERS, usecols=fields, dtype=dtypes, keep_default_na=False,
                     parse_dates=list(date_cols), date_format="%Y-%m-%d %H:%M:%S")
    releases = pd.read_csv(path / RELEASES, dtype={"mes_origen": str}, parse_dates=["ultimo_proceso"])
    return path, df, releases, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    print(json.dumps(prepare(parser.parse_args().run), ensure_ascii=False, indent=2))
