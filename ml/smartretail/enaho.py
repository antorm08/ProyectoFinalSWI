"""Lectura y unión ENAHO. Las claves se mantienen solo en memoria offline."""

from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from app.services.smartretail.sales_support import FEATURES
from ml.smartretail.verify_sources import MANIFEST, load_manifest, verify_source

KEY = ["conglome", "vivienda", "hogar", "codperso"]
HOME = KEY[:3]
INDEPENDENT = ["activida", "nconglome", "ubigeo", "e13b", "e17t", "factora07",
               "e6a", "e6b", "e8a", "e9a", "e1", "e1b", "e2", "e3", "e4a5"]
EMPLOYMENT = ["p506r4", "p507"]


def read_member(path: Path, basename: str, columns: list[str]) -> pd.DataFrame:
    with ZipFile(path) as archive, TemporaryFile() as contents:
        matches = [i for i in archive.infolist() if PurePosixPath(i.filename).name.casefold() == basename.casefold()]
        if len(matches) != 1 or matches[0].file_size > 1_050_000_000:
            raise ValueError(f"Miembro Stata ambiguo, ausente o excesivo: {basename}")
        with archive.open(matches[0]) as stream:
            copyfileobj(stream, contents, 1_048_576)
        contents.seek(0)
        with pd.read_stata(contents, iterator=True, convert_categoricals=False, chunksize=4096,
                           convert_dates=False, preserve_dtypes=False) as reader:
            available = {c.casefold(): c for c in reader.variable_labels()}
            if missing := set(columns) - available.keys():
                raise ValueError(f"Esquema incompatible en {basename}: faltan {sorted(missing)}")
            batches = []
            while True:
                try:
                    part = reader.read(4096, columns=[available[c] for c in columns])
                except StopIteration:
                    break
                if part.empty:
                    break
                batches.append(part)
            if not batches:
                raise ValueError(f"Stata vacío: {basename}")
            data = pd.concat(batches, ignore_index=True)
    data.columns = columns
    return data


def keys(data: pd.DataFrame, columns: list[str]) -> None:
    for name in columns:
        series = data[name]
        if is_numeric_dtype(series) or not series.astype("string").str.fullmatch(r"[0-9]+", na=False).all():
            raise ValueError(f"Clave no textual o incompleta: {name}")


def numeric(data: pd.DataFrame, columns: list[str]) -> None:
    for name in columns:
        if not is_numeric_dtype(data[name]):
            raise ValueError(f"Columna no numérica: {name}")


def join_main(independent: pd.DataFrame, employment: pd.DataFrame):
    keys(independent, KEY + ["activida"])
    keys(employment, KEY)
    numeric(employment, EMPLOYMENT)
    numeric(independent, [c for c in INDEPENDENT if c not in ("activida", "nconglome", "ubigeo")])
    if independent.duplicated(KEY + ["activida"]).any() or employment.duplicated(KEY).any():
        raise ValueError("Claves repetidas: no se admite multiplicar registros.")
    main = independent.loc[independent.activida.eq("1")]
    joined = main.merge(employment, on=KEY, how="left", validate="one_to_one", indicator=True)
    return joined, {"independiente": len(independent), "empleo": len(employment), "principal": len(main),
                    "sin_cruce_empleo": int(joined["_merge"].ne("both").sum())}


def integral(x, lo, hi):
    return x.between(lo, hi) & x.mod(1).eq(0)


def household_keys(data: pd.DataFrame):
    """Claves conservadoras: numeración anual y, si es válido, identificador del marco."""
    a = pd.MultiIndex.from_frame(data[HOME])
    b = pd.MultiIndex.from_arrays([data.nconglome, data.vivienda, data.hogar])
    valid = data.nconglome.astype("string").str.fullmatch(r"[0-9]*[1-9][0-9]*", na=False)
    return a, b, valid.to_numpy()


def remove_repeat_homes(reference: pd.DataFrame, comparison: pd.DataFrame):
    a, b, av = household_keys(reference)
    c, d, cv = household_keys(comparison)
    repeated = c.isin(a) | (d.isin(b[av]) & cv)
    return comparison.loc[~repeated].copy(), int(repeated.sum())


def retail(joined: pd.DataFrame, counts: dict, classes: set[str], year: int, *, require_sales: bool = True):
    x = joined.loc[joined["_merge"].eq("both")].copy()
    x = x.loc[x.p507.isin([1, 2])]
    counts["ocupacion_elegible"] = len(x)
    x = x.loc[x.e13b.eq(2)].copy()
    counts["compra_venta"] = len(x)
    x["ciiu4"] = x.p506r4.where(integral(x.p506r4, 4700, 4799)).astype("Int64").astype("string")
    x = x.loc[x.ciiu4.isin(classes)].copy()
    counts["minorista"] = len(x)
    counts["salto_local"] = int(x.e2.isin([1, 2, 3, 4, 5]).sum())
    counts["local_salto_inconsistente"] = int((x.e2.isin([1, 2, 3, 4, 5]) & (x.e3.notna() | x.e4a5.notna())).sum())
    counts["ventas_cero_observadas"] = int(x.e17t.eq(0).sum())
    valid_sales = integral(x.e17t, 0, 999998)  # 999999: centinela oficial de ambos diccionarios
    counts["ventas_validas"] = int(valid_sales.sum())
    if require_sales:
        x = x.loc[valid_sales].copy()
    else:
        x["e17t"] = x.e17t.where(valid_sales)
    valid_age = integral(x.e6a, 0, 98) & integral(x.e6b, 0, 11)
    # 2024 documenta 99 como centinela de e8a; es conservador excluirlo también en 2025.
    valid = {
        "antiguedad_meses": valid_age, "personas_ocupadas": integral(x.e8a, 1, 98),
        "meses_operados_12m": integral(x.e9a, 0, 12), "registro": integral(x.e1, 1, 3),
        "contabilidad": integral(x.e1b, 1, 4), "lugar": integral(x.e2, 1, 11),
        "departamento": x.ubigeo.astype("string").str.fullmatch(r"(?:0[1-9]|1[0-9]|2[0-5])\d{4}", na=False),
    }
    counts["predictores_invalidos_por_campo"] = {k: int((~v).sum()) for k, v in valid.items()}
    required = valid if require_sales else {k: v for k, v in valid.items() if k != "departamento"}
    x = x.loc[pd.DataFrame(required).all(axis=1)].copy()
    x["antiguedad_meses"] = x.e6a * 12 + x.e6b
    x["personas_ocupadas"] = x.e8a
    x["meses_operados_12m"] = x.e9a
    x["departamento"] = x.ubigeo.str[:2].where(valid["departamento"])
    for target, source in [("registro", "e1"), ("contabilidad", "e1b"), ("lugar", "e2")]:
        x[target] = x[source].astype(int).astype(str)
    x["peso"] = x.factora07.where(np.isfinite(x.factora07) & x.factora07.gt(0))
    x["grupo"] = "m:" + x.nconglome.where(
        x.nconglome.astype("string").str.fullmatch(r"[0-9]*[1-9][0-9]*", na=False)
    )
    x["grupo"] = x.grupo.fillna("c:" + x.conglome)
    counts["peso_invalido"] = int(x.peso.isna().sum())
    counts["elegibles"] = len(x)
    return x[KEY + ["nconglome", "grupo", "e17t", "peso"] + FEATURES].copy()


def prepare(root: Path, *, require_sales: bool = True):
    _, manifest = load_manifest(MANIFEST)
    sources = {s.id: s for s in manifest if ("M1" if require_sales else "M4") in s.modules}
    for s in sources.values():
        verify_source(root, s)
    results, counts, titles, all_homes = {}, {}, {}, {}
    for year in (2024, 2025):
        a = root / sources[f"enaho-{year}-independiente"].file
        b = root / sources[f"enaho-{year}-empleo"].file
        independent = read_member(a, f"enaho04-{year}-1-preg-1-a-13.dta", KEY + INDEPENDENT)
        employment = read_member(b, f"enaho01a-{year}-500.dta", KEY + ["nconglome"] + EMPLOYMENT)
        table = read_member(b, "enaho_tabla_ciiu_rev4.dta", ["codrev4", "rnombre"])
        catalog = table.loc[table.codrev4.astype("string").str.fullmatch(r"47\d{2}", na=False)]
        if catalog.codrev4.duplicated().any() or not len(catalog):
            raise ValueError("Clasificador CIIU 47 incompatible")
        titles[year] = dict(zip(catalog.codrev4, catalog.rnombre))
        all_homes[year] = employment
        joined, counts[year] = join_main(independent, employment[KEY + EMPLOYMENT])
        results[year] = retail(joined, counts[year], set(titles[year]), year, require_sales=require_sales)
    if titles[2024].keys() != titles[2025].keys():
        raise ValueError("Clases CIIU 47 no comparables")
    results[2025], n = remove_repeat_homes(all_homes[2024], results[2025])
    counts[2025]["excluidos_hogar_repetido"] = n
    for year in results:
        counts[year]["cohorte_final"] = len(results[year])
    return results, counts, titles[2024], {s.id: s.sha256 for s in sources.values()}
