"""Ingesta offline de los snapshots fijados de comercio peruano."""

import argparse
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from ml.smartretail.verify_sources import MANIFEST, load_manifest, verify_source


MONTHS = {alias: i for i, aliases in enumerate([
    ("ene", "jan"), ("feb",), ("mar",), ("abr", "apr"), ("may",), ("jun",),
    ("jul",), ("ago", "aug"), ("sep", "set"), ("oct",), ("nov",), ("dic", "dec"),
], 1) for alias in aliases}
PRODUCE_CIIU = ("4711", "4719", "4752", "4759", "4761", "4772")
PRODUCE_SHEET = "Nivel de Ventas  por CIIU"
BCRP_CODES = ("PN01767AM", "PN42684EM", "PN42693EM")
SPECS = {
    "produce_ciiu_4711": {
        "id": "produce-retail-2026-08", "unidad": "PEN_MILLONES", "desde": "2014-01", "hasta": "2026-08",
        "n": 152, "edicion": "Agosto 2026",
        "fecha_publicacion": "2026-10-05",
        "publicacion_nota": "Fecha de publicación de la página del boletín (actualizada 05/11/2026); no es un vintage por observación.",
        "nota": "Ventas nominales de supermercados e hipermercados cubiertos por PRODUCE; no son ventas de bodegas. Cambio de muestra en 2016.",
    },
    "bcrp_pn01767am": {
        "id": "bcrp-comercio-2026-09", "unidad": "INDICE_2007_100", "desde": "1994-01", "hasta": "2026-09",
        "n": 393, "edicion": "Actualización de noviembre 2026",
        "fecha_publicacion": "2026-11-20",
        "publicacion_nota": "Última actualización indicada por BCRPData para PN01767AM; no es un vintage por observación.",
        "nota": "Índice del sector comercio (2007=100); no es un importe en soles ni un pronóstico de una tienda.",
    },
}


def month_key(value: str) -> int:
    if not re.fullmatch(r"[0-9]{4}-(?:0[1-9]|1[0-2])", value):
        raise ValueError(f"mes ISO inválido: {value}")
    y, m = map(int, value.split("-"))
    if not y:
        raise ValueError("año cero")
    return y * 12 + m - 1


def shift_month(value: str, n: int) -> str:
    year, month = divmod(month_key(value) + n, 12)
    return f"{year:04d}-{month + 1:02d}"


def normalize_month(token: str, year: int | None = None) -> str:
    """Acepta Ene, Agost, Set, Apr y rótulos BCRP como Ene.1994."""
    match = re.fullmatch(r"([a-z]+)[.\s-]*(\d{4})?", token.strip().casefold())
    if not match or match[1][:3] not in MONTHS:
        raise ValueError(f"mes no reconocido: {token}")
    supplied = int(match[2]) if match[2] else year
    if not supplied or (year is not None and supplied != year):
        raise ValueError(f"año ambiguo: {token}")
    return f"{supplied:04d}-{MONTHS[match[1][:3]]:02d}"


def positive(value: object, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: valor faltante o no numérico: {value!r}") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError(f"{context}: valor no finito o no positivo: {value!r}")
    return number


def continuous(points: list[tuple[str, float]]) -> list[tuple[str, float]]:
    if not points:
        raise ValueError("serie vacía")
    ordered = sorted(points, key=lambda p: month_key(p[0]))
    keys = [month_key(m) for m, _ in ordered]
    if len(set(keys)) != len(keys):
        raise ValueError("mes duplicado")
    if keys[-1] - keys[0] + 1 != len(keys):
        raise ValueError("hueco mensual en la serie")
    return ordered


def produce_rows(rows):
    """Lee la tabla principal; devuelve puntos 4711 en millones y diagnósticos."""
    rows = list(rows)
    if len(rows) <= 6 or "Años / Mes" != str(rows[5][1]).strip():
        raise ValueError("cabecera PRODUCE incompatible")
    for column, code in zip(rows[5][3:9], PRODUCE_CIIU, strict=True):
        if not re.search(rf"\bCIIU\s+{code}\b", str(column)):
            raise ValueError(f"columna CIIU {code} ausente o reordenada")
    if "Miles" not in str(rows[3][1]) or str(rows[6][2]).strip() != "TOTAL":
        raise ValueError("unidad o columna TOTAL de PRODUCE incompatible")
    year = None
    points = []
    max_difference = 0.0
    annual = 0
    for row in rows[7:]:
        label = str(row[1]).strip()
        if not label:
            if any(str(v).strip() for v in row[2:9]):
                raise ValueError("fila de valores sin fecha")
            continue
        if label.casefold().startswith("nota"):
            break
        year_label = re.fullmatch(r"(20\d{2})(?:[.\s].*)?", label)
        if year_label:
            year = int(year_label[1])
            annual += 1
            continue
        month = normalize_month(label, year)
        numbers = [positive(v, month) for v in row[2:9]]
        if len(numbers) != 7:
            raise ValueError(f"{month}: se requieren TOTAL y seis clases")
        difference = abs(numbers[0] - sum(numbers[1:]))
        max_difference = max(max_difference, difference)
        if difference > 1:
            raise ValueError(f"{month}: TOTAL no concilia con las clases ({difference:.2f} miles PEN)")
        # Los valores centinela del anexo anterior tenían escala incompatible.
        if min(numbers) < 1_000:
            raise ValueError(f"{month}: escala anómala en el anexo de PRODUCE")
        points.append((month, numbers[1] / 1000))
    return continuous(points), {
        "filas_anuales_ignoradas": annual, "totales_conciliados": len(points),
        "max_diferencia_total_miles_pen": max_difference,
    }


def read_produce(path: Path):
    try:
        import xlrd
    except ImportError as exc:
        raise ValueError("instala xlrd==2.0.2 en el entorno offline de ML") from exc
    with xlrd.open_workbook(file_contents=path.read_bytes()) as workbook:
        sheet = workbook.sheet_by_name(PRODUCE_SHEET)
        return produce_rows(sheet.row_values(i) for i in range(sheet.nrows))


def read_bcrp(path: Path):
    doc = json.loads(path.read_bytes())
    series = doc["config"]["series"]
    # La API no incluye códigos en el encabezado; contrastar el orden del URL
    # fijado con nombres/unidades antes de usar una posición en values.
    names = [s["name"].casefold().strip() for s in series]
    if (len(names) != len(BCRP_CODES) or "2007 = 100" not in names[0] or not names[0].endswith("- comercio")
            or "monto - segmentos minoristas - microcomercios" not in names[1]
            or not names[2].endswith("segmentos minoristas - microcomercios")
            or names[2].rsplit(" - ", 2)[0].endswith(" - monto")
            or not re.search(r" - n.mero - ", names[2])):
        raise ValueError("config.series no corresponde a la consulta BCRP fijada")
    points = []
    for row in doc["periods"]:
        month = normalize_month(row["name"])
        values = row["values"]
        if not isinstance(values, list) or len(values) != len(BCRP_CODES):
            raise ValueError(f"{month}: número de series BCRP inesperado")
        points.append((month, positive(values[0], f"{month} PN01767AM")))
    return continuous(points), {"series_auxiliares_no_servidas": list(BCRP_CODES[1:])}


def revision_stats(current: dict, previous: dict) -> dict:
    """Comprueba un solapamiento con un derivado previo explícito del mismo indicador."""
    if any(current.get(k) != previous.get(k) for k in ("indicador", "unidad", "frecuencia")):
        raise ValueError("revisión incompatible: indicador, frecuencia o unidad cambiaron")
    def mapping(doc):
        points = [(p["mes"], positive(p["valor"], p["mes"])) for p in doc["observaciones"]]
        return dict(continuous(points))
    old, new = mapping(previous), mapping(current)
    if not old.keys() <= new.keys():
        raise ValueError("revisión incompatible: el vintage nuevo pierde meses previos")
    relative = {m: abs(new[m] - old[m]) / old[m] for m in old}
    if max(relative.values()) > 0.15:
        worst = max(relative, key=relative.get)
        raise ValueError(f"revisión incompatible: {worst} difiere {relative[worst]:.1%} (>15%)")
    return {"solapamientos": len(relative), "max_relativa": max(relative.values()),
            "meses_revisados": [m for m in old if abs(new[m] - old[m]) > 1e-8]}


def get_market_sources(manifest: Path = MANIFEST):
    snapshot, entries = load_manifest(manifest)
    rows = {s["id"]: s for s in json.loads(manifest.read_bytes())["sources"]}
    entries = {s.id: s for s in entries}
    return snapshot, {key: (entries[sp["id"]], rows[sp["id"]]) for key, sp in SPECS.items()}


def prepare(root: Path, manifest: Path = MANIFEST, previous: Path | None = None) -> dict:
    snapshot, sources = get_market_sources(manifest)
    if previous is not None and not previous.is_dir():
        raise ValueError("indica el directorio previo que contiene los dos *.series.json")
    output = {}
    for key, (source, row) in sources.items():
        verify_source(root, source)
        spec = SPECS[key]
        if key.startswith("bcrp") and f"/api/{'-'.join(BCRP_CODES)}/json/" not in row["url"]:
            raise ValueError("el orden de códigos en el URL de BCRP no es el fijado")
        points, checks = (read_produce if key.startswith("produce") else read_bcrp)(root / source.file)
        if (points[0][0], points[-1][0], len(points)) != (spec["desde"], spec["hasta"], spec["n"]):
            raise ValueError(f"{key}: cobertura distinta de la declaración del snapshot")
        values = [v for _, v in points]
        record = {
            "indicador": key, "snapshot_fuente": snapshot, "unidad": spec["unidad"], "frecuencia": "mensual",
            "fuente": {"id": source.id, "institucion": row["institution"], "url": row["url"],
                       "sha256": source.sha256, "descargado_el": row["downloaded_on"],
                       "edicion": spec["edicion"], "fecha_publicacion": spec["fecha_publicacion"],
                       "publicacion_nota": spec["publicacion_nota"], "nota": spec["nota"],
                       "cobertura": {"desde": points[0][0], "hasta": points[-1][0]}},
            "observaciones": [{"mes": m, "valor": v} for m, v in points],
            "validacion": {**checks, "n": len(points), "faltantes": 0, "duplicados": 0, "huecos": 0,
                           "min": min(values), "max": max(values), "revision": None},
        }
        if previous is not None:
            record["validacion"]["revision"] = revision_stats(
                record, json.loads((previous / f"{key}.series.json").read_bytes())
            )
        output[key] = record
    return output


def download(root: Path, manifest: Path = MANIFEST) -> None:
    """Descarga los dos originales fijados; nunca sobrescribe, ni publica bytes no verificados."""
    _, items = get_market_sources(manifest)
    if root.exists():
        raise ValueError("la descarga requiere un directorio nuevo")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as staging:
        staged = Path(staging)
        for source, row in items.values():
            request = Request(row["url"], headers={"User-Agent": "SmartRetail-Peru/1 (academic snapshot)"})
            with urlopen(request, timeout=30) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("redirección de descarga no HTTPS")
                payload = response.read(source.size + 1)
            (staged / source.file).write_bytes(payload)
            verify_source(staged, source)
        root.mkdir()
        for source, _ in items.values():
            # Nombre fijo y apertura exclusiva, también si otro proceso escribe.
            with (root / source.file).open("xb") as out:
                out.write((staged / source.file).read_bytes())


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path, help="directorio nuevo para derivados; si se omite, solo valida")
    args = parser.parse_args()
    try:
        if args.download:
            download(args.root, args.manifest)
        records = prepare(args.root, args.manifest, args.previous)
        if args.output:
            args.output.mkdir(parents=True)
            for key, record in records.items():
                write_json(args.output / f"{key}.series.json", record)
        print(json.dumps({k: r["validacion"] for k, r in records.items()}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"M2 no disponible: {exc}\n")


if __name__ == "__main__":
    main()
