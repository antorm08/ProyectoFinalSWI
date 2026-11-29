"""Verifica el snapshot local sin descargar, extraer ni deserializar fuentes."""

import argparse
from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
import zipfile


MANIFEST = Path(__file__).resolve().parents[2] / "docs" / "smartretail" / "sources.json"
MODULES = ("M1", "M2", "M3", "M4", "M5")
SIGNATURES = {
    "zip": b"PK\x03\x04",
    "xls": b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
    "pdf": b"%PDF-",
    "json": b"{",
}
TEXT_FIELDS = (
    "institution", "url", "file", "format", "downloaded_on", "sha256",
    "coverage", "terms", "preparation", "evaluation", "limitations",
)


@dataclass(frozen=True)
class Source:
    id: str
    file: str
    format: str
    size: int
    sha256: str
    modules: tuple[str, ...]
    revision: str | None


def load_manifest(path: Path) -> tuple[str, list[Source]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or type(doc.get("schema_version")) is not int or doc["schema_version"] != 1:
        raise ValueError("schema_version debe ser 1")
    snapshot = doc.get("snapshot_id")
    if not isinstance(snapshot, str) or not re.fullmatch(r"[a-z0-9-]+", snapshot):
        raise ValueError("snapshot_id no válido")
    rows = doc.get("sources")
    if not isinstance(rows, list) or not rows:
        raise ValueError("sources debe ser una lista no vacía")

    sources = []
    ids: set[str] = set()
    filenames: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("cada fuente debe ser un objeto")
        source_id = row.get("id")
        if not isinstance(source_id, str) or not re.fullmatch(r"[a-z0-9-]+", source_id) or source_id in ids:
            raise ValueError(f"id de fuente inválido o repetido: {source_id!r}")
        for field in TEXT_FIELDS:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{source_id}: falta {field}")
        file = row["file"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", file) or file.casefold() in filenames:
            raise ValueError(f"{source_id}: nombre de archivo local inválido o repetido")
        url = urlsplit(row["url"])
        if url.scheme != "https" or not url.hostname or url.username is not None:
            raise ValueError(f"{source_id}: se requiere URL HTTPS sin credenciales")
        stamp = row["downloaded_on"]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", stamp):
            raise ValueError(f"{source_id}: fecha de descarga no válida")
        date.fromisoformat(stamp)
        size = row.get("bytes")
        if type(size) is not int or size <= 0 or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"{source_id}: tamaño o SHA-256 no válido")
        modules = row.get("modules")
        if (not isinstance(modules, list) or not modules
                or any(m not in MODULES for m in modules) or len(set(modules)) != len(modules)):
            raise ValueError(f"{source_id}: módulos no válidos")
        variables = row.get("variables")
        if not isinstance(variables, list) or not variables or any(
            not isinstance(v, str) or not v.strip() for v in variables
        ):
            raise ValueError(f"{source_id}: variables no válidas")
        fmt = row["format"]
        revision = row.get("revision")
        if fmt not in SIGNATURES or (revision is not None and (
            fmt != "zip" or not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)
        )):
            raise ValueError(f"{source_id}: formato o revisión no válido")
        sources.append(Source(source_id, file, fmt, size, row["sha256"], tuple(modules), revision))
        ids.add(source_id)
        filenames.add(file.casefold())
    return snapshot, sources


def verify_source(root: Path, source: Source) -> None:
    """Falla con un diagnóstico si el archivo no coincide con el manifiesto."""
    path = root / source.file
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError("archivo redirigido fuera del snapshot")
    if not path.is_file():
        raise ValueError("archivo ausente o no regular")
    if path.stat().st_size != source.size:
        raise ValueError(f"tamaño distinto del esperado ({source.size} bytes)")
    with path.open("rb") as file:
        head = file.read(16)
        if not head.startswith(SIGNATURES[source.format]):
            raise ValueError(f"cabecera incompatible con {source.format}")
        file.seek(0)
        if hashlib.file_digest(file, "sha256").hexdigest() != source.sha256:
            raise ValueError("SHA-256 distinto; no usar como snapshot fijado")
        if source.revision is not None:
            with zipfile.ZipFile(file) as archive:
                if archive.comment != source.revision.encode("ascii"):
                    raise ValueError("revisión del archivo ZIP diferente")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Directorio con archivos descargados")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--module", choices=MODULES, help="Verificar solo las fuentes de este módulo")
    args = parser.parse_args(argv)
    try:
        snapshot, sources = load_manifest(args.manifest)
        if not args.root.is_dir():
            raise ValueError(f"directorio de fuentes ausente: {args.root}")
        selected = [s for s in sources if args.module is None or args.module in s.modules]
        if not selected:
            raise ValueError(f"sin fuentes para {args.module}")
    except (OSError, ValueError) as error:
        print(f"Configuración inválida: {error}", file=sys.stderr)
        return 2

    failures = 0
    for source in selected:
        try:
            verify_source(args.root, source)
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as error:
            print(f"ERROR {source.id} ({source.file}): {error}", file=sys.stderr)
            failures += 1
        else:
            print(f"OK {source.id}: {source.size} bytes · {source.sha256}")
    print(f"{snapshot}: {len(selected) - failures}/{len(selected)} fuentes verificadas")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
