"""Auditoría del ZIP Grocery fijado, sin extracción arbitraria ni datos sustitutos."""

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from app.services.smartretail.fresh_input import MAX_BYTES, TAXONOMY, decode
from ml.smartretail.verify_sources import MANIFEST, load_manifest, verify_source

SPLITS = ("train", "val", "test")
REVISION = "fc80ba90f803d79d0383df52c5a4ac5de99ff6fc"


@dataclass(frozen=True)
class Picture:
    path: str
    split: str
    fine: int
    coarse: int
    y: int | None


def verify(root: Path):
    _, rows = load_manifest(MANIFEST)
    relevant = {r.id: r for r in rows if "M3" in r.modules}
    for row in relevant.values():
        verify_source(root, row)
    return relevant


def manifests(archive: ZipFile, excluded: set[int]):
    base, = [name.removesuffix("classes.csv") for name in archive.namelist() if name.endswith("/dataset/classes.csv")]
    table = list(csv.DictReader(archive.read(base + "classes.csv").decode("utf-8-sig").splitlines()))
    fine = {int(r["Class ID (int)"]): (r["Class Name (str)"], int(r["Coarse Class ID (int)"]), r["Coarse Class Name (str)"]) for r in table}
    if len(fine) != len(table) or any(name not in {r[2] for r in fine.values() if r[1] == c} for c, name, _, _ in TAXONOMY):
        raise ValueError("Taxonomía Grocery incompatible.")
    label = {entry[0]: i for i, entry in enumerate(TAXONOMY)}
    known, result = set(), {s: [] for s in SPLITS}
    for split in SPLITS:
        for path, fine_id, coarse_id in csv.reader(archive.read(base + split + ".txt").decode("utf-8-sig").splitlines()):
            path = path.strip()
            f, c = int(fine_id), int(coarse_id)
            parts = PurePosixPath(path).parts
            name, expected, coarse_name = fine[f]
            if (path in known or c != expected or ".." in parts or "\\" in path or parts[0] != split
                    or len(parts) not in (4, 5)
                    or (len(parts) == 4 and parts[2] not in (name, coarse_name))
                    or (len(parts) == 5 and (parts[2] != coarse_name or parts[3] != name))
                    or not parts[-1].startswith(name + "_") or PurePosixPath(path).suffix.casefold() != ".jpg"):
                raise ValueError(f"Fila de manifiesto incompatible: {path}")
            info = archive.getinfo(base + path)
            if info.file_size > MAX_BYTES or info.is_dir():
                raise ValueError("Imagen oficial demasiado grande o inválida.")
            known.add(path)
            result[split].append(Picture(base + path, split, f, c, label.get(c) if f not in excluded else None))
    actual = {name[len(base):] for name in archive.namelist() if name.startswith(tuple(base + s + "/" for s in SPLITS)) and name.lower().endswith(".jpg")}
    if actual != known or len(set(archive.namelist())) != len(archive.namelist()):
        raise ValueError("Miembros JPEG desalineados o repetidos.")
    return result


def dhash(rgb):
    a = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits((a[:, 1:] > a[:, :-1]).ravel()).tobytes(), "big")


def audit(archive, protocol):
    if archive.comment.decode("ascii") != REVISION or archive.testzip() is not None:
        raise ValueError("Revisión o CRC ZIP incompatible.")
    declared = manifests(archive, set(protocol["fine_ids_excluded"]))
    approved, signatures, pixel_hashes, raw_hashes = {s: [] for s in SPLITS}, {s: [] for s in SPLITS}, {}, {}
    duplicates, discarded, modes, sizes = Counter(), Counter(), Counter(), set()
    # Preserva test por higiene de datos; no usa sus aciertos ni resultados para elegir nada.
    for split in reversed(SPLITS):
        for entry in declared[split]:
            data = archive.read(entry.path)
            rgb, (mode, fmt, size) = decode(data)
            modes[f"{mode}:{fmt}"] += 1
            sizes.add(size)
            raw = hashlib.sha256(data).digest()
            pixel = hashlib.sha256(f"{rgb.size}:".encode() + rgb.tobytes()).digest()
            prior = pixel_hashes.get(pixel) or raw_hashes.get(raw)
            if prior:
                duplicates[f"{prior.split}:{split}"] += 1
                if prior.fine != entry.fine:
                    raise ValueError("Duplicado exacto con etiquetas discrepantes.")
                discarded[split] += 1
                continue
            pixel_hashes[pixel] = raw_hashes[raw] = entry
            approved[split].append(entry)
            if entry.y is not None:
                signatures[split].append(dhash(rgb))
    near = {f"{a}:{b}": sum((x ^ y).bit_count() <= 4 for x in signatures[a] for y in signatures[b])
            for a, b in combinations(SPLITS, 2)}
    counts = {s: [sum(e.y == i for e in approved[s]) for i in range(len(TAXONOMY))] for s in SPLITS}
    if min(counts["train"]) < protocol["min_class_train"] or min(counts["val"]) < protocol["min_class_val"]:
        raise ValueError("Alguna clase no supera soporte de desarrollo.")
    summary = dict(oficial={s: len(rows) for s, rows in declared.items()}, por_clase=counts,
                   exactos=dict(duplicates), removidos=dict(discarded), candidatos_dhash=near,
                   modos=dict(modes), resoluciones=[list(s) for s in sorted(sizes)])
    return approved, summary
