"""Exporta nombres y soporte del ajuste congelado, sin entrenar ni publicar órdenes."""
import json

import pandas as pd

from .data import INPUT, sha256
from .montos import FINAL, FEATURES, MIN_GROUP, read_orders, split_asof

RUN = "m1_montos_v1"
REPORT_HASH = "e3e745f8bece3c523d4b4a6e4259869821ba9c1fdf404a508860cf52a25eaef8"


def export():
    path, orders, releases, meta = read_orders(RUN)
    out = path / "montos"
    report = out / "metricas.json"
    if sha256(report) != REPORT_HASH:
        raise ValueError("Se requiere la evaluación original congelada")
    frozen = json.loads(report.read_text(encoding="utf-8"))
    train, _, split = split_asof(orders, releases, *FINAL)
    if split != frozen["split_final"]:
        raise ValueError("Corte de ajuste incompatible")
    names = pd.read_csv(INPUT / "ordenes_peru_compras_2022_2025_COMPLETO.csv", sep=";",
                        encoding="utf-8-sig", dtype=str, keep_default_na=False,
                        usecols=["ORDEN_ELECTRÓNICA", "ENTIDAD"])
    labels = (train[["orden", "formalizacion", "ruc_entidad"]]
              .merge(names.rename(columns={"ORDEN_ELECTRÓNICA": "orden"}), on="orden", validate="one_to_one")
              .sort_values(["formalizacion", "orden"]).drop_duplicates("ruc_entidad", keep="last"))
    if len(labels) != train["ruc_entidad"].nunique():
        raise ValueError("Nombres de entidad incompletos")
    pairs = train.groupby(list(FEATURES)).size()
    payload = {
        "schema": 1, "corte": FINAL[0], "n_ajuste": len(train), "minimo_par": MIN_GROUP,
        "fuente_sha256": meta["fuente_sha256"],
        "familias": sorted(train["familia"].unique()),
        "entidades": {r: " ".join(n.split()) or r for r, n in
                      sorted(zip(labels["ruc_entidad"], labels["ENTIDAD"]))},
        "pares": [[f, r, int(n)] for (f, r), n in pairs.items() if n >= MIN_GROUP],
    }
    target = out / "catalogo_demo_v1.json"
    content = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    if target.exists():
        if target.read_bytes() != content:
            raise FileExistsError("No se sobrescribe un catálogo distinto")
    else:
        with target.open("xb") as stream:
            stream.write(content)
    print(f"{target}: SHA-256 {sha256(target)} · {len(payload['pares'])} pares")


if __name__ == "__main__":
    export()
