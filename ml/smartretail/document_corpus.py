"""Construye y evalúa el corpus local de M5 a partir de los PDF fijados."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter

import pymupdf
from threadpoolctl import threadpool_limits

from app.services.smartretail.documents import Corpus, Document, from_document
from app.services.smartretail.extractive import CONFIG, NUMBER, choose, normalize_space, redundancy, segment, words
from ml.smartretail.verify_sources import MANIFEST, load_manifest, verify_source

CURATIONS = MANIFEST.with_name("document_curations.json")
PROTOCOL = MANIFEST.with_name("document_protocol.json")
EXCLUDED = re.compile(r"(?i)^(?:NOTAS?\s*:|FUENTE\s*:|ELABORACI[ÓO]N\s*:|GR[ÁA]FICO\b|CUADRO\b|TABLA\b|[0-9]+/\s|Encuesta Mensual del Sector Servicios\s*$)")
LIMITS = "Solo narración seleccionada por edición. Se excluyen tablas, gráficos, encabezados, pies y notas; sin OCR ni PDF arbitrarios."


def clean_blocks(texts: list[str]) -> str:
    if any(EXCLUDED.match(normalize_space(t)) or "\ufffd" in t or "(cid:" in t for t in texts):
        raise ValueError("bloque incompatible con narración curada")
    raw = "\n".join(t.strip() for t in texts)
    # Solo quitar el espacio de un salto de renglón tras guion léxico, no borrar el guion.
    text = normalize_space(re.sub(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[a-záéíóúñ])", "-", raw))
    if NUMBER.findall(text) != NUMBER.findall(normalize_space(raw)) or not segment(text):
        raise ValueError("fragmento sin texto elegible o normalización numérica incompatible")
    if not text.endswith((".", "!", "?", "»", "”")):
        raise ValueError(f"fragmento narrativo incompleto: {text[:65]}")
    return text


def extract(pdf, rules: dict, source: dict) -> Document:
    if pdf.needs_pass or not pdf.is_pdf:
        raise ValueError("PDF no compatible: sin acceso a la capa de texto")
    pages, used, fragments, sections = {}, set(), {}, []
    for rule in rules["secciones"]:
        rows = []
        for page_num, ids, prefix in rule["bloques"]:
            if page_num not in pages:
                pages[page_num] = {b[5]: b[4] for b in pdf[page_num - 1].get_text("blocks") if b[6] == 0}
            blocks = pages[page_num]
            keys = {(page_num, i) for i in ids}
            if not blocks or len(keys) != len(ids) or used & keys or any(i not in blocks for i in ids):
                raise ValueError(f"página {page_num}: bloques ausentes o duplicados; capa no compatible")
            text = clean_blocks([blocks[i] for i in ids])
            if not text.startswith(prefix):
                raise ValueError(f"página {page_num}: ancla narrativa incompatible")
            used.update(keys)
            rows.append(dict(pagina=page_num, texto=text, folio_impreso=rules["folios"][str(page_num)]))
        id_ = rule["id"]
        fragments[id_] = rows
        sections.append(dict(id=id_, titulo=rule["titulo"], paginas=sorted({f["pagina"] for f in rows}),
                             palabras=sum(words(f["texto"]) for f in rows),
                             oraciones=sum(len(segment(f["texto"])) for f in rows)))
    return Document(meta=dict(id=source["id"], institucion=source["institution"], url=source["url"],
                              sha256=source["sha256"], condiciones=source["terms"], limitaciones=LIMITS,
                              extraccion="PyMuPDF: bloques curados por página física y orden de lectura explícito.",
                              paginas=sorted(pages), secciones=sections,
                              **{k: v for k, v in rules.items() if k not in {"secciones", "folios"}}), fragmentos=fragments)


def prepare(root: Path) -> list[Document]:
    _, manifest = load_manifest(MANIFEST)
    sources = {s.id: s for s in manifest if "M5" in s.modules}
    metadata = {s["id"]: s for s in json.loads(MANIFEST.read_bytes())["sources"] if s["id"] in sources}
    curations = json.loads(CURATIONS.read_bytes())
    if curations.keys() != sources.keys():
        raise ValueError("curación fuera del manifiesto de M5")
    docs = []
    for id_, rules in curations.items():
        source = sources[id_]
        verify_source(root, source)
        raw = (root / source.file).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source.sha256:
            raise ValueError("PDF modificado después de la verificación")
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            docs.append(extract(pdf, rules, metadata[id_]))
    return docs


def evaluate(documents: list[Document], protocol: dict):
    details = []
    by_id = {d.meta.id: d for d in documents}
    for doc_id, section in protocol["casos"]:
        doc = by_id[doc_id]
        sentences, original, _ = from_document(doc, section)
        anchors = {(f.pagina, s.texto): f.texto for f in doc.fragmentos[section] for s in segment(f.texto)}
        for k in protocol["presupuestos"]:
            if len({s.texto for s in sentences}) < k:
                raise ValueError("presupuesto incompatible con la sección evaluada")
            for technique in protocol["algoritmos"]:
                selected = choose(sentences, k, technique)  # calentamiento
                latency = []
                for _ in range(5):
                    start = perf_counter()
                    ids = choose(sentences, k, technique)
                    latency.append((perf_counter() - start) * 1000)
                    if ids != selected:
                        raise ValueError("selección no determinista")
                chosen = [sentences[i] for i in selected]
                anchors_found = [anchors.get((s.pagina, s.texto)) for s in chosen]
                details.append(dict(
                    documento_id=doc_id, seccion=section, k=k, tecnica=technique,
                    posiciones=[i + 1 for i in selected], paginas=[s.pagina for s in chosen],
                    fidelidad_literal=mean(any(s.texto in f.texto for f in doc.fragmentos[section]) for s in chosen),
                    fidelidad_numerica=mean(bool(a) and NUMBER.findall(s.texto) == NUMBER.findall(
                        next(x.texto for x in segment(a) if x.texto == s.texto)) for s, a in zip(chosen, anchors_found)),
                    trazabilidad=mean(bool(a) for a in anchors_found),
                    orden=float(selected == sorted(set(selected)) and len(selected) == k),
                    redundancia_media=redundancy([s.texto for s in chosen]),
                    ratio_compresion_medio=sum(words(s.texto) for s in chosen) / original,
                    mediana_ms=median(latency),
                ))
    metrics = []
    for technique in protocol["algoritmos"]:
        rows = [x for x in details if x["tecnica"] == technique]
        keys = ("fidelidad_literal", "fidelidad_numerica", "trazabilidad", "orden",
                "redundancia_media", "ratio_compresion_medio", "mediana_ms")
        metrics.append(dict(tecnica=technique, casos=len(rows), **{
            key: (median if key == "mediana_ms" else mean)(r[key] for r in rows) for key in keys
        }))
    valid = [m for m in metrics if all(m[k] == 1 for k in ("fidelidad_literal", "fidelidad_numerica", "trazabilidad", "orden"))]
    if not valid:
        raise ValueError("ninguna técnica supera los controles de fidelidad y trazabilidad")
    return min(valid, key=lambda x: x["redundancia_media"])["tecnica"], metrics, details


def write_json(path: Path, content: dict):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def build(root: Path, output: Path) -> Corpus:
    documents = prepare(root)
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    chosen, metrics, details = evaluate(documents, protocol)
    corpus = Corpus(version=1, snapshot_id="documentos-v1", documentos=documents,
                    protocolo_sha256=hashlib.sha256(raw).hexdigest(), tecnica=chosen, metricas=metrics)
    output.mkdir(parents=True)
    write_json(output / "corpus.json", corpus.model_dump(mode="json"))
    write_json(output / "evaluacion.json", dict(protocolo=protocol, configuracion=CONFIG, seleccion=chosen,
              versiones={p: version(p) for p in ("PyMuPDF", "numpy", "scikit-learn", "threadpoolctl")},
              curation_sha256=hashlib.sha256(CURATIONS.read_bytes()).hexdigest(), metricas=metrics, casos=details))
    write_json(output / "manifest.json", dict(version=1, snapshot_id=corpus.snapshot_id,
              corpus_sha256=hashlib.sha256((output / "corpus.json").read_bytes()).hexdigest()))
    return corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            corpus = build(args.root, args.output)
    except (OSError, ValueError, KeyError, IndexError, RuntimeError) as error:
        parser.exit(1, f"M5: {error}\n")
    print(corpus.model_dump_json(exclude={"documentos"}, indent=2))


if __name__ == "__main__":
    main()
