"""Corpus curado en JSON; nunca se descarga ni se abre un PDF en la API."""

import hashlib
import hmac
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.core.config import DATA_DIR
from app.services.smartretail.extractive import CONFIG, METHODS, Sentence, choose, segment, words
from app.smartretail.document_contract import (
    Citation, Digest, DocumentCatalog, DocumentInfo, Method, MethodMetrics, Page,
    Slug, SummaryResult, TechniqueInfo,
)

CORPUS_DIR = Path(os.getenv("SMARTRETAIL_CORPUS_DIR", DATA_DIR / "smartretail" / "documentos-v1"))
DEFAULT_METHOD: Method = "textrank_mmr"


class DocumentError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


class Fragment(BaseModel):
    pagina: Page
    folio_impreso: Page | None = None
    texto: str = Field(min_length=12, max_length=10_000)


class Document(BaseModel):
    meta: DocumentInfo
    fragmentos: dict[Slug, list[Fragment]]

    @model_validator(mode="after")
    def check_sections(self):
        sections = {s.id: s for s in self.meta.secciones}
        if len(sections) != len(self.meta.secciones) or sections.keys() != self.fragmentos.keys():
            raise ValueError("secciones inconsistentes")
        pages = set()
        for id_, fragments in self.fragmentos.items():
            section = sections[id_]
            used = sorted({f.pagina for f in fragments})
            if (used != section.paginas or section.oraciones != sum(len(segment(f.texto)) for f in fragments)
                    or section.palabras != sum(words(f.texto) for f in fragments)):
                raise ValueError("anclas o longitud de sección inconsistentes")
            if [f.pagina for f in fragments] != sorted(f.pagina for f in fragments):
                raise ValueError("páginas fuera de orden")
            pages.update(used)
        if sorted(pages) != self.meta.paginas:
            raise ValueError("páginas del documento inconsistentes")
        return self


class Corpus(BaseModel):
    version: Literal[1]
    snapshot_id: Slug
    documentos: list[Document] = Field(min_length=1, max_length=10)
    protocolo_sha256: Digest
    tecnica: Method
    metricas: list[MethodMetrics]

    @model_validator(mode="after")
    def check_catalog(self):
        if len({d.meta.id for d in self.documentos}) != len(self.documentos):
            raise ValueError("documentos duplicados")
        methods = [row.tecnica for row in self.metricas]
        if len(methods) != len(METHODS) or set(methods) != set(METHODS):
            raise ValueError("evaluación o técnica incompatible")
        return self


class Manifest(BaseModel):
    version: Literal[1]
    snapshot_id: Slug
    corpus_sha256: Digest


def read_asset(name: str, limit: int) -> bytes:
    path = CORPUS_DIR / name
    if path.is_symlink() or path.resolve().parent != CORPUS_DIR.resolve() or not path.exists():
        if not path.exists() and not path.is_symlink():
            raise FileNotFoundError(name)
        raise ValueError("ruta de artefacto no válida")
    if not path.is_file():
        raise ValueError("artefacto no es un archivo")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("artefacto demasiado grande")
    return raw


def load() -> Corpus:
    try:
        manifest = Manifest.model_validate_json(read_asset("manifest.json", 2048))
        raw = read_asset("corpus.json", 1_000_000)
        if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), manifest.corpus_sha256):
            raise ValueError("SHA-256 del corpus no coincide")
        corpus = Corpus.model_validate_json(raw)
        if corpus.snapshot_id != manifest.snapshot_id:
            raise ValueError("identificador de edición no coincide")
        return corpus
    except FileNotFoundError as error:
        raise DocumentError(503, "corpus_ausente", "El corpus oficial no está instalado. El texto libre sigue disponible.") from error
    except (ValueError, OSError, RuntimeError) as error:
        raise DocumentError(503, "corpus_invalido", "El corpus oficial no supera la verificación de integridad o compatibilidad.") from error


def catalog() -> DocumentCatalog:
    try:
        corpus = load()
    except DocumentError as error:
        return DocumentCatalog(disponible=False, motivo=error.code, documentos=[])
    return DocumentCatalog(disponible=True, snapshot_id=corpus.snapshot_id, documentos=[d.meta for d in corpus.documentos])


def get_document(id_: str) -> Document:
    for item in load().documentos:
        if item.meta.id == id_:
            return item
    raise DocumentError(404, "documento_desconocido", "El documento no pertenece al corpus oficial.")


def technique() -> TechniqueInfo:
    try:
        metrics = load().metricas
    except DocumentError:
        metrics = []
    description = ("TextRank + MMR es el valor provisional por su ranking de relevancia y penalización de "
                   "redundancia, no por evidencia de superioridad semántica. Lead-k tuvo el menor coseno "
                   "medio observado y sigue disponible como referencia. La decisión definitiva requiere revisión humana.")
    return TechniqueInfo(id=DEFAULT_METHOD, nombre=METHODS[DEFAULT_METHOD], descripcion=description,
                         configuracion=CONFIG, metricas=metrics, opciones=METHODS)


def from_document(document: Document, section: str | None):
    if section is not None and section not in document.fragmentos:
        raise DocumentError(404, "seccion_desconocida", "La sección no pertenece al documento seleccionado.")
    entries = [s for s in document.meta.secciones if section is None or s.id == section]
    anchors = [(s.id, f) for s in entries for f in document.fragmentos[s.id]]
    anchors.sort(key=lambda entry: entry[1].pagina)  # estable dentro de cada página
    sentences = [s for id_, f in anchors for s in segment(f.texto, f.pagina, id_)]
    labels = {f.pagina: f.folio_impreso for _, f in anchors}
    return sentences, sum(words(f.texto) for _, f in anchors), labels


def summarize(text: str | None, document_id: str | None, section: str | None, n: int,
              method: Method = DEFAULT_METHOD) -> SummaryResult:
    notes = ["Resumen extractivo, no genera recomendaciones. Consulta el contexto completo antes de usar las cifras."]
    doc = None
    labels = {}
    if text is not None:
        sentences, original = segment(text), words(text)
        if not sentences:
            raise DocumentError(422, "texto_insuficiente", "El texto no contiene ninguna oración elegible (mínimo cuatro palabras y doce letras).")
        if len(sentences) < 2:
            notes.append("Solo se encontró una oración elegible; el texto puede ser demasiado corto para resumir.")
    else:
        doc = get_document(document_id)
        sentences, original, labels = from_document(doc, section)
        notes.append("El resumen cubre únicamente la narración curada, no tablas, gráficos ni el PDF completo.")
    # No convertir el corpus en un mecanismo para recuperar secciones completas.
    limit = min(n, 5, max(1, len({s.texto for s in sentences}) // 2)) if doc else n
    selected = choose(sentences, limit, method)
    if len(selected) < n:
        notes.append("Se devolvieron menos oraciones por la extensión, duplicación o límite de extractos oficiales.")
    citations = [Citation(texto=s.texto, pagina=s.pagina, folio_impreso=labels.get(s.pagina),
                          seccion=s.seccion, orden=i + 1) for i in selected for s in [sentences[i]]]
    result = " ".join(c.texto for c in citations)
    summary_words = words(result)
    return SummaryResult(resumen=result, oraciones_originales=len(sentences), oraciones_resumen=len(citations),
                         palabras_originales=original, palabras_resumen=summary_words, ratio_compresion=summary_words / original,
                         tecnica=method, citas=citations, documento=doc.meta if doc else None, advertencias=notes)
