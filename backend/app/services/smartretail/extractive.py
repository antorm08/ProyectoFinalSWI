"""Selección extractiva en español. Reutiliza solo las primitivas de ranking."""

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from app.services.summary_service import mmr_select, textrank_scores, vectorize

METHODS = {"lead_k": "Primeras k oraciones (Lead-k)", "textrank": "TextRank", "textrank_mmr": "TextRank + MMR"}
CONFIG = {"damping": 0.85, "lambda_mmr": 0.7, "coseno_max": 0.6, "max_candidatas": 400}
WORD = re.compile(r"[^\W_]+(?:[.,:/-](?=\d)\d+)*")
NUMBER = re.compile(r"[+-]?\d+(?:[.,:/-]\d+)*(?:\s*%)?")
BOUNDARY = re.compile(r"""[.!?]+[»”"')\]]*(?=\s|$)""")
ABBREVIATION = re.compile(r"(?i)(?:\b(?:sr|sra|dr|dra|núm|nro|n[.º°o]|pág|págs|aprox|art|dpto|av|ud|uds|fig|dic|ene|feb|set|sept|p\. ej|etc|s\. a|s\. a\. c|ee\. uu)|\b[A-ZÁÉÍÓÚÑ])\.$")
BREAK = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Sentence:
    texto: str
    pagina: int | None = None
    seccion: str | None = None


def normalize_space(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def words(text: str) -> int:
    return len(WORD.findall(text))


def segment(text: str, page: int | None = None, section: str | None = None) -> list[Sentence]:
    result = []
    for paragraph in BREAK.split(text.replace("\r\n", "\n").replace("\r", "\n")):
        paragraph = normalize_space(paragraph)
        start = 0
        for match in BOUNDARY.finditer(paragraph):
            token = match.group()
            if token == "." and ABBREVIATION.search(paragraph[start:match.end()]):
                # «etc.» puede cerrar una oración; no protegerlo ante mayúscula.
                if not (paragraph[:match.end()].lower().endswith("etc.")
                        and paragraph[match.end():].lstrip()[:1].isupper()):
                    continue
            result.append(Sentence(paragraph[start:match.end()].strip(), page, section))
            start = match.end()
        if tail := paragraph[start:].strip():
            result.append(Sentence(tail, page, section))
    return [s for s in result if words(s.texto) >= 4 and sum(x.isalpha() for x in s.texto) >= 12]


def choose(sentences: list[Sentence], n: int, method: str) -> list[int]:
    if not sentences or n < 1:
        raise ValueError("No hay oraciones elegibles.")
    # Conservar la primera aparición exacta, sin colapsar cifras ni puntuación distintas.
    unique = {}
    for i, s in enumerate(sentences):
        unique.setdefault(s.texto, i)
    candidates = list(unique.values())
    if method == "lead_k" or len(candidates) <= n:
        return candidates[:n]
    x = vectorize([sentences[i].texto for i in candidates])
    if len(candidates) > CONFIG["max_candidatas"]:
        centroid = np.asarray(x.mean(axis=0)).ravel()
        top = np.sort(np.argsort(-(x @ centroid), kind="stable")[:CONFIG["max_candidatas"]])
        candidates = [candidates[i] for i in top]
        x = x[top]
    sim = (x @ x.T).toarray()
    scores = textrank_scores(sim, damping=CONFIG["damping"])
    if method == "textrank":
        chosen = np.argsort(-scores, kind="stable")[:n]
    elif method == "textrank_mmr":
        chosen = mmr_select(scores, sim, n, CONFIG["lambda_mmr"], CONFIG["coseno_max"])
    else:
        raise ValueError("Técnica de resumen desconocida.")
    return sorted(candidates[i] for i in chosen)


def redundancy(sentences: list[str]) -> float | None:
    if len(sentences) < 2:
        return None
    x = vectorize(sentences)
    sim = (x @ x.T).toarray()
    return float(sim[np.triu_indices(len(sentences), 1)].mean())
