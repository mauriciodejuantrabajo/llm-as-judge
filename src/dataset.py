"""
Carga de datasets de calibración: casos con su juicio humano (gold).

Dos formatos JSONL, uno por modo:

  scoring:   {"question", "answer", "human_score", "reference"?}
  pairwise:  {"question", "answer_a", "answer_b", "human_pref"}  # "A"|"B"|"tie"

El `human_score`/`human_pref` es la verdad contra la que se calibra el juez.
"""

from __future__ import annotations

import json
from pathlib import Path

from .types import PairwiseCase, ScoreCase


class DatasetError(RuntimeError):
    """Error al cargar o validar un dataset."""


def _read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"No existe el archivo: {path}")
    rows: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"JSON inválido en la línea {line_no}: {exc}") from exc
    if not rows:
        raise DatasetError(f"El archivo {path} no tiene filas.")
    return rows


def load_score_cases(path: str | Path) -> list[ScoreCase]:
    """Carga casos de scoring con su puntaje humano."""
    cases: list[ScoreCase] = []
    for i, row in enumerate(_read_jsonl(path), start=1):
        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if not question or not answer:
            raise DatasetError(f"La fila {i} necesita 'question' y 'answer'.")
        if "human_score" not in row:
            raise DatasetError(f"La fila {i} necesita 'human_score' (el gold humano).")
        try:
            human_score = int(row["human_score"])
        except (TypeError, ValueError):
            raise DatasetError(f"La fila {i}: 'human_score' debe ser un entero.") from None
        cases.append(ScoreCase(
            question=question, answer=answer, human_score=human_score,
            reference=str(row.get("reference", "")).strip(),
        ))
    return cases


def load_pairwise_cases(path: str | Path) -> list[PairwiseCase]:
    """Carga casos de comparación con la preferencia humana."""
    cases: list[PairwiseCase] = []
    for i, row in enumerate(_read_jsonl(path), start=1):
        question = str(row.get("question", "")).strip()
        a = str(row.get("answer_a", "")).strip()
        b = str(row.get("answer_b", "")).strip()
        pref = str(row.get("human_pref", "")).strip().lower()
        if not question or not a or not b:
            raise DatasetError(f"La fila {i} necesita 'question', 'answer_a' y 'answer_b'.")
        if pref in ("a",):
            pref_norm = "A"
        elif pref in ("b",):
            pref_norm = "B"
        elif pref in ("tie", "empate", "="):
            pref_norm = "tie"
        else:
            raise DatasetError(f"La fila {i}: 'human_pref' debe ser A, B o tie.")
        cases.append(PairwiseCase(question=question, answer_a=a, answer_b=b, human_pref=pref_norm))
    return cases
