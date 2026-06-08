"""
Tipos core: el vocabulario de los tres modos de juez y de la calibración.

El proyecto estudia al *juez* mismo. Por eso cada veredicto guarda no solo el
fallo sino lo necesario para compararlo con el juicio humano (gold) y medir el
acuerdo. Todo son estructuras puras, sin red ni LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# El veredicto de un pairwise: gana A, gana B, o empate.
Pref = Literal["A", "B", "tie"]


@dataclass(frozen=True)
class ScoreVerdict:
    """Veredicto de scoring directo: un puntaje entero en una escala + razón."""

    score: int           # típicamente 1..5
    reason: str = ""


@dataclass(frozen=True)
class PairwiseVerdict:
    """Veredicto de comparación por pares: qué respuesta prefiere el juez."""

    winner: Pref         # "A", "B" o "tie"
    reason: str = ""
    # Si se evaluó con swap (A/B intercambiados y promediado), queda registro de
    # si el juez fue consistente entre los dos órdenes. None = no se usó swap.
    consistent: bool | None = None


# --- Casos de evaluación (entrada para los jueces) ---


@dataclass(frozen=True)
class ScoreCase:
    """Un caso a puntuar: pregunta + respuesta, con su puntaje humano (gold)."""

    question: str
    answer: str
    human_score: int           # label humana, la verdad contra la que calibramos
    reference: str = ""        # respuesta de oro, para el modo reference-based


@dataclass(frozen=True)
class PairwiseCase:
    """Un caso de comparación: dos respuestas a la misma pregunta + gold humano."""

    question: str
    answer_a: str
    answer_b: str
    human_pref: Pref           # cuál prefirió el humano: "A", "B" o "tie"


# --- Resultados emparejados juez↔humano (entrada para las métricas) ---


@dataclass
class ScoreComparison:
    """Un caso puntuado por el juez junto al puntaje humano, para calibrar."""

    case: ScoreCase
    judge_score: int
    reason: str = ""


@dataclass
class PairwiseComparison:
    """Una comparación juzgada junto a la preferencia humana, para calibrar."""

    case: PairwiseCase
    judge_pref: str
    consistent: bool | None = None
    reason: str = ""


@dataclass
class CalibrationReport:
    """Resultado de calibrar un juez: las comparaciones + las métricas de acuerdo."""

    mode: str
    model: str
    score_comparisons: list[ScoreComparison] = field(default_factory=list)
    pairwise_comparisons: list[PairwiseComparison] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
