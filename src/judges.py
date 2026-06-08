"""
Los tres modos clásicos de juez LLM.

Cada modo le hace al juez una pregunta distinta sobre una respuesta:

  direct     → "puntuá esta respuesta de 1 a 5 según esta rúbrica"
  reference  → "comparada con esta respuesta de oro, puntuá de 1 a 5"
  pairwise   → "entre A y B, ¿cuál es mejor?"

El modo **pairwise** trae el truco más importante del proyecto: los jueces LLM
tienen **sesgo de posición** (tienden a preferir la primera o la segunda opción
por su lugar, no por su calidad). Lo mitigamos con *swap*: preguntamos en los dos
órdenes (A,B) y (B,A); si el juez se contradice, es empate. Así medimos su
consistencia y neutralizamos el sesgo.

Todos los modos reciben el cliente inyectado y se testean con un juez falso.
"""

from __future__ import annotations

from .judge_io import ask_json
from .llm import ChatModel
from .types import PairwiseVerdict, Pref, ScoreVerdict


DEFAULT_RUBRIC = (
    "1 = irrelevante o incorrecta; 2 = parcialmente correcta con errores; "
    "3 = aceptable pero incompleta; 4 = correcta y clara; "
    "5 = correcta, completa y bien explicada."
)


def _clamp_score(value, lo: int, hi: int) -> int:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, score))


# --- Modo 1: direct scoring ---------------------------------------------------

_DIRECT_SYS = (
    "Sos un evaluador imparcial. Puntuá la RESPUESTA a la PREGUNTA según la "
    "RÚBRICA, con un entero de {lo} a {hi}. Juzgá solo la calidad, no el largo. "
    'Devolvé SOLO JSON, sin comentarios: {{"score": {lo}, "reason": "breve"}}'
)


def direct_score(
    client: ChatModel,
    question: str,
    answer: str,
    rubric: str = DEFAULT_RUBRIC,
    scale: tuple[int, int] = (1, 5),
) -> ScoreVerdict:
    """Puntúa una respuesta de `lo` a `hi` con una rúbrica explícita."""
    lo, hi = scale
    system = _DIRECT_SYS.format(lo=lo, hi=hi)
    user = f"PREGUNTA:\n{question}\n\nRÚBRICA:\n{rubric}\n\nRESPUESTA:\n{answer}"
    data = ask_json(client, system, user)
    if not isinstance(data, dict):
        return ScoreVerdict(score=lo, reason="veredicto no estructurado")
    return ScoreVerdict(score=_clamp_score(data.get("score"), lo, hi),
                        reason=str(data.get("reason", "")))


# --- Modo 2: reference-based scoring ------------------------------------------

_REFERENCE_SYS = (
    "Sos un evaluador imparcial. Compará la RESPUESTA con la RESPUESTA DE "
    "REFERENCIA (considerada correcta) y puntuá de {lo} a {hi} qué tan bien la "
    "respuesta cubre lo mismo que la referencia. "
    'Devolvé SOLO JSON, sin comentarios: {{"score": {lo}, "reason": "breve"}}'
)


def reference_score(
    client: ChatModel,
    question: str,
    answer: str,
    reference: str,
    scale: tuple[int, int] = (1, 5),
) -> ScoreVerdict:
    """Puntúa una respuesta de `lo` a `hi` comparándola con una de oro."""
    lo, hi = scale
    system = _REFERENCE_SYS.format(lo=lo, hi=hi)
    user = (
        f"PREGUNTA:\n{question}\n\nRESPUESTA DE REFERENCIA:\n{reference}\n\n"
        f"RESPUESTA A EVALUAR:\n{answer}"
    )
    data = ask_json(client, system, user)
    if not isinstance(data, dict):
        return ScoreVerdict(score=lo, reason="veredicto no estructurado")
    return ScoreVerdict(score=_clamp_score(data.get("score"), lo, hi),
                        reason=str(data.get("reason", "")))


# --- Modo 3: pairwise con mitigación de sesgo de posición ---------------------

_PAIRWISE_SYS = (
    "Sos un evaluador imparcial. Te doy una PREGUNTA y dos respuestas, A y B. "
    "Decidí cuál responde mejor. Si son equivalentes, declarás empate. "
    "No te dejes influir por el orden ni por el largo, solo por la calidad. "
    'Devolvé SOLO JSON, sin comentarios: {"winner": "A" | "B" | "tie", "reason": "breve"}'
)


def _one_pairwise(client: ChatModel, question: str, first: str, second: str) -> Pref:
    user = f"PREGUNTA:\n{question}\n\nRespuesta A:\n{first}\n\nRespuesta B:\n{second}"
    data = ask_json(client, _PAIRWISE_SYS, user)
    raw = str(data.get("winner", "tie")).strip().upper() if isinstance(data, dict) else "TIE"
    if raw.startswith("A"):
        return "A"
    if raw.startswith("B"):
        return "B"
    return "tie"


def pairwise(
    client: ChatModel,
    question: str,
    answer_a: str,
    answer_b: str,
    swap: bool = True,
) -> PairwiseVerdict:
    """Compara A vs B. Con `swap`, pregunta en ambos órdenes y mide consistencia.

    Sin swap: una sola pregunta (A,B). Con swap: pregunta (A,B) y (B,A). Si el
    juez prefiere el mismo *contenido* en ambos, es consistente y ese es el
    ganador; si se contradice (sesgo de posición), devolvemos empate.
    """
    first = _one_pairwise(client, question, answer_a, answer_b)
    if not swap:
        return PairwiseVerdict(winner=first, consistent=None)

    # Segundo orden: ahora B va primero. Traducimos el fallo de vuelta a A/B.
    swapped = _one_pairwise(client, question, answer_b, answer_a)
    second = {"A": "B", "B": "A", "tie": "tie"}[swapped]

    if first == second:
        return PairwiseVerdict(winner=first, consistent=True)
    # El juez se contradijo según el orden → sesgo de posición → empate.
    return PairwiseVerdict(winner="tie", consistent=False,
                           reason="el juez cambió de opinión al invertir el orden")
