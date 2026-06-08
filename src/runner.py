"""
Runner de calibración: corre un modo de juez sobre un dataset y mide el acuerdo
con los humanos.

Para cada caso le pide su veredicto al juez, lo empareja con el juicio humano y
al final calcula las métricas de calibración. El resultado dice, con números, si
podés confiar en ese juez para evaluar de forma automática.
"""

from __future__ import annotations

from . import calibration
from .judges import direct_score, pairwise, reference_score
from .llm import ChatModel
from .types import (
    CalibrationReport,
    PairwiseCase,
    PairwiseComparison,
    ScoreCase,
    ScoreComparison,
)


def calibrate_scoring(
    client: ChatModel,
    cases: list[ScoreCase],
    mode: str = "direct",
    rubric: str | None = None,
    scale: tuple[int, int] = (1, 5),
    model_name: str = "desconocido",
    on_progress=None,
) -> CalibrationReport:
    """Calibra un juez de scoring (direct o reference) contra puntajes humanos."""
    if mode not in ("direct", "reference"):
        raise ValueError("mode debe ser 'direct' o 'reference'.")
    report = CalibrationReport(mode=mode, model=model_name)
    total = len(cases)
    for i, case in enumerate(cases, start=1):
        if on_progress is not None:
            on_progress(i, total, case.question)
        if mode == "reference":
            verdict = reference_score(client, case.question, case.answer, case.reference, scale)
        else:
            kwargs = {"rubric": rubric} if rubric else {}
            verdict = direct_score(client, case.question, case.answer, scale=scale, **kwargs)
        report.score_comparisons.append(
            ScoreComparison(case=case, judge_score=verdict.score, reason=verdict.reason)
        )

    judge_scores = [c.judge_score for c in report.score_comparisons]
    human_scores = [c.case.human_score for c in report.score_comparisons]
    report.metrics = calibration.score_metrics(judge_scores, human_scores)
    return report


def calibrate_pairwise(
    client: ChatModel,
    cases: list[PairwiseCase],
    swap: bool = True,
    model_name: str = "desconocido",
    on_progress=None,
) -> CalibrationReport:
    """Calibra un juez pairwise (con swap anti-sesgo) contra preferencias humanas."""
    report = CalibrationReport(mode="pairwise", model=model_name)
    total = len(cases)
    for i, case in enumerate(cases, start=1):
        if on_progress is not None:
            on_progress(i, total, case.question)
        verdict = pairwise(client, case.question, case.answer_a, case.answer_b, swap=swap)
        report.pairwise_comparisons.append(
            PairwiseComparison(
                case=case, judge_pref=verdict.winner,
                consistent=verdict.consistent, reason=verdict.reason,
            )
        )

    judge_prefs = [c.judge_pref for c in report.pairwise_comparisons]
    human_prefs = [c.case.human_pref for c in report.pairwise_comparisons]
    report.metrics = calibration.pairwise_metrics(judge_prefs, human_prefs)

    # Métrica extra propia del pairwise con swap: tasa de consistencia del juez.
    if swap and report.pairwise_comparisons:
        consistent = [c for c in report.pairwise_comparisons if c.consistent is not None]
        if consistent:
            rate = sum(1 for c in consistent if c.consistent) / len(consistent)
            report.metrics["consistency"] = round(rate, 4)
    return report
