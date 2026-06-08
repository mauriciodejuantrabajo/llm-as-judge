"""Tests del runner de calibración y el reporte, con jueces falsos (sin red)."""

from __future__ import annotations

from src.report import render_html
from src.runner import calibrate_pairwise, calibrate_scoring
from src.types import PairwiseCase, ScoreCase
from tests.conftest import PositionBiasedJudge, ScriptedJudge


def test_calibrate_scoring_empareja_y_calcula_metricas():
    cases = [
        ScoreCase(question="q1", answer="a1", human_score=5),
        ScoreCase(question="q2", answer="a2", human_score=2),
    ]
    # El juez acierta el primero, falla el segundo (humano 2 vs juez 4).
    judge = ScriptedJudge([{"score": 5}, {"score": 4}])
    report = calibrate_scoring(judge, cases, mode="direct", model_name="m")

    assert [c.judge_score for c in report.score_comparisons] == [5, 4]
    assert report.metrics["accuracy"] == 0.5
    assert "cohen_kappa" in report.metrics and "spearman" in report.metrics


def test_calibrate_reference_usa_modo_reference():
    cases = [ScoreCase(question="q", answer="a", human_score=3, reference="ref")]
    judge = ScriptedJudge([{"score": 3}])
    report = calibrate_scoring(judge, cases, mode="reference", model_name="m")
    assert report.mode == "reference"
    assert report.score_comparisons[0].judge_score == 3


def test_calibrate_pairwise_incluye_consistencia():
    cases = [
        PairwiseCase(question="q1", answer_a="a", answer_b="b", human_pref="A"),
        PairwiseCase(question="q2", answer_a="a", answer_b="b", human_pref="B"),
    ]
    # Juez sesgado a la primera: con swap, ambos casos quedan "tie" (inconsistente).
    report = calibrate_pairwise(PositionBiasedJudge(), cases, swap=True, model_name="m")
    assert all(c.judge_pref == "tie" for c in report.pairwise_comparisons)
    assert report.metrics["consistency"] == 0.0  # el juez nunca fue consistente


def test_report_html_scoring_y_pairwise():
    scoring = calibrate_scoring(
        ScriptedJudge([{"score": 5}]),
        [ScoreCase(question="cap de Francia", answer="París", human_score=5)],
        mode="direct", model_name="m",
    )
    htmldoc = render_html(scoring)
    assert "accuracy" in htmldoc and "cap de Francia" in htmldoc
