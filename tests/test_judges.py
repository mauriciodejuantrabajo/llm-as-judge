"""Tests de los tres modos de juez con jueces falsos (sin red)."""

from __future__ import annotations

from src.judges import direct_score, pairwise, reference_score
from tests.conftest import PositionBiasedJudge, ScriptedJudge


# --- direct scoring ---

def test_direct_score_devuelve_y_clampea():
    judge = ScriptedJudge([{"score": 4, "reason": "bien"}])
    v = direct_score(judge, "¿q?", "respuesta")
    assert v.score == 4 and "bien" in v.reason


def test_direct_score_clampea_fuera_de_escala():
    judge = ScriptedJudge([{"score": 9}])
    assert direct_score(judge, "q", "a", scale=(1, 5)).score == 5


def test_direct_score_redondea_decimal():
    judge = ScriptedJudge([{"score": 3.7}])
    assert direct_score(judge, "q", "a").score == 4


# --- reference-based ---

def test_reference_score_usa_la_referencia_en_el_prompt():
    judge = ScriptedJudge([{"score": 5}])
    reference_score(judge, "¿q?", "respuesta", "la referencia de oro")
    user_msg = judge.calls[0][-1]["content"]
    assert "la referencia de oro" in user_msg


# --- pairwise ---

def test_pairwise_sin_swap_una_sola_llamada():
    judge = ScriptedJudge([{"winner": "B"}])
    v = pairwise(judge, "q", "a", "b", swap=False)
    assert v.winner == "B" and v.consistent is None
    assert len(judge.calls) == 1


def test_pairwise_con_swap_consistente():
    # 1er orden (A,B) → gana A. 2do orden (B,A) → gana B, que traducido es A.
    judge = ScriptedJudge([{"winner": "A"}, {"winner": "B"}])
    v = pairwise(judge, "q", "a", "b", swap=True)
    assert v.winner == "A" and v.consistent is True


def test_swap_detecta_y_neutraliza_sesgo_de_posicion():
    # Un juez que siempre elige la primera opción: con swap se contradice → tie.
    v = pairwise(PositionBiasedJudge(), "q", "respA", "respB", swap=True)
    assert v.winner == "tie" and v.consistent is False


def test_pairwise_normaliza_texto_del_winner():
    judge = ScriptedJudge([{"winner": "Answer A is better"}], )
    v = pairwise(judge, "q", "a", "b", swap=False)
    assert v.winner == "A"
