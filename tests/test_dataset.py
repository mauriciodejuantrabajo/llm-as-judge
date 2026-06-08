"""Tests de carga/validación de datasets de calibración."""

from __future__ import annotations

import pytest

from src.dataset import DatasetError, load_pairwise_cases, load_score_cases


def test_load_score_cases_ok(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(
        '{"question":"q","answer":"a","human_score":5,"reference":"r"}\n'
        '{"question":"q2","answer":"a2","human_score":2}\n',
        encoding="utf-8",
    )
    cases = load_score_cases(p)
    assert cases[0].human_score == 5 and cases[0].reference == "r"
    assert cases[1].human_score == 2


def test_score_sin_human_score_falla(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text('{"question":"q","answer":"a"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="human_score"):
        load_score_cases(p)


def test_load_pairwise_normaliza_pref(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(
        '{"question":"q","answer_a":"a","answer_b":"b","human_pref":"a"}\n'
        '{"question":"q","answer_a":"a","answer_b":"b","human_pref":"TIE"}\n',
        encoding="utf-8",
    )
    cases = load_pairwise_cases(p)
    assert cases[0].human_pref == "A"
    assert cases[1].human_pref == "tie"


def test_pairwise_pref_invalida_falla(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text('{"question":"q","answer_a":"a","answer_b":"b","human_pref":"X"}\n', encoding="utf-8")
    with pytest.raises(DatasetError):
        load_pairwise_cases(p)


def test_archivo_inexistente_falla(tmp_path):
    with pytest.raises(DatasetError, match="No existe"):
        load_score_cases(tmp_path / "nope.jsonl")
