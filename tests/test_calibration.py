"""Tests de las métricas de calibración con valores conocidos a mano."""

from __future__ import annotations

from src.calibration import (
    accuracy,
    cohen_kappa,
    interpret_kappa,
    mae,
    pearson,
    spearman,
)


def test_accuracy_perfecta_y_parcial():
    assert accuracy([1, 2, 3], [1, 2, 3]) == 1.0
    assert accuracy([1, 2, 3], [1, 2, 9]) == 2 / 3


def test_cohen_kappa_acuerdo_perfecto_es_uno():
    assert cohen_kappa(["A", "B", "A"], ["A", "B", "A"]) == 1.0


def test_cohen_kappa_acuerdo_de_azar_es_cerca_de_cero():
    # Juez y humano sin relación real, frecuencias balanceadas.
    judge = ["A", "B", "A", "B"]
    human = ["A", "A", "B", "B"]  # coincide en 2 de 4 = accuracy 0.5, esperable por azar
    assert abs(cohen_kappa(judge, human)) < 0.1


def test_cohen_kappa_menor_que_accuracy_corrige_azar():
    # Acuerdo observado 0.8 pero con clases muy desbalanceadas → kappa < accuracy.
    judge = ["A", "A", "A", "A", "B"]
    human = ["A", "A", "A", "B", "A"]
    assert accuracy(judge, human) == 0.6
    assert cohen_kappa(judge, human) < 0.6


def test_pearson_correlacion_perfecta():
    assert abs(pearson([1, 2, 3, 4], [2, 4, 6, 8]) - 1.0) < 1e-9


def test_pearson_serie_constante_es_cero():
    assert pearson([3, 3, 3], [1, 2, 3]) == 0.0


def test_spearman_monotono_no_lineal():
    # Relación monótona pero no lineal: Spearman = 1, Pearson < 1.
    judge = [1, 2, 3, 4]
    human = [1, 4, 9, 16]
    assert abs(spearman(judge, human) - 1.0) < 1e-9
    assert pearson(judge, human) < 1.0


def test_mae():
    assert mae([3, 3, 5], [3, 4, 1]) == (0 + 1 + 4) / 3


def test_interpret_kappa_etiquetas():
    assert interpret_kappa(-0.1) == "peor que el azar"
    assert interpret_kappa(0.5) == "moderado"
    assert interpret_kappa(0.85) == "casi perfecto"
