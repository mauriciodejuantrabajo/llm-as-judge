"""
Métricas de calibración: ¿el juez LLM concuerda con los humanos?

Este es el sello del proyecto. Un juez que puntúa lindo pero NO concuerda con el
juicio humano no sirve para evaluar nada. Acá medimos ese acuerdo con cuatro
lentes, implementadas desde cero (sin scipy):

  accuracy          → fracción de veces que juez y humano coinciden exacto.
  cohen_kappa       → acuerdo corregido por azar. Crucial: con pocas clases, dos
                      jueces al azar coinciden seguido; kappa descuenta eso.
                      <0 peor que azar; 0 azar; 0.6-0.8 bueno; >0.8 muy bueno.
  pearson           → correlación lineal entre los puntajes (¿suben juntos?).
  spearman          → correlación de rangos (monótona, robusta a la escala).
  mae               → error absoluto medio entre puntajes (en puntos de escala).

Para scoring usamos las cuatro; para pairwise (categórico) usamos accuracy y
kappa, que son las que aplican a clases.
"""

from __future__ import annotations

from collections import Counter


def accuracy(judge: list, human: list) -> float:
    """Fracción de pares en los que juez y humano coinciden exactamente."""
    if not judge:
        return 0.0
    hits = sum(1 for j, h in zip(judge, human) if j == h)
    return hits / len(judge)


def cohen_kappa(judge: list, human: list) -> float:
    """Cohen's kappa: acuerdo observado corregido por el acuerdo esperado al azar.

        kappa = (p_o - p_e) / (1 - p_e)

    donde p_o es el acuerdo observado y p_e el esperado si ambos asignaran clases
    al azar respetando sus frecuencias marginales.
    """
    n = len(judge)
    if n == 0:
        return 0.0
    p_o = accuracy(judge, human)

    judge_counts = Counter(judge)
    human_counts = Counter(human)
    labels = set(judge_counts) | set(human_counts)
    p_e = sum((judge_counts.get(l, 0) / n) * (human_counts.get(l, 0) / n) for l in labels)

    if p_e == 1.0:  # todos pusieron la misma clase: acuerdo perfecto por definición
        return 1.0
    return (p_o - p_e) / (1 - p_e)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def pearson(judge: list, human: list) -> float:
    """Correlación de Pearson entre dos series numéricas (lineal)."""
    n = len(judge)
    if n == 0:
        return 0.0
    mj, mh = _mean(judge), _mean(human)
    num = sum((j - mj) * (h - mh) for j, h in zip(judge, human))
    den = (sum((j - mj) ** 2 for j in judge) ** 0.5) * (sum((h - mh) ** 2 for h in human) ** 0.5)
    if den == 0:  # alguna serie es constante: correlación indefinida → 0
        return 0.0
    return num / den


def _rankdata(values: list[float]) -> list[float]:
    """Rangos 1..n con promedio en los empates (como hace scipy.rankdata)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # 1-based, promedio del bloque empatado
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman(judge: list, human: list) -> float:
    """Correlación de Spearman: Pearson sobre los rangos (monótona)."""
    if not judge:
        return 0.0
    return pearson(_rankdata(judge), _rankdata(human))


def mae(judge: list, human: list) -> float:
    """Error absoluto medio entre los puntajes (en puntos de escala)."""
    if not judge:
        return 0.0
    return sum(abs(j - h) for j, h in zip(judge, human)) / len(judge)


def score_metrics(judge: list[int], human: list[int]) -> dict[str, float]:
    """Todas las métricas relevantes para puntajes numéricos."""
    return {
        "accuracy": round(accuracy(judge, human), 4),
        "cohen_kappa": round(cohen_kappa(judge, human), 4),
        "pearson": round(pearson(judge, human), 4),
        "spearman": round(spearman(judge, human), 4),
        "mae": round(mae(judge, human), 4),
    }


def pairwise_metrics(judge: list[str], human: list[str]) -> dict[str, float]:
    """Métricas relevantes para preferencias categóricas (A/B/tie)."""
    return {
        "accuracy": round(accuracy(judge, human), 4),
        "cohen_kappa": round(cohen_kappa(judge, human), 4),
    }


def interpret_kappa(kappa: float) -> str:
    """Etiqueta cualitativa estándar (Landis & Koch) para un valor de kappa."""
    if kappa < 0:
        return "peor que el azar"
    if kappa < 0.20:
        return "leve"
    if kappa < 0.40:
        return "aceptable"
    if kappa < 0.60:
        return "moderado"
    if kappa < 0.80:
        return "sustancial"
    return "casi perfecto"
