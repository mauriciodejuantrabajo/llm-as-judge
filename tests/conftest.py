"""Dobles de prueba: jueces falsos para scoring y pairwise, sin red."""

from __future__ import annotations

import json


class ScriptedJudge:
    """Juez falso: devuelve respuestas JSON predefinidas en orden de llamada."""

    def __init__(self, responses: list, model: str = "judge") -> None:
        self._queue = [r if isinstance(r, str) else json.dumps(r) for r in responses]
        self.model = model
        self.calls: list[list[dict]] = []

    def chat(self, messages, temperature: float = 0.0) -> str:
        self.calls.append(messages)
        return self._queue.pop(0) if self._queue else "{}"


class PositionBiasedJudge:
    """Juez con sesgo de posición puro: SIEMPRE elige la primera opción (A).

    Sirve para probar que el swap detecta y neutraliza el sesgo: como elige la
    primera siempre, al invertir el orden se contradice → el swap lo vuelve tie.
    """

    model = "biased"

    def chat(self, messages, temperature: float = 0.0) -> str:
        return json.dumps({"winner": "A", "reason": "elijo la primera"})
