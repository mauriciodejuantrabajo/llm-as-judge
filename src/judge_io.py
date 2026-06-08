"""
Helper para pedir veredictos JSON al juez y parsearlos de forma robusta.

Los modelos no siempre devuelven JSON limpio: lo envuelven en explicaciones, lo
meten en bloques ```json, le agregan comentarios // o dejan comas colgando. En
vez de fallar, extraemos y limpiamos.
"""

from __future__ import annotations

import json
import re

from .llm import ChatModel


def ask_json(client: ChatModel, system: str, user: str) -> dict | list:
    """Pide al juez una respuesta JSON y la parsea tolerando texto alrededor."""
    raw = client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.0,
    )
    return extract_json(raw)


def _loads(candidate: str) -> dict | list:
    cleaned = re.sub(r"//[^\n\r]*", "", candidate)      # comentarios // ...
    cleaned = re.sub(r",(\s*[}\]])", r"\1", cleaned)    # comas finales
    return json.loads(cleaned)


def extract_json(text: str) -> dict | list:
    """Extrae el primer objeto/arreglo JSON de un texto, tolerante a ruido."""
    stripped = text.strip()
    try:
        return _loads(stripped)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.DOTALL)
    if fenced:
        try:
            return _loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = stripped.find(opener)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(stripped)):
            if stripped[i] == opener:
                depth += 1
            elif stripped[i] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return _loads(stripped[start : i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"No se pudo extraer JSON del veredicto del juez: {text!r}")
