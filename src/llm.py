"""
Capa de acceso a Ollama: chat (el juez emite sus veredictos).

Único punto que toca la red. Los modos de juez, las métricas de calibración y el
reporte son Python puro y se testean con mocks. Modelo por defecto
`minimax-m3:cloud`, un juez confiable, configurable por variables de entorno.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

import requests


class LLMError(RuntimeError):
    """Error al comunicarse con Ollama."""


class ChatModel(Protocol):
    """Cualquier objeto capaz de generar texto a partir de mensajes."""

    def chat(self, messages: list[dict[str, Any]], temperature: float = ...) -> str:
        ...


class OllamaClient:
    """Cliente Ollama para chat (local o cloud)."""

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        timeout: int = 180,
    ) -> None:
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "minimax-m3:cloud")
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.0) -> str:
        """Envía la conversación y devuelve el texto de la respuesta.

        `temperature=0` por defecto: un juez debe ser lo más determinista posible
        para que su calibración sea reproducible.
        """
        url = f"{self.host}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            raise LLMError(
                f"No se pudo conectar a Ollama en {self.host}. "
                "¿Está corriendo `ollama serve`?"
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise LLMError(f"Ollama respondió con error: {exc}") from exc
        data = resp.json()
        try:
            return data["message"]["content"].strip()
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Respuesta inesperada de Ollama: {data}") from exc


def get_client() -> OllamaClient:
    """Devuelve el cliente Ollama configurado por variables de entorno."""
    return OllamaClient()
