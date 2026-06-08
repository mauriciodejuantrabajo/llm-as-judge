> **Idioma / Language:** [English](README.md) · **Español**

# ⚖️ llm-as-judge

**Tres modos de juez LLM (scoring directo, reference-based, pairwise) y —el punto del proyecto— su *calibración contra juicios humanos*: accuracy, Cohen's kappa y correlación.** Porque un juez que no concuerda con los humanos no puede evaluar nada.

---

## El problema

Usar un LLM como juez es hoy la forma estándar de evaluar otros LLMs a escala. Pero casi nadie hace la pregunta que de verdad importa: **¿el juez concuerda con los humanos?** Un juez que reparte puntajes lindos mientras discrepa de los evaluadores humanos es peor que inútil: te da confianza falsa.

Además, los jueces LLM tienen **sesgos conocidos**. El peor en comparaciones por pares es el **sesgo de posición**: el juez tiende a preferir la respuesta que va *primera* (o segunda), sin importar la calidad.

Este proyecto trata al **juez mismo** como objeto de estudio: corre los tres modos clásicos y **mide qué tan bien sigue cada uno a las labels humanas**.

## La solución

### Tres modos de juez

| Modo | Qué le pregunta al juez | Cuándo usarlo |
|---|---|---|
| **direct** | "puntuá esta respuesta 1–5 con esta rúbrica" | calidad absoluta, sin referencia |
| **reference** | "comparada con esta respuesta de oro, puntuá 1–5" | tenés una respuesta correcta |
| **pairwise** | "entre A y B, ¿cuál es mejor?" | comparar dos sistemas/prompts |

Pairwise trae el truco clave del proyecto: **swap para neutralizar el sesgo de posición.** Preguntamos en ambos órdenes —(A,B) y (B,A)— y si el juez cambia su elección según el orden, eso es sesgo: lo registramos como empate y marcamos al juez *inconsistente*. La **tasa de consistencia** pasa a ser una métrica en sí misma.

### Calibración contra humanos

Cada modo se mide contra las labels humanas con métricas implementadas desde cero (sin scipy):

- **accuracy** — cuántas veces juez y humano coinciden exacto.
- **Cohen's kappa** — acuerdo *corregido por azar*. Con pocas categorías dos evaluadores al azar coinciden seguido; kappa lo descuenta. El número principal.
- **Pearson / Spearman** — ¿los puntajes se mueven juntos (lineal / monótonamente)?
- **MAE** — diferencia promedio en puntos de escala.

El CLI traduce kappa a un veredicto claro: **confiable** (≥0.6), **usar con cautela** (≥0.4) o **poco confiable**.

## Demo

```bash
python -m src.main --mode direct    --dataset examples/scoring.jsonl
python -m src.main --mode reference --dataset examples/scoring.jsonl
python -m src.main --mode pairwise  --dataset examples/pairwise.jsonl --html report.html
python -m src.main --mode pairwise  --dataset examples/pairwise.jsonl --no-swap   # ver el sesgo
```

Corrida real del dataset `direct` incluido (juez = `minimax-m3:cloud`):

```
accuracy 0.750 · cohen_kappa 0.681 (sustancial) · pearson 0.933 · spearman 0.876 · mae 0.333
Veredicto de calibración: confiable
```

El juez sigue a los humanos con fuerza — pero no perfecto: es un poco más severo en un par de respuestas top. Ese es el resultado **honesto** que la calibración busca exponer, y justo por eso se mide en vez de confiar a ciegas. En `pairwise`, los dos fallos caen en los *empates* humanos: el juez forzó un ganador donde el humano vio un empate.

Necesita Ollama corriendo (`ollama serve`): el juez emite sus veredictos.

## Arquitectura

| Módulo | Rol |
|--------|-----|
| [src/judges.py](src/judges.py) | Los **tres modos de juez**; pairwise incluye el swap que neutraliza el sesgo de posición. |
| [src/calibration.py](src/calibration.py) | Métricas de acuerdo desde cero: **accuracy, Cohen's kappa, Pearson, Spearman, MAE**. |
| [src/runner.py](src/runner.py) | Corre un modo sobre un dataset y **empareja cada veredicto con la label humana**. |
| [src/dataset.py](src/dataset.py) | Carga datasets de calibración (con gold humano) en JSONL. |
| [src/report.py](src/report.py) | Exporta el reporte de calibración a **HTML**. |
| [src/judge_io.py](src/judge_io.py) | Le pide JSON al juez y lo **parsea de forma robusta**. |
| [src/types.py](src/types.py) | Datos core: veredictos, casos, comparaciones, reporte. |
| [src/llm.py](src/llm.py) | Único punto que toca la red: chat vía Ollama. |
| [src/main.py](src/main.py) | CLI con reporte Rich, export HTML y veredicto de calibración. |

### Sobre el swap (por qué pairwise lo necesita)

Sin swap, un juez con sesgo de posición infla en silencio el lado que listes primero — y nunca te enterarías. El swap es barato (una llamada extra por caso) y convierte un sesgo invisible en uno medible: el `PositionBiasedJudge` de los tests siempre elige la primera opción, y el swap colapsa correctamente todos sus veredictos a empate.

## Instalación

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env
```

Con [Ollama](https://ollama.com) instalado:

```bash
ollama pull minimax-m3:cloud   # el juez (confiable); alternativa local: llama3.2
ollama serve
```

El juez por defecto es **`minimax-m3:cloud`** (sobreescribible con `--model` o `OLLAMA_MODEL`).

## Tests

```bash
pytest -q
```

26 tests, **todos con mocks: sin red, deterministas**. Un `ScriptedJudge` devuelve veredictos predefinidos y un `PositionBiasedJudge` siempre elige la primera opción (para probar que el swap funciona). Cubren los tres modos (clamping, prompt de referencia, consistencia del swap), las métricas de calibración contra valores calculados a mano (kappa corrige azar, Spearman capta una relación monótona-no-lineal), el runner (emparejado + agregación) y la carga de datasets.

## Stack

Python · LLM-as-judge (Ollama) · 3 modos de juez · swap anti sesgo de posición · métricas de calibración (propias) · Rich · export HTML · pytest

---

📄 [MIT License](LICENSE) · Mauricio De Juan
