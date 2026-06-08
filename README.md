> **Idioma / Language:** **English** · [Español](README.es.md)

# ⚖️ llm-as-judge

**Three LLM-judge modes (direct scoring, reference-based, pairwise) and — the point of the project — their *calibration against human judgments*: accuracy, Cohen's kappa and correlation.** Because a judge that doesn't agree with humans can't evaluate anything.

---

## The problem

Using an LLM as a judge is now the standard way to evaluate other LLMs at scale. But almost nobody asks the question that actually matters: **does the judge agree with humans?** A judge that hands out nice-looking scores while disagreeing with human raters is worse than useless — it gives you false confidence.

On top of that, LLM judges have **known biases**. The worst in pairwise comparisons is **position bias**: the judge tends to prefer whichever answer comes *first* (or second), regardless of quality.

This project treats the **judge itself** as the object of study: it runs the three classic judging modes and **measures how well each one tracks human labels**.

## The solution

### Three judging modes

| Mode | What it asks the judge | When to use it |
|---|---|---|
| **direct** | "score this answer 1–5 by this rubric" | absolute quality, no reference available |
| **reference** | "compared to this gold answer, score 1–5" | you have a ground-truth answer |
| **pairwise** | "between A and B, which is better?" | comparing two systems/prompts |

Pairwise ships the project's key trick: **swap to neutralize position bias.** We ask in both orders — (A,B) and (B,A) — and if the judge flips its choice based on order, that's bias, so we record it as a tie and mark the judge *inconsistent*. The **consistency rate** becomes a metric of its own.

### Calibration against humans

Every mode is scored against human labels with metrics implemented from scratch (no scipy):

- **accuracy** — how often judge and human agree exactly.
- **Cohen's kappa** — agreement *corrected for chance*. With few categories two random raters agree often; kappa subtracts that. The headline number.
- **Pearson / Spearman** — do the scores move together (linearly / monotonically)?
- **MAE** — average gap in scale points.

The CLI turns kappa into a plain verdict: **reliable** (≥0.6), **use with caution** (≥0.4) or **unreliable**.

## Demo

```bash
python -m src.main --mode direct    --dataset examples/scoring.jsonl
python -m src.main --mode reference --dataset examples/scoring.jsonl
python -m src.main --mode pairwise  --dataset examples/pairwise.jsonl --html report.html
python -m src.main --mode pairwise  --dataset examples/pairwise.jsonl --no-swap   # see the bias
```

Real run of the bundled `direct` dataset (judge = `minimax-m3:cloud`):

```
accuracy 0.750 · cohen_kappa 0.681 (substantial) · pearson 0.933 · spearman 0.876 · mae 0.333
Calibration verdict: reliable
```

The judge tracks humans strongly — but not perfectly: it's slightly stricter on a couple of top answers. That's the **honest** outcome calibration is meant to surface, and exactly why you measure it instead of trusting the judge blindly. In `pairwise`, the two misses fall on the human *ties* — the judge forced a winner where the human saw a draw.

Needs Ollama running (`ollama serve`): the judge emits its verdicts.

## Architecture

| Module | Role |
|--------|-----|
| [src/judges.py](src/judges.py) | The **three judging modes**; pairwise includes the swap that neutralizes position bias. |
| [src/calibration.py](src/calibration.py) | Agreement metrics from scratch: **accuracy, Cohen's kappa, Pearson, Spearman, MAE**. |
| [src/runner.py](src/runner.py) | Runs a mode over a dataset and **pairs each verdict with the human label**. |
| [src/dataset.py](src/dataset.py) | Loads calibration datasets (with human gold) in JSONL. |
| [src/report.py](src/report.py) | Exports the calibration report to **HTML**. |
| [src/judge_io.py](src/judge_io.py) | Asks the judge for JSON and **parses it robustly**. |
| [src/types.py](src/types.py) | Core data: verdicts, cases, comparisons, report. |
| [src/llm.py](src/llm.py) | The single point that touches the network: chat via Ollama. |
| [src/main.py](src/main.py) | CLI with a Rich report, HTML export and a calibration verdict. |

### On the swap (why pairwise needs it)

Without swap, a judge with position bias quietly inflates whichever side you happen to list first — and you'd never know. The swap is cheap (one extra call per case) and turns an invisible bias into a measurable one: the bundled `PositionBiasedJudge` in the tests always picks the first option, and the swap correctly collapses every one of its verdicts to a tie.

## Installation

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env
```

With [Ollama](https://ollama.com) installed:

```bash
ollama pull minimax-m3:cloud   # the judge (reliable); local alternative: llama3.2
ollama serve
```

The default judge is **`minimax-m3:cloud`** (override with `--model` or `OLLAMA_MODEL`).

## Tests

```bash
pytest -q
```

26 tests, **all with mocks: no network, deterministic**. A `ScriptedJudge` returns canned verdicts and a `PositionBiasedJudge` always picks the first option (to prove the swap works). They cover the three modes (clamping, reference prompt, swap consistency), the calibration metrics against hand-computed values (kappa corrects chance, Spearman catches a monotone-but-nonlinear relation), the runner (pairing + aggregation) and dataset loading.

## Stack

Python · LLM-as-judge (Ollama) · 3 judging modes · position-bias swap · calibration metrics (own) · Rich · HTML export · pytest

---

📄 [MIT License](LICENSE) · Mauricio De Juan
