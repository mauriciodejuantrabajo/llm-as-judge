"""
Export del reporte de calibración a HTML autocontenido.

Muestra el veredicto del juez junto al humano caso por caso (para ver dónde
discrepan) y arriba las métricas de acuerdo con su interpretación.
"""

from __future__ import annotations

import html
from pathlib import Path

from .calibration import interpret_kappa
from .types import CalibrationReport


def _metric_chips(metrics: dict) -> str:
    chips = []
    for name, value in metrics.items():
        extra = f" · {interpret_kappa(value)}" if name == "cohen_kappa" else ""
        chips.append(
            f'<span class="chip"><b>{html.escape(name)}</b> {value:.3f}{extra}</span>'
        )
    return "".join(chips)


def _scoring_rows(report: CalibrationReport) -> str:
    rows = []
    for c in report.score_comparisons:
        match = "✅" if c.judge_score == c.case.human_score else "⚠️"
        rows.append(
            f"<tr><td class='q'>{html.escape(c.case.question)}"
            f"<div class='a'>{html.escape(c.case.answer)}</div></td>"
            f"<td>{c.case.human_score}</td><td>{c.judge_score}</td><td>{match}</td></tr>"
        )
    return (
        "<tr><th>Pregunta / respuesta</th><th>Humano</th><th>Juez</th><th></th></tr>"
        + "".join(rows)
    )


def _pairwise_rows(report: CalibrationReport) -> str:
    rows = []
    for c in report.pairwise_comparisons:
        match = "✅" if c.judge_pref == c.case.human_pref else "⚠️"
        cons = "" if c.consistent is None else ("consistente" if c.consistent else "inconsistente")
        rows.append(
            f"<tr><td class='q'>{html.escape(c.case.question)}</td>"
            f"<td>{c.case.human_pref}</td><td>{c.judge_pref}</td>"
            f"<td>{match}</td><td class='c'>{cons}</td></tr>"
        )
    return (
        "<tr><th>Pregunta</th><th>Humano</th><th>Juez</th><th></th><th>swap</th></tr>"
        + "".join(rows)
    )


def render_html(report: CalibrationReport) -> str:
    """Genera el HTML del reporte de calibración."""
    body = _pairwise_rows(report) if report.mode == "pairwise" else _scoring_rows(report)
    kappa = report.metrics.get("cohen_kappa", 0.0)
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>llm-as-judge · calibración ({html.escape(report.mode)})</title>
<style>
  body {{ font-family: system-ui, sans-serif; background:#0d0f1a; color:#e6e8f5; margin:0; padding:32px; }}
  h1 {{ font-size:1.6rem; margin:0 0 4px; }}
  .meta {{ color:#9aa3d4; margin-bottom:16px; }}
  .chips {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:22px; }}
  .chip {{ border:1px solid rgba(129,140,248,.4); border-radius:999px; padding:6px 14px;
           background:rgba(129,140,248,.1); font-size:.9rem; }}
  .chip b {{ color:#c7d2fe; }}
  table {{ border-collapse:collapse; width:100%; font-size:.92rem; }}
  th, td {{ border:1px solid #2a2f45; padding:8px 12px; text-align:center; }}
  th {{ background:#161a2e; color:#c7d2fe; }}
  td.q {{ text-align:left; max-width:560px; }}
  td.q .a {{ color:#8b93b8; font-size:.82rem; margin-top:4px; }}
  td.c {{ color:#9aa3d4; font-size:.82rem; }}
</style></head>
<body>
  <h1>⚖️ Calibración del juez — modo {html.escape(report.mode)}</h1>
  <div class="meta">Juez: <code>{html.escape(report.model)}</code> · acuerdo (kappa) <b>{interpret_kappa(kappa)}</b></div>
  <div class="chips">{_metric_chips(report.metrics)}</div>
  <table>{body}</table>
</body></html>"""


def save_html(report: CalibrationReport, path: str | Path) -> Path:
    """Escribe el reporte HTML a disco y devuelve la ruta."""
    path = Path(path)
    path.write_text(render_html(report), encoding="utf-8")
    return path
