"""
CLI de llm-as-judge: calibra un juez LLM contra juicios humanos.

Uso:
    python -m src.main --mode direct    --dataset examples/scoring.jsonl
    python -m src.main --mode reference --dataset examples/scoring.jsonl
    python -m src.main --mode pairwise  --dataset examples/pairwise.jsonl
    python -m src.main --mode pairwise  --dataset ... --no-swap    # sin mitigar sesgo
    python -m src.main --mode direct    --dataset ... --html report.html

Necesita Ollama corriendo (`ollama serve`). Juez por defecto minimax-m3:cloud.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from .calibration import interpret_kappa
from .dataset import DatasetError, load_pairwise_cases, load_score_cases
from .llm import LLMError, OllamaClient
from .report import save_html
from .runner import calibrate_pairwise, calibrate_scoring
from .types import CalibrationReport

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

console = Console()


def _print_scoring(report: CalibrationReport) -> None:
    table = Table(title=f"Calibración (modo {report.mode})", title_style="bold cyan", expand=True)
    table.add_column("Pregunta", overflow="fold")
    table.add_column("Humano", justify="right")
    table.add_column("Juez", justify="right")
    table.add_column("", width=2)
    for c in report.score_comparisons:
        ok = c.judge_score == c.case.human_score
        mark = "[green]=[/]" if ok else "[yellow]≠[/]"
        table.add_row(c.case.question, str(c.case.human_score), str(c.judge_score), mark)
    console.print(table)


def _print_pairwise(report: CalibrationReport) -> None:
    table = Table(title="Calibración (modo pairwise)", title_style="bold cyan", expand=True)
    table.add_column("Pregunta", overflow="fold")
    table.add_column("Humano", justify="center")
    table.add_column("Juez", justify="center")
    table.add_column("", width=2)
    table.add_column("swap", justify="center")
    for c in report.pairwise_comparisons:
        ok = c.judge_pref == c.case.human_pref
        mark = "[green]=[/]" if ok else "[yellow]≠[/]"
        cons = "" if c.consistent is None else ("[green]✓[/]" if c.consistent else "[red]✗[/]")
        table.add_row(c.case.question, c.case.human_pref, c.judge_pref, mark, cons)
    console.print(table)


def _print_metrics(report: CalibrationReport) -> None:
    parts = []
    for name, value in report.metrics.items():
        label = f"{name} [bold]{value:.3f}[/bold]"
        if name == "cohen_kappa":
            label += f" [dim]({interpret_kappa(value)})[/dim]"
        parts.append(label)
    console.print("\n" + "  ·  ".join(parts))
    kappa = report.metrics.get("cohen_kappa", 0.0)
    verdict = ("confiable" if kappa >= 0.6 else "usar con cautela" if kappa >= 0.4 else "poco confiable")
    style = "green" if kappa >= 0.6 else "yellow" if kappa >= 0.4 else "red"
    console.print(f"Veredicto de calibración: [bold {style}]{verdict}[/] [dim](según Cohen's kappa)[/dim]")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Calibra un juez LLM contra juicios humanos.")
    parser.add_argument("--mode", required=True, choices=["direct", "reference", "pairwise"],
                        help="Modo de juez a calibrar.")
    parser.add_argument("--dataset", required=True, help="Dataset JSONL con labels humanas.")
    parser.add_argument("--model", help="Sobreescribe el modelo del juez.")
    parser.add_argument("--no-swap", action="store_true", help="Pairwise sin mitigar el sesgo de posición.")
    parser.add_argument("--html", help="Exporta el reporte HTML (opcional).")
    args = parser.parse_args(argv)

    client = OllamaClient(model=args.model) if args.model else OllamaClient()

    try:
        if args.mode == "pairwise":
            cases = load_pairwise_cases(args.dataset)
        else:
            cases = load_score_cases(args.dataset)
    except DatasetError as exc:
        console.print(f"[red]Error de dataset:[/red] {exc}")
        return 1

    console.print(
        f"[green]✓[/green] {len(cases)} casos · modo [bold]{args.mode}[/bold] · "
        f"juez [bold]{client.model}[/bold]\n"
    )

    def on_progress(i: int, total: int, q: str) -> None:
        console.print(f"[dim]({i}/{total})[/dim] {q}")

    try:
        if args.mode == "pairwise":
            report = calibrate_pairwise(client, cases, swap=not args.no_swap,
                                        model_name=client.model, on_progress=on_progress)
        else:
            report = calibrate_scoring(client, cases, mode=args.mode,
                                       model_name=client.model, on_progress=on_progress)
    except LLMError as exc:
        console.print(f"[red]Error de Ollama:[/red] {exc}")
        return 1

    console.print()
    if args.mode == "pairwise":
        _print_pairwise(report)
    else:
        _print_scoring(report)
    _print_metrics(report)

    if args.html:
        path = save_html(report, args.html)
        console.print(f"\n[green]✓[/green] Reporte HTML guardado en [bold]{path}[/bold]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
