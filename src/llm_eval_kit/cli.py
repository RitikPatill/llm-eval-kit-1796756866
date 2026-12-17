from __future__ import annotations

import sys

import click
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from llm_eval_kit.history import HistoryStore
from llm_eval_kit.models import CaseResult, EvalSuite
from llm_eval_kit.runner import EvalRunner

console = Console()


def _infer_provider(model: str) -> str:
    return "anthropic" if model.startswith("claude") else "openai"


def _make_results_table() -> Table:
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Strategy")
    table.add_column("Expected")
    table.add_column("Actual")
    table.add_column("Score", justify="right")
    table.add_column("Pass")
    return table


def _add_case_row(table: Table, result: CaseResult) -> None:
    score_text = Text(f"{result.score:.2f}", style="green" if result.passed else "red")
    pass_text = Text("✓" if result.passed else "✗", style="green" if result.passed else "red")
    table.add_row(
        result.case_id,
        result.strategy,
        result.expected[:40],
        result.actual[:40] if result.actual else "",
        score_text,
        pass_text,
    )


@click.group()
def main():
    """llm-eval-kit: structured LLM evaluation harness."""


@main.command("run")
@click.argument("suite_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--threshold", type=float, default=None, help="Override suite threshold (0.0–1.0).")
@click.option("--db", default="eval_history.db", show_default=True, help="Path to SQLite history DB.")
@click.option("--no-history", is_flag=True, help="Skip writing to history DB.")
@click.option(
    "--api-key",
    envvar=["OPENAI_API_KEY", "ANTHROPIC_API_KEY"],
    default=None,
    hidden=True,
)
def run_cmd(suite_path: str, threshold: float | None, db: str, no_history: bool, api_key: str | None) -> None:
    """Run an eval suite and stream results."""
    suite = EvalSuite.from_jsonl(suite_path)
    if threshold is not None:
        suite = suite.model_copy(update={"threshold": threshold})

    history_store = None if no_history else HistoryStore(db)
    runner = EvalRunner(suite, api_key=api_key, history_store=history_store)

    table = _make_results_table()

    with Live(table, console=console, refresh_per_second=10):
        run_result = runner.run(on_case_done=lambda r: _add_case_row(table, r))

    status = "[green]PASSED[/green]" if run_result.passed else "[red]FAILED[/red]"
    summary = (
        f"Suite: [bold]{run_result.suite_name}[/bold]  "
        f"Model: [bold]{run_result.model}[/bold]  "
        f"Score: [bold]{run_result.aggregate_score:.2f}[/bold]  "
        f"Threshold: {suite.threshold:.2f}  "
        f"Status: {status}  "
        f"Run ID: [dim]{run_result.run_id}[/dim]"
    )
    console.print(Panel(summary, title="Eval Summary"))

    if not run_result.passed:
        raise SystemExit(1)


@main.command("diff")
@click.argument("suite_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--model-a", required=True, help="First model name.")
@click.option("--model-b", required=True, help="Second model name.")
@click.option("--provider-a", default=None, help="openai or anthropic (auto-detected if omitted).")
@click.option("--provider-b", default=None, help="openai or anthropic (auto-detected if omitted).")
@click.option(
    "--api-key",
    envvar=["OPENAI_API_KEY", "ANTHROPIC_API_KEY"],
    default=None,
    hidden=True,
)
def diff_cmd(
    suite_path: str,
    model_a: str,
    model_b: str,
    provider_a: str | None,
    provider_b: str | None,
    api_key: str | None,
) -> None:
    """Run the same suite against two models and diff results."""
    suite = EvalSuite.from_jsonl(suite_path)

    resolved_a = provider_a or _infer_provider(model_a)
    resolved_b = provider_b or _infer_provider(model_b)

    suite_a = suite.model_copy(update={"model": model_a, "provider": resolved_a})
    suite_b = suite.model_copy(update={"model": model_b, "provider": resolved_b})

    with console.status(f"Running {model_a}…"):
        result_a = EvalRunner(suite_a, api_key=api_key).run()

    with console.status(f"Running {model_b}…"):
        result_b = EvalRunner(suite_b, api_key=api_key).run()

    # Index results by case_id
    cases_a = {r.case_id: r for r in result_a.cases}
    cases_b = {r.case_id: r for r in result_b.cases}
    all_ids = list(dict.fromkeys([r.case_id for r in result_a.cases] + [r.case_id for r in result_b.cases]))

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Expected")
    table.add_column(f"{model_a} actual")
    table.add_column(f"{model_a} score", justify="right")
    table.add_column(f"{model_b} actual")
    table.add_column(f"{model_b} score", justify="right")
    table.add_column("Winner")

    for case_id in all_ids:
        ra = cases_a.get(case_id)
        rb = cases_b.get(case_id)
        expected = (ra or rb).expected[:40] if (ra or rb) else ""
        actual_a = ra.actual[:40] if ra else ""
        actual_b = rb.actual[:40] if rb else ""
        score_a = ra.score if ra else 0.0
        score_b = rb.score if rb else 0.0

        if score_a > score_b:
            winner = Text(model_a, style="green")
        elif score_b > score_a:
            winner = Text(model_b, style="green")
        else:
            winner = Text("tie", style="dim")

        table.add_row(
            case_id,
            expected,
            actual_a,
            Text(f"{score_a:.2f}", style="green" if (ra and ra.passed) else "red"),
            actual_b,
            Text(f"{score_b:.2f}", style="green" if (rb and rb.passed) else "red"),
            winner,
        )

    console.print(table)

    avg_a = result_a.aggregate_score
    avg_b = result_b.aggregate_score
    if avg_a > avg_b:
        overall_winner = model_a
    elif avg_b > avg_a:
        overall_winner = model_b
    else:
        overall_winner = "tie"

    console.print(
        f"\nModel A ([bold]{model_a}[/bold]) avg: {avg_a:.2f} | "
        f"Model B ([bold]{model_b}[/bold]) avg: {avg_b:.2f} | "
        f"Winner: [bold]{overall_winner}[/bold]"
    )
