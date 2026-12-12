"""Typer + Rich command-line interface."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from lodestar.agents.general import GeneralAgent
from lodestar.agents.models import (
    AgentRunner,
    AgnoRunner,
    read_active_cooldowns,
    read_daily_budget_used,
)
from lodestar.agents.retriever import RetrieverAgent
from lodestar.config import Settings
from lodestar.coordinator.classifier import LLMClassifier
from lodestar.coordinator.coordinator import Coordinator
from lodestar.coordinator.rules import RuleRouter
from lodestar.errors import ConfigError, LodestarError
from lodestar.evaluation import run_e2e_evaluation
from lodestar.ingestion.pipeline import ingest_directory
from lodestar.retrieval.embedder import Embedder, FastEmbedder
from lodestar.retrieval.search import HybridRetriever
from lodestar.retrieval.store import (
    count_chunks,
    get_fts_built_at,
    list_document_titles,
    open_connection,
)
from lodestar.schemas import AssistantResponse
from lodestar.tools.registry import build_general_tools, build_retriever_tools
from lodestar.tools.web_search import MockWebSearch

_PREVIEW_CHARS = 140
_PRIVACY_NOTICE = (
    "Free-tier OpenRouter providers may log prompts. Use only non-sensitive documents.\n"
    "Type /exit to quit or /trace to toggle traces."
)

app = typer.Typer(
    name="lodestar",
    help="Multi-agent research assistant with hybrid DuckDB RAG and typed tools.",
    no_args_is_help=True,
)
console = Console()

TraceOption = Annotated[bool, typer.Option("--trace", help="Show the tool-call trace.")]


def _error_panel(error: Exception, title: str = "Lodestar Error") -> None:
    console.print(Panel(Text(str(error)), title=escape(title), border_style="red"))


def _load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration: {exc}") from exc


def _document_titles(settings: Settings) -> list[str]:
    if not settings.db_path.exists():
        return []
    try:
        with open_connection(settings.db_path, read_only=True, load_fts=False) as con:
            return [title for _, _, title in list_document_titles(con)]
    except LodestarError:
        return []


@contextmanager
def open_coordinator(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    runner: AgentRunner | None = None,
) -> Iterator[Coordinator]:
    """Yield a Coordinator backed by a lazily opened warm read-only DuckDB connection."""
    embedder = embedder or FastEmbedder(settings.embedding_model, settings.embedding_dim)
    runner = runner or AgnoRunner(settings)
    titles = _document_titles(settings)
    rules = RuleRouter(doc_titles=titles)
    with HybridRetriever(settings, embedder) as retriever:
        yield Coordinator(
            settings=settings,
            rule_router=rules,
            classifier=LLMClassifier(runner, settings, rules, titles),
            retriever_agent=RetrieverAgent(
                runner, build_retriever_tools(retriever, embedder, settings)
            ),
            general_agent=GeneralAgent(runner, build_general_tools(MockWebSearch())),
        )


def _preview(text: str) -> str:
    flat = text[:_PREVIEW_CHARS].replace("\n", " ")
    return flat + ("..." if len(text) > _PREVIEW_CHARS else "")


def _chunks_table(resp: AssistantResponse) -> Table:
    table = Table(title=f"Retrieved Chunks ({len(resp.chunks)})", show_lines=True)
    table.add_column("Chunk ID", style="magenta", no_wrap=True)
    table.add_column("Source", style="blue")
    table.add_column("Locator")
    table.add_column("Cosine", justify="right")
    table.add_column("RRF", justify="right")
    table.add_column("Preview")
    for c in resp.chunks:
        table.add_row(
            Text(c.chunk_id),
            Text(c.source),
            Text(c.locator),
            f"{c.cosine_score:.3f}" if c.cosine_score is not None else "-",
            f"{c.rrf_score:.4f}" if c.rrf_score is not None else "-",
            Text(_preview(c.text)),
        )
    return table


def _trace_table(resp: AssistantResponse) -> Table:
    table = Table(title="Tool Calls Trace", show_lines=True)
    table.add_column("Tool", style="yellow")
    table.add_column("OK")
    table.add_column("Latency", justify="right")
    table.add_column("Arguments")
    for tc in resp.tool_calls:
        table.add_row(
            Text(tc.name),
            Text("yes" if tc.ok else f"no ({tc.error})"),
            f"{tc.latency_ms} ms",
            Text(str(tc.arguments)),
        )
    if not resp.tool_calls:
        table.add_row("-", "-", "-", "No tools called")
    return table


def render_response(resp: AssistantResponse, *, trace: bool = False) -> None:
    """Show the answer, who handled it and why, the evidence, and optionally the tool trace."""
    status = "grounded" if resp.grounded else "ungrounded"
    console.print(Panel(Text(resp.answer), title=f"Answer ({status})", border_style="green"))
    console.print(
        Panel(
            f"[bold]Agents:[/bold] {escape(', '.join(resp.agents))}  |  "
            f"[bold]Route:[/bold] {escape(resp.route.value)} "
            f"({escape(resp.route_source)}: {escape(resp.route_reason)})\n"
            f"[bold]Model:[/bold] {escape(resp.model)}  |  "
            f"[bold]Requests:[/bold] {resp.model_requests}  |  "
            f"[bold]Latency:[/bold] {resp.latency_ms} ms",
            title="Routing & Execution",
            border_style="cyan",
        )
    )
    if resp.chunks:
        console.print(_chunks_table(resp))
    else:
        console.print("[dim]Retrieved Chunks: none (retrieval skipped or no match).[/dim]")
    if trace:
        console.print(_trace_table(resp))


@app.command()
def ingest(
    directory: Annotated[Path, typer.Argument(help="Folder of PDF/MD/TXT documents.")] = Path(
        "data"
    ),
) -> None:
    """Load, chunk, embed, and index documents into DuckDB."""
    try:
        settings = _load_settings()
        embedder = FastEmbedder(settings.embedding_model, settings.embedding_dim)
        report = ingest_directory(directory, settings, embedder)
    except (LodestarError, FileNotFoundError) as exc:
        _error_panel(exc, "Ingest Error")
        raise typer.Exit(code=1) from exc

    table = Table(title="Ingestion Report")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right")
    for label, value in (
        ("Added", report.added),
        ("Updated", report.updated),
        ("Skipped (unchanged)", report.skipped),
        ("Removed", report.removed),
        ("Chunks embedded", report.chunks_embedded),
        ("Chunks reused", report.chunks_reused),
        ("Elapsed", f"{report.elapsed_s} s"),
    ):
        table.add_row(label, str(value))
    console.print(table)


@app.command()
def ask(
    query: Annotated[str, typer.Argument(help="Question to answer.")],
    trace: TraceOption = False,
) -> None:
    """Answer a single query."""
    console.print(
        "[dim]Privacy notice: free-tier OpenRouter models may log prompts; "
        "use non-sensitive documents only.[/dim]"
    )
    try:
        with open_coordinator(_load_settings()) as coordinator:
            render_response(coordinator.run(query), trace=trace)
    except LodestarError as exc:
        _error_panel(exc)
        raise typer.Exit(code=1) from exc


@app.command()
def chat(trace: TraceOption = False) -> None:
    """Start an interactive session."""
    console.print(Panel(_PRIVACY_NOTICE, title="Lodestar Chat", border_style="blue"))
    try:
        with open_coordinator(_load_settings()) as coordinator:
            while True:
                try:
                    line = console.input("[bold green]lodestar>[/bold green] ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                command = line.lower()
                if command in {"/exit", "/quit", "exit", "quit"}:
                    break
                if command == "/trace":
                    trace = not trace
                    console.print(f"[dim]Trace {'enabled' if trace else 'disabled'}.[/dim]")
                elif line:
                    try:
                        render_response(coordinator.run(line), trace=trace)
                    except LodestarError as exc:
                        _error_panel(exc, "Error")
    except LodestarError as exc:
        _error_panel(exc)
        raise typer.Exit(code=1) from exc


@app.command()
def doctor() -> None:
    """Check configuration, the DuckDB index, and the FTS extension."""
    try:
        settings = _load_settings()
    except LodestarError as exc:
        _error_panel(exc, "Config Error")
        raise typer.Exit(code=1) from exc

    table = Table(title="Lodestar Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status")

    has_key = bool(settings.openrouter_api_key.get_secret_value())
    table.add_row(
        "OPENROUTER_API_KEY",
        "[green]configured[/green]" if has_key else "[yellow]missing (stub tests only)[/yellow]",
    )
    table.add_row("Primary model", Text(settings.primary_model))
    table.add_row("Fallback model", Text(settings.fallback_model))

    state_dir = settings.log_path.parent
    used = read_daily_budget_used(state_dir)
    budget_style = "red" if settings.daily_budget and used >= settings.daily_budget else "green"
    table.add_row(
        "Daily LLM Budget", f"[{budget_style}]{used} / {settings.daily_budget}[/{budget_style}]"
    )
    cooldowns = read_active_cooldowns(state_dir)
    if cooldowns:
        summary = ", ".join(f"{m} ({s:.0f}s)" for m, s in cooldowns.items())
        table.add_row("Model Cooldowns", f"[yellow]{escape(summary)}[/yellow]")
    else:
        table.add_row("Model Cooldowns", "[green]none[/green]")

    if not settings.db_path.exists():
        table.add_row("DuckDB & FTS", "[yellow]not ingested yet (run lodestar ingest)[/yellow]")
    else:
        try:
            with open_connection(settings.db_path, read_only=True) as con:
                chunks, docs = count_chunks(con), len(list_document_titles(con))
                built_at = get_fts_built_at(con)
        except LodestarError as exc:
            table.add_row("DuckDB & FTS", f"[red]error: {escape(str(exc))}[/red]")
        else:
            table.add_row("DuckDB & FTS", f"[green]ok ({docs} docs, {chunks} chunks)[/green]")
            table.add_row(
                "FTS Index Timestamp",
                f"[green]{escape(built_at)}[/green]"
                if built_at
                else "[red]missing (re-run ingest)[/red]",
            )
    console.print(table)


@app.command(name="eval")
def run_eval_cmd(
    live: Annotated[bool, typer.Option("--live", help="Use live OpenRouter models.")] = False,
) -> None:
    """Run the end-to-end evaluation set (offline stub by default)."""
    try:
        _load_settings()
        console.print_json(data=run_e2e_evaluation(live=live))
    except (LodestarError, FileNotFoundError) as exc:
        _error_panel(exc, "Eval Error")
        raise typer.Exit(code=1) from exc
