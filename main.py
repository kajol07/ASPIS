"""
ASPIS — Autonomous Pipeline Intelligence System
CLI entry point. Runs the full AI agent pipeline against Cosmos job telemetry.
"""

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from loguru import logger
import os
from dotenv import load_dotenv

load_dotenv()

app = typer.Typer(help="ASPIS — Autonomous Pipeline Intelligence System")
console = Console()


@app.command()
def demo(
    job_name: str = typer.Option("AdSelectionPipeline", help="Cosmos job name to simulate"),
    date: str = typer.Option("2026-02-25", help="Partition date (YYYY-MM-DD)"),
    show_fixes: bool = typer.Option(True, help="Show auto-generated SCOPE fixes"),
):
    """
    Run ASPIS in DEMO mode — simulates a skewed Cosmos job and triggers all AI agents.
    """
    _print_banner()

    from aspis.telemetry.simulator import CosmosJobSimulator
    from aspis.agents.orchestrator import ASPISOrchestrator

    console.print(f"\n[cyan]🔭 Simulating Cosmos job:[/cyan] [bold]{job_name}[/bold] @ {date}\n")
    simulator = CosmosJobSimulator()
    telemetry = simulator.generate_skewed_job(job_name=job_name, date=date)

    console.print(f"[green]✅ Telemetry generated:[/green] {len(telemetry['metrics'])} metric points, "
                  f"{len(telemetry['schema'])} schema fields\n")

    orchestrator = ASPISOrchestrator()
    report = orchestrator.analyze(telemetry)

    _print_report(report, show_fixes=show_fixes)


@app.command()
def analyze(
    telemetry_path: str = typer.Argument(..., help="Path to Parquet telemetry file"),
    show_fixes: bool = typer.Option(True, help="Show auto-generated SCOPE fixes"),
):
    """
    Run ASPIS against a real Parquet telemetry file.
    """
    _print_banner()
    import pandas as pd
    from aspis.agents.orchestrator import ASPISOrchestrator

    console.print(f"\n[cyan]📂 Loading telemetry from:[/cyan] {telemetry_path}\n")
    df = pd.read_parquet(telemetry_path)

    telemetry = {"metrics": df.to_dict(orient="records"), "schema": {}, "logical_plan": ""}
    orchestrator = ASPISOrchestrator()
    report = orchestrator.analyze(telemetry)

    _print_report(report, show_fixes=show_fixes)


@app.command()
def api():
    """Launch the ASPIS FastAPI server."""
    import uvicorn
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    console.print(f"\n[green]🚀 Starting ASPIS API on http://{host}:{port}[/green]\n")
    uvicorn.run("aspis.api.server:app", host=host, port=port, reload=True)


def _print_banner():
    console.print(Panel.fit(
        "[bold cyan]🛡️  ASPIS[/bold cyan]\n"
        "[dim]Autonomous Pipeline Intelligence System[/dim]\n"
        "[yellow]Self-healing · Self-optimizing · Drift-aware Cosmos Pipelines[/yellow]",
        border_style="cyan"
    ))


def _print_report(report: dict, show_fixes: bool = True):
    # Summary table
    table = Table(title="🧠 ASPIS Analysis Report", show_header=True, header_style="bold magenta")
    table.add_column("Module", style="cyan", width=22)
    table.add_column("Status", width=12)
    table.add_column("Finding", width=55)
    table.add_column("Impact", width=14)

    status_icons = {
        "critical": "[red]🔴 CRITICAL[/red]",
        "warning": "[yellow]🟡 WARNING[/yellow]",
        "ok": "[green]🟢 OK[/green]",
        "info": "[blue]🔵 INFO[/blue]",
    }

    for finding in report.get("findings", []):
        table.add_row(
            finding["module"],
            status_icons.get(finding["severity"], finding["severity"]),
            finding["message"],
            finding.get("impact", "—"),
        )

    console.print(table)

    # Cost summary
    cost = report.get("cost_analysis", {})
    if cost:
        console.print(
            f"\n[bold]💰 Cost Analysis:[/bold] "
            f"Predicted runtime [red]{cost.get('predicted_runtime_mins', '?')} mins[/red] → "
            f"After fix: [green]{cost.get('optimized_runtime_mins', '?')} mins[/green]  |  "
            f"Tokens saved: [bold green]{cost.get('tokens_saved', '?')}[/bold green]"
        )

    # Auto-fixes
    if show_fixes:
        fixes = report.get("auto_fixes", [])
        if fixes:
            console.print("\n[bold yellow]⚡ Auto-Generated Fixes:[/bold yellow]")
            for i, fix in enumerate(fixes, 1):
                console.print(f"\n[bold]{i}. {fix['title']}[/bold]")
                console.print(Panel(fix["patch"], title="SCOPE Patch", border_style="yellow"))

    console.print("\n[bold green]✅ ASPIS analysis complete.[/bold green]\n")


if __name__ == "__main__":
    app()
