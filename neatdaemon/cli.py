"""Command-line interface for NeatDaemon."""

from __future__ import annotations

import os
import queue
import threading
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .core import apply_plan, classify_file, is_ignorable, undo_last, wait_until_ready

app = typer.Typer(add_completion=False, help="NeatDaemon: local-first AI file organizer.")
console = Console()
_QUEUE_LIMIT = 100
_STOP = object()


def _validate_paths(source: Path, dest: Path) -> tuple[Path, Path]:
    source = source.expanduser().resolve()
    dest = dest.expanduser().resolve()
    if source == dest:
        raise typer.BadParameter("Source and destination must be different folders.")
    if not source.is_dir():
        raise typer.BadParameter(f"Source folder does not exist or is not a directory: {source}")
    return source, dest


def _process_file(
    path: Path,
    dest: Path,
    model: str,
    base_url: str,
    api_key: str,
    dry_run: bool,
    allow_remote: bool,
) -> None:
    if is_ignorable(path) or not wait_until_ready(path):
        return

    try:
        plan = classify_file(
            path,
            dest,
            model=model,
            base_url=base_url,
            api_key=api_key,
            allow_remote=allow_remote,
        )
        final_dest = apply_plan(plan, dry_run=dry_run)
        tag = "[yellow][DRY RUN][/yellow] " if dry_run else "[green]Moved[/green] "
        relative = final_dest.relative_to(dest.resolve())
        console.print(f"{tag}[bold]{path.name}[/bold] -> [cyan]{relative}[/cyan] [dim]({plan.reason})[/dim]")
    except Exception as exc:
        console.print(f"[red]Could not organize {path.name}:[/red] {exc}")


class _DownloadHandler(FileSystemEventHandler):
    """Keep model inference off Watchdog's event-dispatch thread."""

    def __init__(self, work_queue: queue.Queue[object]) -> None:
        self.work_queue = work_queue

    def _enqueue(self, path: str) -> None:
        candidate = Path(path)
        if is_ignorable(candidate):
            return
        # Backpressure the event producer rather than silently losing a file event.
        self.work_queue.put(candidate)

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._enqueue(event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory and getattr(event, "dest_path", None):
            self._enqueue(event.dest_path)


def _worker(
    work_queue: queue.Queue[object],
    dest: Path,
    model: str,
    base_url: str,
    api_key: str,
    dry_run: bool,
    allow_remote: bool,
) -> None:
    while True:
        item = work_queue.get()
        try:
            if item is _STOP:
                return
            _process_file(Path(item), dest, model, base_url, api_key, dry_run, allow_remote)
        finally:
            work_queue.task_done()


@app.command()
def watch(
    source: Path = typer.Argument(Path.home() / "Downloads", help="Folder to watch"),
    dest: Path = typer.Option(Path.home() / "Documents", "--dest", "-d", help="Root folder for organized files"),
    model: str = typer.Option(os.getenv("NEATDAEMON_MODEL", "gemma3:4b"), "--model", "-m"),
    base_url: str = typer.Option(os.getenv("NEATDAEMON_BASE_URL", "http://localhost:11434/v1"), "--base-url"),
    api_key: str = typer.Option(os.getenv("NEATDAEMON_API_KEY", "ollama"), "--api-key", help="Prefer NEATDAEMON_API_KEY to avoid shell history."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview planned moves without changing files."),
    allow_remote: bool = typer.Option(False, "--allow-remote", help="Permit sending selected file data to a non-local model endpoint."),
) -> None:
    """Watch a folder and organize completed incoming files."""
    source = source.expanduser().resolve()
    dest = dest.expanduser().resolve()
    if source == dest:
        raise typer.BadParameter("Source and destination must be different folders.")
    source.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)

    work_queue: queue.Queue[object] = queue.Queue(maxsize=_QUEUE_LIMIT)
    worker = threading.Thread(
        target=_worker,
        args=(work_queue, dest, model, base_url, api_key, dry_run, allow_remote),
        name="neatdaemon-worker",
        daemon=True,
    )
    handler = _DownloadHandler(work_queue)
    observer = Observer()
    observer.schedule(handler, str(source), recursive=False)
    worker.start()
    observer.start()

    console.print(Panel.fit(
        f"[bold cyan]NeatDaemon[/bold cyan]\n"
        f"Watching: {source}\nTarget: {dest}\nModel: {model}\n"
        f"Endpoint: {base_url}\nDry run: {dry_run}",
        border_style="cyan",
    ))
    if not allow_remote:
        console.print("[dim]Only localhost model endpoints are allowed by default. Use --allow-remote only if you trust the endpoint.[/dim]")
    console.print("[dim]Waiting for completed files. Press Ctrl+C to stop.[/dim]")

    try:
        while True:
            threading.Event().wait(1)
    except KeyboardInterrupt:
        console.print("\nStopping watcher and finishing queued files...")
    finally:
        observer.stop()
        observer.join()
        work_queue.join()
        work_queue.put(_STOP)
        worker.join(timeout=65)
        console.print("NeatDaemon stopped.")


@app.command()
def clean(
    source: Path = typer.Argument(Path.home() / "Downloads", help="Folder to organize once"),
    dest: Path = typer.Option(Path.home() / "Documents", "--dest", "-d", help="Root folder for organized files"),
    model: str = typer.Option(os.getenv("NEATDAEMON_MODEL", "gemma3:4b"), "--model", "-m"),
    base_url: str = typer.Option(os.getenv("NEATDAEMON_BASE_URL", "http://localhost:11434/v1"), "--base-url"),
    api_key: str = typer.Option(os.getenv("NEATDAEMON_API_KEY", "ollama"), "--api-key", help="Prefer NEATDAEMON_API_KEY to avoid shell history."),
    dry_run: bool = typer.Option(True, "--dry-run/--apply", help="Preview by default; pass --apply to move files."),
    allow_remote: bool = typer.Option(False, "--allow-remote", help="Permit sending selected file data to a non-local model endpoint."),
) -> None:
    """Organize files once; preview is the default, and --apply performs moves."""
    source, dest = _validate_paths(source, dest)
    dest.mkdir(parents=True, exist_ok=True)
    files = [path for path in sorted(source.iterdir(), key=lambda item: item.name.casefold()) if is_ignorable(path) is False]
    if not files:
        console.print("Nothing to organize.")
        return

    mode = "[yellow]DRY RUN (pass --apply to move files)[/yellow]" if dry_run else "[green]APPLY MODE[/green]"
    console.print(f"Found [bold]{len(files)}[/bold] files in {source} — {mode}\n")
    for path in files:
        _process_file(path, dest, model, base_url, api_key, dry_run, allow_remote)


@app.command()
def undo(
    count: int = typer.Option(1, "--count", "-n", min=1, help="Number of recent moves to revert."),
) -> None:
    """Revert recent file moves recorded by NeatDaemon."""
    try:
        reverted = undo_last(count)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if not reverted:
        console.print("No recorded moves could be undone.")
        return

    table = Table(title="Restored Files")
    table.add_column("Moved from", style="dim")
    table.add_column("Restored to", style="green")
    for moved, restored in reverted:
        table.add_row(str(moved), str(restored))
    console.print(table)


if __name__ == "__main__":
    app()
