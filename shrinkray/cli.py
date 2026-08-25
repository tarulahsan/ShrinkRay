"""ShrinkRay command-line interface (Typer).

The CLI never imports concrete pipelines directly — conversion commands
discover them from the pipeline registry (shrinkray.pipelines.get_pipelines).

Config: a ``shrinkray.toml`` in the current directory may set defaults::

    [defaults]
    target = "esp32s3"
    data = "cal.npy"
    out = "outputs"

CLI flags always win over the config file; the config file wins over
built-in defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.text import Text
from rich.table import Table

from shrinkray import __version__
from shrinkray.core.chips import FitVerdict, check_fit, get_chip, load_chips
from shrinkray.core.errors import ModelError, ShrinkRayError
from shrinkray.core.inspector import inspect_model
from shrinkray.core.report import write_reports
from shrinkray.pipelines import get_pipelines


def _reconfigure_stdio() -> None:
    """Force stdout/stderr to UTF-8 so emoji verdicts and arrows never crash
    legacy Windows consoles (CP1252). Worst case degrades to '?' via replace."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass  # e.g. pytest's captured streams don't allow it


_reconfigure_stdio()

app = typer.Typer(
    name="shrinkray",
    help="Compress small neural networks for microcontrollers and prove they fit.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


def _fail(exc: ShrinkRayError) -> None:
    """Print a ShrinkRayError nicely and exit with its code.

    Uses Text (not markup strings) so brackets in messages — e.g.
    "pip install shrinkray-cli[espdl]" — render literally on every console.
    """
    err_console.print(Text(f"Error: {exc.message}", style="bold red"))
    if exc.suggestion:
        err_console.print(Text(f"Fix: {exc.suggestion}", style="yellow"))
    # SystemExit (not typer.Exit): the exit code must reach the OS unchanged,
    # bypassing any click/typer exception translation layers.
    raise SystemExit(exc.exit_code)


def _load_config() -> dict[str, Any]:
    """Read [defaults] from shrinkray.toml in the current directory.

    Returns an empty dict when no config file exists. Raises a friendly
    ModelError for malformed TOML or wrong value types.
    """
    path = Path.cwd() / "shrinkray.toml"
    if not path.is_file():
        return {}
    try:
        import tomllib  # Python 3.11+
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]  # noqa: PLC0415
        except ImportError as exc:
            raise ModelError(
                "Reading shrinkray.toml needs tomllib (Python 3.11+) or the tomli package.",
                suggestion="pip install tomli",
            ) from exc
    try:
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ModelError(
            f"shrinkray.toml is not valid TOML: {exc}",
            suggestion='Expected e.g.:\n[defaults]\ntarget = "esp32s3"\ndata = "cal.npy"\nout = "outputs"',
        ) from exc
    defaults = parsed.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ModelError(
            "shrinkray.toml: [defaults] must be a table.",
            suggestion='Use:\n[defaults]\ntarget = "esp32s3"',
        )
    for key, value in defaults.items():
        if key not in ("target", "data", "out"):
            raise ModelError(
                f"shrinkray.toml: unknown [defaults] key '{key}'.",
                suggestion="Supported keys: target, data, out.",
            )
        if not isinstance(value, str):
            raise ModelError(
                f"shrinkray.toml: '{key}' must be a string, got {type(value).__name__}.",
                suggestion=f'Example: {key} = "esp32s3"',
            )
    return defaults


@app.command()
def inspect(model: Path = typer.Argument(..., help="Model file (.keras/.h5/.tflite/.onnx/.pkl).")) -> None:
    """Inspect a model: format, parameters, size, operator histogram, FLOPs."""
    try:
        info = inspect_model(model)
    except ShrinkRayError as exc:
        _fail(exc)

    table = Table(title=f"Model: {escape(Path(info.path).name)}")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Format", info.format)
    table.add_row("File size", f"{info.size_bytes / 1024:.1f} KiB")
    table.add_row(
        "Parameters",
        f"{info.parameter_count:,}" if info.parameter_count is not None else "unknown",
    )
    table.add_row(
        "Estimated FLOPs",
        f"{info.estimated_flops:,}" if info.estimated_flops is not None else "n/a",
    )
    console.print(table)

    if info.op_histogram:
        ops = Table(title="Operators / layers")
        ops.add_column("Op", style="cyan")
        ops.add_column("Count", justify="right")
        for name, count in sorted(info.op_histogram.items(), key=lambda kv: (-kv[1], kv[0])):
            ops.add_row(escape(name), str(count))
        console.print(ops)

    for note in info.notes:
        console.print(f"[dim]note: {escape(note)}[/dim]")


@app.command()
def chips(
    extra: Optional[Path] = typer.Option(
        None, "--chips", help="Extra chips JSON file to merge into the database."
    ),
) -> None:
    """List the chip database as a table."""
    try:
        db = load_chips(extra)
    except ShrinkRayError as exc:
        _fail(exc)

    table = Table(title=f"Chip database ({len(db)} chips)")
    table.add_column("Name", style="cyan")
    table.add_column("Flash (KiB)", justify="right")
    table.add_column("SRAM (KiB)", justify="right")
    table.add_column("Clock (MHz)", justify="right")
    table.add_column("Features")
    table.add_column("Runtime")
    for chip in db.values():
        table.add_row(
            escape(chip.name),
            f"{chip.flash_kb:,}",
            f"{chip.sram_kb:,}",
            str(chip.clock_mhz),
            escape(", ".join(chip.features) or "-"),
            escape(chip.runtime),
        )
    console.print(table)


def _kb(n: int) -> str:
    """Format bytes as KiB with one decimal."""
    return f"{n / 1024:.1f} KiB"


_VERDICT_EMOJI = {"FITS": "✅", "TIGHT": "⚠️", "TOO_BIG": "❌"}


def _verdict_line(verdict: FitVerdict) -> str:
    """One-line emoji verdict with usage percentages."""
    emoji = _VERDICT_EMOJI.get(verdict.verdict, "?")
    return (
        f"{emoji} {verdict.verdict} — flash {_kb(verdict.flash_bytes)} / "
        f"{_kb(verdict.flash_capacity_bytes)} ({verdict.flash_pct}%), est. RAM "
        f"{_kb(verdict.ram_bytes)} / {_kb(verdict.ram_capacity_bytes)} ({verdict.ram_pct}%)"
    )


@app.command()
def convert(
    model: Path = typer.Argument(..., help="Model file (.keras/.h5/.tflite, .pkl, or .onnx)."),
    target: Optional[str] = typer.Option(None, "--target", help="Chip name (see `shrinkray chips`)."),
    method: str = typer.Option("int8", "--method", help="int8 | int16 | float | inline (inline = scikit-learn only)."),
    data: Optional[Path] = typer.Option(None, "--data", help="Calibration samples .npy for quantization + accuracy check."),
    out: Optional[Path] = typer.Option(None, "--out", help="Output directory (default: outputs)."),
    all_chips: bool = typer.Option(False, "--all-chips", help="Check fit against the whole database, ranked by headroom."),
    extra_chips: Optional[Path] = typer.Option(None, "--chips", help="Extra chips JSON file to merge into the database."),
) -> None:
    """Convert a model for a target chip and report whether it fits."""
    try:
        config = _load_config()
        # Precedence: CLI flag > shrinkray.toml [defaults] > built-in default.
        if target is None:
            target = config.get("target")
        if data is None and config.get("data"):
            data = Path(config["data"])
        if out is None:
            out = Path(config.get("out", "outputs"))

        db = load_chips(extra_chips)
        pipeline = next((p for p in get_pipelines() if p.can_handle(model)), None)
        if pipeline is None:
            raise ShrinkRayError(
                f"No pipeline can handle '{model.suffix or model.name}'.",
                suggestion="Supported: .keras/.h5/.tflite (Pipeline A), .pkl scikit-learn (B), .onnx (C, needs espdl extra).",
            )
        console.print(f"[dim]pipeline: {escape(pipeline.name)} -> method {escape(method)}[/dim]")
        artifact = pipeline.convert(model, method=method, data=data, out_dir=out)
        ram = artifact.est_peak_ram_bytes or 0
        if artifact.est_peak_ram_bytes is None:
            console.print("[dim]note: peak RAM could not be estimated for this artifact; using 0.[/dim]")
    except ShrinkRayError as exc:
        _fail(exc)

    console.print(f"[green]wrote[/green] {escape(artifact.path)} ({_kb(artifact.size_bytes)})")
    for extra in artifact.extra_files:
        console.print(f"[green]wrote[/green] {escape(extra)}")
    if artifact.accuracy:
        console.print(
            f"[cyan]accuracy[/cyan] max-abs-error {artifact.accuracy['max_abs_error']:.6f}"
            + (
                f", top-1 agreement {artifact.accuracy['top1_agreement_pct']}%"
                if "top1_agreement_pct" in artifact.accuracy
                else ""
            )
        )

    if all_chips:
        verdicts = sorted(
            (check_fit(chip, artifact.size_bytes, ram) for chip in db.values()),
            key=lambda v: (v.verdict == "TOO_BIG", max(v.flash_pct, v.ram_pct)),
        )
        primary_chip = db[verdicts[0].chip]  # best-headroom chip drives next steps
        table = Table(title=f"Fit across {len(verdicts)} chips ({artifact.name})")
        table.add_column("Chip", style="cyan")
        table.add_column("Flash", justify="right")
        table.add_column("RAM", justify="right")
        table.add_column("Verdict")
        for v in verdicts:
            table.add_row(escape(v.chip), f"{v.flash_pct}%", f"{v.ram_pct}%", f"{_VERDICT_EMOJI[v.verdict]} {v.verdict}")
        console.print(table)
    else:
        if target is None:
            _fail(
                ShrinkRayError(
                    "No target chip given.",
                    suggestion="Pass --target <chip> (e.g. esp32s3), set it in shrinkray.toml, or use --all-chips.",
                )
            )
        try:
            primary_chip = get_chip(target, db)
        except ShrinkRayError as exc:
            _fail(exc)
        verdicts = [check_fit(primary_chip, artifact.size_bytes, ram)]
        console.print(f"[bold]{escape(primary_chip.name)}[/bold]: {_verdict_line(verdicts[0])}")

    try:
        md_path, html_path = write_reports(
            model_info=inspect_model(model),
            artifact=artifact,
            verdicts=verdicts,
            primary_chip=primary_chip,
            out_dir=out,
            version=__version__,
        )
    except ShrinkRayError as exc:
        _fail(exc)
    console.print(f"[green]wrote[/green] {escape(str(md_path))}")
    console.print(f"[green]wrote[/green] {escape(str(html_path))}")

    if not all_chips and verdicts[0].verdict == "TOO_BIG":
        raise typer.Exit(code=3)
    # --all-chips always exits 0


if __name__ == "__main__":
    app()
