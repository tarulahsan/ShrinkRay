"""Report generation: report.md + self-contained report.html after convert.

The HTML is rendered with jinja2, fully self-contained (inline CSS + inline
SVG bar chart, no external assets), so it can be opened from a firmware repo,
emailed, or archived with a build.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment
from markupsafe import Markup

from shrinkray.core.chips import Chip, FitVerdict
from shrinkray.core.inspector import ModelInfo
from shrinkray.pipelines.base import Artifact

_env = Environment(autoescape=True)

_NEXT_STEPS = {
    "litert-m": """\
1. Copy {cc} and {h} into your firmware project.
2. Link TensorFlow Lite Micro; in your app:

    #include "{h_name}"
    static tflite::MicroInterpreter interpreter(
        tflite::GetModel(g_model), resolver, tensor_arena, kTensorArenaSize);
    interpreter.AllocateTensors();

3. Flash as usual (idf.py flash / west flash / Arduino upload).""",
    "cmsis-nn": """\
1. Copy {cc} and {h} into your project; g_model holds the network.
2. Generate the CMSIS-NN wrapper (e.g. via tflite-micro's CMSIS-NN
   specialized kernels) or call the int8 kernels directly.
3. Build with your STM32 toolchain and flash with STM32CubeProgrammer.""",
    "esp-dl": """\
1. Copy {cc} and {h} into your ESP-IDF project (components/ or main/).
2. Load g_model with ESP-DL (or TFLite-Micro with the ESP-NN optimized
   kernels enabled in menuconfig).
3. idf.py build flash monitor.""",
    "emlearn": """\
1. Copy {h} into your firmware project.
2. In your C code:

    #include "{h_name}"
    int32_t cls = model_predict(features, N_FEATURES);

3. Compile with any C99 toolchain (works on AVR, e.g. ATmega328P).""",
}


def _next_steps(runtime: str, artifact: Artifact) -> str:
    """Copy-paste flashing/integration instructions for a chip runtime."""
    template = _NEXT_STEPS.get(runtime, _NEXT_STEPS["litert-m"])
    h_files = [Path(f).name for f in [artifact.path, *artifact.extra_files] if f.endswith(".h")]
    cc_files = [Path(f).name for f in [artifact.path, *artifact.extra_files] if f.endswith(".cc")]
    return template.format(
        h=h_files[0] if h_files else "model.h",
        h_name=h_files[0] if h_files else "model.h",
        cc=cc_files[0] if cc_files else "(no .cc — header-only)",
    )


def _fmt_kib(n: int) -> str:
    """Format bytes as KiB with one decimal."""
    return f"{n / 1024:.1f} KiB"


_MD_TEMPLATE = """\
# ShrinkRay report — {{ artifact.name }}

Generated {{ generated }} by ShrinkRay v{{ version }}.
Everything here is computed locally; no data left your machine.

## Input model

| Property | Value |
|---|---|
| File | `{{ model.path }}` |
| Format | {{ model.format }} |
| Size | {{ model.size_kib }} |
| Parameters | {{ model.parameters }} |
| Estimated FLOPs | {{ model.flops }} |

## Variant

| Variant | Method | Format | Size (flash) | Est. peak RAM | Accuracy |
|---|---|---|---|---|---|
| {{ artifact.name }} | {{ artifact.method }} | {{ artifact.format }} | {{ artifact.size_kib }} | {{ artifact.ram_kib }} | {{ artifact.accuracy }} |

## Fit verdicts

| Chip | Flash | RAM | Verdict |
|---|---|---|---|
{% for v in verdicts -%}
| {{ v.chip }} | {{ v.flash_pct }}% | {{ v.ram_pct }}% | {{ v.emoji }} {{ v.verdict }} |
{% endfor %}

## Next steps ({{ runtime }})

```text
{{ next_steps }}
```
"""

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ShrinkRay report — {{ artifact.name }}</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 52rem; margin: 2rem auto; padding: 0 1rem; color: #222; }
  h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin-top: 2rem; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid #ccc; padding: 0.35rem 0.6rem; text-align: left; font-size: 0.9rem; }
  th { background: #f4f4f4; }
  .FITS { color: #1a7f37; font-weight: 600; }
  .TIGHT { color: #9a6700; font-weight: 600; }
  .TOO_BIG { color: #cf222e; font-weight: 600; }
  pre { background: #f6f8fa; border: 1px solid #ddd; padding: 0.8rem; overflow-x: auto; font-size: 0.85rem; }
  .meta { color: #666; font-size: 0.85rem; }
</style>
</head>
<body>
<h1>ShrinkRay report — {{ artifact.name }}</h1>
<p class="meta">Generated {{ generated }} by ShrinkRay v{{ version }}. Computed locally; no telemetry.</p>

<h2>Input model</h2>
<table>
<tr><th>File</th><td>{{ model.path }}</td></tr>
<tr><th>Format</th><td>{{ model.format }}</td></tr>
<tr><th>Size</th><td>{{ model.size_kib }}</td></tr>
<tr><th>Parameters</th><td>{{ model.parameters }}</td></tr>
<tr><th>Estimated FLOPs</th><td>{{ model.flops }}</td></tr>
</table>

<h2>Variant sizes</h2>
{{ svg_chart }}

<table>
<tr><th>Variant</th><th>Method</th><th>Format</th><th>Size (flash)</th><th>Est. peak RAM</th><th>Accuracy</th></tr>
<tr><td>{{ artifact.name }}</td><td>{{ artifact.method }}</td><td>{{ artifact.format }}</td>
    <td>{{ artifact.size_kib }}</td><td>{{ artifact.ram_kib }}</td><td>{{ artifact.accuracy }}</td></tr>
</table>

<h2>Fit verdicts</h2>
<table>
<tr><th>Chip</th><th>Flash</th><th>RAM</th><th>Verdict</th></tr>
{% for v in verdicts -%}
<tr><td>{{ v.chip }}</td><td>{{ v.flash_pct }}%</td><td>{{ v.ram_pct }}%</td>
    <td class="{{ v.verdict }}">{{ v.emoji }} {{ v.verdict }}</td></tr>
{% endfor %}
</table>

<h2>Next steps ({{ runtime }})</h2>
<pre>{{ next_steps }}</pre>
</body>
</html>
"""


def _svg_bar_chart(original_bytes: int, variant_name: str, variant_bytes: int) -> str:
    """Inline SVG bar chart comparing original vs. converted model size."""
    bars = [("original", original_bytes), (variant_name, variant_bytes)]
    max_val = max(v for _, v in bars) or 1
    bar_h, gap, label_w, chart_w = 26, 12, 110, 360
    height = len(bars) * (bar_h + gap) + 10
    rows = []
    for i, (label, value) in enumerate(bars):
        y = 8 + i * (bar_h + gap)
        width = max(2, int(chart_w * value / max_val))
        rows.append(
            f'<text x="0" y="{y + 17}" font-size="12" fill="#444">{label}</text>'
            f'<rect x="{label_w}" y="{y}" width="{width}" height="{bar_h}" fill="#4c8dff"/>'
            f'<text x="{label_w + width + 6}" y="{y + 17}" font-size="12" fill="#222">'
            f"{_fmt_kib(value)}</text>"
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{label_w + chart_w + 90}" '
        f'height="{height}" role="img" aria-label="variant size chart">'
        + "".join(rows)
        + "</svg>"
    )


def write_reports(
    *,
    model_info: ModelInfo,
    artifact: Artifact,
    verdicts: list[FitVerdict],
    primary_chip: Chip,
    out_dir: Path,
    version: str,
) -> tuple[Path, Path]:
    """Write report.md and report.html into ``out_dir``.

    Args:
        model_info: Inspection summary of the input model.
        artifact: The converted variant.
        verdicts: Fit verdicts to tabulate (one chip or the whole database).
        primary_chip: Chip whose runtime drives the next-steps section.
        out_dir: Output directory (must exist).
        version: ShrinkRay version string for the report header.

    Returns:
        Paths of (report.md, report.html).
    """
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if artifact.accuracy:
        accuracy = f"max-abs-err {artifact.accuracy['max_abs_error']:.6f}"
        if "top1_agreement_pct" in artifact.accuracy:
            accuracy += f", top-1 {artifact.accuracy['top1_agreement_pct']}%"
    else:
        accuracy = "n/a (no calibration data)"

    context = {
        "generated": generated,
        "version": version,
        "model": {
            "path": model_info.path,
            "format": model_info.format,
            "size_kib": _fmt_kib(model_info.size_bytes),
            "parameters": f"{model_info.parameter_count:,}" if model_info.parameter_count is not None else "unknown",
            "flops": f"{model_info.estimated_flops:,}" if model_info.estimated_flops is not None else "n/a",
        },
        "artifact": {
            "name": artifact.name,
            "method": artifact.method,
            "format": artifact.format,
            "size_kib": _fmt_kib(artifact.size_bytes),
            "ram_kib": _fmt_kib(artifact.est_peak_ram_bytes) if artifact.est_peak_ram_bytes is not None else "n/a",
            "accuracy": accuracy,
        },
        "verdicts": [
            {
                "chip": v.chip,
                "flash_pct": v.flash_pct,
                "ram_pct": v.ram_pct,
                "verdict": v.verdict,
                "emoji": {"FITS": "✅", "TIGHT": "⚠️", "TOO_BIG": "❌"}[v.verdict],
            }
            for v in verdicts
        ],
        "runtime": primary_chip.runtime,
        "next_steps": _next_steps(primary_chip.runtime, artifact),
    }

    html_context = dict(context)
    # Markup marks our self-generated inline SVG as safe (no autoescaping).
    html_context["svg_chart"] = Markup(
        _svg_bar_chart(model_info.size_bytes, artifact.name, artifact.size_bytes)
    )

    md_path = Path(out_dir) / "report.md"
    html_path = Path(out_dir) / "report.html"
    md_path.write_text(_env.from_string(_MD_TEMPLATE).render(**context), encoding="utf-8", newline="\n")
    html_path.write_text(
        _env.from_string(_HTML_TEMPLATE).render(**html_context), encoding="utf-8", newline="\n"
    )
    return md_path, html_path
