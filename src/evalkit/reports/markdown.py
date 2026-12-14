"""Tiny helpers to write reports as Markdown and convert them to HTML.

Reports are Markdown first (readable in any editor, diffable, includable in
the docs site) and also saved as a self-contained HTML page.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evalkit.reports.job_data import is_proportion, metric_range

HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;
line-height:1.5;color:#1f2328;background:#fff}}
table{{border-collapse:collapse;margin:1rem 0;font-size:.9rem;display:block;overflow-x:auto}}
th,td{{border:1px solid #d0d7de;padding:.3rem .6rem;text-align:left;vertical-align:top}}
th{{background:#f6f8fa}} code{{background:#f6f8fa;padding:.1rem .3rem;border-radius:4px}}
pre{{background:#f6f8fa;padding:.8rem;overflow-x:auto;white-space:pre-wrap}}
blockquote{{border-left:4px solid #d4a72c;background:#fff8c5;margin:1rem 0;padding:.5rem 1rem}}
img{{max-width:100%}}
@media (prefers-color-scheme:dark){{body{{color:#e6edf3;background:#0d1117}}th,code,pre{{background:#161b22}}
th,td{{border-color:#30363d}}blockquote{{background:#3b2e00;border-color:#d4a72c}}}}
</style></head><body>
{body}
</body></html>
"""


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """A Markdown table (pipes in cells are escaped)."""
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def fmt_value(value: float | None, metric: str) -> str:
    """Proportions as percentages (``71.3%``), other metrics with 3 decimals."""
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%" if is_proportion(metric) else f"{value:.3f}"


def fmt_ci(low: float | None, high: float | None, metric: str) -> str:
    """``[69.1%, 73.5%]`` or ``n/a`` when the interval is unknown.

    The stored interval is value ± 1.96 × SE (spec), which can leave the
    metric's possible range (0-100%, or 1-10 for MT-Bench) for scores near the
    edges or tiny samples. We clamp the DISPLAY and mark it with a dagger.
    """
    if low is None or high is None:
        return "n/a"
    mark = ""
    bounds = metric_range(metric)
    if bounds and (low < bounds[0] or high > bounds[1]):
        low, high, mark = max(bounds[0], low), min(bounds[1], high), " †"
    return f"[{fmt_value(low, metric)}, {fmt_value(high, metric)}]{mark}"


CLAMP_NOTE = ("† The normal interval (score ± 1.96 × SE) left the metric's possible range (0-100%, or 1-10 for "
              "MT-Bench) and was cut at the edge: the estimate is very uncertain (few documents or a score near "
              "the edge). For right/wrong metrics the error-analysis report shows the Wilson interval.")


def fmt_diff(diff: float | None, metric: str) -> str:
    """Signed difference in percentage points for proportions."""
    if diff is None:
        return "n/a"
    return f"{diff * 100:+.1f} pp" if is_proportion(metric) else f"{diff:+.3f}"


def warning(text: str) -> str:
    """A highlighted warning block."""
    return f"> **Warning:** {text}"


def shorten(text: Any, limit: int = 300) -> str:
    """Trim long text for example tables."""
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[:limit] + " …"


def save_report(markdown_text: str, out_dir: Path, name: str, title: str) -> Path:
    """Write ``<name>.md`` and ``<name>.html``; return the Markdown path."""
    import markdown

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{name}.md"
    md_path.write_text(markdown_text, encoding="utf-8")
    body = markdown.markdown(markdown_text, extensions=["tables", "fenced_code"])
    (out_dir / f"{name}.html").write_text(HTML_TEMPLATE.format(title=title, body=body), encoding="utf-8")
    return md_path
