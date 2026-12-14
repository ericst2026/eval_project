"""Documentation tools.

The documentation is the static HTML site in ``doc/`` (open ``doc/index.html``). Its Markdown
sources (``doc/src/``) were deleted on 2026-11-27 at the owner's request, after checking that
every page's headings and text are in the HTML. The site can therefore no longer be rebuilt
with MkDocs; ``build_site()`` says so instead of failing obscurely.

``python main.py dev docs`` still writes the command reference generated from the real argument
parser (``--help`` of every command), as Markdown in ``outputs/catalog/cli.md``, so the
reference stays available for the current code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evalkit import paths
from evalkit.errors import EvalkitError

CLI_REFERENCE = paths.CATALOG_DIR / "cli.md"
SITE_DIR = paths.DOC_DIR

SOURCES_REMOVED = (
    "the documentation's Markdown sources (doc/src/) were deleted on 2026-11-27 at the owner's request, "
    "so the HTML site in doc/ cannot be rebuilt. doc/ is the final documentation; edit its .html files "
    "directly, or recreate Markdown sources and an MkDocs setup to build it again.")


def write_cli_reference(parser: argparse.ArgumentParser, out: Path = CLI_REFERENCE) -> Path:
    """Write the ``--help`` text of every command and sub-command to Markdown."""
    sections = ["# Command reference", "",
                "Generated from the code by `python main.py dev docs`; do not edit by hand.", "",
                "Run any command as `python main.py <command>` (or `evalkit <command>`).", ""]
    for title, sub in _walk(parser, "python main.py"):
        sections += [f"## `{title}`", "", "```text", sub.format_help().rstrip(), "```", ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sections), encoding="utf-8")
    return out


def _walk(parser: argparse.ArgumentParser, prefix: str):
    yield prefix, parser
    for action in parser._actions:  # noqa: SLF001 - argparse has no public API for sub-parsers
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            for name, sub in action.choices.items():
                yield from _walk(sub, f"{prefix} {name}")


def build_site(strict: bool = True) -> Path:
    """Not possible any more (see SOURCES_REMOVED).

    Raises:
        EvalkitError: Always.
    """
    raise EvalkitError(SOURCES_REMOVED)
