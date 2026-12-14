"""Every ``doc/...html#anchor`` reference in code and configs must exist.

Source comments link to the matching page of the HTML documentation in doc/ (R8: "comments
link to the matching page in the user guide"). This test keeps those links from rotting. The
Markdown sources were removed on 2026-11-27, so pages and anchors are checked in the HTML.
"""

import re
from pathlib import Path

from evalkit import paths

LINK_RE = re.compile(r"doc/([A-Za-z0-9_/.-]+\.html)(?:#([A-Za-z0-9_-]+))?")
ID_RE = re.compile(r"""\sid=["']([^"']+)["']""")


def _references() -> set[tuple[str, str, str]]:
    """``(page, anchor or "", source file)`` for every docs link in code and configs."""
    refs = set()
    for folder in ("src", "configs", "tasks", "scripts"):
        for file in (paths.PROJECT_ROOT / folder).rglob("*"):
            if file.suffix in (".py", ".yaml", ".md") and "__pycache__" not in file.parts:
                for page, anchor in LINK_RE.findall(file.read_text(encoding="utf-8", errors="replace")):
                    refs.add((page, anchor, str(file.relative_to(paths.PROJECT_ROOT))))
    return refs


def test_every_docs_link_in_code_exists():
    problems = []
    refs = _references()
    assert refs, "no doc/...html references found: the pattern no longer matches the comments"
    for page, anchor, source in sorted(refs):
        path = paths.DOC_DIR / page
        if not path.is_file():
            problems.append(f"{source}: missing page doc/{page}")
            continue
        if anchor and anchor not in set(ID_RE.findall(path.read_text(encoding="utf-8"))):
            problems.append(f"{source}: doc/{page} has no element with id #{anchor}")
    assert not problems, "\n".join(problems)


def test_docs_folder_exists():
    assert Path(paths.DOC_DIR / "index.html").is_file()


def test_built_site_loads_nothing_from_the_internet():
    """R1: the HTML docs must work offline (no external scripts, styles or fonts)."""
    site = paths.DOC_DIR
    external = re.compile(r"<(?:script|link)[^>]+(?:src|href)=\"https?://", re.IGNORECASE)
    offenders = [str(p.relative_to(site)) for p in site.rglob("*.html")
                 if external.search(p.read_text(encoding="utf-8"))]
    assert not offenders, f"pages loading external resources: {offenders[:5]}"
