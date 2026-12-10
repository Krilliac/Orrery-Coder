"""Frontend checks for the Orrery Command Center (orrery-zero/ops/dashboard/static).

Two kinds of check:

* the JavaScript unit tests in ``orrery/tests/js/dashboard_frontend.test.mjs`` are run with
  ``node --test``. A machine without Node.js FAILS this test rather than skipping it: a skipped
  frontend suite would read as a pass while checking nothing.
* static cross-checks between ``app.js`` and ``index.html`` that need no JavaScript engine.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = REPO_ROOT / "orrery-zero" / "ops" / "dashboard" / "static"
APP_JS = STATIC_DIR / "app.js"
INDEX_HTML = STATIC_DIR / "index.html"
STYLES_CSS = STATIC_DIR / "styles.css"
NODE_TEST = Path(__file__).resolve().parent / "js" / "dashboard_frontend.test.mjs"

# Calls in app.js whose first string argument is an element id.
_ID_CALL = re.compile(
    r"""(?:\$|getElementById|setText|setTrend|setKpi|drawSpark|makeChart)\(\s*["']([A-Za-z][\w-]*)["']"""
)
# "#id" at the start of a querySelector / querySelectorAll selector.
_ID_SELECTOR = re.compile(r"""querySelector(?:All)?\(\s*["'`]#([A-Za-z][\w-]*)""")
# Arrays of ids that are passed to $(id) in a loop.
_ID_ARRAY = re.compile(r"""\[((?:\s*"[A-Za-z][\w-]*"\s*,?)+)\]\.forEach\(\(id\)""")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _summary_count(output: str, label: str) -> int:
    """Reads one counter ("tests", "pass", "fail", ...) from the node test runner's summary."""
    found = re.findall(rf"^[^\w\n]*{label}\s+(\d+)\s*$", output, flags=re.MULTILINE)
    assert found, f"node --test printed no '{label}' summary line:\n{output[-4000:]}"
    return int(found[-1])


def test_dashboard_frontend_node_suite() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.fail(
            "Node.js is required for the dashboard frontend tests (node was not found on PATH). "
            "Install Node 20+ rather than skipping: these are the only tests of app.js."
        )
    assert NODE_TEST.is_file(), f"missing {NODE_TEST}"
    proc = subprocess.run(
        [node, "--test", "--test-reporter=tap", str(NODE_TEST)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert proc.returncode == 0, f"node --test failed (exit {proc.returncode}):\n{output[-8000:]}"
    # An exit code of 0 with nothing run would be a check that stopped checking.
    total, passed, failed = (_summary_count(output, k) for k in ("tests", "pass", "fail"))
    skipped, cancelled = _summary_count(output, "skipped"), _summary_count(output, "cancelled")
    assert total >= 19, f"expected at least 19 JavaScript tests, the runner reported {total}"
    assert failed == 0 and cancelled == 0 and skipped == 0, output[-8000:]
    assert passed == total, f"{passed} of {total} JavaScript tests passed"


def test_every_element_id_app_js_uses_exists_in_index_html() -> None:
    app = _read(APP_JS)
    html = _read(INDEX_HTML)

    html_ids = re.findall(r"""\bid="([^"]+)\"""", html)
    duplicates = sorted({i for i in html_ids if html_ids.count(i) > 1})
    assert not duplicates, f"duplicate ids in index.html: {duplicates}"

    used = set(_ID_CALL.findall(app)) | set(_ID_SELECTOR.findall(app))
    for group in _ID_ARRAY.findall(app):
        used.update(re.findall(r'"([^"]+)"', group))
    # switchTab builds "tab-" + name from the data-tab attributes.
    tabs = re.findall(r'data-tab="([^"]+)"', html)
    assert tabs, "no data-tab buttons found in index.html"
    used.update("tab-" + name for name in tabs)

    # Guard against the patterns silently matching nothing after a refactor.
    assert len(used) >= 90, f"only {len(used)} ids were extracted from app.js; the patterns need updating"
    for expected in ("lossChart", "hfJobLink", "pgWarn", "pgRunBtn", "cathedralLink2", "lossRangeSeg", "tab-logs"):
        assert expected in used, f"id extraction missed {expected!r}"

    missing = sorted(used - set(html_ids))
    assert not missing, f"app.js uses ids that index.html does not define: {missing}"


def test_no_hard_coded_model_size_or_budget_defaults() -> None:
    """The header size comes from the spec and missing telemetry shows a dash (review #11, #34)."""
    html = _read(INDEX_HTML)
    code_lines = [ln for ln in _read(APP_JS).splitlines() if not ln.lstrip().startswith("//")]
    code = "\n".join(code_lines)
    assert len(code_lines) > 1500, "app.js looks truncated"
    for literal in ("969M", "49.8", "2.75", "15e9", "15.00B"):
        # Not preceded by a digit or dot, so the 12.75B pre-decay milestone is not a match for 2.75.
        pattern = re.compile(r"(?<![\d.])" + re.escape(literal))
        assert not pattern.search(html), f"index.html hard-codes {literal!r}"
        assert not pattern.search(code), f"app.js hard-codes {literal!r} outside a comment"


def test_dim_text_colour_meets_wcag_aa_on_dark_surfaces() -> None:
    """--dim is used for small labels; it must reach 4.5:1 on the surfaces it sits on (review #19)."""
    css = _read(STYLES_CSS)

    def var(name: str) -> str:
        m = re.search(rf"--{re.escape(name)}:\s*(#[0-9a-fA-F]{{6}})\s*;", css)
        assert m, f"--{name} is not a 6-digit hex colour in styles.css"
        return m.group(1)

    def luminance(hex_colour: str) -> float:
        chans = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in chans]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def contrast(a: str, b: str) -> float:
        hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    dim = var("dim")
    for surface in ("bg", "surface", "surface-2", "inset"):
        ratio = contrast(dim, var(surface))
        assert ratio >= 4.5, f"--dim {dim} on --{surface} {var(surface)} is {ratio:.2f}:1 (< 4.5:1)"
    # The canvas captions fall back to this literal when the CSS variable cannot be read.
    assert f'cssVar("--dim", ""), "{dim}"' in _read(APP_JS), "app.js fallback for --dim differs from styles.css"
