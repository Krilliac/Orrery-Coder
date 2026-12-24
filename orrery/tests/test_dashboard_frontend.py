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
_ID_ARRAY = re.compile(r"""\[(\s*"[A-Za-z][\w-]*"(?:\s*,\s*"[A-Za-z][\w-]*")*\s*,?\s*)\]\.forEach\(\(id\)""")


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
    assert total >= 26, f"expected at least 26 JavaScript tests, the runner reported {total}"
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


# Properties a browser can animate without repainting: the compositor moves or fades an existing layer.
_COMPOSITOR_ONLY = {"transform", "opacity"}


def _keyframes(css: str) -> dict[str, set[str]]:
    """name -> the properties its keyframes set."""
    out: dict[str, set[str]] = {}
    for m in re.finditer(r"@keyframes\s+([\w-]+)\s*\{((?:[^{}]*\{[^{}]*\})*)\s*\}", css):
        out[m.group(1)] = set(re.findall(r"([a-z-]+)\s*:", re.sub(r"[^{}]*\{", "{", m.group(2))))
    return out


def test_no_endless_animation_repaints_the_dashboard() -> None:
    """The page shares its GPU with the training job: nothing may make the browser draw a frame at every vsync.

    An ``infinite`` animation of anything but transform / opacity repaints every frame (stroke-dashoffset cannot run
    on the compositor). The decorative ones are finite or driven by the poll; see the comments in styles.css.
    """
    css = re.sub(r"/\*.*?\*/", "", _read(STYLES_CSS), flags=re.S)
    frames = _keyframes(css)
    assert "md-flow" in frames and frames["md-flow"] == {"stroke-dashoffset"}, frames
    decls = re.findall(r"animation(?:-name|-iteration-count)?\s*:\s*([^;}]+)", css)
    assert len(decls) >= 3, f"the animation declarations were not found: {decls}"
    endless = [d.strip() for d in decls if "infinite" in d]
    for decl in endless:
        names = [n for n in frames if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", decl)]
        assert names, f"cannot tell what '{decl}' animates"
        for n in names:
            assert frames[n] <= _COMPOSITOR_ONLY, f"endless animation '{decl}' repaints: {n} sets {sorted(frames[n])}"
    # the two decorations that used to run for ever
    assert not endless, f"the dashboard has no endless animation at all: {endless}"
    assert "orbit-spin" not in css
    flow = re.findall(r"([^{}]*)\{[^{}]*animation\s*:\s*md-flow([^;}]*)", css)
    assert flow, "md-flow is not used"
    for selector, rest in flow:
        assert re.search(r":hover|:focus", selector), f"md-flow must run only on interaction, not on '{selector.strip()}'"
        assert re.search(r"\s\d+\s*$", rest) and "infinite" not in rest, f"md-flow needs a finite iteration count: '{rest}'"
    assert not re.search(r"(?:^|\})\s*\.md-flow\s*\{[^}]*animation", css), "the resting .md-flow rule must not animate"


def test_live_mark_steps_with_the_poll_and_respects_reduced_motion() -> None:
    css = re.sub(r"/\*.*?\*/", "", _read(STYLES_CSS), flags=re.S)
    app = _read(APP_JS)
    html = _read(INDEX_HTML)
    assert 'id="orbitA"' in html and 'id="orbitB"' in html
    # the step is a transform transition (compositor-only) and nothing else on the rings animates
    orbit_rules = re.findall(r"\.orbit(?:-a|-b)?\s*\{([^}]*)\}", css)
    assert any(re.search(r"transition\s*:\s*transform\b", r) for r in orbit_rules), orbit_rules
    assert not any("animation" in r for r in orbit_rules), orbit_rules
    # driven by an answered poll, and not while the tab is hidden
    tick = app[app.index("function tickLiveMark()"):]
    tick = tick[:tick.index("\n}\n") + 3]
    assert "if (document.hidden) return;" in tick and "style.transform" in tick, tick
    poll = app[app.index("async function pollOnce()"):]
    poll = poll[:poll.index("\n}\n")]
    ok_branch = poll[:poll.index("} catch (e) {")]
    assert "tickLiveMark();" in ok_branch and "tickLiveMark" not in poll[len(ok_branch):], "the mark steps only for an answered poll"
    # reduced motion: no animation, no transition, and the rings do not step
    m = re.search(r"@media \(prefers-reduced-motion: reduce\)\s*\{(.*)\}\s*$", css, re.S)
    assert m, "the reduced-motion block is missing"
    reduced = m.group(1)
    assert "animation: none !important" in reduced and "transition: none !important" in reduced
    assert re.search(r"\.orbit\s*\{\s*transform:\s*none\s*!important", reduced), reduced
