"""Neural map front end (orrery-zero/ops/neural_map): the node unit tests, the page's DOM wiring, the extractor.

* ``node --test`` runs ``orrery/tests/js/neural_map_frontend.test.mjs`` (the pure helpers of index.html: escaping,
  tooltip templates, HUD strings, snapshot validation, keyboard guard). A missing ``node`` is a failure, not a skip:
  a skipped front-end suite reads as a pass.
* Every element id the inline module looks up exists in the page, and every inline ``onclick`` handler is defined.
* The extractor's per-layer ``mlp`` dict carries ``gate_norm_mean`` / ``up_norm_mean`` / ``down_norm_mean``: checked
  on the source (AST) and by running ``extract_snapshot`` on tiny random CPU tensors in a child process.

CPU-only; nothing here touches the live server or a checkpoint.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAP_DIR = ROOT / "orrery-zero" / "ops" / "neural_map"
INDEX_HTML = MAP_DIR / "index.html"
EXTRACTOR = MAP_DIR / "extractor.py"
JS_TEST = Path(__file__).resolve().parent / "js" / "neural_map_frontend.test.mjs"
STAGE_KEYS = ("gate_norm_mean", "up_norm_mean", "down_norm_mean")


def _node() -> str:
    exe = shutil.which("node")
    if not exe:
        pytest.fail("node is not on PATH: the neural-map front-end tests cannot run (this is a failure, not a skip)")
    return exe


def _html() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


def _script(html: str, opener: str) -> str:
    m = re.search(re.escape(opener) + r"\r?\n(.*?)</script>", html, re.S)
    assert m, f"index.html has no {opener} block"
    return m.group(1)


def _module(html: str) -> str:
    return _script(html, '<script type="module">')


def test_node_unit_tests_pass() -> None:
    assert JS_TEST.is_file(), JS_TEST
    proc = subprocess.run(
        [_node(), "--test", "--test-reporter=tap", str(JS_TEST)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT), timeout=180,
    )
    out = proc.stdout + "\n" + proc.stderr
    counts = {k: int(v) for k, v in re.findall(r"^# (tests|pass|fail|cancelled|skipped|todo) (\d+)$", out, re.M)}
    assert proc.returncode == 0, f"node --test failed (exit {proc.returncode}):\n{out[-6000:]}"
    # An exit code of 0 with nothing run would also look green: require real, fully passing tests.
    assert counts.get("tests", 0) >= 60, f"expected the node suite to run its tests, got {counts}:\n{out[-2000:]}"
    assert counts.get("pass") == counts.get("tests"), counts
    assert counts.get("fail") == 0 and counts.get("cancelled") == 0 and counts.get("skipped") == 0, counts


def test_inline_scripts_parse(tmp_path: Path) -> None:
    html = _html()
    node = _node()
    for name, body in (
        ("module.mjs", _module(html)),
        ("pure.js", _script(html, '<script id="orrery-map-pure">')),
    ):
        assert len(body) > 2000, f"{name}: suspiciously small extract ({len(body)} chars)"
        fp = tmp_path / name
        fp.write_text(body, encoding="utf-8")
        proc = subprocess.run([node, "--check", str(fp)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        assert proc.returncode == 0, f"{name} does not parse:\n{proc.stderr[-3000:]}"


def test_pure_block_comes_before_the_module_and_uses_no_cdn() -> None:
    html = _html()
    assert html.index('<script id="orrery-map-pure">') < html.index('<script type="module">')
    assert "<!-- orrery-map-pure:begin -->" in html and "<!-- orrery-map-pure:end -->" in html
    # no CDN: every script / import / stylesheet is same-origin
    assert not re.search(r"""(?:src|href)\s*=\s*["'](?:https?:)?//""", html)
    imports = re.findall(r"""^\s*import\s[^;]*?from\s+['"]([^'"]+)['"]""", _module(html), re.M)
    # Only the two bundled Three.js modules and the first-party dock controller are static dependencies.
    assert sorted(imports) == ["/dock_views.mjs", "/vendor/OrbitControls.js", "/vendor/three.module.min.js"]
    for asset in ("dock_views.mjs", "layer_profile.mjs", "dock_views.css", "layer_profile.css"):
        assert (MAP_DIR / asset).is_file()
        assert f'"/{asset}"' in (MAP_DIR / "server.py").read_text(encoding="utf-8")


def test_every_queried_id_exists() -> None:
    html = _html()
    module = _module(html)
    defined = set(re.findall(r"""\bid="([^"${}]+)\"""", html))
    queried: set[str] = set()
    queried.update(re.findall(r"getElementById\('([^']+)'\)", module))
    queried.update(re.findall(r"\b(?:bindToggle|setText)\('([^']+)'", module))
    for a, b in re.findall(r"\bsetPill\('([^']+)'[^)]*?(?:,\s*'([^']+)')?\)", module):
        queried.add(a)
        if b:
            queried.add(b)
    for sel in re.findall(r"querySelector(?:All)?\(\s*'([^']+)'", module):
        queried.update(re.findall(r"#([A-Za-z][\w-]*)", sel))
    for attr in ("aria-controls", "aria-labelledby", "for"):
        queried.update(re.findall(rf'\b{attr}="([^"]+)"', html))
    assert len(queried) >= 60, f"the id scan found only {len(queried)} ids: the patterns no longer match the page"
    missing = sorted(queried - defined)
    assert not missing, f"ids looked up but not present in index.html: {missing}"
    dupes = sorted({i for i in defined if len(re.findall(rf'\bid="{re.escape(i)}"', html)) > 1})
    assert not dupes, f"duplicate ids: {dupes}"


def test_inline_handlers_are_defined() -> None:
    html = _html()
    module = _module(html)
    handlers = set(re.findall(r"""\bonclick="([A-Za-z_]\w*)\(""", html))
    assert handlers, "expected inline onclick handlers in the page"
    for fn in sorted(handlers):
        assert re.search(rf"\bwindow\.{fn}\s*=", module), f"onclick handler {fn}() is not defined on window by the module"


def test_ambient_sliders_are_wired() -> None:
    """Render Quality has two ambient sliders: frame rate (labelled stops, Off first) and speed (0.25x to 3x)."""
    html = _html()
    module = _module(html)
    quality = html[html.index('id="fps-readout"'):html.index("<!-- Right Inspector Dock -->")]
    rows = re.findall(r'<div class="slider-row"[^>]*title="([^"]+)">\s*<div class="sr-head"><span>([^<]+)</span>'
                      r'<span class="sr-val" id="([^"]+)">([^<]+)</span></div>\s*<input type="range" id="([^"]+)"([^>]*)/>', quality)
    assert [(label, val_id, val, rng_id) for _tip, label, val_id, val, rng_id, _attrs in rows] == [
        ("Ambient frame rate", "val-amb-fps", "Off", "rng-amb-fps"),
        ("Ambient speed", "val-amb-speed", "1×", "rng-amb-speed"),
    ], rows
    rate_tip, speed_tip = rows[0][0], rows[1][0]
    rate_attrs, speed_attrs = rows[0][5], rows[1][5]
    # the frame-rate slider moves over the stops, the page maps a stop to a rate
    assert 'min="0" max="5" value="0" step="1"' in rate_attrs, rate_attrs
    stops = [int(x) for x in re.search(r"const AMBIENT_RATES = \[([^\]]+)\];", module).group(1).split(",")]
    assert stops == [0, 6, 12, 24, 30, 60]
    ticks = re.findall(r'<span style="--i:(\d)"[^>]*>([^<]+)</span>', quality[quality.index('id="amb-fps-ticks"'):])
    assert ticks == [(str(i), "Off" if fps == 0 else str(fps)) for i, fps in enumerate(stops)], ticks
    assert 'min="0.25" max="3" value="1" step="0.25"' in speed_attrs, speed_attrs
    assert re.search(r"const AMBIENT_SPEED = \{ min: 0\.25, max: 3, step: 0\.25 \};", module)
    # the tooltips state the cost: anything but Off draws continuously while the tab is visible
    assert "Off (default) draws no such frames" in rate_tip
    assert "draws frames continuously for as long as the tab is visible" in rate_tip and "GPU time" in rate_tip
    assert "every display frame" in rate_tip
    assert "not how many frames are drawn" in speed_tip and "Reduced motion still means no motion" in speed_tip
    for moved in ("tied embedding strands", "selection halo", "does not change the lights of Light Up Changes"):
        assert moved in speed_tip, f"the Ambient speed tooltip no longer says: {moved}"
    # wiring: both sliders, both localStorage keys, the old buttons are gone
    assert "document.getElementById('rng-amb-fps').oninput = (e) => setAmbientFps(AMBIENT_RATES[Number(e.target.value)]);" in module
    assert "document.getElementById('rng-amb-speed').oninput = (e) => setAmbientSpeed(e.target.value);" in module
    assert "const AMBIENT_KEY = 'orrery.neuralMap.ambientMotion';" in module
    assert "const AMBIENT_SPEED_KEY = 'orrery.neuralMap.ambientSpeed';" in module
    assert "if (raw === 'low') return 12;" in module, "the value stored by the old Low button must still mean 12 fps"
    assert "amb-btn" not in html and "data-ambient" not in html and "AMBIENT_FPS" not in module
    # one timer at the chosen rate, the display itself for 60, and a readout that names the rate
    assert "const rateSched = (fps) => (fps <= 0 ? '' : fps >= AMBIENT_DISPLAY_FPS ? 'run' : 'slow');" in module
    # two timers in the page, in branches that exclude each other: a paced rate, and the hold of a still light
    assert len(re.findall(r"\bsetTimeout\(slowTick,", module)) == 2
    assert "loop.timer = setTimeout(slowTick, Math.max(0, due - performance.now() - SLOW_SLACK_MS));" in module
    assert "if (loop.sched === 'slow') return `≤${loop.slowFps} fps`;" in module


def test_top_bar_fit_states_menu_and_popup_are_wired() -> None:
    """The top bar never clips: fit states set by fitTopbar(), a More menu for the less-used actions, icon-only
    buttons that keep their name, and a pop-up holding every stat in full (docs/VIEWERS.md §2.15)."""
    html = _html()
    module = _module(html)
    pure = _script(html, '<script id="orrery-map-pure">')
    bar = html[html.index('<header id="topbar"'):html.index("</header>")]
    css = re.sub(r"/\*.*?\*/", "", html[html.index("<style>"):html.index("</style>")], flags=re.S)
    # More menu: a menu button that names its menu, and the three less-used actions inside it
    assert re.search(r'<button class="btn b-split" id="btn-more" title="[^"]+" aria-haspopup="menu" aria-expanded="false" '
                     r'aria-controls="more-menu"><span class="b-ico">⋯</span><span class="b-lbl"> More</span></button>', bar)
    menu = bar[bar.index('<div class="more-menu" id="more-menu">'):]
    assert re.findall(r'<button class="btn[^"]*" id="([^"]+)"', menu) == ["btn-sync-wave", "btn-rescan", "btn-hud"]
    for key in ("ArrowDown", "ArrowUp", "Home", "End", "Tab"):
        assert f"e.key === '{key}'" in module, f"the More menu does not handle {key}"
    assert "moreBtnEl.onclick = () => setMoreOpen(!moreIsOpen(), 'first');" in module
    assert "moreMenuEl.setAttribute('role', 'menu');" in module and "b.setAttribute('role', 'menuitem'); b.tabIndex = -1;" in module
    assert "setMoreOpen(false, moreWrapEl.contains(document.activeElement) ? 'button' : '');" in module, "Esc gives the focus back"
    # icon-only: the label is split off by the tested pure helper and hidden from view only
    assert "function splitBtnLabel(text) {" in pure and "function topbarFitState(level) {" in pure
    assert "const parts = splitBtnLabel(b.textContent);" in module and "b.classList.add('b-split');" in module
    assert re.search(r"#topbar\.fit-icons \.b-split \.b-lbl \{\s*position: absolute; width: 1px; height: 1px; overflow: hidden;", css)
    # the states, as classes on the bar, each with a rule
    assert "for (const k of ['tight', 'more', 'icons', 'short', 'brief', 'squeeze']) {" in module
    for cls in ("fit-tight", "fit-more", "fit-icons", "fit-short", "fit-brief", "fit-squeeze"):
        assert f"#topbar.{cls} " in css, f"no rule for {cls}"
    assert re.findall(r'<div class="metric-pill" data-prio="(\d)">', bar) == ["3", "1", "2", "4", "5"]
    # stats pop-up: opened by hover, focus and click, filled as text
    assert 'id="btn-stats" aria-expanded="false" aria-controls="stat-pop"' in bar and 'id="stat-pop" role="group"' in bar
    for wiring in ("statBtnEl.onclick = () => { if (statPopIsOpen() && statPop.pinned) setStatPop(false); else setStatPop(true, true); };",
                   "statBtnEl.addEventListener('mouseenter', () => setStatPop(true));",
                   "statBtnEl.addEventListener('mouseleave', statPopLeft);", "statPopEl.addEventListener('mouseleave', statPopLeft);",
                   "statBtnEl.addEventListener('focus', () => setStatPop(true));", "statBtnEl.addEventListener('blur', (e) => { if (!statPopEl.contains(e.relatedTarget)) setStatPop(false); });"):
        assert wiring in module, wiring
    # measured, not polled: one ResizeObserver, and the old width breakpoints that hid pills are gone
    assert module.count("new ResizeObserver(") == 1
    assert not re.search(r"@media \((?:max|min)-width[^{]*\{[^@]*\.metric-pill", css)
    assert 'id="chk-compact">Compact header</label>' in html
    doc = (ROOT / "docs" / "VIEWERS.md").read_text(encoding="utf-8")
    assert "### 2.15 Top bar fit" in doc and "Compact header" in doc and "⋯ More" in doc


def test_scene_label_layout_is_wired_and_documented() -> None:
    """Scene labels are settled inside the drawn frame, by tested pure helpers (docs/VIEWERS.md §2.16)."""
    html = _html()
    module = _module(html)
    pure = _script(html, '<script id="orrery-map-pure">')
    for fn in ("function spriteRectNdc(", "function rectsOverlap(", "function viewBoundsNdc(", "function pickFloatSpot("):
        assert fn in pure, fn
    assert re.search(r"if \(promptFrame\) promptFrame\(\);\s*settleLabels\(\);[^\n]*\n\s*renderer\.render\(scene, camera\);", module)
    assert "layerLabels[l].visible = e > 0.01;" not in module, "two writers of a storey label's visibility again"
    overlays = (MAP_DIR / "overlays.mjs").read_text(encoding="utf-8")
    prompt = (MAP_DIR / "prompt_mode.js").read_text(encoding="utf-8")
    assert "host.floatLabel(full, line)" in overlays and "host.setLabelObstacles(" in prompt and "host.labelCoversCaption" in prompt
    assert "#pm-ckpt { flex: 1 1 100%;" in prompt
    assert "labelRects: () => {" in module
    doc = (ROOT / "docs" / "VIEWERS.md").read_text(encoding="utf-8")
    assert "### 2.16 Scene labels never cover each other" in doc and "`labelRects()`" in doc


def test_rank_links_control_and_honesty() -> None:
    """"Rank links": the circuit top-% is taken per storey by default, whole model on request. The choice is stored,
    is part of the circuit rebuild key, and brightness stays on one score scale (docs/VIEWERS.md §2.5, §2.13)."""
    html = _html()
    module = _module(html)
    pure = _script(html, '<script id="orrery-map-pure">')
    filters = html[html.index("Density &amp; Filters"):html.index("Render Quality")]
    row = re.search(r'id="rng-circ"[^\n]*\n\s*</div>\s*<div class="slider-row"[^>]* title="([^"]+)">\s*'
                    r'<div class="sr-head"><label for="sel-circ-rank">Rank links</label>'
                    r'<select id="sel-circ-rank" class="sr-select" aria-describedby="circ-rank-note">'
                    r'<option value="storey" selected>per storey</option><option value="model">whole model</option></select></div>\s*'
                    r'<div class="circ-note" id="circ-rank-note">([^<]+)</div>', filters)
    assert row, "the Rank links control must follow the Circuit Top-% Cutoff slider, per storey first"
    tip, note = row.group(1), row.group(2)
    for phrase in ("Per storey: every storey keeps the top-% of the links that arrive in it (at least one)",
                   "Whole model: one ranking over all storeys", "can leave the weaker upper storeys empty",
                   "real score on one scale for the whole model, never rescaled per storey",
                   "a minimum so it stays visible", "step and sync lights of Light Up Changes run along the links drawn here"):
        assert phrase in tip, f"the Rank links tooltip no longer says: {phrase}"
    assert note == "per storey: each storey's strongest links; brightness is the real score, so a storey with weaker links is dimmer"
    assert f'storey: "{note}",' in module, "the note in the markup is the text the code writes for the default"
    assert "model: 'whole model: the strongest links anywhere; storeys with weaker links may show none'," in module
    # the selection and the light spreading are pure helpers, tested in node
    for fn in ("function parseCircuitRank(", "function selectCircuits(", "function spreadByStorey("):
        assert fn in pure, fn
    assert "function selectCircuits(" not in module and "function spreadByStorey(" not in module
    assert "const CIRC_RANK_KEY = 'orrery.neuralMap.circuitRank';" in module
    assert "window.localStorage.setItem(CIRC_RANK_KEY, rank);" in module
    assert "parseCircuitRank(window.localStorage.getItem(CIRC_RANK_KEY))" in module
    assert "document.getElementById('sel-circ-rank').onchange = (e) => setCircuitRank(e.target.value);" in module
    assert "|${state.circPct}|${state.circRank}|" in module, "the mode is part of the circuit rebuild key"
    assert "filtered = selectCircuits(filtered, state.circPct, state.circRank);" in module
    assert "const CIRC_MIN_BOOST = { storey: 0.26, model: 0.16 };" in pure and "function circuitBoost(" in pure
    assert "const boost = circuitBoost(str, state.circRank, !!sel);" in module
    assert "The scale is relative to the links drawn" in tip and "is not an absolute score" in tip
    # lights: the places of a light and the caps of a flash are shared out over the storeys
    assert "return lightUp(kind, state.selected ? items : spreadByStorey(items, MAX_LIGHT_EDGES, (it) => it.c.dl));" in module
    assert "spreadByStorey(list, cap, (x) => x.c.dl).slice(0, cap)" in pure
    # one rebuild and one frame: the setter goes through applyTimelinePosition and returns early when nothing changed
    setter = module[module.index("function setCircuitRank(v) {"):module.index("document.getElementById('sel-circ-rank').onchange")]
    assert "if (rank === state.circRank) { renderCircuitRank(); return; }" in setter
    assert setter.count("applyTimelinePosition(state.scrubT, false);") == 1 and "requestAnimationFrame" not in setter
    # the Architecture legend and the doc say the same
    arch = html[html.index('<div class="nm">Inter-layer circuits'):]
    arch = arch[:arch.index("</div>", arch.index('<div class="ds">'))]
    for phrase in ("on one scale for the whole model", "<b>Rank links</b>", "<i>per storey</i> (default)", "<i>whole model</i>"):
        assert phrase in arch, phrase
    doc = (ROOT / "docs" / "VIEWERS.md").read_text(encoding="utf-8")
    for phrase in ("**Which circuits are drawn** (`selectCircuits`)", "`orrery.neuralMap.circuitRank`", "| **per storey** (default) |",
                   "| **whole model** |", "**Brightness is never rescaled per storey.**",
                   "the places are shared out over the destination storeys", "each of these caps is shared out over the"):
        assert phrase in doc, f"docs/VIEWERS.md no longer says: {phrase}"


def test_live_control_label_polish_and_survey_tools() -> None:
    """The Live chip of the timeline, labels that shrink before any is hidden, the count badge in the label layout,
    the hook frame that settles labels, and the survey tools kept in the repository (docs/VIEWERS.md §2.7, §2.16)."""
    html = _html()
    module = _module(html)
    pure = _script(html, '<script id="orrery-map-pure">')
    # Live: markup under Morph, one handler, the key, the toast, no loop of its own
    bar = html[html.index('<footer id="timeline-bar"'):html.index("</footer>")]
    assert re.search(r'<button class="btn active" id="btn-live" aria-pressed="true" title="Following the newest snapshot[^"]*\(L\)">● Live</button>', bar)
    assert bar.index('id="btn-play"') < bar.index('id="tl-speed"') < bar.index('id="btn-live"')
    for fn in ("function liveFollowState(", "function labelFitScale(", "function circuitBoost("):
        assert fn in pure, fn
    assert "if (k === 'l' || k === 'L') return e.repeat ? null : 'live';" in pure
    assert "your position is kept · ↩ Live (L) goes to it" in pure
    assert "liveBtnEl.onclick = goLive;" in module and "case 'live': if (!archIsOpen() && !brainIsOpen()) goLive(); break;" in module
    go = module[module.index("function goLive() {"):module.index("liveBtnEl.onclick = goLive;")]
    assert "if (liveState() !== 'away') return false;" in go and "glideTo(state.index.length - 1);" in go
    assert not re.search(r"setTimeout|setInterval|requestAnimationFrame", go)
    assert module.count("renderLiveBtn();") >= 5, "playhead moves, glide start, play / pause, the slider, and the first draw"
    # labels: smaller before fewer; the badge and the hook frame are part of the layout
    assert re.search(r"const LABEL_MIN_SCALE = 0\.\d+;", module)
    assert "const k = labelFitScale(_labelY, gap, LABEL_MIN_SCALE);" in module
    assert "declutterLabels(_labelY, gap * k, _labelPrio, _labelShow);" in module
    once = module[module.index("function renderOnce(moveCamera = true) {"):module.index("function camStop() {")]
    assert re.search(r"if \(promptFrame\) promptFrame\(\);\s*settleLabels\(\);\s*renderer\.render\(scene, camera\);", once)
    assert "if (homeOut && bestHits > 0) best = 0;" in pure
    overlays = (MAP_DIR / "overlays.mjs").read_text(encoding="utf-8")
    assert "if (host.floatLabel) host.floatLabel(badge);" in overlays
    assert "if (host.unfloatLabel) host.unfloatLabel(c.badge);" in overlays
    # the survey tools: in the repository, no machine paths, never the live ports, and not collected by the suites
    tools = MAP_DIR / "tools"
    driver = (tools / "label_survey.mjs").read_text(encoding="utf-8")
    server = (tools / "label_survey_server.py").read_text(encoding="utf-8")
    for text in (driver, server):
        assert not re.search(r"\b[A-Za-z]:[\\/]|/" + "Users" + r"/|8788|8789", text), "no drive letters, user paths or live ports in the tools"
    assert "labelRects()" in driver and "process.exit(failed ? 1 : 0);" in driver
    assert '("127.0.0.1", args.port)' in server and "ap.add_argument(\"--run-dir\", type=Path, required=True" in server
    assert not list(tools.glob("*.test.mjs")) and not list(tools.glob("test_*.py"))
    doc = (ROOT / "docs" / "VIEWERS.md").read_text(encoding="utf-8")
    for phrase in ("**Live.**", "| **● Live** (lit, `aria-pressed=\"true\"`) |", "| **↩ Live** |", "or the **L** key",
                   "↩ Live (L) goes", "**Smaller before fewer.**", "Under-trained count badge", "tools/label_survey.mjs",
                   "label_survey_server.py --run-dir <run dir>", "A click pins it", "left out **before** the caps are shared out",
                   "`0.26 + 0.74 · √str`", "not an absolute score"):
        assert phrase in doc, f"docs/VIEWERS.md no longer says: {phrase}"


def test_light_up_changes_controls_and_honesty() -> None:
    """"Light Up Changes": a toggle that is on by default, an intensity slider, and a legend that says where each
    light is measured from. The lights are finite: buffers allocated once, one uniform moves them."""
    html = _html()
    module = _module(html)
    row = re.search(r'<div class="toggle-row"><label title="([^"]+)"><input type="checkbox" id="chk-lights" checked>'
                    r'<span class="dot"[^>]*></span>Light Up Changes<span class="tg-note"[^>]*>([^<]+)</span></label></div>', html)
    assert row, "the Light Up Changes toggle is missing or not checked by default"
    tip, note = row.group(1), row.group(2)
    assert note == "weights · telemetry"
    for phrase in ("measured from the weights", "live telemetry", "not which circuits were active",
                   "whatever the Ambient speed", "then the page stops drawing again", "draws for part of every few seconds",
                   "With reduced motion", "one still highlight", "step pulses are not shown"):
        assert phrase in tip, f"the toggle's tooltip no longer says: {phrase}"
    # the toggle sits with the other anatomy toggles, the slider with the other sliders
    anatomy = html[html.index("Anatomy Visibility"):html.index("Density &amp; Filters")]
    assert 'id="chk-lights"' in anatomy and 'id="lights-legend"' in anatomy
    filters = html[html.index("Density &amp; Filters"):html.index("Render Quality")]
    assert re.search(r'<div class="sr-head"><span>Change Light Intensity</span><span class="sr-val" id="val-lights">1×</span></div>\s*'
                     r'<input type="range" id="rng-lights" min="0\.25" max="2" value="1" step="0\.25" aria-label="[^"]+" aria-valuetext="1×" />', filters)
    # the legend: every colour, and for each group where it is measured from; nothing is called an activation
    legend = html[html.index('<div class="lights-legend" id="lights-legend"'):]
    legend = legend[:legend.index("</div>")]
    labels = re.findall(r"<span><i data-light=\"[a-z]+\" style=\"background:#[0-9a-f]{6}\"></i>([^<]+)</span>", legend)
    assert labels == ["entered top set", "score rose", "fell or left", "step pulse, stronger on a sync"], labels
    sources = re.findall(r'<span class="ll-src">([^<]+)</span>', legend)
    assert sources == ["weight change between snapshots · measured from weights", "live telemetry · not activations"], sources
    assert "None of them is an activation." in legend
    assert '<span class="ll-note">A sync pulse is brightest on the circuits that changed most in the latest weights.</span>' in legend
    # the swatches are literal colours, the same table the code lights with (the node suite checks every kind)
    swatches = dict(re.findall(r'<i data-light="([a-z]+)" style="background:(#[0-9a-f]{6})">', legend))
    table = dict(re.findall(r"^  (new|up|down|live): '(#[0-9a-f]{6})',", module, re.M))
    assert swatches == table and len(set(table.values())) == 4, (swatches, table)
    # wiring and storage
    assert "document.getElementById('chk-lights').onchange = (e) => setLightsOn(e.target.checked);" in module
    assert "document.getElementById('rng-lights').oninput = (e) => setLightsGain(e.target.value);" in module
    assert "const LIGHTS_KEY = 'orrery.neuralMap.lightChanges';" in module
    assert "const LIGHTS_GAIN_KEY = 'orrery.neuralMap.lightIntensity';" in module
    assert "getItem(LIGHTS_KEY) !== 'off'" in module, "on unless the user switched it off"
    # every light has a fixed length, and the lengths are short
    m = re.search(r"const LIGHTS = \{ flashS: ([\d.]+), syncS: ([\d.]+), pulseS: ([\d.]+), pulseFps: (\d+), holdMs: (\d+),", module)
    assert m, "the light durations moved"
    flash_s, sync_s, pulse_s, pulse_fps, hold_ms = float(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5))
    assert 0.6 <= pulse_s <= sync_s <= flash_s <= 1.5 and 500 <= hold_ms <= 2500 and 24 <= pulse_fps <= 30
    assert "lights.t += dt;" in module, "a light runs on frame time, not on the Ambient speed"
    # drawn from what the page already has: the snapshot pair's retained circuits, and the live poll
    assert "const { events } = circuitChangeEvents(ref, prevSnapshotOf(ref).json, { keep: lightable, minRel: FLASH_MIN_REL });" in module
    assert "const stepStrength = livePulseStrength(liveNow, lights.lastLive);" in module
    # cheap: two preallocated objects with one shared shader function, no per-frame buffer writes
    assert module.count("new THREE.ShaderMaterial({\n  uniforms: { ...lightsU,") == 2
    assert "const MAX_LIGHT_EDGES = 128;" in module
    fill = module[module.index("function lightsFill(items) {"):module.index("function lightable(c) {")]
    assert "needsUpdate = true" in fill and "new Float32Array" not in fill and "new THREE." not in fill
    assert module.count("lightsFill(") == 2, "lightsFill is defined once and called once, when a light starts"


def test_brain_model_panel_markup_and_wiring() -> None:
    html = _html().replace("\r\n", "\n")
    module = _module(html)
    # the button, and a dialog a screen reader announces with its honesty line
    assert re.search(r'<button class="btn b-split" id="btn-brain" aria-label="Brain and model comparison" title="[^"]+" aria-expanded="false" aria-controls="brain-overlay"><svg [^>]+aria-hidden="true">.*?</svg><span class="b-lbl">Brain ↔ Model</span></button>', html)
    assert ('<section id="brain-overlay" class="glass hud-el" role="dialog" aria-modal="true" aria-labelledby="brain-title" '
            'aria-describedby="brain-lede" tabindex="-1">') in html
    panel = html[html.index('<section id="brain-overlay"'):]
    panel = panel[:panel.index("</section>")]
    assert '<button class="btn" id="btn-brain-close"' in panel and "Close (Esc)" in panel
    lede = panel[panel.index('<p class="bm-lede" id="brain-lede">'):panel.index("</p>")]
    for said in ("This compares mechanisms. Nothing here measures thoughts or feelings.", "measured from weights", "telemetry",
                 "activations for one prompt", "means the page has no value", "docs/BRAIN.md"):
        assert said in lede, f"the panel header no longer says: {said}"
    assert len(re.sub(r"<[^>]+>", "", lede).split()) < 110, "the header is short; the long version is docs/BRAIN.md"
    # a real table: caption, column headers, a row header per comparison
    assert '<table class="bm-table" id="brain-table">' in panel and '<caption class="sr-only">' in panel
    assert re.findall(r'<th scope="col">(?:<span class="sr-only">)?([^<]+)', panel) == [
        "Comparison", "Brain", "This model", "Fit", "Here, now", "Show in the viewer"]
    rows = re.findall(r'<tr data-brain-row="([a-z]+)"><th scope="row">([^<]+)</th><td>(.+?)</td><td>(.+?)</td>'
                      r'<td><span class="bm-fit bm-(partial|loose)">([a-z ]+)</span></td><td class="bm-live">(.+?)</td><td class="bm-act">(.*?)</td></tr>', panel)
    assert [r[0] for r in rows] == ["carrier", "strength", "propagation", "learning", "change", "state", "substrate", "scale", "energy",
                                    "memory", "balance", "neuromodulation", "development", "unused"]
    assert panel.count("<tr data-brain-row=") == len(rows) == 14
    sources = {"measured from weights", "telemetry", "activations for one prompt", "from the model config", "from the run configuration",
               "measured from weights and the training data"}
    for rid, topic, brain, model, fit, fit_text, live, act in rows:
        assert topic.strip() and brain.strip() and model.strip(), rid
        assert fit_text == f"{fit} fit", f"{rid}: the badge says its fit in words, not by colour alone"
        if rid == "balance":
            assert live == '<span class="bm-none">no live value</span>'
        else:
            m = re.fullmatch(rf'<span class="bm-val" id="bm-live-{rid}">—</span><small class="bm-src">([^<]+)</small>', live)
            assert m and m.group(1) in sources, f"{rid}: {live}"
        if act:
            assert re.fullmatch(rf'<button class="btn bm-go" data-brain-go="{rid}" title="[^"]+">Show me<span class="sr-only">: [^<]+</span></button>', act), act
    by_id = {r[0]: r for r in rows}
    src = lambda rid: re.search(r'<small class="bm-src">([^<]+)</small>', by_id[rid][6]).group(1)
    assert src("strength") == src("change") == "measured from weights"
    assert src("learning") == src("substrate") == src("energy") == "telemetry"
    assert src("state") == "activations for one prompt"
    assert "86 billion neurons" in by_id["scale"][2] and "10<sup>14</sup> to 10<sup>15</sup> synapses" in by_id["scale"][2]
    assert "kg" not in by_id["substrate"][2], "docs/BRAIN.md has no source for a brain mass"
    assert "20 W" in by_id["energy"][2] and "context window" in by_id["memory"][3] and "SwiGLU" in by_id["balance"][3]
    # no number of this model is typed into the table: its values are written by the page
    model_side = " ".join(r[3] for r in rows)
    assert not re.search(r"\d", model_side), "the model column has a hardcoded number"
    # every "Show me" is wired to an action, and every action has a button
    wired = [r[0] for r in rows if r[7]]
    assert wired == ["strength", "propagation", "learning", "change", "state", "unused"]
    show = module[module.index("const BRAIN_SHOW = {"):module.index("function brainOpenPrompt() {")]
    assert sorted(re.findall(r"^  ([a-z]+)\(\) \{", show, re.M)) == sorted(wired)
    assert "document.getElementById('brain-rows').addEventListener('click'" in module
    assert "if (b) brainShow(b.dataset.brainGo);" in module
    for call in ("setLens(LENSES.findIndex((l) => l.pal === 'energy'))", "setLens(LENSES.findIndex((l) => l.pal === 'plasticity'))",
                 "flashSnapshotChanges(snap)", "pm.open()", "ov.open('tokens')", "document.getElementById('metrics-strip').focus()"):
        assert call in module, f"a Show me no longer calls {call}"
    # the hooks it reads exist where it expects them
    overlays = (MAP_DIR / "overlays.mjs").read_text(encoding="utf-8")
    assert "open: (tab) => setOpen(true, tab), close: () => setOpen(false), state: ui, current: cur," in overlays
    assert "['tokens', 'Under-trained tokens']" in overlays
    prompt = (MAP_DIR / "prompt_mode.js").read_text(encoding="utf-8")
    assert "open: () => setOn(true)," in prompt and "run_id: pm.meta ? pm.meta.run_id : null" in prompt
    assert '<div class="metrics-strip" id="metrics-strip" tabindex="-1" role="group" aria-label="Live training telemetry">' in html
    # the live values are computed by the pure function, from the snapshot and the last answered poll
    assert "live: link.lost ? null : state.live," in module and "arch: snap ? snap.arch : null," in module
    doc = (ROOT / "docs" / "VIEWERS.md").read_text(encoding="utf-8")
    assert "### 2.14 Brain ↔ Model" in doc and "](BRAIN.md)" in doc


# The "How close" column of docs/BRAIN.md (sections 3 and 4), row by row. BRAIN.md rates no comparison close.
# "memory" merges its long-term memory (partial) and working memory (loose) rows.
BRAIN_RATINGS = {
    "carrier": "loose", "strength": "partial", "propagation": "partial", "learning": "partial", "change": "partial",
    "state": "partial", "substrate": "loose", "scale": "partial", "energy": "loose", "memory": "partial",
    "balance": "partial", "neuromodulation": "loose", "development": "loose", "unused": "partial",
}
# panel row -> the "Aspect" cell of the BRAIN.md row it takes its rating from
BRAIN_DOC_ROWS = {
    "carrier": "Information carrier", "strength": "Connection strength", "propagation": "Propagation", "learning": "Learning",
    "change": "Learning", "state": "Internal state", "substrate": "Substrate", "scale": "Scale", "energy": "Energy",
    "memory": "Long-term memory", "balance": "Excitation and inhibition", "neuromodulation": "Neuromodulation",
    "development": "Development", "unused": "Unused capacity",
}


def test_brain_model_panel_ratings_match_brain_md() -> None:
    html = _html().replace("\r\n", "\n")
    panel = html[html.index('<section id="brain-overlay"'):]
    panel = panel[:panel.index("</section>")]
    shown = dict(re.findall(r'<tr data-brain-row="([a-z]+)">.*?<span class="bm-fit bm-([a-z]+)">', panel))
    assert shown == BRAIN_RATINGS
    words = dict(re.findall(r'<tr data-brain-row="([a-z]+)">.*?<span class="bm-fit bm-[a-z]+">([a-z ]+)</span>', panel))
    assert words == {rid: f"{fit} fit" for rid, fit in BRAIN_RATINGS.items()}
    # nothing is rated close: no badge, no style for one, and the header and the docs say so
    assert "bm-close" not in html and "close fit</span>" not in html
    lede = panel[panel.index('<p class="bm-lede" id="brain-lede">'):panel.index("</p>")]
    assert "No row is a close fit." in lede and "<i>close fit</i>" not in lede
    doc = (ROOT / "docs" / "VIEWERS.md").read_text(encoding="utf-8")
    section = doc[doc.index("### 2.14 Brain ↔ Model"):]
    assert "| close fit |" not in section and "No row is rated a close fit." in section
    # when docs/BRAIN.md is in the tree (it is written on another branch), its table has to agree
    brain_md = ROOT / "docs" / "BRAIN.md"
    if brain_md.is_file():
        rated = {}
        for line in brain_md.read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in line.split("|")]
            if len(cells) >= 8 and cells[5] in ("close", "partial", "loose", "none"):
                rated[cells[1]] = cells[5]
        assert "close" not in rated.values()
        for rid, aspect in BRAIN_DOC_ROWS.items():
            assert rated.get(aspect) == BRAIN_RATINGS[rid], f"{rid}: BRAIN.md rates {aspect!r} {rated.get(aspect)!r}"
        assert rated.get("Working memory") == "loose"


def test_automation_hook_is_exposed() -> None:
    module = _module(_html())
    assert "window.__orreryCam = {" in module
    body = module[module.index("window.__orreryCam = {"):]
    for name in ("ready", "presets", "layerY", "bounds", "getView", "setView", "setCamera", "applyPreset",
                 "select", "clearSelection", "setLens", "snapshots", "setSnapshot", "setChrome"):
        assert re.search(rf"^\s{{2}}{name}\b", body, re.M), f"__orreryCam.{name} is missing"
    bounds = body[body.index("bounds:"):body.index("getView:")]
    for key in ("stackRadius", "labelRadius", "tieRadius", "outerRadius", "defaultFov"):
        assert re.search(rf"^\s{{4}}{key}:", bounds, re.M), f"__orreryCam.bounds().{key} is missing"
    # the hook comment documents the fov rule: setView without fov means the default, not the previous call's
    doc = module[module.index("// Automation hook for screenshot surveys"):module.index("let resolveCamReady")]
    assert "bounds().defaultFov" in doc and "NOT the previous call's" in doc, doc
    assert "without moving the camera" in doc, doc
    assert "snapshots()" in doc and "setSnapshot(id | index)" in doc, doc


def _mlp_dict_keys_from_source() -> set[str]:
    tree = ast.parse(EXTRACTOR.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "extract_snapshot")
    for node in ast.walk(fn):
        if not isinstance(node, ast.Dict):
            continue
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and k.value == "mlp" and isinstance(v, ast.Dict):
                return {kk.value for kk in v.keys if isinstance(kk, ast.Constant)}
    raise AssertionError("extract_snapshot has no literal 'mlp' dict")


def test_extractor_source_emits_stage_norms() -> None:
    keys = _mlp_dict_keys_from_source()
    assert {"mean_energy", "hist", "hist_range"} <= keys, keys  # the scan found the real dict
    assert set(STAGE_KEYS) <= keys, f"extractor mlp dict lacks {sorted(set(STAGE_KEYS) - keys)}"


# Runs extract_snapshot for a 3-layer toy model. In a child process: importing the extractor pins
# CUDA_VISIBLE_DEVICES and the torch thread count for the whole interpreter.
_TINY_EXTRACT = textwrap.dedent(
    """
    import importlib.util, json, math, sys
    import numpy as np
    import torch

    spec = importlib.util.spec_from_file_location("neural_map_extractor", sys.argv[1])
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)

    L, H, I, Q, KV, HD, V = 3, 32, 48, 4, 1, 8, 64
    ex.NUM_LAYERS, ex.HIDDEN_SIZE, ex.INTERMEDIATE_SIZE = L, H, I
    ex.NUM_Q_HEADS, ex.NUM_KV_HEADS, ex.HEAD_DIM = Q, KV, HD

    def weights(seed):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)
        sd = {"model.embed_tokens.weight": r(V, H), "model.norm.weight": 1 + 0.1 * r(H)}
        for l in range(L):
            p = f"model.trunk.{l}."
            sd[p + "mixer.q_proj.weight"] = r(Q * HD, H)
            sd[p + "mixer.k_proj.weight"] = r(KV * HD, H)
            sd[p + "mixer.v_proj.weight"] = r(KV * HD, H)
            sd[p + "mixer.o_proj.weight"] = r(H, Q * HD)
            sd[p + "mixer.q_norm.weight"] = 1 + 0.1 * r(HD)
            sd[p + "mixer.k_norm.weight"] = 1 + 0.1 * r(HD)
            sd[p + "attn_norm.weight"] = 1 + 0.1 * r(H)
            sd[p + "ffn_norm.weight"] = 1 + 0.1 * r(H)
            if l > 0:
                sd[p + "mixer.value_lam"] = torch.tensor(0.25 * l)
            sd[p + "ffn.ffn.gate_proj.weight"] = r(I, H) * (1.0 + l)
            sd[p + "ffn.ffn.up_proj.weight"] = r(I, H)
            sd[p + "ffn.ffn.down_proj.weight"] = r(H, I)
        return sd

    STATES = {"cur": weights(1), "prev": weights(2)}

    class FakeReader:
        def __init__(self, path):
            self.sd = STATES[str(path)]
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return None
        def keys(self):
            return set(self.sd)
        def get(self, key):
            return self.sd[key].float()
        def get_layer_qkv(self, l):
            p = f"model.trunk.{l}.mixer."
            return self.get(p + "q_proj.weight"), self.get(p + "k_proj.weight"), self.get(p + "v_proj.weight")
        def get_layer_mlp(self, l):
            p = f"model.trunk.{l}.ffn.ffn."
            return self.get(p + "gate_proj.weight"), self.get(p + "up_proj.weight"), self.get(p + "down_proj.weight")

    ex.CheckpointReader = FakeReader
    basis = np.linalg.qr(np.random.default_rng(0).standard_normal((H, 3)))[0].astype(np.float32)
    toks = [{"id": i, "text": t, "cat": c} for i, (t, c) in enumerate(
        [("<pad>", "special"), ("<im_start>", "special"), (" if", "keyword"), ("()", "syntax"), ("name", "ident"), ("the", "general")])]
    src = lambda sid: {"path": sid, "id": sid, "label": sid, "tag": sid, "kind": "export", "step": 1,
                       "global_tokens": 1000, "val_loss": None, "val_bpb": None, "timestamp_utc": None}
    out = {}
    for name, prev in (("first", None), ("with_prev", src("prev"))):
        meta, blob = ex.extract_snapshot(src("cur"), prev, basis, toks, None)
        expect = {}
        for l in range(L):
            sd = STATES["cur"]
            p = f"model.trunk.{l}.ffn.ffn."
            expect[l] = {
                "gate_norm_mean": float(torch.linalg.vector_norm(sd[p + "gate_proj.weight"], dim=1).mean()),
                "up_norm_mean": float(torch.linalg.vector_norm(sd[p + "up_proj.weight"], dim=1).mean()),
                "down_norm_mean": float(torch.linalg.vector_norm(sd[p + "down_proj.weight"], dim=0).mean()),
            }
        out[name] = {
            "mlp": [ly["mlp"] for ly in meta["layers"]],
            "expect": expect,
            "n_layers": len(meta["layers"]),
            "blob_bytes": len(blob),
            "cats": sorted({e["c"] for e in meta["embeddings"]}),
            "circuit_kinds": sorted({c["dk"] for c in meta["circuits"]}),
        }
    print("TINY_EXTRACT_JSON " + json.dumps(out))
    """
)


def test_extractor_run_emits_stage_norms_on_tiny_tensors(tmp_path: Path) -> None:
    script = tmp_path / "tiny_extract.py"
    script.write_text(_TINY_EXTRACT, encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(EXTRACTOR)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(tmp_path), env=env, timeout=300,
    )
    assert proc.returncode == 0, f"tiny extraction failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("TINY_EXTRACT_JSON ")), None)
    assert line, f"no result line in:\n{proc.stdout[-2000:]}"
    res = json.loads(line[len("TINY_EXTRACT_JSON "):])
    assert set(res) == {"first", "with_prev"}
    for name, run in res.items():
        assert run["n_layers"] == 3 and len(run["mlp"]) == 3, name
        assert run["blob_bytes"] == 3 * 48 * 4 * 2, name  # float16, 4 channels per neuron
        assert run["cats"] == ["general", "ident", "keyword", "special", "syntax"], name
        assert run["circuit_kinds"] == ["K", "Q", "Q2", "V"], name
        for l, mlp in enumerate(run["mlp"]):
            for key in STAGE_KEYS:
                assert key in mlp, f"{name}: layer {l} mlp dict lacks {key}"
                val = mlp[key]
                assert isinstance(val, float) and val > 0, (name, l, key, val)
                # the value is the mean row / column L2 norm of that projection (rounded to 4 places)
                assert val == pytest.approx(run["expect"][str(l)][key], abs=1e-3), (name, l, key)
        # gate rows were scaled by (1 + layer): the per-stage mean must follow, layer by layer
        gates = [m["gate_norm_mean"] for m in run["mlp"]]
        assert gates[0] < gates[1] < gates[2], gates


_TINY_MOE_EXTRACT = textwrap.dedent(
    """
    import importlib.util, json, sys
    import numpy as np
    import torch

    spec = importlib.util.spec_from_file_location("neural_map_extractor", sys.argv[1])
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)

    L, H, I, Q, KV, HD, V, N_EXP = 3, 32, 48, 4, 1, 8, 64, 3
    ex.NUM_LAYERS, ex.HIDDEN_SIZE, ex.INTERMEDIATE_SIZE = L, H, I
    ex.NUM_Q_HEADS, ex.NUM_KV_HEADS, ex.HEAD_DIM = Q, KV, HD

    def moe_base(seed):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)
        sd = {"model.embed_tokens.weight": r(V, H), "model.norm.weight": 1 + 0.1 * r(H)}
        for l in range(L):
            p = f"model.trunk.{l}."
            sd[p + "mixer.q_proj.weight"] = r(Q * HD, H)
            sd[p + "mixer.k_proj.weight"] = r(KV * HD, H)
            sd[p + "mixer.v_proj.weight"] = r(KV * HD, H)
            sd[p + "mixer.o_proj.weight"] = r(H, Q * HD)
            sd[p + "mixer.q_norm.weight"] = 1 + 0.1 * r(HD)
            sd[p + "mixer.k_norm.weight"] = 1 + 0.1 * r(HD)
            sd[p + "attn_norm.weight"] = 1 + 0.1 * r(H)
            sd[p + "ffn_norm.weight"] = 1 + 0.1 * r(H)
            if l > 0:
                sd[p + "mixer.value_lam"] = torch.tensor(0.25 * l)
            sd[p + "ffn.shared_expert.gate_proj.weight"] = r(I, H)
            sd[p + "ffn.shared_expert.up_proj.weight"] = r(I, H)
            sd[p + "ffn.shared_expert.down_proj.weight"] = r(H, I)
            sd[p + "ffn.router.weight"] = r(N_EXP, H)
            for e in range(N_EXP):
                ep = p + f"ffn.experts.{e}."
                sd[ep + "gate_proj.weight"] = r(I, H)
                sd[ep + "up_proj.weight"] = r(I, H)
                sd[ep + "down_proj.weight"] = torch.zeros(H, I)
        return sd

    base_sd = moe_base(7)
    live_sd = {k: v.clone() for k, v in base_sd.items()}
    g2 = torch.Generator().manual_seed(99)
    for l in range(L):
        for e in (0, 1):
            ep = f"model.trunk.{l}.ffn.experts.{e}."
            live_sd[ep + "gate_proj.weight"] = live_sd[ep + "gate_proj.weight"] + 0.25 * torch.randn(I, H, generator=g2)
            live_sd[ep + "down_proj.weight"] = torch.randn(H, I, generator=g2) * (0.5 + 0.4 * e)
    STATES = {"base": base_sd, "live": live_sd}

    class FakeMoEReader(ex.CheckpointReader):
        def __init__(self, path):
            self.path = path
            self.kind = "pt"
            self.sd = STATES[str(path)]
            self.config_doc = {"num_experts": N_EXP, "num_experts_per_tok": 2}
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return None
        def keys(self):
            return set(self.sd)
        def get(self, key):
            return self.sd[key].float()

    ex.CheckpointReader = FakeMoEReader
    basis = np.linalg.qr(np.random.default_rng(0).standard_normal((H, 3)))[0].astype(np.float32)
    toks = [{"id": i, "text": f"t{i}", "cat": "general"} for i in range(6)]
    src = lambda sid, step: {"path": sid, "id": sid, "label": sid, "tag": sid, "kind": "export", "step": step,
                             "global_tokens": step * 1000, "val_loss": None, "val_bpb": None, "timestamp_utc": None}
    m0, b0 = ex.extract_snapshot(src("base", 0), None, basis, toks, None)
    m1, b1 = ex.extract_snapshot(src("live", 10), src("base", 0), basis, toks, m0)
    arr1 = np.frombuffer(b1, dtype=np.float16).reshape(L, 4 * I, 4)
    print("TINY_MOE_JSON " + json.dumps({
        "arch": m1["arch"],
        "b0_len": len(b0),
        "b1_len": len(b1),
        "finite": bool(np.isfinite(arr1).all()),
        "moe_slots": m1["global_stats"]["moe_slots"],
    }))
    """
)


def test_extractor_moe_flexolmo_slots_and_zero_down_seed(tmp_path: Path) -> None:
    script = tmp_path / "tiny_moe_extract.py"
    script.write_text(_TINY_MOE_EXTRACT, encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(EXTRACTOR)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(tmp_path), env=env, timeout=300,
    )
    assert proc.returncode == 0, f"tiny MoE extraction failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("TINY_MOE_JSON ")), None)
    assert line
    res = json.loads(line[len("TINY_MOE_JSON "):])
    assert res["finite"] is True
    assert res["arch"]["model"] == "orrery-moe-3x1"
    assert res["arch"]["num_experts"] == 3 and res["arch"]["num_expert_slots"] == 4
    assert res["b0_len"] == res["b1_len"] == 3 * 4 * 48 * 4 * 2
    slots = res["moe_slots"]
    assert [s["active"] for s in slots] == [True, True, True, False]
    assert slots[0]["mean_delta"] == 0.0
    assert slots[1]["mean_delta"] > 0.1 and slots[2]["mean_delta"] > 0.1
    assert slots[3]["down_norm_mean"] == 0.0


_SHARDED_AND_MIXED_CHECK = textwrap.dedent(
    """
    import importlib.util, json, sys
    from pathlib import Path
    import numpy as np
    import torch
    from safetensors.torch import save_file

    spec = importlib.util.spec_from_file_location("neural_map_extractor", sys.argv[1])
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)

    root = Path(sys.argv[2])
    L, H, I, Q, KV, HD, V, N_EXP = 3, 32, 48, 4, 2, 8, 32, 2
    ex.NUM_LAYERS, ex.HIDDEN_SIZE, ex.INTERMEDIATE_SIZE = L, H, I
    ex.NUM_Q_HEADS, ex.NUM_KV_HEADS, ex.HEAD_DIM = Q, KV, HD
    ex.select_embedding_tokens = lambda _d: [{"id": i, "text": f"t{i}", "cat": "general"} for i in range(8)]

    g = torch.Generator().manual_seed(11)
    r = lambda *s: torch.randn(*s, generator=g)

    # 1. Write a real 2-shard MoE export + a 1-file Dense export
    moe_dir = root / "exports" / "moe-stage-1.0B" / "hf"
    moe_dir.mkdir(parents=True)
    s1, s2 = {}, {}
    s1["model.embed_tokens.weight"] = r(V, H)
    s2["model.norm.weight"] = 1 + 0.1 * r(H)
    for l in range(L):
        tgt = s1 if l == 0 else s2
        p = f"model.trunk.{l}."
        tgt[p + "mixer.q_proj.weight"] = r(Q * HD, H)
        tgt[p + "mixer.k_proj.weight"] = r(KV * HD, H)
        tgt[p + "mixer.v_proj.weight"] = r(KV * HD, H)
        tgt[p + "mixer.o_proj.weight"] = r(H, Q * HD)
        tgt[p + "mixer.q_norm.weight"] = 1 + 0.1 * r(HD)
        tgt[p + "mixer.k_norm.weight"] = 1 + 0.1 * r(HD)
        tgt[p + "attn_norm.weight"] = 1 + 0.1 * r(H)
        tgt[p + "ffn_norm.weight"] = 1 + 0.1 * r(H)
        if l > 0:
            tgt[p + "mixer.value_lam"] = torch.tensor(0.3)
        tgt[p + "ffn.shared_expert.gate_proj.weight"] = r(I, H)
        tgt[p + "ffn.shared_expert.up_proj.weight"] = r(I, H)
        tgt[p + "ffn.shared_expert.down_proj.weight"] = r(H, I)
        tgt[p + "ffn.router.weight"] = r(N_EXP, H)
        for e in range(N_EXP):
            ep = p + f"ffn.experts.{e}."
            tgt[ep + "gate_proj.weight"] = r(I, H)
            tgt[ep + "up_proj.weight"] = r(I, H)
            tgt[ep + "down_proj.weight"] = r(H, I) if e == 0 else torch.zeros(H, I)

    save_file(s1, str(moe_dir / "model-00001-of-00002.safetensors"))
    save_file(s2, str(moe_dir / "model-00002-of-00002.safetensors"))
    wm = {**{k: "model-00001-of-00002.safetensors" for k in s1}, **{k: "model-00002-of-00002.safetensors" for k in s2}}
    idx_path = moe_dir / "model.safetensors.index.json"
    idx_path.write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

    # Verify _BoundedShardedSafetensors keeps <= 1 open shard and rejects path traversal
    bs = ex._BoundedShardedSafetensors(idx_path)
    t_a = bs.get_tensor("model.embed_tokens.weight")
    first_shard = bs._cur_shard
    assert first_shard is not None and first_shard._fp is not None
    t_b = bs.get_tensor("model.norm.weight")
    assert first_shard._fp is None, "switching shards must close previous handle"
    bs.close()
    assert bs._cur_shard is None

    for bad_name in ("../escape.safetensors", "/abs/escape.safetensors", "sub/escape.safetensors", "bad.bin"):
        bad_idx = root / "bad.safetensors.index.json"
        bad_idx.write_text(json.dumps({"weight_map": {"w": bad_name}}), encoding="utf-8")
        try:
            ex._BoundedShardedSafetensors(bad_idx)
            raise AssertionError(f"accepted unsafe shard {bad_name}")
        except ValueError:
            pass

    # Dense export after MoE (to test Dense -> MoE AND MoE -> Dense transitions)
    dense_dir = root / "exports" / "dense-stage-2.0B" / "hf"
    dense_dir.mkdir(parents=True)
    ds = {"model.embed_tokens.weight": s1["model.embed_tokens.weight"], "model.norm.weight": s2["model.norm.weight"]}
    for l in range(L):
        src_d = s1 if l == 0 else s2
        p = f"model.trunk.{l}."
        for k in ("mixer.q_proj.weight", "mixer.k_proj.weight", "mixer.v_proj.weight", "mixer.o_proj.weight",
                  "mixer.q_norm.weight", "mixer.k_norm.weight", "attn_norm.weight", "ffn_norm.weight"):
            ds[p + k] = src_d[p + k]
        if l > 0:
            ds[p + "mixer.value_lam"] = src_d[p + "mixer.value_lam"]
        ds[p + "ffn.ffn.gate_proj.weight"] = src_d[p + "ffn.shared_expert.gate_proj.weight"]
        ds[p + "ffn.ffn.up_proj.weight"] = src_d[p + "ffn.shared_expert.up_proj.weight"]
        ds[p + "ffn.ffn.down_proj.weight"] = src_d[p + "ffn.shared_expert.down_proj.weight"]
    save_file(ds, str(dense_dir / "model.safetensors"))

    idx_doc = ex.sync_all(root, force=True)
    snaps = [json.loads((root / "neural_map" / "snapshots" / f"{e['id']}.json").read_text(encoding="utf-8")) for e in idx_doc["snapshots"]]
    assert len(snaps) == 2
    assert snaps[0]["arch"]["num_experts"] == 2 and snaps[1]["arch"].get("num_experts", 1) == 1
    # Cross-topology MoE -> Dense must NOT attribute placeholder energy spread as ΔW against MoE
    assert snaps[1]["prev_id"] is None and snaps[1]["delta_baseline_id"] is None and snaps[1]["delta_tokens"] == 0
    print("SHARDED_MIXED_OK")
    """
)


def test_sharded_safetensors_traversal_and_mixed_topology_safety(tmp_path: Path) -> None:
    script = tmp_path / "sharded_mixed.py"
    script.write_text(_SHARDED_AND_MIXED_CHECK, encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(EXTRACTOR), str(tmp_path / "run")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(tmp_path), env=env, timeout=300,
    )
    assert proc.returncode == 0, f"sharded/mixed check failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    assert "SHARDED_MIXED_OK" in proc.stdout


def test_moe_frontend_security_and_dock_invariants() -> None:
    html = _html()
    module = _module(html)
    overlays_js = (MAP_DIR / "overlays.mjs").read_text(encoding="utf-8")
    # 1. #legend-ticks escapes tick text via escapeHtml (prevents DOM XSS from arch.expert_labels)
    assert "escapeHtml(String(s))" in module
    # 2. Global Anatomy keeps exact 6 top-level children in #insp-body for dock_views.mjs positional destructuring
    global_tpl = module[module.index("// Keep exact 6 top-level children"):module.index("bindInspectorHandlers();")]
    assert '${moeHtml}\n      </div>' in global_tpl
    # 3. loadSnapshot does not mutate live MoE topology during background preload
    load_fn = module[module.index("async function loadSnapshot("):module.index("async function initSnapshots(")]
    assert "ensureMoETopology" not in load_fn
    # 4. overlays.mjs onSnapshotData resolves getOvAttr() rather than referencing an undefined ovAttr
    on_snap = overlays_js[overlays_js.index("function onSnapshotData()"):overlays_js.index("let lastLive = -1;")]
    assert "const ovAttr = getOvAttr();" in on_snap
