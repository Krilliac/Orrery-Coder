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
    assert counts.get("tests", 0) >= 27, f"expected the node suite to run its tests, got {counts}:\n{out[-2000:]}"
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
    assert imports and all(spec.startswith("/vendor/") for spec in imports), imports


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
