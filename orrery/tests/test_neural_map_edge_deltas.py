"""CPU tests: a circuit that was not tracked before is "untracked", never "zero change".

Snapshots keep only the top few edges per head. An edge that enters that set has no prior score in the
previous snapshot's retained list; the extractor used to default the prior to the current score, which
reports a delta of exactly 0 for the very edges that moved most. The full edge score table stored per
snapshot removes the gap for later snapshots; older snapshots without a table stay readable.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACTOR_PY = REPO_ROOT / "orrery-zero" / "ops" / "neural_map" / "extractor.py"


def _load(tag: str):
    pytest.importorskip("safetensors")
    name = f"neural_map_extractor_edges_{tag}"
    spec = importlib.util.spec_from_file_location(name, str(EXTRACTOR_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _edge(sl: int, sh: int, dl: int, dk: str, dh: int, s: float, **extra: Any) -> dict[str, Any]:
    return {"sl": sl, "sh": sh, "dl": dl, "dk": dk, "dh": dh, "s": s, **extra}


def _by_key(doc: dict[str, Any]) -> dict[tuple, dict[str, Any]]:
    return {(c["sl"], c["sh"], c["dl"], c["dk"], c["dh"]): c for c in doc["circuits"]}


def test_edge_absent_from_previous_top_k_is_untracked_not_zero() -> None:
    ext = _load("unit")
    prev = {"id": "p", "circuits": [
        _edge(0, 1, 1, "Q", 2, 0.05),
        _edge(0, 3, 1, "K", 0, 0.09),
        _edge(0, 0, 2, "Q2", 1, 0.02),
        _edge(0, 7, 1, "V", 1, 0.04),        # retained before, gone from the current top-K
    ]}
    cur = {"id": "c", "circuits": [
        _edge(0, 1, 1, "Q", 2, 0.07),        # matched, grew
        _edge(0, 3, 1, "K", 0, 0.06),        # matched, shrank
        _edge(0, 5, 1, "V", 3, 0.20),        # newly selected: no prior score anywhere in `prev`
        _edge(0, 0, 2, "Q2", 1, 0.03),       # matched 2-hop edge
        _edge(1, 2, 3, "Q2", 4, 0.11),       # newly selected 2-hop edge
        _edge(0, 2, 1, "Q", 5, 0.05, ds=0.0),
    ], "global_stats": {}}
    prev["circuits"].append(_edge(0, 2, 1, "Q", 5, 0.05))  # matched and truly unchanged

    ext._recompute_circuit_deltas(cur, prev)
    got = _by_key(cur)

    grew, shrank = got[(0, 1, 1, "Q", 2)], got[(0, 3, 1, "K", 0)]
    assert grew["ds"] == pytest.approx(0.02) and "dstate" not in grew
    assert shrank["ds"] == pytest.approx(-0.03) and "dstate" not in shrank      # signed deltas survive
    same = got[(0, 2, 1, "Q", 5)]
    assert same["ds"] == 0.0 and "dstate" not in same                            # a measured zero stays a zero

    for key in ((0, 5, 1, "V", 3), (1, 2, 3, "Q2", 4)):
        new = got[key]
        assert new["ds"] is None, f"{key}: a missing prior score was turned into a delta of {new['ds']}"
        assert new["dstate"] == "untracked"
    assert got[(0, 0, 2, "Q2", 1)]["ds"] == pytest.approx(0.01)

    gs = cur["global_stats"]
    # the aggregate is over the three matched adjacent edges only: (+0.02 - 0.03 + 0) / 3
    assert gs["circuit_delta_mean"] == pytest.approx(-0.00333, abs=1e-5)
    assert gs["circuit_delta_basis"] == "retained_topk"
    assert gs["circuit_delta_matched"] == 4 and gs["circuit_delta_untracked"] == 2
    assert gs["circuit_selection_new"] == 2 and gs["circuit_selection_dropped"] == 1


def test_first_snapshot_has_no_deltas_at_all() -> None:
    ext = _load("first")
    cur = {"id": "c", "circuits": [_edge(0, 1, 1, "Q", 2, 0.07, ds=0.0), _edge(0, 0, 2, "Q2", 1, 0.03, ds=0.0)],
           "global_stats": {"circuit_delta_mean": 0.0}}
    ext._recompute_circuit_deltas(cur, None)
    assert [c["ds"] for c in cur["circuits"]] == [None, None]
    assert {c["dstate"] for c in cur["circuits"]} == {"first"}
    gs = cur["global_stats"]
    assert gs["circuit_delta_mean"] is None and gs["circuit_delta_basis"] == "none"
    assert gs["circuit_delta_matched"] == 0 and gs["circuit_delta_untracked"] == 2
    assert gs["circuit_selection_new"] == 0 and gs["circuit_selection_dropped"] == 0


def test_full_table_of_the_previous_snapshot_gives_every_edge_an_exact_delta() -> None:
    ext = _load("table")
    layout = ext.edge_table_layout()
    assert layout["adjacent_count"] == 7296          # 19 transitions x (16x16 Q + 4x16 K + 4x16 V)
    assert layout["skip2_count"] == 4608             # 18 two-hop transitions x 16x16
    assert layout["adjacent_count"] * 4 == 29184     # ~28.5 KiB of float32
    assert layout["count"] == 7296 + 4608

    # every edge the extractor can emit has its own slot; nothing else has one
    seen: set[int] = set()
    for dl in range(1, 20):
        for sh in range(16):
            for dk, n_dst in (("Q", 16), ("K", 4), ("V", 4)):
                for dh in range(n_dst):
                    idx = ext.edge_table_index(dl - 1, sh, dl, dk, dh)
                    assert idx is not None and 0 <= idx < layout["adjacent_count"] and idx not in seen
                    seen.add(idx)
    assert len(seen) == layout["adjacent_count"]
    for dl in range(2, 20):
        for sh in range(16):
            for dh in range(16):
                idx = ext.edge_table_index(dl - 2, sh, dl, "Q2", dh)
                assert idx is not None and layout["adjacent_count"] <= idx < layout["count"] and idx not in seen
                seen.add(idx)
    assert len(seen) == layout["count"]
    for bad in ((0, 0, 2, "Q", 0), (0, 0, 1, "Q2", 0), (0, 16, 1, "Q", 0), (0, 0, 1, "K", 4), (19, 0, 20, "Q", 0),
                (0, 0, 1, "X", 0), (-1, 0, 0, "Q", 0), (3, 0, 3, "Q", 0)):
        assert ext.edge_table_index(*bad) is None, bad

    prev_table = np.zeros(layout["count"], dtype=np.float32)
    prev_table[ext.edge_table_index(0, 5, 1, "V", 3)] = 0.125       # was never in the previous top-K
    prev_table[ext.edge_table_index(0, 1, 1, "Q", 2)] = 0.05
    prev_table[ext.edge_table_index(1, 2, 3, "Q2", 4)] = 0.5
    prev = {"id": "p", "circuits": [_edge(0, 1, 1, "Q", 2, 0.05)]}
    cur = {"id": "c", "circuits": [
        _edge(0, 1, 1, "Q", 2, 0.07), _edge(0, 5, 1, "V", 3, 0.20), _edge(1, 2, 3, "Q2", 4, 0.11),
    ], "global_stats": {}}

    ext._recompute_circuit_deltas(cur, prev, prev_table)
    got = _by_key(cur)
    assert got[(0, 5, 1, "V", 3)]["ds"] == pytest.approx(0.075) and "dstate" not in got[(0, 5, 1, "V", 3)]
    assert got[(0, 1, 1, "Q", 2)]["ds"] == pytest.approx(0.02)
    assert got[(1, 2, 3, "Q2", 4)]["ds"] == pytest.approx(-0.39)
    gs = cur["global_stats"]
    assert gs["circuit_delta_basis"] == "full_table"
    assert gs["circuit_delta_matched"] == 3 and gs["circuit_delta_untracked"] == 0
    assert gs["circuit_delta_mean"] == pytest.approx((0.02 + 0.075) / 2)
    assert gs["circuit_selection_new"] == 2  # churn of the retained set is still reported

    # a table of the wrong size (another architecture, a truncated file) is not used
    cur2 = {"id": "c", "circuits": [_edge(0, 5, 1, "V", 3, 0.20)], "global_stats": {}}
    ext._recompute_circuit_deltas(cur2, prev, prev_table[:100])
    assert cur2["circuits"][0]["ds"] is None and cur2["global_stats"]["circuit_delta_basis"] == "retained_topk"


# ---- sync_all on a 3-layer toy model (in process; the module copy is private to this test) -------------
L, H, I, Q, KV, HD, V = 4, 32, 48, 4, 1, 8, 64


def _toy_weights(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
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
        sd[p + "ffn.ffn.gate_proj.weight"] = r(I, H)
        sd[p + "ffn.ffn.up_proj.weight"] = r(I, H)
        sd[p + "ffn.ffn.down_proj.weight"] = r(H, I)
    return sd


def _toy_extractor(tag: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ids: list[str]):
    ext = _load(tag)
    for name, val in (("NUM_LAYERS", L), ("HIDDEN_SIZE", H), ("INTERMEDIATE_SIZE", I),
                      ("NUM_Q_HEADS", Q), ("NUM_KV_HEADS", KV), ("HEAD_DIM", HD)):
        monkeypatch.setattr(ext, name, val)
    states = {sid: _toy_weights(seed) for seed, sid in enumerate(ids, start=1)}

    class FakeReader:
        def __init__(self, path: Path) -> None:
            self.sd = states[Path(path).stem]

        def __enter__(self):
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def keys(self) -> set[str]:
            return set(self.sd)

        def get(self, key: str) -> torch.Tensor:
            return self.sd[key].float()

        def get_layer_qkv(self, l: int):
            p = f"model.trunk.{l}.mixer."
            return self.get(p + "q_proj.weight"), self.get(p + "k_proj.weight"), self.get(p + "v_proj.weight")

        def get_layer_mlp(self, l: int):
            p = f"model.trunk.{l}.ffn.ffn."
            return self.get(p + "gate_proj.weight"), self.get(p + "up_proj.weight"), self.get(p + "down_proj.weight")

    run = tmp_path / "run"
    (run / "weights").mkdir(parents=True)
    sources = []
    for n, sid in enumerate(ids, start=1):
        wf = run / "weights" / f"{sid}.safetensors"
        wf.write_bytes(b"toy")
        sources.append({"id": sid, "label": sid, "tag": sid, "kind": "export", "path": wf, "step": n * 100,
                        "global_tokens": n * 1_000_000, "val_loss": None, "val_bpb": None,
                        "timestamp_utc": "2026-01-02T00:00:00Z", "mtime": float(n)})
    monkeypatch.setattr(ext, "CheckpointReader", FakeReader)
    monkeypatch.setattr(ext, "discover_sources", lambda run_dir: [dict(s) for s in sources])
    basis = np.linalg.qr(np.random.default_rng(0).standard_normal((H, 3)))[0].astype(np.float32)
    monkeypatch.setattr(ext, "load_or_build_semantic_basis", lambda live, out_dir=None: basis)
    monkeypatch.setattr(ext, "select_embedding_tokens", lambda tok_dir: [{"id": i, "text": f"t{i}", "cat": "general"} for i in range(6)])
    return ext, run


def _read(run: Path, sid: str) -> dict[str, Any]:
    return json.loads((run / "neural_map" / "snapshots" / f"{sid}.json").read_text(encoding="utf-8"))


def test_sync_stores_the_full_edge_table_and_compares_snapshots_exactly(tmp_path: Path, monkeypatch) -> None:
    ext, run = _toy_extractor("sync", tmp_path, monkeypatch, ["s1", "s2", "s3"])
    snap_dir = run / "neural_map" / "snapshots"
    layout = ext.edge_table_layout()
    assert layout["adjacent_count"] == (L - 1) * (Q * Q + 2 * KV * Q) and layout["skip2_count"] == (L - 2) * Q * Q

    idx = ext.sync_all(run)
    assert [e["id"] for e in idx["snapshots"]] == ["s1", "s2", "s3"]

    tables = {}
    for sid in ("s1", "s2", "s3"):
        doc = _read(run, sid)
        et = doc["edge_table"]
        f = snap_dir / et["file"]
        assert f.name == f"{sid}.edges.f32" and f.stat().st_size == 4 * layout["count"] == et["bytes"]
        assert et["schema"] == "orrery-edge-table-v1" and et["dtype"] == "<f4"
        assert et["adjacent_count"] == layout["adjacent_count"] and et["skip2_count"] == layout["skip2_count"]
        tables[sid] = np.frombuffer(f.read_bytes(), dtype="<f4")
        assert np.isfinite(tables[sid]).all() and (tables[sid] > 0).all()
        # every retained edge is a row of the table (same number, to the 5 places the JSON keeps)
        for c in doc["circuits"]:
            assert tables[sid][ext.edge_table_index(c["sl"], c["sh"], c["dl"], c["dk"], c["dh"])] == pytest.approx(c["s"], abs=6e-6)

    first = _read(run, "s1")
    assert all(c["ds"] is None and c["dstate"] == "first" for c in first["circuits"])
    assert first["global_stats"]["circuit_delta_basis"] == "none"

    prev_keys = set(_by_key(first))
    for sid, before in (("s2", "s1"), ("s3", "s2")):
        doc = _read(run, sid)
        gs = doc["global_stats"]
        assert gs["circuit_delta_basis"] == "full_table"
        assert gs["circuit_delta_untracked"] == 0 and gs["circuit_delta_matched"] == len(doc["circuits"])
        adj = []
        for c in doc["circuits"]:
            i = ext.edge_table_index(c["sl"], c["sh"], c["dl"], c["dk"], c["dh"])
            assert "dstate" not in c
            assert c["ds"] == pytest.approx(float(tables[sid][i]) - float(tables[before][i]), abs=2e-5)
            if c["dk"] != "Q2":
                adj.append(c["ds"])
        assert gs["circuit_delta_mean"] == pytest.approx(float(np.mean(adj)), abs=1e-5)
        cur_keys = set(_by_key(doc))
        assert gs["circuit_selection_new"] == len(cur_keys - prev_keys) > 0, "the toy snapshots must churn"
        assert gs["circuit_selection_dropped"] == len(prev_keys - cur_keys)
        # the newly selected edges are exactly the ones the old code reported as zero change
        assert any(abs(_by_key(doc)[k]["ds"]) > 1e-4 for k in cur_keys - prev_keys)
        prev_keys = cur_keys
    for entry in idx["snapshots"]:
        assert "circuit_delta_untracked" in entry["global_stats"]

    # a second sync changes nothing on disk
    stamp = {p.name: p.read_bytes() for p in snap_dir.iterdir() if p.name != "index.json"}
    ext.sync_all(run)
    assert {p.name: p.read_bytes() for p in snap_dir.iterdir() if p.name != "index.json"} == stamp


def test_old_snapshots_without_a_table_still_load_and_mark_new_edges_untracked(tmp_path: Path, monkeypatch) -> None:
    ext, run = _toy_extractor("legacy", tmp_path, monkeypatch, ["s1", "s2"])
    snap_dir = run / "neural_map" / "snapshots"
    ext.sync_all(run)
    exact = _by_key(_read(run, "s2"))

    # Turn s1 into a snapshot of the old format: no table file, no edge_table block, fabricated ds values.
    (snap_dir / "s1.edges.f32").unlink()
    old = _read(run, "s1")
    old.pop("edge_table")
    for c in old["circuits"]:
        c.pop("dstate", None)
        c["ds"] = 0.0
    for k in ("circuit_delta_basis", "circuit_delta_matched", "circuit_delta_untracked",
              "circuit_selection_new", "circuit_selection_dropped"):
        old["global_stats"].pop(k, None)
    old["global_stats"]["circuit_delta_mean"] = 0.0
    (snap_dir / "s1.json").write_text(json.dumps(old), encoding="utf-8")

    idx = ext.sync_all(run)                      # no re-extraction: the old snapshot is read as it is
    assert [e["id"] for e in idx["snapshots"]] == ["s1", "s2"]
    assert not (snap_dir / "s1.edges.f32").exists()
    assert "edge_table" not in _read(run, "s1")

    doc = _read(run, "s2")
    gs = doc["global_stats"]
    old_keys = set(_by_key(old))
    assert gs["circuit_delta_basis"] == "retained_topk"
    untracked = [c for c in doc["circuits"] if c["ds"] is None]
    assert untracked and all(c["dstate"] == "untracked" for c in untracked)
    assert {(c["sl"], c["sh"], c["dl"], c["dk"], c["dh"]) for c in untracked} == set(_by_key(doc)) - old_keys
    assert gs["circuit_delta_untracked"] == len(untracked)
    assert gs["circuit_delta_matched"] == len(doc["circuits"]) - len(untracked)
    for key, c in _by_key(doc).items():
        if c["ds"] is not None:                  # matched edges keep the delta the full table gave
            assert c["ds"] == pytest.approx(exact[key]["ds"], abs=2e-5)
    # s2 still has its own table, so a later snapshot compares against it exactly
    assert (snap_dir / "s2.edges.f32").is_file() and "edge_table" in doc
