"""F04: the likelihood evaluator uses the frozen eval registry (Bash/PowerShell included) and records identity.

CPU only, stub model, tiny registries, no network.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE), str(REPO_ROOT / "orrery-zero" / "factory")):
    if p not in sys.path:
        sys.path.insert(0, p)

import likelihood_code_eval as LC  # noqa: E402
from orrery import formats  # noqa: E402

SUITES = {"bash_suite": "bash_suite.jsonl", "powershell_suite": "powershell_suite.jsonl"}


@pytest.fixture(autouse=True)
def _tiny_coverage(monkeypatch):
    """Tiny registries stand in for the production one: the production coverage requirement is replaced by an empty one."""
    from import_external import decon

    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset())
    monkeypatch.setattr(decon, "_check_public_manifest", lambda *a, **k: None)


def _registry(tmp_path: Path, names=("bash_suite", "powershell_suite"), root: Path | None = None) -> tuple[Path, dict[str, Path]]:
    """A registry freezing copies of the real suites under ``root``; returns (registry, {set: copied file})."""
    root = root or tmp_path / "files"
    root.mkdir(parents=True, exist_ok=True)
    files, entries = {}, []
    for name in names:
        dst = root / SUITES[name]
        shutil.copy(HERE / "multilang" / SUITES[name], dst)
        files[name] = dst
        entries.append({"id": LC.GOLD_SET_REGISTRY_IDS[name], "path": str(dst), "kind": "jsonl",
                        "lang": "shell" if name == "bash_suite" else "powershell"})
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema": "orrery-eval-registry-v1", "entries": entries}), encoding="utf-8")
    return reg, files


def test_legacy_default_list_names_neither_suite():
    """The reviewed claim: the legacy default (37 files) omits the Bash and PowerShell suites, the registry has both."""
    from orrery.wasi_factory import default_required_eval_files

    names = {p.name for p in default_required_eval_files()}
    assert len(names) and "bash_suite.jsonl" not in names and "powershell_suite.jsonl" not in names
    registry = json.loads(LC.DEFAULT_REGISTRY.read_text(encoding="utf-8"))
    ids = {e["id"] for e in registry["entries"]}
    assert set(LC.GOLD_SET_REGISTRY_IDS.values()) <= ids


def test_registry_filter_blocks_every_bash_and_powershell_gold_document(tmp_path):
    reg, files = _registry(tmp_path)
    record, decon = LC.build_eval_contract(files, registry_path=reg)
    assert record["ok"] and not record["errors"] and decon is not None
    assert record["registry_sha256"] and record["eval_freeze_sha256"]
    assert all(g["matches_freeze"] for g in record["gold_sets"].values())
    items = LC.load_gold_items("bash_suite") + LC.load_gold_items("powershell_suite")
    verdict = LC.decontamination_verdict(LC.decontamination_coverage(items, decon))
    assert verdict["numbers_usable"] is True and verdict["uncovered_sets"] == []
    assert {k: v["blocked"] for k, v in verdict["sets"].items()} == {"bash_suite": 100, "powershell_suite": 100}


def test_suite_missing_from_the_registry_is_not_ok_and_runs_no_filter(tmp_path):
    reg, files = _registry(tmp_path, names=("bash_suite",))
    files["powershell_suite"] = HERE / "multilang" / "powershell_suite.jsonl"
    record, decon = LC.build_eval_contract(files, registry_path=reg)
    assert record["ok"] is False and decon is None
    assert any("powershell_suite" in e and "registry" in e for e in record["errors"])
    cmp = LC.comparability({}, record, {"numbers_usable": True, "uncovered_sets": []})
    assert cmp["comparable"] is False and any("contract:" in r for r in cmp["reasons"])


def test_changed_digest_marks_the_contract_not_ok(tmp_path):
    reg, files = _registry(tmp_path)
    freeze = tmp_path / "freeze.json"
    from import_external import decon as D

    D.freeze_evals(reg, freeze)
    # the scored file differs from the frozen one
    edited = tmp_path / "edited_bash.jsonl"
    edited.write_text(files["bash_suite"].read_text(encoding="utf-8") + "\n", encoding="utf-8")
    record, dec = LC.build_eval_contract({"bash_suite": edited}, registry_path=reg, freeze_path=freeze)
    assert record["ok"] is False and dec is None
    assert any("digest differs" in e for e in record["errors"])
    # a registered file changed after the freeze: the freeze no longer verifies
    files["powershell_suite"].write_text(files["powershell_suite"].read_text(encoding="utf-8") + "\n", encoding="utf-8")
    record, dec = LC.build_eval_contract({"bash_suite": files["bash_suite"]}, registry_path=reg, freeze_path=freeze)
    assert record["ok"] is False and dec is None
    assert any("changed" in e for e in record["errors"])


def test_unbuildable_freeze_is_reported_not_raised(tmp_path):
    reg, files = _registry(tmp_path)
    files["powershell_suite"].unlink()
    record, dec = LC.build_eval_contract({"bash_suite": files["bash_suite"]}, registry_path=reg)
    assert record["ok"] is False and dec is None and any("freeze unavailable" in e for e in record["errors"])
    record, dec = LC.build_eval_contract({"bash_suite": files["bash_suite"]}, registry_path=tmp_path / "nope.json")
    assert record["ok"] is False and dec is None and any("registry unreadable" in e for e in record["errors"])


def test_weights_identity_uses_the_quant_gate_fingerprint_and_keeps_the_dir_digest(tmp_path):
    from orrery.modeling_orrery import _dir_weights_sha256
    from orrery.quant_gate_protocol import checkpoint_fingerprint

    d = tmp_path / "rel"
    d.mkdir()
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model-00001.safetensors").write_bytes(b"aaaa")
    (d / "model-00002.safetensors").write_bytes(b"bbbb")
    w = LC._weights_identity(str(d))
    assert w["weights_fingerprint"] == checkpoint_fingerprint(d) and w["weights_fingerprint"]["weights_sha256"]
    assert w["dir_weights_sha256"] == _dir_weights_sha256(d)
    assert w["files"] == ["model-00001.safetensors", "model-00002.safetensors"]
    (d / "model-00002.safetensors").write_bytes(b"bbbc")
    assert LC._weights_identity(str(d))["weights_fingerprint"]["weights_sha256"] != w["weights_fingerprint"]["weights_sha256"]
    pt = tmp_path / "state.pt"
    pt.write_bytes(b"xyz")
    assert LC._weights_identity(str(pt))["weights_fingerprint"]["weights_sha256"] == LC._sha256_file(pt)
    assert LC._weights_identity("org/hub-model")["weights_fingerprint"] is None
    (d / "config.json").unlink()  # fingerprint needs the config too: incomplete directory pins nothing
    assert LC._weights_identity(str(d))["weights_fingerprint"] is None


def test_identity_gaps_name_every_missing_digest():
    gaps = LC.identity_gaps({})
    for needle in ("weights", "config", "tokenizer", "eval file", "git commit", "registry", "freeze"):
        assert any(needle in g for g in gaps), needle


def _report(**over):
    ident = {"tokenizer": {"tokenizer_json_sha256": "t"}, "eval_files": {"bash_suite": {"sha256": "e"}},
             "rendering": {"id": LC.RENDERING_ID, "window": 64}, "registry_sha256": "r", "eval_freeze_sha256": "f",
             "runtime": {"dtype": "torch.float32"}, "model": {"weights": {"weights_fingerprint": {"weights_sha256": "w1"}}}, "limit": None,
             "items": {"bash_suite": 100}}
    rep = {"identity": ident, "comparability": {"comparable": True, "reasons": []}}
    for k, v in over.items():
        ident[k] = v
    return rep


def test_reports_comparable_refuses_changed_digests_and_incomplete_reports():
    assert LC.reports_comparable(_report(), _report(model={"weights": {"weights_fingerprint": {"weights_sha256": "w2"}}})) == (True, [])
    for key, val in (("limit", 5), ("items", {"bash_suite": 2}), ("tokenizer", {"tokenizer_json_sha256": "t2"}), ("eval_files", {"bash_suite": {"sha256": "e2"}}),
                     ("registry_sha256", "r2"), ("eval_freeze_sha256", "f2"), ("runtime", {"dtype": "torch.bfloat16"}),
                     ("rendering", {"id": "other", "window": 64})):
        ok, why = LC.reports_comparable(_report(), _report(**{key: val}))
        assert ok is False and why, key
    bad = _report()
    bad["comparability"] = {"comparable": False, "reasons": ["x"]}
    assert LC.reports_comparable(_report(), bad)[0] is False
    assert LC.reports_comparable(_report(), {})[0] is False


class Uniform(torch.nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.config = SimpleNamespace(to_dict=lambda: {"vocab": vocab}, max_position_embeddings=4096)

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, self.vocab))


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    from orrery import code_tokenizer

    corpus = ["echo returned value; returned=1\nfunction Get-Thing { param($x) return $x }\n"
              "for f in *.sh; do echo \"$f\"; done\n"] * 60
    return code_tokenizer.train_code_tokenizer(tmp_path_factory.mktemp("tok"), corpus, vocab_size=600)


def _run_main(monkeypatch, tmp_path, tok, registry, extra=("--limit", "2")):
    import run_e1_harness as H

    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "model.safetensors").write_bytes(b"weights")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    model = Uniform(len(tok))
    monkeypatch.setattr(H, "load_eval_model_and_tokenizer",
                        lambda *a, **k: (model, tok, {"source_kind": "stub", "document_start": None}))
    monkeypatch.setattr("orrery.document_prompts.resolve_checkpoint_doc_start",
                        lambda *a, **k: (tok.get_vocab()[formats.FILE_SEP], "file_sep"))
    out = tmp_path / "r.json"
    argv = ["--model", str(model_dir), "--sets", "bash_suite", *extra, "--window", "4096", "--device", "cpu",
            "--dtype", "float32", "--registry", str(registry), "--out", str(out)]
    res = LC.main(argv)
    assert json.loads(out.read_text(encoding="utf-8"))["identity"] == res["identity"]
    return res, argv


def test_report_carries_identity_and_is_comparable_when_everything_is_pinned(monkeypatch, tmp_path, tok):
    reg, files = _registry(tmp_path)
    monkeypatch.setattr(LC, "gold_set_files", lambda sets, mbpp=None: {s: files[s] for s in sets})
    monkeypatch.setattr(LC, "_git_revision", lambda: "abc123")
    res, argv = _run_main(monkeypatch, tmp_path, tok, reg, extra=())
    ident = res["identity"]
    assert ident["model"]["weights"]["weights_fingerprint"]["weights_sha256"] and ident["model"]["config"]["sha256"]
    assert ident["limit"] is None and ident["items"] == {"bash_suite": 100}
    assert ident["rendering"]["mbpp_prompt_builder_sha256"] and ident["rendering"]["bpb_sha256"]
    assert ident["tokenizer"]["tokenizer_json_sha256"]
    assert ident["eval_files"]["bash_suite"]["sha256"] == LC._sha256_file(files["bash_suite"])
    assert ident["rendering"]["id"] == LC.RENDERING_ID and ident["rendering"]["module_sha256"]
    assert ident["source_git_commit"] == "abc123"
    assert ident["runtime"]["dtype"] == "torch.float32" and ident["runtime"]["backend"]
    assert "--registry" in ident["command"] and ident["registry_sha256"] and ident["eval_freeze_sha256"]
    assert res["contract"]["ok"] and res["comparability"] == {"comparable": True, "reasons": []}


def test_report_is_non_comparable_when_a_suite_is_missing_from_the_registry(monkeypatch, tmp_path, tok):
    reg, files = _registry(tmp_path, names=("powershell_suite",))
    files["bash_suite"] = HERE / "multilang" / "bash_suite.jsonl"
    monkeypatch.setattr(LC, "gold_set_files", lambda sets, mbpp=None: {s: files[s] for s in sets})
    monkeypatch.setattr(LC, "_git_revision", lambda: "abc123")
    res, _ = _run_main(monkeypatch, tmp_path, tok, reg)
    assert res["contract"]["ok"] is False
    assert res["decontamination"]["numbers_usable"] is False and "not run" in res["decontamination"]["error"]
    assert res["comparability"]["comparable"] is False
    assert any("bash_suite" in r for r in res["comparability"]["reasons"])


def test_decontamination_only_uses_the_registry_and_fails_closed(tmp_path, capsys):
    reg, files = _registry(tmp_path)
    ok = LC.main(["--decontamination-only", "--sets", "bash_suite", "--limit", "3", "--registry", str(reg)])
    assert ok["decontamination"]["numbers_usable"] is True and ok["contract"]["ok"]
    reg2, _ = _registry(tmp_path / "two", names=("powershell_suite",))
    bad = LC.main(["--decontamination-only", "--sets", "bash_suite", "--limit", "3", "--registry", str(reg2)])
    assert bad["decontamination"]["numbers_usable"] is False and bad["decontamination"]["uncovered_sets"] == ["bash_suite"]
    assert bad["contract"]["ok"] is False


def test_limit_run_is_non_comparable_and_records_counts(monkeypatch, tmp_path, tok):
    reg, files = _registry(tmp_path)
    monkeypatch.setattr(LC, "gold_set_files", lambda sets, mbpp=None: {s: files[s] for s in sets})
    monkeypatch.setattr(LC, "_git_revision", lambda: "abc123")
    res, _ = _run_main(monkeypatch, tmp_path, tok, reg)
    assert res["identity"]["limit"] == 2 and res["identity"]["items"] == {"bash_suite": 2}
    assert res["comparability"]["comparable"] is False
    assert any("--limit 2" in r for r in res["comparability"]["reasons"])


def test_report_has_no_absolute_local_paths(monkeypatch, tmp_path, tok):
    reg, files = _registry(tmp_path)
    monkeypatch.setattr(LC, "gold_set_files", lambda sets, mbpp=None: {s: files[s] for s in sets})
    monkeypatch.setattr(LC, "_git_revision", lambda: "abc123")
    res, _ = _run_main(monkeypatch, tmp_path, tok, reg)
    text = json.dumps(res)
    assert str(tmp_path) not in text and sys.executable not in text


def test_no_decontamination_check_builds_no_suite_but_records_digests(monkeypatch, tmp_path, tok):
    reg, files = _registry(tmp_path)
    from import_external import decon as D

    def boom(*a, **k):
        raise AssertionError("DeconSuite must not be built")

    monkeypatch.setattr(D.DeconSuite, "from_freeze", classmethod(boom))
    record, dec = LC.build_eval_contract(files, registry_path=reg, build_suite=False)
    assert record["ok"] and dec is None and record["suite_built"] is False
    assert record["registry_sha256"] and record["eval_freeze_sha256"]
    monkeypatch.setattr(LC, "gold_set_files", lambda sets, mbpp=None: {s: files[s] for s in sets})
    monkeypatch.setattr(LC, "_git_revision", lambda: "abc123")
    res, _ = _run_main(monkeypatch, tmp_path, tok, reg, extra=("--no-decontamination-check",))
    assert isinstance(res["decontamination"], str) and res["contract"]["eval_freeze_sha256"]
    assert res["comparability"]["comparable"] is False


def test_clean_freeze_file_gives_an_ok_contract(tmp_path):
    from import_external import decon as D

    reg, files = _registry(tmp_path)
    freeze = tmp_path / "freeze.json"
    D.freeze_evals(reg, freeze)
    record, dec = LC.build_eval_contract(files, registry_path=reg, freeze_path=freeze)
    assert record["ok"] is True and dec is not None and record["freeze_source"] == "file" and not record["errors"]
    cmp = LC.comparability({"limit": None}, record, {"numbers_usable": True, "uncovered_sets": []})
    assert not any("stand-in" in r or "unavailable" in r for r in cmp["reasons"])


def test_stand_in_freeze_is_non_canonical(tmp_path):
    from import_external import decon as D

    reg, files = _registry(tmp_path)
    freeze = tmp_path / "freeze.json"
    D.freeze_evals(reg, freeze, stand_ins={LC.GOLD_SET_REGISTRY_IDS["bash_suite"]: "stand-in for the canonical file"})
    record, dec = LC.build_eval_contract(files, registry_path=reg, freeze_path=freeze)
    assert record["ok"] is True and record["stand_in"] == {LC.GOLD_SET_REGISTRY_IDS["bash_suite"]: "stand-in for the canonical file"}
    cmp = LC.comparability({"limit": None}, record, {"numbers_usable": True, "uncovered_sets": []})
    assert cmp["comparable"] is False and any("non-canonical eval freeze" in r for r in cmp["reasons"])


def test_unavailable_eval_needs_an_explicit_acknowledgement(tmp_path, monkeypatch):
    from import_external import decon as D

    reg, files = _registry(tmp_path)
    data = json.loads(reg.read_text(encoding="utf-8"))
    data["entries"].append({"id": "x:missing", "path": "missing.jsonl", "kind": "jsonl", "required": False,
                            "unavailable": "not on this machine"})
    reg.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(D, "optional_eval_keys", lambda: frozenset({"_:missing.jsonl"}))
    verdict = {"numbers_usable": True, "uncovered_sets": []}
    record, dec = LC.build_eval_contract(files, registry_path=reg)
    assert record["ok"] and record["unavailable"] == {"_:missing.jsonl": "not on this machine"}
    cmp = LC.comparability({"limit": None}, record, verdict)
    assert cmp["comparable"] is False and any("unavailable" in r for r in cmp["reasons"])
    record, _ = LC.build_eval_contract(files, registry_path=reg, ack_unavailable=True)
    assert record["unavailable_acknowledged"] is True
    cmp = LC.comparability({"limit": None}, record, verdict)
    assert not any("unavailable" in r for r in cmp["reasons"])


def test_report_keeps_error_messages_with_paths_replaced(monkeypatch, tmp_path, tok):
    """Cycle 2 #6 through the likelihood report: a contract error that names a local file keeps its message; only the
    path becomes a label (portable_value used to blank the whole string)."""
    reg, files = _registry(tmp_path)
    monkeypatch.setattr(LC, "gold_set_files", lambda sets, mbpp=None: {s: files[s] for s in sets})
    monkeypatch.setattr(LC, "_git_revision", lambda: "abc123")
    missing = tmp_path / "no-such-freeze.json"
    res, _ = _run_main(monkeypatch, tmp_path, tok, reg, extra=("--limit", "2", "--freeze", str(missing)))
    errors = res["contract"]["errors"]
    freeze_errors = [e for e in errors if e.startswith("eval freeze unavailable")]
    assert freeze_errors and all("redacted" not in e for e in errors)
    assert "no-such-freeze.json" in freeze_errors[0] and "<WORK>/external/" in freeze_errors[0]
    text = json.dumps(res)
    assert str(tmp_path) not in text and str(tmp_path).replace("\\", "\\\\") not in text
    assert str(tmp_path).replace("\\", "\\\\\\\\") not in text
