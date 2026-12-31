"""Weighted data-family mixing (v5 lane F2): MixedFamilyLoader, --data-families parsing and the train_lm wiring.

Unit tests use tiny synthetic uint16 shards where every family draws its tokens from its own id range, so a batch
identifies the family it came from. The train_lm tests reuse the ``run_env`` fixture (fixture tokenizer + real
``prepare_shards`` output) and run on CPU.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.checkpointing import load_state_file  # noqa: E402
from orrery.data_pipeline import EpochWrapError, PinnedShardLoader, prepare_shards  # noqa: E402
from orrery.data_pipeline import SidecarSpec  # noqa: E402
from orrery.family_mix import (  # noqa: E402
    FamilyMember,
    MixedFamilyLoader,
    check_same_tokenizer,
    parse_family_specs,
)
from orrery.tests.test_training_fixes import _prose_docs, run_env  # noqa: E402,F401

import hashlib  # noqa: E402

BOS = 1
SEQ = 16
BATCH = 2
NEED = SEQ * BATCH
TOK = "t" * 64  # a stand-in tokenizer digest for the unit-level members


FILE_SEP = 399  # the v5 document opener: every family shard is framed <|file_sep|> body <eos>
EOS = 2


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_family(path: Path, family_index: int, n_tokens: int, opener: int = BOS, eos: bool = False) -> None:
    """``opener``-framed documents whose body tokens all lie in ``[100 * (index + 1), 100 * (index + 1) + 99]``."""
    rng = np.random.default_rng(1000 + family_index)
    lo = 100 * (family_index + 1)
    parts: list[np.ndarray] = []
    total = 0
    while total < n_tokens:
        length = int(rng.integers(6, 40))
        body = rng.integers(lo, lo + 100, size=length - 1)
        parts.append(np.concatenate([[opener], body[:-1] if eos else body, [EOS] if eos else []]).astype(np.uint16))
        total += length
    np.concatenate(parts)[:n_tokens].astype(np.uint16).tofile(path)


def _family_of(x: torch.Tensor) -> int:
    body = x[(x != BOS) & (x != FILE_SEP) & (x != EOS)]
    return int(body[0].item()) // 100 - 1


def _loader(path: Path, *, allow_epochs: bool = False, **kw) -> PinnedShardLoader:
    return PinnedShardLoader(
        path, seq_len=SEQ, batch_size=BATCH, pin_memory=False, allow_epochs=allow_epochs, epoch_seed=7, **kw
    )


def _mixed(
    tmp_path: Path,
    sizes=(NEED * 400, NEED * 400, NEED * 400),
    weights=(3.0, 1.0, 1.0),
    *,
    exhaustion: str = "error",
    seed: int = 5,
    rank: int = 0,
    tag: str = "m",
    **loader_kw,
) -> MixedFamilyLoader:
    members = []
    for i, (n, w) in enumerate(zip(sizes, weights)):
        path = tmp_path / f"{tag}_fam{i}.bin"
        if not path.exists():
            _write_family(path, i, n)
        members.append(
            FamilyMember(
                name=f"fam{i}",
                loader=_loader(path, allow_epochs=(exhaustion == "wrap"), worker_rank=rank, world_size=2 if rank else 1, **loader_kw),
                weight=w,
                tokenizer_sha256=TOK,
            )
        )
    return MixedFamilyLoader(members, seed=seed, worker_rank=rank, world_size=2 if rank else 1, exhaustion=exhaustion)


def _stream(ld: MixedFamilyLoader, n: int) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
    out = []
    for _ in range(n):
        idx = ld.family_for_call(ld.call_index)
        x, y = ld.next_batch("cpu")
        out.append((idx, x.clone(), y.clone()))
    return out


def _same(a, b) -> bool:
    return len(a) == len(b) and all(i == j and torch.equal(x, u) and torch.equal(y, v) for (i, x, y), (j, u, v) in zip(a, b))


# ---------------------------------------------------------------------------------------------- determinism


def test_same_seed_gives_identical_streams_and_batches_come_from_the_drawn_family(tmp_path):
    with _mixed(tmp_path) as a, _mixed(tmp_path) as b:
        sa, sb = _stream(a, 40), _stream(b, 40)
    assert _same(sa, sb)
    for idx, x, _ in sa:
        assert _family_of(x) == idx  # every row of a batch comes from the one drawn family
    assert len({i for i, _, _ in sa}) == 3


def test_seed_and_rank_change_the_choices(tmp_path):
    with _mixed(tmp_path, seed=5) as a, _mixed(tmp_path, seed=6) as b, _mixed(tmp_path, seed=5, rank=1, tag="r") as c:
        choices = [[ld.family_for_call(n) for n in range(200)] for ld in (a, b, c)]
    assert choices[0] != choices[1]
    assert choices[0] != choices[2]
    # the draw is a pure function of (seed, rank, call index)
    with _mixed(tmp_path, seed=5) as a2:
        assert [a2.family_for_call(n) for n in range(200)] == choices[0]


# ---------------------------------------------------------------------------------------------- resume equality


@pytest.mark.parametrize("kw", [{}, {"doc_shuffle": True, "bos_id": BOS}, {"randomize_first_epoch": True}], ids=["concat", "doc_shuffle", "random_first"])
def test_resume_mid_run_gives_the_identical_batch_sequence(tmp_path, kw):
    with _mixed(tmp_path, tag="u", **kw) as straight:
        reference = _stream(straight, 60)
    with _mixed(tmp_path, tag="u", **kw) as first:
        head = _stream(first, 23)
        state = first.state_dict()
    path = tmp_path / "mixed_state.pt"
    torch.save(state, path)
    restored_state = load_state_file(path)  # torch.load(weights_only=True): the state is plain data
    with _mixed(tmp_path, tag="u", **kw) as second:
        second.load_state_dict(restored_state)
        assert second.call_index == 23
        tail = _stream(second, 37)
        stats = second.family_stats()
    assert _same(head + tail, reference)
    assert sum(s["batches"] for s in stats.values()) == 60  # realized counters resume too


def test_load_state_refuses_a_changed_mix(tmp_path):
    with _mixed(tmp_path, tag="v") as a:
        _stream(a, 3)
        state = a.state_dict()
    with _mixed(tmp_path, tag="v", weights=(1.0, 1.0, 1.0)) as b:
        with pytest.raises(ValueError, match="weights mismatch"):
            b.load_state_dict(state)
    with _mixed(tmp_path, tag="v", seed=99) as c:
        with pytest.raises(ValueError, match="seed mismatch"):
            c.load_state_dict(state)
    with _mixed(tmp_path, tag="v") as d:
        with pytest.raises(ValueError, match="mixed-family"):
            d.load_state_dict({"cursor": 0, "epoch": 0})


def test_file_sep_framed_families_resume_with_doc_shuffle(tmp_path):
    def build(tag, opener_ids=(FILE_SEP, FILE_SEP)):
        members = []
        for i, op in enumerate(opener_ids):
            p = tmp_path / f"{tag}_fs{i}.bin"
            if not p.exists():
                _write_family(p, i, NEED * 60, opener=op, eos=True)
            members.append(FamilyMember(f"f{i}", _loader(p, allow_epochs=True, doc_shuffle=True, bos_id=op), 1.0, TOK))
        return MixedFamilyLoader(members, seed=3, exhaustion="wrap")

    with build("a") as straight:
        reference = _stream(straight, 40)
    with build("a") as first:
        head = _stream(first, 17)
        state = first.state_dict()
    with build("a") as second:
        second.load_state_dict(state)
        tail = _stream(second, 23)
    assert _same(head + tail, reference)
    assert all(_family_of(x) == i for i, x, _ in reference)


def test_families_that_disagree_on_the_document_opener_are_refused_when_it_matters(tmp_path):
    with pytest.raises(ValueError, match="document-start"):
        build_members = []
        for i, op in enumerate((FILE_SEP, BOS)):
            p = tmp_path / f"d{i}.bin"
            _write_family(p, i, NEED * 20, opener=op, eos=True)
            build_members.append(FamilyMember(f"f{i}", _loader(p, doc_shuffle=True, bos_id=op), 1.0, TOK))
        MixedFamilyLoader(build_members, seed=0)
    assert all(m.loader._mmaps is None for m in build_members)
    # plain concat streams never look at the opener, so differing ids are fine there
    members = []
    for i, op in enumerate((FILE_SEP, BOS)):
        p = tmp_path / f"c{i}.bin"
        _write_family(p, i, NEED * 20, opener=op, eos=True)
        members.append(FamilyMember(f"f{i}", _loader(p), 1.0, TOK))
    MixedFamilyLoader(members, seed=0).close()


# ---------------------------------------------------------------------------------------------- realized mix


def test_realized_mix_matches_the_weights(tmp_path):
    steps = 1500
    with _mixed(tmp_path, sizes=(NEED * 1200,) * 3, tag="mix", weights=(5.0, 3.0, 2.0)) as ld:
        _stream(ld, steps)
        stats = ld.family_stats()
        line = ld.format_mix()
    for name, want in zip(("fam0", "fam1", "fam2"), (0.5, 0.3, 0.2)):
        assert stats[name]["target_share"] == pytest.approx(want)
        assert abs(stats[name]["batches"] / steps - want) < 0.03
        assert abs(stats[name]["realized_share"] - want) < 0.03
        assert stats[name]["tokens"] == stats[name]["batches"] * NEED
        assert stats[name]["wraps"] == 0
    assert sum(s["tokens"] for s in stats.values()) == steps * NEED
    assert "fam0" in line and "target/realized" in line


# ---------------------------------------------------------------------------------------------- refusals


def test_different_tokenizer_digests_are_refused_and_loaders_closed(tmp_path):
    paths = []
    members = []
    for i, sha in enumerate(("a" * 64, "b" * 64)):
        p = tmp_path / f"tok_fam{i}.bin"
        _write_family(p, i, NEED * 20)
        paths.append(p)
        members.append(FamilyMember(f"f{i}", _loader(p), 1.0, sha))
    with pytest.raises(ValueError, match="different tokenizers"):
        MixedFamilyLoader(members, seed=0)
    assert all(m.loader._mmaps is None for m in members)  # closed on refusal
    with pytest.raises(ValueError, match="different tokenizers"):
        check_same_tokenizer({"a": "x", "b": None})
    assert check_same_tokenizer({"a": "x", "b": "x"}) == "x"


@pytest.mark.parametrize("bad", [0, 0.0, -1.0, float("nan"), float("inf"), True, "2"])
def test_zero_negative_or_nan_weights_are_refused(tmp_path, bad):
    spec = [{"name": "a", "manifest": str(tmp_path / "a" / "manifest.json"), "weight": 1.0}, {"name": "b", "manifest": str(tmp_path / "b" / "manifest.json"), "weight": bad}]
    with pytest.raises(ValueError, match="weight"):
        parse_family_specs(spec)
    p = tmp_path / "w.bin"
    _write_family(p, 0, NEED * 10)
    with pytest.raises(ValueError, match="weight"):
        MixedFamilyLoader([FamilyMember("a", _loader(p), bad, TOK)], seed=0)


def test_zero_weight_message_says_to_remove_the_family(tmp_path):
    with pytest.raises(ValueError, match="weight 0"):
        parse_family_specs([{"name": "a", "manifest": "m", "weight": 0}])


def test_spec_shapes_file_inline_relative_and_bad_entries(tmp_path):
    (tmp_path / "fa").mkdir()
    spec_file = tmp_path / "families.json"
    spec_file.write_text(json.dumps([{"name": "a", "manifest": "fa", "weight": 2}, {"name": "b", "manifest": "fb/manifest.json", "weight": 0.5}]), encoding="utf-8")
    from_file = parse_family_specs(str(spec_file))
    assert [f.name for f in from_file] == ["a", "b"]
    assert from_file[0].manifest == (tmp_path / "fa" / "manifest.json").resolve()  # directory -> manifest.json, relative to the file
    assert from_file[1].manifest == (tmp_path / "fb" / "manifest.json").resolve()
    assert [f.weight for f in from_file] == [2.0, 0.5]
    inline = parse_family_specs(json.dumps([{"name": "x", "manifest": str(tmp_path / "fa"), "weight": 1}]))
    assert inline[0].manifest == (tmp_path / "fa" / "manifest.json").resolve()
    for bad, msg in (
        ([], "non-empty"),
        ([{"name": "a", "manifest": "m/manifest.json", "weight": 1}] * 2, "twice"),
        ([{"name": "a", "manifest": "m", "weight": 1, "extra": 1}], "unexpected"),
        ([{"name": "a", "weight": 1}], "missing"),
        ([{"name": "", "manifest": "m", "weight": 1}], "name"),
        ("[not json", "not valid"),
    ):
        with pytest.raises(ValueError, match=msg):
            parse_family_specs(bad)
    with pytest.raises(FileNotFoundError):
        parse_family_specs(str(tmp_path / "missing.json"))


def test_members_must_share_geometry_and_exhaustion_flag(tmp_path):
    p = tmp_path / "g.bin"
    _write_family(p, 0, NEED * 20)
    q = tmp_path / "g2.bin"
    _write_family(q, 1, NEED * 20)
    odd = PinnedShardLoader(q, seq_len=SEQ, batch_size=BATCH + 1, pin_memory=False)
    with pytest.raises(ValueError, match="batch_size"):
        MixedFamilyLoader([FamilyMember("a", _loader(p), 1.0, TOK), FamilyMember("b", odd, 1.0, TOK)], seed=0)
    with pytest.raises(ValueError, match="allow_epochs"):
        MixedFamilyLoader([FamilyMember("a", _loader(p, allow_epochs=True), 1.0, TOK)], seed=0, exhaustion="error")


# ---------------------------------------------------------------------------------------------- exhaustion


def test_exhausted_family_errors_by_default_and_leaves_state_unchanged(tmp_path):
    # fam1 holds 3 batches; with weights 1:50 it is drawn rarely but a long run must still reach its end
    with _mixed(tmp_path, sizes=(NEED * 300, NEED * 3), weights=(1.0, 1.0), tag="ex") as ld:
        served = 0
        with pytest.raises(EpochWrapError, match="fam1") as err:
            for _ in range(200):
                ld.next_batch("cpu")
                served += 1
        assert isinstance(err.value, EpochWrapError)
        before = ld.state_dict()
        stats = ld.family_stats()
        assert stats["fam1"]["batches"] == 3 and stats["fam1"]["wraps"] == 0
        assert ld.call_index == served
        with pytest.raises(EpochWrapError):  # the same call fails again: nothing advanced
            ld.next_batch("cpu")
        assert ld.state_dict() == before


def test_wrap_policy_counts_wraps_per_family(tmp_path):
    with _mixed(tmp_path, sizes=(NEED * 300, NEED * 3), weights=(1.0, 1.0), tag="wr", exhaustion="wrap") as ld:
        _stream(ld, 120)
        stats = ld.family_stats()
        assert ld.epoch == stats["fam0"]["wraps"] + stats["fam1"]["wraps"]
    assert stats["fam1"]["wraps"] >= 5  # ~60 batches from a 3-batch family
    assert stats["fam0"]["wraps"] == 0
    assert stats["fam1"]["tokens"] == stats["fam1"]["batches"] * NEED


# ---------------------------------------------------------------------------------------------- train_lm wiring


def _parse(*extra: str):
    return train_lm.build_arg_parser().parse_args(["--data-dir", "d", *extra] if "--data-families" not in extra else list(extra))


def test_cli_defaults_leave_the_loader_unchanged():
    args = train_lm.build_arg_parser().parse_args(["--data-dir", "d"])
    assert (args.pack_mode, args.pack_buffer_docs, args.pad_id) == ("concat", 8192, 0)
    assert (args.sidecars, args.loss_mask_sidecar, args.data_families, args.family_exhaustion) == (None, None, None, None)
    assert (args.fim_mode, args.fim_ast_fraction, args.fim_ast_sidecar, args.fim_ast_max_span) == ("random", 0.9, "ast", 512)
    assert train_lm._loader_data_kwargs(args, _FakeTok()) == {}
    assert train_lm._data_order_config(args) == {
        "randomize_data_order": False, "doc_shuffle": False, "fim_rate": 0.0, "fim_spm_rate": 0.5,
    }
    assert train_lm._loader_feature_problems(args) == []


class _FakeTok:
    bos_token_id = BOS
    eos_token_id = EOS

    def convert_ids_to_tokens(self, ids):
        return ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]


def test_cli_loader_flags_reach_the_loader_kwargs_and_the_run_record():
    args = train_lm.build_arg_parser().parse_args([
        "--data-dir", "d", "--pack-mode", "best_fit", "--pack-buffer-docs", "64", "--pad-id", "3",
        "--loss-mask-sidecar", "mask", "--sidecars", "extra", "--fim-rate", "0.5", "--fim-mode", "ast",
        "--fim-ast-fraction", "0.7", "--fim-ast-sidecar", "astx", "--fim-ast-max-span", "99",
    ])
    kw = train_lm._loader_data_kwargs(args, _FakeTok())
    assert kw["pack_mode"] == "best_fit" and kw["pack_buffer_docs"] == 64 and kw["pad_id"] == 3
    assert kw["loss_mask_sidecar"] == "mask"
    assert (kw["fim_mode"], kw["fim_ast_fraction"], kw["fim_ast_sidecar"], kw["fim_ast_max_span"]) == ("ast", 0.7, "astx", 99)
    assert train_lm._wanted_sidecar_names(args) == ["extra", "mask", "astx"]
    cfg = train_lm._data_order_config(args)
    assert cfg["pack_mode"] == "best_fit" and cfg["sidecars"] == ["astx", "extra", "mask"]
    assert train_lm._loader_feature_problems(args) == []


def test_cli_refusals():
    p = train_lm.build_arg_parser()
    both = p.parse_args(["--data-dir", "d", "--data-families", '[{"name":"a","manifest":"m","weight":1}]'])
    assert any("mutually exclusive" in m for m in train_lm._loader_feature_problems(both))
    bad_weight = p.parse_args(["--data-families", '[{"name":"a","manifest":"m","weight":-1}]'])
    assert any("weight" in m for m in train_lm._loader_feature_problems(bad_weight))
    no_data = p.parse_args(["--pack-mode", "best_fit"])
    assert any("--pack-mode" in m for m in train_lm._loader_feature_problems(no_data))
    warm = p.parse_args(["--data-dir", "d", "--pack-mode", "best_fit", "--seq-warmup-frac", "0.1"])
    assert any("seq-warmup-frac" in m for m in train_lm._loader_feature_problems(warm))
    contradict = p.parse_args(["--data-families", '[{"name":"a","manifest":"m","weight":1}]', "--family-exhaustion", "error", "--allow-epochs"])
    assert any("contradicts" in m for m in train_lm._loader_feature_problems(contradict))
    orphan = p.parse_args(["--data-dir", "d", "--family-exhaustion", "wrap"])
    assert any("--data-families" in m for m in train_lm._loader_feature_problems(orphan))
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_lm._validate_run_args(both)
    assert train_lm._family_exhaustion(p.parse_args(["--allow-epochs"])) == "wrap"
    assert train_lm._family_exhaustion(p.parse_args([])) == "error"


def test_default_single_manifest_batch_stream_is_unchanged(run_env, monkeypatch):
    """The default path builds exactly the loader the pre-F2 code built (same kwargs, same batches)."""
    args = train_lm.build_arg_parser().parse_args(run_env["argv"]())
    manifest = train_lm.verify_manifest(run_env["data"], tokenizer_dir=run_env["tok"])
    infos = train_lm.manifest_train_shards(manifest)
    seen: list[dict] = []
    orig = PinnedShardLoader.__init__

    def spy(self, *a, **kw):
        seen.append(dict(kw))
        return orig(self, *a, **kw)

    monkeypatch.setattr(PinnedShardLoader, "__init__", spy)
    new = train_lm._build_train_loader(args, _FakeTok(), None, torch.device("cpu"), run_env["data"], manifest, allow_epochs=False)
    assert set(seen[0]) == {"seq_len", "batch_size", "worker_rank", "world_size", "pin_memory", "allow_epochs", "epoch_seed", "known_sha256", "eos_id"}
    assert seen[0]["eos_id"] == EOS
    reference = PinnedShardLoader(
        [run_env["data"] / i["filename"] for i in infos], seq_len=args.seq_len, batch_size=args.batch_size,
        worker_rank=0, world_size=1, pin_memory=False, allow_epochs=False, epoch_seed=args.seed,
        known_sha256=[i["sha256"] for i in infos], eos_id=EOS,
    )
    try:
        for _ in range(8):
            xn, yn = new.next_batch("cpu")
            xr, yr = reference.next_batch("cpu")
            assert torch.equal(xn, xr) and torch.equal(yn, yr)
        assert new.state_dict() == reference.state_dict()
    finally:
        new.close()
        reference.close()


def _second_family(run_env, name: str = "data_b") -> Path:
    out = run_env["tmp"] / name
    prepare_shards(
        out_dir=out, tokenizer_dir=run_env["tok"], dataset="synthetic/unit-test-b", config="v1",
        skip_tokenizer_docs=0, val_docs=20, train_tokens=6000, dataset_iter=_prose_docs(240, with_marker=False)[::-1],
    )
    return out


def _families_arg(run_env, second: Path, w1: float = 2.0, w2: float = 1.0) -> list[str]:
    spec = [
        {"name": "alpha", "manifest": str(run_env["data"]), "weight": w1},
        {"name": "beta", "manifest": str(second / "manifest.json"), "weight": w2},
    ]
    argv = run_env["argv"]("--data-families", json.dumps(spec))
    i = argv.index("--data-dir")
    del argv[i : i + 2]
    return argv


def test_train_lm_smoke_with_data_families_saves_and_resumes_the_mixed_state(run_env):
    second = _second_family(run_env)
    argv = _families_arg(run_env, second) + ["--steps", "3", "--save-state-every", "0"]
    metrics = train_lm.main(argv)
    assert metrics["steps_completed"] == 3
    state = load_state_file(run_env["out"] / "training_state.pt")
    ls = state["loader_state_dict"]
    assert ls["kind"] == "mixed_family" and ls["names"] == ["alpha", "beta"] and ls["call_index"] == 3
    assert set(ls["families"]) == {"alpha", "beta"}
    assert sum(ls["tokens"]) == 3 * 32
    fams = state["extra"]["run_config"]["data_order"]["families"]
    assert [(f["name"], f["weight"]) for f in fams] == [("alpha", round(2.0 / 3.0, 12)), ("beta", round(1.0 / 3.0, 12))]  # recorded normalized
    assert [f["manifest_sha256"] for f in fams] == [_sha(run_env["data"] / "manifest.json"), _sha(second / "manifest.json")]
    assert ls["manifest_sha256"] == [f["manifest_sha256"] for f in fams]
    mix_logs = [json.loads(l) for l in (run_env["out"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if '"family_mix"' in l]
    assert mix_logs and set(mix_logs[-1]["family_mix"]) == {"alpha", "beta"}
    telemetry = json.loads(next(run_env["out"].rglob("training_metrics.json")).read_text(encoding="utf-8"))["data_manifest"]
    assert set(telemetry["families"]) == {"alpha", "beta"} and telemetry["family_mix"]["alpha"]["tokens"] >= 0
    # resume continues from the saved mix position
    resumed = train_lm.main(
        _families_arg(run_env, second) + ["--steps", "5", "--save-state-every", "0", "--allow-resume-mismatch", "--resume-state", str(run_env["out"] / "training_state.pt")]
    )
    assert resumed["steps_completed"] == 5
    ls2 = load_state_file(run_env["out"] / "training_state.pt")["loader_state_dict"]
    assert ls2["call_index"] == 5 and sum(ls2["tokens"]) == 5 * 32
    # a different mix is a different run: refused by the run-config check, and by the loader even when that is waived
    state_file = str(run_env["out"] / "training_state.pt")
    with pytest.raises(ValueError, match="data_order"):
        train_lm.main(_families_arg(run_env, second, 1.0, 1.0) + ["--steps", "5", "--save-state-every", "0", "--resume-state", state_file])
    with pytest.raises(ValueError, match="weights mismatch"):
        train_lm.main(
            _families_arg(run_env, second, 1.0, 1.0)
            + ["--steps", "5", "--save-state-every", "0", "--allow-resume-mismatch", "--resume-state", state_file]
        )


def test_train_lm_refuses_families_with_different_tokenizer_digests(run_env):
    second = _second_family(run_env)
    manifest_path = second / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tokenizer_json_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)tokenizer"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "2"])


def test_train_lm_family_exhaustion_policy(run_env):
    second = _second_family(run_env)
    # the planned run needs far more tokens than the families hold: refused up front under the error policy
    with pytest.raises(ValueError, match="unread"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "400", "--save-state-every", "0"])
    # with wrap the same run is allowed and the wraps are counted per family
    metrics = train_lm.main(_families_arg(run_env, second) + ["--steps", "400", "--family-exhaustion", "wrap", "--save-state-every", "0"])
    assert metrics["steps_completed"] == 400
    assert metrics["epoch"] > 0


def _reframe_file_sep(data_dir: Path) -> None:
    """Rewrite a prepared family into file_sep framing (every <bos> becomes FILE_SEP), re-pinning the digests."""
    import hashlib

    mpath = data_dir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for info in [manifest["shards"]["val"], manifest["shards"]["train"]]:
        path = data_dir / info["filename"]
        toks = np.fromfile(path, dtype="<u2")
        toks[toks == BOS] = FILE_SEP
        toks.tofile(path)
        info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["document_format"] = "<|file_sep|>{path}" + chr(10) + "{code}<eos>"
    manifest["file_sep_token_id"] = FILE_SEP
    mpath.write_text(json.dumps(manifest), encoding="utf-8")


def test_train_lm_refuses_families_with_different_document_openers(run_env):
    second = _second_family(run_env)
    _reframe_file_sep(second)  # alpha opens documents with <bos>, beta with <|file_sep|>
    with pytest.raises(ValueError, match="document-start"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "2", "--doc-shuffle"])
    with pytest.raises(ValueError, match="document-start"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "2", "--pack-mode", "best_fit"])


def test_loader_receives_the_tokenizers_eos_id_on_both_paths(run_env, monkeypatch):
    class Tok(_FakeTok):
        eos_token_id = 7

    args = train_lm.build_arg_parser().parse_args(run_env["argv"]())
    manifest = train_lm.verify_manifest(run_env["data"], tokenizer_dir=run_env["tok"])
    ld = train_lm._build_train_loader(args, Tok(), None, torch.device("cpu"), run_env["data"], manifest, allow_epochs=False)
    try:
        assert ld.eos_id == 7
    finally:
        ld.close()
    # end to end through main: single-manifest and --data-families both hand the loader the fixture tokenizer's eos id
    from transformers import PreTrainedTokenizerFast

    want = PreTrainedTokenizerFast.from_pretrained(run_env["tok"], local_files_only=True).eos_token_id
    seen: list[dict] = []
    orig = PinnedShardLoader.__init__

    def spy(self, *a, **kw):
        seen.append(dict(kw))
        return orig(self, *a, **kw)

    monkeypatch.setattr(PinnedShardLoader, "__init__", spy)
    train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0"))
    single = [kw["eos_id"] for kw in seen if "known_sha256" in kw]
    seen.clear()
    train_lm.main(_families_arg(run_env, _second_family(run_env)) + ["--steps", "1", "--save-state-every", "0", "--new-run"])
    mixed = [kw["eos_id"] for kw in seen if "known_sha256" in kw]
    assert single == [want] and mixed == [want, want]


# ====================================================================================== review fixes (F2 round 2)


def test_manifest_file_must_be_named_manifest_json(tmp_path):
    for name in ("custom.json", "families_manifest.json", "manifest.json.bak"):
        with pytest.raises(ValueError, match=r"must be named manifest\.json"):
            parse_family_specs([{"name": "a", "manifest": str(tmp_path / "d" / name), "weight": 1}])
    # a directory and an explicit manifest.json are both fine
    assert parse_family_specs([{"name": "a", "manifest": str(tmp_path / "d" / "manifest.json"), "weight": 1}])[0].manifest.name == "manifest.json"


def test_train_lm_refuses_a_renamed_manifest(run_env):
    second = _second_family(run_env)
    (second / "custom.json").write_text((second / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8")
    spec = [{"name": "alpha", "manifest": str(run_env["data"]), "weight": 1}, {"name": "beta", "manifest": str(second / "custom.json"), "weight": 1}]
    argv = run_env["argv"]("--data-families", json.dumps(spec), "--steps", "1")
    del argv[argv.index("--data-dir") : argv.index("--data-dir") + 2]
    with pytest.raises(ValueError, match=r"must be named manifest\.json"):
        train_lm.main(argv)


def _members_with_sha(tmp_path, shas, tag="s", exhaustion="error", allow=False, weights=(1.0, 1.0)):
    members = []
    for i, (sha, w) in enumerate(zip(shas, weights)):
        path = tmp_path / f"{tag}_fam{i}.bin"
        if not path.exists():
            _write_family(path, i, NEED * 60)
        members.append(FamilyMember(f"fam{i}", _loader(path, allow_epochs=(exhaustion == "wrap")), w, TOK, manifest_sha256=sha))
    return MixedFamilyLoader(members, seed=4, exhaustion=exhaustion, allow_manifest_mismatch=allow)


def test_loader_state_records_and_checks_every_familys_manifest_digest(tmp_path):
    with _members_with_sha(tmp_path, ["a" * 64, "b" * 64]) as a:
        _stream(a, 3)
        state = a.state_dict()
    assert state["manifest_sha256"] == ["a" * 64, "b" * 64]
    with _members_with_sha(tmp_path, ["a" * 64, "c" * 64]) as b:
        with pytest.raises(ValueError, match="manifest_sha256 mismatch.*fam1"):
            b.load_state_dict(state)
        assert b.call_index == 0
    with _members_with_sha(tmp_path, ["a" * 64, "c" * 64], allow=True) as c:  # --allow-resume-mismatch waives only changed digests and resets only changed families
        c.load_state_dict(state)
        assert c.call_index == 3
        c_state = c.state_dict()
        assert c_state["families"]["fam0"]["cursor"] == state["families"]["fam0"]["cursor"]
        assert c_state["families"]["fam1"]["cursor"] == 0
    with _members_with_sha(tmp_path, ["a" * 64, "b" * 64]) as d:
        d.load_state_dict(state)
        assert d.call_index == 3


def test_partial_restore_leaves_the_loader_untouched_and_missing_keys_are_value_errors(tmp_path):
    with _mixed(tmp_path, tag="p") as src:
        _stream(src, 6)
        good = src.state_dict()
    with _mixed(tmp_path, tag="p") as ld:
        _stream(ld, 2)
        before = ld.state_dict()
        # the LAST family's state is bad (shard digest): earlier families must not have moved
        broken = json.loads(json.dumps(good))
        broken["families"]["fam2"]["shard_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="Shard SHA-256"):
            ld.load_state_dict(broken)
        assert ld.state_dict() == before
        # a family state that is not a dict, bad counters: refused before anything is restored
        for mutate, msg in (
            (lambda st: st["families"].__setitem__("fam1", None), "not a dict"),
            (lambda st: st.__setitem__("batches", [1]), "invalid counters"),
            (lambda st: st.__setitem__("call_index", -1), "invalid counters"),
        ):
            bad = json.loads(json.dumps(good))
            mutate(bad)
            with pytest.raises(ValueError, match=msg):
                ld.load_state_dict(bad)
            assert ld.state_dict() == before
        for key in ("names", "weights", "seed", "worker_rank", "world_size", "exhaustion", "call_index", "batches", "tokens", "families", "manifest_sha256"):
            bad = {k: v for k, v in good.items() if k != key}
            with pytest.raises(ValueError, match="missing key"):
                ld.load_state_dict(bad)
        assert ld.state_dict() == before


def test_weights_are_compared_after_normalizing(tmp_path):
    with _mixed(tmp_path, tag="w", weights=(2.0, 1.0, 1.0)) as a:
        _stream(a, 4)
        state = a.state_dict()
    with _mixed(tmp_path, tag="w", weights=(4.0, 2.0, 2.0)) as b:
        b.load_state_dict(state)  # same mix, different scale
        assert b.call_index == 4
    with _mixed(tmp_path, tag="w", weights=(2.0, 1.0, 2.0)) as c:
        with pytest.raises(ValueError, match="weights mismatch"):
            c.load_state_dict(state)


def test_exhaustion_policy_must_match_on_restore(tmp_path):
    with _mixed(tmp_path, tag="x", exhaustion="error") as a:
        _stream(a, 2)
        state = a.state_dict()
    with _mixed(tmp_path, tag="x", exhaustion="wrap") as b:
        with pytest.raises(ValueError, match="exhaustion mismatch"):
            b.load_state_dict(state)


def test_families_must_serve_the_same_sidecar_set(tmp_path):
    p0, p1 = tmp_path / "sc0.bin", tmp_path / "sc1.bin"
    _write_family(p0, 0, NEED * 20)
    _write_family(p1, 1, NEED * 20)
    side = tmp_path / "sc0.mask"
    side.write_bytes(bytes(p0.stat().st_size // 2))  # one byte per uint16 token
    with_side = _loader(p0, sidecars={"mask": SidecarSpec((side,))})
    without = _loader(p1)
    with pytest.raises(ValueError, match="sidecars"):
        MixedFamilyLoader([FamilyMember("a", with_side, 1.0, TOK), FamilyMember("b", without, 1.0, TOK)], seed=0)
    assert with_side._mmaps is None and without._mmaps is None  # both loaders were closed


def test_split_budget_by_weight_is_exact_and_proportional():
    split = train_lm.split_budget_by_weight
    assert split(10, [1, 1, 1]) == [4, 3, 3]
    assert sum(split(10, [1, 1, 1])) == 10
    assert split(5, [2, 1]) == [3, 2]
    assert split(32, [0.7, 0.2, 0.1]) == [22, 7, 3]
    for total in range(0, 40):
        for ws in ([1, 1], [5, 1], [1, 1, 1], [100, 1, 1], [3, 2, 1, 1]):
            got = split(total, ws)
            assert sum(got) == total, (total, ws, got)
            if total >= len(ws):
                assert min(got) >= 1, (total, ws, got)
    assert split(2, [5, 1, 1]) == [2, 0, 0]  # fewer batches than families: plain largest remainder, no ceiling overshoot
    assert split(3, [100, 1, 1]) == [1, 1, 1]


def test_train_lm_refuses_data_families_on_more_than_one_rank(run_env):
    second = _second_family(run_env)
    with pytest.raises(ValueError, match="multi-rank family draw is not implemented"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "1", "--world-size", "2", "--worker-rank", "0"])


def test_train_lm_resume_is_refused_when_a_later_familys_manifest_changed(run_env):
    second = _second_family(run_env)
    argv = _families_arg(run_env, second) + ["--steps", "2", "--save-state-every", "0"]
    train_lm.main(argv)
    state_file = run_env["out"] / "training_state.pt"
    resume = argv + ["--resume-state", str(state_file)]
    train_lm.main(resume)  # control: unchanged families resume (nothing left to train, but the checks pass)
    # swap the SECOND family's val shard and re-pin its digest: the loader state pins train shards only
    m = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    vpath = second / m["shards"]["val"]["filename"]
    arr = np.fromfile(vpath, dtype="<u2")
    arr[5:50] = arr[5:50][::-1]
    arr.tofile(vpath)
    m["shards"]["val"]["sha256"] = _sha(vpath)
    (second / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match=r"data_order\.families.*manifest_sha256"):
        train_lm.main(resume)
    # the run-config check is waivable; the loader's own check then still refuses nothing (waived together)
    train_lm.main(resume + ["--allow-resume-mismatch"])


def test_source_hashes_include_family_mix_only_for_data_families(run_env):
    default_keys = set(train_lm.collect_source_hashes())
    assert "family_mix.py" not in default_keys
    with_fam = train_lm.collect_source_hashes(data_families=True)
    assert set(with_fam) == default_keys | {"family_mix.py", "family_overfit.py"}
    assert with_fam["family_mix.py"] == _sha(Path(train_lm.__file__).resolve().parent / "family_mix.py")
    assert with_fam["family_overfit.py"] == _sha(Path(train_lm.__file__).resolve().parent / "family_overfit.py")
    plain = train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0"))
    assert "family_mix.py" not in plain["source_sha256"]
    mixed = train_lm.main(_families_arg(run_env, _second_family(run_env)) + ["--steps", "1", "--save-state-every", "0", "--new-run"])
    assert mixed["source_sha256"]["family_mix.py"] == with_fam["family_mix.py"]
    assert mixed["source_sha256"]["family_overfit.py"] == with_fam["family_overfit.py"]


def test_validation_is_split_by_weight_and_reported_per_family(run_env, monkeypatch):
    second = _second_family(run_env)
    seen: list[dict] = []
    orig = train_lm.evaluate_val_families

    def spy(model, groups, device, **kw):
        res = orig(model, groups, device, **kw)
        seen.append({"groups": [(n, w, len(b)) for n, w, b in groups], "res": res})
        return res

    monkeypatch.setattr(train_lm, "evaluate_val_families", spy)
    train_lm.main(_families_arg(run_env, second, 2.0, 1.0) + ["--steps", "1", "--save-state-every", "0", "--val-batches", "5"])
    assert seen and seen[0]["groups"] == [("alpha", 2.0, 3), ("beta", 1.0, 2)]  # largest remainder: 5 = 3 + 2, not ceil(5/2) * 2
    res = seen[0]["res"]
    assert res["val_batches"] == 5
    per = res["family_val_loss"]
    assert set(per) == {"alpha", "beta"}
    want = (2.0 * per["alpha"]["val_loss"] + 1.0 * per["beta"]["val_loss"]) / 3.0
    assert abs(res["val_loss"] - want) < 2e-4  # the headline is the weighted total of the per-family losses
    # a family with weight so small it would round to zero still gets one batch
    seen.clear()
    train_lm.main(_families_arg(run_env, second, 50.0, 1.0) + ["--steps", "1", "--save-state-every", "0", "--val-batches", "4", "--new-run"])
    assert [g[2] for g in seen[0]["groups"]] == [3, 1]


def test_default_path_evaluation_has_no_family_keys(run_env):
    metrics = train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0"))
    assert not any("family" in json.dumps(h) for h in metrics.get("history", []))


def test_step_loss_is_normalized_by_supervised_tokens_with_data_families(run_env, monkeypatch):
    """Two micro-batches with different supervised counts: the step loss is the token-weighted mean, not the plain mean."""
    second = _second_family(run_env)
    weights: list[float] = []
    orig_next = MixedFamilyLoader.next_batch
    calls = {"n": 0}

    def masked_next(self, device):
        x, y = orig_next(self, device)[:2]
        if calls["n"] % 2 == 0:  # the first micro-batch of every step supervises only half of its rows
            y = y.clone()
            y[0, :] = -100
        calls["n"] += 1
        weights.append(float((y[:, 1:] != -100).sum()) / float(y.shape[0] * (y.shape[1] - 1)))
        return x, y

    monkeypatch.setattr(MixedFamilyLoader, "next_batch", masked_next)
    consts = {"n": 0}
    orig_fwd = train_lm.OrreryForCausalLM.forward

    def fwd(self, *a, **k):
        out = orig_fwd(self, *a, **k)
        if self.training:
            consts["n"] += 1
            value = 4.0 if consts["n"] % 2 == 1 else 1.0
            out.loss = out.loss * 0.0 + value
            if getattr(out, "ce_loss", None) is not None:
                out.ce_loss = out.loss
        return out

    monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", fwd)
    train_lm.main(_families_arg(run_env, second) + ["--steps", "1", "--grad-accum", "2", "--save-state-every", "0"])
    w1, w2 = weights[0], weights[1]
    assert w1 < w2
    want = (4.0 * w1 + 1.0 * w2) / (w1 + w2)
    rec = [json.loads(l) for l in (run_env["out"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    train_rec = next(r for r in rec if r.get("event") == "train")
    assert abs(train_rec["loss"] - want) < 1e-4, (train_rec["loss"], want)
    assert abs(train_rec["loss"] - 2.5) > 0.1  # not the average of the per-micro-batch means


# ---- mutation-targeted train_lm-level checks


def test_train_lm_checks_the_document_opener_itself_before_building_loaders(run_env):
    second = _second_family(run_env)
    _reframe_file_sep(second)
    # the message of train_lm's own comparison (the loader's later check words it differently)
    with pytest.raises(ValueError, match="families must share one document-start token"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "2", "--doc-shuffle"])


def test_preflight_budget_uses_the_scarcest_family_not_summed_cursors(run_env):
    second = _second_family(run_env)
    args = train_lm.build_arg_parser().parse_args(_families_arg(run_env, second))
    loaders = []
    try:
        for d, w in ((run_env["data"], 2.0), (second, 1.0)):
            man = train_lm.verify_manifest(d, tokenizer_dir=run_env["tok"])
            loaders.append(FamilyMember(d.name, train_lm._build_train_loader(args, _FakeTok(), None, torch.device("cpu"), d, man, allow_epochs=False), w))
        mixed = MixedFamilyLoader(loaders, seed=0)
        estimate, summed = mixed.unread_tokens_estimate(), mixed.shard_len - mixed.cursor
        mixed.close()
    except BaseException:
        for m in loaders:
            m.loader.close()
        raise
    per_step = args.batch_size * args.seq_len * args.grad_accum
    assert estimate < summed
    steps = ((estimate + summed) // 2) // per_step  # fits the summed data, not the scarcest family at its share
    assert estimate < steps * per_step < summed
    with pytest.raises(ValueError, match="unread.*scarcest family"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", str(steps), "--save-state-every", "0"])


def test_midtrain_structured_families_need_the_loss_mask_sidecar(run_env):
    second = _second_family(run_env)
    for d in (run_env["data"], second):
        mp = d / "manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m["kind"] = "midtrain-structured"
        mp.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="loss-mask sidecar"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "1", "--save-state-every", "0"])


def test_interrupted_run_with_grad_accum_resumes_to_the_same_batches_across_an_epoch_wrap(run_env, monkeypatch):
    """grad_accum 3, a small second family that wraps: stop mid-step, resume, and the batch sequence equals a straight run."""

    def _h(t):
        return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()[:16]

    holder: dict = {"log": []}
    orig = MixedFamilyLoader.next_batch

    def recording(self, device):
        ci = self.call_index
        out = orig(self, device)
        holder["log"].append((ci, self.family_for_call(ci), _h(out[0]), _h(out[1])))
        return out

    monkeypatch.setattr(MixedFamilyLoader, "next_batch", recording)
    out = run_env["tmp"] / "data_small"
    prepare_shards(out_dir=out, tokenizer_dir=run_env["tok"], dataset="synthetic/unit-test-b", config="v1",
                   skip_tokenizer_docs=0, val_docs=20, train_tokens=600, dataset_iter=_prose_docs(240, with_marker=False)[::-1])
    steps, accum, cut = 40, 3, 30
    common = ["--grad-accum", str(accum), "--family-exhaustion", "wrap", "--steps", str(steps), "--save-state-every", "100"]

    def argv(out_dir):
        a = _families_arg(run_env, out, 1.0, 1.0) + common
        a[a.index("--out") + 1] = str(out_dir)
        return a

    straight_metrics = train_lm.main(argv(run_env["tmp"] / "out_straight"))
    straight = list(holder["log"])
    assert len(straight) == steps * accum and straight_metrics["epoch"] > 0
    holder["log"] = []
    n_fwd = {"n": 0}
    orig_fwd = train_lm.OrreryForCausalLM.forward

    def fwd(self, *a, **k):
        if self.training:
            n_fwd["n"] += 1
            if n_fwd["n"] == cut * accum + 2:  # second micro-batch of step cut + 1
                raise KeyboardInterrupt
        return orig_fwd(self, *a, **k)

    monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", fwd)
    out2 = run_env["tmp"] / "out_cut"
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(argv(out2))
    head = list(holder["log"])
    state = load_state_file(out2 / "training_state.pt")
    assert state["step"] == cut and state["loader_state_dict"]["call_index"] == cut * accum
    assert any(f["epoch"] > 0 for f in state["loader_state_dict"]["families"].values()), "the cut must come after a wrap"
    holder["log"] = []
    monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", orig_fwd)
    train_lm.main(argv(out2) + ["--resume-state", str(out2 / "training_state.pt")])
    assert head[: cut * accum] + holder["log"] == straight


def test_shard_only_flag_error_names_both_data_sources():
    args = train_lm.build_arg_parser().parse_args(["--randomize-data-order"])
    with pytest.raises(ValueError, match="--data-dir or --data-families"):
        train_lm._validate_run_args(args)


# ====================================================================================== review fixes (F2 round 3)


def _read_train_records(run_env) -> list[dict]:
    return [json.loads(l) for l in (run_env["out"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def _capture_step(monkeypatch, masks):
    """Record every micro-batch (after masking), a pre-step copy of the model and the first step's pre-clip gradients.

    ``masks[k]`` is ``"half"`` (row 0 unsupervised), ``"all"`` (nothing supervised), ``"prefix"`` (the first 8 positions
    of every row unsupervised, as a loss-mask sidecar would) or ``None`` for micro-batch ``k``.
    """
    import copy

    rec: dict = {"xy": [], "snap": None, "model": None, "grads": None}
    orig_next = MixedFamilyLoader.next_batch
    count = {"n": 0}

    def masked_next(self, device):
        x, y = orig_next(self, device)[:2]
        mode = masks[count["n"]] if count["n"] < len(masks) else None
        count["n"] += 1
        y = y.clone()
        if mode == "half":
            y[0, :] = -100
        elif mode == "all":
            y[:, :] = -100
        elif mode == "prefix":
            y[:, :8] = -100
        rec["xy"].append((x.clone(), y.clone()))
        return x, y

    monkeypatch.setattr(MixedFamilyLoader, "next_batch", masked_next)
    orig_fwd = train_lm.OrreryForCausalLM.forward

    def fwd(self, *a, **k):
        if self.training and rec["snap"] is None:
            rec["snap"] = copy.deepcopy(self)
            rec["model"] = self
        return orig_fwd(self, *a, **k)

    monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", fwd)
    orig_clip = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm, *a, **k):
        params = list(params)
        if rec["grads"] is None:
            ids = {id(p): n for n, p in rec["model"].named_parameters()}
            rec["grads"] = {ids[id(p)]: p.grad.detach().clone() for p in params if p.grad is not None}
        return orig_clip(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    return rec


def _one_big_backward(rec, accum, mu_coef=0.0):
    """The reference: a single forward/backward over the concatenated micro-batches (CE = supervised-token-weighted mean)."""
    ref = rec["snap"]
    ref.zero_grad(set_to_none=True)
    xs = torch.cat([x for x, _ in rec["xy"][:accum]])
    ys = torch.cat([y for _, y in rec["xy"][:accum]])
    out = ref(input_ids=xs, labels=ys)
    loss = out.loss
    mu_value = 0.0
    if mu_coef > 0.0:
        from orrery.optim_extras import mu_loss

        mu_term = mu_loss(ref.get_input_embeddings().weight, mu_coef)
        mu_value = float(mu_term)
        loss = loss + mu_term
    loss.backward()
    return float(out.loss), mu_value, {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}


@pytest.mark.parametrize(
    "mu_coef, masks",
    [(0.0, [None, "half", "all"]), (500.0, [None, "half", "all"]), (0.0, ["prefix", "half", None])],
    ids=["plain", "mu_loss", "prefix_mask"],
)
def test_family_step_gradient_and_logged_losses_equal_one_big_batch(run_env, monkeypatch, mu_coef, masks):
    """grad_accum 3 with a full, a half-masked and a fully masked micro-batch.

    The accumulated, normalized gradient must equal one backward over the concatenated batch (kills an un-normalized
    gradient), the logged ``ce_loss`` must be the normalized pure CE (kills an un-normalized or overwritten ce), and the
    mu term must enter once per step, not once per micro-batch divided by ``grad_accum``.
    """
    second = _second_family(run_env)
    rec = _capture_step(monkeypatch, masks)
    extra = ["--mu-loss-coef", str(mu_coef)] if mu_coef else []
    train_lm.main(_families_arg(run_env, second) + ["--steps", "1", "--grad-accum", "3", "--save-state-every", "0", *extra])
    train = next(r for r in _read_train_records(run_env) if r.get("event") == "train")
    ref_ce, ref_mu, ref_grads = _one_big_backward(rec, 3, mu_coef)
    got = rec["grads"]
    assert got and set(got) == set(ref_grads), "the step's gradients were not captured"
    max_ref = max(float(g.abs().max()) for g in ref_grads.values())
    assert max_ref > 0.0
    for name, g in got.items():
        diff = float((g - ref_grads[name]).abs().max())
        assert diff <= 1e-5 * max(max_ref, 1.0), (name, diff, max_ref)
    assert abs(train["ce_loss"] - ref_ce) < 2e-4, (train["ce_loss"], ref_ce)  # the pure CE, normalized
    assert abs(train["loss"] - (ref_ce + ref_mu)) < 2e-4, (train["loss"], ref_ce, ref_mu)
    assert abs((train["loss"] - train["ce_loss"]) - ref_mu) < 2e-4  # ce is kept apart from the mu term in the loss
    if mu_coef:
        assert ref_mu > 1e-3  # the case is only meaningful when the mu term is visible


def test_val_tokens_budget_is_split_by_weight_over_families(run_env, monkeypatch):
    second = _second_family(run_env)
    seen: list[list[tuple[str, int]]] = []
    orig = train_lm.evaluate_val_families

    def spy(model, groups, device, **kw):
        seen.append([(n, sum(int(b.shape[0]) for b in batches)) for n, _w, batches in groups])
        return orig(model, groups, device, **kw)

    monkeypatch.setattr(train_lm, "evaluate_val_families", spy)
    val_tokens = 9 * 16  # nine sequences of --seq-len 16, no --val-batches
    train_lm.main(_families_arg(run_env, second, 2.0, 1.0) + ["--steps", "1", "--save-state-every", "0", "--val-tokens", str(val_tokens)])
    assert seen[0] == [("alpha", 6), ("beta", 3)]  # proportional to the weights and summing to the whole budget
    seen.clear()
    train_lm.main(_families_arg(run_env, second, 50.0, 1.0) + ["--steps", "1", "--save-state-every", "0", "--val-tokens", str(val_tokens), "--new-run"])
    assert seen[0] == [("alpha", 8), ("beta", 1)]  # a light family keeps at least one sequence
    assert sum(n for _f, n in seen[0]) == 9


def test_each_family_is_validated_on_its_own_val_shard(run_env, monkeypatch):
    from orrery.data_pipeline import load_val_batches

    second = _second_family(run_env)
    seen: list[list[tuple[str, list[torch.Tensor]]]] = []
    orig = train_lm.evaluate_val_families

    def spy(model, groups, device, **kw):
        seen.append([(n, [b.clone() for b in batches]) for n, _w, batches in groups])
        return orig(model, groups, device, **kw)

    monkeypatch.setattr(train_lm, "evaluate_val_families", spy)
    train_lm.main(_families_arg(run_env, second, 2.0, 1.0) + ["--steps", "1", "--save-state-every", "0", "--val-batches", "5"])
    budgets = {"alpha": 3, "beta": 2}
    wanted = {}
    for name, fam_dir in (("alpha", run_env["data"]), ("beta", second)):
        manifest = json.loads((fam_dir / "manifest.json").read_text(encoding="utf-8"))
        wanted[name] = load_val_batches(fam_dir / manifest["shards"]["val"]["filename"], seq_len=16, batch_size=2, max_batches=budgets[name])
    groups = dict(seen[0])
    assert set(groups) == {"alpha", "beta"}
    for name, batches in groups.items():
        assert len(batches) == len(wanted[name])
        assert all(torch.equal(a, b) for a, b in zip(batches, wanted[name])), name
    # the two shards really differ, so "every family scored on family 0's shard" cannot pass
    assert not torch.equal(wanted["alpha"][0], wanted["beta"][0])


def test_data_families_refuse_the_world_size_environment_variable(run_env, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="multi-rank family draw is not implemented"):
        train_lm.main(_families_arg(run_env, _second_family(run_env)) + ["--steps", "1", "--world-size", "1"])


def test_doc_shuffle_needs_the_doc_start_id_in_every_familys_first_shard(run_env):
    second = _second_family(run_env)
    mpath = second / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for info in [manifest["shards"]["val"], manifest["shards"]["train"]]:
        path = second / info["filename"]
        toks = np.fromfile(path, dtype="<u2")
        toks[toks == BOS] = 7  # the manifest still says <bos> opens documents, but the shards never contain it
        toks.tofile(path)
        info["sha256"] = _sha(path)
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=r"document-start id .* does not occur"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "1", "--doc-shuffle", "--save-state-every", "0"])


def test_data_order_records_normalized_weights_so_scaled_mixes_resume(run_env):
    second = _second_family(run_env)
    base = ["--steps", "2", "--save-state-every", "0"]
    train_lm.main(_families_arg(run_env, second, 2.0, 1.0) + base)
    state_file = run_env["out"] / "training_state.pt"
    recorded = load_state_file(state_file)["extra"]["run_config"]["data_order"]["families"]
    assert [f["weight"] for f in recorded] == [pytest.approx(2.0 / 3.0), pytest.approx(1.0 / 3.0)]
    # the same mix written as [4, 2] resumes (data_order and the loader both compare after normalizing)
    train_lm.main(_families_arg(run_env, second, 4.0, 2.0) + base + ["--resume-state", str(state_file)])
    # a different ratio is refused
    with pytest.raises(ValueError, match="data_order"):
        train_lm.main(_families_arg(run_env, second, 3.0, 1.0) + base + ["--resume-state", str(state_file)])


def test_non_list_manifest_digests_in_a_loader_state_are_a_value_error(tmp_path):
    with _members_with_sha(tmp_path, ["a" * 64, "b" * 64], tag="nl") as a:
        _stream(a, 2)
        state = a.state_dict()
    with _members_with_sha(tmp_path, ["a" * 64, "b" * 64], tag="nl") as b:
        for bad in (5, "ab", None, {"x": 1}):
            broken = dict(state)
            broken["manifest_sha256"] = bad
            with pytest.raises(ValueError, match="manifest_sha256"):
                b.load_state_dict(broken)


def test_family_validation_total_uses_unrounded_losses(monkeypatch):
    # per-family values as reported (rounded to 4 places) and as measured; the weighted total must come from the measured ones:
    # (3 * 1.000049 + 1.00014) / 4 = 1.0000718 -> 1.0001, whereas the rounded pair would give (3 * 1.0 + 1.0001) / 4 -> 1.0
    calls = iter([{"val_loss": 1.0, "_raw_val_loss": 1.000049, "val_ppl": 1.0, "val_batches": 1, "val_tokens": 4, "val_packed_doc_mask": False},
                  {"val_loss": 1.0001, "_raw_val_loss": 1.00014, "val_ppl": 1.0, "val_batches": 1, "val_tokens": 4, "val_packed_doc_mask": False}])
    monkeypatch.setattr(train_lm, "evaluate_val", lambda model, batches, device, **kw: next(calls))
    res = train_lm.evaluate_val_families(None, [("a", 3.0, [torch.zeros(1, 4)]), ("b", 1.0, [torch.zeros(1, 4)])], torch.device("cpu"))
    assert res["val_loss"] == 1.0001
    assert "_raw_val_loss" not in json.dumps(res)


# ====================================================================================== device regression (F2 round 4)


def test_scale_grads_by_device_never_multiplies_off_device_grads_by_the_device_tensor(monkeypatch):
    """The CPU Engram table's gradient must be scaled with a host float, never with the training device's tensor.

    CUDA is not available here, so ``meta`` plays the part of the off-device (CPU table) gradient and the CPU
    plays the training device. A cross-device multiply raises, as it does on CUDA.
    """
    inv_t = torch.tensor(0.25)
    on_a, on_b = torch.full((3,), 8.0), torch.full((2, 2), 4.0)
    off = torch.empty(5, device="meta")
    seen: list[list[torch.device]] = []
    orig = torch._foreach_mul_

    def checked(tensors, scalar):
        devs = [t.device for t in tensors]
        seen.append(devs)
        if isinstance(scalar, torch.Tensor) and any(d != scalar.device for d in devs):
            raise RuntimeError("Expected all tensors to be on the same device")
        return orig(tensors, scalar)

    monkeypatch.setattr(torch, "_foreach_mul_", checked)
    pending = train_lm._scale_grads_by_device([on_a, off, on_b], inv_t)
    assert pending == [off] and pending[0] is off
    assert torch.equal(on_a, torch.full((3,), 2.0)) and torch.equal(on_b, torch.ones(2, 2))
    assert seen == [[torch.device("cpu"), torch.device("cpu")]]  # only on-device grads reached the foreach op
    # With the host float the off-device gradient is scaled too, and nothing stays pending.
    off_real = torch.ones(4)
    off_view = off_real  # a CPU tensor standing in for the table; the "training device" is meta
    inv_meta = torch.empty((), device="meta")
    assert train_lm._scale_grads_by_device([off_view], inv_meta, 0.5) == []
    assert torch.equal(off_real, torch.full((4,), 0.5))
    assert train_lm._scale_grads_by_device([], inv_t) == []


def _force_table_grad_pending(monkeypatch, rec, calls):
    """Make the CPU Engram table's gradient go through the host-float path on a CPU-only run.

    The first call (no host float) leaves the table gradient pending, as a CUDA run does. The second call (with the
    host float) is made against an off-device stand-in for the inverse-weight tensor (``meta``), so the table gradient
    counts as off-device and ``_scale_grads_by_device`` must use ``host_inv_weight``. ``calls`` collects the host float
    (``None`` for the first call).
    """
    orig_scale = train_lm._scale_grads_by_device

    def forced(grads, inv_t, host=None):
        table_grad = rec["model"].model.engram.table.weight.grad
        calls.append(host)
        if host is None:
            rest = [g for g in grads if g is not table_grad]
            orig_scale(rest, inv_t)
            return [table_grad]
        return orig_scale(grads, torch.empty((), device="meta"), host)

    monkeypatch.setattr(train_lm, "_scale_grads_by_device", forced)


@pytest.mark.parametrize("combine", [False, True], ids=["plain_stats", "combine_step_stats"])
def _force_table_grad_pending(monkeypatch, rec, calls):
    """Make the CPU Engram table's gradient go through the host-float path on a CPU-only run.

    The first call (no host float) leaves the table gradient pending, as a CUDA run does. The second call (with the
    host float) is made against an off-device stand-in for the inverse-weight tensor (``meta``), so the table gradient
    counts as off-device and ``_scale_grads_by_device`` must use ``host_inv_weight``. ``calls`` collects the host float
    (``None`` for the first call).
    """
    orig_scale = train_lm._scale_grads_by_device

    def forced(grads, inv_t, host=None):
        table_grad = rec["model"].model.engram.table.weight.grad
        calls.append(host)
        if host is None:
            rest = [g for g in grads if g is not table_grad]
            orig_scale(rest, inv_t)
            return [table_grad]
        return orig_scale(grads, torch.empty((), device="meta"), host)

    monkeypatch.setattr(train_lm, "_scale_grads_by_device", forced)


@pytest.mark.parametrize("combine", [False, True], ids=["plain_stats", "combine_step_stats"])
@pytest.mark.parametrize("force_host_path", [False, True], ids=["native", "forced_host_scale"])
def test_family_step_engram_cpu_table_gradient_equals_one_big_batch(run_env, monkeypatch, force_host_path, combine):
    """Engram preset with a CPU table: its gradient is normalized like the core gradients (grad_accum 3, full /
    half-masked / fully masked micro-batches). In ``forced_host_scale`` the table gradient is left pending and its
    second scaling call gets an off-device (``meta``) stand-in for the inverse-weight tensor, so the CPU table
    gradient is scaled with the host float carried in the per-step transfer (what a CUDA run does); that float must
    equal 1 / (sum of the micro-batch weights)."""
    from orrery.tests.test_training_fixes import MICRO_PRESET

    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(MICRO_PRESET, engram_num_buckets=64, engram_dim=48, engram_num_heads=4))
    second = _second_family(run_env)
    rec = _capture_step(monkeypatch, [None, "half", "all"])
    seen: dict = {}
    orig_finite = train_lm.engram_cpu_grads_finite

    def spy_finite(model):
        if "grad" not in seen:
            table = rec["model"].model.engram.table.weight
            seen["grad"] = table.grad.detach().clone()
        return orig_finite(model)

    monkeypatch.setattr(train_lm, "engram_cpu_grads_finite", spy_finite)
    calls: list = []
    if force_host_path:
        _force_table_grad_pending(monkeypatch, rec, calls)
    extra = ["--combine-step-stats"] if combine else []
    train_lm.main(_families_arg(run_env, second) + ["--steps", "1", "--grad-accum", "3", "--save-state-every", "0", "--engram-mode", "cpu"] + extra)
    if force_host_path:
        assert len(calls) == 2 and calls[0] is None and isinstance(calls[1], float)
        weights = [float((y[:, 1:] != -100).sum()) / float(y.shape[0] * (y.shape[1] - 1)) for _, y in rec["xy"][:3]]
        assert weights[0] == 1.0 and weights[2] == 0.0 and 0.0 < weights[1] < 1.0
        assert calls[1] == pytest.approx(1.0 / sum(weights), rel=1e-6)
        assert calls[1] == pytest.approx(2.0 / 3.0, rel=1e-3)
    _ref_ce, _ref_mu, _ = _one_big_backward(rec, 3)
    ref_table = rec["snap"].model.engram.table.weight.grad
    got = seen["grad"]
    assert float(ref_table.abs().max()) > 0.0
    assert torch.allclose(got, ref_table, rtol=1e-5, atol=1e-5 * float(ref_table.abs().max()))


@pytest.mark.parametrize("combine", [False, True], ids=["plain_stats", "combine_step_stats"])
@pytest.mark.parametrize("force_pending", [False, True], ids=["nothing_pending", "table_grad_pending"])
def test_family_step_makes_one_host_transfer_per_optimizer_step(run_env, monkeypatch, force_pending, combine):
    """With --data-families and a CPU Engram table there is exactly one device-to-host transfer per optimizer step
    in the clip-to-optimizer region, whether or not gradients are pending (no extra sync to scale them)."""
    from orrery.tests.test_training_fixes import MICRO_PRESET

    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(MICRO_PRESET, engram_num_buckets=64, engram_dim=48, engram_num_heads=4))
    second = _second_family(run_env)
    rec = _capture_step(monkeypatch, [None, "half", "all"])
    if force_pending:
        _force_table_grad_pending(monkeypatch, rec, [])
    src = Path(train_lm.__file__).read_text(encoding="utf-8").splitlines()
    first = next(i for i, line in enumerate(src, 1) if "Clip first (on the device, no sync)" in line)
    last = next(i for i, line in enumerate(src, 1) if line.strip() == "in_optimizer_step = True")
    guard_file = str(Path(train_lm.__file__))
    transfers: list[int] = []

    def counting(name):
        orig = getattr(torch.Tensor, name)

        def wrapper(self, *a, **k):
            frame = sys._getframe(1)
            if frame.f_code.co_filename == guard_file and first <= frame.f_lineno <= last:
                transfers.append(frame.f_lineno)
            return orig(self, *a, **k)

        monkeypatch.setattr(torch.Tensor, name, wrapper)

    for name in ("item", "tolist", "__float__"):
        counting(name)
    extra = ["--combine-step-stats"] if combine else []
    train_lm.main(_families_arg(run_env, second) + ["--steps", "2", "--grad-accum", "3", "--save-state-every", "0", "--save-every-minutes", "0", "--engram-mode", "cpu"] + extra)
    assert len(transfers) == 2, f"expected exactly one host transfer per optimizer step, saw lines {transfers}"


def test_a_pending_gradient_of_a_clipped_parameter_is_refused(run_env, monkeypatch):
    """Pending (off-device) gradients are scaled after the clip, so a clipped parameter among them must be refused."""
    second = _second_family(run_env)
    orig_scale = train_lm._scale_grads_by_device

    def everything_pending(grads, inv_t, host=None):
        if host is None:  # a clipped CPU-resident parameter's gradient wrongly reported as off-device
            return list(grads)
        return orig_scale(grads, inv_t, host)

    monkeypatch.setattr(train_lm, "_scale_grads_by_device", everything_pending)
    with pytest.raises(RuntimeError, match="skip the gradient clip"):
        train_lm.main(_families_arg(run_env, second) + ["--steps", "1", "--grad-accum", "3", "--save-state-every", "0"])
