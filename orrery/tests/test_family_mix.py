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
from orrery.family_mix import (  # noqa: E402
    FamilyMember,
    MixedFamilyLoader,
    check_same_tokenizer,
    parse_family_specs,
)
from orrery.tests.test_training_fixes import _prose_docs, run_env  # noqa: E402,F401

BOS = 1
SEQ = 16
BATCH = 2
NEED = SEQ * BATCH
TOK = "t" * 64  # a stand-in tokenizer digest for the unit-level members


FILE_SEP = 399  # the v5 document opener: every family shard is framed <|file_sep|> body <eos>
EOS = 2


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
    spec = [{"name": "a", "manifest": str(tmp_path / "a"), "weight": 1.0}, {"name": "b", "manifest": str(tmp_path / "b"), "weight": bad}]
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
        ([{"name": "a", "manifest": "m", "weight": 1}] * 2, "twice"),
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
    assert state["extra"]["run_config"]["data_order"]["families"] == [{"name": "alpha", "weight": 2.0}, {"name": "beta", "weight": 1.0}]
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
