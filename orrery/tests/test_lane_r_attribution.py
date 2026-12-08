"""Tests for T8 (Lane R): train_lm calls v5 write_attribution, ships LICENSE + NOTICE.md,
records family/source attribution in metrics, and renders a model card that never reads as plain MIT."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
FACTORY = ROOT / "orrery-zero" / "factory"
for _p in (str(ROOT), str(FACTORY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import orrery.push_to_hf as push_to_hf  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.release_notice import NOTICE_SCHEMA, check_notice_structure  # noqa: E402
from orrery.tests.test_training_fixes import MICRO_PRESET  # noqa: E402
from v5 import attribution as v5_attr  # noqa: E402
from v5 import shard_writer as sw  # noqa: E402

GATE = "b" * 64
REV_WIKI = "1" * 40
REV_PD = "2" * 40
WIKI_SRC = {
    "name": "wiki_src",
    "dataset_id": "org/wiki-dump",
    "revision": REV_WIKI,
    "family": "wiki",
    "provenance": "human",
    "licence": None,
    "licence_field": "metadata.license",
    "licence_url": "https://huggingface.co/datasets/org/wiki-dump",
    "attribution_text": "Text from Wiki contributors.",
}
PD_SRC = {
    "name": "books_src",
    "dataset_id": "org/books-pd",
    "revision": REV_PD,
    "family": "books_pd",
    "provenance": "human",
    "licence": "Public Domain",
    "licence_url": "https://creativecommons.org/publicdomain/mark/1.0/",
    "attribution_text": "Public domain books.",
}
SA_LABEL = "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    monkeypatch.setattr(sw, "_free_bytes", lambda _p: 1 << 50)
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(MICRO_PRESET))


@pytest.fixture(scope="module")
def v5_tok(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tok_v5_laner")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        min_frequency=2,
        special_tokens=list(formats.SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(
        [f"The quick brown fox {i} explains algorithms and physics clearly.\n" for i in range(250)],
        trainer=trainer,
    )
    tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    tok.save(str(d / "tokenizer.json"))
    PreTrainedTokenizerFast(
        tokenizer_file=str(d / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(d)
    return d, PreTrainedTokenizerFast.from_pretrained(str(d), local_files_only=True)


def _build_v5_family(root: Path, v5_tok, family: str, source: dict, licence: str, *, n: int = 80, prefix: str = "d") -> Path:
    tok_dir, tok = v5_tok
    docs = [
        {
            "doc_id": f"{prefix}/{i}",
            "text": f"Article {i} from {source['name']}: the quick brown fox {i} explains algorithms and physics clearly.\n" * 4,
            "source_id": source["name"],
            "licence": licence,
            "family": family,
            "url": f"https://example.org/{prefix}/{i}",
        }
        for i in range(n)
    ]
    fam_dir = root / family
    with sw.FamilyShardWriter(
        fam_dir, tok, tok_dir, family, sources=[source], gate_config_sha256=GATE, shard_tokens=800, val_frac=0.2
    ) as w:
        bodies = sw.encode_bodies(tok, family, [(None, d["text"]) for d in docs])
        for b, d in zip(bodies, docs):
            w.add_document(b, d)
        w.close()
    return sw.current_generation(fam_dir)


def _release_dir(out: Path) -> Path:
    dirs = [p for p in out.iterdir() if p.is_dir() and p.name.startswith("orrery-")]
    assert len(dirs) == 1, f"expected 1 release dir in {out}, got {dirs}"
    return dirs[0]


def _card_metrics(**over) -> dict:
    base = {
        "preset": "micro",
        "device": "CPU",
        "tokens_seen": 1024,
        "steps_completed": 2,
        "wall_seconds": 1.0,
        "session_tokens": 1024,
        "resumed_from_step": 0,
        "run_parent": None,
        "param_summary": {"total_params": 1000, "core_vram_params": 1000, "effective_depth_layers": 2, "engram_table_params": 0},
        "optimizer": "adamw",
        "peak_vram_allocated_mb": None,
        "peak_vram_reserved_mb": None,
        "gpu_optimizer_state_mb": 0.0,
        "tokens_per_sec": 100.0,
        "warm_tokens_per_sec": 100.0,
        "unique_layers": 2,
        "final_val": {"val_loss": 2.0, "val_ppl": 7.39},
        "dataset": "orrery-v5/wiki",
        "dataset_config": "v5-family",
        "dataset_revision": None,
        "engram_mode": "off",
    }
    base.update(over)
    return base


def test_model_card_never_reads_as_plain_mit_and_states_weights_license_plus_notice():
    card = train_lm.build_model_card(_card_metrics(), {"trunk_layer_types": ["gqa"]}, samples=[])
    front = card.split("---")[1]
    assert "license: mit" not in front.lower()
    assert "license: other" in front
    assert "license_name:" in front and "notice" in front.lower()
    assert "NOTICE.md" in card and "LICENSE" in card
    assert "not plain mit" in card.lower() or "not** plain mit" in card.lower() or "plain mit" in card.lower()


def test_model_card_lists_all_data_families_with_upstream_ids_and_revisions():
    families = [
        {
            "family": "wiki",
            "weight": 0.7,
            "manifest_sha256": "a" * 64,
            "sources": [{"name": "wiki_src", "dataset_id": "org/wiki-dump", "revision": REV_WIKI}],
        },
        {
            "family": "books_pd",
            "weight": 0.3,
            "manifest_sha256": "b" * 64,
            "sources": [{"name": "books_src", "dataset_id": "org/books-pd", "revision": REV_PD}],
        },
    ]
    metrics = _card_metrics(
        data_families=families,
        attribution={
            "notice_file": "NOTICE.md",
            "notice_sha256": "9" * 64,
            "license_file": "LICENSE",
            "weights_license": "MIT",
            "schema": NOTICE_SCHEMA,
            "families": families,
        },
    )
    card = train_lm.build_model_card(metrics, {"trunk_layer_types": ["gqa"]}, samples=[])
    front = card.split("---")[1]
    assert "license: mit" not in front.lower()
    assert "- org/wiki-dump" in front and "- org/books-pd" in front
    for needle in ("wiki", "books_pd", "org/wiki-dump", REV_WIKI, "org/books-pd", REV_PD, "NOTICE.md", "LICENSE", "9" * 64):
        assert needle in card, needle


def test_train_lm_data_families_v5_calls_write_attribution_and_passes_release_gate(v5_tok, tmp_path, monkeypatch):
    tok_dir, _tok = v5_tok
    gen_wiki = _build_v5_family(tmp_path / "fams", v5_tok, "wiki", WIKI_SRC, SA_LABEL, prefix="w")
    gen_pd = _build_v5_family(tmp_path / "fams", v5_tok, "books_pd", PD_SRC, "Public Domain", prefix="b")
    empty_reg = tmp_path / "empty_reg"
    empty_reg.mkdir()

    spec_file = tmp_path / "families.json"
    spec_file.write_text(
        json.dumps([
            {"name": "wiki", "manifest": str(gen_wiki / "manifest.json"), "weight": 0.6},
            {"name": "books_pd", "manifest": str(gen_pd / "manifest.json"), "weight": 0.4},
        ]),
        encoding="utf-8",
    )

    called: list[tuple[list[str], str]] = []
    real_write = v5_attr.write_attribution

    def spy_write(manifest_paths, out_dir, **kwargs):
        called.append(([str(Path(p)) for p in manifest_paths], str(out_dir)))
        return real_write(manifest_paths, out_dir, **kwargs)

    monkeypatch.setattr(v5_attr, "write_attribution", spy_write)

    out = tmp_path / "run_out"
    metrics = train_lm.main([
        "--preset", "tiny",
        "--optimizer", "adamw",
        "--warmup", "1",
        "--data-families", str(spec_file),
        "--tokenizer-dir", str(tok_dir),
        "--allow-legacy-tokenizer",
        "--seq-len", "16",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps", "2",
        "--val-tokens", "128",
        "--eval-every", "0",
        "--save-state-every", "0",
        "--skip-samples",
        "--attribution-sources-dir", str(empty_reg),
        "--out", str(out),
    ])

    assert len(called) == 1, f"expected write_attribution to be called once, got {called}"
    rel = _release_dir(out)
    notice_path = rel / "NOTICE.md"
    license_path = rel / "LICENSE"
    assert notice_path.is_file() and license_path.is_file()
    notice_text = notice_path.read_text(encoding="utf-8")
    assert check_notice_structure(notice_text) == []
    assert push_to_hf.check_release_notice(rel) == ["NOTICE.md"]
    push_to_hf.check_model_card(rel)

    notice_sha = hashlib.sha256(notice_path.read_bytes()).hexdigest()
    saved_metrics = json.loads((rel / "training_metrics.json").read_text(encoding="utf-8"))
    for m in (metrics, saved_metrics):
        attr = m["attribution"]
        assert attr["notice_file"] == "NOTICE.md"
        assert attr["notice_sha256"] == notice_sha
        assert attr["license_file"] == "LICENSE"
        assert attr["weights_license"] == "MIT"
        assert attr["schema"] == NOTICE_SCHEMA
        fam_names = {f["family"] for f in attr["families"]}
        assert fam_names == {"wiki", "books_pd"}
        src_pairs = {(s["dataset_id"], s["revision"]) for f in attr["families"] for s in f["sources"]}
        assert src_pairs == {("org/wiki-dump", REV_WIKI), ("org/books-pd", REV_PD)}

    card = (rel / "README.md").read_text(encoding="utf-8")
    front = card.split("---")[1]
    assert "license: mit" not in front.lower()
    assert "- org/wiki-dump" in front and "- org/books-pd" in front
    for needle in ("wiki", "books_pd", "org/wiki-dump", REV_WIKI, "org/books-pd", REV_PD, "NOTICE.md", "LICENSE", notice_sha):
        assert needle in card, needle
    # Published artifacts carry no local temp path
    for fname in ("NOTICE.md", "README.md", "training_metrics.json"):
        assert str(tmp_path) not in (rel / fname).read_text(encoding="utf-8"), fname


def test_train_lm_attribution_overrides_and_mixed_v5_nonv5_fail_closed(v5_tok, tmp_path):
    from orrery.data_pipeline import prepare_shards

    tok_dir, _tok = v5_tok
    ccby_src = {**WIKI_SRC, "name": "ccby_src", "family": "papers", "dataset_id": "org/papers-ccby", "revision": "3" * 40}
    gen_ccby = _build_v5_family(tmp_path / "fams_ov", v5_tok, "papers", ccby_src, "CCBY", prefix="cc")
    empty_reg = tmp_path / "empty_reg_ov"
    empty_reg.mkdir()
    ov = tmp_path / "overrides.json"
    ov.write_text(json.dumps({"licence_urls": {"CCBY": "https://creativecommons.org/licenses/by/4.0/"}}), encoding="utf-8")

    # Without overrides, CCBY fails closed (no curated URL)
    out_fail = tmp_path / "run_ccby_fail"
    with pytest.raises(v5_attr.AttributionError, match="CCBY"):
        train_lm.main([
            "--preset", "tiny", "--optimizer", "adamw", "--warmup", "1",
            "--data-dir", str(gen_ccby), "--tokenizer-dir", str(tok_dir), "--allow-legacy-tokenizer",
            "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1", "--steps", "1",
            "--val-tokens", "128", "--eval-every", "0", "--save-state-every", "0", "--skip-samples",
            "--attribution-sources-dir", str(empty_reg), "--out", str(out_fail),
        ])
    assert [p for p in out_fail.iterdir() if p.is_dir() and p.name.startswith("orrery-")] == []

    # With --attribution-overrides, compilation succeeds and ships LICENSE + NOTICE.md
    out_ok = tmp_path / "run_ccby_ok"
    metrics = train_lm.main([
        "--preset", "tiny", "--optimizer", "adamw", "--warmup", "1",
        "--data-dir", str(gen_ccby), "--tokenizer-dir", str(tok_dir), "--allow-legacy-tokenizer",
        "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1", "--steps", "1",
        "--val-tokens", "128", "--eval-every", "0", "--save-state-every", "0", "--skip-samples",
        "--attribution-sources-dir", str(empty_reg), "--attribution-overrides", str(ov), "--out", str(out_ok),
    ])
    rel = _release_dir(out_ok)
    assert push_to_hf.check_release_notice(rel) == ["NOTICE.md"]
    assert "https://creativecommons.org/licenses/by/4.0/" in (rel / "NOTICE.md").read_text(encoding="utf-8")
    assert metrics["attribution"]["families"][0]["sources"][0]["dataset_id"] == "org/papers-ccby"

    # Mixed v5 + legacy non-v5 in --data-families must fail closed (no unattributed release published)
    legacy_dir = tmp_path / "legacy_fam"
    prepare_shards(
        out_dir=legacy_dir, tokenizer_dir=tok_dir, dataset="legacy/unattributed", config="v1",
        skip_tokenizer_docs=0, val_docs=10, train_tokens=400,
        dataset_iter=[{"text": f"Legacy doc {i} the quick brown fox.\n" * 4} for i in range(60)],
    )
    mixed_spec = tmp_path / "mixed_families.json"
    mixed_spec.write_text(
        json.dumps([
            {"name": "papers", "manifest": str(gen_ccby / "manifest.json"), "weight": 0.5},
            {"name": "legacy", "manifest": str(legacy_dir / "manifest.json"), "weight": 0.5},
        ]),
        encoding="utf-8",
    )
    out_mixed = tmp_path / "run_mixed_fail"
    with pytest.raises(v5_attr.AttributionError):
        train_lm.main([
            "--preset", "tiny", "--optimizer", "adamw", "--warmup", "1",
            "--data-families", str(mixed_spec), "--tokenizer-dir", str(tok_dir), "--allow-legacy-tokenizer",
            "--seq-len", "16", "--batch-size", "2", "--grad-accum", "1", "--steps", "1",
            "--val-tokens", "128", "--eval-every", "0", "--save-state-every", "0", "--skip-samples",
            "--attribution-sources-dir", str(empty_reg), "--attribution-overrides", str(ov), "--out", str(out_mixed),
        ])
    assert [p for p in out_mixed.iterdir() if p.is_dir() and p.name.startswith("orrery-")] == []


def test_train_lm_single_v5_data_dir_writes_notice_and_attribution(v5_tok, tmp_path):
    tok_dir, _tok = v5_tok
    gen_wiki = _build_v5_family(tmp_path / "fams_single", v5_tok, "wiki", WIKI_SRC, SA_LABEL, prefix="sw")
    empty_reg = tmp_path / "empty_reg_s"
    empty_reg.mkdir()
    out = tmp_path / "run_single"
    metrics = train_lm.main([
        "--preset", "tiny",
        "--optimizer", "adamw",
        "--warmup", "1",
        "--data-dir", str(gen_wiki),
        "--tokenizer-dir", str(tok_dir),
        "--allow-legacy-tokenizer",
        "--seq-len", "16",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps", "2",
        "--val-tokens", "128",
        "--eval-every", "0",
        "--save-state-every", "0",
        "--skip-samples",
        "--attribution-sources-dir", str(empty_reg),
        "--out", str(out),
    ])
    rel = _release_dir(out)
    assert push_to_hf.check_release_notice(rel) == ["NOTICE.md"]
    assert metrics["attribution"]["notice_file"] == "NOTICE.md"
    card = (rel / "README.md").read_text(encoding="utf-8")
    assert "org/wiki-dump" in card and REV_WIKI in card and "NOTICE.md" in card
    assert "license: mit" not in card.split("---")[1].lower()


def test_train_lm_fails_closed_when_v5_attribution_cannot_be_compiled(v5_tok, tmp_path):
    tok_dir, _tok = v5_tok
    bad_src = {**WIKI_SRC, "attribution_text": ""}
    gen_bad = _build_v5_family(tmp_path / "fams_bad", v5_tok, "wiki", bad_src, SA_LABEL, prefix="bad")
    empty_reg = tmp_path / "empty_reg_bad"
    empty_reg.mkdir()
    out = tmp_path / "run_bad"
    with pytest.raises(v5_attr.AttributionError):
        train_lm.main([
            "--preset", "tiny",
            "--optimizer", "adamw",
            "--warmup", "1",
            "--data-dir", str(gen_bad),
            "--tokenizer-dir", str(tok_dir),
            "--allow-legacy-tokenizer",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--steps", "1",
            "--val-tokens", "128",
            "--eval-every", "0",
            "--save-state-every", "0",
            "--skip-samples",
            "--attribution-sources-dir", str(empty_reg),
            "--out", str(out),
        ])
    # Fail closed: no release directory left behind
    release_dirs = [p for p in out.iterdir() if p.is_dir() and p.name.startswith("orrery-")]
    assert release_dirs == []
